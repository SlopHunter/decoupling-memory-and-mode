#!/usr/bin/env python3
"""benchmarks/eval_cross_arch_3dossiers.py — Cross-Architecture BF16 Replication of
Identical-Template Collapse & Encode-Time Contrastive Mode-Switching (`STUB_2GENERIC`).

Evaluates the exact same 3 public structured dossiers (`dossiers[0..2]` from
`benchmarks/eval_structured_dossiers.py`, 12 queries / 30 verifiable facts) on:
  1. `Qwen/Qwen3.5-9B` (BF16: 24 Gated DeltaNet + 8 Dense Full-Attention layers)
  2. `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (BF16: 21 Mamba-2 + 4 Dense NoPE Attention layers)

Conditions (for each model):
  - `INDEP_RAW`     : 3 dossiers encoded independently w/ throwaway header, 0 recurrent state at query
  - `STUB_2GENERIC` : 3 dossiers encoded independently after 2 dropped generic placeholders, 0 recurrent state
  - `SEQ_3`         : all 3 dossiers encoded sequentially in 1 pass (ceiling)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    DynamicCache,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from benchmarks.eval_structured_dossiers import (
    GENERIC_PLACEHOLDERS,
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    score_prediction,
)


def build_3dossier_queries(dossiers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 12 deterministic single-entity queries (4 per dossier, 30 facts total) on dossiers[:3]."""
    qs: list[dict[str, Any]] = []
    for d in dossiers[:3]:
        name = d["name"]
        idx = d["idx"]
        qs.append({
            "id": f"D{idx}_core1",
            "kind": "single_profile",
            "target_idxs": [idx],
            "expect_abstain": False,
            "prompt": f"For {name}, what are their Department, Office Room, and Employee ID?",
            "expected_facts": [d["dept"], d["room"], d["emp_id"]],
        })
        qs.append({
            "id": f"D{idx}_core2",
            "kind": "single_profile",
            "target_idxs": [idx],
            "expect_abstain": False,
            "prompt": f"For {name}, what are their Primary Instrument, Security Clearance, and Grant Code?",
            "expected_facts": [d["instrument"], d["clearance"], d["grant"]],
        })
        qs.append({
            "id": f"D{idx}_cal",
            "kind": "single_log",
            "target_idxs": [idx],
            "expect_abstain": False,
            "prompt": f"In the Quarterly Calibration & Operations Log for {name}, what are the Calibration Beacon and Target Setpoint?",
            "expected_facts": [d["cal_code"], d["setpoint"]],
        })
        qs.append({
            "id": f"D{idx}_room_grant",
            "kind": "single_profile",
            "target_idxs": [idx],
            "expect_abstain": False,
            "prompt": f"Which Office Room and Grant Code are assigned to {name}?",
            "expected_facts": [d["room"], d["grant"]],
        })
    return qs


def build_chat_header_and_query(tok, user_prompt: str, disable_thinking: bool = True) -> tuple[list[int], list[int]]:
    """Split chat template into (header_ids, query_suffix_ids) where documents go between them."""
    marker = "<<<DOC_BOUNDARY_MARKER>>>"
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{marker}\n\nQuestion: {user_prompt}"},
    ]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if disable_thinking:
        kwargs["enable_thinking"] = False
    try:
        rendered = tok.apply_chat_template(msgs, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        rendered = tok.apply_chat_template(msgs, **kwargs)
    pre, post = rendered.split(marker, 1)
    header_ids = tok(pre, add_special_tokens=False).input_ids
    q_suffix_ids = tok(post, add_special_tokens=False).input_ids
    return header_ids, q_suffix_ids


# ---------------------------------------------------------------------------
# Qwen3.5-9B (BF16: 24 Gated DeltaNet + 8 Dense Attention with partial RoPE)
# ---------------------------------------------------------------------------

@torch.no_grad()
def qwen35_encode_pre_rope(lm, input_ids: list[int], attn_layers: list[int], drop_prefix: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Capture pre-RoPE k_norm output and v_proj output for all 8 full_attention layers."""
    nkv = lm.config.num_key_value_heads
    hd = lm.config.head_dim
    cap_k: dict[int, torch.Tensor] = {}
    cap_v: dict[int, torch.Tensor] = {}
    handles = []

    for li in attn_layers:
        attn = lm.layers[li].self_attn
        def mk_k(i):
            def hk(_m, _a, out):
                # k_norm output: [1, S, nkv, hd]
                cap_k[i] = out[:, drop_prefix:, :, :].transpose(1, 2).detach().cpu()
            return hk
        def mk_v(i):
            def hk(_m, _a, out):
                S = out.shape[1]
                cap_v[i] = out[:, drop_prefix:, :].view(1, S - drop_prefix, nkv, hd).transpose(1, 2).detach().cpu()
            return hk
        handles.append(attn.k_norm.register_forward_hook(mk_k(li)))
        handles.append(attn.v_proj.register_forward_hook(mk_v(li)))

    ids_t = torch.tensor([input_ids], device="cuda", dtype=torch.long)
    try:
        lm(input_ids=ids_t, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {li: (cap_k[li], cap_v[li]) for li in attn_layers}


@torch.no_grad()
def qwen35_mount_slots(lm, header_kv: dict, slots_kv: list[dict], attn_layers: list[int]) -> tuple[DynamicCache, int]:
    """Mount header + slots into a fresh DynamicCache with clean contiguous RoPE and 0 GDN state."""
    device = torch.device("cuda")
    dtype = next(lm.parameters()).dtype
    M = header_kv[attn_layers[0]][0].shape[2] + sum(sl[attn_layers[0]][0].shape[2] for sl in slots_kv)

    # Qwen3.5 uses 3D mRoPE position_ids [3, 1, M]
    pos_1d = torch.arange(M, device=device, dtype=torch.long).view(1, 1, M).expand(3, 1, M)
    dummy = torch.empty((1, M, lm.config.hidden_size), device=device, dtype=dtype)
    cos, sin = lm.rotary_emb(dummy, pos_1d)

    cache = DynamicCache(config=lm.config)
    for li in attn_layers:
        ks = [header_kv[li][0].to(device=device, dtype=dtype)] + [sl[li][0].to(device=device, dtype=dtype) for sl in slots_kv]
        vs = [header_kv[li][1].to(device=device, dtype=dtype)] + [sl[li][1].to(device=device, dtype=dtype) for sl in slots_kv]
        k_cat = torch.cat(ks, dim=2)
        v_cat = torch.cat(vs, dim=2)
        _, k_rot = apply_rotary_pos_emb(k_cat, k_cat, cos, sin)
        cache.update(k_rot, v_cat, li)
    return cache, M


@torch.no_grad()
def qwen35_generate(lm, lm_head, tok, cache, M: int, q_ids: list[int], max_new: int = 80) -> str:
    device = torch.device("cuda")
    q_t = torch.tensor([q_ids], device=device, dtype=torch.long)
    Q = q_t.shape[1]
    pos = torch.arange(M, M + Q, device=device, dtype=torch.long).view(1, 1, Q).expand(3, 1, Q)
    out = lm(input_ids=q_t, position_ids=pos, past_key_values=cache, use_cache=True)
    past = out.past_key_values
    nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
    gen = [nxt]
    stop_ids = {tok.eos_token_id}
    if tok.convert_tokens_to_ids("<|im_end|>") is not None:
        stop_ids.add(tok.convert_tokens_to_ids("<|im_end|>"))
    cur = M + Q
    for _ in range(max_new - 1):
        if nxt in stop_ids:
            break
        nt = torch.tensor([[nxt]], device=device, dtype=torch.long)
        p = torch.tensor([[[cur]]], device=device, dtype=torch.long).expand(3, 1, 1)
        out = lm(input_ids=nt, position_ids=p, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
        gen.append(nxt)
        cur += 1
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=True).strip()


def run_qwen35(dossiers: list[dict[str, Any]], queries: list[dict[str, Any]], bleed_sigs: dict) -> dict[str, Any]:
    model_id = "Qwen/Qwen3.5-9B"
    print(f"\n==================== {model_id} ====================", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    full = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    if getattr(full.model, "visual", None) is not None:
        del full.model.visual
    torch.cuda.empty_cache()

    lm = full.model.language_model
    lm_head = full.lm_head
    attn_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "full_attention"]
    print(f"[Qwen3.5-9B] Loaded in {time.time() - t0:.1f}s (attn_layers={attn_layers})", flush=True)

    header_ids, _ = build_chat_header_and_query(tok, "placeholder", disable_thinking=True)
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids
    hdr_len = len(header_ids)
    header_kv = qwen35_encode_pre_rope(lm, header_ids, attn_layers, drop_prefix=0)

    d_ids = [tok(d["text"], add_special_tokens=False).input_ids for d in dossiers[:3]]
    stub_ids = [t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]

    raw_slots = [qwen35_encode_pre_rope(lm, header_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len) for ids in d_ids]
    s2g_slots = [qwen35_encode_pre_rope(lm, header_ids + stub_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len + len(stub_ids)) for ids in d_ids]

    # SEQ_3 full sequential context ids
    seq_ctx = list(header_ids)
    for ids in d_ids:
        seq_ctx.extend(ids)
        seq_ctx.extend(sep_ids)

    results: dict[str, Any] = {"model_id": model_id, "attn_layers": attn_layers, "conditions": {}}

    for cname in ["INDEP_RAW", "STUB_2GENERIC", "SEQ_3"]:
        hits = tot = exact = bleeds = 0
        recs = []
        for q in queries:
            _, q_suf = build_chat_header_and_query(tok, q["prompt"], disable_thinking=True)
            if cname == "INDEP_RAW":
                cache, M = qwen35_mount_slots(lm, header_kv, raw_slots, attn_layers)
                pred = qwen35_generate(lm, lm_head, tok, cache, M, q_suf)
                del cache
            elif cname == "STUB_2GENERIC":
                cache, M = qwen35_mount_slots(lm, header_kv, s2g_slots, attn_layers)
                pred = qwen35_generate(lm, lm_head, tok, cache, M, q_suf)
                del cache
            else:
                full_ids = torch.tensor([seq_ctx + q_suf], device="cuda", dtype=torch.long)
                M_all = full_ids.shape[1]
                pos = torch.arange(M_all, device="cuda", dtype=torch.long).view(1, 1, M_all).expand(3, 1, M_all)
                out = lm(input_ids=full_ids, position_ids=pos, use_cache=True)
                past = out.past_key_values
                nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
                gen = [nxt]
                stop_ids = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
                cur = M_all
                for _ in range(79):
                    if nxt in stop_ids:
                        break
                    nt = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
                    p = torch.tensor([[[cur]]], device="cuda", dtype=torch.long).expand(3, 1, 1)
                    out = lm(input_ids=nt, position_ids=p, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
                    gen.append(nxt)
                    cur += 1
                if gen and gen[-1] in stop_ids:
                    gen = gen[:-1]
                pred = tok.decode(gen, skip_special_tokens=True).strip()
                del past, out
            torch.cuda.empty_cache()

            sc = score_prediction(q, pred, bleed_sigs)
            hits += sc["facts_hit"]
            tot += sc["facts_total"]
            exact += int(sc["exact"])
            bleeds += int(sc["bleed"])
            recs.append({"id": q["id"], "hits": sc["facts_hit"], "total": sc["facts_total"], "exact": sc["exact"], "bleed": sc["bleed"], "pred": pred})

        results["conditions"][cname] = {
            "facts": f"{hits}/{tot}",
            "fact_recall": round(hits / max(1, tot), 4),
            "exact": f"{exact}/{len(queries)}",
            "bleeds": bleeds,
            "records": recs,
        }
        print(f"  [Qwen3.5-9B | {cname:14s}] facts={hits}/{tot} ({100*hits/tot:.1f}%) exact={exact}/{len(queries)} bleeds={bleeds}", flush=True)

    del full, lm, lm_head, raw_slots, s2g_slots, header_kv
    gc.collect()
    torch.cuda.empty_cache()
    return results


# ---------------------------------------------------------------------------
# NVIDIA-Nemotron-3-Nano-4B-BF16 (21 Mamba-2 + 4 Dense NoPE Attention layers)
# ---------------------------------------------------------------------------

@torch.no_grad()
def nemotron_encode_kv(model, input_ids: list[int], attn_layers: list[int], drop_prefix: int) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Capture K, V for the 4 pure-NoPE attention layers in Nemotron-H."""
    nkv = model.config.num_key_value_heads
    hd = model.config.head_dim
    cap_k: dict[int, torch.Tensor] = {}
    cap_v: dict[int, torch.Tensor] = {}
    handles = []

    layers_mod = getattr(model, "model", getattr(model, "backbone", None)).layers
    for li in attn_layers:
        attn = layers_mod[li].mixer
        def mk_k(i):
            def hk(_m, _a, out):
                S = out.shape[1]
                cap_k[i] = out[:, drop_prefix:, :].view(1, S - drop_prefix, nkv, hd).transpose(1, 2).detach().cpu()
            return hk
        def mk_v(i):
            def hk(_m, _a, out):
                S = out.shape[1]
                cap_v[i] = out[:, drop_prefix:, :].view(1, S - drop_prefix, nkv, hd).transpose(1, 2).detach().cpu()
            return hk
        handles.append(attn.k_proj.register_forward_hook(mk_k(li)))
        handles.append(attn.v_proj.register_forward_hook(mk_v(li)))

    ids_t = torch.tensor([input_ids], device="cuda", dtype=torch.long)
    try:
        model(input_ids=ids_t, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {li: (cap_k[li], cap_v[li]) for li in attn_layers}


@torch.no_grad()
def nemotron_mount_slots(model, header_kv: dict, slots_kv: list[dict], attn_layers: list[int]) -> tuple[DynamicCache, int]:
    """Mount header + slots into a fresh DynamicCache (pure NoPE attention, 0 Mamba-2 state)."""
    device = torch.device("cuda")
    dtype = next(model.parameters()).dtype
    M = header_kv[attn_layers[0]][0].shape[2] + sum(sl[attn_layers[0]][0].shape[2] for sl in slots_kv)
    cache = DynamicCache(config=model.config)
    for li in attn_layers:
        ks = [header_kv[li][0].to(device=device, dtype=dtype)] + [sl[li][0].to(device=device, dtype=dtype) for sl in slots_kv]
        vs = [header_kv[li][1].to(device=device, dtype=dtype)] + [sl[li][1].to(device=device, dtype=dtype) for sl in slots_kv]
        cache.update(torch.cat(ks, dim=2), torch.cat(vs, dim=2), li)
    return cache, M


@torch.no_grad()
def nemotron_generate(model, tok, cache, q_ids: list[int], max_new: int = 80) -> str:
    device = torch.device("cuda")
    q_t = torch.tensor([q_ids], device=device, dtype=torch.long)
    out = model(input_ids=q_t, past_key_values=cache, use_cache=True)
    past = out.past_key_values
    nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
    gen = [nxt]
    stop_ids = {tok.eos_token_id}
    for tok_str in ("<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(tok_str)
        if tid is not None and tid != tok.unk_token_id:
            stop_ids.add(tid)
    for _ in range(max_new - 1):
        if nxt in stop_ids:
            break
        nt = torch.tensor([[nxt]], device=device, dtype=torch.long)
        out = model(input_ids=nt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
        gen.append(nxt)
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=True).strip()


def run_nemotron(dossiers: list[dict[str, Any]], queries: list[dict[str, Any]], bleed_sigs: dict) -> dict[str, Any]:
    model_id = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
    print(f"\n==================== {model_id} ====================", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda"
    ).eval()
    pattern = model.config.hybrid_override_pattern
    attn_layers = [i for i, ch in enumerate(pattern) if ch == "*"]
    print(f"[Nemotron-4B] Loaded in {time.time() - t0:.1f}s (attn_layers={attn_layers})", flush=True)

    header_ids, _ = build_chat_header_and_query(tok, "placeholder", disable_thinking=True)
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids
    hdr_len = len(header_ids)
    header_kv = nemotron_encode_kv(model, header_ids, attn_layers, drop_prefix=0)

    d_ids = [tok(d["text"], add_special_tokens=False).input_ids for d in dossiers[:3]]
    stub_ids = [t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]

    raw_slots = [nemotron_encode_kv(model, header_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len) for ids in d_ids]
    s2g_slots = [nemotron_encode_kv(model, header_ids + stub_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len + len(stub_ids)) for ids in d_ids]

    seq_ctx = list(header_ids)
    for ids in d_ids:
        seq_ctx.extend(ids)
        seq_ctx.extend(sep_ids)

    results: dict[str, Any] = {"model_id": model_id, "attn_layers": attn_layers, "conditions": {}}

    for cname in ["INDEP_RAW", "STUB_2GENERIC", "SEQ_3"]:
        hits = tot = exact = bleeds = 0
        recs = []
        for q in queries:
            _, q_suf = build_chat_header_and_query(tok, q["prompt"], disable_thinking=True)
            if cname == "INDEP_RAW":
                cache, _ = nemotron_mount_slots(model, header_kv, raw_slots, attn_layers)
                pred = nemotron_generate(model, tok, cache, q_suf)
                del cache
            elif cname == "STUB_2GENERIC":
                cache, _ = nemotron_mount_slots(model, header_kv, s2g_slots, attn_layers)
                pred = nemotron_generate(model, tok, cache, q_suf)
                del cache
            else:
                full_t = torch.tensor([seq_ctx + q_suf], device="cuda", dtype=torch.long)
                out = model.generate(full_t, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
                pred = tok.decode(out[0, full_t.shape[1]:], skip_special_tokens=True).strip()
            torch.cuda.empty_cache()

            sc = score_prediction(q, pred, bleed_sigs)
            hits += sc["facts_hit"]
            tot += sc["facts_total"]
            exact += int(sc["exact"])
            bleeds += int(sc["bleed"])
            recs.append({"id": q["id"], "hits": sc["facts_hit"], "total": sc["facts_total"], "exact": sc["exact"], "bleed": sc["bleed"], "pred": pred})

        results["conditions"][cname] = {
            "facts": f"{hits}/{tot}",
            "fact_recall": round(hits / max(1, tot), 4),
            "exact": f"{exact}/{len(queries)}",
            "bleeds": bleeds,
            "records": recs,
        }
        print(f"  [Nemotron-4B | {cname:14s}] facts={hits}/{tot} ({100*hits/tot:.1f}%) exact={exact}/{len(queries)} bleeds={bleeds}", flush=True)

    del model, raw_slots, s2g_slots, header_kv
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "paper_bench" / "cross_arch_3dossiers_bf16.json"))
    ap.add_argument("--nemotron-only", action="store_true")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dossiers = build_dossiers(n_entities=30, seed=42)
    queries = build_3dossier_queries(dossiers)
    bleed_sigs = build_bleed_signatures(dossiers[:3])
    print(f"[Data] Built 3 public dossiers, {len(queries)} queries ({sum(len(q['expected_facts']) for q in queries)} facts)", flush=True)

    if args.nemotron_only and out_path.exists():
        payload = json.loads(out_path.read_text())
    else:
        payload = {
            "benchmark": "public_3dossier_cross_arch_bf16_v1",
            "n_dossiers": 3,
            "n_queries": len(queries),
            "n_facts": sum(len(q["expected_facts"]) for q in queries),
            "models": {},
        }
        payload["models"]["qwen35_9b_bf16"] = run_qwen35(dossiers, queries, bleed_sigs)
        out_path.write_text(json.dumps(payload, indent=2))

    payload["models"]["nemotron_3_nano_4b_bf16"] = run_nemotron(dossiers, queries, bleed_sigs)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[Done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
