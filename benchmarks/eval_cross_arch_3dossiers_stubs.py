#!/usr/bin/env python3
"""benchmarks/eval_cross_arch_3dossiers_stubs.py — Apples-to-apples test of realistic
same-schema dummy stubs (`STUB_2DUMMY`) vs bracketed `STUB_2GENERIC` vs `INDEP_RAW` vs `SEQ_3`
on the exact same 3 public structured dossiers (`dossiers[:3]`, 12 queries / 30 facts) across:
  1. `Qwen/Qwen3.5-9B` (BF16: 24 GDN + 8 Dense Attn)
  2. `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (BF16: 21 Mamba-2 + 4 Pure-NoPE Attn)
  3. `Qwen/Qwen4-35B-A3B-FP8` (FP8: 30 GDN + 10 QSA)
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
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

from benchmarks.eval_cross_arch_3dossiers import (
    build_3dossier_queries,
    build_chat_header_and_query,
    nemotron_encode_kv,
    nemotron_generate,
    nemotron_mount_slots,
    qwen35_encode_pre_rope,
    qwen35_generate,
    qwen35_mount_slots,
)
from benchmarks.eval_structured_dossiers import (
    GENERIC_PLACEHOLDERS,
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    score_prediction,
)

# 2 realistic, non-overlapping dummy researcher dossiers matching the exact schema
REALISTIC_DUMMY_DOSSIERS = [
    """# Personnel Dossier: Dr. Malcolm Caldwell

## Core Profile
- **Full Name:** Dr. Malcolm Caldwell
- **Department:** Optical Interferometry
- **Office Room:** Tower-West-118
- **Employee ID:** EMP-7142
- **Primary Instrument:** Fabry-Perot Cavity Etalon
- **Security Clearance:** Tier-1-Open
- **Grant Code:** GRT-6204-MK

### Operations Note 1
Standard facility logs confirm routine laser cavity alignment and vibration-isolation checks across the lower optics bench.

### Quarterly Calibration & Operations Log
- **Calibration Beacon:** CAL-5182
- **Target Setpoint:** 214.3 mK
- **Assigned Lead:** Dr. Malcolm Caldwell (EMP-7142)
- **Summary:** Completed scheduled verification of the Fabry-Perot Cavity Etalon in Tower-West-118 under grant GRT-6204-MK with zero drift beyond tolerance.
""",
    """# Personnel Dossier: Dr. Astrid Bergstrom

## Core Profile
- **Full Name:** Dr. Astrid Bergstrom
- **Department:** Geomagnetism & Core Dynamics
- **Office Room:** Lab-South-342
- **Employee ID:** EMP-8391
- **Primary Instrument:** Cryogenic Fluxgate Magnetometer
- **Security Clearance:** Tier-3-Cleanroom
- **Grant Code:** GRT-3917-BV

### Operations Note 1
Quarterly audit records indicate nominal cryogenic coolant levels and shielded-room telemetry continuity throughout the reporting window.

### Quarterly Calibration & Operations Log
- **Calibration Beacon:** CAL-7406
- **Target Setpoint:** 648.7 kPa
- **Assigned Lead:** Dr. Astrid Bergstrom (EMP-8391)
- **Summary:** Completed scheduled verification of the Cryogenic Fluxgate Magnetometer in Lab-South-342 under grant GRT-3917-BV with zero drift beyond tolerance.
""",
]


def eval_qwen35(dossiers, queries, bleed_sigs) -> dict[str, Any]:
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
    print(f"[Qwen3.5-9B] Loaded in {time.time() - t0:.1f}s", flush=True)

    header_ids, _ = build_chat_header_and_query(tok, "placeholder", disable_thinking=True)
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids
    hdr_len = len(header_ids)
    header_kv = qwen35_encode_pre_rope(lm, header_ids, attn_layers, drop_prefix=0)

    d_ids = [tok(d["text"], add_special_tokens=False).input_ids for d in dossiers[:3]]
    stub_gen_ids = [t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]
    stub_dum_ids = [t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]

    slot_banks = {
        "INDEP_RAW": [qwen35_encode_pre_rope(lm, header_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len) for ids in d_ids],
        "STUB_2GENERIC": [qwen35_encode_pre_rope(lm, header_ids + stub_gen_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len + len(stub_gen_ids)) for ids in d_ids],
        "STUB_2DUMMY": [qwen35_encode_pre_rope(lm, header_ids + stub_dum_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len + len(stub_dum_ids)) for ids in d_ids],
    }

    results: dict[str, Any] = {"model_id": model_id, "conditions": {}}
    for cname, slots in slot_banks.items():
        hits = tot = exact = bleeds = 0
        recs = []
        for q in queries:
            _, q_suf = build_chat_header_and_query(tok, q["prompt"], disable_thinking=True)
            cache, M = qwen35_mount_slots(lm, header_kv, slots, attn_layers)
            pred = qwen35_generate(lm, lm_head, tok, cache, M, q_suf)
            del cache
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

    del full, lm, lm_head, slot_banks, header_kv
    gc.collect()
    torch.cuda.empty_cache()
    return results


def eval_nemotron(dossiers, queries, bleed_sigs) -> dict[str, Any]:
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
    stub_gen_ids = [t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]
    stub_dum_ids = [t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]

    slot_banks = {
        "INDEP_RAW": [nemotron_encode_kv(model, header_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len) for ids in d_ids],
        "STUB_2GENERIC": [nemotron_encode_kv(model, header_ids + stub_gen_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len + len(stub_gen_ids)) for ids in d_ids],
        "STUB_2DUMMY": [nemotron_encode_kv(model, header_ids + stub_dum_ids + ids + sep_ids, attn_layers, drop_prefix=hdr_len + len(stub_dum_ids)) for ids in d_ids],
    }

    results: dict[str, Any] = {"model_id": model_id, "conditions": {}}
    for cname, slots in slot_banks.items():
        hits = tot = exact = bleeds = 0
        recs = []
        for q in queries:
            _, q_suf = build_chat_header_and_query(tok, q["prompt"], disable_thinking=True)
            cache, _ = nemotron_mount_slots(model, header_kv, slots, attn_layers)
            pred = nemotron_generate(model, tok, cache, q_suf)
            del cache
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

    del model, slot_banks, header_kv
    gc.collect()
    torch.cuda.empty_cache()
    return results


def eval_qwen4(dossiers, queries, bleed_sigs) -> dict[str, Any]:
    from apps.qwen4_qsa10_engine import (
        encode_ids_qsa10,
        get_qsa10_header_and_query_ids,
        load_qwen4_qsa10,
        mount_qsa10_direct,
        pack_qsa10_raw,
    )
    from experiments.memslot_qwen4.probe_rp_mech_fixes import encode_with_hooks

    print("\n==================== Qwen/Qwen4-35B-A3B-FP8 ====================", flush=True)
    t0 = time.time()
    eng = load_qwen4_qsa10()
    tok = eng["tok"]
    lm = eng["lm"]
    lm_head = eng["lm_head"]
    qsa_layers = eng["qsa_layers"]
    stop_ids = set(eng["stop_ids"])
    print(f"[Qwen4] Loaded in {time.time() - t0:.1f}s", flush=True)

    header_ids, _ = get_qsa10_header_and_query_ids(
        tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    hdr_raw, _ = encode_ids_qsa10(lm, header_ids, qsa_layers)
    header_packed = pack_qsa10_raw(hdr_raw, qsa_layers)
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids

    d_ids = [tok(d["text"], add_special_tokens=False).input_ids for d in dossiers[:3]]
    stub_gen_ids = [t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]
    stub_dum_ids = [t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]

    def enc_slot(prefix_ids: list[int], doc_ids: list[int], name: str):
        full_ids = prefix_ids + doc_ids + sep_ids
        packed, _ = encode_with_hooks(lm, full_ids, qsa_layers, drop_prefix=len(prefix_ids))
        return {"id": name, "q4_kv": packed}

    slot_banks = {
        "INDEP_RAW": [enc_slot(header_ids, ids, f"raw_{i}") for i, ids in enumerate(d_ids)],
        "STUB_2GENERIC": [enc_slot(header_ids + stub_gen_ids, ids, f"s2g_{i}") for i, ids in enumerate(d_ids)],
        "STUB_2DUMMY": [enc_slot(header_ids + stub_dum_ids, ids, f"s2d_{i}") for i, ids in enumerate(d_ids)],
    }

    @torch.no_grad()
    def gen_qwen4(cache, M: int, q_ids: list[int], max_new: int = 80) -> str:
        device = torch.device("cuda")
        q_t = torch.tensor([q_ids], device=device, dtype=torch.long)
        Q = q_t.shape[1]
        pos = torch.arange(M, M + Q, device=device, dtype=torch.long).unsqueeze(0)
        out = lm(input_ids=q_t, position_ids=pos, cache=cache, use_cache=True)
        past = out.cache
        nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
        gen = [nxt]
        cur = M + Q
        for _ in range(max_new - 1):
            if nxt in stop_ids:
                break
            nt = torch.tensor([[nxt]], device=device, dtype=torch.long)
            p = torch.tensor([[cur]], device=device, dtype=torch.long)
            out = lm(input_ids=nt, position_ids=p, cache=past, use_cache=True)
            past = out.cache
            nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
            gen.append(nxt)
            cur += 1
        if gen and gen[-1] in stop_ids:
            gen = gen[:-1]
        return tok.decode(gen, skip_special_tokens=True).strip()

    results: dict[str, Any] = {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "conditions": {}}
    for cname, slots in slot_banks.items():
        hits = tot = exact = bleeds = 0
        recs = []
        for q in queries:
            _, q_suf = get_qsa10_header_and_query_ids(
                tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
            )
            cache, M, _, _ = mount_qsa10_direct(lm, header_packed, slots, qsa_layers)
            pred = gen_qwen4(cache, M, q_suf)
            del cache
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
        print(f"  [Qwen4-35B  | {cname:14s}] facts={hits}/{tot} ({100*hits/tot:.1f}%) exact={exact}/{len(queries)} bleeds={bleeds}", flush=True)

    del eng, lm, lm_head, slot_banks, header_packed
    gc.collect()
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "paper_bench" / "cross_arch_3dossiers_stub_ablation.json"))
    ap.add_argument("--models", type=str, default="qwen35,nemotron,qwen4")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dossiers = build_dossiers(n_entities=30, seed=42)
    queries = build_3dossier_queries(dossiers)
    bleed_sigs = build_bleed_signatures(dossiers[:3])
    print(f"[Data] 3 public dossiers, {len(queries)} queries ({sum(len(q['expected_facts']) for q in queries)} facts)", flush=True)

    payload: dict[str, Any] = {
        "benchmark": "public_3dossier_stub_ablation_v1",
        "n_dossiers": 3,
        "n_queries": len(queries),
        "n_facts": sum(len(q["expected_facts"]) for q in queries),
        "models": {},
    }

    want = [m.strip() for m in args.models.split(",") if m.strip()]
    if "qwen35" in want:
        payload["models"]["qwen35_9b_bf16"] = eval_qwen35(dossiers, queries, bleed_sigs)
        out_path.write_text(json.dumps(payload, indent=2))
    if "nemotron" in want:
        payload["models"]["nemotron_3_nano_4b_bf16"] = eval_nemotron(dossiers, queries, bleed_sigs)
        out_path.write_text(json.dumps(payload, indent=2))
    if "qwen4" in want:
        payload["models"]["qwen4_35b_a3b_fp8"] = eval_qwen4(dossiers, queries, bleed_sigs)
        out_path.write_text(json.dumps(payload, indent=2))

    print(f"\n[Done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
