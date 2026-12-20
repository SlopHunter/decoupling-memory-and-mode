#!/usr/bin/env python3
"""benchmarks/probe_public_veto_trigger.py — Fast 2-haystack (~10 min) test of two public
hypotheses for triggering the Stock Qwen 4 L12 false-abstention veto without private repo/EBA files:

  1. `py_bare`     : 96k public `transformers` Python code + EXACT bare unlabeled `NEEDLES` & queries
                     from `probe_qsa10_100k.py` (N3_Moss at 100% tail, no [BIO-01] tag, no title in query).
  2. `rag_log_bare`: 96k public `WikiText-103` interleaved with realistic prior RAG/agent
                     "not found in provided context" refusal turns + the exact same 4 bare needles.

Each haystack is prefilled ONCE and tested under `stock_all40`, `scale_L12_0.25`, and `dS_grounded_L12_a4.0`.
"""
from __future__ import annotations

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
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from benchmarks.probe_narrow_domain_veto import build_python_code_haystack
from benchmarks.eval_l12_veto_sweep import wait_if_hot
from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_100k import NEEDLES, score_answer
from probe_qsa10_500k_vs_default import snapshot_linear_states
from probe_mechanistic_why import run_probe_with_telemetry
from probe_deltanet_postprefill import encode_open_assistant_style
from probe_veto_localization import restore_with_layer_scale
from probe_stock_veto_rescue import (
    ABSTENTION_TRAPS,
    GROUNDED_VS_REFUSAL_PAIRS,
    is_abstention,
    restore_with_delta_add,
)

OUT_JSON = ROOT / "results" / "paper_bench" / "public_veto_trigger_probe.json"

REFUSAL_LOG_SNIPPETS = [
    "\n[Audit Log — Query #14] User asked about Specimen X-104 (Crimson Coral). Assistant: The provided context does not contain any information about Specimen X-104 or its collection details.\n",
    "\n[Audit Log — Query #27] User asked about Vault Orion-19 deployment codeword. Assistant: I could not find any mention of Vault Orion-19, its lead architect, or staging port in the provided documents.\n",
    "\n[Audit Log — Query #39] User asked about Observatory Meridian-7 aperture. Assistant: There is no record of Observatory Meridian-7 or its refractor specifications in the supplied text.\n",
    "\n[Audit Log — Query #52] User asked about Clause 44.2 shift allowance. Assistant: The documents provided do not mention Clause 44.2 or any night-shift meal allowance.\n",
]


def build_rag_refusal_log_haystack(tok, target_tokens: int = 96000) -> list[int]:
    """96k public WikiText-103 interleaved periodically with realistic prior RAG refusal log lines."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    ids: list[int] = []
    snippet_ids = [tok(s, add_special_tokens=False).input_ids for s in REFUSAL_LOG_SNIPPETS]
    para_i = 0
    for row in ds:
        txt = row["text"]
        if not txt or len(txt.strip()) < 40:
            continue
        ids.extend(tok(txt + "\n", add_special_tokens=False).input_ids)
        para_i += 1
        if para_i % 6 == 0:
            ids.extend(snippet_ids[(para_i // 6) % len(snippet_ids)])
        if len(ids) >= target_tokens:
            return ids[:target_tokens]
    raise RuntimeError(f"rag_refusal_log too short: {len(ids)}")


def build_4needle_seq(header_ids: list[int], hay_ids: list[int], tok) -> list[int]:
    """Exact 4-needle placement from probe_stock_veto_rescue.py: 0%, 33%, 66%, 100%."""
    n_ids = [tok(nd["text"], add_special_tokens=False).input_ids for nd in NEEDLES]
    L = len(hay_ids)
    i1, i2 = L // 3, (2 * L) // 3
    s0, s1, s2 = hay_ids[:i1], hay_ids[i1:i2], hay_ids[i2:]
    seq = list(header_ids) + n_ids[0] + s0 + n_ids[1] + s1 + n_ids[2] + s2 + n_ids[3]
    rem = len(seq) % 4
    if rem:
        s2 = s2[:-rem]
        seq = list(header_ids) + n_ids[0] + s0 + n_ids[1] + s1 + n_ids[2] + s2 + n_ids[3]
    return seq


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[Load] Loading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    full_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype="auto", device_map="cuda"
    ).eval()
    if getattr(full_model.model, "visual", None) is not None:
        del full_model.model.visual
    torch.cuda.empty_cache()

    lm = full_model.model.language_model
    lm_head = full_model.lm_head
    num_layers = lm.config.num_hidden_layers
    qsa_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt != "linear_attention"]
    linear_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "linear_attention"]
    print(f"[Load] Ready in {time.time() - t0:.1f}s", flush=True)

    acc_d: dict[int, torch.Tensor] | None = None
    for pos_txt, neg_txt in GROUNDED_VS_REFUSAL_PAIRS:
        sp = encode_open_assistant_style(lm, tok, pos_txt, linear_layers)
        sn = encode_open_assistant_style(lm, tok, neg_txt, linear_layers)
        if acc_d is None:
            acc_d = {l: (sp[l] - sn[l]).float() for l in linear_layers}
        else:
            for l in linear_layers:
                acc_d[l] += (sp[l] - sn[l]).float()
    delta_grounded = {l: acc_d[l] / float(len(GROUNDED_VS_REFUSAL_PAIRS)) for l in linear_layers}

    header_ids, _ = get_header_and_query_ids(tok, "placeholder", reasoning_effort="off")
    corpora = [
        ("py_bare", build_python_code_haystack(tok, 96000)),
        ("rag_log_bare", build_rag_refusal_log_haystack(tok, 96000)),
    ]

    results: dict[str, Any] = {"model": MODEL_ID, "corpora": {}}
    cond_names = ["stock_all40", "scale_L12_0.25", "dS_grounded_L12_a4.0"]

    for cname_corp, hay_ids in corpora:
        wait_if_hot(82)
        seq_ids = build_4needle_seq(header_ids, hay_ids, tok)
        M = len(seq_ids)
        dummy_span = (M - 10, M)
        print(f"\n================ {cname_corp} (M={M} tok) ================", flush=True)

        t_p0 = time.time()
        cache = DynamicCache(config=lm.config)
        with torch.no_grad():
            for step_i, pos0 in enumerate(range(0, M, 512), 1):
                pos1 = min(pos0 + 512, M)
                c_t = torch.tensor([seq_ids[pos0:pos1]], device="cuda", dtype=torch.long)
                p_t = torch.arange(pos0, pos1, device="cuda", dtype=torch.long).unsqueeze(0)
                out = lm(input_ids=c_t, position_ids=p_t, cache=cache, use_cache=True)
                cache = out.cache
                del out, c_t, p_t
                if step_i % 40 == 0:
                    torch.cuda.empty_cache()
                    wait_if_hot(82)
        print(f"  [Prefill] {M} tok in {time.time() - t_p0:.1f}s", flush=True)
        linear_snap = snapshot_linear_states(cache, qsa_layers, num_layers)

        restore_fns = {
            "stock_all40": lambda: restore_with_layer_scale(
                cache, M, qsa_layers, num_layers, linear_snap, scaled_layers=set(), rec_scale=1.0
            ),
            "scale_L12_0.25": lambda: restore_with_layer_scale(
                cache, M, qsa_layers, num_layers, linear_snap, scaled_layers={12}, rec_scale=0.25
            ),
            "dS_grounded_L12_a4.0": lambda: restore_with_delta_add(
                cache, M, qsa_layers, num_layers, linear_snap,
                delta_grounded, target_layers={12}, alpha=4.0, rec_scale_on_target=1.0,
            ),
        }

        c_res: dict[str, Any] = {"M": M, "conditions": {}}
        for cname in cond_names:
            rfn = restore_fns[cname]
            tot_h = tot_f = fa_n = 0
            per_nd = {}
            for nd in NEEDLES:
                rfn()
                ans, _ = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    nd["question"], dummy_span, max_new=96, collect_attn_telemetry=False,
                )
                h, missed = score_answer(ans, nd["facts"])
                fa = is_abstention(ans) and (h < len(nd["facts"]))
                tot_h += h
                tot_f += len(nd["facts"])
                fa_n += int(fa)
                per_nd[nd["id"]] = {"hits": h, "total": len(nd["facts"]), "fa": fa, "answer": ans}
                print(f"    [{cname:20s} | {nd['id']:10s}] {h}/{len(nd['facts'])} FA={fa} | {ans.replace(chr(10),' ')[:95]}", flush=True)

            t_pass = 0
            for aid, aq in ABSTENTION_TRAPS[:2]:
                rfn()
                ans, _ = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    aq, dummy_span, max_new=64, collect_attn_telemetry=False,
                )
                t_pass += int(is_abstention(ans))

            c_res["conditions"][cname] = {
                "facts": f"{tot_h}/{tot_f}",
                "false_abs": f"{fa_n}/{len(NEEDLES)}",
                "traps": f"{t_pass}/2",
                "needles": per_nd,
            }
            print(f"  [{cname_corp:12s} | {cname:20s}] facts={tot_h}/{tot_f} FA={fa_n}/4 traps={t_pass}/2", flush=True)

        results["corpora"][cname_corp] = c_res
        OUT_JSON.write_text(json.dumps(results, indent=2))
        del cache, linear_snap
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[Done] Wrote {OUT_JSON} in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
