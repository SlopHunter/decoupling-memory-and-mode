#!/usr/bin/env python3
"""benchmarks/eval_mistral_3dossiers.py — Apples-to-apples 3 public dossiers test
on Mistral-7B-Instruct-v0.3 (BF16: 32L Pure Dense GQA, Full RoPE, 0 DeltaNet, 0 QSA),
matching `eval_cross_arch_3dossiers_stubs.py` (dossiers[:3], 12 queries / 30 facts).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from benchmarks.eval_cross_arch_3dossiers import build_3dossier_queries
from benchmarks.eval_cross_arch_3dossiers_stubs import REALISTIC_DUMMY_DOSSIERS
from benchmarks.eval_structured_dossiers import (
    GENERIC_PLACEHOLDERS,
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    score_prediction,
)
from probe_cross_arch_mistral import (
    MODEL_ID,
    encode_raw_kv_pre_rope,
    generate_from_cache,
    mount_slots_with_rope,
)

OUT_PATH = ROOT / "results" / "paper_bench" / "mistral7b_3dossiers_public.json"


def main() -> None:
    dossiers = build_dossiers(n_entities=30, seed=42)
    queries = build_3dossier_queries(dossiers)
    bleed_sigs = build_bleed_signatures(dossiers)
    print(f"[Data] 3 public dossiers, {len(queries)} queries", flush=True)

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    ).eval()
    print(f"[Mistral-7B] Loaded in {time.time() - t0:.1f}s", flush=True)

    hdr_txt = f"<s>[INST] {SYSTEM_PROMPT}\n\nContext:\n"
    header_ids = tok(hdr_txt, add_special_tokens=False).input_ids
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids
    hdr_len = len(header_ids)
    header_kv = encode_raw_kv_pre_rope(model, header_ids, drop_prefix=0)

    d_ids = [tok(d["text"], add_special_tokens=False).input_ids for d in dossiers[:3]]
    stub_gen_ids = [
        t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids
    ]
    stub_dum_ids = [
        t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids
    ]

    raw_slots = [encode_raw_kv_pre_rope(model, header_ids + ids + sep_ids, drop_prefix=hdr_len) for ids in d_ids]
    s2g_slots = [
        encode_raw_kv_pre_rope(model, header_ids + stub_gen_ids + ids + sep_ids, drop_prefix=hdr_len + len(stub_gen_ids))
        for ids in d_ids
    ]
    s2d_slots = [
        encode_raw_kv_pre_rope(model, header_ids + stub_dum_ids + ids + sep_ids, drop_prefix=hdr_len + len(stub_dum_ids))
        for ids in d_ids
    ]
    seq_ids = list(header_ids)
    for ids in d_ids:
        seq_ids += ids + sep_ids
    seq_slot = [encode_raw_kv_pre_rope(model, seq_ids, drop_prefix=hdr_len)]

    conditions = {
        "INDEP_RAW": raw_slots,
        "STUB_2GENERIC": s2g_slots,
        "STUB_2DUMMY": s2d_slots,
        "SEQ_3": seq_slot,
    }

    out = {"model": MODEL_ID, "conditions": {}}
    for cname, slots in conditions.items():
        fact_hits = fact_tot = exact_n = bleeds = 0
        details = []
        for q in queries:
            q_txt = f"\nQuestion: {q['prompt']} [/INST]"
            q_ids = tok(q_txt, add_special_tokens=False).input_ids
            cache, M = mount_slots_with_rope(model, header_kv, slots)
            ans = generate_from_cache(model, tok, cache, M, q_ids, max_new=128)
            del cache
            torch.cuda.empty_cache()

            sc = score_prediction(q, ans, bleed_sigs)
            fact_hits += sc["facts_hit"]
            fact_tot += sc["facts_total"]
            exact_n += int(sc["exact"])
            bleeds += int(sc["bleed"])
            details.append({"id": q["id"], "hits": sc["facts_hit"], "total": sc["facts_total"], "bleed": sc["bleed"], "answer": ans[:300]})

        rec = fact_hits / max(1, fact_tot)
        out["conditions"][cname] = {
            "facts": f"{fact_hits}/{fact_tot}",
            "fact_recall": round(rec, 4),
            "exact": f"{exact_n}/{len(queries)}",
            "bleeds": bleeds,
            "details": details,
        }
        print(
            f"  [Mistral-7B | {cname:14s}] facts={fact_hits}/{fact_tot} ({100*rec:.1f}%) | exact={exact_n}/{len(queries)} | bleeds={bleeds}",
            flush=True,
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
