#!/usr/bin/env python3
"""benchmarks/eval_qa2_2pass_paging.py — 2-Pass Iterative QSA-10 Paging on RULER qa_2 (HotpotQA) @ 64k (n=25).

Compares:
  1. `paged_1pass`: Standard 1-shot zero-context 128d no_rope paging (top-48 windows +/-1)
  2. `paged_2pass`: Hop-1 zero-context scan (top-28 +/-1) -> brief bridge extraction (32 tok) ->
                    Hop-2 zero-context scan with (query + bridge text, top-28 +/-1) ->
                    mount union of windows -> final answer (64 tok)
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps"))

import torch

from apps.qwen4_qsa10_engine import QSA10PagedBank, get_qsa10_header_and_query_ids
from benchmarks.backends import Qwen4QSA10Backend, SYSTEM_PROMPT, _qwen4_prefill_and_decode
from benchmarks.ruler_tasks import generate_ruler_dataset, score_ruler_sample

OUT_PATH = ROOT / "results" / "paper_bench" / "qa2_64k_n25_2pass_paging"


def main() -> None:
    samples = generate_ruler_dataset(tasks=["qa_2"], lengths=[65536], n_per_cell=25, seed=42)
    print(f"[Data] Loaded {len(samples)} qa_2@64k samples", flush=True)

    backend = Qwen4QSA10Backend(mode="paged", reasoning_effort="off", top_windows=48, pad_neighbors=1)
    lm = backend.lm
    lm_head = backend.lm_head
    tok = backend.tok
    qsa_layers = backend.qsa_layers

    records = []
    s1_scores, s2_scores = [], []
    w1_recs, w2_recs = [], []
    m1_ms_list, m2_ms_list = [], []

    for idx, sample in enumerate(samples, 1):
        slots, enc_ms = backend._encode_chunks(sample.chunks)
        bank = QSA10PagedBank(lm, slots, qsa_layers, window_tokens=128)
        hdr_ids, q_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": sample.query}], reasoning_effort="off"
        )

        # --- Pass 1: standard 1-pass (top-48 +/-1) ---
        q_map1, zc1_ms = bank.capture_zerocontext_q(hdr_ids, q_suf)
        sel1_full, _, rank1_full, scan1_full_ms = bank.scan_windows(q_map1, top_windows=48, pad_neighbors=1)
        cache1, M1, _, _, mount1_ms = bank.mount_selected_windows(backend.header_packed, sel1_full, rank1_full)
        pred1, ttft1, _, _ = _qwen4_prefill_and_decode(lm, lm_head, tok, cache1, M1, q_suf, max_new_tokens=64)
        del cache1
        torch.cuda.empty_cache()

        sc1 = score_ruler_sample(sample, pred1)
        wrec1, _, mfrac1 = backend._compute_paged_needle_metrics(sample, bank, sel1_full, rank1_full)
        total_m1 = zc1_ms + scan1_full_ms + mount1_ms

        # --- Pass 2: iterative 2-pass paging ---
        # Use top-28 +/-1 from hop 1 + brief bridge extraction -> hop-2 scan (top-28 +/-1) -> mount union
        sel_h1, _, rank_h1, scan_h1_ms = bank.scan_windows(q_map1, top_windows=28, pad_neighbors=1)
        cache_h1, M_h1, _, _, mount_h1_ms = bank.mount_selected_windows(backend.header_packed, sel_h1, rank_h1)
        bridge_prompt = (
            sample.query
            + "\nList any relevant entity names, people, places, or facts from the context that help answer this question."
        )
        _, bridge_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": bridge_prompt}], reasoning_effort="off"
        )
        bridge_txt, _, _, _ = _qwen4_prefill_and_decode(lm, lm_head, tok, cache_h1, M_h1, bridge_suf, max_new_tokens=48)
        del cache_h1
        torch.cuda.empty_cache()

        q2_text = f"{sample.query}\n{bridge_txt}"
        _, q2_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": q2_text}], reasoning_effort="off"
        )
        q_map2, zc2_ms = bank.capture_zerocontext_q(hdr_ids, q2_suf)
        sel_h2, _, rank_h2, scan_h2_ms = bank.scan_windows(q_map2, top_windows=28, pad_neighbors=1)

        # Union windows preserving order, merge rank maps
        union_wins = sorted(set(sel_h1) | set(sel_h2))
        merged_ranks = dict(rank_h1)
        for w, r in rank_h2.items():
            if w not in merged_ranks or r < merged_ranks[w]:
                merged_ranks[w] = r

        wrec2, _, _ = backend._compute_paged_needle_metrics(sample, bank, union_wins, merged_ranks)
        cache2, M2, _, _, mount2_ms = bank.mount_selected_windows(backend.header_packed, union_wins, merged_ranks)
        pred2, ttft2, _, _ = _qwen4_prefill_and_decode(lm, lm_head, tok, cache2, M2, q_suf, max_new_tokens=64)
        del cache2, bank, slots
        torch.cuda.empty_cache()

        sc2 = score_ruler_sample(sample, pred2)
        s1_scores.append(sc1["score"])
        s2_scores.append(sc2["score"])
        if wrec1 is not None:
            w1_recs.append(wrec1)
        if wrec2 is not None:
            w2_recs.append(wrec2)
        total_m2 = zc1_ms + scan_h1_ms + mount_h1_ms + zc2_ms + scan_h2_ms + mount2_ms
        m1_ms_list.append(total_m1)
        m2_ms_list.append(total_m2)

        records.append({
            "sample_id": sample.sample_id,
            "score_1pass": sc1["score"],
            "score_2pass": sc2["score"],
            "winrec_1pass": wrec1,
            "winrec_2pass": wrec2,
            "n_wins_1pass": len(sel1_full),
            "n_wins_2pass": len(union_wins),
            "M1": M1,
            "M2": M2,
            "mount_1pass_ms": round(total_m1, 1),
            "mount_2pass_ms": round(total_m2, 1),
            "pred1": pred1[:200],
            "bridge": bridge_txt[:200],
            "pred2": pred2[:200],
        })
        print(
            f"[{idx:2d}/{len(samples)}] 1pass={sc1['score']:.2f} (wrec={wrec1}) | 2pass={sc2['score']:.2f} "
            f"(wins={len(union_wins)}, M2={M2}) | m1={total_m1:.0f}ms m2={total_m2:.0f}ms",
            flush=True,
        )

    summary = {
        "task": "qa_2@64k",
        "n": len(samples),
        "paged_1pass": {
            "score": round(statistics.mean(s1_scores), 4),
            "winrec": round(statistics.mean(w1_recs), 4) if w1_recs else None,
            "median_online_ms": round(statistics.median(m1_ms_list), 1),
        },
        "paged_2pass": {
            "score": round(statistics.mean(s2_scores), 4),
            "winrec": round(statistics.mean(w2_recs), 4) if w2_recs else None,
            "median_online_ms": round(statistics.median(m2_ms_list), 1),
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{OUT_PATH}.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n")
    Path(f"{OUT_PATH}_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
