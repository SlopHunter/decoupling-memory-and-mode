#!/usr/bin/env python3
"""Quick 5-way ablation of throwaway encode-time sink header framing on Qwen4-35B-A3B-FP8.

Tests 5 conditions on standardized RULER niah_single_2@16k (n=10) and SQuAD qa_1@16k (n=10):
  1. native_19tok_header : Standard 19-tok native Qwen4 chat-template header (dropped at encode; mounted at query)
  2. dummy_prose_19tok   : Length-matched 19-tok neutral prose prefix (dropped at encode; native header mounted at query)
  3. bos_only_1tok       : Single <|im_start|> token (dropped at encode; native header mounted at query)
  4. raw_no_enc_header   : Zero encode-time prefix (raw chunks; native header mounted at query)
  5. raw_no_any_header   : Zero encode-time prefix AND zero mount-time header (pure raw chunk concat + query suffix)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.qwen4_qsa10_engine import (
    encode_ids_qsa10,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
    pack_qsa10_raw,
)
from benchmarks.backends import SYSTEM_PROMPT, _qwen4_prefill_and_decode
from benchmarks.ruler_tasks import generate_ruler_dataset, score_ruler_sample

REFUSAL_MARKERS = (
    "does not contain",
    "not mentioned",
    "cannot find",
    "no information",
    "not provided",
    "cannot answer",
    "don't have",
    "do not have",
    "unable to find",
    "no context",
)


def is_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in REFUSAL_MARKERS)


@torch.no_grad()
def encode_chunks_with_prefix(lm, tok, chunks: list[str], prefix_ids: list[int], qsa_layers: list[int]) -> list[dict[str, Any]]:
    slots = []
    drop_n = len(prefix_ids)
    for idx, ch in enumerate(chunks):
        ch_ids = tok.encode(ch + "\n\n", add_special_tokens=False)
        if not ch_ids:
            continue
        seq = list(prefix_ids) + ch_ids
        raw, _ = encode_ids_qsa10(lm, seq, qsa_layers, drop_prefix=drop_n)
        q4_kv = pack_qsa10_raw(raw, qsa_layers)
        slots.append({"id": f"chunk_{idx:04d}", "q4_kv": q4_kv, "n_tok": len(ch_ids)})
    return slots


def main() -> None:
    out_path = REPO_ROOT / "results" / "paper_bench" / "sink_header_ablation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = load_qwen4_qsa10()
    lm = bundle["lm"]
    lm_head = bundle["lm_head"]
    tok = bundle["tok"]
    qsa_layers = bundle["qsa_layers"]
    header_ids = bundle["header_ids_map"]["off"]
    header_packed = bundle["header_packed_map"]["off"]

    hdr_len = len(header_ids)
    print(f"[ablation] Native header len={hdr_len}: {tok.decode(header_ids)!r}", flush=True)

    prose_ids = tok.encode(
        "The weather in the valley remained calm and clear throughout the late autumn afternoon while birds crossed the river slowly.",
        add_special_tokens=False,
    )[:hdr_len]
    assert len(prose_ids) == hdr_len, f"Expected {hdr_len}, got {len(prose_ids)}"
    print(f"[ablation] Dummy prose len={len(prose_ids)}: {tok.decode(prose_ids)!r}", flush=True)

    conditions = [
        ("native_19tok_header", header_ids, True),
        ("dummy_prose_19tok", prose_ids, True),
        ("bos_only_1tok", [header_ids[0]], True),
        ("raw_no_enc_header", [], True),
        ("raw_no_any_header", [], False),
    ]

    tasks = ["niah_single_2", "qa_1"]
    n_samples = 10
    length = 16384

    results: dict[str, Any] = {
        "header_len": hdr_len,
        "header_text": tok.decode(header_ids),
        "dummy_prose_text": tok.decode(prose_ids),
        "tasks": {},
    }

    for task in tasks:
        samples = generate_ruler_dataset([task], [length], n_per_cell=n_samples, seed=42, tokenizer=tok)
        results["tasks"][task] = {}
        for cond_name, prefix_ids, mount_hdr in conditions:
            t0 = time.perf_counter()
            scores: list[float] = []
            refusals = 0
            records = []
            for s in samples:
                slots = encode_chunks_with_prefix(lm, tok, s.chunks, prefix_ids, qsa_layers)
                _, q_suffix_ids = get_qsa10_header_and_query_ids(
                    tok, SYSTEM_PROMPT, [{"role": "user", "content": s.query}], reasoning_effort="off"
                )
                if mount_hdr:
                    cache, M, _, _ = mount_qsa10_direct(lm, header_packed, slots, qsa_layers)
                else:
                    cache, M, _, _ = mount_qsa10_direct(lm, slots[0]["q4_kv"], slots[1:], qsa_layers)
                pred, _, _, _ = _qwen4_prefill_and_decode(
                    lm, lm_head, tok, cache, M, q_suffix_ids, max_new_tokens=96
                )
                del cache
                torch.cuda.empty_cache()

                sc = float(score_ruler_sample(s, pred)["score"])
                ref = is_refusal(pred)
                scores.append(sc)
                refusals += int(ref)
                records.append({
                    "id": s.sample_id,
                    "score": sc,
                    "refusal": ref,
                    "pred": pred[:140],
                    "gold": s.answers,
                })
            dt = time.perf_counter() - t0
            mean_sc = sum(scores) / len(scores)
            summary = {
                "mean_score": round(mean_sc, 4),
                "n_exact": sum(1 for x in scores if x >= 0.999),
                "n_total": len(scores),
                "refusals": refusals,
                "elapsed_s": round(dt, 1),
                "records": records,
            }
            results["tasks"][task][cond_name] = summary
            print(
                f"[{task} @16k | {cond_name:20s}] score={mean_sc:.3f} "
                f"({summary['n_exact']}/{summary['n_total']}) refusals={refusals}/{len(scores)} ({dt:.1f}s)",
                flush=True,
            )

    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
