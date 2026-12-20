#!/usr/bin/env python3
"""benchmarks/runner.py — Paper-grade CLI runner for RULER & NoLiMa benchmarks.

Features:
  - Deterministic seeded task generation (RULER 4k..2M+, NoLiMa)
  - Crash-safe append-only JSONL logging + `--resume`
  - Aggregated summary JSON with mean score, exact match, bootstrap 95% CI,
    median mount/TTFT/decode throughput, peak VRAM, and needle-chunk recall
  - `--dry-run` mode to verify sample generation & chunking without loading GPU models

Example:
  python3 -m benchmarks.runner \\
    --suite ruler --backend qwen4_qsa10_paged \\
    --tasks niah_single_2 niah_multikey_2 niah_multivalue vt cwe fwe qa_1 qa_2 \\
    --lengths 16384 65536 131072 --n 10 --out results/paper_bench/qwen4_paged_pilot
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.nolima_tasks import generate_nolima_dataset, score_nolima_sample
from benchmarks.ruler_tasks import (
    RULER_TASK_REGISTRY,
    BenchmarkSample,
    generate_ruler_dataset,
    score_ruler_sample,
)


def bootstrap_ci95(values: list[float], n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return (round(lo, 4), round(hi, 4))


def _wait_for_gpu_temp(limit_c: int = 82, resume_c: int = 76) -> None:
    """Pause between samples if GB10 GPU temp approaches thermal-soak threshold."""
    if limit_c <= 0:
        return
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        temp = int(out.splitlines()[0].strip())
    except Exception:
        return
    if temp < limit_c:
        return
    print(f"[thermal-guard] GPU temp={temp}C >= {limit_c}C — cooling down to <= {resume_c}C...", flush=True)
    while temp > resume_c:
        time.sleep(15.0)
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            temp = int(out.splitlines()[0].strip())
        except Exception:
            break
    print(f"[thermal-guard] Resuming at GPU temp={temp}C", flush=True)


def build_backend(args):
    from benchmarks.backends import (
        ExternalRAGBackend,
        GenericHFBackend,
        Qwen4QSA10Backend,
        Qwen4StockBackend,
    )

    b = args.backend
    if b == "qwen4_stock":
        return Qwen4StockBackend(model_id=args.model, l12_scale=None, reasoning_effort=args.effort)
    if b == "qwen4_l12_rescue":
        return Qwen4StockBackend(model_id=args.model, l12_scale=args.l12_scale, reasoning_effort=args.effort)
    if b == "qwen4_stock_multi":
        return Qwen4StockBackend(
            model_id=args.model,
            l12_scale=args.l12_scale,
            reasoning_effort=args.effort,
            multi_modes=True,
        )
    if b in ("qwen4_qsa10_direct", "qwen4_qsa10_paged", "qwen4_qsa10_debiased", "qwen4_qsa10_multi"):
        mode = b.replace("qwen4_qsa10_", "")
        return Qwen4QSA10Backend(
            mode=mode,
            model_id=args.model,
            reasoning_effort=args.effort,
            top_windows=args.top_windows,
            pad_neighbors=args.pad_neighbors,
            window_tokens=args.window_tokens,
            top_slots_debiased=args.top_slots,
            multi_modes=tuple(args.qsa_modes),
        )
    if b == "rag_ext_qwen4":
        base = Qwen4StockBackend(model_id=args.model, l12_scale=None, reasoning_effort=args.effort)
        return ExternalRAGBackend(
            base,
            embed_model_id=args.embed_model,
            top_k=args.rag_top_k,
            retriever_mode=args.rag_mode,
            rag_subchunk_words=args.rag_subchunk_words,
        )
    if b == "rag_ext_hf":
        base = GenericHFBackend(model_id=args.model, zero_recurrent_state=False)
        return ExternalRAGBackend(base, embed_model_id=args.embed_model, top_k=args.rag_top_k)
    if b == "hf_stock":
        return GenericHFBackend(model_id=args.model, zero_recurrent_state=False)
    if b == "hf_zero_state":
        return GenericHFBackend(model_id=args.model, zero_recurrent_state=True)
    raise ValueError(f"Unknown backend: {b}")


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[str, list[dict[str, Any]]] = {}
    multi_backends = len({r.get("backend", "") for r in records}) > 1
    for r in records:
        prefix = f"{r['backend']}|" if multi_backends else ""
        key = f"{prefix}{r['task']}@{r['target_length']}"
        by_cell.setdefault(key, []).append(r)

    summary: dict[str, Any] = {"total_samples": len(records), "cells": {}}
    for key, rows in sorted(by_cell.items()):
        scores = [r["score"] for r in rows]
        exacts = [1.0 if r["exact"] else 0.0 for r in rows]
        ttfts = [r["ttft_ms"] for r in rows]
        mounts = [r["mount_ms"] for r in rows]
        decs = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] > 0]
        vrams = [r["peak_vram_gb"] for r in rows]
        recalls = [
            r["meta"]["needle_chunk_recall"]
            for r in rows
            if isinstance(r.get("meta"), dict) and r["meta"].get("needle_chunk_recall") is not None
        ]
        win_recalls = [
            r["meta"]["needle_window_recall"]
            for r in rows
            if isinstance(r.get("meta"), dict) and r["meta"].get("needle_window_recall") is not None
        ]
        summary["cells"][key] = {
            "n": len(rows),
            "mean_score": round(statistics.mean(scores), 4),
            "ci95": list(bootstrap_ci95(scores)),
            "exact_rate": round(statistics.mean(exacts), 4),
            "median_mount_ms": round(statistics.median(mounts), 1),
            "median_ttft_ms": round(statistics.median(ttfts), 1),
            "median_decode_tok_s": round(statistics.median(decs), 2) if decs else 0.0,
            "max_vram_gb": round(max(vrams), 3) if vrams else 0.0,
            "mean_needle_chunk_recall": round(statistics.mean(recalls), 4) if recalls else None,
            "mean_needle_window_recall": round(statistics.mean(win_recalls), 4) if win_recalls else None,
        }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Paper-grade RULER & NoLiMa benchmark runner")
    p.add_argument("--suite", choices=["ruler", "nolima"], default="ruler")
    p.add_argument(
        "--backend",
        choices=[
            "qwen4_stock",
            "qwen4_l12_rescue",
            "qwen4_stock_multi",
            "qwen4_qsa10_direct",
            "qwen4_qsa10_paged",
            "qwen4_qsa10_debiased",
            "qwen4_qsa10_multi",
            "rag_ext_qwen4",
            "rag_ext_hf",
            "hf_stock",
            "hf_zero_state",
        ],
        default="qwen4_qsa10_paged",
    )
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-0.6B")
    p.add_argument("--tasks", nargs="+", default=["niah_single_2", "niah_multikey_2", "niah_multivalue", "vt", "cwe", "fwe"])
    p.add_argument("--nolima-subset", default="hard")
    p.add_argument("--lengths", nargs="+", type=int, default=[16384, 65536, 131072])
    p.add_argument("--n", type=int, default=10, help="Samples per (task, length) cell")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk-tokens", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=96)
    p.add_argument("--effort", default="off", choices=["off", "low", "high", "xhigh"])
    p.add_argument("--l12-scale", type=float, default=0.25)
    p.add_argument("--top-windows", type=int, default=48)
    p.add_argument("--pad-neighbors", type=int, default=1)
    p.add_argument("--window-tokens", type=int, default=128)
    p.add_argument("--top-slots", type=int, default=3)
    p.add_argument("--qsa-modes", nargs="+", default=["direct", "paged", "debiased"], choices=["direct", "paged", "debiased"])
    p.add_argument("--temp-limit", type=int, default=82, help="Pause between samples if GPU temp >= this C (0=disable)")
    p.add_argument("--rag-top-k", type=int, default=8)
    p.add_argument("--rag-mode", default="dense", choices=["dense", "bm25"])
    p.add_argument("--rag-subchunk-words", type=int, default=None, help="Optional fine sub-chunk size in words (~192 words = ~256 tok)")
    p.add_argument("--out", default="results/paper_bench/run")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Generate samples & verify stats without loading GPU models")
    args = p.parse_args()

    if args.suite == "ruler":
        samples: list[BenchmarkSample] = generate_ruler_dataset(
            tasks=args.tasks,
            lengths=args.lengths,
            n_per_cell=args.n,
            seed=args.seed,
            chunk_tokens=args.chunk_tokens,
        )
        scorer = score_ruler_sample
    else:
        samples = generate_nolima_dataset(
            lengths=args.lengths,
            n_per_length=args.n,
            subset=args.nolima_subset,
            seed=args.seed,
            chunk_tokens=args.chunk_tokens,
        )
        scorer = score_nolima_sample

    print(f"[runner] Generated {len(samples)} samples for suite={args.suite}")
    if args.dry_run:
        by_cell: dict[str, list[BenchmarkSample]] = {}
        for s in samples:
            by_cell.setdefault(f"{s.task}@{s.target_length}", []).append(s)
        for k, grp in sorted(by_cell.items()):
            avg_chunks = sum(len(x.chunks) for x in grp) / len(grp)
            avg_words = sum(len(x.context.split()) for x in grp) / len(grp)
            has_needle = sum(1 for x in grp if x.needle_chunk_indices)
            print(
                f"  {k:28s}  n={len(grp):2d}  avg_words={avg_words:8.0f}  "
                f"avg_chunks={avg_chunks:5.1f}  needle_chunks_located={has_needle}/{len(grp)}"
            )
        return

    out_prefix = Path(args.out)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(f"{out_prefix}.jsonl")
    summary_path = Path(f"{out_prefix}_summary.json")

    done_samples: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    if args.resume and jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_samples.add(rec["sample_id"])
                    existing_records.append(rec)
        print(f"[runner] Resuming from {jsonl_path}: {len(done_samples)} sample IDs already completed")

    backend = build_backend(args)
    records = list(existing_records)

    try:
        with jsonl_path.open("a" if args.resume else "w", encoding="utf-8") as fout:
            for idx, sample in enumerate(samples, 1):
                if sample.sample_id in done_samples:
                    continue
                _wait_for_gpu_temp(args.temp_limit)
                t0 = time.perf_counter()
                res_map = backend.evaluate_multi(sample, max_new_tokens=args.max_new_tokens)
                wall_s = round(time.perf_counter() - t0, 2)
                for bname, res in res_map.items():
                    grade = scorer(sample, res.prediction)
                    rec = {
                        "sample_id": sample.sample_id,
                        "suite": sample.suite,
                        "task": sample.task,
                        "target_length": sample.target_length,
                        "backend": bname,
                        "model": args.model,
                        "score": grade["score"],
                        "exact": grade["exact"],
                        "matched": grade["matched"],
                        "expected": grade["expected"],
                        "prediction": res.prediction,
                        "mount_ms": round(res.mount_ms, 2),
                        "ttft_ms": round(res.ttft_ms, 2),
                        "decode_tok_s": round(res.decode_tok_s, 2),
                        "peak_vram_gb": res.peak_vram_gb,
                        "mounted_tokens": res.mounted_tokens,
                        "wall_s": wall_s,
                        "meta": {**sample.meta, **res.meta},
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    records.append(rec)
                    print(
                        f"[{idx}/{len(samples)}] {sample.sample_id} [{bname}] | score={rec['score']:.2f} "
                        f"| mount={rec['mount_ms']:.0f}ms ttft={rec['ttft_ms']:.0f}ms "
                        f"| dec={rec['decode_tok_s']:.1f}tok/s | vram={rec['peak_vram_gb']:.1f}GB"
                    )
    finally:
        backend.close()

    summary = summarize_records(records)
    summary["config"] = vars(args)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[runner] Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
