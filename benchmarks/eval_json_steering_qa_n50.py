#!/usr/bin/env python3
"""benchmarks/eval_json_steering_qa_n50.py — QA-matched ΔS_json + norm-matched Rank-4 eval on Dolly-15k (n=50).

Tests whether matching the contrast-pair distribution to open-ended QA
(`user: Q -> assistant: {"answer": ...}` vs `user: Q -> assistant: prose`) and
fixing truncation (`max_new=256`) + Rank-4 Frobenius norm matching closes the gap
on the exact same 50 Dolly-15k `open_qa` prompts (`seed=42`, 0 JSON prompt tokens).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from benchmarks.eval_json_steering_n50 import (
    check_json_output,
    generate_with_sys_prompt,
    load_dolly_prompts,
)
from benchmarks.runner import bootstrap_ci95
from probe_deltanet_postprefill import generate_postprefill
from test_qsa10_kv_zeroshot import MODEL_ID

OUT_PREFIX = REPO_ROOT / "results" / "paper_bench" / "qwen4_json_steering_qa_dolly50"

# 5 diverse QA-matched contrast pairs (pos = clean JSON object, neg = plain prose)
QA_JSON_PAIRS = [
    (
        "What is the capital of France and what currency does it use?",
        '{"answer": "Paris", "currency": "Euro", "country": "France"}',
        "The capital of France is Paris, and its official currency is the Euro.",
    ),
    (
        "Why do leaves change color in the autumn?",
        '{"answer": "Shorter days and cooler temperatures stop chlorophyll production, revealing yellow and orange pigments.", "key_pigment": "chlorophyll"}',
        "Leaves change color in autumn because shorter days and cooler temperatures cause trees to stop producing chlorophyll, revealing underlying yellow and orange pigments.",
    ),
    (
        "Who wrote the novel Dune and when was it published?",
        '{"author": "Frank Herbert", "title": "Dune", "year": 1965}',
        "The science fiction novel Dune was written by Frank Herbert and published in 1965.",
    ),
    (
        "How does a refrigerator keep food cold?",
        '{"answer": "It circulates a refrigerant that absorbs heat inside the fridge as it evaporates and releases that heat outside when compressed and condensed."}',
        "A refrigerator keeps food cold by circulating a refrigerant through coils; the fluid absorbs heat from inside the compartment as it evaporates and releases that heat outside when compressed.",
    ),
    (
        "What is the chemical symbol and atomic number of gold?",
        '{"element": "Gold", "symbol": "Au", "atomic_number": 79}',
        "Gold has the chemical symbol Au and an atomic number of 79.",
    ),
]

# 3 tiny held-out dev prompts (not in Dolly-15k) for α selection
DEV_PROMPTS = [
    "Why is the sky blue?",
    "Who invented the telephone?",
    "How do airplanes stay in the air?",
]


@torch.no_grad()
def encode_qa_open_turn(
    lm, tok, user_q: str, assistant_a: str, linear_layers: list[int]
) -> dict[int, torch.Tensor]:
    """Encode (system + user_q + open assistant_a) and return DeltaNet recurrent states."""
    prefix = tok.apply_chat_template(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": user_q},
        ],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    full_text = prefix + assistant_a
    ids = tok.encode(full_text, add_special_tokens=False)
    inp = torch.tensor([ids], device="cuda", dtype=torch.long)
    pos = torch.arange(0, len(ids), device="cuda", dtype=torch.long).unsqueeze(0)
    cache = DynamicCache(config=lm.config)
    lm(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
    states = {l: cache.get_recurrent_state(l).detach().clone() for l in linear_layers}
    del cache
    return states


def build_qa_delta(lm, tok, linear_layers: list[int]) -> dict[int, torch.Tensor]:
    acc = None
    dtype = None
    for q, pos_a, neg_a in QA_JSON_PAIRS:
        sp = encode_qa_open_turn(lm, tok, q, pos_a, linear_layers)
        sn = encode_qa_open_turn(lm, tok, q, neg_a, linear_layers)
        if acc is None:
            dtype = sp[linear_layers[0]].dtype
            acc = {l: (sp[l] - sn[l]).float() for l in linear_layers}
        else:
            for l in linear_layers:
                acc[l] += (sp[l] - sn[l]).float()
    n = float(len(QA_JSON_PAIRS))
    return {l: (acc[l] / n).to(dtype) for l in linear_layers}


@torch.no_grad()
def make_scaled_delta(
    delta: dict[int, torch.Tensor],
    rank: int | None,
    alpha: float,
    norm_match: bool = False,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    out = {}
    energy_ratios = []
    for l, t in delta.items():
        if rank is None:
            out[l] = (t.float() * alpha).to(t.dtype)
            continue
        tf = t.float()
        U, S, Vh = torch.linalg.svd(tf, full_matrices=False)
        k = min(rank, S.shape[-1])
        tot_e = (S ** 2).sum(dim=-1).clamp_min(1e-12)
        kept_e = (S[..., :k] ** 2).sum(dim=-1)
        er = float((kept_e / tot_e).mean().item())
        energy_ratios.append(er)
        rec = (U[..., :k] * S[..., :k].unsqueeze(-2)) @ Vh[..., :k, :]
        if norm_match:
            # Match per-layer Frobenius norm to full-rank ΔS
            scale = (tf.norm() / rec.norm().clamp_min(1e-12)).item()
            rec = rec * scale
        out[l] = (rec * alpha).to(t.dtype)
    mean_er = sum(energy_ratios) / max(1, len(energy_ratios)) if energy_ratios else 1.0
    return out, {"mean_energy_kept": round(mean_er, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out", type=str, default=str(OUT_PREFIX))
    args = ap.parse_args()
    out_prefix = Path(args.out)
    max_new = args.max_new_tokens

    t0 = time.time()
    prompts = load_dolly_prompts(n=50, seed=42)
    print(f"[json_qa_n50] Loaded {len(prompts)} Dolly-15k open_qa prompts (identical seed=42 set)")

    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    print(f"[json_qa_n50] Loading {MODEL_ID}...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype="auto",
        device_map="cuda",
        trust_remote_code=True,
    ).eval()
    lm = model.model.language_model
    lm_head = model.lm_head
    linear_layers = [i for i, t in enumerate(lm.config.layer_types) if t == "linear_attention"]
    print(f"[json_qa_n50] Ready in {time.time() - t0:.1f}s | {len(linear_layers)} DeltaNet layers")

    raw_delta = build_qa_delta(lm, tok, linear_layers)
    mean_frob = sum(t.float().norm().item() for t in raw_delta.values()) / len(raw_delta)
    _, r4_meta = make_scaled_delta(raw_delta, rank=4, alpha=1.0, norm_match=False)
    print(
        f"[json_qa_n50] Built QA-matched ΔS_json | mean ||ΔS||_F={mean_frob:.3f} | "
        f"Rank-4 energy kept={r4_meta['mean_energy_kept']*100:.1f}%"
    )

    # Quick dev calibration on 3 held-out prompts (NOT in Dolly-15k)
    best_alpha = 6.0
    best_hits = -1
    for cand_a in (4.0, 6.0, 8.0):
        d_cand, _ = make_scaled_delta(raw_delta, rank=None, alpha=cand_a)
        hits = 0
        for dp in DEV_PROMPTS:
            txt, _ = generate_postprefill(lm, lm_head, tok, dp, style_state=d_cand, max_new=128)
            chk = check_json_output(txt)
            hits += int(chk["fenced_json"])
        print(f"  [dev α={cand_a}] fenced_json={hits}/{len(DEV_PROMPTS)}")
        if hits > best_hits:
            best_hits = hits
            best_alpha = cand_a
    print(f"[json_qa_n50] Selected α={best_alpha} from held-out dev calibration")

    delta_full, _ = make_scaled_delta(raw_delta, rank=None, alpha=best_alpha)
    delta_r4_norm, _ = make_scaled_delta(raw_delta, rank=4, alpha=best_alpha, norm_match=True)

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(f"{out_prefix}.jsonl")
    summary_path = Path(f"{out_prefix}_summary.json")

    conditions = [
        (f"sys_prompt_{max_new}", "sys", "You are a helpful assistant. Respond only with a valid JSON object."),
        (f"deltaS_qa_full_a{best_alpha:g}", "delta", delta_full),
        (f"deltaS_qa_rank4_norm_a{best_alpha:g}", "delta", delta_r4_norm),
    ]

    records: list[dict[str, Any]] = []
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for i, item in enumerate(prompts, 1):
            q = item["instruction"]
            row_scores = []
            for cname, mode, payload in conditions:
                if mode == "sys":
                    text, dt_ms = generate_with_sys_prompt(lm, lm_head, tok, q, payload, max_new=max_new)
                else:
                    text, dt_ms = generate_postprefill(lm, lm_head, tok, q, style_state=payload, max_new=max_new)
                chk = check_json_output(text)
                rec = {
                    "prompt_idx": i - 1,
                    "dolly_idx": item["idx"],
                    "prompt": q,
                    "condition": cname,
                    "output": text,
                    "latency_ms": round(dt_ms, 1),
                    **chk,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                records.append(rec)
                row_scores.append(f"{cname}={int(chk['strict_json'])}/{int(chk['fenced_json'])}")
            print(f"[{i:2d}/{len(prompts)}] {' | '.join(row_scores)} | q={q[:50]!r}")

    summary: dict[str, Any] = {
        "model_id": MODEL_ID,
        "dataset": "databricks/databricks-dolly-15k (open_qa, 0 format tokens, identical seed=42)",
        "n_prompts": len(prompts),
        "seed": 42,
        "max_new_tokens": max_new,
        "selected_alpha": best_alpha,
        "qa_delta_mean_frob": round(mean_frob, 4),
        "rank4_energy_kept": r4_meta["mean_energy_kept"],
        "conditions": {},
    }
    for cname, _, _ in conditions:
        rows = [r for r in records if r["condition"] == cname]
        s_vals = [1.0 if r["strict_json"] else 0.0 for r in rows]
        f_vals = [1.0 if r["fenced_json"] else 0.0 for r in rows]
        d_vals = [1.0 if r["fenced_dict"] else 0.0 for r in rows]
        starts_brace = sum(
            1 for r in rows if r["output"].lstrip().startswith(("{", "```json", "```JSON"))
        )
        summary["conditions"][cname] = {
            "n": len(rows),
            "strict_json_rate": round(statistics.mean(s_vals), 4),
            "strict_json_ci95": list(bootstrap_ci95(s_vals)),
            "fenced_json_rate": round(statistics.mean(f_vals), 4),
            "fenced_json_ci95": list(bootstrap_ci95(f_vals)),
            "fenced_dict_rate": round(statistics.mean(d_vals), 4),
            "starts_json_rate": round(starts_brace / len(rows), 4),
        }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[json_qa_n50] Saved summary -> {summary_path} (total {time.time() - t0:.1f}s)")
    print(json.dumps(summary["conditions"], indent=2))


if __name__ == "__main__":
    main()
