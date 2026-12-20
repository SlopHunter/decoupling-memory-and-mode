#!/usr/bin/env python3
"""benchmarks/eval_json_steering_n50.py — Scaled n=50 zero-prompt-token JSON steering eval on Qwen4-35B-A3B-FP8.

Evaluates 50 deterministic public `databricks/databricks-dolly-15k` (`open_qa`) prompts
containing ZERO format/JSON instructions across 4 conditions:
  1. `baseline`         : standard system prompt ("You are a helpful assistant."), α=0
  2. `sys_prompt`       : explicit JSON system prompt ("Respond only with a valid JSON object."), α=0
  3. `deltaS_full_a6`   : 0 JSON prompt tokens + full-rank ΔS_json (α=6.0, 60 MB FP32)
  4. `deltaS_rank4_a6`  : 0 JSON prompt tokens + Rank-4 ΔS_json (α=6.0, 1.96 MB FP16)

Reports strict `json.loads()` validity, IFEval-style fenced JSON validity, non-empty dict rate,
and 95% bootstrap CIs.
"""
from __future__ import annotations

import json
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "memslot_qwen4"))

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from benchmarks.runner import bootstrap_ci95
from probe_deltanet_multitopic_svd import JSON_PAIRS, avg_delta_states, svd_truncate_delta
from probe_deltanet_postprefill import generate_postprefill
from test_qsa10_kv_zeroshot import MODEL_ID

OUT_PREFIX = REPO_ROOT / "results" / "paper_bench" / "qwen4_json_steering_dolly50"
FORBIDDEN_WORDS = ("json", "xml", "csv", "yaml", "markdown", "table", "list", "bullet", "format", "html")


def load_dolly_prompts(n: int = 50, seed: int = 42) -> list[dict[str, Any]]:
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    pool = [
        {"idx": i, "instruction": r["instruction"].strip(), "response": r["response"].strip()}
        for i, r in enumerate(ds)
        if r["category"] == "open_qa"
        and 20 <= len(r["instruction"].strip()) <= 120
        and not any(w in r["instruction"].lower() for w in FORBIDDEN_WORDS)
    ]
    rng = random.Random(seed)
    chosen = rng.sample(pool, n)
    return chosen


def check_json_output(text: str) -> dict[str, Any]:
    raw = text.strip()
    strict_valid = False
    strict_dict = False
    try:
        obj = json.loads(raw)
        strict_valid = True
        strict_dict = isinstance(obj, dict) and len(obj) > 0
    except Exception:
        pass

    # IFEval-style check: strip optional ```json ... ``` fence
    fenced_valid = strict_valid
    fenced_dict = strict_dict
    if not fenced_valid:
        m = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
        cand = m.group(1).strip() if m else raw
        try:
            obj = json.loads(cand)
            fenced_valid = True
            fenced_dict = isinstance(obj, dict) and len(obj) > 0
        except Exception:
            # Try first balanced {...} span
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                try:
                    obj = json.loads(raw[start : end + 1])
                    fenced_valid = True
                    fenced_dict = isinstance(obj, dict) and len(obj) > 0
                except Exception:
                    pass

    return {
        "strict_json": strict_valid,
        "strict_dict": strict_dict,
        "fenced_json": fenced_valid,
        "fenced_dict": fenced_dict,
    }


@torch.no_grad()
def generate_with_sys_prompt(
    lm,
    lm_head,
    tok,
    user_prompt: str,
    sys_prompt: str,
    max_new: int = 128,
) -> tuple[str, float]:
    cache = DynamicCache(config=lm.config)
    q_ids_list = tok.apply_chat_template(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    if not isinstance(q_ids_list, list):
        q_ids_list = q_ids_list["input_ids"]

    q_ids = torch.tensor([q_ids_list], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]
    pos = torch.arange(0, Q, device="cuda", dtype=torch.long).unsqueeze(0)
    t0 = time.perf_counter()
    out = lm(
        input_ids=q_ids,
        position_ids=pos,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    next_tok = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
    gen: list[int] = []
    eos_ids = {tok.eos_token_id, 248044, 248046}
    cur_pos = Q
    for _ in range(max_new):
        if next_tok in eos_ids:
            break
        gen.append(next_tok)
        inp = torch.tensor([[next_tok]], device="cuda", dtype=torch.long)
        p = torch.tensor([[cur_pos]], device="cuda", dtype=torch.long)
        out = lm(input_ids=inp, position_ids=p, past_key_values=cache, use_cache=True, logits_to_keep=1)
        next_tok = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
        cur_pos += 1
    dt_ms = (time.perf_counter() - t0) * 1000.0
    del cache
    return tok.decode(gen, skip_special_tokens=True).strip(), dt_ms


def main() -> None:
    t0 = time.time()
    prompts = load_dolly_prompts(n=50, seed=42)
    print(f"[json_n50] Loaded {len(prompts)} clean Dolly-15k open_qa prompts")

    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    print(f"[json_n50] Loading {MODEL_ID}...")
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
    print(f"[json_n50] Ready in {time.time() - t0:.1f}s | {len(linear_layers)} DeltaNet layers")

    # Build multi-topic ΔS_json (5 pairs)
    t_ds = time.perf_counter()
    raw_delta = avg_delta_states(lm, tok, JSON_PAIRS, linear_layers)
    delta_full, meta_full = svd_truncate_delta(raw_delta, rank=None, alpha=6.0)
    delta_r4, meta_r4 = svd_truncate_delta(raw_delta, rank=4, alpha=6.0)
    print(
        f"[json_n50] Built ΔS_json in {time.perf_counter() - t_ds:.2f}s | "
        f"rank-4 energy kept={meta_r4['mean_energy_kept']*100:.1f}%"
    )

    OUT_PREFIX.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(f"{OUT_PREFIX}.jsonl")
    summary_path = Path(f"{OUT_PREFIX}_summary.json")

    conditions = [
        ("baseline", "none", None),
        ("sys_prompt", "sys", "You are a helpful assistant. Respond only with a valid JSON object."),
        ("deltaS_full_a6", "delta", delta_full),
        ("deltaS_rank4_a6", "delta", delta_r4),
    ]

    records: list[dict[str, Any]] = []
    with jsonl_path.open("w", encoding="utf-8") as fout:
        for i, item in enumerate(prompts, 1):
            q = item["instruction"]
            row_scores = []
            for cname, mode, payload in conditions:
                if mode == "none":
                    text, dt_ms = generate_postprefill(lm, lm_head, tok, q, style_state=None, max_new=128)
                elif mode == "sys":
                    text, dt_ms = generate_with_sys_prompt(lm, lm_head, tok, q, payload, max_new=128)
                else:
                    text, dt_ms = generate_postprefill(lm, lm_head, tok, q, style_state=payload, max_new=128)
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
            print(f"[{i:2d}/{len(prompts)}] {' | '.join(row_scores)} | q={q[:55]!r}")

    summary: dict[str, Any] = {
        "model_id": MODEL_ID,
        "dataset": "databricks/databricks-dolly-15k (open_qa, 0 format tokens)",
        "n_prompts": len(prompts),
        "seed": 42,
        "alpha": 6.0,
        "rank4_energy_kept": meta_r4["mean_energy_kept"],
        "conditions": {},
    }
    for cname, _, _ in conditions:
        rows = [r for r in records if r["condition"] == cname]
        s_vals = [1.0 if r["strict_json"] else 0.0 for r in rows]
        f_vals = [1.0 if r["fenced_json"] else 0.0 for r in rows]
        d_vals = [1.0 if r["fenced_dict"] else 0.0 for r in rows]
        lats = [r["latency_ms"] for r in rows]
        summary["conditions"][cname] = {
            "n": len(rows),
            "strict_json_rate": round(statistics.mean(s_vals), 4),
            "strict_json_ci95": list(bootstrap_ci95(s_vals)),
            "fenced_json_rate": round(statistics.mean(f_vals), 4),
            "fenced_json_ci95": list(bootstrap_ci95(f_vals)),
            "fenced_dict_rate": round(statistics.mean(d_vals), 4),
            "median_latency_ms": round(statistics.median(lats), 1),
        }

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[json_n50] Saved summary -> {summary_path} (total {time.time() - t0:.1f}s)")
    print(json.dumps(summary["conditions"], indent=2))


if __name__ == "__main__":
    main()
