#!/usr/bin/env python3
"""benchmarks/eval_nolima_matched_prompt.py — Symmetric matched-prompt control on
NoLiMa-Hard@16k (n=25, seed=42, Qwen4-35B-A3B-FP8).

Directly isolates the effect of 0-DeltaNet independent QSA-10 encoding from the
chat-template role / abstention-directive asymmetry between `Qwen4StockBackend`
(context in user turn, SYSTEM_PROMPT with no abstention clause) and
`Qwen4QSA10Backend` (context in system turn + "If the context does not contain
the answer, say so clearly.").

Evaluates 3 matched arms on the exact 25 NoLiMa-Hard@16k samples (seed=42):
  1. qsa_direct_matched_user_off : QSA-10 Direct using Stock's EXACT user-turn
     prompt template (NO abstention directive), effort=off, max_new=64.
  2. qsa_direct_matched_user_low : Same matched user-turn QSA-10 Direct under
     effort=low, max_new=256.
  3. stock_qsa_sys_abstain_off   : Stock sequential using QSA-10's EXACT
     system-turn "Context:\n..." + abstention directive, effort=off, max_new=64.

Saves incrementally to `results/paper_bench/nolima_matched_prompt_16k_n25.json`.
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps"))

import torch

from apps.qwen4_qsa10_engine import (
    SENTINEL,
    encode_ids_qsa10,
    encode_nibble_chunk_with_sink,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
    pack_qsa10_raw,
)
from benchmarks.backends import SYSTEM_PROMPT, _qwen4_prefill_and_decode
from benchmarks.nolima_tasks import generate_nolima_dataset, score_nolima_sample


def get_matched_user_header_and_query_ids(
    tok,
    base_sys: str,
    query: str,
    reasoning_effort: str = "off",
) -> tuple[list[int], list[int]]:
    """Split Stock's EXACT user-turn chat template (NO abstention directive) at SENTINEL."""
    msgs = [
        {"role": "system", "content": base_sys},
        {"role": "user", "content": f"{SENTINEL}\n\n{query}"},
    ]
    full = tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    if not isinstance(full, list):
        full = full["input_ids"]
    sent_ids = tok(SENTINEL, add_special_tokens=False).input_ids
    n = len(sent_ids)
    idx = -1
    for i in range(len(full) - n + 1):
        if full[i : i + n] == sent_ids:
            idx = i
            break
    if idx < 0:
        raise RuntimeError(f"Could not locate sentinel {sent_ids} in matched user template")
    return full[:idx], full[idx + n :]


@torch.no_grad()
def run_stock_custom_ids(lm, lm_head, tok, ids: list[int], max_new_tokens: int = 64) -> tuple[str, int]:
    from transformers import DynamicCache

    device = torch.device("cuda")
    cache = DynamicCache(config=lm.config)
    n_ctx = len(ids)
    split_at = max(1, n_ctx - 64)
    step = 1024
    cur = 0
    while cur < split_at:
        end = min(cur + step, split_at)
        chunk = torch.tensor([ids[cur:end]], device=device, dtype=torch.long)
        pos = torch.arange(cur, end, device=device, dtype=torch.long).view(1, 1, end - cur).expand(3, 1, end - cur)
        lm(input_ids=chunk, position_ids=pos, past_key_values=cache, use_cache=True)
        cur = end
        if cur < split_at:
            time.sleep(0.3)
    text, _, _, n_gen = _qwen4_prefill_and_decode(
        lm, lm_head, tok, cache, split_at, ids[split_at:], max_new_tokens=max_new_tokens
    )
    del cache
    torch.cuda.empty_cache()
    return text, n_gen


def main() -> None:
    t_all = time.time()
    out_dir = ROOT / "results" / "paper_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "nolima_matched_prompt_16k_n25.json"

    bundle = load_qwen4_qsa10()
    lm, lm_head, tok = bundle["lm"], bundle["lm_head"], bundle["tok"]
    qsa_layers = bundle["qsa_layers"]

    samples = generate_nolima_dataset(
        lengths=[16384], n_per_length=25, subset="hard", seed=42, chunk_tokens=2048, tokenizer=tok
    )
    print(f"[Dataset] Loaded {len(samples)} NoLiMa-Hard@16k samples", flush=True)

    # Pre-encode separate matched user-turn headers for effort=off and effort=low
    # (Qwen4 chat template injects a reasoning-effort directive into the system header)
    hdr_user_off, _ = get_matched_user_header_and_query_ids(tok, SYSTEM_PROMPT, "placeholder", "off")
    hdr_user_low, _ = get_matched_user_header_and_query_ids(tok, SYSTEM_PROMPT, "placeholder", "low")
    hdr_raw_off, _ = encode_ids_qsa10(lm, hdr_user_off, qsa_layers)
    hdr_user_packed_off = pack_qsa10_raw(hdr_raw_off, qsa_layers)
    hdr_raw_low, _ = encode_ids_qsa10(lm, hdr_user_low, qsa_layers)
    hdr_user_packed_low = pack_qsa10_raw(hdr_raw_low, qsa_layers)
    print(f"[Header] Matched user-turn headers: off={len(hdr_user_off)} tok, low={len(hdr_user_low)} tok", flush=True)

    qsa_off_recs: list[dict[str, Any]] = []
    qsa_low_recs: list[dict[str, Any]] = []
    stock_sys_recs: list[dict[str, Any]] = []

    def save_progress() -> None:
        def summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(recs)
            hits = sum(int(r["exact"]) for r in recs)
            return {
                "n": n,
                "hits": hits,
                "mean_score": round(hits / max(1, n), 4),
                "records": recs,
            }

        payload = {
            "task": "nolima_hard@16384",
            "n": len(samples),
            "seed": 42,
            "matched_user_header_len_off": len(hdr_user_off),
            "matched_user_header_len_low": len(hdr_user_low),
            "arms": {
                "qsa_direct_matched_user_off": summarize(qsa_off_recs),
                "qsa_direct_matched_user_low": summarize(qsa_low_recs),
                "stock_qsa_sys_abstain_off": summarize(stock_sys_recs),
            },
            "wall_s": round(time.time() - t_all, 1),
        }
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Part A: QSA-Direct with Stock's EXACT user-turn template (both effort=off & effort=low per sample)
    t_qsa = time.perf_counter()
    for idx, sample in enumerate(samples):
        # Encode chunks once using matched user-turn header as throwaway sink
        slots = []
        for ci, ch in enumerate(sample.chunks):
            ch_ids = tok.encode(ch + "\n\n", add_special_tokens=False)
            if not ch_ids:
                continue
            q4_kv, _ = encode_nibble_chunk_with_sink(lm, ch_ids, hdr_user_off, qsa_layers)
            slots.append({"id": f"chunk_{ci:04d}", "q4_kv": q4_kv, "n_tok": len(ch_ids)})
            if ci + 1 < len(sample.chunks):
                time.sleep(0.15)

        # effort=off (max_new=64)
        _, q_suf_off = get_matched_user_header_and_query_ids(tok, SYSTEM_PROMPT, sample.query, "off")
        cache, M, _, _ = mount_qsa10_direct(lm, hdr_user_packed_off, slots, qsa_layers)
        pred_off, _, _, ngen_off = _qwen4_prefill_and_decode(
            lm, lm_head, tok, cache, M, q_suf_off, max_new_tokens=64
        )
        del cache
        torch.cuda.empty_cache()
        sc_off = score_nolima_sample(sample, pred_off)
        qsa_off_recs.append({
            "sample_id": sample.sample_id,
            "exact": sc_off["exact"],
            "score": sc_off["score"],
            "n_gen": ngen_off,
            "prediction": pred_off,
            "expected": sample.answers,
        })

        # effort=low (max_new=256)
        _, q_suf_low = get_matched_user_header_and_query_ids(tok, SYSTEM_PROMPT, sample.query, "low")
        cache, M, _, _ = mount_qsa10_direct(lm, hdr_user_packed_low, slots, qsa_layers)
        pred_low, _, _, ngen_low = _qwen4_prefill_and_decode(
            lm, lm_head, tok, cache, M, q_suf_low, max_new_tokens=256
        )
        del cache
        del slots
        gc.collect()
        torch.cuda.empty_cache()
        sc_low = score_nolima_sample(sample, pred_low)
        qsa_low_recs.append({
            "sample_id": sample.sample_id,
            "exact": sc_low["exact"],
            "score": sc_low["score"],
            "n_gen": ngen_low,
            "prediction": pred_low,
            "expected": sample.answers,
        })

        h_off = sum(int(r["exact"]) for r in qsa_off_recs)
        h_low = sum(int(r["exact"]) for r in qsa_low_recs)
        print(
            f"  [QSA matched {idx+1:2d}/25] off={int(sc_off['exact'])} ({h_off}/{idx+1}) | "
            f"low={int(sc_low['exact'])} ({h_low}/{idx+1}) | pred_off={pred_off[:60]!r}",
            flush=True,
        )
        save_progress()
        time.sleep(0.8)

    print(f"[Part A QSA matched] Done in {time.perf_counter() - t_qsa:.1f}s", flush=True)

    # Part B: Stock sequential with QSA-10's EXACT system-turn Context + abstention directive (effort=off)
    t_stk = time.perf_counter()
    for idx, sample in enumerate(samples):
        qsa_hdr, qsa_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": sample.query}], reasoning_effort="off"
        )
        ctx_ids = tok.encode(sample.context + "\n\n", add_special_tokens=False)
        full_ids = list(qsa_hdr) + ctx_ids + list(qsa_suf)
        pred_stk, ngen_stk = run_stock_custom_ids(lm, lm_head, tok, full_ids, max_new_tokens=64)
        sc_stk = score_nolima_sample(sample, pred_stk)
        stock_sys_recs.append({
            "sample_id": sample.sample_id,
            "exact": sc_stk["exact"],
            "score": sc_stk["score"],
            "n_gen": ngen_stk,
            "prediction": pred_stk,
            "expected": sample.answers,
        })
        h_stk = sum(int(r["exact"]) for r in stock_sys_recs)
        print(
            f"  [Stock QSA-sys {idx+1:2d}/25] off={int(sc_stk['exact'])} ({h_stk}/{idx+1}) | "
            f"pred={pred_stk[:60]!r}",
            flush=True,
        )
        save_progress()
        time.sleep(1.0)

    print(f"[Part B Stock QSA-sys] Done in {time.perf_counter() - t_stk:.1f}s", flush=True)
    print(f"\n[Done] Wrote {out_file} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
