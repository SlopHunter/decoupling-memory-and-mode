#!/usr/bin/env python3
"""probe_qsa10_500k_vs_default.py — Apples-to-apples 502k Token Showdown:
  1. DEFAULT STOCK QWEN4: sequential chunked prefill across ALL 40 layers (30 Gated DeltaNet + 10 QSA BF16)
  2. OURS (QSA-10 INT4-g64 RAW): independent chunks, 0 DeltaNet state, mounted in ~2.7s
  3. OURS (QSA-10 INT4-g64 + 128-TOK WINDOW EVICTION): prefill scans all 502k tokens, then slices live
     QSA-10 cache to top-128 contiguous 128-tok windows (~16.4k tok) ranked by 10-layer indexer hits (no re-RoPE)

All three conditions see the EXACT SAME 502,064-token sequence (168 unique repo files + 4 needles at 0/33/66/100%),
evaluated with max_new=96 (no truncation) + 500k abstention probe (Vault Zephyr-88).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_100k import (
    NEEDLES,
    build_qsa10_cache_from_packed,
    encode_packed_chunk,
    score_answer,
)
from probe_qsa10_500k import (
    collect_500k_haystack_chunks,
    reset_cache_to_base,
)

ABSTENTION_Q = "What are the lead, staging port, and deployment codeword for Vault Zephyr-88?"


def snapshot_linear_states(cache: DynamicCache, qsa_layers: list[int], num_layers: int) -> dict[int, dict]:
    """Snapshot the 30 Gated DeltaNet layers' conv + recurrent states (~63 MB total)."""
    qsa_set = set(qsa_layers)
    snap = {}
    for lidx in range(num_layers):
        if lidx in qsa_set:
            continue
        lay = cache.layers[lidx]
        snap[lidx] = {
            "conv": {k: (v.detach().clone() if v is not None else None) for k, v in lay.conv_states.items()},
            "rec": {k: (v.detach().clone() if v is not None else None) for k, v in lay.recurrent_states.items()},
            "cum": lay.cumulative_length_linear.detach().clone() if lay.cumulative_length_linear is not None else None,
        }
    return snap


def restore_full_cache(cache: DynamicCache, M: int, qsa_layers: list[int], num_layers: int, linear_snap: dict[int, dict]):
    """Restore both the 10 QSA layers (truncated to M) AND the 30 DeltaNet layers from snapshot."""
    qsa_set = set(qsa_layers)
    n_groups = M // 4
    for lidx in range(num_layers):
        lay = cache.layers[lidx]
        if lidx in qsa_set:
            lay.keys = lay.keys[:, :, :M, :]
            lay.values = lay.values[:, :, :M, :]
            if "indexer" in lay.compressed_states:
                lay.compressed_states["indexer"] = lay.compressed_states["indexer"][:, :n_groups, :]
            if "indexer" in lay.compression_tails:
                lay.compression_tails["indexer"].zero_()
            lay.compression_history.clear()
        else:
            s = linear_snap[lidx]
            for k, v in s["conv"].items():
                if v is not None and lay.conv_states.get(k) is not None:
                    lay.conv_states[k].copy_(v)
            for k, v in s["rec"].items():
                if v is not None and lay.recurrent_states.get(k) is not None:
                    lay.recurrent_states[k].copy_(v)
            if s["cum"] is not None and lay.cumulative_length_linear is not None:
                lay.cumulative_length_linear.copy_(s["cum"])


def evict_cache_by_windows(
    cache: DynamicCache,
    M: int,
    Q: int,
    qsa_layers: list[int],
    all_selected_indices: dict[int, list[int]],
    window_tokens: int = 128,
    top_windows: int = 128,
    keep_header_windows: int = 1,
) -> tuple[int, float]:
    """Partition [0 .. M) into contiguous `window_tokens` windows (multiple of 4), score each window by
    total indexer hits across all 10 QSA layers, and keep top `top_windows` + header + all query tokens.
    No re-RoPE!
    """
    t0 = time.time()
    assert window_tokens % 4 == 0
    blocks_per_win = window_tokens // 4
    n_mem_blocks = M // 4
    n_tot_blocks = (M + Q) // 4
    n_windows = (M + window_tokens - 1) // window_tokens

    win_scores = [0] * n_windows
    for idxs in all_selected_indices.values():
        for p in idxs:
            if 0 <= p < M:
                win_scores[p // window_tokens] += 1

    # Always keep header windows + top-K scored windows (with score > 0)
    keep_wins = set(range(min(keep_header_windows, n_windows)))
    ranked = sorted(
        (w for w in range(n_windows) if win_scores[w] > 0),
        key=lambda w: win_scores[w],
        reverse=True,
    )
    for w in ranked[:top_windows]:
        keep_wins.add(w)

    keep_blocks = set()
    for w in keep_wins:
        b0 = w * blocks_per_win
        b1 = min((w + 1) * blocks_per_win, n_mem_blocks)
        for b in range(b0, b1):
            keep_blocks.add(b)
    # Keep all complete blocks covering query [M .. M+Q)
    for b in range(n_mem_blocks, n_tot_blocks):
        keep_blocks.add(b)

    sorted_blocks = sorted(keep_blocks)
    blk_t = torch.tensor(sorted_blocks, device="cuda", dtype=torch.long)

    tok_list = []
    for b in sorted_blocks:
        base = b * 4
        tok_list.extend((base, base + 1, base + 2, base + 3))
    for p in range(n_tot_blocks * 4, M + Q):
        tok_list.append(p)
    tok_t = torch.tensor(tok_list, device="cuda", dtype=torch.long)

    for lidx in qsa_layers:
        lay = cache.layers[lidx]
        lay.keys = lay.keys.index_select(2, tok_t).contiguous()
        lay.values = lay.values.index_select(2, tok_t).contiguous()
        if "indexer" in lay.compressed_states:
            comp = lay.compressed_states["indexer"]
            valid_blk = blk_t[blk_t < comp.shape[1]]
            lay.compressed_states["indexer"] = comp.index_select(1, valid_blk).contiguous()

    torch.cuda.synchronize()
    evict_ms = (time.time() - t0) * 1000.0
    return len(tok_list), evict_ms


@torch.no_grad()
def run_query(
    lm,
    lm_head,
    tok,
    cache: DynamicCache,
    M: int,
    qsa_layers: list[int],
    user_prompt: str,
    max_new: int = 96,
    evict_window_toks: int | None = None,
    evict_top_windows: int = 128,
) -> tuple[str, dict[str, float], dict[int, list[int]]]:
    _, q_suffix_ids = get_header_and_query_ids(tok, user_prompt, reasoning_effort="off")
    q_ids = torch.tensor([q_suffix_ids], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]

    idx_selected: dict[int, list[int]] = {}
    handles = []
    for lidx in qsa_layers:
        def make_hook(li: int):
            def hook(_m, _args, output):
                if li not in idx_selected:
                    idx_selected[li] = output[0, -1].detach().cpu().tolist()
            return hook
        handles.append(lm.layers[lidx].self_attn.indexer.register_forward_hook(make_hook(lidx)))

    t_p0 = time.time()
    try:
        pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
        out = lm(input_ids=q_ids, position_ids=pos_ids, cache=cache, use_cache=True)
    finally:
        for h in handles:
            h.remove()
    torch.cuda.synchronize()
    prefill_ms = (time.time() - t_p0) * 1000.0

    past = out.cache
    evicted_len = M + Q
    evict_ms = 0.0
    if evict_window_toks is not None:
        evicted_len, evict_ms = evict_cache_by_windows(
            past, M, Q, qsa_layers, idx_selected,
            window_tokens=evict_window_toks, top_windows=evict_top_windows,
        )

    nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)

    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        stop_ids.add(im_end)

    gen = [nxt.item()]
    t_d0 = time.time()
    for step in range(1, max_new):
        if gen[-1] in stop_ids:
            break
        cur_pos = torch.tensor([[M + Q + step - 1]], device="cuda", dtype=torch.long)
        out = lm(input_ids=nxt, position_ids=cur_pos, cache=past, use_cache=True)
        past = out.cache
        nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())
    torch.cuda.synchronize()
    decode_s = max(time.time() - t_d0, 1e-6)
    n_gen = len(gen)
    tok_s = max(n_gen - 1, 1) / decode_s
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]

    return tok.decode(gen, skip_special_tokens=False), {
        "M": M,
        "prefill_ms": prefill_ms,
        "evict_ms": evict_ms,
        "evicted_len": evicted_len,
        "decode_tok_s": tok_s,
        "gen_tok": n_gen,
    }, idx_selected




