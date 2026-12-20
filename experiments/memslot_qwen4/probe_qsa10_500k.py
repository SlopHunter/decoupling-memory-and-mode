#!/usr/bin/env python3
"""probe_qsa10_500k.py — 200k -> 350k -> 500k Token Capacity Sweep + Post-Prefill Indexer Eviction
for Framed QSA-10 INT4-g64 Cartridges on Qwen4-35B-A3B-FP8.

Tests:
  1. 100% unique real-file haystack (~505k tok from the repository root, excluding probe scripts/logs),
     chunked into ~3,200-tok chunks, encoded ONCE with throwaway QSA_SYS_HEADER sink, stored as INT4-g64.
  2. Same 4 diverse needles (16 atomic sub-facts) at 0%, 33%, 66%, 100%.
  3. Scales: 200k, 350k, 500k tokens (0 DeltaNet state!).
  4. At 500k:
     - Raw 500k QSA-10 recall + latency + abstention probe (Vault Zephyr-88)
     - 500k + Post-Prefill Indexer-Guided Slice Eviction (prefill sees all 500k tokens; then slice live
       QSA-10 cache to the union of QSA-selected 4-token blocks with NO re-RoPE -> measure decode speedup + recall!)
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
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,
    prepare_compression_groups,
)

from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_100k import (
    NEEDLES,
    build_qsa10_cache_from_packed,
    encode_packed_chunk,
    score_answer,
)

SCALES = [200_000, 350_000, 500_000]
FORBIDDEN_TERMS = ("kestrel-42", "maren solberg", "valdris", "halcyon", "gareth pendelton", "nadia okafor", "zephyr-88")
SKIP_DIRS = {"__pycache__", ".git", "checkpoints", "runs", ".pytest_cache", "logs", "results", "vendor", "memslot_qwen4"}


def collect_500k_haystack_chunks(tok, target_tokens: int = 505_000, chunk_toks: int = 3200) -> list[list[int]]:
    """Collect ~505k tokens of 100% unique real prose/code files from the repository root."""
    exts = {".md", ".py", ".txt"}
    files = []
    for p in sorted(ROOT.rglob("*")):
        if any(s in p.parts for s in SKIP_DIRS):
            continue
        if p.is_file() and p.suffix in exts and 1500 <= p.stat().st_size <= 250_000:
            files.append(p)

    chunks: list[list[int]] = []
    total = 0
    used_files = 0
    for p in files:
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        low = txt.lower()
        if any(term in low for term in FORBIDDEN_TERMS):
            continue
        ids = tok(f"\n### FILE: {p.name}\n{txt}\n", add_special_tokens=False).input_ids
        used_files += 1
        for i in range(0, len(ids), chunk_toks):
            sl = ids[i : i + chunk_toks]
            if len(sl) < 512:
                continue
            chunks.append(sl)
            total += len(sl)
            if total >= target_tokens:
                print(f"Collected {len(chunks)} chunks ({total} tok) from {used_files} unique files", flush=True)
                return chunks
    print(f"Collected {len(chunks)} chunks ({total} tok) from {used_files} unique files", flush=True)
    return chunks


def align_packed_to_mult4(
    packed_chunks: list[dict[int, dict[str, object]]],
    qsa_layers: list[int],
) -> int:
    """Trim up to 3 trailing tokens from the last chunk so total M is a clean multiple of 4 (zero tail)."""
    M = sum(ch[qsa_layers[0]]["kq"].shape[1] for ch in packed_chunks)
    rem = M % 4
    if rem != 0:
        last = packed_chunks[-1]
        for lidx in qsa_layers:
            for k in ("kq", "ks", "vq", "vs", "idx_k"):
                last[lidx][k] = last[lidx][k][:, :-rem]
        M -= rem
    return M


def reset_cache_to_base(cache: DynamicCache, M: int, qsa_layers: list[int], num_layers: int):
    """In-place reset of a mounted cache back to its M-token QSA-10 base (0 DeltaNet state)."""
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
            lay.reset()


def evict_cache_by_indexer_union(
    cache: DynamicCache,
    M: int,
    Q: int,
    qsa_layers: list[int],
    all_selected_indices: dict[int, list[int]],
    keep_header_blocks: int = 8,
) -> tuple[int, float]:
    """Slice live QSA-10 DynamicCache down to ONLY the union of 4-token blocks selected across all 10 QSA layers
    (plus header blocks and all Q query tokens), with NO re-RoPE!
    """
    t0 = time.time()
    n_mem_blocks = M // 4
    n_tot_blocks = (M + Q) // 4  # complete blocks across M + Q

    keep_blocks = set(range(min(keep_header_blocks, n_mem_blocks)))
    # Always keep all complete blocks covering the query [M .. M+Q)
    for b in range(n_mem_blocks, n_tot_blocks):
        keep_blocks.add(b)
    # Add union of indexer-selected memory blocks across all 10 QSA layers
    for idxs in all_selected_indices.values():
        for p in idxs:
            if 0 <= p < M:
                keep_blocks.add(p // 4)

    sorted_blocks = sorted(keep_blocks)
    blk_t = torch.tensor(sorted_blocks, device="cuda", dtype=torch.long)

    # Expand complete blocks to token indices + append any trailing query tail tokens
    tok_list = []
    for b in sorted_blocks:
        base = b * 4
        tok_list.extend((base, base + 1, base + 2, base + 3))
    tail_start = n_tot_blocks * 4
    for p in range(tail_start, M + Q):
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
def query_mounted_cache(
    lm,
    lm_head,
    tok,
    cache: DynamicCache,
    M: int,
    qsa_layers: list[int],
    user_prompt: str,
    max_new: int = 64,
    evict_after_prefill: bool = False,
) -> tuple[str, dict[str, float], dict[int, list[int]]]:
    _, q_suffix_ids = get_header_and_query_ids(tok, user_prompt, reasoning_effort="off")
    q_ids = torch.tensor([q_suffix_ids], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]

    # Hook all 10 QSA indexers during prefill (lightweight: only grabs last query token's 2048 ints)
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
    if evict_after_prefill:
        evicted_len, evict_ms = evict_cache_by_indexer_union(past, M, Q, qsa_layers, idx_selected)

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

    metrics = {
        "M": M,
        "prefill_ms": prefill_ms,
        "evict_ms": evict_ms,
        "evicted_len": evicted_len,
        "decode_tok_s": tok_s,
        "gen_tok": n_gen,
    }
    return tok.decode(gen, skip_special_tokens=False), metrics, idx_selected




