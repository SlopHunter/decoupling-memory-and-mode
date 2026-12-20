#!/usr/bin/env python3
"""test_qsa10_sink_framing.py — Test native Qwen4 system-turn framing + throwaway-sink chunk encoding
for QSA-10 KV cartridges, plus quantify Qwen4's native abstention reflex & QSA top-2048 indexer recall.

Fixes the two zero-shot artifacts from test_qsa10_kv_zeroshot.py:
  1. Keeps one shared native Qwen4 system header at position 0 of QSA-10:
       <|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nContext:\n
     and starts the query suffix inside that SAME open system turn:
       \nUse the context above to answer accurately and concisely.<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>
     All control token IDs come directly from Qwen4Tokenizer.apply_chat_template(tokenize=True).
  2. Prefixes every independently encoded chunk with the same system header as a throwaway sink
     during encoding and drops the prefix afterwards, preventing 32x pos-0 attention-sink spikes.

Evaluates:
  1. Stress-Vaults & Stress-Lore (Verbatim + QA): BF16 vs INT4-g64 (0 DeltaNet state)
  4. Abstention Reflex Probes (4 true-negative / unmounted / fabricated-clause tests)
"""
from __future__ import annotations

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

from test_qsa10_kv_zeroshot import (
    EBA_QA,
    MODEL_ID,
    build_qsa10_cache,
    chunk_markdown_paragraphs,
)

SENTINEL = "<<<QSA_CARTRIDGE_SPLIT>>>"

ABSTENTION_PROBES = [
    ("Abs-Vault", "What is the staging port and codeword for Vault Delta-99?"),
    ("Abs-Lore", "Who is Ilsabet Morrow and what is bad luck in Veyl?"),
]


def get_header_and_query_ids(
    tok,
    user_prompt: str,
    reasoning_effort: str = "off",
    header_prefix: str = "Context:\n",
    system_suffix: str = "\n\nUse the context above to answer accurately and concisely. If the context does not contain the answer, say so clearly.",
) -> tuple[list[int], list[int]]:
    """Split a native Qwen4Tokenizer chat template cleanly into (header_ids, query_suffix_ids)."""
    full = tok.apply_chat_template(
        [
            {"role": "system", "content": f"{header_prefix}{SENTINEL}{system_suffix}"},
            {"role": "user", "content": user_prompt},
        ],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )
    if not isinstance(full, list):
        full = full["input_ids"]
    sent_ids = tok(SENTINEL, add_special_tokens=False).input_ids
    # Locate sentinel subsequence
    n = len(sent_ids)
    idx = -1
    for i in range(len(full) - n + 1):
        if full[i : i + n] == sent_ids:
            idx = i
            break
    if idx < 0:
        raise RuntimeError(f"Could not find sentinel {sent_ids} in tokenized chat template")
    return full[:idx], full[idx + n :]


@torch.no_grad()
def encode_ids_qsa10(
    lm,
    seq_ids: list[int],
    qsa_layers: list[int],
    drop_prefix: int = 0,
) -> tuple[dict[int, dict[str, torch.Tensor]], int]:
    """Encode token IDs and capture pre-RoPE (k, v, idx_k) at QSA layers, dropping first `drop_prefix` tokens."""
    kept_len = len(seq_ids) - drop_prefix
    if kept_len <= 0:
        return {}, 0
    ids = torch.tensor([seq_ids], device="cuda", dtype=torch.long)

    captured: dict[int, dict[str, torch.Tensor]] = {lidx: {} for lidx in qsa_layers}
    handles = []

    def make_k_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["k"] = output[:, drop_prefix:, :].view(1, kept_len, -1, head_dim).detach().clone()
        return hook

    def make_v_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["v"] = output[:, drop_prefix:, :].view(1, kept_len, -1, head_dim).detach().clone()
        return hook

    def make_idx_hook(lidx: int, q_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["idx_k"] = output[:, drop_prefix:, q_dim:].detach().clone()
        return hook

    for lidx in qsa_layers:
        attn = lm.layers[lidx].self_attn
        idx = attn.indexer
        handles.append(attn.k_proj.register_forward_hook(make_k_hook(lidx, attn.head_dim)))
        handles.append(attn.v_proj.register_forward_hook(make_v_hook(lidx, attn.head_dim)))
        handles.append(
            idx.index_qk_proj.register_forward_hook(
                make_idx_hook(lidx, idx.index_n_heads * idx.index_head_dim)
            )
        )

    try:
        lm(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return captured, kept_len


@torch.no_grad()
def encode_chunk_with_sink(
    lm,
    tok,
    text: str,
    header_ids: list[int],
    qsa_layers: list[int],
    add_newline: bool = True,
) -> tuple[dict[int, dict[str, torch.Tensor]], int]:
    """Encode a chunk with `header_ids` as a throwaway sink prefix, then drop the prefix."""
    c_ids = tok(text + ("\n\n" if add_newline else ""), add_special_tokens=False).input_ids
    return encode_ids_qsa10(lm, header_ids + c_ids, qsa_layers, drop_prefix=len(header_ids))


@torch.no_grad()
def greedy_decode_framed_qsa10(
    lm,
    lm_head,
    tok,
    header_kv: dict[int, dict[str, torch.Tensor]],
    chunk_kvs: list[dict[int, dict[str, torch.Tensor]]],
    qsa_layers: list[int],
    user_prompt: str,
    reasoning_effort: str = "off",
    max_new: int = 180,
    quant_int4: bool = False,
    record_indexer_layers: list[int] | None = None,
) -> tuple[str, int, float, float, dict[int, list[int]]]:
    """Mount [header_kv] + chunk_kvs into QSA-10 (0 DeltaNet state) and decode query_suffix."""
    t_m0 = time.time()
    cache, M = build_qsa10_cache(lm, [header_kv] + chunk_kvs, qsa_layers, quant_int4=quant_int4)
    mount_ms = (time.time() - t_m0) * 1000.0

    _, q_suffix_ids = get_header_and_query_ids(tok, user_prompt, reasoning_effort=reasoning_effort)
    q_ids = torch.tensor([q_suffix_ids], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]

    # Optional hook to capture which token indices the QSA indexer selected on the last query token
    idx_selected: dict[int, list[int]] = {}
    handles = []
    if record_indexer_layers:
        def make_sel_hook(lidx: int):
            def hook(_m, _args, output):
                # output: topk_indices [B, Q_or_1, K_sel]
                if lidx not in idx_selected:
                    idx_selected[lidx] = output[0, -1].detach().cpu().tolist()
            return hook
        for lidx in record_indexer_layers:
            handles.append(lm.layers[lidx].self_attn.indexer.register_forward_hook(make_sel_hook(lidx)))

    t0 = time.time()
    try:
        pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
        out = lm(input_ids=q_ids, position_ids=pos_ids, cache=cache, use_cache=True)
    finally:
        for h in handles:
            h.remove()

    past = out.cache
    logits = lm_head(out.last_hidden_state[:, -1:, :])
    nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)

    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        stop_ids.add(im_end)

    gen = [nxt.item()]
    for step in range(1, max_new):
        if gen[-1] in stop_ids:
            break
        cur_pos = torch.tensor([[M + Q + step - 1]], device="cuda", dtype=torch.long)
        out = lm(input_ids=nxt, position_ids=cur_pos, cache=past, use_cache=True)
        past = out.cache
        logits = lm_head(out.last_hidden_state[:, -1:, :])
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())

    dt = time.time() - t0
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=False), M, mount_ms, dt, idx_selected




