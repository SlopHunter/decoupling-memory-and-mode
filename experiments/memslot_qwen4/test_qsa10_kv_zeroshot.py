#!/usr/bin/env python3
"""test_qsa10_kv_zeroshot.py — Zero-shot test of QSA-10 Memory Injection on Qwen/Qwen4-35B-A3B-FP8.

Tests whether stock Qwen4-35B-A3B-FP8 (ZERO training, ZERO LoRA) can read memories
injected ONLY into its 10 Qwen Sparse Attention (QSA) layers [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
while its 30 Gated DeltaNet (linear attention) layers start completely empty (0 recurrent/conv state!).

Each chunk is encoded independently, capturing un-rotated:
  - k_proj output (pre-norm, pre-RoPE)  [1, L, 2, 256]
  - v_proj output                       [1, L, 2, 256]
  - indexer k slice (pre-pool/norm/RoPE)[1, L, 128]

At query time, independent chunks are concatenated, optionally INT4-g64 quantized (K & V),
RoPE-positioned at [0 .. M-1], group-compressed (group_size=4) for the QSA indexer,
and mounted ONLY into the 10 DynamicCompressedLayers of DynamicCache.

Evaluates:
  1. Stress-Vaults & Stress-Lore (Verbatim + Exact QA): ORACLE vs QSA-10 BF16 vs QSA-10 INT4-g64
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parent.parent.parent

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,
    prepare_compression_groups,
)

MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"

EBA_QA: list[tuple[str, str]] = []


def quantize_int4_g64_roundtrip(x: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    """Symmetric per-group INT4 ([-7, 7]) fake-quant roundtrip along the last dimension."""
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float().reshape(-1, group_size)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0)
    return (q * scale).reshape(orig_shape).to(orig_dtype)


@torch.no_grad()
def encode_chunk_qsa10(
    lm,
    tok,
    text: str,
    qsa_layers: list[int],
) -> tuple[dict[int, dict[str, torch.Tensor]], int]:
    """Encode a single chunk independently and capture pre-RoPE (k_raw, v_raw, idx_k_raw) at QSA layers."""
    c_ids = tok(text, add_special_tokens=False).input_ids
    if not c_ids:
        return {}, 0
    ids = torch.tensor([c_ids], device="cuda", dtype=torch.long)

    captured: dict[int, dict[str, torch.Tensor]] = {lidx: {} for lidx in qsa_layers}
    handles = []

    def make_k_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["k"] = output.view(1, len(c_ids), -1, head_dim).detach().clone()
        return hook

    def make_v_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["v"] = output.view(1, len(c_ids), -1, head_dim).detach().clone()
        return hook

    def make_idx_hook(lidx: int, q_dim: int):
        def hook(_m, _args, output):
            # index_qk_proj outputs [q (index_n_heads * index_head_dim), k (index_kv_heads * index_head_dim)]
            captured[lidx]["idx_k"] = output[:, :, q_dim:].detach().clone()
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

    return captured, len(c_ids)


@torch.no_grad()
def build_qsa10_cache(
    lm,
    chunk_kvs: list[dict[int, dict[str, torch.Tensor]]],
    qsa_layers: list[int],
    quant_int4: bool = False,
) -> tuple[DynamicCache, int]:
    """Concatenate independent chunks, optionally INT4-g64 roundtrip K/V, apply k_norm + RoPE,
    build compressed indexer states, and populate ONLY the 10 QSA layers of DynamicCache.
    All 30 Gated DeltaNet layers remain completely empty!
    """
    cat_k: dict[int, torch.Tensor] = {}
    cat_v: dict[int, torch.Tensor] = {}
    cat_idx_k: dict[int, torch.Tensor] = {}

    for lidx in qsa_layers:
        k = torch.cat([ck[lidx]["k"] for ck in chunk_kvs], dim=1)
        v = torch.cat([ck[lidx]["v"] for ck in chunk_kvs], dim=1)
        ik = torch.cat([ck[lidx]["idx_k"] for ck in chunk_kvs], dim=1)
        if quant_int4:
            k = quantize_int4_g64_roundtrip(k, group_size=64)
            v = quantize_int4_g64_roundtrip(v, group_size=64)
        cat_k[lidx] = k
        cat_v[lidx] = v
        cat_idx_k[lidx] = ik

    M = cat_k[qsa_layers[0]].shape[1]
    device = cat_k[qsa_layers[0]].device
    dtype = cat_k[qsa_layers[0]].dtype

    # 3D M-RoPE position_ids [3, 1, M] for text positions [0 .. M-1]
    pos_ids = torch.arange(M, device=device, dtype=torch.long).view(1, 1, M).expand(3, 1, M)
    dummy = torch.empty((1, M, lm.config.hidden_size), device=device, dtype=dtype)
    cos, sin = lm.rotary_emb(dummy, pos_ids)  # [1, M, rope_dim]
    rope_dim = cos.shape[-1]

    # Cumulative valid-token count mask for M tokens: [0, 1, 2, ..., M]
    comp_mask = torch.arange(0, M + 1, device=device, dtype=torch.long).unsqueeze(0)

    cache = DynamicCache(config=lm.config)
    for lidx in qsa_layers:
        attn = lm.layers[lidx].self_attn
        indexer = attn.indexer

        # 1. Populate QSA KV cache (norm -> RoPE -> [1, H, M, D])
        k_states = attn.k_norm(cat_k[lidx]).transpose(1, 2)  # [1, H, M, D]
        k_states = apply_rotary_pos_emb(k_states, cos=cos, sin=sin, unsqueeze_dim=1)
        v_states = cat_v[lidx].transpose(1, 2)  # [1, H, M, D]
        cache.update(k_states, v_states, lidx)

        # 2. Populate QSA compressed indexer states (group_size=4)
        ik = cat_idx_k[lidx]  # [1, M, index_head_dim]
        states = torch.cat((ik, cos, sin), dim=-1)
        groups, tail = prepare_compression_groups(
            states, comp_mask, group_size=indexer.compress_ratio, tail=None
        )
        keys, cos_g, sin_g = groups.split([indexer.index_head_dim, rope_dim, rope_dim], dim=-1)
        k_comp = indexer.k_layernorm(keys.float().mean(dim=2).to(ik.dtype))
        k_comp = apply_rotary_pos_emb(
            k_comp.unsqueeze(2), cos=cos_g[:, :, 0], sin=sin_g[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)
        cache.update_compressed_states(
            k_comp,
            lidx,
            comp_mask,
            M,
            group_size=indexer.compress_ratio,
            tail=tail,
            groups=groups,
        )

    return cache, M


def format_chat(tok, system_prompt: str, user_prompt: str, reasoning_effort: str = "off") -> str:
    return tok.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=reasoning_effort,
    )


@torch.no_grad()
def greedy_decode_qsa10(
    lm,
    lm_head,
    tok,
    chunk_kvs: list[dict[int, dict[str, torch.Tensor]]],
    qsa_layers: list[int],
    user_prompt: str,
    system_prompt: str = "You are a helpful assistant. Use the stored context in memory to answer accurately and concisely.",
    reasoning_effort: str = "off",
    max_new: int = 180,
    quant_int4: bool = False,
) -> tuple[str, int, float, float]:
    t_mount0 = time.time()
    cache, M = build_qsa10_cache(lm, chunk_kvs, qsa_layers, quant_int4=quant_int4)
    mount_ms = (time.time() - t_mount0) * 1000.0

    prompt_str = format_chat(tok, system_prompt, user_prompt, reasoning_effort=reasoning_effort)
    q_ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    Q = q_ids.shape[1]

    t0 = time.time()
    # Explicit position_ids starting at M (because layer 0 LinearAttentionLayer is empty -> get_seq_length() == 0)
    pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
    out = lm(
        input_ids=q_ids,
        position_ids=pos_ids,
        cache=cache,
        use_cache=True,
    )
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
        out = lm(
            input_ids=nxt,
            position_ids=cur_pos,
            cache=past,
            use_cache=True,
        )
        past = out.cache
        logits = lm_head(out.last_hidden_state[:, -1:, :])
        nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())

    dt = time.time() - t0
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=False), M, mount_ms, dt


@torch.no_grad()
def greedy_decode_oracle(
    lm,
    lm_head,
    tok,
    context_text: str,
    user_prompt: str,
    reasoning_effort: str = "off",
    max_new: int = 180,
) -> tuple[str, float]:
    prompt_str = format_chat(
        tok,
        f"You are a helpful assistant. Answer accurately and concisely.\n\n{context_text}",
        user_prompt,
        reasoning_effort=reasoning_effort,
    )
    ids = tok(prompt_str, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    t0 = time.time()
    out = lm(input_ids=ids, use_cache=True)
    past = out.cache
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
    seq_len = ids.shape[1]
    for step in range(1, max_new):
        if gen[-1] in stop_ids:
            break
        cur_pos = torch.tensor([[seq_len + step - 1]], device="cuda", dtype=torch.long)
        out = lm(input_ids=nxt, position_ids=cur_pos, cache=past, use_cache=True)
        past = out.cache
        nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())

    dt = time.time() - t0
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=False), dt


def chunk_markdown_paragraphs(text: str, target_chars: int = 450) -> list[str]:
    """Split a document into clean paragraph chunks (~100-150 tok each)."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    cur_len = 0
    for p in paras:
        if cur_len + len(p) > target_chars and buf:
            chunks.append("\n\n".join(buf))
            buf = [p]
            cur_len = len(p)
        else:
            buf.append(p)
            cur_len += len(p)
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks




