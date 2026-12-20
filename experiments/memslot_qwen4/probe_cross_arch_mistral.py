#!/usr/bin/env python3
"""probe_cross_arch_mistral.py — Cross-Architecture Universality Test on Mistral-7B-Instruct-v0.3
(Pure Dense 32-Layer GQA Transformer, Full RoPE, Zero DeltaNet, Zero QSA).

Tests whether our two core mechanistic findings on Qwen 4 are UNIVERSAL causal-attention physics:
  1. Key-space template collapse of `Height:` keys across identical-template RP sheets ([c01, c06, c08]):
     compare pairwise cosine similarity & rank-1 energy under RAW_3 (indep) vs STUB_2DUMMY (indep+2 dropped dummies)
     vs SEQ_3 (sequential).
  2. End-to-end 3-character (9 queries) identical-template recall & bleed count under:
     - INDEP_RAW   (3 sheets independently encoded with throwaway header, mounted at clean contiguous RoPE!)
     - STUB_2DUMMY (3 sheets independently encoded after 2 compact dummy sheets, dropped, mounted contiguously!)
     - SEQ_3       (3 sheets sequentially encoded in 1 pass — ceiling)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from probe_rp_charsheets import RP_DIR, build_bleed_signatures, score_answer
from probe_rp_mechanistic import build_3char_queries
from probe_rp_contrastive_stub import DUMMY_SHEETS

MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"
OUT_JSON = ROOT / "results" / "mistral7b_cross_arch_contrastive.json"


def find_subseq(hay: list[int], needle: list[int]) -> int:
    n = len(needle)
    for i in range(len(hay) - n + 1):
        if hay[i : i + n] == needle:
            return i
    return -1


@torch.no_grad()
def encode_raw_kv_pre_rope(model, input_ids: list[int], drop_prefix: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Run forward pass capturing PRE-RoPE k_proj and v_proj outputs for every layer, sliced [drop_prefix:].
    Returns list of (k_pre [1, nkv, T, hd], v [1, nkv, T, hd]) on CPU in bf16."""
    n_layers = model.config.num_hidden_layers
    nkv = model.config.num_key_value_heads
    hd = model.config.head_dim if hasattr(model.config, "head_dim") else (model.config.hidden_size // model.config.num_attention_heads)

    captured_k: dict[int, torch.Tensor] = {}
    captured_v: dict[int, torch.Tensor] = {}
    handles = []

    for li in range(n_layers):
        attn = model.model.layers[li].self_attn
        def mk_k(i):
            def hk(_m, _a, out):
                # out: [1, S, nkv * hd]
                S = out.shape[1]
                captured_k[i] = out[:, drop_prefix:, :].view(1, S - drop_prefix, nkv, hd).transpose(1, 2).detach().cpu()
            return hk
        def mk_v(i):
            def hk(_m, _a, out):
                S = out.shape[1]
                captured_v[i] = out[:, drop_prefix:, :].view(1, S - drop_prefix, nkv, hd).transpose(1, 2).detach().cpu()
            return hk
        handles.append(attn.k_proj.register_forward_hook(mk_k(li)))
        handles.append(attn.v_proj.register_forward_hook(mk_v(li)))

    ids_t = torch.tensor([input_ids], device="cuda", dtype=torch.long)
    try:
        model(input_ids=ids_t, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return [(captured_k[li], captured_v[li]) for li in range(n_layers)]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@torch.no_grad()
def mount_slots_with_rope(model, header_kv, slots_kv: list) -> tuple[DynamicCache, int]:
    """Concatenate pre-RoPE K/V across [header] + slots and apply clean contiguous RoPE [0..M)."""
    device = torch.device("cuda")
    dtype = next(model.parameters()).dtype
    n_layers = model.config.num_hidden_layers

    # Total length M
    M = header_kv[0][0].shape[2] + sum(sl[0][0].shape[2] for sl in slots_kv)
    pos_ids = torch.arange(M, device=device, dtype=torch.long).unsqueeze(0)
    dummy = torch.empty((1, M, model.config.hidden_size), device=device, dtype=dtype)
    cos, sin = model.model.rotary_emb(dummy, pos_ids)  # [1, M, hd]
    cos = cos.unsqueeze(1)  # [1, 1, M, hd]
    sin = sin.unsqueeze(1)

    cache = DynamicCache()
    for li in range(n_layers):
        ks = [header_kv[li][0].to(device=device, dtype=dtype)] + [sl[li][0].to(device=device, dtype=dtype) for sl in slots_kv]
        vs = [header_kv[li][1].to(device=device, dtype=dtype)] + [sl[li][1].to(device=device, dtype=dtype) for sl in slots_kv]
        k_cat = torch.cat(ks, dim=2)  # [1, nkv, M, hd]
        v_cat = torch.cat(vs, dim=2)
        k_rot = (k_cat * cos) + (rotate_half(k_cat) * sin)
        cache.update(k_rot, v_cat, li)
    return cache, M


@torch.no_grad()
def generate_from_cache(model, tok, cache: DynamicCache, M: int, q_ids: list[int], max_new: int = 128) -> str:
    q_t = torch.tensor([q_ids], device="cuda", dtype=torch.long)
    Q = q_t.shape[1]
    pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
    out = model(input_ids=q_t, position_ids=pos_ids, past_key_values=cache, use_cache=True)
    past = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [nxt.item()]
    eos_id = tok.eos_token_id
    for step in range(1, max_new):
        if gen[-1] == eos_id:
            break
        cur_pos = torch.tensor([[M + Q + step - 1]], device="cuda", dtype=torch.long)
        out = model(input_ids=nxt, position_ids=cur_pos, past_key_values=past, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())
    if gen and gen[-1] == eos_id:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=True)


@torch.no_grad()
def analyze_key_geometry(label: str, slots_kv: list, height_offsets: list[int], probe_layers=(3, 15, 23, 31)) -> dict:
    out = {}
    for li in probe_layers:
        vecs = []
        for sl, off in zip(slots_kv, height_offsets):
            k = sl[li][0][0].float()  # [nkv, T, hd]
            t0 = max(0, min(off, k.shape[1] - 4))
            v = k[:, t0 : t0 + 4, :].mean(dim=1).reshape(-1)
            vecs.append(v)
        M = torch.stack(vecs, dim=0)
        N = M.shape[0]
        Mn = F.normalize(M, dim=-1)
        sim = (Mn @ Mn.t())[~torch.eye(N, dtype=torch.bool)]
        svals = torch.linalg.svdvals(M)
        e1 = float((svals[0] ** 2 / (svals ** 2).sum().clamp_min(1e-8)).item())
        out[f"L{li}"] = {"cos": round(float(sim.mean().item()), 4), "r1": round(e1, 4)}
    print(f"  [{label:14s}] " + " | ".join(f"{k}: cos={v['cos']:.3f} (r1={v['r1']:.3f})" for k, v in out.items()), flush=True)
    return out




