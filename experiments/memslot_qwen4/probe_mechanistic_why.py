#!/usr/bin/env python3
"""probe_mechanistic_why.py — Mechanistic Dissection of BOTH Qwen4 Memory-Slot Discoveries:

PART 1: The Zero-DeltaNet Paradox (Counter to HYPIC):
  At 103k tokens, stock Qwen4 (all 40 layers) scores 0/4 on N3_Moss despite 53/53 QSA indexer hits,
  while wiping all 30 DeltaNet states scores 4/4 (16/16 overall).
  We run ONE 103k stock prefill, snapshot all 30 DeltaNet states, and perform surgical causal interventions:
    - DeltaNet state Frobenius norm growth (20k -> 103k) across early/mid/late layers
    - Conv-only vs Recurrent-only zeroing
    - Layer-band zeroing: Early (L0..L10), Mid (L12..L26), Late (L28..L38)
    - Recurrent state scaling dial: alpha in {0.0, 0.25, 0.5, 0.75, 1.0}
    - Exact QSA attention mass on N3_Moss tokens under stock vs zero-DeltaNet (Upstream Query Corruption
      vs Downstream Residual Override!) + per-layer output norm comparison.

PART 2: Why Zero-Context `no_rope` `q_idx` Hits Rank #1 / 9,768:
  - Exact RoPE (`0:rotary_dim`) vs NoPE (`rotary_dim:128`) subspace dot-product energy & SNR decomposition
    on true needle blocks vs background haystack blocks across all 10 QSA layers.
  - Per-query-token attribution (which query tokens drive needle retrieval at L3/L15/L23/L31/L39).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_100k import NEEDLES, score_answer
from probe_qsa10_500k import collect_500k_haystack_chunks
from probe_qsa10_500k_vs_default import snapshot_linear_states


def restore_with_deltanet_mask(
    cache: DynamicCache,
    M: int,
    qsa_layers: list[int],
    num_layers: int,
    linear_snap: dict[int, dict],
    zero_rec_layers: set[int],
    zero_conv_layers: set[int],
    rec_scale: float = 1.0,
):
    """Restore QSA-10 to exact 103k prefix, and selectively restore/zero/scale the 30 DeltaNet layers."""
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
            if lidx in zero_rec_layers and lidx in zero_conv_layers:
                lay.reset()
                continue
            for k, v in s["conv"].items():
                if v is not None and lay.conv_states.get(k) is not None:
                    if lidx in zero_conv_layers:
                        lay.conv_states[k].zero_()
                    else:
                        lay.conv_states[k].copy_(v)
            for k, v in s["rec"].items():
                if v is not None and lay.recurrent_states.get(k) is not None:
                    if lidx in zero_rec_layers:
                        lay.recurrent_states[k].zero_()
                    else:
                        lay.recurrent_states[k].copy_(v * rec_scale)
            if s["cum"] is not None and lay.cumulative_length_linear is not None:
                lay.cumulative_length_linear.copy_(s["cum"])
            if hasattr(lay, "has_previous_state"):
                lay.has_previous_state[0] = not (lidx in zero_rec_layers and lidx in zero_conv_layers)


@torch.no_grad()
def run_probe_with_telemetry(
    lm,
    lm_head,
    tok,
    cache: DynamicCache,
    M: int,
    qsa_layers: list[int],
    linear_layers: list[int],
    user_prompt: str,
    needle_span: tuple[int, int],
    max_new: int = 80,
    collect_attn_telemetry: bool = False,
):
    """Run query prefill + greedy decode, optionally measuring QSA attention mass on needle_span
    and per-layer DeltaNet vs QSA output norms at the final query token."""
    _, q_suf = get_header_and_query_ids(tok, user_prompt, reasoning_effort="off")
    q_ids = torch.tensor([q_suf], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]

    idx_sel: dict[int, torch.Tensor] = {}
    q_last_by_layer: dict[int, torch.Tensor] = {}
    out_norms: dict[int, float] = {}
    handles = []

    if collect_attn_telemetry:
        for lidx in qsa_layers:
            attn = lm.layers[lidx].self_attn
            def mk_idx(li):
                def hk(_m, _a, out):
                    if li not in idx_sel:
                        idx_sel[li] = out[0, -1].detach().clone()  # [K_sel]
                return hk
            def mk_q(li, a_mod):
                def hk(_m, _a, out):
                    if li not in q_last_by_layer:
                        # q_proj outputs [q, gate] interleaved per head: reshape (1, Q, nh, 2*hd) -> chunk
                        nh = a_mod.config.num_attention_heads
                        hd = a_mod.head_dim
                        qg = out[:, -1:, :].view(1, 1, nh, hd * 2)
                        q_only, _gate = torch.chunk(qg, 2, dim=-1)
                        q_last_by_layer[li] = a_mod.q_norm(q_only).detach().clone()  # [1, 1, nh, hd]
                return hk
            def mk_o(li):
                def hk(_m, _a, out):
                    if li not in out_norms:
                        t = out[0] if isinstance(out, tuple) else out
                        out_norms[li] = float(t[0, -1].float().norm().item())
                return hk
            handles.append(attn.indexer.register_forward_hook(mk_idx(lidx)))
            handles.append(attn.q_proj.register_forward_hook(mk_q(lidx, attn)))
            handles.append(attn.register_forward_hook(mk_o(lidx)))

        for lidx in linear_layers:
            def mk_lo(li):
                def hk(_m, _a, out):
                    if li not in out_norms:
                        t = out[0] if isinstance(out, tuple) else out
                        out_norms[li] = float(t[0, -1].float().norm().item())
                return hk
            handles.append(lm.layers[lidx].linear_attn.register_forward_hook(mk_lo(lidx)))

    pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
    try:
        out = lm(input_ids=q_ids, position_ids=pos_ids, cache=cache, use_cache=True)
    finally:
        for h in handles:
            h.remove()

    telemetry = {}
    if collect_attn_telemetry:
        # Compute exact QSA softmax attention mass on needle_span [s0, s1) at final query token
        s0, s1 = needle_span
        last_pos = torch.full((3, 1, 1), M + Q - 1, device="cuda", dtype=torch.long)
        dummy1 = torch.empty((1, 1, lm.config.hidden_size), device="cuda", dtype=torch.bfloat16)
        cos_l, sin_l = lm.rotary_emb(dummy1, last_pos)

        qsa_needle_mass = {}
        qsa_needle_idx_hits = {}
        for lidx in qsa_layers:
            attn = lm.layers[lidx].self_attn
            sel = idx_sel[lidx]  # [K_sel]
            valid = sel[(sel >= 0) & (sel < M + Q)].unique()
            nd_mask = (valid >= s0) & (valid < s1)
            qsa_needle_idx_hits[lidx] = int(nd_mask.sum().item())

            q_vec = q_last_by_layer[lidx].transpose(1, 2)  # [1, nh, 1, hd]
            q_rot = apply_rotary_pos_emb(q_vec, cos=cos_l, sin=sin_l, unsqueeze_dim=1)  # [1, nh, 1, hd]
            k_sel = cache.layers[lidx].keys[:, :, valid, :]  # [1, nkv, K, hd]
            # GQA repeat
            n_rep = attn.num_key_value_groups
            k_rep = k_sel.repeat_interleave(n_rep, dim=1)  # [1, nh, K, hd]
            logits = torch.matmul(q_rot.float(), k_rep.float().transpose(-1, -2)) * attn.scaling  # [1, nh, 1, K]
            probs = torch.softmax(logits, dim=-1)[0, :, 0, :]  # [nh, K]
            nd_mass_per_head = probs[:, nd_mask].sum(dim=-1)  # [nh]
            qsa_needle_mass[lidx] = {
                "mean_head": float(nd_mass_per_head.mean().item()),
                "max_head": float(nd_mass_per_head.max().item()),
                "idx_hits": qsa_needle_idx_hits[lidx],
            }
        telemetry = {"qsa_needle_mass": qsa_needle_mass, "out_norms": out_norms}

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
    for step in range(1, max_new):
        if gen[-1] in stop_ids:
            break
        cur_pos = torch.tensor([[M + Q + step - 1]], device="cuda", dtype=torch.long)
        out = lm(input_ids=nxt, position_ids=cur_pos, cache=past, use_cache=True)
        past = out.cache
        nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=False), telemetry




