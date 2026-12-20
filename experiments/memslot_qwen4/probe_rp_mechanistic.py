#!/usr/bin/env python3
"""probe_rp_mechanistic.py — Mechanistic Root-Cause & Fix Lab for 10x5k Keyed Character Sheet Bleed.

Part 1 — Full 10-Character (46.4k tok) Sequential Ceiling (12 queries):
  1. STOCK_ALL40_46K    : True sequential 46.4k prefill, all 40L (DeltaNet + QSA-10 intact)
  2. STOCK_ZERO_REC_46K : Same 46.4k sequential QSA-10 KV, wipe DeltaNet recurrent S at query time

Part 2 — Fast 3-Character ([c01, c06, c08] = 14k tok) Mechanistic Ablations (9 queries):
  3. 3CHAR_INDEP_RAW    : Baseline (3 sheets independently encoded, 0 DeltaNet)
  4. 3CHAR_INDEP_THINK  : Same 3 independent slots, reasoning_effort="low"
  5. 3CHAR_JOINT_1PASS  : All 3 sheets encoded in ONE 14k forward pass, 0 DeltaNet at query time
  6. 3CHAR_ROPE_GAP     : Same 3 independent slots mounted with +32,768 RoPE position gaps between sheets
  7. 3CHAR_INLINE_KEYED : Independently encoded with `<Name> — Key: Value` inline on every vitals line
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,
    prepare_compression_groups,
)

from qwen4_qsa10_engine import (
    encode_nibble_chunk_with_sink,
    encode_nibble_window_with_sink,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
    unpack_int4_nibble_g64,
)
from probe_qsa10_500k_vs_default import snapshot_linear_states
from probe_mechanistic_why import restore_with_deltanet_mask
from probe_rp_charsheets import (
    RP_DIR,
    build_bleed_signatures,
    build_queries,
    generate_with_cache,
    score_answer,
)

OUT_JSON = ROOT / "results" / "qwen4_rp_mechanistic.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def inline_key_sheet(text: str, name: str) -> str:
    """Prefix every `Key: Value` line inside `## Vitals & Quick Reference` with `<Name> — `."""
    lines = text.splitlines()
    out = []
    in_vitals = False
    for ln in lines:
        if ln.startswith("## "):
            in_vitals = "Vitals" in ln
            out.append(ln)
            continue
        if in_vitals and ":" in ln and not ln.startswith("#"):
            out.append(f"{name} — {ln}")
        else:
            out.append(ln)
    return "\n".join(out)


@torch.no_grad()
def mount_qsa10_with_rope_gap(
    lm,
    header_packed: dict[int, dict[str, torch.Tensor]],
    active_slots: list[dict],
    qsa_layers: list[int],
    gap: int = 32768,
) -> tuple[DynamicCache, int, int]:
    """Mount header + slots into a contiguous KV cache, but assign NON-CONTIGUOUS RoPE position_ids
    with `gap` spacing between each slot to separate their RoPE-64 phases!

    Returns (cache, kv_len, next_pos_id).
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16

    all_chunks = [header_packed] + [s["q4_kv"] for s in active_slots]
    hdr_len = header_packed[qsa_layers[0]]["kq"].shape[1]

    # Build explicit position_ids vector with +gap between each slot
    pos_list: list[int] = list(range(hdr_len))
    cur_pos = hdr_len
    for si, s in enumerate(active_slots):
        seg_len = s["q4_kv"][qsa_layers[0]]["kq"].shape[1]
        if si > 0:
            cur_pos += gap
        pos_list.extend(range(cur_pos, cur_pos + seg_len))
        cur_pos += seg_len
    next_pos = cur_pos + gap  # query starts after one more gap or right after last slot? Let's put query right after last slot:
    next_pos = cur_pos
    M = len(pos_list)

    pos_ids = torch.tensor(pos_list, device=device, dtype=torch.long).view(1, 1, M).expand(3, 1, M)
    dummy = torch.empty((1, M, lm.config.hidden_size), device=device, dtype=dtype)
    cos, sin = lm.rotary_emb(dummy, pos_ids)
    rope_dim = cos.shape[-1]
    comp_mask = torch.arange(0, M + 1, device=device, dtype=torch.long).unsqueeze(0)

    cache = DynamicCache(config=lm.config)
    for lidx in qsa_layers:
        attn = lm.layers[lidx].self_attn
        indexer = attn.indexer

        kq = torch.cat([ch[lidx]["kq"] for ch in all_chunks], dim=1)
        ks = torch.cat([ch[lidx]["ks"] for ch in all_chunks], dim=1)
        vq = torch.cat([ch[lidx]["vq"] for ch in all_chunks], dim=1)
        vs = torch.cat([ch[lidx]["vs"] for ch in all_chunks], dim=1)
        ik = torch.cat([ch[lidx]["idx_k"] for ch in all_chunks], dim=1).to(device=device, dtype=dtype)

        k_raw = unpack_int4_nibble_g64(kq, ks, device, dtype)
        v_raw = unpack_int4_nibble_g64(vq, vs, device, dtype)

        k_states = attn.k_norm(k_raw).transpose(1, 2)
        k_states = apply_rotary_pos_emb(k_states, cos=cos, sin=sin, unsqueeze_dim=1)
        v_states = v_raw.transpose(1, 2)
        cache.update(k_states, v_states, lidx)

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

    torch.cuda.synchronize()
    return cache, M, next_pos


def build_3char_queries(gt: list[dict]) -> list[dict]:
    """9 queries specifically targeting the 3-char lab [c01, c06, c08] (indices 0, 5, 7)."""
    qs = []
    # Vitals
    for ci, needles in [
        (0, ["183", "gallowmere", "bee", "pear cider"]),
        (5, ["189", "floe", "heat", "buckthorn"]),
        (7, ["156", "brinefang", "silverleaf", "rum"]),
    ]:
        c = gt[ci]
        qs.append({
            "id": f"V_c{ci+1:02d}",
            "cat": "vitals",
            "target_chars": [ci],
            "prompt": f"What is {c['name']}'s exact height, primary weapon, allergy/weakness, and favorite drink?",
            "needles": needles,
        })
    # Vaults
    for ci, needles in [
        (0, ["7741-qx"]),
        (5, ["3307-hf"]),
        (7, ["bw-6610-z"]),
    ]:
        c = gt[ci]
        qs.append({
            "id": f"B_c{ci+1:02d}",
            "cat": "vault",
            "target_chars": [ci],
            "prompt": f"What is {c['name']}'s vault, locker, cache, or strongbox code/serial number?",
            "needles": needles,
        })
    # Deep pronoun-only final logs
    for ci, needles in [
        (0, ["heron sleeps under brass", "ilsa", "collarbone"]),
        (5, ["black ice remembers", "arneberg", "toes"]),
        (7, ["low tide at the saint's teeth", "teague", "harpoon"]),
    ]:
        c = gt[ci]
        qs.append({
            "id": f"D_c{ci+1:02d}",
            "cat": "deep_log",
            "target_chars": [ci],
            "prompt": (
                f"In {c['name']}'s most recent field log, what is the secret passphrase or debt amount, "
                "and what specific betrayal or injury is described?"
            ),
            "needles": needles,
        })
    return qs




