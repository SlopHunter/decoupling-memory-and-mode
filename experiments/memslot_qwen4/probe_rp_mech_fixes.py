#!/usr/bin/env python3
"""probe_rp_mech_fixes.py — Test Mechanistic Fixes for Independent-Slot Key Collision on Qwen4 QSA-10.

Tests 5 mechanistic fixes on the exact same 3-char lab ([c01, c06, c08] = ~14k tok, 9 queries)
where 3CHAR_INDEP_RAW scored 6/24 (8 bleeds) and 3CHAR_JOINT_1PASS scored 18/24 (12/12 vitals, 3/3 vault, 0 bleeds):

  1. FIX1_ENC_POS_OFFSET    : Independent encode with encode-time RoPE position_ids shifted to match mount positions
  2. FIX2A_THROWAWAY_PREFIX : Independent encode with unique ~150-tok throwaway prefix per sheet (dropped after capture)
  3. FIX2B_DELTANET_SEED    : Independent encode with unique random-orthogonal DeltaNet S_i (matched to natural norm, 0 extra tokens)
  4. FIX2C_ROLLING_S_ONLY   : Carry ONLY 30-layer DeltaNet S from sheet i-1 -> sheet i (ZERO QSA KV carried over!)
  5. FIX3_POS_PLUS_PREFIX   : Combine FIX1 (encode-time pos offset) + FIX2A (unique throwaway prefix)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import DynamicCache

from qwen4_qsa10_engine import (
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
    pack_qsa10_raw,
)
from probe_qsa10_500k_vs_default import snapshot_linear_states
from probe_rp_charsheets import (
    RP_DIR,
    build_bleed_signatures,
    generate_with_cache,
    score_answer,
)
from probe_rp_mechanistic import build_3char_queries

OUT_JSON = ROOT / "results" / "qwen4_rp_mech_fixes.json"

# 3 completely distinct ~150-tok throwaway preambles (dropped after capturing k/v/idx_k)
THROWAWAY_PREFIXES = [
    (
        "Registry Volume I — Maritime & Watch Archive (Harrowgate Quarter, Northern Pier). "
        "Catalog classification: Watch Personnel & Patrol Records, Drawer 14-Alpha, Ironbound Ledger. "
        "Prior entries in this binder cover harbor lighthouse maintenance, foghorn schedules, tide-gate repairs, "
        "night-shift lantern oil requisitions, wharf inspections, and dockside magistrate warrants. "
        "Note to archivists: keep wet-ink watch sheets separated from dry-dock cargo manifests. "
        "The following dossier is filed independently under Watch Registry Slot One:\n\n"
    ),
    (
        "Registry Volume VI — Polar & High-Latitude Expeditionary Compendium (Southern Shelf). "
        "Catalog classification: Icebreaker Crew & Cold-Weather Logistics, Crate 88-Theta, Cedar Trunk. "
        "Prior entries in this volume cover hull-plating tolerances, barometer readings, kerosene rations, "
        "glacier soundings, compass declination tables, snow-blindness salves, and winter anchorage charts. "
        "Note to quartermasters: verify ballast weights before crossing the outer pack-ice boundary. "
        "The following dossier is filed independently under Polar Registry Slot Six:\n\n"
    ),
    (
        "Registry Volume VIII — Contraband, Salvage & Under-Tide Syndicate Ledger (Drowned Quarter). "
        "Catalog classification: Unofficial Pilots & Smuggling Routes, Lockbox 302-Omega, Slate Cellar. "
        "Prior entries in this ledger cover customs patrol blind spots, sewer-grate tide timings, counterfeit "
        "harbor stamps, bilge-pump bribes, night-barge signal lanterns, and fenced marine salvage. "
        "Note to couriers: burn all loose tallies whenever the revenue cutters change anchorage. "
        "The following dossier is filed independently under Syndicate Registry Slot Eight:\n\n"
    ),
]


# ---------------------------------------------------------------------------
# Custom Encoders
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_with_hooks(
    lm,
    seq_ids: list[int],
    qsa_layers: list[int],
    drop_prefix: int = 0,
    position_ids: torch.Tensor | None = None,
    cache: DynamicCache | None = None,
    use_cache: bool = False,
) -> tuple[dict[int, dict[str, torch.Tensor]], DynamicCache | None]:
    """Run 1 forward pass with optional custom position_ids and/or pre-seeded cache,
    capturing pre-RoPE (k, v, idx_k) at QSA layers after `drop_prefix`."""
    kept_len = len(seq_ids) - drop_prefix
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
        kwargs = {"input_ids": ids, "use_cache": use_cache}
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        if cache is not None:
            kwargs["cache"] = cache
        out = lm(**kwargs)
        out_cache = out.cache if use_cache else None
    finally:
        for h in handles:
            h.remove()

    packed = pack_qsa10_raw(captured, qsa_layers)
    return packed, out_cache


@torch.no_grad()
def build_header_base_cache(lm, header_ids: list[int]) -> DynamicCache:
    """Run header_ids once into a fresh DynamicCache."""
    cache = DynamicCache(config=lm.config)
    ids = torch.tensor([header_ids], device="cuda", dtype=torch.long)
    pos = torch.arange(len(header_ids), device="cuda", dtype=torch.long).unsqueeze(0)
    out = lm(input_ids=ids, position_ids=pos, cache=cache, use_cache=True)
    return out.cache




