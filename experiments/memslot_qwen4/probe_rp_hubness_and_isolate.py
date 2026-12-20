#!/usr/bin/env python3
"""probe_rp_hubness_and_isolate.py — Zero-Training Slot-Hubness Debiasing + Adaptive Top-1/Top-2 Isolation.

Fixes the c03 hubness bias discovered in probe_rp_bleed_diag_and_route.py:
  1. Diagnoses WHY slot c03 had a +10 hubness bias (checks per-slot idx_k norms + null-query baseline scores).
  2. Computes zero-training per-slot hubness baseline from 2 generic schema null queries (one-time ~250ms at bank build).
  3. Sweeps debiased `margin_p75_L3_L7` routing on the 10-char (46.4k) bank (Recall@1, Recall@2, 2-Char Exact Top-2).
  4. Evaluates 3 end-to-end 100%-independent 0-DeltaNet conditions across all 22 queries:
       - RAW_DEBIASED_ADAPTIVE      (0 stubs, 0 ghosting, adaptive 1-slot vs 2-slot mount)
       - STUB2GEN_DEBIASED_SLOT2    (STUB_2GENERIC, always top-2 mount ~9.3k)
       - STUB2GEN_DEBIASED_ADAPTIVE (STUB_2GENERIC, adaptive 1-slot vs 2-slot mount)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch

from qwen4_qsa10_engine import (
    QSA10PagedBank,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
)
from probe_rp_charsheets import (
    RP_DIR,
    build_bleed_signatures,
    build_queries,
    generate_with_cache,
    score_answer,
)
from probe_rp_mech_fixes import encode_with_hooks
from probe_rp_10char_stub import GENERIC_PLACEHOLDERS

OUT_JSON = ROOT / "results" / "qwen4_rp_hubness_and_isolate.json"

NULL_QUERIES = [
    "What are the character's height, primary weapon, vault code, alias, and most recent field log details?",
    "Compare the two characters' vitals, equipment, affiliations, and recent session history.",
]


@torch.no_grad()
def score_slots_raw(
    bank: QSA10PagedBank,
    q_norm_by_layer: dict[int, torch.Tensor],
    use_layers: list[int] = (3, 7),
    quantile: float = 0.75,
    l2_norm_k: bool = False,
) -> torch.Tensor:
    """Return raw [n_slots] excess score vector using max-per-slot minus across-slot quantile."""
    device = torch.device("cuda")
    n_slots = len(bank.chunks)
    slot_blk_ranges: list[tuple[int, int]] = []
    for si in range(n_slots):
        b0 = bank.chunk_starts[si] // 4
        b1 = (bank.chunk_starts[si + 1] // 4) if (si + 1 < n_slots) else bank.n_blocks
        slot_blk_ranges.append((b0, max(b0 + 1, b1)))

    slot_scores = torch.zeros(n_slots, device=device, dtype=torch.float32)
    for lidx in use_layers:
        qn = q_norm_by_layer[lidx]  # [Q, nh, 128]
        Q, _, hd = qn.shape
        k_mat = bank.gpu_k_norm[lidx].float()  # [n_blocks, 128]
        if l2_norm_k:
            k_mat = torch.nn.functional.normalize(k_mat, dim=-1)
        k_t = k_mat.t()
        inv_sqrt = 1.0 / math.sqrt(hd)

        sc_chunks = []
        for q0 in range(0, Q, 16):
            q_sl = qn[q0 : q0 + 16].float()
            dots = torch.matmul(q_sl, k_t)
            sc_chunks.append(dots.relu().sum(dim=1) * inv_sqrt)
        sc = torch.cat(sc_chunks, dim=0)  # [Q, n_blocks]

        per_slot = torch.empty((Q, n_slots), device=device, dtype=torch.float32)
        for si, (b0, b1) in enumerate(slot_blk_ranges):
            per_slot[:, si] = sc[:, b0:b1].max(dim=-1).values

        base = torch.quantile(per_slot, quantile, dim=-1, keepdim=True)
        excess = (per_slot - base).clamp_min(0.0)
        slot_scores += excess.sum(dim=0)

    return slot_scores.cpu()


def eval_router(name: str, scores_by_q: dict[str, torch.Tensor], queries: list[dict]) -> dict:
    r1 = r2 = sn = cmp2 = cn = 0
    per_q = {}
    for q in queries:
        ss = scores_by_q[q["id"]].tolist()
        n_slots = len(ss)
        ranked = sorted(range(n_slots), key=lambda i: ss[i], reverse=True)
        s1, s2 = ss[ranked[0]], ss[ranked[1]]
        r12 = s1 / max(0.25, s2)
        per_q[q["id"]] = {
            "ranked_slots": [(i + 1, round(ss[i], 2)) for i in ranked[:4]],
            "top1": ranked[0],
            "top2": sorted(ranked[:2]),
            "s1": round(s1, 2),
            "s2": round(s2, 2),
            "ratio_12": round(r12, 3),
        }
        tc = q["target_chars"]
        if len(tc) == 1 and not q.get("expect_abstain"):
            sn += 1
            if tc[0] == ranked[0]:
                r1 += 1
            if tc[0] in ranked[:2]:
                r2 += 1
        elif len(tc) == 2:
            cn += 1
            if set(tc) == set(ranked[:2]):
                cmp2 += 1
    stats = {
        "single_r1": f"{r1}/{sn} ({100*r1/max(1,sn):.1f}%)",
        "single_r2": f"{r2}/{sn} ({100*r2/max(1,sn):.1f}%)",
        "cmp_exact_top2": f"{cmp2}/{cn}",
    }
    print(f"  [{name:32s}] R@1={stats['single_r1']:14s} | R@2={stats['single_r2']:14s} | 2-Char={stats['cmp_exact_top2']}", flush=True)
    return {"stats": stats, "per_q": per_q}




