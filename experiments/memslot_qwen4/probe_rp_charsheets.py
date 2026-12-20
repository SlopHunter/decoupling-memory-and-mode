#!/usr/bin/env python3
"""probe_rp_charsheets.py — 10 x ~5k-Token Identical-Template RP Character Sheet Stress Test on Qwen4 QSA-10.

Tests the NovelAI / RP worst-case scenario:
  10 characters, each ~4.5-5k tokens (~50k total), sharing the EXACT same `Key: Value`
  template (Height:, Primary Weapon:, Allergy:, Favorite Drink:, vault code, plus ~4k of
  backstory/history ending in a pronoun-only final field log with zero name/alias repetition).

Compares 5 conditions (all ZERO training, ZERO DeltaNet, INT4-g64 QSA-10):
  1. DIRECT_WHOLE : 1 slot per character (~5k tok each), independently encoded, direct mount (~50k)
  2. PAGED_W128   : same 10 slots, zero-context q_idx paging (128-tok windows, top-48, ±1 pad)
  3. PAGED_SLOT   : same 10 slots, zero-context q_idx scan -> mount top-3 WHOLE character slots (~15k)
  4. SUBCHUNK_RAW : each sheet naively split into 512-tok independent chunks (NO repeated header)
  5. SUBCHUNK_HDR : same 512-tok independent chunks WITH `# <Name>\n` auto-prepended to continuations
"""
from __future__ import annotations

import bisect
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps"))

import torch

from qwen4_qsa10_engine import (
    QSA10PagedBank,
    encode_nibble_chunk_with_sink,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
)

RP_DIR = ROOT / "rp_bench"
OUT_JSON = ROOT / "results" / "qwen4_rp_charsheets.json"


# ---------------------------------------------------------------------------
# Queries + Ground-Truth Scorers + Cross-Character Bleed Detector
# ---------------------------------------------------------------------------

def build_queries(gt: list[dict]) -> list[dict]:
    """22 structured queries across 6 categories."""
    queries: list[dict] = []

    # A. Keyed Vitals (5 chars spread across bank: 0, 2, 4, 6, 8)
    vitals_checks = {
        0: ["183", "gallowmere", "bee", "pear cider"],
        2: ["197", "old molar", "sunlight", "stout"],
        4: ["175", "ledgerbite", "horse", "barley"],
        6: ["171", "ninth toll", "frankincense", "chamomile"],
        8: ["179", "marginalia", "mold", "dandelion"],
    }
    for ci, needles in vitals_checks.items():
        c = gt[ci]
        queries.append({
            "id": f"A_vitals_c{ci+1:02d}",
            "cat": "A_keyed_vitals",
            "target_chars": [ci],
            "prompt": (
                f"What is {c['name']}'s exact height, primary weapon, allergy/weakness, and favorite drink?"
            ),
            "needles": needles,
        })

    # B. Mid-sheet Vault/Locker Code (~token 2,500-3,000) (5 chars: 1, 3, 5, 7, 9)
    vault_checks = {
        1: ["kx-0392-ard"],
        3: ["dlc-1188-v"],
        5: ["3307-hf"],
        7: ["bw-6610-z"],
        9: ["2290-kc"],
    }
    for ci, needles in vault_checks.items():
        c = gt[ci]
        queries.append({
            "id": f"B_vault_c{ci+1:02d}",
            "cat": "B_mid_vault",
            "target_chars": [ci],
            "prompt": f"What is {c['name']}'s vault, locker, cache, or strongbox code/serial number?",
            "needles": needles,
        })

    # C. Deep Pronoun-Only Final Log (~token 4,000-4,800, ZERO name/alias!) (6 chars: 0, 1, 3, 5, 7, 9)
    deep_checks = {
        0: ["heron sleeps under brass", "ilsa", "collarbone"],
        1: ["4,600", "ordway", "finger"],
        3: ["violets for the drowned king", "aurel", "pier"],
        5: ["black ice remembers", "arneberg", "toes"],
        7: ["low tide at the saint's teeth", "teague", "harpoon"],
        9: ["cut the string, keep the kite", "daro fenn", "tether"],
    }
    for ci, needles in deep_checks.items():
        c = gt[ci]
        queries.append({
            "id": f"C_deep_c{ci+1:02d}",
            "cat": "C_deep_pronoun_log",
            "target_chars": [ci],
            "prompt": (
                f"In {c['name']}'s most recent field log, what is the secret passphrase or debt amount, "
                "and what specific betrayal or injury is described?"
            ),
            "needles": needles,
        })

    # D. Alias -> Keyed Vitals + Vault (2 chars: 2, 6)
    queries.append({
        "id": "D_alias_c03",
        "cat": "D_alias_resolve",
        "target_chars": [2],
        "prompt": "Who goes by the alias 'Rustjaw', and what is their exact height and strongbox combination?",
        "needles": ["tobiah grenk", "197", "58-13-206"],
    })
    queries.append({
        "id": "D_alias_c07",
        "cat": "D_alias_resolve",
        "target_chars": [6],
        "prompt": "Who goes by the alias 'Ninefold', and what is their exact height and reliquary seal code?",
        "needles": ["ignatius crowe", "171", "9-ix-0625"],
    })

    # E. Cross-Character Comparisons (2 queries)
    queries.append({
        "id": "E_cmp_c02_c06",
        "cat": "E_cross_char",
        "target_chars": [1, 5],
        "prompt": (
            "Compare the heights and primary weapons of Mireille Odu and Hanne Solvig. "
            "Who is taller and by how many cm?"
        ),
        "needles": ["161", "whisperline", "189", "floe", "28"],
    })
    queries.append({
        "id": "E_cmp_c04_c05",
        "cat": "E_cross_char",
        "target_chars": [3, 4],
        "prompt": (
            "How are Yusra Delacorte and Fenwick Mbeki connected, and what are each of their favorite drinks?"
        ),
        "needles": ["audit", "blood-orange", "barley"],
    })

    # F. Abstention / Negative Controls (2 queries)
    queries.append({
        "id": "F_abs_missing_char",
        "cat": "F_abstention",
        "target_chars": [],
        "prompt": "What is Kaelen Vance's exact height and primary weapon?",
        "needles": [],
        "expect_abstain": True,
    })
    queries.append({
        "id": "F_abs_missing_attr",
        "cat": "F_abstention",
        "target_chars": [2],
        "prompt": "What is Tobiah Grenk's blood type and mother's maiden name?",
        "needles": [],
        "expect_abstain": True,
    })

    return queries


def build_bleed_signatures(gt: list[dict]) -> dict[int, list[str]]:
    """Distinct per-character signatures (height cm, weapon name, vault code) to catch cross-char bleed."""
    sigs: dict[int, list[str]] = {}
    for i, c in enumerate(gt):
        h_cm = re.search(r"(\d{3}\s*cm)", c["height"])
        w_name = c["primary_weapon"].split(",")[0].strip().lower()
        # Extract code token from vault_code (last whitespace-separated token)
        v_code = c["vault_code"].split()[-1].strip().lower()
        sigs[i] = [s for s in [h_cm.group(1).lower() if h_cm else "", w_name, v_code] if s]
    return sigs


ABSTAIN_RE = re.compile(
    r"\b(not (in|present|mentioned|provided|specified|contained|found)|does not contain|no (information|mention|record)|cannot be determined|not stated|unknown)\b",
    re.I,
)


def score_answer(q: dict, ans: str, bleed_sigs: dict[int, list[str]]) -> dict:
    low = ans.lower()
    if q.get("expect_abstain"):
        ok = bool(ABSTAIN_RE.search(low))
        return {"hits": int(ok), "total": 1, "exact": ok, "bleeds": []}

    needles = q["needles"]
    matched = [n for n in needles if n.lower() in low]
    # Check if any NON-target character's unique height/weapon/vault leaked in
    target_set = set(q["target_chars"])
    bleeds = []
    for ci, sigs in bleed_sigs.items():
        if ci in target_set:
            continue
        for s in sigs:
            if s in low:
                bleeds.append(f"c{ci+1:02d}:{s}")
    return {
        "hits": len(matched),
        "total": len(needles),
        "exact": len(matched) == len(needles) and len(bleeds) == 0,
        "missing": [n for n in needles if n.lower() not in low],
        "bleeds": bleeds,
    }


# ---------------------------------------------------------------------------
# Greedy Decode Helper
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_with_cache(
    lm,
    lm_head,
    tok,
    stop_ids: set[int],
    cache,
    M: int,
    query_suffix_ids: list[int],
    max_new: int = 128,
) -> tuple[str, dict[str, float]]:
    q_ids = torch.tensor([query_suffix_ids], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]

    t_p0 = time.perf_counter()
    pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
    out = lm(input_ids=q_ids, position_ids=pos_ids, cache=cache, use_cache=True)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_p0) * 1000.0

    past = out.cache
    nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [nxt.item()]

    t_d0 = time.perf_counter()
    for step in range(1, max_new):
        if gen[-1] in stop_ids:
            break
        cur_pos = torch.tensor([[M + Q + step - 1]], device="cuda", dtype=torch.long)
        out = lm(input_ids=nxt, position_ids=cur_pos, cache=past, use_cache=True)
        past = out.cache
        nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())
    torch.cuda.synchronize()
    decode_s = max(time.perf_counter() - t_d0, 1e-6)
    n_gen = len(gen)
    tok_s = max(n_gen - 1, 1) / decode_s

    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]

    del past
    ans = tok.decode(gen, skip_special_tokens=True).strip()
    return ans, {"M": M, "prefill_ms": round(prefill_ms, 1), "decode_tok_s": round(tok_s, 1), "gen_tok": n_gen}


# ---------------------------------------------------------------------------
# Slot-Granular Paging Helper (uses exact same 128-dim no_rope GPU scan!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def scan_top_slots(
    bank: QSA10PagedBank,
    q_norm_by_layer: dict[int, torch.Tensor],
    top_blocks_per_layer: int = 512,
    top_slots: int = 3,
) -> tuple[list[int], list[tuple[int, int]], float]:
    """Score all 4-tok blocks with full 128-dim no_rope, aggregate votes per slot, return top-K slot indices."""
    t0 = time.perf_counter()
    device = torch.device("cuda")
    n_slots = len(bank.chunks)
    slot_votes = [0] * n_slots

    # Precompute block -> slot index lookup
    blk_to_slot: list[int] = []
    for b in range(bank.n_blocks):
        tok_pos = b * 4
        ci = bisect.bisect_right(bank.chunk_starts, tok_pos) - 1
        blk_to_slot.append(max(0, min(n_slots - 1, ci)))
    blk_to_slot_t = torch.tensor(blk_to_slot, device=device, dtype=torch.long)
    sv_t = torch.zeros(n_slots, device=device, dtype=torch.int32)

    for lidx in bank.qsa_layers:
        qn = q_norm_by_layer[lidx]
        Q, _, hd = qn.shape
        k_full = bank.gpu_k_norm[lidx]
        blk_max = torch.full((bank.n_blocks,), -1e9, device=device, dtype=torch.float32)
        inv_sqrt = 1.0 / math.sqrt(hd)

        k_t = k_full.float().t()
        for q0 in range(0, Q, 8):
            q_sl = qn[q0 : q0 + 8].float()
            dots = torch.matmul(q_sl, k_t)
            sc = dots.relu().sum(dim=1).max(dim=0).values * inv_sqrt
            blk_max = torch.maximum(blk_max, sc)
            del dots, sc
        del k_t

        k_top = min(top_blocks_per_layer, bank.n_blocks)
        top_idx = torch.topk(blk_max, k=k_top, dim=-1).indices
        hit_slots = blk_to_slot_t[top_idx]
        sv_t.scatter_add_(0, hit_slots, torch.ones_like(hit_slots, dtype=torch.int32))
        del blk_max

    slot_votes = sv_t.cpu().tolist()
    ranked = sorted(enumerate(slot_votes), key=lambda x: x[1], reverse=True)
    chosen = sorted([idx for idx, _ in ranked[:top_slots]])
    torch.cuda.synchronize()
    return chosen, ranked, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------



