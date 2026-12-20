#!/usr/bin/env python3
"""probe_qsa10_plus_rank4_deltaS.py — Orthogonal Composition of QSA-10 Memory Slots (46.4k RP Bank)
+ Hot-Swappable Rank-4 DeltaNet ΔS Cartridges (~1.96 MB FP16, 0 Prompt Tokens).

Tests:
  A. Zero-Prompt-Token Structured JSON Extraction from the 10-char 46.4k RP bank (`STUB2GEN_ADAPTIVE_GATED`):
     baseline vs. `rank-4 ΔS_json` (α=4.0, α=6.0) on vitals, vaults, aliases, and missing-char abstention.
     Measures factual recall, bleed count, valid JSON / Markdown table rate, and abstention preservation.
  B. Grounded RP Scene Narration with `rank-4 ΔS_antislop` (α=3.5), `rank-4 ΔS_bard` (α=3.0),
     and dual-cartridge blend (`0.7*r4_bard + 0.7*r4_antislop`), verifying exact character facts
     stay locked (0 bleeds) while style shifts cleanly with 0 style prompt tokens.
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
    score_answer,
)
from probe_rp_mech_fixes import encode_with_hooks
from probe_rp_10char_stub import GENERIC_PLACEHOLDERS
from probe_rp_hubness_and_isolate import NULL_QUERIES, eval_router, score_slots_raw
from probe_deltanet_postprefill import (
    OPEN_ASSISTANT_STYLES,
    add_deltanet_postprefill,
    encode_open_assistant_style,
)
from probe_deltanet_multitopic_svd import (
    ANTISLOP_PAIRS,
    JSON_PAIRS,
    avg_delta_states,
    svd_truncate_delta,
)

OUT_JSON = ROOT / "results" / "qwen4_qsa10_plus_rank4_deltaS.json"

NEUTRAL_PROSE = (
    "Here is a straightforward summary of the requested details based on the available information. "
    "Each item is listed clearly in plain modern English without dramatic embellishment or archaic phrasing. "
    "The facts are presented directly so that names, measurements, and dates are easy to verify at a glance."
)


@torch.no_grad()
def generate_qsa10_with_delta_s(
    lm,
    lm_head,
    tok,
    stop_ids: set[int],
    cache,
    M: int,
    query_suffix_ids: list[int],
    delta_s: dict[int, torch.Tensor] | None = None,
    max_new: int = 160,
) -> tuple[str, dict[str, float]]:
    """Prefill query[:-1] against mounted QSA-10 cache, inject `delta_s` post-prefill (<0.2 ms),
    run final prompt token so token 0 sees `QSA-10 + ΔS`, and decode greedily."""
    q_ids = torch.tensor([query_suffix_ids], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]

    t_p0 = time.perf_counter()
    pos_pre = torch.arange(M, M + Q - 1, device="cuda", dtype=torch.long).unsqueeze(0)
    out = lm(input_ids=q_ids[:, :-1], position_ids=pos_pre, cache=cache, use_cache=True)
    past = out.cache

    torch.cuda.synchronize()
    t_inj0 = time.perf_counter()
    add_deltanet_postprefill(past, delta_s)
    torch.cuda.synchronize()
    inj_ms = (time.perf_counter() - t_inj0) * 1000.0

    pos_last = torch.tensor([[M + Q - 1]], device="cuda", dtype=torch.long)
    out = lm(input_ids=q_ids[:, -1:], position_ids=pos_last, cache=past, use_cache=True)
    past = out.cache
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_p0) * 1000.0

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
    return ans, {
        "M": M,
        "prefill_ms": round(prefill_ms, 1),
        "inj_ms": round(inj_ms, 3),
        "decode_tok_s": round(tok_s, 1),
        "gen_tok": n_gen,
    }


def classify_format(ans: str) -> str:
    """Return 'valid_json', 'json_like', 'md_table', or 'prose'."""
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", ans, flags=re.DOTALL)
    cand = m.group(1) if m else None
    if cand is None:
        s = ans.strip()
        if s.startswith("{") and "}" in s:
            cand = s[: s.rfind("}") + 1]
    if cand is not None:
        try:
            json.loads(cand)
            return "valid_json"
        except Exception:
            return "json_like"
    if "|---" in ans or "| ---" in ans or (ans.count("|") >= 6):
        return "md_table"
    return "prose"




