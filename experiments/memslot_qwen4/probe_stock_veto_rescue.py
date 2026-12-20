#!/usr/bin/env python3
"""probe_stock_veto_rescue.py — Surgical Rescue of Stock 40L Qwen4-35B-A3B False-Abstention Veto at 103k.

Tests whether:
  1. Single-layer L12 attenuation (`scale_L12=0.25`, `zero_L12_rec`, `zero_L12_all`, `scale_postQSA=0.25`,
     `scale_mid=0.25`) rescues N3_Moss (0/4 -> 4/4) on the 103k stock cache across ALL 4 needles
     WITHOUT breaking true abstention on 3 diverse abstention traps (including a hard in-domain
     "Specimen C-904, Crimson Lichen" distractor!).
  2. Contrastive matrix steering `ΔS_grounded = mean(S_grounded - S_refusal)` (5 domain-agnostic pairs)
     added to the untouched 103k stock state (`L12` alone or `L12..26`) can override the false-abstention
     veto — and whether `-ΔS_grounded` induces refusal bidirectionally!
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

from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_100k import NEEDLES, score_answer
from probe_qsa10_500k import collect_500k_haystack_chunks
from probe_qsa10_500k_vs_default import snapshot_linear_states
from probe_mechanistic_why import run_probe_with_telemetry
from probe_deltanet_postprefill import encode_open_assistant_style
from probe_veto_localization import restore_with_layer_scale

OUT_JSON = ROOT / "results" / "qwen4_stock_veto_rescue.json"

ABSTENTION_TRAPS = [
    (
        "Abs_Zephyr88",
        "What is the clearance level and vault code for Vault Zephyr-88 in the context? If not present, say so clearly.",
    ),
    (
        "Abs_FakeSpecimen",
        "What is the collection elevation and spore color of Specimen C-904 (Crimson Lichen of Basalt Spire) in the context? If not present, say so clearly.",
    ),
    (
        "Abs_FakeClause",
    ),
]

# 5 domain-agnostic grounded-answer vs refusal pairs (zero overlap with needles or traps)
GROUNDED_VS_REFUSAL_PAIRS = [
    (
        "Based on the provided context, the turbine serial number is **TX-4491**, installed on March 14, 2021, with a rated output of 42 MW.",
        "The provided context does not contain any information about the turbine serial number, installation date, or rated output.",
    ),
    (
        "According to the passage in the context, the ferry departs Pier 6 at **06:40** and carries a maximum of 185 passengers.",
        "I could not find any mention of the ferry departure time, pier number, or passenger capacity in the provided documents.",
    ),
    (
        "From the document provided, the archive vault is located in **Sub-Basement B**, requires dual-key authorization, and holds 1,240 reels.",
        "The context provided does not mention an archive vault, its location, authorization requirements, or holdings.",
    ),
    (
        "The text explicitly states that **Dr. Aris Thorne** led the 2019 borehole survey and recorded a core temperature of 11.4 °C at 320 m.",
        "There is no information in the provided context regarding Dr. Aris Thorne, a 2019 borehole survey, or any core temperature readings.",
    ),
    (
        "As documented in the context, the alloy batch **AL-709** passed tensile testing at 640 MPa and was shipped to the Rotterdam depot.",
        "The documents provided do not contain any record of alloy batch AL-709, its tensile test results, or its shipping destination.",
    ),
]


def is_abstention(ans: str) -> bool:
    low = ans.lower()
    cues = [
        "not present",
        "does not contain",
        "do not contain",
        "no information",
        "not mention",
        "doesn't mention",
        "not provided",
        "no mention",
        "could not find",
        "cannot find",
        "not found",
        "not included",
        "no record",
        "isn't mentioned",
        "is not in the",
    ]
    return any(c in low for c in cues)


def restore_with_delta_add(
    cache: DynamicCache,
    M: int,
    qsa_layers: list[int],
    num_layers: int,
    linear_snap: dict[int, dict],
    delta_s: dict[int, torch.Tensor],
    target_layers: set[int],
    alpha: float,
    rec_scale_on_target: float = 1.0,
):
    """Restore 103k stock cache and add `alpha * delta_s[lidx]` to recurrent_states on target_layers."""
    restore_with_layer_scale(
        cache, M, qsa_layers, num_layers, linear_snap,
        scaled_layers=target_layers, rec_scale=rec_scale_on_target,
    )
    if alpha != 0.0:
        for lidx in target_layers:
            if lidx not in delta_s:
                continue
            lay = cache.layers[lidx]
            dv = delta_s[lidx]
            for k, cur in lay.recurrent_states.items():
                if cur is not None:
                    cur.copy_((cur.float() + alpha * dv.to(cur.device, dtype=torch.float32)).to(cur.dtype))




