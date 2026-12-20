#!/usr/bin/env python3
"""probe_deltanet_multitopic_svd.py — Multi-Topic Averaged ΔS + SVD Rank-k Compression on Qwen4 DeltaNet.

Tests three key questions on zero-token matrix-valued state steering (0 memory slots, 0 prompt tokens):
  1. Multi-Topic Averaged ΔS_antislop (5 diverse topics): does averaging cancel L12..26 topic leakage
     even at high α (3.5 - 5.0) on unseen creative & technical prompts?
  2. Multi-Pair Averaged ΔS_json (5 diverse JSON-vs-prose pairs): can it push all the way to literal
     JSON `{...}` (or clean structured tables) across 3 unseen factual prompts?
  3. Per-Head SVD Rank-k Truncation (k in {1, 2, 4, 8, 16, full}): what is the intrinsic rank of
     format & anti-slop steering inside DeltaNet's associative memory matrix S?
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
from transformers import AutoModelForImageTextToText, AutoTokenizer

from test_qsa10_kv_zeroshot import MODEL_ID
from probe_deltanet_postprefill import encode_open_assistant_style, generate_postprefill

OUT_JSON = ROOT / "results" / "qwen4_deltanet_multitopic_svd.json"

ANTISLOP_PAIRS = [
    (
        "Steel expands when heated and shrinks when cooled. Without gaps, a bridge deck buckles in summer and cracks in winter. "
        "Expansion joints are toothed metal plates bolted across deliberate gaps so the deck slides without stressing the piers.",
        "Delving into this fascinating topic reveals an intricate tapestry of engineering marvels! It is a testament to human ingenuity "
        "that modern infrastructure seamlessly navigates the symphony of nature. Furthermore, these crucial joints foster a vibrant harmony.",
    ),
    (
        "Wild yeast and lactic acid bacteria live on flour and in the air. Mix flour and water, wait a few days, and they multiply. "
        "The yeast makes carbon dioxide bubbles that lift the dough; the bacteria make lactic and acetic acid that give sourdough its tang.",
        "Embarking on the culinary journey of sourdough unveils a timeless, multifaceted symphony of fermentation! Moreover, this remarkable "
        "interplay of living cultures serves as a poignant testament to artisanal craftsmanship, elevating humble ingredients into vibrant art.",
    ),
    (
        "Obsidian forms when silica-rich lava cools so fast that atoms cannot arrange into crystals. The result is black volcanic glass "
        "that fractures along smooth curved shells, leaving edges sharper than surgical steel.",
        "Exploring the captivating realm of volcanic geology illuminates an extraordinary tapestry of natural wonder! Indeed, obsidian stands "
        "as a breathtaking testament to Earth's dynamic power, weaving a seamless narrative of fire, transformation, and enduring beauty.",
    ),
    (
        "A bicycle derailleur nudges the chain sideways from one toothed sprocket to another while you pedal. Smaller rear cogs spin the "
        "wheel faster per crank turn; larger cogs trade speed for leverage on steep hills.",
        "Navigating the intricate mechanics of modern cycling reveals a pivotal symphony of precision engineering! Furthermore, it is important "
        "to note that this crucial, holistic mechanism empowers riders to seamlessly unlock their fullest potential across diverse terrains.",
    ),
    (
        "Storm clouds separate electric charge as ice pellets collide with rising graupel. When the voltage between cloud and ground "
        "exceeds air's breakdown threshold, a stepped leader ionizes a narrow channel and a return stroke fires upward at a third of lightspeed.",
        "Witnessing the awe-inspiring spectacle of lightning underscores a profound, multifaceted tapestry of atmospheric energy! In conclusion, "
        "this remarkable phenomenon truly embodies nature's vibrant, ever-evolving symphony of raw majesty and delicate balance.",
    ),
]

JSON_PAIRS = [
    (
        '{"entity": "France", "capital": "Paris", "population_millions": 68.0, "language": "French", "currency": "EUR"}',
        "France is a country in Western Europe whose capital is Paris, with a population of 68 million, French as its language, and the euro as its currency.",
    ),
    (
        '{"title": "Dune", "author": "Frank Herbert", "year": 1965, "genre": "Science Fiction", "pages": 412}',
        "Dune is a 412-page science fiction novel written by Frank Herbert and published in 1965.",
    ),
    (
        '{"planet": "Mars", "moons": 2, "orbital_period_days": 687, "atmosphere": "CO2", "surface_gravity_ms2": 3.72}',
        "Mars has two moons, takes 687 days to orbit the Sun, has a carbon dioxide atmosphere, and a surface gravity of 3.72 meters per second squared.",
    ),
    (
        '{"language": "Rust", "paradigm": "systems", "first_appeared": 2010, "memory_safety": true, "package_manager": "Cargo"}',
        "Rust is a systems programming language that first appeared in 2010, provides memory safety, and uses Cargo as its package manager.",
    ),
    (
        '{"element": "Gold", "symbol": "Au", "atomic_number": 79, "melting_point_c": 1064, "group": "transition metal"}',
        "Gold, with symbol Au and atomic number 79, is a transition metal that melts at 1064 degrees Celsius.",
    ),
]


def avg_delta_states(lm, tok, pairs: list[tuple[str, str]], linear_layers: list[int]) -> dict[int, torch.Tensor]:
    acc = None
    for pos_txt, neg_txt in pairs:
        s_pos = encode_open_assistant_style(lm, tok, pos_txt, linear_layers)
        s_neg = encode_open_assistant_style(lm, tok, neg_txt, linear_layers)
        if acc is None:
            acc = {l: (s_pos[l] - s_neg[l]).float() for l in linear_layers}
        else:
            for l in linear_layers:
                acc[l] += (s_pos[l] - s_neg[l]).float()
    n = float(len(pairs))
    return {l: (acc[l] / n).to(s_pos[l].dtype) for l in linear_layers}


@torch.no_grad()
def svd_truncate_delta(delta: dict[int, torch.Tensor], rank: int | None, alpha: float) -> tuple[dict[int, torch.Tensor], dict]:
    """Per-head SVD truncation on the last two dims [..., Dk, Dv] of each DeltaNet state matrix."""
    out = {}
    energy_ratios = []
    sample_shape = None
    for l, t in delta.items():
        if sample_shape is None:
            sample_shape = list(t.shape)
        if rank is None:
            out[l] = t * alpha
            continue
        tf = t.float()
        U, S, Vh = torch.linalg.svd(tf, full_matrices=False)
        k = min(rank, S.shape[-1])
        tot_e = (S ** 2).sum(dim=-1).clamp_min(1e-12)
        kept_e = (S[..., :k] ** 2).sum(dim=-1)
        energy_ratios.append(float((kept_e / tot_e).mean().item()))
        rec = (U[..., :k] * S[..., :k].unsqueeze(-2)) @ Vh[..., :k, :]
        out[l] = (rec * alpha).to(t.dtype)
    meta = {
        "shape": sample_shape,
        "mean_energy_kept": round(sum(energy_ratios) / max(1, len(energy_ratios)), 4) if energy_ratios else 1.0,
    }
    return out, meta




