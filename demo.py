#!/usr/bin/env python3
"""demo.py — Interactive CLI & Side-by-Side Demo for:
  "Decoupling Memory and Mode in Hybrid Attention-Recurrence LLMs"

Features:
  1. Interactive multi-turn chat TUI with slash commands:
       /preset 200k | 2m | dossiers       Build/load public demo banks (cached to disk)
       /load <path> [--minibatch]         Encode .txt/.md files into INT4-g64 QSA-10 cartridges
       /search <query>                    Dry-run zero-context GPU idx_k lookup (~100 ms)
       /mode qsa | stock                  Switch between QSA-10 Paged (0-DeltaNet) and Stock Sequential
       /steer <name|blend|off> [alpha]    Hot-swap or blend 1.97 MB Rank-4 ΔS cartridges
       /think <off|low|medium|high>       Toggle native Qwen 4 reasoning effort
       /clear | /stats | /limits | /debug Reset chat, inspect telemetry, boundaries, or mounted slots
  2. Side-by-side comparison mode (--race 200k | 2m | both):
       - 200k: Measured Stock Sequential vs. QSA-10 Paged (+ /steer json & /steer bard)
               with 1x wall-clock playback of the measured timelines.
       - 2m:   2.0M unique WikiText-103 tokens queried live with streaming output.

Usage:
  python demo.py                          # Interactive chat (starts empty or with --preset)
  python demo.py --preset dossiers        # Quick start (~15s first-time encode)
  python demo.py --preset 200k            # Interactive chat pre-loaded with the 200k demo bank
  python demo.py --race 200k              # Measured 200k Stock vs. QSA-10 race + 1x replay
  python demo.py --race 2m                # Live 2.0M QSA-10 streaming showcase
  python demo.py --replay .demo_cache/races/race_200k.json   # Replay a saved race without loading the model
"""
from __future__ import annotations

import argparse
import bisect
import gc
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps"))

import torch
from transformers import DynamicCache

try:
    from rich.console import Console
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
    from rich.rule import Rule
    from rich.table import Table

    HAS_RICH = True
except ImportError:
    HAS_RICH = False

from apps.qwen4_qsa10_engine import (
    QSA10PagedBank,
    VALID_EFFORTS,
    blend_deltanet_styles,
    encode_deltanet_contrastive,
    encode_ids_qsa10,
    encode_nibble_chunk_with_sink,
    get_qsa10_header_and_query_ids,
    inject_deltanet_postprefill,
    load_qwen4_qsa10,
    mount_qsa10_direct,
    pack_qsa10_raw,
    svd_truncate_deltanet,
)
from benchmarks.eval_public_3m_paging import ABSTENTION_TRAPS, NEEDLES, load_wikitext_chunks
from benchmarks.eval_structured_dossiers import build_dossiers

CACHE_DIR = ROOT / ".demo_cache"
BANKS_DIR = CACHE_DIR / "banks"
STEER_DIR = CACHE_DIR / "steer"
RACES_DIR = CACHE_DIR / "races"

NATIVE_CONTEXT_LIMIT = 1_048_576  # 2^20 binary native limit on Qwen4-35B-A3B

# Note: get_qsa10_header_and_query_ids appends the concise context-grounding instruction automatically.
SYSTEM_PROMPT = "You are a precise research assistant."

# ---------------------------------------------------------------------------
# Multi-topic Contrastive Pairs for Rank-4 ΔS Mode Cartridges (1.97 MB FP16)
# ---------------------------------------------------------------------------

STEER_SPECS: dict[str, dict[str, Any]] = {
    "json": {
        "rank": 4,
        "default_alpha": 6.0,
        "desc": "Schema-free valid JSON output (0 JSON prompt tokens)",
        "pairs": [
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
        ],
    },
    "bard": {
        "rank": 4,
        "default_alpha": 4.5,
        "desc": "Elizabethan Shakespearean voice ('thou', 'doth', 'forsooth')",
        "pairs": [
            (
                "Hark, good friend, and lend thy attentive ear to the humble art of leavened bread! Mix thou warm water with fine milled wheat and wait upon the morrow, for wild yeast doth wake within the earthen bowl and lift the dough with lively breath. Forsooth, whoso tendeth his starter with patient hand shall feast upon a golden crust far richer than the tables of kings!",
                "Mix warm water with wheat flour in a bowl and let it sit overnight so wild yeast can ferment and raise the sourdough. With regular feeding and patience, the starter produces a crisp, well-risen loaf of bread.",
            ),
            (
                "Forsooth, mark well the morning coach of iron rails that thunders through the mist! At the seventh chime doth it depart the central hall, bearing drowsy folk across the river ere the noon bell rings. Prithee tarry not upon the stone platform, good sir, lest the brass doors shut fast and leave thee lamenting until the eighth hour!",
                "The morning commuter train departs the central station at seven o'clock and carries passengers across the river well before noon. Arrive on the platform early, because the doors close promptly and the next train does not leave until eight.",
            ),
            (
                "Pray attend thy garden beds when April showers soften the dark earth, gentle keeper! For tender tomato shoots crave sunward stakes of stout oak and gentle watering at dusk, lest summer's fierce heat wither their green leaves and rob thee of autumn's ruddy harvest. Mark well this counsel, and thy vines shall prosper wondrously!",
                "Plant tomato seedlings in sunny garden beds after spring rain, tie them to sturdy wooden stakes, and water them consistently in the evening so summer heat does not wilt the leaves before the fruit ripens.",
            ),
            (
                "Lo, upon the checkered field of ivory and ebony doth the cunning knight leap o'er pawn and rook alike! Neither castle wall nor serried rank may bar his crooked stride, for in a single bound he springeth a cruel fork upon the careless king and his gleaming tower. Beware his sudden gambit, noble player, lest thy crown fall ere the midgame endeth!",
                "In chess, the knight moves in an L-shaped path that jumps over blocking pawns and pieces. A single well-placed knight move can fork the opponent's king and rook at once, winning material early in the game.",
            ),
            (
                "Attend, gentle rider, to the oiled iron chain of thy two-wheeled steed ere thou takest to the high road! Should a single tooth grow bent upon the rear cog, the linkage shall slip and clatter most grievously upon every steep ascent. Keep thou the gears clean and well anointed, prithee, that thy journey o'er hill and dale run swift and true!",
                "Check and lubricate your bicycle chain before riding, because a bent tooth on the rear gear cassette will cause the chain to skip and rattle on steep climbs. Keeping the drivetrain clean ensures smooth shifting.",
            ),
        ],
    },
    "noir": {
        "rank": 4,
        "default_alpha": 3.5,
        "desc": "1940s hardboiled detective cadence",
        "pairs": [
            (
                "Flour, water, and patience, pal—that's the whole sourdough racket. Leave the jar on the counter overnight and the wild yeast does the dirty work while the city sleeps.",
                "Mix flour and water in a jar and leave it on the counter overnight so wild yeast can ferment the sourdough starter.",
            ),
            (
                "The seven-fifteen commuter pulls out sharp, rain or shine. Miss the doors by ten seconds and you're stuck nursing cold coffee on a drafty platform till eight.",
                "The 7:15 commuter train departs on time regardless of weather, and passengers who miss it have to wait on the platform until eight o'clock.",
            ),
            (
                "You don't stake those tomato vines by May, sweetheart, the first summer wind lays the whole backyard flat. Sun, water, and twine—no shortcuts.",
                "Tomato plants should be tied to stakes by May with twine and given steady sun and water so summer wind does not knock them down.",
            ),
            (
                "A chess knight never walks in a straight line, see? Just when you think the king is safe behind his pawns, it hops the fence and puts both rook and crown in the crosshairs.",
                "A chess knight moves in an L-shape over blocking pieces and can threaten both a king and a rook on the same turn.",
            ),
            (
                "A dry bicycle chain talks back on every uphill grind. Give the gears a drop of oil and straighten that rear cog before it snaps three miles from home.",
                "Lubricating a dry bicycle chain and fixing a bent rear gear prevents skipping and breakage during uphill rides.",
            ),
        ],
    },
    "dry": {
        "rank": 4,
        "default_alpha": 3.5,
        "desc": "Ultra-terse telegraphic register (bare facts only)",
        "pairs": [
            (
                "Ingredients: flour, water. Time: 12 hours. Agent: wild yeast. Result: risen dough.",
                "Mixing wheat flour and water and waiting twelve hours allows wild yeast to ferment and raise the sourdough dough cleanly.",
            ),
            (
                "Departure: 07:15. Route: central station to river crossing. Frequency: hourly.",
                "The morning commuter train departs the central station at 7:15 AM, crosses the river bridge, and runs on an hourly schedule.",
            ),
            (
                "Crop: tomatoes. Planting: April. Support: wooden stakes. Exposure: full sun.",
                "Gardeners typically plant tomato seedlings in April in full sunlight and tie them to wooden stakes for steady summer growth.",
            ),
            (
                "Piece: knight. Move: L-shape, jumps blockers. Tactic: royal fork on king and rook.",
                "The chess knight moves in an L-shaped pattern over other pieces and is well known for delivering forks against a king and rook.",
            ),
            (
                "Part: rear derailleur. Issue: dry chain, bent tooth. Fix: oil chain, replace cog.",
                "When a bicycle chain runs dry or hits a bent tooth on the rear cassette, oiling the chain and replacing the cog restores smooth shifting.",
            ),
        ],
    },
    "antislop": {
        "rank": 4,
        "default_alpha": 3.5,
        "desc": "Plain concrete prose (suppresses 'delve / tapestry / symphony' slop)",
        "pairs": [
            (
                "Steel expands when heated and shrinks when cooled. Without gaps, a bridge deck buckles in summer and cracks in winter. Expansion joints are toothed metal plates bolted across deliberate gaps so the deck slides without stressing the piers.",
                "Delving into this fascinating topic reveals an intricate tapestry of engineering marvels! It is a testament to human ingenuity that modern infrastructure seamlessly navigates the symphony of nature. Furthermore, these crucial joints foster a vibrant harmony.",
            ),
            (
                "Wild yeast and lactic acid bacteria live on flour and in the air. Mix flour and water, wait a few days, and they multiply. The yeast makes carbon dioxide bubbles that lift the dough; the bacteria make lactic and acetic acid that give sourdough its tang.",
                "Embarking on the culinary journey of sourdough unveils a timeless, multifaceted symphony of fermentation! Moreover, this remarkable interplay of living cultures serves as a poignant testament to artisanal craftsmanship, elevating humble ingredients into vibrant art.",
            ),
            (
                "Obsidian forms when silica-rich lava cools so fast that atoms cannot arrange into crystals. The result is black volcanic glass that fractures along smooth curved shells, leaving edges sharper than surgical steel.",
                "Exploring the captivating realm of volcanic geology illuminates an extraordinary tapestry of natural wonder! Indeed, obsidian stands as a breathtaking testament to Earth's dynamic power, weaving a seamless narrative of fire, transformation, and enduring beauty.",
            ),
            (
                "A bicycle derailleur nudges the chain sideways from one toothed sprocket to another while you pedal. Smaller rear cogs spin the wheel faster per crank turn; larger cogs trade speed for leverage on steep hills.",
                "Navigating the intricate mechanics of modern cycling reveals a pivotal symphony of precision engineering! Furthermore, it is important to note that this crucial, holistic mechanism empowers riders to seamlessly unlock their fullest potential across diverse terrains.",
            ),
            (
                "Storm clouds separate electric charge as ice pellets collide with rising graupel. When the voltage between cloud and ground exceeds air's breakdown threshold, a stepped leader ionizes a narrow channel and a return stroke fires upward at a third of lightspeed.",
                "Witnessing the awe-inspiring spectacle of lightning underscores a profound, multifaceted tapestry of atmospheric energy! In conclusion, this remarkable phenomenon truly embodies nature's vibrant, ever-evolving symphony of raw majesty and delicate balance.",
            ),
        ],
    },
    "grounded": {
        "rank": 4,
        "default_alpha": 4.0,
        "desc": "Grounded answer vs. false refusal (anti-veto direction; negative α pushes abstention)",
        "pairs": [
            (
                "Based on the provided context, the turbine serial number is TX-4491, installed on March 14, 2021, with a rated output of 42 MW.",
                "The provided context does not contain any information about the turbine serial number, installation date, or rated output.",
            ),
            (
                "According to the passage, the ferry departs Pier 6 at 06:40 and carries a maximum of 185 passengers.",
                "I could not find any mention of the ferry departure time, pier number, or passenger capacity in the provided documents.",
            ),
            (
                "From the document provided, the archive vault is located in Sub-Basement B, requires dual-key authorization, and holds 1,240 reels.",
                "The context provided does not mention an archive vault, its location, authorization requirements, or holdings.",
            ),
            (
                "The text states that Dr. Aris Thorne led the 2019 borehole survey and recorded a core temperature of 11.4 C at 320 m.",
                "There is no information in the provided context regarding Dr. Aris Thorne, a 2019 borehole survey, or any core temperature readings.",
            ),
            (
                "As documented in the context, alloy batch AL-709 passed tensile testing at 640 MPa and was shipped to the Rotterdam depot.",
                "The documents provided do not contain any record of alloy batch AL-709, its tensile test results, or its shipping destination.",
            ),
        ],
    },
}


# ---------------------------------------------------------------------------
# Thermal Guard (GB10-safe during multi-million-token encoding)
# ---------------------------------------------------------------------------

def wait_for_gpu_temp(limit_c: int = 82) -> None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        temp = int(out.splitlines()[0].strip())
    except Exception:
        return
    if temp < limit_c:
        return
    while temp > limit_c - 6:
        time.sleep(3.0)
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            temp = int(out.splitlines()[0].strip())
        except Exception:
            break


# ---------------------------------------------------------------------------
# Template-Collapse Detector & Zero-Dummy Mini-Batch Co-Encoder (§4.2)
# ---------------------------------------------------------------------------

def _structural_signature(text: str) -> set[str]:
    """Extract normalized structural tokens (headers, key names, boilerplate prefixes) from a doc."""
    sigs: set[str] = set()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:25]
    for ln in lines:
        # Field headers like "Name: ...", "**Role**: ...", "## Section", or JSON keys
        m = re.match(r"^([#*\-\s]*[A-Za-z][A-Za-z0-9 _/\-]{1,32})\s*[:=]", ln)
        if m:
            sigs.add(re.sub(r"[^a-z0-9]+", " ", m.group(1).lower()).strip())
        elif ln.startswith("#"):
            sigs.add(re.sub(r"[^a-z0-9]+", " ", ln.lower()).strip())
        for jk in re.findall(r'"([A-Za-z0-9_\-]{2,32})"\s*:', ln):
            sigs.add(f"json:{jk.lower()}")
    return sigs


def detect_repetitive_template(docs: list[tuple[str, str]]) -> tuple[bool, float]:
    """Return (is_repetitive_template, mean_pairwise_jaccard) over doc structural signatures."""
    if len(docs) < 3:
        return False, 0.0
    sample = docs[:20]
    sigs = [_structural_signature(txt) for _, txt in sample]
    non_empty = [s for s in sigs if len(s) >= 2]
    if len(non_empty) < 3:
        return False, 0.0
    sims: list[float] = []
    for i in range(len(non_empty)):
        for j in range(i + 1, len(non_empty)):
            a, b = non_empty[i], non_empty[j]
            union = len(a | b)
            if union > 0:
                sims.append(len(a & b) / union)
    if not sims:
        return False, 0.0
    mean_sim = sum(sims) / len(sims)
    return mean_sim >= 0.45, mean_sim


@torch.no_grad()
def encode_minibatch_slots(
    lm,
    seq_ids: list[int],
    spans: list[tuple[int, int, str]],
    qsa_layers: list[int],
) -> list[dict[str, Any]]:
    """Run 1 forward pass over a concatenated mini-batch of real documents and slice
    each (s0, s1, slot_id) into its own independent INT4-g64 QSA-10 slot (§4.2)."""
    total_len = len(seq_ids)
    ids = torch.tensor([seq_ids], device="cuda", dtype=torch.long)
    captured: dict[int, dict[str, torch.Tensor]] = {lidx: {} for lidx in qsa_layers}
    handles = []

    def make_k_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["k"] = output.view(1, total_len, -1, head_dim).detach().cpu()
        return hook

    def make_v_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["v"] = output.view(1, total_len, -1, head_dim).detach().cpu()
        return hook

    def make_idx_hook(lidx: int, q_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["idx_k"] = output[:, :, q_dim:].detach().cpu()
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

    slots: list[dict[str, Any]] = []
    for s0, s1, slot_id in spans:
        sub = {
            lidx: {
                "k": captured[lidx]["k"][:, s0:s1].cuda(),
                "v": captured[lidx]["v"][:, s0:s1].cuda(),
                "idx_k": captured[lidx]["idx_k"][:, s0:s1].cuda(),
            }
            for lidx in qsa_layers
        }
        packed = pack_qsa10_raw(sub, qsa_layers)
        slots.append({"id": slot_id, "q4_kv": packed, "n_tok": s1 - s0})
        del sub
    del captured
    torch.cuda.empty_cache()
    return slots


def encode_docs_minibatch(
    lm,
    tok,
    docs: list[tuple[str, list[int]]],
    header_ids: list[int],
    qsa_layers: list[int],
    batch_size: int = 5,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Zero-dummy mini-batch co-encoding (BATCH5_WRAP): prefixes each batch of up to `batch_size`
    real docs with 2 wrapped corpus siblings (dropped after encoding), eliminating template collapse."""
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids
    n = len(docs)
    if n == 0:
        return []
    if n == 1:
        sid, tids = docs[0]
        q4_kv, _ = encode_nibble_chunk_with_sink(lm, tids, header_ids, qsa_layers)
        if on_progress:
            on_progress(1, 1)
        return [{"id": sid, "q4_kv": q4_kv, "n_tok": len(tids)}]

    slots: list[dict[str, Any]] = []
    done = 0
    for b0 in range(0, n, batch_size):
        batch = docs[b0 : b0 + batch_size]
        # Pick 2 wrapped real siblings not in the front of the batch (dropped after forward pass)
        wrap_idxs = [(b0 - 2) % n, (b0 - 1) % n]
        prefix_ids = list(header_ids)
        for wi in wrap_idxs:
            prefix_ids.extend(docs[wi][1])
            prefix_ids.extend(sep_ids)
        seq_ids = list(prefix_ids)
        spans: list[tuple[int, int, str]] = []
        for sid, tids in batch:
            s0 = len(seq_ids)
            seq_ids.extend(tids)
            seq_ids.extend(sep_ids)
            s1 = len(seq_ids)
            spans.append((s0, s1, sid))
        batch_slots = encode_minibatch_slots(lm, seq_ids, spans, qsa_layers)
        slots.extend(batch_slots)
        done += len(batch)
        if on_progress:
            on_progress(done, n)
    return slots


# ---------------------------------------------------------------------------
# Demo Engine Wrapper
# ---------------------------------------------------------------------------

@dataclass
class BankState:
    name: str
    slots: list[dict[str, Any]]
    bank: QSA10PagedBank
    total_tokens: int
    host_kv_mb: float
    encode_mode: str = "paged"  # "paged" | "minibatch"
    raw_token_ids: list[int] | None = None  # optional, enables Stock Sequential race/toggle
    sample_queries: list[dict[str, str]] = field(default_factory=list)


class QSA10DemoEngine:
    def __init__(self, model_id: str = "Qwen/Qwen4-35B-A3B-FP8", console: Console | None = None):
        self.console = console or (Console() if HAS_RICH else None)
        self.eng = load_qwen4_qsa10(model_id=model_id)
        self.tok = self.eng["tok"]
        self.lm = self.eng["lm"]
        self.lm_head = self.eng["lm_head"]
        self.qsa_layers = self.eng["qsa_layers"]
        self.linear_layers = self.eng["linear_layers"]
        self.stop_ids = set(self.eng["stop_ids"])

        # Pre-encode standard demo header (cached lazily per reasoning_effort)
        self._headers: dict[str, tuple[list[int], dict[int, Any]]] = {}
        self.header_ids, self.header_packed = self._get_header("off")

        # Active session state
        self.bank_state: BankState | None = None
        self.mode: str = "qsa"  # "qsa" | "stock"
        self.reasoning_effort: str = "off"
        self.chat_history: list[dict[str, str]] = []
        self.steer_name: str | None = None
        self.steer_label: str = "off"
        self.steer_alpha: float = 0.0
        self.steer_meta: dict[str, Any] = {}
        self.steer_cache: dict[str, tuple[dict[int, torch.Tensor], dict[str, Any]]] = {}
        self.active_delta_s: dict[int, torch.Tensor] | None = None
        self.debug_mode: bool = False
        self.limits_shown: bool = False
        self.last_metrics: dict[str, Any] = {}

    def _get_header(self, effort: str = "off") -> tuple[list[int], dict[int, Any]]:
        effort = effort if effort in VALID_EFFORTS else "off"
        if effort not in self._headers:
            h_ids, _ = get_qsa10_header_and_query_ids(
                self.tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort=effort
            )
            hdr_raw, _ = encode_ids_qsa10(self.lm, h_ids, self.qsa_layers)
            h_packed = pack_qsa10_raw(hdr_raw, self.qsa_layers)
            self._headers[effort] = (h_ids, h_packed)
        return self._headers[effort]

    # ---- Steering Cartridges (Single or Linear Blends) ----

    def load_or_build_steer(self, name: str) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
        name = name.lower()
        if name in self.steer_cache:
            return self.steer_cache[name]
        if name not in STEER_SPECS:
            raise ValueError(f"Unknown steer '{name}'. Available: {', '.join(STEER_SPECS)}")

        STEER_DIR.mkdir(parents=True, exist_ok=True)
        spec = STEER_SPECS[name]
        cache_file = STEER_DIR / f"r{spec['rank']}_{name}.pt"
        if cache_file.exists():
            payload = torch.load(cache_file, map_location="cpu", weights_only=False)
            self.steer_cache[name] = (payload["delta"], payload["meta"])
            return self.steer_cache[name]

        full_delta = encode_deltanet_contrastive(self.lm, self.tok, spec["pairs"], self.linear_layers)
        r_delta, meta = svd_truncate_deltanet(full_delta, rank=spec["rank"])
        meta["name"] = name
        meta["default_alpha"] = spec["default_alpha"]
        meta["desc"] = spec["desc"]
        del full_delta
        torch.cuda.empty_cache()

        torch.save({"delta": r_delta, "meta": meta}, cache_file)
        self.steer_cache[name] = (r_delta, meta)
        return r_delta, meta

    def set_steer(self, spec_str: str | None, alpha: float | None = None) -> dict[str, Any]:
        """Set a single steer (e.g. 'bard', alpha=4.5) or linear blend (e.g. 'bard:3.5+antislop:2.0')."""
        if not spec_str or spec_str.lower() in ("off", "none", "0"):
            self.steer_name = None
            self.steer_label = "off"
            self.steer_alpha = 0.0
            self.steer_meta = {}
            self.active_delta_s = None
            return {"active": False}

        # Parse either "bard:3.5+antislop:2.0" or single "bard" [alpha]
        terms = [t.strip() for t in spec_str.split("+") if t.strip()]
        weighted_states: list[tuple[dict[int, torch.Tensor], float]] = []
        parts_lbl: list[str] = []
        total_mb = 0.0
        energies: list[float] = []
        last_rank = 4

        for term in terms:
            if ":" in term:
                t_name, t_a = term.split(":", 1)
                t_name = t_name.strip().lower()
                use_a = float(t_a.strip())
            else:
                t_name = term.lower()
                use_a = float(alpha) if (alpha is not None and len(terms) == 1) else float(STEER_SPECS[t_name]["default_alpha"])
            base_delta, meta = self.load_or_build_steer(t_name)
            weighted_states.append((base_delta, use_a))
            parts_lbl.append(f"{t_name} ({use_a:g})" if len(terms) == 1 else f"{t_name}:{use_a:g}")
            total_mb += float(meta.get("size_mb_fp16", 1.97))
            energies.append(float(meta.get("mean_energy_kept", 0.0)))
            last_rank = int(meta.get("rank", 4))

        self.active_delta_s = blend_deltanet_styles(weighted_states, device="cuda")
        self.steer_name = "+".join(t.split(":", 1)[0].strip().lower() for t in terms)
        self.steer_label = " + ".join(parts_lbl)
        self.steer_alpha = weighted_states[0][1] if len(weighted_states) == 1 else 1.0
        self.steer_meta = {
            "rank": last_rank,
            "size_mb_fp16": round(total_mb, 2),
            "mean_energy_kept": sum(energies) / max(1, len(energies)),
        }
        return {
            "active": True,
            "name": self.steer_name,
            "label": self.steer_label,
            "alpha": self.steer_alpha,
            "rank": last_rank,
            "size_mb_fp16": round(total_mb, 2),
            "energy_kept": self.steer_meta["mean_energy_kept"],
        }

    def search_bank(self, query: str, top_k: int = 8) -> dict[str, Any]:
        """Dry-run zero-context GPU idx_k scan without running generation."""
        if self.bank_state is None:
            raise ValueError("No bank loaded. Run /preset <200k|2m|dossiers> or /load <path> first.")
        bs = self.bank_state
        hdr_ids, _ = self._get_header("off")
        _, q_suf = get_qsa10_header_and_query_ids(
            self.tok, SYSTEM_PROMPT, [{"role": "user", "content": query}], reasoning_effort="off"
        )
        scan_q = q_suf[-512:] if len(q_suf) > 512 else q_suf
        if bs.encode_mode == "minibatch" and len(bs.slots) <= 64:
            chosen_idxs, rinfo = bs.bank.route_adaptive_l3l7(
                self.tok, SYSTEM_PROMPT, hdr_ids, scan_q, gate_thresh=3.5, ratio_thresh=1.75
            )
            return {
                "mode": "adaptive_l3l7",
                "scan_ms": round(float(rinfo.get("scan_ms", 0.0)) + float(rinfo.get("cal_ms", 0.0)), 1),
                "chosen": [bs.slots[i]["id"] for i in chosen_idxs],
                "top_slots": [(d["id"], f"{d['score']:.2f}") for d in rinfo.get("top_slots", [])[:top_k]],
            }
        q_map, zc_ms = bs.bank.capture_zerocontext_q(hdr_ids, scan_q)
        sel_wins, ranked_wins, win_rank_map, scan_ms = bs.bank.scan_windows(
            q_map, top_blocks_per_layer=512, top_windows=48, pad_neighbors=1
        )
        slot_best: dict[str, int] = {}
        for rank, w_idx in enumerate(ranked_wins, 1):
            g0 = w_idx * bs.bank.window_tokens
            ci = max(0, bisect.bisect_right(bs.bank.chunk_starts, g0) - 1)
            sid = bs.bank.slot_ids[ci]
            if sid not in slot_best:
                slot_best[sid] = rank
                if len(slot_best) >= top_k:
                    break
        top_slots = [(sid, f"win #{rk}") for sid, rk in slot_best.items()]
        return {
            "mode": "zerocontext_paging",
            "zc_ms": round(zc_ms, 1),
            "scan_ms": round(scan_ms, 1),
            "total_windows": bs.bank.n_windows,
            "selected_windows": len(sel_wins),
            "top_slots": top_slots,
        }

    # ---- Bank Memory Footprint ----

    @staticmethod
    def _estimate_host_kv_mb(slots: list[dict[str, Any]]) -> float:
        total_bytes = 0
        for s in slots:
            for layer_d in s["q4_kv"].values():
                for t in layer_d.values():
                    total_bytes += t.numel() * t.element_size()
        return total_bytes / 1e6

    def _activate_slots(
        self,
        name: str,
        slots: list[dict[str, Any]],
        encode_mode: str = "paged",
        raw_token_ids: list[int] | None = None,
        sample_queries: list[dict[str, str]] | None = None,
    ) -> BankState:
        if self.bank_state is not None:
            del self.bank_state
            self.bank_state = None
            gc.collect()
            torch.cuda.empty_cache()

        bank = QSA10PagedBank(self.lm, slots, self.qsa_layers, window_tokens=128)
        total_tokens = sum(s.get("n_tok", s["q4_kv"][self.qsa_layers[0]]["kq"].shape[1]) for s in slots)
        host_kv_mb = self._estimate_host_kv_mb(slots)
        self.bank_state = BankState(
            name=name,
            slots=slots,
            bank=bank,
            total_tokens=total_tokens,
            host_kv_mb=host_kv_mb,
            encode_mode=encode_mode,
            raw_token_ids=raw_token_ids,
            sample_queries=sample_queries or [],
        )
        return self.bank_state

    # ---- Built-in Presets (200k, 2m, dossiers) ----

    def load_preset(self, preset: str, temp_limit: int = 82) -> BankState:
        preset = preset.lower()
        if preset not in ("200k", "2m", "dossiers"):
            raise ValueError("Preset must be one of: 200k, 2m, dossiers")

        BANKS_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = BANKS_DIR / f"preset_{preset}_v1.pt"

        if cache_path.exists():
            if self.console:
                self.console.print(f"[dim]Loading cached preset bank[/dim] [cyan]{cache_path.name}[/cyan]...")
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            return self._activate_slots(
                name=payload["name"],
                slots=payload["slots"],
                encode_mode=payload.get("encode_mode", "paged"),
                raw_token_ids=payload.get("raw_token_ids"),
                sample_queries=payload.get("sample_queries", []),
            )

        if preset == "dossiers":
            return self._build_preset_dossiers(cache_path)
        if preset == "200k":
            return self._build_preset_wikitext(cache_path, target_tokens=200_704, include_dossiers=True, save_raw=True, temp_limit=temp_limit)
        return self._build_preset_wikitext(cache_path, target_tokens=2_000_896, include_dossiers=False, save_raw=False, temp_limit=temp_limit)

    def _build_preset_dossiers(self, cache_path: Path) -> BankState:
        dossiers = build_dossiers(n_entities=30, seed=42)
        docs = [(f"dossier_{d['idx']:02d}_{d['name'].replace(' ', '_')}", self.tok(d["text"], add_special_tokens=False).input_ids) for d in dossiers]
        if self.console:
            self.console.print("[cyan]Encoding 30 structured dossiers via zero-dummy mini-batch co-encoding (§4.2)...[/cyan]")
        slots = encode_docs_minibatch(self.lm, self.tok, docs, self.header_ids, self.qsa_layers, batch_size=5)
        raw_ids: list[int] = []
        sep_ids = self.tok("\n\n", add_special_tokens=False).input_ids
        for _, tids in docs:
            raw_ids.extend(tids)
            raw_ids.extend(sep_ids)
        sample_queries = [
            {
                "label": "Entity lookup",
                "query": f"For {dossiers[7]['name']}, list their Department, Security Clearance, and Grant Code.",
                "hint": f"{dossiers[7]['name']}",
            },
            {
                "label": "Second entity",
                "query": f"For {dossiers[19]['name']}, list their Office Room, Employee ID, and Primary Instrument.",
                "hint": f"{dossiers[19]['name']}",
            },
            {
                "label": "Absent entity trap",
                "query": "For Dr. Julian Ashford, list their Department, Security Clearance, and Grant Code.",
                "hint": "Not in records (abstention)",
            },
        ]
        payload = {
            "name": "dossiers-30",
            "slots": slots,
            "encode_mode": "minibatch",
            "raw_token_ids": raw_ids,
            "sample_queries": sample_queries,
        }
        torch.save(payload, cache_path)
        return self._activate_slots(**payload)

    def _build_preset_wikitext(
        self,
        cache_path: Path,
        target_tokens: int,
        include_dossiers: bool,
        save_raw: bool,
        temp_limit: int = 82,
    ) -> BankState:
        chunk_tokens = 2048
        tag = f"{target_tokens // 1000}k" if target_tokens < 1_000_000 else f"{target_tokens / 1_000_000:.1f}M"
        if self.console:
            self.console.print(
                f"[cyan]Building {tag} WikiText-103 bank (one-time encode, cached to {cache_path.name})...[/cyan]"
            )
        bg_chunks_ids = load_wikitext_chunks(self.tok, target_tokens=target_tokens, chunk_tokens=chunk_tokens)
        n_chunks = len(bg_chunks_ids)

        # Pick needles (6 for 200k, all 16 for 2M)
        use_needles = NEEDLES[:6] if target_tokens < 500_000 else NEEDLES
        # Evenly spread needle positions across [8%, 92%] depth
        needle_pos: dict[int, dict[str, Any]] = {}
        for i, nd in enumerate(use_needles):
            frac = 0.08 + 0.84 * (i / max(1, len(use_needles) - 1))
            ci = min(n_chunks - 1, max(1, int(round(frac * (n_chunks - 1)))))
            while ci in needle_pos and ci + 1 < n_chunks:
                ci += 1
            needle_pos[ci] = nd

        # Splice needles into their assigned chunk token lists
        final_chunks_ids: list[tuple[str, list[int]]] = []
        for ci, base_ids in enumerate(bg_chunks_ids):
            if ci in needle_pos:
                nd = needle_pos[ci]
                nd_ids = self.tok.encode("\n\n" + nd["text"] + "\n\n", add_special_tokens=False)
                mid = len(base_ids) // 2
                merged = base_ids[:mid] + nd_ids + base_ids[mid : max(mid, chunk_tokens - len(nd_ids))]
                final_chunks_ids.append((f"needle_{nd['id']}", merged))
            else:
                final_chunks_ids.append((f"wt_{ci:04d}", base_ids))

        # Encode WikiText + needle chunks with progress bar & GB10 thermal guard
        slots: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        if HAS_RICH and self.console:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total} chunks"),
                TimeElapsedColumn(),
                console=self.console,
            ) as prog:
                tid = prog.add_task(f"Encoding {tag} INT4-g64 cartridges", total=len(final_chunks_ids))
                for ci, (sid, ch_ids) in enumerate(final_chunks_ids):
                    if ci > 0 and ci % 50 == 0:
                        wait_for_gpu_temp(temp_limit)
                    q4_kv, _ = encode_nibble_chunk_with_sink(self.lm, ch_ids, self.header_ids, self.qsa_layers)
                    slots.append({"id": sid, "q4_kv": q4_kv, "n_tok": len(ch_ids)})
                    prog.advance(tid)
                    if n_chunks >= 200:
                        time.sleep(0.12)
        else:
            for ci, (sid, ch_ids) in enumerate(final_chunks_ids):
                if ci > 0 and ci % 50 == 0:
                    wait_for_gpu_temp(temp_limit)
                q4_kv, _ = encode_nibble_chunk_with_sink(self.lm, ch_ids, self.header_ids, self.qsa_layers)
                slots.append({"id": sid, "q4_kv": q4_kv, "n_tok": len(ch_ids)})
                if (ci + 1) % 50 == 0 or (ci + 1) == len(final_chunks_ids):
                    print(f"  Encoded {ci+1}/{len(final_chunks_ids)} chunks ({time.perf_counter()-t0:.0f}s)", flush=True)
                if n_chunks >= 200:
                    time.sleep(0.12)

        raw_ids: list[int] | None = None
        if save_raw:
            raw_ids = []
            for _, ch_ids in final_chunks_ids:
                raw_ids.extend(ch_ids)

        sample_queries: list[dict[str, str]] = [
            {"label": f"Archival needle ({use_needles[0]['id']})", "query": use_needles[0]["query"], "hint": ", ".join(use_needles[0]["facts"])},
            {"label": f"Deep needle ({use_needles[-1]['id']})", "query": use_needles[-1]["query"], "hint": ", ".join(use_needles[-1]["facts"])},
        ]

        # Optionally splice 6 mini-batch co-encoded identical-template dossiers into the 200k bank
        if include_dossiers:
            dossiers = build_dossiers(n_entities=6, seed=42)
            d_docs = [(f"dossier_{d['idx']:02d}", self.tok(d["text"], add_special_tokens=False).input_ids) for d in dossiers]
            d_slots = encode_docs_minibatch(self.lm, self.tok, d_docs, self.header_ids, self.qsa_layers, batch_size=6)
            slots.extend(d_slots)
            if raw_ids is not None:
                sep_ids = self.tok("\n\n", add_special_tokens=False).input_ids
                for _, tids in d_docs:
                    raw_ids.extend(sep_ids)
                    raw_ids.extend(tids)
            sample_queries.append(
                {
                    "label": "Multi-entity dossier (0-bleed)",
                    "query": f"For {dossiers[3]['name']}, list their Department, Security Clearance, and Grant Code.",
                    "hint": dossiers[3]["name"],
                }
            )

        sample_queries.append(
            {
                "label": "Absent entity trap",
                "query": ABSTENTION_TRAPS[0]["query"],
                "hint": "Not mentioned (abstention)",
            }
        )

        payload = {
            "name": f"wikitext-{tag}",
            "slots": slots,
            "encode_mode": "paged",
            "raw_token_ids": raw_ids,
            "sample_queries": sample_queries,
        }
        torch.save(payload, cache_path)
        return self._activate_slots(**payload)

    # ---- Load User Files / Directory (/load) ----

    def load_user_path(
        self,
        path_str: str,
        minibatch: bool = False,
        chunk_tokens: int = 2048,
    ) -> tuple[BankState, dict[str, Any]]:
        p = Path(path_str).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Path not found: {p}")

        files: list[Path] = []
        if p.is_file():
            files = [p]
        else:
            for ext in ("*.txt", "*.md", "*.rst", "*.json", "*.csv", "*.py"):
                files.extend(sorted(p.rglob(ext)))
            files = sorted(set(files))

        if not files:
            raise ValueError(f"No readable text/markdown files found under {p}")

        docs_text: list[tuple[str, str]] = []
        h = hashlib.sha256()
        h.update(f"mb={minibatch}|ct={chunk_tokens}".encode())
        for fp in files:
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                continue
            if not txt:
                continue
            rel = str(fp.relative_to(p)) if p.is_dir() else fp.name
            docs_text.append((rel, txt))
            st = fp.stat()
            h.update(f"{rel}:{st.st_size}:{int(st.st_mtime)}".encode())

        if not docs_text:
            raise ValueError("All matched files were empty.")

        is_template, tmpl_sim = detect_repetitive_template(docs_text)
        info = {
            "n_files": len(docs_text),
            "is_repetitive_template": is_template,
            "template_similarity": round(tmpl_sim, 2),
            "minibatch": minibatch,
            "from_cache": False,
        }

        BANKS_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = BANKS_DIR / f"user_{p.name}_{h.hexdigest()[:12]}.pt"
        if cache_path.exists():
            info["from_cache"] = True
            payload = torch.load(cache_path, map_location="cpu", weights_only=False)
            bs = self._activate_slots(**payload)
            return bs, info

        # Tokenize into chunks or per-doc minibatch slots
        raw_ids: list[int] = []
        sep_ids = self.tok("\n\n", add_special_tokens=False).input_ids

        if minibatch:
            doc_tokens: list[tuple[str, list[int]]] = []
            for rel, txt in docs_text:
                labeled = f"[Document: {rel}]\n{txt}"
                tids = self.tok(labeled, add_special_tokens=False).input_ids
                # Cap individual minibatch doc at 4096 tok; split longer docs
                for off in range(0, len(tids), 4096):
                    sub = tids[off : off + 4096]
                    sid = rel if off == 0 else f"{rel}#p{off // 4096}"
                    doc_tokens.append((sid, sub))
                    raw_ids.extend(sub)
                    raw_ids.extend(sep_ids)
            slots = encode_docs_minibatch(self.lm, self.tok, doc_tokens, self.header_ids, self.qsa_layers, batch_size=5)
            encode_mode = "minibatch"
        else:
            chunk_items: list[tuple[str, list[int]]] = []
            for rel, txt in docs_text:
                labeled = f"[Document: {rel}]\n{txt}\n\n"
                tids = self.tok(labeled, add_special_tokens=False).input_ids
                raw_ids.extend(tids)
                for off in range(0, len(tids), chunk_tokens):
                    sub = tids[off : off + chunk_tokens]
                    sid = rel if off == 0 else f"{rel}#c{off // chunk_tokens}"
                    chunk_items.append((sid, sub))

            slots = []
            for ci, (sid, ch_ids) in enumerate(chunk_items):
                if ci > 0 and ci % 50 == 0:
                    wait_for_gpu_temp(82)
                q4_kv, _ = encode_nibble_chunk_with_sink(self.lm, ch_ids, self.header_ids, self.qsa_layers)
                slots.append({"id": sid, "q4_kv": q4_kv, "n_tok": len(ch_ids)})
            encode_mode = "paged"

        payload = {
            "name": p.name,
            "slots": slots,
            "encode_mode": encode_mode,
            "raw_token_ids": raw_ids if len(raw_ids) <= 300_000 else None,
            "sample_queries": [],
        }
        torch.save(payload, cache_path)
        bs = self._activate_slots(**payload)
        return bs, info

    # ---- Streaming QSA-10 Generation (+ Orthogonal ΔS Injection) ----

    @torch.no_grad()
    def generate_qsa(
        self,
        query: str,
        max_new_tokens: int = 160,
        top_windows: int = 48,
        pad_neighbors: int = 1,
        on_token: Callable[[str], None] | None = None,
        use_history: bool = False,
        reasoning_effort: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        device = torch.device("cuda")
        effort = reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        hdr_ids, hdr_packed = self._get_header(effort)
        chat_msgs = (list(self.chat_history) if use_history else []) + [{"role": "user", "content": query}]
        _, q_suf = get_qsa10_header_and_query_ids(
            self.tok, SYSTEM_PROMPT, chat_msgs, reasoning_effort=effort
        )
        # Only use recent tail (<=512 tokens) for paging/routing so old turns don't dilute retrieval
        scan_q_suf = q_suf[-512:] if len(q_suf) > 512 else q_suf

        zc_ms = 0.0
        scan_ms = 0.0
        mount_ms = 0.0
        mounted_windows = 0
        total_windows = 0
        top_slots: list[str] = []

        if self.bank_state is None:
            cache, M_sub, _, mount_ms = mount_qsa10_direct(
                self.lm, hdr_packed, [], self.qsa_layers
            )
        else:
            bs = self.bank_state
            total_windows = bs.bank.n_windows
            if bs.encode_mode == "minibatch" and len(bs.slots) <= 64:
                chosen_idxs, rinfo = bs.bank.route_adaptive_l3l7(
                    self.tok, SYSTEM_PROMPT, hdr_ids, scan_q_suf, gate_thresh=3.5, ratio_thresh=1.75
                )
                scan_ms = float(rinfo.get("scan_ms", 0.0)) + float(rinfo.get("cal_ms", 0.0))
                chosen_slots = [bs.slots[i] for i in chosen_idxs]
                cache, M_sub, _, mount_ms = mount_qsa10_direct(
                    self.lm, hdr_packed, chosen_slots, self.qsa_layers
                )
                mounted_windows = len(chosen_slots)
                top_slots = rinfo.get("chosen_ids", []) or ["(0-slot abstention)"]
            else:
                q_map, zc_ms = bs.bank.capture_zerocontext_q(hdr_ids, scan_q_suf)
                sel_wins, ranked_wins, win_rank_map, scan_ms = bs.bank.scan_windows(
                    q_map, top_blocks_per_layer=512, top_windows=top_windows, pad_neighbors=pad_neighbors
                )
                cache, M_sub, slot_spans, slot_best_rank, mount_ms = bs.bank.mount_selected_windows(
                    hdr_packed, sel_wins, win_rank_map
                )
                mounted_windows = len(sel_wins)
                ranked_sids = sorted(slot_best_rank.items(), key=lambda kv: kv[1])
                top_slots = [sid for sid, _ in ranked_sids[:5]]

        # Prefill query[:-1], sync & inject optional Rank-4 ΔS post-prefill, then run query[-1:]
        q_t = torch.tensor([q_suf], device=device, dtype=torch.long)
        Q = q_t.shape[1]

        torch.cuda.synchronize()
        t_pre0 = time.perf_counter()
        if Q > 1:
            pos_pre = torch.arange(M_sub, M_sub + Q - 1, device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
            out = self.lm(input_ids=q_t[:, :-1], position_ids=pos_pre, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None) or getattr(out, "past_key_values", cache)

        if self.active_delta_s:
            torch.cuda.synchronize()
        inject_ms = inject_deltanet_postprefill(cache, self.active_delta_s)

        pos_last = torch.tensor([[[M_sub + Q - 1]]], device=device, dtype=torch.long).expand(3, 1, 1)
        out = self.lm(input_ids=q_t[:, -1:], position_ids=pos_last, cache=cache, use_cache=True)
        cache = getattr(out, "cache", None) or getattr(out, "past_key_values", cache)
        logits = self.lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = int(logits.argmax(dim=-1).item())
        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        ttft_ms = zc_ms + scan_ms + mount_ms + prefill_ms

        gen: list[int] = []
        prev_text = ""
        cur_pos = M_sub + Q
        t_dec0 = time.perf_counter()
        token_events: list[tuple[float, str]] = []

        for step in range(max_new_tokens):
            if next_tok in self.stop_ids:
                break
            gen.append(next_tok)
            cur_text = self.tok.decode(gen, skip_special_tokens=True)
            delta_txt = cur_text[len(prev_text):]
            prev_text = cur_text
            if delta_txt:
                rel_s = (ttft_ms / 1000.0) + (time.perf_counter() - t_dec0)
                token_events.append((rel_s, delta_txt))
                if on_token:
                    on_token(delta_txt)

            nt = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            p = torch.tensor([[[cur_pos]]], device=device, dtype=torch.long).expand(3, 1, 1)
            out = self.lm(input_ids=nt, position_ids=p, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None) or getattr(out, "past_key_values", cache)
            next_tok = int(self.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
            cur_pos += 1

        torch.cuda.synchronize()
        dec_s = max(1e-6, time.perf_counter() - t_dec0)
        tok_s = len(gen) / dec_s if gen else 0.0
        text = self.tok.decode(gen, skip_special_tokens=True).strip()

        if use_history:
            # Strip <think>...</think> before saving assistant turn to multi-turn history
            clean_hist = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
            self.chat_history.append({"role": "user", "content": query})
            self.chat_history.append({"role": "assistant", "content": clean_hist or text})
            if len(self.chat_history) > 12:
                self.chat_history = self.chat_history[-12:]

        del cache
        torch.cuda.empty_cache()

        metrics = {
            "mode": "qsa",
            "zc_ms": round(zc_ms, 1),
            "scan_ms": round(scan_ms, 1),
            "mount_ms": round(mount_ms, 1),
            "inject_ms": round(inject_ms, 2),
            "prefill_ms": round(prefill_ms, 1),
            "ttft_ms": round(ttft_ms, 1),
            "decode_tok_s": round(tok_s, 1),
            "n_gen": len(gen),
            "mounted_tokens": M_sub,
            "mounted_windows": mounted_windows,
            "total_windows": total_windows,
            "top_slots": top_slots,
            "steer": self.steer_label,
            "effort": effort,
            "token_events": token_events,
        }
        self.last_metrics = metrics
        return text, metrics

    # ---- Streaming Stock Sequential Generation (Baseline) ----

    @torch.no_grad()
    def generate_stock(
        self,
        query: str,
        max_new_tokens: int = 160,
        step_size: int = 1024,
        breather_s: float = 0.2,
        max_prefill_s: float | None = None,
        on_prefill_progress: Callable[[int, int, float], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        override_ctx_ids: list[int] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        device = torch.device("cuda")
        if override_ctx_ids is not None:
            ctx_ids = override_ctx_ids
            if len(ctx_ids) > NATIVE_CONTEXT_LIMIT:
                raise RuntimeError(
                    f"Context has {len(ctx_ids):,} tokens, exceeding Qwen 4's native "
                    f"1M ({NATIVE_CONTEXT_LIMIT:,}) sequential window."
                )
            _, q_suf = get_qsa10_header_and_query_ids(
                self.tok, SYSTEM_PROMPT, [{"role": "user", "content": query}], reasoning_effort="off"
            )
            ids = list(self.header_ids) + list(ctx_ids) + list(q_suf)
        elif self.bank_state is not None and self.bank_state.total_tokens > NATIVE_CONTEXT_LIMIT:
            raise RuntimeError(
                f"Bank has {self.bank_state.total_tokens:,} tokens, exceeding Qwen 4's native "
                f"1M ({NATIVE_CONTEXT_LIMIT:,}) sequential window."
            )
        elif self.bank_state is not None and self.bank_state.raw_token_ids is not None:
            ctx_ids = self.bank_state.raw_token_ids
            _, q_suf = get_qsa10_header_and_query_ids(
                self.tok, SYSTEM_PROMPT, [{"role": "user", "content": query}], reasoning_effort="off"
            )
            ids = list(self.header_ids) + list(ctx_ids) + list(q_suf)
        else:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ]
            prompt = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, reasoning_effort="off"
            )
            ids = self.tok.encode(prompt, add_special_tokens=False)

        n_ctx = len(ids)
        cache = DynamicCache(config=self.lm.config)
        cur = 0
        split_at = max(1, n_ctx - 1)
        compute_s = 0.0
        prefill_trace: list[tuple[float, int]] = [(0.0, 0)]
        stopped_early = False

        step_idx = 0
        while cur < split_at:
            end = min(cur + step_size, split_at)
            chunk = torch.tensor([ids[cur:end]], device=device, dtype=torch.long)
            pos = torch.arange(cur, end, device=device, dtype=torch.long).view(1, 1, end - cur).expand(3, 1, end - cur)
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            out = self.lm(input_ids=chunk, position_ids=pos, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None) or getattr(out, "past_key_values", cache)
            del out, chunk, pos
            torch.cuda.synchronize()
            compute_s += time.perf_counter() - tc0
            cur = end
            step_idx += 1
            if step_idx % 8 == 0:
                torch.cuda.empty_cache()
            prefill_trace.append((compute_s, cur))
            if on_prefill_progress:
                on_prefill_progress(cur, n_ctx, compute_s)
            if max_prefill_s is not None and compute_s >= max_prefill_s and cur < split_at:
                stopped_early = True
                break
            if cur < split_at and breather_s > 0 and n_ctx >= 32_768:
                time.sleep(breather_s)

        if stopped_early:
            del cache
            torch.cuda.empty_cache()
            est_total_s = compute_s * (n_ctx / max(1, cur))
            metrics = {
                "mode": "stock",
                "stopped_early": True,
                "prefilled_tokens": cur,
                "total_tokens": n_ctx,
                "ttft_ms": round(compute_s * 1000.0, 1),
                "est_ttft_s": round(est_total_s, 1),
                "prefill_trace": prefill_trace,
                "token_events": [],
                "decode_tok_s": 0.0,
                "n_gen": 0,
            }
            self.last_metrics = metrics
            return f"[Stopped after {compute_s:.1f}s at {cur:,}/{n_ctx:,} tokens; est. TTFT ~{est_total_s:.0f}s]", metrics

        # Final prompt token (+ optional ΔS if active)
        if self.active_delta_s:
            torch.cuda.synchronize()
        inject_ms = inject_deltanet_postprefill(cache, self.active_delta_s)
        last_t = torch.tensor([[ids[-1]]], device=device, dtype=torch.long)
        last_p = torch.tensor([[[n_ctx - 1]]], device=device, dtype=torch.long).expand(3, 1, 1)
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        out = self.lm(input_ids=last_t, position_ids=last_p, cache=cache, use_cache=True)
        cache = getattr(out, "cache", None) or getattr(out, "past_key_values", cache)
        next_tok = int(self.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
        torch.cuda.synchronize()
        compute_s += time.perf_counter() - tc0
        prefill_trace.append((compute_s, n_ctx))
        if on_prefill_progress:
            on_prefill_progress(n_ctx, n_ctx, compute_s)

        ttft_ms = compute_s * 1000.0
        gen: list[int] = []
        prev_text = ""
        cur_pos = n_ctx
        t_dec0 = time.perf_counter()
        token_events: list[tuple[float, str]] = []

        for _ in range(max_new_tokens):
            if next_tok in self.stop_ids:
                break
            gen.append(next_tok)
            cur_text = self.tok.decode(gen, skip_special_tokens=True)
            delta_txt = cur_text[len(prev_text):]
            prev_text = cur_text
            if delta_txt:
                rel_s = compute_s + (time.perf_counter() - t_dec0)
                token_events.append((rel_s, delta_txt))
                if on_token:
                    on_token(delta_txt)

            nt = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            p = torch.tensor([[[cur_pos]]], device=device, dtype=torch.long).expand(3, 1, 1)
            out = self.lm(input_ids=nt, position_ids=p, cache=cache, use_cache=True)
            cache = getattr(out, "cache", None) or getattr(out, "past_key_values", cache)
            next_tok = int(self.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
            cur_pos += 1

        torch.cuda.synchronize()
        dec_s = max(1e-6, time.perf_counter() - t_dec0)
        tok_s = len(gen) / dec_s if gen else 0.0
        text = self.tok.decode(gen, skip_special_tokens=True).strip()

        del cache
        torch.cuda.empty_cache()

        metrics = {
            "mode": "stock",
            "stopped_early": False,
            "prefilled_tokens": n_ctx,
            "total_tokens": n_ctx,
            "inject_ms": round(inject_ms, 2),
            "ttft_ms": round(ttft_ms, 1),
            "decode_tok_s": round(tok_s, 1),
            "n_gen": len(gen),
            "prefill_trace": prefill_trace,
            "token_events": token_events,
        }
        self.last_metrics = metrics
        return text, metrics


# ---------------------------------------------------------------------------
# UI Helpers (Status Bar, Limits Note, Help)
# ---------------------------------------------------------------------------

def print_limits(console: Console) -> None:
    body = (
        "[bold green]Best for (0-DeltaNet QSA-10):[/bold green]\n"
        "  • Fact lookup, Q&A, and massive reference banks (100k → 3.2M+ tokens, ~0.5–1.3s TTFT)\n"
        "  • Per-turn zero-prompt-token format/style control via [cyan]/steer json[/cyan] or [cyan]/steer bard[/cyan]\n"
        "\n"
        "[bold yellow]Known boundaries (Paper §4.2 & §6):[/bold yellow]\n"
        "  • [bold]Identical-template docs[/bold] (e.g., character sheets / JSON logs): isolated encoding causes\n"
        "    rank-1 template key collapse — use [cyan]/load <dir> --minibatch[/cyan] to prevent cross-doc bleed.\n"
        "  • [bold]Global counting & multi-hop variable chains[/bold] ('count all X', RULER vt/cwe): require\n"
        "    running recurrent state — switch to [cyan]/mode stock[/cyan] (when < 1M tokens).\n"
        "  • [bold]Offline encode cost:[/bold] ~35–42s per 64k tokens, done once and cached to disk automatically."
    )
    console.print(Panel(body, title="QSA-10 Division of Labor — Quick Guide", border_style="yellow"))


def print_help(console: Console) -> None:
    tbl = Table(show_header=True, header_style="bold cyan", box=None, pad_edge=False)
    tbl.add_column("Command", style="bold white", no_wrap=True)
    tbl.add_column("Description")
    rows = [
        ("/preset <200k|2m|dossiers>", "Load (or build & cache once) a reproducible public demo bank"),
        ("/load <path> [--minibatch]", "Encode .txt/.md files into INT4-g64 cartridges (auto-detects repeated templates)"),
        ("/search <query>", "Dry-run zero-context GPU idx_k lookup (~100 ms, no generation)"),
        ("/mode <qsa|stock>", "Toggle between QSA-10 Paged (0-DeltaNet) and Stock Sequential"),
        ("/steer <name|blend|off> [α]", "Hot-swap or blend 1.97 MB Rank-4 ΔS (e.g. bard 4.5, antislop -3.5, bard:3.5+antislop:2.0)"),
        ("/steer list", "List available Rank-4 ΔS steering cartridges and default α values"),
        ("/think <off|low|medium|high>", "Toggle native Qwen 4 reasoning effort"),
        ("/clear", "Clear multi-turn conversation history"),
        ("/examples", "Show sample queries for the active preset bank (type !1, !2, ... to run)"),
        ("/stats", "Show bank size, GPU idx_k MB, host KV MB, and last turn latency breakdown"),
        ("/debug", "Toggle printing top-ranked mounted windows/slots after each turn"),
        ("/limits", "Show the 0-DeltaNet division-of-labor cheat sheet"),
        ("/quit", "Exit"),
    ]
    for cmd, desc in rows:
        tbl.add_row(cmd, desc)
    console.print(Panel(tbl, title="Commands", border_style="cyan"))


def status_header(engine: QSA10DemoEngine) -> Panel:
    mode_lbl = "[bold green]QSA-10 Paged (0-DeltaNet)[/bold green]" if engine.mode == "qsa" else "[bold magenta]Stock Sequential[/bold magenta]"
    if engine.bank_state is None:
        bank_lbl = "[dim]none (run /preset dossiers, /preset 200k, or /load <path>)[/dim]"
    else:
        bs = engine.bank_state
        pct_1m = bs.total_tokens / NATIVE_CONTEXT_LIMIT * 100.0
        bank_lbl = (
            f"[bold white]{bs.name}[/bold white] "
            f"({bs.total_tokens:,} tok = {pct_1m:.1f}% of 1M | "
            f"GPU idx_k: {bs.bank.gpu_idx_mb:.0f} MB | Host KV: {bs.host_kv_mb:.0f} MB)"
        )
    if engine.steer_name:
        mb = engine.steer_meta.get("size_mb_fp16", 1.97)
        steer_lbl = f"[bold yellow]{engine.steer_label}[/bold yellow] (Rank-4, {mb:.2f} MB, 0 prompt tok)"
    else:
        steer_lbl = "[dim]off[/dim]"

    think_lbl = f"[cyan]{engine.reasoning_effort}[/cyan]" if engine.reasoning_effort != "off" else "[dim]off[/dim]"
    turns_lbl = f"[dim]{len(engine.chat_history)//2} turns[/dim]"
    line = f"Mode: {mode_lbl}  |  Steer: {steer_lbl}  |  Think: {think_lbl}  |  History: {turns_lbl}\nBank: {bank_lbl}"
    return Panel(line, border_style="blue", padding=(0, 1))


# ---------------------------------------------------------------------------
# Side-by-Side Race & Synchronized 1x Playback (--race 200k | 2m | both)
# ---------------------------------------------------------------------------

def _render_progress_bar(frac: float, width: int = 28) -> str:
    frac = max(0.0, min(1.0, frac))
    filled = int(round(frac * width))
    return "█" * filled + "░" * (width - filled)


def replay_race_200k(trace: dict[str, Any], console: Console, max_replay_s: float = 28.0) -> None:
    """Play back the measured 200k Stock vs. QSA-10 trace side-by-side at 1x wall-clock speed."""
    total_toks = trace["total_tokens"]
    stock = trace["stock"]
    qsa_turns = trace["qsa_turns"]
    stock_trace: list[tuple[float, int]] = stock["prefill_trace"]
    stock_final_s = stock["ttft_ms"] / 1000.0
    stock_est_s = stock.get("est_ttft_s", stock_final_s)

    # Flatten QSA turns into an absolute timeline (with a brief 0.8s pause between turns)
    qsa_timeline: list[dict[str, Any]] = []
    t_cursor = 0.0
    for turn in qsa_turns:
        q_start = t_cursor
        ttft_s = turn["metrics"]["ttft_ms"] / 1000.0
        events = [(q_start + rel_s, txt) for rel_s, txt in turn["metrics"]["token_events"]]
        end_s = events[-1][0] if events else (q_start + ttft_s)
        qsa_timeline.append({
            "label": turn["label"],
            "query": turn["query"],
            "steer_cmd": turn.get("steer_cmd"),
            "start_s": q_start,
            "first_tok_s": q_start + ttft_s,
            "end_s": end_s,
            "metrics": turn["metrics"],
            "events": events,
        })
        t_cursor = end_s + 0.8

    qsa_total_s = t_cursor
    playback_end_s = min(max_replay_s, max(qsa_total_s + 2.5, 14.0))
    if stock.get("stopped_early") and stock_trace:
        playback_end_s = min(playback_end_s, max(stock_trace[-1][0], qsa_total_s))

    def stock_tokens_at(t: float) -> int:
        if not stock_trace:
            return 0
        if t >= stock_trace[-1][0]:
            return stock_trace[-1][1]
        for i in range(1, len(stock_trace)):
            t0, n0 = stock_trace[i - 1]
            t1, n1 = stock_trace[i]
            if t <= t1:
                frac = (t - t0) / max(1e-6, t1 - t0)
                return int(n0 + frac * (n1 - n0))
        return stock_trace[-1][1]

    def build_view(elapsed: float) -> Table:
        grid = Table.grid(expand=True)
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)

        # Left Panel: QSA-10 Paged + /steer
        left_lines = [
            f"[bold]{total_toks:,}-token document[/bold]",
            f"[dim]{trace['gpu_idx_mb']:.0f} MB GPU index · 0-DeltaNet[/dim]",
            "",
        ]
        for item in qsa_timeline:
            if elapsed < item["start_s"]:
                break
            if item["steer_cmd"]:
                left_lines.append(
                    f"[bold yellow]> {item['steer_cmd']}[/bold yellow]  "
                    f"[dim](1.97 MB Rank-4, {item['metrics']['inject_ms']:.2f} ms, 0 prompt tok)[/dim]"
                )
            left_lines.append(f"[bold cyan]Q:[/bold cyan] {item['query']}")
            if elapsed < item["first_tok_s"]:
                left_lines.append("[dim]paging...[/dim]")
            else:
                streamed = "".join(txt for ts, txt in item["events"] if ts <= elapsed)
                left_lines.append(f"[bold green]A:[/bold green] {streamed}")
                if elapsed >= item["end_s"]:
                    m = item["metrics"]
                    left_lines.append(
                        f"[dim]{m['ttft_ms']/1000:.2f}s TTFT · {m['mounted_tokens']:,} tok mounted · {m['decode_tok_s']:.1f} tok/s[/dim]\n"
                    )

        # Right Panel: Stock Sequential
        cur_tok = stock_tokens_at(elapsed)
        frac = cur_tok / max(1, total_toks)
        right_lines = [
            f"[bold]{total_toks:,}-token document[/bold]",
            "[dim]sequential prefill[/dim]",
            "",
            f"[bold cyan]Q:[/bold cyan] {qsa_turns[0]['query']}",
            "",
        ]
        if elapsed < stock_final_s or stock.get("stopped_early"):
            bar = _render_progress_bar(frac, width=26)
            right_lines.append("[dim]prefilling...[/dim]")
            right_lines.append(f"[magenta]{bar}[/magenta] {frac*100:5.1f}%")
            right_lines.append(f"{cur_tok:,} / {total_toks:,} tokens")
            ttft_note = f"measured TTFT: {stock_est_s:.1f}s" if not stock.get("stopped_early") else f"stopped at {stock_final_s:.1f}s; est. {stock_est_s:.0f}s"
            right_lines.append(f"\n[dim]elapsed {elapsed:4.1f}s · {ttft_note}[/dim]")
        else:
            right_lines.append(f"[dim]prefill finished in {stock_final_s:.1f}s[/dim]")
            right_lines.append(f"[bold magenta]A:[/bold magenta] {stock.get('answer', '')}")

        left_panel = Panel("\n".join(left_lines), title="QSA-10 Paged + ΔS", border_style="green")
        right_panel = Panel("\n".join(right_lines), title="Stock Sequential", border_style="magenta")
        grid.add_row(left_panel, right_panel)
        return grid

    console.print(Rule(f"[bold]200k Side-by-Side (1× replay · {total_toks:,} tokens)[/bold]"))
    t0 = time.perf_counter()
    with Live(build_view(0.0), console=console, refresh_per_second=12) as live:
        while True:
            el = time.perf_counter() - t0
            live.update(build_view(el))
            if el >= playback_end_s:
                break
            time.sleep(0.08)

    q1_s = qsa_turns[0]["metrics"]["ttft_ms"] / 1000.0
    speedup = stock_est_s / max(0.01, q1_s)
    console.print(
        Panel(
            f"[bold]Measured 200k Summary ({total_toks:,} tokens):[/bold]\n"
            f"  • QSA-10 Paged TTFT     : [green]{q1_s:.2f}s[/green]\n"
            f"  • Stock Sequential TTFT : [magenta]{stock_est_s:.1f}s[/magenta] {'(measured full)' if not stock.get('stopped_early') else '(projected from measured rate)'} ({speedup:.0f}×)\n"
            f"  • QSA-10 completed {len(qsa_turns)} turns in {qsa_total_s:.1f}s.",
            border_style="cyan",
        )
    )


def run_race_200k(engine: QSA10DemoEngine, console: Console, stock_max_s: float | None = None) -> Path:
    bs = engine.load_preset("200k")
    q1 = bs.sample_queries[0]["query"]  # Archival needle (OBS-01)
    q2 = bs.sample_queries[2]["query"] if len(bs.sample_queries) > 2 else bs.sample_queries[1]["query"]  # Multi-entity dossier
    q3_bard = (
        "In two sentences, describe the Valdris Observatory: when it was founded, "
        "who founded it, its refractor aperture, and its catalog code."
    )

    # Silent warmup so Turn 1 does not include one-time kernel JIT compile latency
    engine.set_steer("off")
    engine.generate_qsa("Warmup.", max_new_tokens=4)

    console.print(Rule("[bold cyan]Phase 1/2: Measuring QSA-10 Paged + /steer (200k bank)[/bold cyan]"))
    qsa_turns: list[dict[str, Any]] = []

    engine.set_steer("off")
    console.print(f"[cyan]Turn 1 (QSA-10, steer=off):[/cyan] {q1}")
    ans1, m1 = engine.generate_qsa(q1, max_new_tokens=96)
    console.print(f"  [green]TTFT={m1['ttft_ms']/1000:.2f}s[/green] | {ans1}\n")
    qsa_turns.append({"label": "Lookup", "query": q1, "steer_cmd": None, "answer": ans1, "metrics": m1})

    engine.set_steer("json")
    console.print(f"[yellow]> /steer json[/yellow]  |  [cyan]Turn 2:[/cyan] {q2}")
    ans2, m2 = engine.generate_qsa(q2, max_new_tokens=110)
    console.print(f"  [green]TTFT={m2['ttft_ms']/1000:.2f}s, ΔS={m2['inject_ms']:.2f}ms[/green] | {ans2}\n")
    qsa_turns.append({"label": "JSON steer", "query": q2, "steer_cmd": "/steer json", "answer": ans2, "metrics": m2})

    engine.set_steer("bard")
    console.print(f"[yellow]> /steer bard[/yellow]  |  [cyan]Turn 3:[/cyan] {q3_bard}")
    ans3, m3 = engine.generate_qsa(q3_bard, max_new_tokens=120)
    console.print(f"  [green]TTFT={m3['ttft_ms']/1000:.2f}s, ΔS={m3['inject_ms']:.2f}ms[/green] | {ans3}\n")
    qsa_turns.append({"label": "Bard steer", "query": q3_bard, "steer_cmd": "/steer bard", "answer": ans3, "metrics": m3})
    engine.set_steer("off")

    console.print(Rule("[bold magenta]Phase 2/2: Measuring Stock Sequential on the same 200k tokens[/bold magenta]"))
    with Progress(
        SpinnerColumn(),
        TextColumn("[magenta]Stock sequential prefill[/magenta]"),
        BarColumn(),
        TextColumn("{task.completed:,}/{task.total:,} tok"),
        TimeElapsedColumn(),
        console=console,
    ) as prog:
        tid = prog.add_task("prefill", total=bs.total_tokens)

        def on_prog(cur: int, tot: int, comp_s: float) -> None:
            prog.update(tid, completed=cur, total=tot)

        stock_ans, stock_m = engine.generate_stock(
            q1, max_new_tokens=96, max_prefill_s=stock_max_s, on_prefill_progress=on_prog
        )
    stock_m["answer"] = stock_ans
    console.print(f"  [magenta]Stock result:[/magenta] {stock_ans}\n")

    RACES_DIR.mkdir(parents=True, exist_ok=True)
    trace = {
        "preset": "200k",
        "total_tokens": bs.total_tokens,
        "gpu_idx_mb": round(bs.bank.gpu_idx_mb, 1),
        "host_kv_mb": round(bs.host_kv_mb, 1),
        "qsa_turns": qsa_turns,
        "stock": stock_m,
    }
    out_path = RACES_DIR / "race_200k.json"
    out_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")
    console.print(f"[dim]Saved measured race trace to {out_path}[/dim]\n")

    replay_race_200k(trace, console)
    return out_path


def run_race_2m(engine: QSA10DemoEngine, console: Console) -> None:
    bs = engine.load_preset("2m")
    q_early = bs.sample_queries[0]["query"]
    q_late = bs.sample_queries[1]["query"]
    q_bard = (
        "In two sentences, describe Survey Schooner Pelagos-III's voyage: "
        "where it left from, its navigator, nautical miles logged, and sector."
    )

    engine.set_steer("off")
    engine.generate_qsa("Warmup.", max_new_tokens=4)

    console.print(Rule(f"[bold]2.0M-Token Live Run ({bs.total_tokens:,} tokens)[/bold]"))

    stock_panel = Panel(
        f"[bold]{bs.total_tokens:,}-token document[/bold]\n"
        "[dim]sequential prefill[/dim]\n\n"
        f"[red]ValueError: input sequence length ({bs.total_tokens:,}) exceeds "
        f"model maximum context length ({NATIVE_CONTEXT_LIMIT:,}).[/red]",
        title="Stock Sequential",
        border_style="magenta",
    )

    left_header = [
        f"[bold]{bs.total_tokens:,}-token document[/bold]",
        f"[dim]{bs.bank.gpu_idx_mb/1000:.2f} GB GPU index · {bs.host_kv_mb/1000:.2f} GB host INT4 KV · 0-DeltaNet[/dim]",
        "",
    ]
    completed_blocks: list[str] = []
    active_block: list[str] = []

    def render_live() -> Table:
        grid = Table.grid(expand=True)
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        body = "\n".join(left_header + completed_blocks + active_block)
        grid.add_row(Panel(body, title="QSA-10 Paged + ΔS", border_style="green"), stock_panel)
        return grid

    turns = [
        (None, q_late),
        ("json", q_early),
        ("bard", q_bard),
    ]
    with Live(render_live(), console=console, refresh_per_second=12) as live:
        for steer_name, q in turns:
            engine.set_steer(steer_name)
            active_block.clear()
            if steer_name:
                active_block.append(f"[bold yellow]> /steer {steer_name}[/bold yellow] [dim](1.97 MB Rank-4, 0 prompt tok)[/dim]")
            active_block.append(f"[bold cyan]Q:[/bold cyan] {q}")
            active_block.append("[dim]paging...[/dim]")
            live.update(render_live())

            streamed: list[str] = []

            def on_tok(delta: str) -> None:
                streamed.append(delta)
                active_block[-1] = f"[bold green]A:[/bold green] {''.join(streamed)}"
                live.update(render_live())

            ans, m = engine.generate_qsa(q, max_new_tokens=120, on_token=on_tok)
            active_block[-1] = f"[bold green]A:[/bold green] {ans}"
            steer_str = f" · {m['inject_ms']:.2f}ms steer" if steer_name else ""
            active_block.append(
                f"[dim]{m['ttft_ms']/1000:.2f}s TTFT{steer_str} · {m['mounted_tokens']:,} tok mounted · {m['decode_tok_s']:.1f} tok/s[/dim]\n"
            )
            completed_blocks.extend(active_block)
            active_block.clear()
            live.update(render_live())

    engine.set_steer("off")


# ---------------------------------------------------------------------------
# Interactive Chat REPL
# ---------------------------------------------------------------------------

def run_interactive(engine: QSA10DemoEngine, console: Console) -> None:
    console.print(
        Panel(
            "[bold]Decoupling Memory and Mode in Hybrid Attention–Recurrence LLMs[/bold]\n"
            "[dim]Interactive QSA-10 KV Cartridge + Rank-4 ΔS Steering Demo — Type /help for commands.[/dim]",
            border_style="cyan",
        )
    )
    console.print(status_header(engine))
    if engine.bank_state is not None and engine.bank_state.sample_queries:
        console.print("[dim]Tip: run /examples to see sample queries for this bank, or just type any question.[/dim]")

    while True:
        try:
            raw = console.input("\n[bold cyan]you >[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye![/dim]")
            break

        if not raw:
            continue

        # Shorthand !1, !2, ... to run sample queries from /examples
        if raw.startswith("!") and raw[1:].isdigit():
            idx = int(raw[1:]) - 1
            if engine.bank_state and 0 <= idx < len(engine.bank_state.sample_queries):
                raw = engine.bank_state.sample_queries[idx]["query"]
                console.print(f"[dim]Running example #{idx+1}: {raw}[/dim]")
            else:
                console.print("[red]No example with that index. Run /examples first.[/red]")
                continue

        if raw.startswith("/"):
            parts = shlex.split(raw)
            cmd = parts[0].lower()
            args = parts[1:]

            if cmd in ("/quit", "/exit", "/q"):
                break
            elif cmd == "/help":
                print_help(console)
            elif cmd == "/limits":
                print_limits(console)
            elif cmd == "/debug":
                engine.debug_mode = not engine.debug_mode
                console.print(f"[dim]Debug window telemetry: {'ON' if engine.debug_mode else 'OFF'}[/dim]")
            elif cmd == "/examples":
                if not engine.bank_state or not engine.bank_state.sample_queries:
                    console.print("[dim]No sample queries for the active bank. Load /preset 200k, /preset 2m, or /preset dossiers.[/dim]")
                else:
                    tbl = Table(show_header=True, header_style="bold cyan", box=None)
                    tbl.add_column("#", style="bold yellow")
                    tbl.add_column("Type", style="cyan")
                    tbl.add_column("Query")
                    for i, sq in enumerate(engine.bank_state.sample_queries, 1):
                        tbl.add_row(f"!{i}", sq["label"], sq["query"])
                    console.print(Panel(tbl, title=f"Sample Queries ({engine.bank_state.name})", border_style="cyan"))
            elif cmd == "/preset":
                if not args:
                    console.print("[yellow]Usage: /preset <200k|2m|dossiers>[/yellow]")
                    continue
                try:
                    bs = engine.load_preset(args[0])
                    engine.chat_history.clear()
                    console.print(status_header(engine))
                    if not engine.limits_shown:
                        print_limits(console)
                        engine.limits_shown = True
                    if bs.sample_queries:
                        console.print("[dim]Run /examples (or type !1, !2, ...) to test sample queries.[/dim]")
                except Exception as e:
                    console.print(f"[red]Error:[/red] {e}")
            elif cmd == "/clear":
                engine.chat_history.clear()
                console.print("[dim]Cleared conversation history.[/dim]")
                console.print(status_header(engine))
            elif cmd == "/think":
                if not args or args[0].lower() not in VALID_EFFORTS:
                    console.print(f"[yellow]Usage: /think <{'|'.join(VALID_EFFORTS)}>[/yellow]")
                    continue
                engine.reasoning_effort = args[0].lower()
                engine._get_header(engine.reasoning_effort)
                console.print(status_header(engine))
            elif cmd == "/search":
                q_text = raw[len(parts[0]):].strip()
                if not q_text:
                    console.print("[yellow]Usage: /search <query>[/yellow]")
                    continue
                try:
                    res = engine.search_bank(q_text)
                    tbl = Table(show_header=True, header_style="bold cyan", box=None)
                    tbl.add_column("#", style="dim")
                    tbl.add_column("Slot / Chunk", style="bold white")
                    tbl.add_column("Rank / Score", justify="right", style="cyan")
                    for idx_r, (sid, sc) in enumerate(res["top_slots"], 1):
                        tbl.add_row(str(idx_r), sid, str(sc))
                    timing = (
                        f"zc {res['zc_ms']:.0f}ms + scan {res['scan_ms']:.0f}ms "
                        f"({res['selected_windows']}/{res['total_windows']} windows)"
                        if "zc_ms" in res
                        else f"scan {res['scan_ms']:.0f}ms · chosen: {', '.join(res['chosen']) or '(none)'}"
                    )
                    console.print(Panel(tbl, title=f"Zero-Context Search ({timing})", border_style="cyan"))
                except Exception as e:
                    console.print(f"[red]Search error:[/red] {e}")
            elif cmd == "/load":
                if not args:
                    console.print("[yellow]Usage: /load <file_or_dir> [--minibatch] [--chunk-tokens 2048][/yellow]")
                    continue
                minibatch = False
                chunk_tokens = 2048
                target: str | None = None
                i = 0
                while i < len(args):
                    a = args[i]
                    if a == "--minibatch":
                        minibatch = True
                    elif a == "--chunk-tokens" and i + 1 < len(args):
                        chunk_tokens = int(args[i + 1])
                        i += 1
                    elif not a.startswith("--") and target is None:
                        target = a
                    i += 1
                if not target:
                    console.print("[yellow]Please provide a file or directory path.[/yellow]")
                    continue
                try:
                    bs, info = engine.load_user_path(target, minibatch=minibatch, chunk_tokens=chunk_tokens)
                    engine.chat_history.clear()
                    src = "cached" if info["from_cache"] else "encoded & cached"
                    console.print(f"[green]Loaded {info['n_files']} file(s) ({bs.total_tokens:,} tokens, {src}).[/green]")
                    if info["is_repetitive_template"] and not minibatch:
                        console.print(
                            Panel(
                                f"These {info['n_files']} files share a repetitive structure "
                                f"(header similarity={info['template_similarity']:.2f}).\n"
                                "Isolated encoding of identical-template docs can trigger [bold]rank-1 template key collapse[/bold] "
                                "(cross-entity bleed; Paper §4.2).\n"
                                f"[bold cyan]Tip:[/bold cyan] Re-run [white]/load {target} --minibatch[/white] to co-encode them "
                                "without bleed (zero dummy stubs required).",
                                title="Template-Collapse Heads-Up",
                                border_style="yellow",
                            )
                        )
                    console.print(status_header(engine))
                    if not engine.limits_shown:
                        print_limits(console)
                        engine.limits_shown = True
                except Exception as e:
                    console.print(f"[red]Error loading path:[/red] {e}")
            elif cmd == "/mode":
                if not args or args[0].lower() not in ("qsa", "stock"):
                    console.print("[yellow]Usage: /mode qsa | stock[/yellow]")
                    continue
                new_mode = args[0].lower()
                if new_mode == "stock" and engine.bank_state is not None:
                    if engine.bank_state.total_tokens > NATIVE_CONTEXT_LIMIT:
                        console.print(
                            f"[red]ValueError:[/red] context length ({engine.bank_state.total_tokens:,}) "
                            f"exceeds model maximum ({NATIVE_CONTEXT_LIMIT:,})."
                        )
                        continue
                    if engine.bank_state.raw_token_ids is None:
                        console.print("[yellow]Note: this bank didn't save raw tokens for Stock mode; Stock will run without the bank context.[/yellow]")
                engine.mode = new_mode
                console.print(status_header(engine))
            elif cmd == "/steer":
                if not args or args[0].lower() == "list":
                    tbl = Table(show_header=True, header_style="bold yellow", box=None)
                    tbl.add_column("Name", style="bold white")
                    tbl.add_column("Default α", justify="right")
                    tbl.add_column("Description")
                    for k, v in STEER_SPECS.items():
                        tbl.add_row(k, str(v["default_alpha"]), v["desc"])
                    console.print(
                        Panel(
                            tbl,
                            title="Rank-4 ΔS Cartridges (~1.97 MB FP16, 0 prompt tokens · supports negative α and blends like bard:3.5+antislop:2.0)",
                            border_style="yellow",
                        )
                    )
                    continue
                sname = args[0].lower()
                salpha = float(args[1]) if len(args) > 1 else None
                try:
                    res = engine.set_steer(sname, alpha=salpha)
                    if res["active"]:
                        console.print(
                            f"[yellow]Active steer:[/yellow] [bold]{res['label']}[/bold] "
                            f"(Rank-{res['rank']}, {res['size_mb_fp16']:.2f} MB FP16, "
                            f"energy={res['energy_kept']*100:.1f}%, 0 prompt tokens)"
                        )
                    else:
                        console.print("[dim]Steering disabled (0-DeltaNet).[/dim]")
                    console.print(status_header(engine))
                except Exception as e:
                    console.print(f"[red]Error:[/red] {e}")
            elif cmd == "/stats":
                console.print(status_header(engine))
                if engine.last_metrics:
                    m = {k: v for k, v in engine.last_metrics.items() if k not in ("token_events", "prefill_trace")}
                    console.print(Panel(json.dumps(m, indent=2), title="Last Turn Telemetry", border_style="dim"))
            else:
                console.print(f"[red]Unknown command:[/red] {cmd}  (type /help)")
            continue

        # Normal chat query (multi-turn history enabled in interactive REPL)
        console.print("[bold green]qwen4 >[/bold green] ", end="")

        in_think_stream = {"active": engine.reasoning_effort != "off"}
        if in_think_stream["active"]:
            sys.stdout.write("\033[2m")
            sys.stdout.flush()

        def on_tok(delta: str) -> None:
            if in_think_stream["active"] and "</think>" in delta:
                before, after = delta.split("</think>", 1)
                sys.stdout.write(before + "</think>\033[0m" + after)
                in_think_stream["active"] = False
            else:
                sys.stdout.write(delta)
            sys.stdout.flush()

        try:
            max_tok = 384 if engine.reasoning_effort != "off" else 180
            if engine.mode == "qsa":
                _, m = engine.generate_qsa(raw, max_new_tokens=max_tok, on_token=on_tok, use_history=True)
                sys.stdout.write("\033[0m\n")
                sys.stdout.flush()
                steer_str = f" | ΔS {m['inject_ms']:.2f}ms ({m['steer']})" if engine.steer_name else ""
                console.print(
                    f"[dim]↳ QSA-10 | TTFT {m['ttft_ms']/1000:.2f}s "
                    f"(zc {m['zc_ms']:.0f}ms + scan {m['scan_ms']:.0f}ms + mount {m['mount_ms']:.0f}ms + prefill {m['prefill_ms']:.0f}ms)"
                    f"{steer_str} | {m['mounted_tokens']:,} tok mounted | {m['decode_tok_s']:.1f} tok/s[/dim]"
                )
                if engine.debug_mode and m.get("top_slots"):
                    console.print(f"[dim]  top slots: {', '.join(m['top_slots'])}[/dim]")
            else:
                def on_stock_prog(cur: int, tot: int, comp_s: float) -> None:
                    sys.stdout.write(f"\r[Stock prefill {cur:,}/{tot:,} tok | {comp_s:.1f}s] ")
                    sys.stdout.flush()

                _, m = engine.generate_stock(raw, max_new_tokens=max_tok, on_prefill_progress=on_stock_prog, on_token=on_tok)
                sys.stdout.write("\033[0m\n")
                sys.stdout.flush()
                console.print(
                    f"[dim]↳ Stock Sequential | TTFT {m['ttft_ms']/1000:.2f}s | {m['total_tokens']:,} tok prefilled | {m['decode_tok_s']:.1f} tok/s[/dim]"
                )
        except Exception as e:
            sys.stdout.write("\033[0m\n")
            console.print(f"[red]Generation error:[/red] {e}")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive QSA-10 Memory + Rank-4 ΔS Steering Demo")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--preset", choices=["200k", "2m", "dossiers"], default=None, help="Pre-load a demo bank at startup")
    ap.add_argument("--load", dest="load_path", default=None, help="Pre-load a local file or directory at startup")
    ap.add_argument("--minibatch", action="store_true", help="Use zero-dummy mini-batch co-encoding with --load")
    ap.add_argument("--race", choices=["200k", "2m", "both"], default=None, help="Run live side-by-side comparison showcase")
    ap.add_argument("--stock-max-s", type=float, default=None, help="Optional cap (seconds) on Stock prefill during --race 200k")
    ap.add_argument("--replay", type=str, default=None, help="Replay a previously saved race JSON without loading the model")
    args = ap.parse_args()

    console = Console() if HAS_RICH else None
    if console is None:
        print("Please install `rich` (`pip install rich`) for the interactive demo TUI.")
        sys.exit(1)

    if args.replay:
        trace = json.loads(Path(args.replay).read_text(encoding="utf-8"))
        replay_race_200k(trace, console)
        return

    engine = QSA10DemoEngine(model_id=args.model, console=console)

    if args.race:
        if args.race in ("200k", "both"):
            run_race_200k(engine, console, stock_max_s=args.stock_max_s)
        if args.race in ("2m", "both"):
            run_race_2m(engine, console)
        return

    if args.preset:
        engine.load_preset(args.preset)
    elif args.load_path:
        engine.load_user_path(args.load_path, minibatch=args.minibatch)

    run_interactive(engine, console)


if __name__ == "__main__":
    main()
