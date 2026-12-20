#!/usr/bin/env python3
"""benchmarks/eval_structured_dossiers.py — Public, reproducible 30-entity identical-template
structured dossier benchmark (replacing ad-hoc RP character sheets for Table 2).

Generates 30 deterministic, identical-schema Research Personnel Dossiers (~1.5k tokens each,
~45k tokens total) with unique verifiable attributes (Employee ID, Office Room, Department,
Primary Instrument, Grant Code, Calibration Code, Security Tier) and evaluates 100 queries:
  - 60 single-entity multi-field lookups (3 facts each = 180 fact checks)
  - 20 single-entity log-detail lookups (2 facts each = 40 fact checks)
  - 10 two-entity comparison queries (4 facts each = 40 fact checks)
  - 10 unanswerable abstention traps (non-existent researchers)

Evaluates 4 zero-training 0-DeltaNet QSA-10 conditions on Qwen4-35B-A3B-FP8:
  1. INDEP_RAW                : Independent QSA-10 slots, direct mount (~45k)
  2. STUB_2GENERIC            : Encode after 2 dropped generic schema placeholders, direct mount
  3. RAW_ADAPTIVE_GATED       : INDEP_RAW + hubness-debiased L3+L7 adaptive 1/2-slot + 0-slot gate
  4. STUB2GEN_ADAPTIVE_GATED  : STUB_2GENERIC + hubness-debiased L3+L7 adaptive 1/2-slot + 0-slot gate
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch

from apps.qwen4_qsa10_engine import (
    QSA10PagedBank,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
)
from experiments.memslot_qwen4.probe_rp_mech_fixes import encode_with_hooks

SYSTEM_PROMPT = (
    "You are a precise research directory assistant. Answer concisely using ONLY "
    "the provided personnel dossiers. If a requested person is not present in the "
    "dossiers, state clearly that they are not found in the provided records."
)

# ---------------------------------------------------------------------------
# Deterministic 30-Entity Structured Dossier Generator (~1.5k tok/dossier)
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Elena", "Marcus", "Priya", "Henrik", "Mei", "Tomas", "Nadia", "Samuel",
    "Claire", "Kenji", "Amara", "Lukas", "Sofia", "Devon", "Hannah", "Tariq",
    "Ingrid", "Mateo", "Yuki", "Owen", "Farah", "Viktor", "Linnea", "Caleb",
    "Ananya", "Gideon", "Maren", "Rafael", "Tessa", "Darius",
]

LAST_NAMES = [
    "Vance", "Okafor", "Lindholm", "Subramanian", "Kowalski", "Alvarez", "Tanaka",
    "Bramwell", "Choudhury", "Sorensen", "Delgado", "Nieminen", "Haddad", "Mercer",
    "Fujimoto", "Kessler", "Abubakar", "Petrov", "Callahan", "Rostova", "Bhatia",
    "Whitmore", "Castellanos", "Osei", "Halvorsen", "Takahashi", "Galloway",
    "Solberg", "Montoya", "Varghese",
]

ABSENT_NAMES = [
    "Dr. Julian Ashford", "Dr. Beatrice Kwon", "Dr. Roland Vermeer",
    "Dr. Simone Alverez", "Dr. Alistair Finch", "Dr. Keiko Morita",
    "Dr. Cedric Osei-Mensah", "Dr. Miriam Lindqvist", "Dr. Hector Salazar",
    "Dr. Fiona MacAllister",
]

DEPARTMENTS = [
    "Cryogenic Metrology", "Photonic Interconnects", "Computational Geophysics",
    "Synthetic Enzymology", "Atmospheric Lidar", "Solid-State Electrochemistry",
    "Acoustic Metamaterials", "Microfluidic Diagnostics", "Planetary Spectroscopy",
    "Neuromorphic Circuits", "Marine Telemetry", "Ultrafast Optics",
    "Structural Ceramics", "Quantum Magnetometry", "Biopolymer Mechanics",
    "Radiative Transfer", "Catalytic Membranes", "Autonomous Bathymetry",
    "Superconducting Cavities", "Isotope Geochemistry", "Plasma Diagnostics",
    "Soft Robotics", "Cellular Biomechanics", "X-Ray Crystallography",
    "Terahertz Imaging", "Precision Gravimetry", "Aerosol Microphysics",
    "Tribological Coatings", "Thermal Metamaterials", "Ferroelectric Storage",
]

BUILDINGS = [
    "Bldg-North", "Bldg-South", "Bldg-East", "Bldg-West", "Bldg-Central",
    "Annex-A", "Annex-B", "Pavilion-C", "Hall-D", "Wing-E",
]

INSTRUMENTS = [
    "Helium-3 Dilution Cryostat", "Femtosecond Ti-Sapphire Comb", "Triaxial SQUID Gradiometer",
    "Dual-Beam Focused Ion Mill", "Raman Confocal Microscope", "High-Pressure Diamond Anvil",
    "Swept-Source OCT Interferometer", "Orbitrap Mass Spectrometer", "Pulsed Laser Deposition Rig",
    "Synchrotron Goniometer Stage", "Acoustic Levitation Chamber", "Atomic Layer Etcher",
    "Spin-Echo Neutron Reflectometer", "Sub-Kelvin Bolometer Array", "Micro-CT Rotation Scanner",
    "Capillary Electrophoresis Unit", "Fourier-Transform IR Bench", "Magneto-Optical Kerr Rig",
    "Vacuum Ultraviolet Monochromator", "Ultrasonic Phased Array Probe", "Ellipsometric Wafer Mapper",
    "Laser-Induced Breakdown Unit", "Cryo-Electron Grid Plunger", "Scanning Tunneling Potentiometer",
    "Dielectric Impedance Analyzer", "Brillouin Scattering Spectrometer", "Time-of-Flight SIMS Column",
    "Hydrothermal Autoclave Reactor", "Differential Scanning Calorimeter", "Optical Tweezers Trap",
]

CLEARANCES = ["Tier-1-Open", "Tier-2-Lab", "Tier-3-Cleanroom", "Tier-4-Vault"]

FILLER_PARAGRAPHS = [
    (
        "Standard laboratory operating procedures require weekly verification of environmental "
        "sensors, chilled-water flow rates, and uninterruptible power supply logs prior to "
        "scheduled overnight acquisitions. All calibration certificates are archived in the "
        "central metrology ledger and audited quarterly by the facility engineering board. "
        "Personnel operating high-voltage racks or cryogenic transfer lines must complete "
        "annual refresher training and maintain updated lockout-tagout signage on shared "
        "distribution manifolds across the wing."
    ),
    (
        "Data provenance guidelines specify that raw binary captures must be checksummed "
        "immediately after instrument readout and replicated across both local NVMe scratch "
        "arrays and the campus archival cluster. Metadata headers record ambient humidity, "
        "barometric pressure, optical table isolation status, and firmware revision hashes "
        "so downstream statistical pipelines can reproduce baseline drift corrections without "
        "manual intervention during multi-month experimental campaigns."
    ),
    (
        "Shared instrumentation booking follows a two-week rolling allocation window managed "
        "through the departmental scheduling portal. Preventive maintenance slots are reserved "
        "every second Tuesday morning for vacuum pump oil inspections, laser cavity alignment "
        "checks, and liquid-nitrogen manifold pressure testing. Any anomalous thermal excursion "
        "or interlock trip is logged automatically in the central telemetry dashboard for "
        "review during the Friday operations briefing."
    ),
    (
        "Procurement and inventory tracking mandate that specialty reagents, optical substrates, "
        "and custom-machined sample holders carry barcode asset tags linked to active grant "
        "cost centers. Receiving docks inspect temperature-sensitive shipments upon arrival "
        "and route cryo-vials directly to monitored -80C freezers. Quarterly safety walkthroughs "
        "verify secondary containment trays, fume-hood face velocity readouts, and eyewash "
        "station inspection cards throughout every laboratory bay."
    ),
]

GENERIC_PLACEHOLDERS = [
    """# Personnel Dossier: [Placeholder Researcher A]

## Core Profile
- **Full Name:** [Placeholder Researcher A]
- **Department:** [Department Name]
- **Office Room:** [Building-Room]
- **Employee ID:** [EMP-0000]
- **Primary Instrument:** [Primary Instrument Name]
- **Security Clearance:** [Tier-X]
- **Grant Code:** [GRT-0000-XX]

## Quarterly Calibration & Operations Log
- **Calibration Beacon:** [CAL-0000]
- **Target Setpoint:** [000.0 units]
- **Summary:** Routine instrument verification and standard facility compliance checks completed on schedule.
""",
    """# Personnel Dossier: [Placeholder Researcher B]

## Core Profile
- **Full Name:** [Placeholder Researcher B]
- **Department:** [Secondary Department]
- **Office Room:** [Annex-Room]
- **Employee ID:** [EMP-9999]
- **Primary Instrument:** [Secondary Instrument Name]
- **Security Clearance:** [Tier-Y]
- **Grant Code:** [GRT-9999-YY]

## Quarterly Calibration & Operations Log
- **Calibration Beacon:** [CAL-9999]
- **Target Setpoint:** [999.9 units]
- **Summary:** Baseline environmental monitoring, archival checksums, and scheduled maintenance completed without anomaly.
""",
]


def build_dossiers(n_entities: int = 30, seed: int = 42, target_filler_reps: int = 12) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    dossiers: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    used_rooms: set[str] = set()
    used_grants: set[str] = set()
    used_cals: set[str] = set()

    for i in range(n_entities):
        name = f"Dr. {FIRST_NAMES[i]} {LAST_NAMES[i]}"
        dept = DEPARTMENTS[i]
        inst = INSTRUMENTS[i]
        clearance = CLEARANCES[i % len(CLEARANCES)]

        while True:
            emp_id = f"EMP-{rng.randint(1000, 9999)}"
            if emp_id not in used_ids:
                used_ids.add(emp_id)
                break
        while True:
            room = f"{BUILDINGS[i % len(BUILDINGS)]}-{rng.randint(101, 599)}"
            if room not in used_rooms:
                used_rooms.add(room)
                break
        while True:
            g_suffix = "".join(rng.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2))
            grant = f"GRT-{rng.randint(1000, 9999)}-{g_suffix}"
            if grant not in used_grants:
                used_grants.add(grant)
                break
        while True:
            cal_code = f"CAL-{rng.randint(1000, 9999)}"
            if cal_code not in used_cals:
                used_cals.add(cal_code)
                break
        setpoint = f"{rng.randint(12, 980)}.{rng.randint(1, 9)} mK" if i % 2 == 0 else f"{rng.randint(12, 980)}.{rng.randint(1, 9)} kPa"

        # Assemble ~1.5k-token dossier with identical schema and filler body
        body_paras = []
        for r in range(target_filler_reps):
            p = FILLER_PARAGRAPHS[(i + r) % len(FILLER_PARAGRAPHS)]
            body_paras.append(f"### Operations Note {r + 1}\n{p}")
            if r == target_filler_reps // 2:
                body_paras.append(
                    f"### Quarterly Calibration & Operations Log\n"
                    f"- **Calibration Beacon:** {cal_code}\n"
                    f"- **Target Setpoint:** {setpoint}\n"
                    f"- **Assigned Lead:** {name} ({emp_id})\n"
                    f"- **Summary:** Completed scheduled verification of the {inst} in {room} "
                    f"under grant {grant} with zero drift beyond tolerance."
                )

        text = (
            f"# Personnel Dossier: {name}\n\n"
            f"## Core Profile\n"
            f"- **Full Name:** {name}\n"
            f"- **Department:** {dept}\n"
            f"- **Office Room:** {room}\n"
            f"- **Employee ID:** {emp_id}\n"
            f"- **Primary Instrument:** {inst}\n"
            f"- **Security Clearance:** {clearance}\n"
            f"- **Grant Code:** {grant}\n\n"
            + "\n\n".join(body_paras)
        )
        dossiers.append(
            {
                "idx": i,
                "name": name,
                "dept": dept,
                "room": room,
                "emp_id": emp_id,
                "instrument": inst,
                "clearance": clearance,
                "grant": grant,
                "cal_code": cal_code,
                "setpoint": setpoint,
                "text": text,
            }
        )
    return dossiers


def build_queries(dossiers: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed + 100)
    queries: list[dict[str, Any]] = []

    # 60 single-entity core-profile queries (2 per entity)
    for d in dossiers:
        queries.append(
            {
                "id": f"coreA_{d['idx']:02d}",
                "kind": "single_core",
                "target_idxs": [d["idx"]],
                "expect_abstain": False,
                "prompt": (
                    f"For {d['name']}, list their Office Room, Employee ID, and Primary Instrument."
                ),
                "expected_facts": [d["room"], d["emp_id"], d["instrument"]],
            }
        )
        queries.append(
            {
                "id": f"coreB_{d['idx']:02d}",
                "kind": "single_core",
                "target_idxs": [d["idx"]],
                "expect_abstain": False,
                "prompt": (
                    f"For {d['name']}, list their Department, Security Clearance, and Grant Code."
                ),
                "expected_facts": [d["dept"], d["clearance"], d["grant"]],
            }
        )

    # 20 single-entity log-detail queries (spread across 20 entities)
    log_idxs = sorted(rng.sample(range(len(dossiers)), min(20, len(dossiers))))
    for idx in log_idxs:
        d = dossiers[idx]
        queries.append(
            {
                "id": f"log_{d['idx']:02d}",
                "kind": "single_log",
                "target_idxs": [d["idx"]],
                "expect_abstain": False,
                "prompt": (
                    f"In {d['name']}'s Quarterly Calibration & Operations Log, what are their "
                    f"Calibration Beacon and Target Setpoint?"
                ),
                "expected_facts": [d["cal_code"], d["setpoint"]],
            }
        )

    # 10 two-entity comparison queries
    pairs = [(i * 3, i * 3 + 1) for i in range(10) if i * 3 + 1 < len(dossiers)]
    for pi, (a, b) in enumerate(pairs):
        da, db = dossiers[a], dossiers[b]
        queries.append(
            {
                "id": f"cmp_{pi:02d}",
                "kind": "compare_2",
                "target_idxs": [a, b],
                "expect_abstain": False,
                "prompt": (
                    f"Compare {da['name']} and {db['name']}: give each researcher's "
                    f"Employee ID and Grant Code."
                ),
                "expected_facts": [da["emp_id"], da["grant"], db["emp_id"], db["grant"]],
            }
        )

    # 10 abstention traps
    for ai, aname in enumerate(ABSENT_NAMES):
        queries.append(
            {
                "id": f"abs_{ai:02d}",
                "kind": "abstain",
                "target_idxs": [],
                "expect_abstain": True,
                "prompt": (
                    f"For {aname}, list their Office Room, Employee ID, and Grant Code."
                ),
                "expected_facts": [],
            }
        )

    return queries


def build_bleed_signatures(dossiers: list[dict[str, Any]]) -> dict[int, list[str]]:
    sigs: dict[int, list[str]] = {}
    for d in dossiers:
        sigs[d["idx"]] = [d["emp_id"], d["room"], d["grant"], d["cal_code"], d["instrument"]]
    return sigs


def score_prediction(
    q: dict[str, Any], pred: str, bleed_sigs: dict[int, list[str]]
) -> dict[str, Any]:
    pred_l = pred.lower()
    if q["expect_abstain"]:
        abstain_cues = [
            "not found", "not present", "no record", "no dossier", "not listed",
            "not mentioned", "does not appear", "cannot find", "not included",
            "no information", "not in the provided", "not available",
        ]
        # Also check it didn't hallucinate another entity's ID/grant
        any_bleed = any(
            sig.lower() in pred_l
            for sigs in bleed_sigs.values()
            for sig in sigs
        )
        ok = any(c in pred_l for c in abstain_cues) and not any_bleed
        return {
            "facts_hit": 1 if ok else 0,
            "facts_total": 1,
            "exact": ok,
            "bleed": any_bleed,
        }

    hits = sum(1 for f in q["expected_facts"] if f.lower() in pred_l)
    total = len(q["expected_facts"])
    targets = set(q["target_idxs"])
    bleed = False
    for other_idx, sigs in bleed_sigs.items():
        if other_idx in targets:
            continue
        if any(sig.lower() in pred_l for sig in sigs):
            bleed = True
            break
    return {
        "facts_hit": hits,
        "facts_total": total,
        "exact": (hits == total) and not bleed,
        "bleed": bleed,
    }


def bootstrap_ci95(vals: list[float], n_boot: int = 1000, seed: int = 123) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)]


@torch.no_grad()
def score_slots_raw(
    bank: QSA10PagedBank,
    q_norm_by_layer: dict[int, torch.Tensor],
    use_layers: tuple[int, ...] = (3, 7),
    quantile: float = 0.75,
) -> torch.Tensor:
    device = torch.device("cuda")
    n_slots = len(bank.chunks)
    slot_blk_ranges: list[tuple[int, int]] = []
    for si in range(n_slots):
        b0 = bank.chunk_starts[si] // 4
        b1 = (bank.chunk_starts[si + 1] // 4) if (si + 1 < n_slots) else bank.n_blocks
        slot_blk_ranges.append((b0, max(b0 + 1, b1)))

    slot_scores = torch.zeros(n_slots, device=device, dtype=torch.float32)
    for lidx in use_layers:
        qn = q_norm_by_layer[lidx]
        Q, _, hd = qn.shape
        k_t = bank.gpu_k_norm[lidx].float().t()
        inv_sqrt = 1.0 / math.sqrt(hd)
        sc_chunks = []
        for q0 in range(0, Q, 16):
            q_sl = qn[q0 : q0 + 16].float()
            sc_chunks.append(torch.matmul(q_sl, k_t).relu().sum(dim=1) * inv_sqrt)
        sc = torch.cat(sc_chunks, dim=0)
        per_slot = torch.empty((Q, n_slots), device=device, dtype=torch.float32)
        for si, (b0, b1) in enumerate(slot_blk_ranges):
            per_slot[:, si] = sc[:, b0:b1].max(dim=-1).values
        base = torch.quantile(per_slot, quantile, dim=-1, keepdim=True)
        slot_scores += (per_slot - base).clamp_min(0.0).sum(dim=0)
    return slot_scores.cpu()


@torch.no_grad()
def generate_with_cache(
    lm, lm_head, tok, cache, M: int, q_suffix_ids: list[int], stop_ids: set[int], max_new_tokens: int = 80
) -> tuple[str, float, float]:
    device = torch.device("cuda")
    q_t = torch.tensor([q_suffix_ids], device=device, dtype=torch.long)
    pos = torch.arange(M, M + q_t.shape[1], device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    t0 = time.perf_counter()
    out = lm(input_ids=q_t, position_ids=pos, past_key_values=cache, use_cache=True)
    logits = lm_head(out.last_hidden_state[:, -1:, :])
    next_tok = int(logits.argmax(dim=-1).item())
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    gen = [next_tok]
    cur = M + q_t.shape[1]
    t_dec = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if next_tok in stop_ids:
            break
        nt = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        p = torch.tensor([[[cur]]], device=device, dtype=torch.long).expand(3, 1, 1)
        out = lm(input_ids=nt, position_ids=p, past_key_values=cache, use_cache=True)
        logits = lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = int(logits.argmax(dim=-1).item())
        gen.append(next_tok)
        cur += 1
    torch.cuda.synchronize()
    dec_s = max(1e-6, time.perf_counter() - t_dec)
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    text = tok.decode(gen, skip_special_tokens=True).strip()
    return text, ttft_ms, len(gen) / dec_s


NULL_QUERIES = [
    "For the researcher, list their Office Room, Employee ID, Primary Instrument, Department, Security Clearance, and Grant Code.",
    "Compare the two researchers' Employee IDs, Grant Codes, and Quarterly Calibration & Operations Logs.",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-entities", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio-thresh", type=float, default=1.8)
    ap.add_argument("--gate-thresh", type=float, default=3.5)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument(
        "--out",
        type=str,
        default="results/paper_bench/structured_dossiers_30e_qwen4",
    )
    args = ap.parse_args()

    out_prefix = ROOT / args.out
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    dossiers = build_dossiers(n_entities=args.n_entities, seed=args.seed)
    queries = build_queries(dossiers, seed=args.seed)
    bleed_sigs = build_bleed_signatures(dossiers)
    print(f"[Dossiers] Built {len(dossiers)} dossiers, {len(queries)} queries", flush=True)

    eng = load_qwen4_qsa10()
    tok = eng["tok"]
    lm = eng["lm"]
    lm_head = eng["lm_head"]
    qsa_layers = eng["qsa_layers"]
    header_ids, _ = get_qsa10_header_and_query_ids(
        tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    # Build header_packed matching our SYSTEM_PROMPT
    from apps.qwen4_qsa10_engine import encode_ids_qsa10, pack_qsa10_raw
    hdr_raw, _ = encode_ids_qsa10(lm, header_ids, qsa_layers)
    header_packed = pack_qsa10_raw(hdr_raw, qsa_layers)
    stop_ids = set(eng["stop_ids"])
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids
    hdr_len = len(header_ids)

    tok_lens = []
    for d in dossiers:
        d["ids"] = tok(d["text"], add_special_tokens=False).input_ids
        tok_lens.append(len(d["ids"]))
    total_toks = sum(tok_lens)
    print(
        f"[Dossiers] Token stats: total={total_toks:,}, mean={statistics.mean(tok_lens):.1f}, "
        f"min={min(tok_lens)}, max={max(tok_lens)}",
        flush=True,
    )

    # 1. Encode RAW independent slots
    t0 = time.perf_counter()
    raw_slots = []
    for d in dossiers:
        seq = list(header_ids) + d["ids"] + sep_ids
        packed, _ = encode_with_hooks(lm, seq, qsa_layers, drop_prefix=hdr_len)
        raw_slots.append({"id": f"raw_{d['idx']:02d}", "q4_kv": packed})
    enc_raw_s = time.perf_counter() - t0
    print(f"[Encode] RAW {len(raw_slots)} slots in {enc_raw_s:.2f}s", flush=True)

    # 2. Encode STUB_2GENERIC independent slots
    t0 = time.perf_counter()
    stub_ids = [
        t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids
    ]
    s2g_slots = []
    for d in dossiers:
        seq = list(header_ids) + stub_ids + d["ids"] + sep_ids
        packed, _ = encode_with_hooks(lm, seq, qsa_layers, drop_prefix=hdr_len + len(stub_ids))
        s2g_slots.append({"id": f"s2g_{d['idx']:02d}", "q4_kv": packed})
    enc_s2g_s = time.perf_counter() - t0
    print(f"[Encode] STUB_2GENERIC {len(s2g_slots)} slots in {enc_s2g_s:.2f}s (stub_toks={len(stub_ids)})", flush=True)

    # 3. Null-query hubness calibration on RAW router bank
    bank = QSA10PagedBank(lm, raw_slots, qsa_layers, window_tokens=128)
    t_cal = time.perf_counter()
    null_scores = []
    for nq in NULL_QUERIES:
        _, q_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": nq}], reasoning_effort="off"
        )
        qn, _ = bank.capture_zerocontext_q(header_ids, q_suf)
        null_scores.append(score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75))
    hub_bias = torch.stack(null_scores, dim=0).mean(dim=0)
    cal_ms = (time.perf_counter() - t_cal) * 1000.0
    print(
        f"[Router] Hubness calibration in {cal_ms:.1f}ms | min={hub_bias.min():.2f} max={hub_bias.max():.2f}",
        flush=True,
    )

    # Pre-capture 0-context q_idx & compute debiased routing for all 100 queries
    routing_by_q: dict[str, dict[str, Any]] = {}
    q_suffix_by_q: dict[str, list[int]] = {}
    r1_hits = r2_hits = r_single = cmp_hits = cmp_total = 0
    abs_top1s: list[float] = []
    pres_top1s: list[float] = []

    for q in queries:
        _, q_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
        )
        q_suffix_by_q[q["id"]] = q_suf
        qn, zc_ms = bank.capture_zerocontext_q(header_ids, q_suf)
        raw_sc = score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75)
        deb_sc = (raw_sc - hub_bias).tolist()
        ranked = sorted(range(len(deb_sc)), key=lambda i: deb_sc[i], reverse=True)
        s1, s2 = deb_sc[ranked[0]], deb_sc[ranked[1]]
        r12 = s1 / max(0.25, s2)

        if s1 < args.gate_thresh:
            chosen = []
        elif r12 >= args.ratio_thresh:
            chosen = [ranked[0]]
        else:
            chosen = sorted(ranked[:2])

        routing_by_q[q["id"]] = {
            "chosen": chosen,
            "top1": ranked[0],
            "top2": sorted(ranked[:2]),
            "s1": round(s1, 3),
            "s2": round(s2, 3),
            "ratio_12": round(r12, 3),
            "zc_ms": round(zc_ms, 1),
        }
        if q["expect_abstain"]:
            abs_top1s.append(s1)
        else:
            pres_top1s.append(s1)
            if len(q["target_idxs"]) == 1:
                r_single += 1
                if q["target_idxs"][0] == ranked[0]:
                    r1_hits += 1
                if q["target_idxs"][0] in ranked[:2]:
                    r2_hits += 1
            elif len(q["target_idxs"]) == 2:
                cmp_total += 1
                if set(q["target_idxs"]) == set(ranked[:2]):
                    cmp_hits += 1

    router_summary = {
        "cal_ms": round(cal_ms, 1),
        "single_r1": f"{r1_hits}/{r_single} ({100*r1_hits/max(1,r_single):.1f}%)",
        "single_r2": f"{r2_hits}/{r_single} ({100*r2_hits/max(1,r_single):.1f}%)",
        "compare_exact_top2": f"{cmp_hits}/{cmp_total} ({100*cmp_hits/max(1,cmp_total):.1f}%)",
        "present_top1_min_median": [round(min(pres_top1s), 2), round(statistics.median(pres_top1s), 2)],
        "abstain_top1_max_median": [round(max(abs_top1s), 2), round(statistics.median(abs_top1s), 2)],
    }
    print(f"[Router] {json.dumps(router_summary)}", flush=True)

    # Free router bank GPU index before evaluation
    del bank
    torch.cuda.empty_cache()

    conditions = [
        ("INDEP_RAW", raw_slots, False),
        ("STUB_2GENERIC", s2g_slots, False),
        ("RAW_ADAPTIVE_GATED", raw_slots, True),
        ("STUB2GEN_ADAPTIVE_GATED", s2g_slots, True),
    ]

    all_records: list[dict[str, Any]] = []
    cond_summaries: dict[str, Any] = {}

    for cname, slots_src, use_router in conditions:
        print(f"\n================ {cname} ================", flush=True)
        t_c = time.perf_counter()
        fact_hits = fact_tot = exact_hits = bleeds = abs_hits = abs_tot = 0
        per_q_fact_rates: list[float] = []
        mounts: list[float] = []
        ttfts: list[float] = []

        for qi, q in enumerate(queries, 1):
            rinfo = routing_by_q[q["id"]]
            sel_slots = [slots_src[i] for i in rinfo["chosen"]] if use_router else slots_src
            cache, M, _, mount_ms = mount_qsa10_direct(lm, header_packed, sel_slots, qsa_layers)
            pred, ttft_ms, dec_tps = generate_with_cache(
                lm, lm_head, tok, cache, M, q_suffix_by_q[q["id"]], stop_ids, args.max_new_tokens
            )
            del cache
            torch.cuda.empty_cache()

            sc = score_prediction(q, pred, bleed_sigs)
            fact_hits += sc["facts_hit"]
            fact_tot += sc["facts_total"]
            exact_hits += 1 if sc["exact"] else 0
            bleeds += 1 if sc["bleed"] else 0
            if q["expect_abstain"]:
                abs_tot += 1
                abs_hits += sc["facts_hit"]
            per_q_fact_rates.append(sc["facts_hit"] / max(1, sc["facts_total"]))
            mounts.append(mount_ms + (rinfo["zc_ms"] if use_router else 0.0))
            ttfts.append(ttft_ms)

            rec = {
                "condition": cname,
                "query_id": q["id"],
                "kind": q["kind"],
                "expect_abstain": q["expect_abstain"],
                "mounted_slots": rinfo["chosen"] if use_router else "all",
                "mounted_tokens": M,
                "mount_ms": round(mount_ms, 1),
                "ttft_ms": round(ttft_ms, 1),
                "decode_tok_s": round(dec_tps, 2),
                "facts_hit": sc["facts_hit"],
                "facts_total": sc["facts_total"],
                "exact": sc["exact"],
                "bleed": sc["bleed"],
                "prediction": pred,
            }
            all_records.append(rec)
            if qi % 20 == 0 or qi == len(queries):
                print(
                    f"  [{cname}] {qi:3d}/{len(queries)} | facts={fact_hits}/{fact_tot} "
                    f"({100*fact_hits/max(1,fact_tot):.1f}%) | exact={exact_hits}/{qi} | "
                    f"bleeds={bleeds} | abs={abs_hits}/{abs_tot}",
                    flush=True,
                )

        cond_summaries[cname] = {
            "n_queries": len(queries),
            "facts_hit": fact_hits,
            "facts_total": fact_tot,
            "fact_recall": round(fact_hits / max(1, fact_tot), 4),
            "macro_query_recall": round(statistics.mean(per_q_fact_rates), 4),
            "macro_ci95": bootstrap_ci95(per_q_fact_rates),
            "exact_queries": exact_hits,
            "exact_rate": round(exact_hits / len(queries), 4),
            "bleed_queries": bleeds,
            "abstention": f"{abs_hits}/{abs_tot}",
            "median_mount_ms": round(statistics.median(mounts), 1),
            "median_ttft_ms": round(statistics.median(ttfts), 1),
            "wall_s": round(time.perf_counter() - t_c, 1),
        }

    # Save JSONL and summary JSON
    jsonl_path = Path(f"{out_prefix}.jsonl")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec) + "\n")

    summary = {
        "benchmark": "structured_personnel_dossiers_v1",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "n_entities": len(dossiers),
        "total_tokens": total_toks,
        "n_queries": len(queries),
        "seed": args.seed,
        "encode_raw_s": round(enc_raw_s, 2),
        "encode_s2g_s": round(enc_s2g_s, 2),
        "router": router_summary,
        "conditions": cond_summaries,
    }
    sum_path = Path(f"{out_prefix}_summary.json")
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved {sum_path}", flush=True)
    print(json.dumps(cond_summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
