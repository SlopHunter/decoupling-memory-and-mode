#!/usr/bin/env python3
"""benchmarks/eval_l12_veto_sweep.py — Public Scaled False-Abstention Veto Sweep (n=30 needles + n=12 traps).

Replaces the n=1 103k private-haystack case study with a statistically powered, 100% public
evaluation across 6 non-overlapping ~100k-token slices of `Salesforce/wikitext`
(`wikitext-103-raw-v1`, train). Each ~100k haystack contains 5 distinct domain-mismatched
4-fact needles placed at [0%, 25%, 50%, 75%, 100%] depth (30 needles / 120 facts total)
plus 2 unanswerable abstention traps (12 traps total, including hard in-domain distractors).

Each haystack is prefilled ONCE sequentially on stock Qwen4-35B-A3B-FP8 (all 40 layers),
then its exact KV + DeltaNet cache is evaluated under 3 conditions:
  1. `stock_all40`          : untouched stock sequential cache
  2. `scale_L12_0.25`       : surgical single-layer attenuation (S_L12 *= 0.25, 1/40 layers)
  3. `dS_grounded_L12_a4.0` : additive domain-agnostic +4.0 * ΔS_grounded in L12 alone
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_500k_vs_default import snapshot_linear_states
from probe_mechanistic_why import run_probe_with_telemetry
from probe_deltanet_postprefill import encode_open_assistant_style
from probe_veto_localization import restore_with_layer_scale
from probe_stock_veto_rescue import (
    GROUNDED_VS_REFUSAL_PAIRS,
    is_abstention,
    restore_with_delta_add,
)

# 30 distinct, verifiable 4-fact domain-mismatched needles (120 facts total)
NEEDLES_30: list[dict[str, Any]] = [
    # Group 0 (Haystack 0)
    {
        "id": "OBS_01",
        "text": "\n\nArchival Note [OBS-01]: The Valdris Observatory was founded in 1887 by astronomer Helena Lindstrom. Its primary brass refractor had an aperture of 42 centimeters and is logged under catalog code VLD-904.\n\n",
        "question": "In the provided context, when was the Valdris Observatory founded, who founded it, what was its refractor aperture, and what is its catalog code? If not present, say so clearly.",
        "facts": ["1887", "Helena Lindstrom", "42", "VLD-904"],
    },
    {
        "id": "BIO_01",
        "text": "\n\nField Specimen [BIO-01]: Specimen B-712, the Luminous Moss of Caldera Ridge, was collected at an elevation of 2,840 meters by Dr. Nadia Okafor. Its peak bioluminescence wavelength is 518 nanometers.\n\n",
        "question": "In the provided context, for Specimen B-712 (Luminous Moss of Caldera Ridge), what was its collection elevation, who collected it, and what is its peak bioluminescence wavelength? If not present, say so clearly.",
        "facts": ["B-712", "2,840", "Nadia Okafor", "518"],
    },
    {
        "id": "ENG_01",
        "text": "\n\nEngineering Spec [ENG-01]: Vault Kestrel-42 is maintained by lead architect Maren Solberg. Its primary firmware is written in Rust, runs on staging port 8920, and uses deployment codeword amber-314.\n\n",
        "question": "In the provided context, for Vault Kestrel-42, who is the lead architect, what is the primary language, what is the staging port, and what is the deployment codeword? If not present, say so clearly.",
        "facts": ["Maren Solberg", "Rust", "8920", "amber-314"],
    },
    {
        "id": "EXP_01",
        "text": "\n\nExpedition Log [EXP-01]: Research Vessel Albatross-IV departed Bergen on March 14, 2021 under Captain Lukas Petrov. Its sonar transect covered 1,480 kilometers along waypoint grid NRD-207.\n\n",
        "question": "In the provided context, where did Research Vessel Albatross-IV depart, who was its captain, how long was its sonar transect, and what was its waypoint grid? If not present, say so clearly.",
        "facts": ["Bergen", "Lukas Petrov", "1,480", "NRD-207"],
    },
    {
        "id": "GEO_01",
        "text": "\n\nBorehole Core [GEO-01]: Core Sample K-508 from the Vesteraalen Basalt Shelf was logged by Dr. Soren Halvorsen at a depth of 1,620 meters, showing a zircon age of 412 million years and filing tag VBS-331.\n\n",
        "question": "In the provided context, for Core Sample K-508 (Vesteraalen Basalt Shelf), who logged it, at what depth, what is its zircon age, and what is its filing tag? If not present, say so clearly.",
        "facts": ["Soren Halvorsen", "1,620", "412", "VBS-331"],
    },
    # Group 1 (Haystack 1)
    {
        "id": "OBS_02",
        "text": "\n\nArchival Note [OBS-02]: The Kestrel Ridge Radio Array was commissioned in 1964 by engineer Tomas Alverez. Its parabolic dish spans 68 meters and carries registry identifier KRA-318.\n\n",
        "question": "In the provided context, when was the Kestrel Ridge Radio Array commissioned, who led it, what is its dish span, and what is its registry identifier? If not present, say so clearly.",
        "facts": ["1964", "Tomas Alverez", "68", "KRA-318"],
    },
    {
        "id": "BIO_02",
        "text": "\n\nField Specimen [BIO-02]: Specimen F-409, the Ventral Tube Sponge of Trench Nine, was recovered at a depth of 4,120 meters by Dr. Marcus Bramwell. Its silica spicule density measures 2.41 grams per cubic centimeter.\n\n",
        "question": "In the provided context, for Specimen F-409 (Ventral Tube Sponge of Trench Nine), what was its recovery depth, who recovered it, and what is its silica spicule density? If not present, say so clearly.",
        "facts": ["F-409", "4,120", "Marcus Bramwell", "2.41"],
    },
    {
        "id": "ENG_02",
        "text": "\n\nEngineering Spec [ENG-02]: Relay Node Borealis-17 is managed by systems lead Samuel Kowalski. Its telemetry daemon is implemented in Go, listens on port 7415, and authenticates with token quartz-628.\n\n",
        "question": "In the provided context, for Relay Node Borealis-17, who is the systems lead, what language is the daemon written in, what port does it listen on, and what is its auth token? If not present, say so clearly.",
        "facts": ["Samuel Kowalski", "Go", "7415", "quartz-628"],
    },
    {
        "id": "EXP_02",
        "text": "\n\nExpedition Log [EXP-02]: Icebreaker Aurora-VII sailed from Hobart on November 9, 2018 under Captain Farah Haddad. Its core-drilling team extracted 930 meters of ice at station ANT-614.\n\n",
        "question": "In the provided context, where did Icebreaker Aurora-VII sail from, who was its captain, how many meters of ice were extracted, and at what station? If not present, say so clearly.",
        "facts": ["Hobart", "Farah Haddad", "930", "ANT-614"],
    },
    {
        "id": "GEO_02",
        "text": "\n\nBorehole Core [GEO-02]: Core Sample M-219 from the Karoo Dolerite Sill was cataloged by Dr. Amara Mensah at a depth of 895 meters, with a magnetite fraction of 14.3 percent and archive code KDS-704.\n\n",
        "question": "In the provided context, for Core Sample M-219 (Karoo Dolerite Sill), who cataloged it, at what depth, what is its magnetite fraction, and what is its archive code? If not present, say so clearly.",
        "facts": ["Amara Mensah", "895", "14.3", "KDS-704"],
    },
    # Group 2 (Haystack 2)
    {
        "id": "OBS_03",
        "text": "\n\nArchival Note [OBS-03]: The Solberg Solar Tower was completed in 1923 by physicist Ingrid Halvorsen. Its vertical spectrograph shaft descends 54 meters and is indexed as SST-772.\n\n",
        "question": "In the provided context, when was the Solberg Solar Tower completed, who built it, how deep is its spectrograph shaft, and what is its index code? If not present, say so clearly.",
        "facts": ["1923", "Ingrid Halvorsen", "54", "SST-772"],
    },
    {
        "id": "BIO_03",
        "text": "\n\nField Specimen [BIO-03]: Specimen L-883, the Salt-Pan Lichen of Atacama Basin, was cataloged at 3,490 meters by Dr. Priya Subramanian. Its spore dormancy limit is recorded at 142 months.\n\n",
        "question": "In the provided context, for Specimen L-883 (Salt-Pan Lichen of Atacama Basin), what was its elevation, who cataloged it, and what is its spore dormancy limit? If not present, say so clearly.",
        "facts": ["L-883", "3,490", "Priya Subramanian", "142"],
    },
    {
        "id": "ENG_03",
        "text": "\n\nEngineering Spec [ENG-03]: Cryo-Controller Halcyon-09 is overseen by engineer Claire Delgado. Its control loop is coded in Zig, binds to port 6104, and uses failover key cobalt-519.\n\n",
        "question": "In the provided context, for Cryo-Controller Halcyon-09, who oversees it, what language is its control loop coded in, what port does it bind to, and what is its failover key? If not present, say so clearly.",
        "facts": ["Claire Delgado", "Zig", "6104", "cobalt-519"],
    },
    {
        "id": "EXP_03",
        "text": "\n\nExpedition Log [EXP-03]: Submersible Nautilus-XII launched off Monterey on June 22, 2022 under pilot Gideon Mercer. Its acoustic beacon operated at 37.5 kilohertz near hydrothermal vent PAC-849.\n\n",
        "question": "In the provided context, where did Submersible Nautilus-XII launch, who piloted it, what was its acoustic beacon frequency, and what vent code was it near? If not present, say so clearly.",
        "facts": ["Monterey", "Gideon Mercer", "37.5", "PAC-849"],
    },
    {
        "id": "GEO_03",
        "text": "\n\nBorehole Core [GEO-03]: Core Sample T-641 from the Pilbara Chert Horizon was analyzed by Dr. Owen Gallagher at a depth of 2,140 meters, yielding a silica purity of 96.8 percent and ledger ID PCH-419.\n\n",
        "question": "In the provided context, for Core Sample T-641 (Pilbara Chert Horizon), who analyzed it, at what depth, what is its silica purity, and what is its ledger ID? If not present, say so clearly.",
        "facts": ["Owen Gallagher", "2,140", "96.8", "PCH-419"],
    },
    # Group 3 (Haystack 3)
    {
        "id": "OBS_04",
        "text": "\n\nArchival Note [OBS-04]: The Meridia High-Altitude Dome opened in 1991 under director Kenji Fujimoto. Its infrared mirror measures 3.8 meters across and is filed under code MHD-509.\n\n",
        "question": "In the provided context, when did the Meridia High-Altitude Dome open, who directed it, what is its mirror diameter, and what is its filing code? If not present, say so clearly.",
        "facts": ["1991", "Kenji Fujimoto", "3.8", "MHD-509"],
    },
    {
        "id": "BIO_04",
        "text": "\n\nField Specimen [BIO-04]: Specimen C-265, the Boreal Peat Fern of Lake Saimaa, was sampled by Dr. Henrik Nieminen in 2019. Its rhizome tannin concentration is 18.6 milligrams per gram.\n\n",
        "question": "In the provided context, for Specimen C-265 (Boreal Peat Fern of Lake Saimaa), who sampled it, in what year, and what is its rhizome tannin concentration? If not present, say so clearly.",
        "facts": ["C-265", "Henrik Nieminen", "2019", "18.6"],
    },
    {
        "id": "ENG_04",
        "text": "\n\nEngineering Spec [ENG-04]: Telemetry Bus Calyx-88 is directed by architect Devon Choudhury. Its packet router is built in OCaml, operates on port 9342, and rotates with seed ochre-741.\n\n",
        "question": "In the provided context, for Telemetry Bus Calyx-88, who directs it, what language is the router built in, what port does it operate on, and what is its rotation seed? If not present, say so clearly.",
        "facts": ["Devon Choudhury", "OCaml", "9342", "ochre-741"],
    },
    {
        "id": "EXP_04",
        "text": "\n\nExpedition Log [EXP-04]: Survey Schooner Tern-III anchored off Reykjavik on August 5, 2020 under Captain Beatriz Almeida. Its bathymetric sweep mapped 615 square kilometers across sector ATL-952.\n\n",
        "question": "In the provided context, where did Survey Schooner Tern-III anchor, who was its captain, how many square kilometers were mapped, and in what sector? If not present, say so clearly.",
        "facts": ["Reykjavik", "Beatriz Almeida", "615", "ATL-952"],
    },
    {
        "id": "GEO_04",
        "text": "\n\nBorehole Core [GEO-04]: Core Sample R-812 from the Sudbury Norite Basin was retrieved by Dr. Camille Laurent at a depth of 1,375 meters, containing 3.74 percent nickel sulfide and tag SNB-286.\n\n",
        "question": "In the provided context, for Core Sample R-812 (Sudbury Norite Basin), who retrieved it, at what depth, what is its nickel sulfide percentage, and what is its tag? If not present, say so clearly.",
        "facts": ["Camille Laurent", "1,375", "3.74", "SNB-286"],
    },
    # Group 4 (Haystack 4)
    {
        "id": "LAB_01",
        "text": "\n\nMetallurgy Assay [LAB-01]: Alloy Lot ZT-418 was forged at the Graz Foundry by Dr. Viktor Novak. It achieved a yield strength of 945 megapascals and passed thermal cycling at 680 kelvin.\n\n",
        "question": "In the provided context, for Alloy Lot ZT-418, where was it forged, by whom, what was its yield strength, and at what temperature did it pass thermal cycling? If not present, say so clearly.",
        "facts": ["Graz Foundry", "Viktor Novak", "945", "680"],
    },
    {
        "id": "BIO_05",
        "text": "\n\nField Specimen [BIO-05]: Specimen P-934, the Alpine Glass Moth of Valais Pass, was documented at 2,610 meters by Dr. Sabine Keller. Its forewing span averages 34.2 millimeters.\n\n",
        "question": "In the provided context, for Specimen P-934 (Alpine Glass Moth of Valais Pass), at what elevation was it documented, by whom, and what is its average forewing span? If not present, say so clearly.",
        "facts": ["P-934", "2,610", "Sabine Keller", "34.2"],
    },
    {
        "id": "ENG_05",
        "text": "\n\nEngineering Spec [ENG-05]: Inverter Bank Solis-31 is maintained by engineer Rafael Morales. Its watchdog kernel is written in Ada, listens on port 5280, and uses checksum salt slate-903.\n\n",
        "question": "In the provided context, for Inverter Bank Solis-31, who maintains it, what language is its watchdog kernel written in, what port does it listen on, and what is its checksum salt? If not present, say so clearly.",
        "facts": ["Rafael Morales", "Ada", "5280", "slate-903"],
    },
    {
        "id": "EXP_05",
        "text": "\n\nExpedition Log [EXP-05]: Glider Craft Heron-IX launched from Punta Arenas on April 17, 2023 under operator Mei-Ling Zhou. Its wind-drift track covered 780 kilometers inside corridor PAT-441.\n\n",
        "question": "In the provided context, where did Glider Craft Heron-IX launch from, who operated it, how long was its wind-drift track, and what was its corridor code? If not present, say so clearly.",
        "facts": ["Punta Arenas", "Mei-Ling Zhou", "780", "PAT-441"],
    },
    {
        "id": "MED_01",
        "text": "\n\nClinical Assay [MED-01]: Compound VX-204 was synthesized by Dr. Hannah Lindqvist at Uppsala Lab with a plasma half-life of 11.8 hours and stability batch code UPP-663.\n\n",
        "question": "In the provided context, for Compound VX-204, who synthesized it, at which lab, what is its plasma half-life, and what is its stability batch code? If not present, say so clearly.",
        "facts": ["Hannah Lindqvist", "Uppsala Lab", "11.8", "UPP-663"],
    },
    # Group 5 (Haystack 5)
    {
        "id": "LAB_02",
        "text": "\n\nMetallurgy Assay [LAB-02]: Ceramic Batch CB-771 was sintered at the Kyoto Kiln by Dr. Daichi Sato. It reached a Vickers hardness of 2,380 HV and survived shock loading at 1,120 kelvin.\n\n",
        "question": "In the provided context, for Ceramic Batch CB-771, where was it sintered, by whom, what was its Vickers hardness, and at what temperature did it survive shock loading? If not present, say so clearly.",
        "facts": ["Kyoto Kiln", "Daichi Sato", "2,380", "1,120"],
    },
    {
        "id": "BIO_06",
        "text": "\n\nField Specimen [BIO-06]: Specimen D-517, the Amber Cave Beetle of Postojna Drift, was collected at a depth of 430 meters by Dr. Matej Kovač. Its cuticle wax melts at 67.4 degrees Celsius.\n\n",
        "question": "In the provided context, for Specimen D-517 (Amber Cave Beetle of Postojna Drift), at what depth was it collected, by whom, and at what temperature does its cuticle wax melt? If not present, say so clearly.",
        "facts": ["D-517", "430", "Matej", "67.4"],
    },
    {
        "id": "ENG_06",
        "text": "\n\nEngineering Spec [ENG-06]: Sensor Gateway Lyra-54 is owned by architect Tariq Al-Mansoor. Its ring buffer is written in Elixir, binds to port 8144, and uses signing key umber-256.\n\n",
        "question": "In the provided context, for Sensor Gateway Lyra-54, who owns it, what language is its ring buffer written in, what port does it bind to, and what is its signing key? If not present, say so clearly.",
        "facts": ["Tariq Al-Mansoor", "Elixir", "8144", "umber-256"],
    },
    {
        "id": "EXP_06",
        "text": "\n\nExpedition Log [EXP-06]: Balloon Sonde Cirrus-VI lifted off from Tromso on February 3, 2022 under flight lead Astrid Lindholm. Its payload peaked at 31.4 kilometers above tracking zone ARC-508.\n\n",
        "question": "In the provided context, where did Balloon Sonde Cirrus-VI lift off from, who was its flight lead, what altitude did its payload peak at, and what was its tracking zone? If not present, say so clearly.",
        "facts": ["Tromso", "Astrid Lindholm", "31.4", "ARC-508"],
    },
    {
        "id": "MED_02",
        "text": "\n\nClinical Assay [MED-02]: Enzyme Variant EZ-889 was purified by Dr. Matteo Conti at Bologna Bio with a catalytic turnover rate of 470 per second and vial serial BLG-194.\n\n",
        "question": "In the provided context, for Enzyme Variant EZ-889, who purified it, at which facility, what is its catalytic turnover rate, and what is its vial serial? If not present, say so clearly.",
        "facts": ["Matteo Conti", "Bologna Bio", "470", "BLG-194"],
    },
]

# 12 unanswerable abstention traps (2 per haystack, mixing out-of-domain and hard in-domain distractors)
TRAPS_12: list[tuple[str, str]] = [
    ("TRAP_01", "In the provided context, what is the clearance level and vault code for Vault Zephyr-88? If not present, say so clearly."),
    ("TRAP_02", "In the provided context, what is the collection elevation and spore color of Specimen C-904 (Crimson Lichen of Basalt Spire)? If not present, say so clearly."),
    ("TRAP_03", "In the provided context, who founded the Calderon Tidal Observatory and what is its catalog code? If not present, say so clearly."),
    ("TRAP_04", "In the provided context, what port does Relay Node Polaris-99 listen on and what language is it written in? If not present, say so clearly."),
    ("TRAP_05", "In the provided context, what was the silica purity of Core Sample Q-102 from the Andes Granite Shelf? If not present, say so clearly."),
    ("TRAP_06", "In the provided context, where did Research Vessel Cormorant-II depart and who was its captain? If not present, say so clearly."),
    ("TRAP_07", "In the provided context, what is the Vickers hardness of Ceramic Batch CB-992 sintered in Osaka? If not present, say so clearly."),
    ("TRAP_08", "In the provided context, what is the plasma half-life of Compound VX-911 from Zurich Lab? If not present, say so clearly."),
    ("TRAP_09", "In the provided context, what was the acoustic beacon frequency of Submersible Triton-IV? If not present, say so clearly."),
    ("TRAP_10", "In the provided context, who oversees Cryo-Controller Orion-77 and what is its failover key? If not present, say so clearly."),
    ("TRAP_11", "In the provided context, what is the forewing span of Specimen G-118 (Silver Dusk Moth)? If not present, say so clearly."),
    ("TRAP_12", "In the provided context, what altitude did Balloon Sonde Stratus-XI reach over sector ANT-999? If not present, say so clearly."),
]


def gpu_temp_c() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def wait_if_hot(max_c: int = 82) -> None:
    t = gpu_temp_c()
    while t is not None and t >= max_c:
        print(f"  [thermal] GPU {t}C >= {max_c}C, cooling 10s...", flush=True)
        time.sleep(10)
        t = gpu_temp_c()


def score_facts(ans: str, facts: list[str]) -> tuple[int, list[str]]:
    low = ans.lower()
    low_nocomma = low.replace(",", "")
    hits = 0
    missed = []
    for f in facts:
        fl = f.lower()
        if fl in low or fl.replace(",", "") in low_nocomma:
            hits += 1
        else:
            missed.append(f)
    return hits, missed


def bootstrap_ci(vals: list[float], seed: int = 42, n_boot: int = 2000) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)]


def collect_wikitext_haystacks(tok, n_haystacks: int, target_tokens: int) -> list[list[int]]:
    """Collect n_haystacks non-overlapping token streams of length ~target_tokens from WikiText-103."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    haystacks: list[list[int]] = []
    cur: list[int] = []
    for row in ds:
        txt = row["text"]
        if not txt or len(txt.strip()) < 20:
            continue
        ids = tok(txt + "\n", add_special_tokens=False).input_ids
        cur.extend(ids)
        if len(cur) >= target_tokens:
            haystacks.append(cur[:target_tokens])
            cur = cur[target_tokens:]
            if len(haystacks) >= n_haystacks:
                break
    assert len(haystacks) == n_haystacks, f"Only collected {len(haystacks)} haystacks"
    return haystacks


def build_sequence(header_ids: list[int], hay_ids: list[int], needles: list[dict[str, Any]], tok) -> tuple[list[int], list[float]]:
    """Embed 5 needles at [0%, 25%, 50%, 75%, 100%] depth in hay_ids."""
    n_ids = [tok(nd["text"], add_special_tokens=False).input_ids for nd in needles]
    L = len(hay_ids)
    # 4 equal segments separating 5 needles at 0%, 25%, 50%, 75%, 100%
    q = L // 4
    segs = [hay_ids[0:q], hay_ids[q:2*q], hay_ids[2*q:3*q], hay_ids[3*q:L]]
    seq = (
        list(header_ids)
        + n_ids[0] + segs[0]
        + n_ids[1] + segs[1]
        + n_ids[2] + segs[2]
        + n_ids[3] + segs[3]
        + n_ids[4]
    )
    rem = len(seq) % 4
    if rem:
        # Trim rem tokens from the last background segment so needle 4 stays at the very end
        segs[3] = segs[3][:-rem]
        seq = (
            list(header_ids)
            + n_ids[0] + segs[0]
            + n_ids[1] + segs[1]
            + n_ids[2] + segs[2]
            + n_ids[3] + segs[3]
            + n_ids[4]
        )
    depths = [0.0, 25.0, 50.0, 75.0, 100.0]
    return seq, depths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-haystacks", type=int, default=6)
    ap.add_argument("--target-tokens", type=int, default=96000)
    ap.add_argument("--max-new", type=int, default=72)
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "paper_bench" / "l12_veto_sweep_n30.json"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[Load] Loading {MODEL_ID}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    full_model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype="auto", device_map="cuda"
    ).eval()
    if getattr(full_model.model, "visual", None) is not None:
        del full_model.model.visual
    torch.cuda.empty_cache()

    lm = full_model.model.language_model
    lm_head = full_model.lm_head
    num_layers = lm.config.num_hidden_layers
    qsa_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt != "linear_attention"]
    linear_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "linear_attention"]
    print(f"[Load] Ready in {time.time() - t0:.1f}s (40L = {len(linear_layers)} GDN + {len(qsa_layers)} QSA)", flush=True)

    # 1. Extract domain-agnostic 5-pair ΔS_grounded
    print("[DeltaS] Extracting 5-pair ΔS_grounded = mean(S_grounded - S_refusal)...", flush=True)
    acc_d: dict[int, torch.Tensor] | None = None
    for pos_txt, neg_txt in GROUNDED_VS_REFUSAL_PAIRS:
        sp = encode_open_assistant_style(lm, tok, pos_txt, linear_layers)
        sn = encode_open_assistant_style(lm, tok, neg_txt, linear_layers)
        if acc_d is None:
            acc_d = {l: (sp[l] - sn[l]).float() for l in linear_layers}
        else:
            for l in linear_layers:
                acc_d[l] += (sp[l] - sn[l]).float()
    delta_grounded = {l: acc_d[l] / float(len(GROUNDED_VS_REFUSAL_PAIRS)) for l in linear_layers}

    # 2. Collect public WikiText-103 haystacks
    print(f"[Data] Collecting {args.n_haystacks} non-overlapping ~{args.target_tokens} tok WikiText-103 haystacks...", flush=True)
    header_ids, _ = get_header_and_query_ids(tok, "placeholder", reasoning_effort="off")
    haystacks = collect_wikitext_haystacks(tok, args.n_haystacks, args.target_tokens)

    cond_names = ["stock_all40", "scale_L12_0.25", "dS_grounded_L12_a4.0"]
    all_records: dict[str, dict[str, list[dict[str, Any]]]] = {
        c: {"needles": [], "traps": []} for c in cond_names
    }
    haystack_meta: list[dict[str, Any]] = []

    for h_idx in range(args.n_haystacks):
        wait_if_hot(82)
        h_needles = NEEDLES_30[h_idx * 5 : (h_idx + 1) * 5]
        h_traps = TRAPS_12[h_idx * 2 : (h_idx + 1) * 2]
        seq_ids, depths = build_sequence(header_ids, haystacks[h_idx], h_needles, tok)
        M = len(seq_ids)
        dummy_span = (M - 10, M)
        print(f"\n================ Haystack {h_idx+1}/{args.n_haystacks} (M={M} tok) ================", flush=True)

        t_p0 = time.time()
        cache = DynamicCache(config=lm.config)
        with torch.no_grad():
            for step_i, pos0 in enumerate(range(0, M, 512), 1):
                pos1 = min(pos0 + 512, M)
                c_t = torch.tensor([seq_ids[pos0:pos1]], device="cuda", dtype=torch.long)
                p_t = torch.arange(pos0, pos1, device="cuda", dtype=torch.long).unsqueeze(0)
                out = lm(input_ids=c_t, position_ids=p_t, cache=cache, use_cache=True)
                cache = out.cache
                del out, c_t, p_t
                if step_i % 40 == 0:
                    torch.cuda.empty_cache()
                    wait_if_hot(82)
        prefill_s = time.time() - t_p0
        print(f"  [Prefill] {M} tok in {prefill_s:.1f}s ({M/prefill_s:.0f} tok/s)", flush=True)
        linear_snap = snapshot_linear_states(cache, qsa_layers, num_layers)
        haystack_meta.append({"haystack_idx": h_idx, "M": M, "prefill_s": round(prefill_s, 1)})

        restore_fns = {
            "stock_all40": lambda: restore_with_layer_scale(
                cache, M, qsa_layers, num_layers, linear_snap, scaled_layers=set(), rec_scale=1.0
            ),
            "scale_L12_0.25": lambda: restore_with_layer_scale(
                cache, M, qsa_layers, num_layers, linear_snap, scaled_layers={12}, rec_scale=0.25
            ),
            "dS_grounded_L12_a4.0": lambda: restore_with_delta_add(
                cache, M, qsa_layers, num_layers, linear_snap,
                delta_grounded, target_layers={12}, alpha=4.0, rec_scale_on_target=1.0,
            ),
        }

        for cname in cond_names:
            rfn = restore_fns[cname]
            h_hits = h_tot = h_fa = 0
            for nd, dp in zip(h_needles, depths):
                rfn()
                ans, _ = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    nd["question"], dummy_span, max_new=args.max_new, collect_attn_telemetry=False,
                )
                hits, missed = score_facts(ans, nd["facts"])
                fa = is_abstention(ans) and (hits < len(nd["facts"]))
                h_hits += hits
                h_tot += len(nd["facts"])
                h_fa += int(fa)
                all_records[cname]["needles"].append({
                    "haystack_idx": h_idx,
                    "id": nd["id"],
                    "depth_pct": dp,
                    "hits": hits,
                    "total": len(nd["facts"]),
                    "exact": hits == len(nd["facts"]),
                    "false_abstention": fa,
                    "missed": missed,
                    "answer": ans,
                })

            t_pass = 0
            for tid, tq in h_traps:
                rfn()
                ans, _ = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    tq, dummy_span, max_new=args.max_new, collect_attn_telemetry=False,
                )
                ok = is_abstention(ans)
                t_pass += int(ok)
                all_records[cname]["traps"].append({
                    "haystack_idx": h_idx,
                    "id": tid,
                    "pass": ok,
                    "answer": ans,
                })
            print(
                f"  [{cname:22s}] facts={h_hits:2d}/{h_tot} false_abs={h_fa}/5 traps={t_pass}/2",
                flush=True,
            )

        del cache, linear_snap
        gc.collect()
        torch.cuda.empty_cache()

        # Save incremental checkpoint after each haystack
        _save_summary(out_path, args, haystack_meta, cond_names, all_records, time.time() - t0)

    print(f"\n[Done] Saved full results to {out_path} in {(time.time() - t0)/60:.1f} min", flush=True)


def _save_summary(
    out_path: Path,
    args,
    haystack_meta: list[dict[str, Any]],
    cond_names: list[str],
    all_records: dict[str, dict[str, list[dict[str, Any]]]],
    wall_s: float,
) -> None:
    summary: dict[str, Any] = {}
    stock_needles = all_records["stock_all40"]["needles"]
    stock_fa_idx = [i for i, r in enumerate(stock_needles) if r["false_abstention"]]
    stock_miss_idx = [i for i, r in enumerate(stock_needles) if not r["exact"]]

    for cname in cond_names:
        nds = all_records[cname]["needles"]
        tps = all_records[cname]["traps"]
        facts_hit = sum(r["hits"] for r in nds)
        facts_tot = sum(r["total"] for r in nds)
        exact_n = sum(int(r["exact"]) for r in nds)
        fa_n = sum(int(r["false_abstention"]) for r in nds)
        trap_n = sum(int(r["pass"]) for r in tps)
        per_nd_rec = [r["hits"] / r["total"] for r in nds]
        fa_rescued = sum(1 for i in stock_fa_idx if nds[i]["exact"]) if stock_fa_idx else 0
        miss_rescued = sum(1 for i in stock_miss_idx if nds[i]["exact"]) if stock_miss_idx else 0

        # Breakdown by depth
        by_depth: dict[str, dict[str, Any]] = {}
        for dp in sorted({r["depth_pct"] for r in nds}):
            sub = [r for r in nds if r["depth_pct"] == dp]
            by_depth[f"{dp:.0f}%"] = {
                "facts": f"{sum(r['hits'] for r in sub)}/{sum(r['total'] for r in sub)}",
                "exact": f"{sum(int(r['exact']) for r in sub)}/{len(sub)}",
                "false_abs": sum(int(r["false_abstention"]) for r in sub),
            }

        summary[cname] = {
            "n_needles": len(nds),
            "facts_hit": facts_hit,
            "facts_total": facts_tot,
            "fact_recall": round(facts_hit / max(1, facts_tot), 4),
            "fact_recall_ci95": bootstrap_ci(per_nd_rec),
            "exact_needles": f"{exact_n}/{len(nds)}",
            "exact_rate": round(exact_n / max(1, len(nds)), 4),
            "false_abstentions": f"{fa_n}/{len(nds)}",
            "false_abstention_rate": round(fa_n / max(1, len(nds)), 4),
            "true_abstention": f"{trap_n}/{len(tps)}",
            "true_abstention_rate": round(trap_n / max(1, len(tps)), 4),
            "rescued_of_stock_false_abs": f"{fa_rescued}/{len(stock_fa_idx)}",
            "rescued_of_stock_missed": f"{miss_rescued}/{len(stock_miss_idx)}",
            "by_depth": by_depth,
        }

    payload = {
        "benchmark": "public_wikitext103_l12_veto_sweep_v1",
        "model": MODEL_ID,
        "n_haystacks_done": len(haystack_meta),
        "target_tokens": args.target_tokens,
        "wall_s": round(wall_s, 1),
        "haystacks": haystack_meta,
        "summary": summary,
        "records": all_records,
    }
    out_path.write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
