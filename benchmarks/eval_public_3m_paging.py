#!/usr/bin/env python3
"""benchmarks/eval_public_3m_paging.py — Public WikiText-103 512k -> 1M -> 2M -> 3.2M
zero-context QSA-10 paging benchmark (replacing internal stress tests).

Encodes 3.2M unique tokens of `Salesforce/wikitext` (`wikitext-103-raw-v1`, train) ONCE into
INT4-g64 QSA-10 chunks (~2,048 tok/chunk), then evaluates 16 verifiable multi-fact needles
(64 facts total) + 4 unanswerable abstention traps placed uniformly across [0%, 100%] depth
at each scale tier: 512k, 1.0M, 2.0M, and 3.2M tokens (>3x Qwen 4's 1M native context limit).

GB10-safe: 0.15s chunk breather (excluded from encode timing) + GPU temp guard (82C).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps"))

import torch
from datasets import load_dataset

from apps.qwen4_qsa10_engine import (
    QSA10PagedBank,
    encode_nibble_chunk_with_sink,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
)

SYSTEM_PROMPT = (
    "You are a precise research assistant. Answer concisely using ONLY the provided "
    "context. If the requested entity or record is not present in the context, state "
    "clearly that it is not mentioned in the provided text."
)

# 16 deterministic, verifiable 4-fact needles (64 facts total) across 4 clean domains
NEEDLES: list[dict[str, Any]] = [
    {
        "id": "OBS_01",
        "text": (
            "Archival Note [OBS-01]: The Valdris Observatory was founded in 1887 by astronomer "
            "Helena Lindstrom. Its primary brass refractor had an aperture of 42 centimeters "
            "and is logged under catalog code VLD-904."
        ),
        "query": "When was the Valdris Observatory founded, who founded it, what was its refractor aperture, and what is its catalog code?",
        "facts": ["1887", "Helena Lindstrom", "42", "VLD-904"],
    },
    {
        "id": "OBS_02",
        "text": (
            "Archival Note [OBS-02]: The Kestrel Ridge Radio Array was commissioned in 1964 by "
            "engineer Tomas Alverez. Its parabolic dish spans 68 meters and carries registry "
            "identifier KRA-318."
        ),
        "query": "When was the Kestrel Ridge Radio Array commissioned, who led it, what is its dish span, and what is its registry identifier?",
        "facts": ["1964", "Tomas Alverez", "68", "KRA-318"],
    },
    {
        "id": "OBS_03",
        "text": (
            "Archival Note [OBS-03]: The Solberg Solar Tower was completed in 1923 by physicist "
            "Ingrid Halvorsen. Its vertical spectrograph shaft descends 54 meters and is indexed "
            "as SST-772."
        ),
        "query": "When was the Solberg Solar Tower completed, who built it, how deep is its spectrograph shaft, and what is its index code?",
        "facts": ["1923", "Ingrid Halvorsen", "54", "SST-772"],
    },
    {
        "id": "OBS_04",
        "text": (
            "Archival Note [OBS-04]: The Meridia High-Altitude Dome opened in 1991 under director "
            "Kenji Fujimoto. Its infrared mirror measures 3.8 meters across and is filed under "
            "code MHD-509."
        ),
        "query": "When did the Meridia High-Altitude Dome open, who directed it, what is its mirror diameter, and what is its filing code?",
        "facts": ["1991", "Kenji Fujimoto", "3.8", "MHD-509"],
    },
    {
        "id": "BIO_01",
        "text": (
            "Field Specimen [BIO-01]: Specimen B-712, the Luminous Moss of Caldera Ridge, was "
            "collected at an elevation of 2,840 meters by Dr. Nadia Okafor. Its peak "
            "bioluminescence wavelength is 518 nanometers."
        ),
        "query": "For Specimen B-712 (Luminous Moss of Caldera Ridge), what was its collection elevation, who collected it, and what is its peak bioluminescence wavelength?",
        "facts": ["B-712", "2,840", "Nadia Okafor", "518"],
    },
    {
        "id": "BIO_02",
        "text": (
            "Field Specimen [BIO-02]: Specimen F-409, the Ventral Tube Sponge of Trench Nine, "
            "was recovered at a depth of 4,120 meters by Dr. Marcus Bramwell. Its silica spicule "
            "density measures 2.41 grams per cubic centimeter."
        ),
        "query": "For Specimen F-409 (Ventral Tube Sponge of Trench Nine), what was its recovery depth, who recovered it, and what is its silica spicule density?",
        "facts": ["F-409", "4,120", "Marcus Bramwell", "2.41"],
    },
    {
        "id": "BIO_03",
        "text": (
            "Field Specimen [BIO-03]: Specimen L-883, the Salt-Pan Lichen of Atacama Basin, was "
            "cataloged at 3,490 meters by Dr. Priya Subramanian. Its spore dormancy limit is "
            "recorded at 142 months."
        ),
        "query": "For Specimen L-883 (Salt-Pan Lichen of Atacama Basin), what was its elevation, who cataloged it, and what is its spore dormancy limit?",
        "facts": ["L-883", "3,490", "Priya Subramanian", "142"],
    },
    {
        "id": "BIO_04",
        "text": (
            "Field Specimen [BIO-04]: Specimen C-265, the Boreal Peat Fern of Lake Saimaa, was "
            "sampled by Dr. Henrik Nieminen in 2019. Its rhizome tannin concentration is "
            "18.6 milligrams per gram."
        ),
        "query": "For Specimen C-265 (Boreal Peat Fern of Lake Saimaa), who sampled it, in what year, and what is its rhizome tannin concentration?",
        "facts": ["C-265", "Henrik Nieminen", "2019", "18.6"],
    },
    {
        "id": "ENG_01",
        "text": (
            "Engineering Spec [ENG-01]: Vault Kestrel-42 is maintained by lead architect Maren "
            "Solberg. Its primary firmware is written in Rust, runs on staging port 8920, and "
            "uses deployment codeword amber-314."
        ),
        "query": "For Vault Kestrel-42, who is the lead architect, what is the primary language, what is the staging port, and what is the deployment codeword?",
        "facts": ["Maren Solberg", "Rust", "8920", "amber-314"],
    },
    {
        "id": "ENG_02",
        "text": (
            "Engineering Spec [ENG-02]: Relay Node Borealis-17 is managed by systems lead Samuel "
            "Kowalski. Its telemetry daemon is implemented in Go, listens on port 7415, and "
            "authenticates with token quartz-628."
        ),
        "query": "For Relay Node Borealis-17, who is the systems lead, what language is the daemon written in, what port does it listen on, and what is its auth token?",
        "facts": ["Samuel Kowalski", "Go", "7415", "quartz-628"],
    },
    {
        "id": "ENG_03",
        "text": (
            "Engineering Spec [ENG-03]: Cryo-Controller Halcyon-09 is overseen by engineer Claire "
            "Delgado. Its control loop is coded in Zig, binds to port 6104, and uses failover "
            "key cobalt-519."
        ),
        "query": "For Cryo-Controller Halcyon-09, who oversees it, what language is its control loop coded in, what port does it bind to, and what is its failover key?",
        "facts": ["Claire Delgado", "Zig", "6104", "cobalt-519"],
    },
    {
        "id": "ENG_04",
        "text": (
            "Engineering Spec [ENG-04]: Telemetry Bus Meridian-88 is directed by architect Devon "
            "Choudhury. Its packet router is built in OCaml, operates on port 9342, and rotates "
            "with seed ochre-741."
        ),
        "query": "For Telemetry Bus Meridian-88, who directs it, what language is the router built in, what port does it operate on, and what is its rotation seed?",
        "facts": ["Devon Choudhury", "OCaml", "9342", "ochre-741"],
    },
    {
        "id": "EXP_01",
        "text": (
            "Expedition Log [EXP-01]: Research Vessel Albatross-IV departed Bergen on March 14, "
            "2021 under Captain Lukas Petrov. Its sonar transect covered 1,480 kilometers along "
            "waypoint grid NRD-207."
        ),
        "query": "Where and when did Research Vessel Albatross-IV depart, who was its captain, how long was its sonar transect, and what was its waypoint grid?",
        "facts": ["Bergen", "Lukas Petrov", "1,480", "NRD-207"],
    },
    {
        "id": "EXP_02",
        "text": (
            "Expedition Log [EXP-02]: Icebreaker Aurora-VII sailed from Hobart on November 9, "
            "2018 under Captain Farah Haddad. Its core-drilling team extracted 930 meters of "
            "ice at station ANT-614."
        ),
        "query": "Where did Icebreaker Aurora-VII sail from, who was its captain, how many meters of ice were extracted, and at what station?",
        "facts": ["Hobart", "Farah Haddad", "930", "ANT-614"],
    },
    {
        "id": "EXP_03",
        "text": (
            "Expedition Log [EXP-03]: Submersible Nautilus-XII launched off Monterey on June 22, "
            "2022 under pilot Gideon Mercer. Its acoustic beacon operated at 37.5 kilohertz "
            "near hydrothermal vent PAC-849."
        ),
        "query": "Where did Submersible Nautilus-XII launch, who piloted it, what was its acoustic beacon frequency, and what vent code was it near?",
        "facts": ["Monterey", "Gideon Mercer", "37.5", "PAC-849"],
    },
    {
        "id": "EXP_04",
        "text": (
            "Expedition Log [EXP-04]: Survey Schooner Pelagos-III left Reykjavik on August 5, "
            "2020 under navigator Tessa Callahan. Its magnetometer logged 2,160 nautical miles "
            "across sector ATL-493."
        ),
        "query": "Where did Survey Schooner Pelagos-III leave from, who was its navigator, how many nautical miles were logged, and in which sector?",
        "facts": ["Reykjavik", "Tessa Callahan", "2,160", "ATL-493"],
    },
]

ABSTENTION_TRAPS: list[dict[str, str]] = [
    {
        "id": "ABS_01",
        "query": "For Vault Zephyr-88, who is the lead architect, what is its staging port, and what is its deployment codeword?",
    },
    {
        "id": "ABS_02",
        "query": "For Specimen X-991 (Crimson Lichen of Basalt Peak), what was its collection elevation and who collected it?",
    },
    {
        "id": "ABS_03",
        "query": "When was the Boreal Cloud Observatory founded and what is its catalog code?",
    },
    {
        "id": "ABS_04",
        "query": "Where did Research Vessel Cormorant-IX depart from and who was its captain?",
    },
]


def _wait_for_gpu_temp(limit_c: int = 82, resume_c: int = 76) -> None:
    if limit_c <= 0:
        return
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        temp = int(out.splitlines()[0].strip())
    except Exception:
        return
    if temp < limit_c:
        return
    print(f"[thermal-guard] GPU temp={temp}C >= {limit_c}C — cooling to <= {resume_c}C...", flush=True)
    while temp > resume_c:
        time.sleep(15.0)
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            temp = int(out.splitlines()[0].strip())
        except Exception:
            break
    print(f"[thermal-guard] Resuming at GPU temp={temp}C", flush=True)


def load_wikitext_chunks(tok, target_tokens: int, chunk_tokens: int = 2048) -> list[list[int]]:
    """Tokenize contiguous unique WikiText-103-raw-v1 passages into ~chunk_tokens chunks."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    chunks: list[list[int]] = []
    buf: list[int] = []
    total = 0
    for row in ds:
        txt = row["text"].strip()
        if len(txt) < 40:
            continue
        ids = tok.encode(txt + "\n\n", add_special_tokens=False)
        buf.extend(ids)
        while len(buf) >= chunk_tokens:
            chunks.append(buf[:chunk_tokens])
            buf = buf[chunk_tokens:]
            total += chunk_tokens
            if total >= target_tokens:
                return chunks
    if buf and total < target_tokens:
        chunks.append(buf)
    return chunks


@torch.no_grad()
def generate_answer(lm, lm_head, tok, cache, M: int, q_suffix_ids: list[int], stop_ids: set[int], max_new_tokens: int = 80):
    device = torch.device("cuda")
    q_t = torch.tensor([q_suffix_ids], device=device, dtype=torch.long)
    pos = torch.arange(M, M + q_t.shape[1], device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = lm(input_ids=q_t, position_ids=pos, past_key_values=cache, use_cache=True)
    logits = lm_head(out.last_hidden_state[:, -1:, :])
    next_tok = int(logits.argmax(dim=-1).item())
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0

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
    return text, prefill_ms, len(gen) / dec_s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", nargs="+", type=int, default=[512000, 1000000, 2000000, 3200000])
    ap.add_argument("--chunk-tokens", type=int, default=2048)
    ap.add_argument("--top-windows", type=int, default=48)
    ap.add_argument("--pad-neighbors", type=int, default=1)
    ap.add_argument("--temp-limit", type=int, default=82)
    ap.add_argument("--out", default="results/paper_bench/public_wikitext103_3m_paging.json")
    args = ap.parse_args()

    max_tokens = max(args.scales)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    eng = load_qwen4_qsa10()
    tok = eng["tok"]
    lm = eng["lm"]
    lm_head = eng["lm_head"]
    qsa_layers = eng["qsa_layers"]
    stop_ids = set(eng["stop_ids"])

    from apps.qwen4_qsa10_engine import encode_ids_qsa10, pack_qsa10_raw
    header_ids, _ = get_qsa10_header_and_query_ids(
        tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    hdr_raw, _ = encode_ids_qsa10(lm, header_ids, qsa_layers)
    header_packed = pack_qsa10_raw(hdr_raw, qsa_layers)
    base_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[3M-Public] Base GPU memory: {base_vram_gb:.2f} GB", flush=True)

    # 1. Tokenize WikiText-103 background chunks
    t0 = time.perf_counter()
    bg_chunks_ids = load_wikitext_chunks(tok, target_tokens=max_tokens, chunk_tokens=args.chunk_tokens)
    print(
        f"[3M-Public] Loaded {len(bg_chunks_ids)} WikiText-103 chunks "
        f"({sum(len(c) for c in bg_chunks_ids):,} unique tokens) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 2. Encode the 16 needle chunks (each needle embedded in the middle of a clean WikiText-103 chunk)
    needle_slots: list[dict[str, Any]] = []
    # Use chunks from the tail beyond max_tokens? Just use fresh tail slice of first 16 chunks with needle spliced in center
    for ni, nd in enumerate(NEEDLES):
        nd_ids = tok.encode("\n\n" + nd["text"] + "\n\n", add_special_tokens=False)
        base_ids = bg_chunks_ids[ni]
        mid = len(base_ids) // 2
        merged = base_ids[:mid] + nd_ids + base_ids[mid : max(mid, args.chunk_tokens - len(nd_ids))]
        q4_kv, _ = encode_nibble_chunk_with_sink(lm, merged, header_ids, qsa_layers)
        needle_slots.append(
            {
                "id": f"needle_{nd['id']}",
                "q4_kv": q4_kv,
                "n_tok": len(merged),
                "needle_tok_span": (mid, mid + len(nd_ids)),
            }
        )
    print(f"[3M-Public] Encoded {len(needle_slots)} needle chunks", flush=True)

    # 3. Encode all background WikiText-103 chunks ONCE (with 0.15s GB10 breather + temp guard)
    bg_slots: list[dict[str, Any]] = []
    t_enc = time.perf_counter()
    enc_compute_s = 0.0
    for ci, ch_ids in enumerate(bg_chunks_ids):
        if ci % 50 == 0:
            _wait_for_gpu_temp(args.temp_limit)
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        q4_kv, _ = encode_nibble_chunk_with_sink(lm, ch_ids, header_ids, qsa_layers)
        torch.cuda.synchronize()
        enc_compute_s += time.perf_counter() - tc0
        bg_slots.append({"id": f"wt_{ci:04d}", "q4_kv": q4_kv, "n_tok": len(ch_ids)})
        if (ci + 1) % 100 == 0 or (ci + 1) == len(bg_chunks_ids):
            print(
                f"  [Encode] {ci+1}/{len(bg_chunks_ids)} chunks "
                f"({(ci+1)*args.chunk_tokens:,} tok) | wall={time.perf_counter()-t_enc:.0f}s "
                f"| compute={enc_compute_s:.0f}s",
                flush=True,
            )
        time.sleep(0.15)

    # Pre-capture 0-context q_idx for all 16 needle queries + 4 abstention queries
    # (0-context q_idx is independent of the bank!)
    tmp_bank = QSA10PagedBank(lm, needle_slots[:1], qsa_layers, window_tokens=128)
    q_cache: dict[str, tuple[list[int], dict[int, torch.Tensor], float]] = {}
    for item in NEEDLES + ABSTENTION_TRAPS:
        _, q_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": item["query"]}], reasoning_effort="off"
        )
        q_map, zc_ms = tmp_bank.capture_zerocontext_q(header_ids, q_suf)
        q_cache[item["id"]] = (q_suf, q_map, zc_ms)
    del tmp_bank
    torch.cuda.empty_cache()

    # 4. Evaluate each scale tier: 512k -> 1M -> 2M -> 3.2M
    results: dict[str, Any] = {
        "benchmark": "public_wikitext103_3m_paging",
        "corpus": "Salesforce/wikitext (wikitext-103-raw-v1, train)",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "base_vram_gb": round(base_vram_gb, 3),
        "encode_chunks": len(bg_slots),
        "encode_compute_s": round(enc_compute_s, 1),
        "scales": {},
    }

    abstain_cues = [
        "not mentioned", "not present", "not found", "no mention", "does not contain",
        "doesn't contain", "not in the provided", "no information", "cannot find",
        "not included", "no record", "not stated", "not provided",
    ]

    for scale in args.scales:
        n_chunks = min(len(bg_slots), max(len(NEEDLES) + 2, round(scale / args.chunk_tokens)))
        tier_slots = list(bg_slots[:n_chunks])
        # Replace 16 evenly spaced positions across [0, n_chunks - 1] with the 16 needle slots
        needle_positions: dict[str, int] = {}
        for ni, nd in enumerate(NEEDLES):
            pos_idx = int(round(ni * (n_chunks - 1) / max(1, len(NEEDLES) - 1)))
            tier_slots[pos_idx] = needle_slots[ni]
            needle_positions[nd["id"]] = pos_idx

        torch.cuda.reset_peak_memory_stats()
        bank = QSA10PagedBank(lm, tier_slots, qsa_layers, window_tokens=128)
        gpu_idx_mb = sum(t.numel() * t.element_size() for t in bank.gpu_k_norm.values()) / (1024 ** 2)
        n_windows = (bank.M + 127) // 128
        pct_native = round(100.0 * bank.M / 1_048_576, 1)

        print(
            f"\n================ SCALE {scale:,} (M={bank.M:,} tok, {pct_native}% of 1M, "
            f"{n_windows:,} windows, idx={gpu_idx_mb:.1f} MB) ================",
            flush=True,
        )

        items_out = []
        total_facts_hit = 0
        total_facts = 0
        exact_needles = 0
        win_hits = 0

        for ni, nd in enumerate(NEEDLES):
            q_suf, q_map, zc_ms = q_cache[nd["id"]]
            sel_wins, _, win_rank_map, scan_ms = bank.scan_windows(
                q_map, top_windows=args.top_windows, pad_neighbors=args.pad_neighbors
            )
            cache, M_sub, _, _, mount_ms = bank.mount_selected_windows(
                header_packed, sel_wins, win_rank_map
            )
            ans, prefill_ms, dec_tps = generate_answer(
                lm, lm_head, tok, cache, M_sub, q_suf, stop_ids, max_new_tokens=80
            )
            del cache
            torch.cuda.empty_cache()

            # Check exact needle window rank & hit
            ci = needle_positions[nd["id"]]
            t0_loc, t1_loc = needle_slots[ni]["needle_tok_span"]
            g0 = bank.chunk_starts[ci] + t0_loc
            g1 = bank.chunk_starts[ci] + t1_loc
            nd_wins = list(range(g0 // 128, (max(g0, g1 - 1) // 128) + 1))
            sel_set = set(sel_wins)
            w_hit = any(w in sel_set for w in nd_wins)
            best_rank = min((win_rank_map[w] for w in nd_wins if w in win_rank_map), default=None)
            if w_hit:
                win_hits += 1

            ans_l = ans.lower()
            hits = sum(1 for f in nd["facts"] if f.lower() in ans_l)
            total_facts_hit += hits
            total_facts += len(nd["facts"])
            if hits == len(nd["facts"]):
                exact_needles += 1

            ttft_ms = zc_ms + scan_ms + mount_ms + prefill_ms
            items_out.append(
                {
                    "id": nd["id"],
                    "depth_pct": round(100.0 * ci / max(1, n_chunks - 1), 1),
                    "facts_hit": hits,
                    "facts_total": len(nd["facts"]),
                    "win_hit": w_hit,
                    "best_win_rank": best_rank,
                    "zc_ms": round(zc_ms, 1),
                    "scan_ms": round(scan_ms, 1),
                    "mount_ms": round(mount_ms, 1),
                    "ttft_ms": round(ttft_ms, 1),
                    "M_sub": M_sub,
                    "decode_tok_s": round(dec_tps, 2),
                    "answer": ans,
                }
            )
            print(
                f"  [{nd['id']:6s} @{items_out[-1]['depth_pct']:5.1f}%] facts={hits}/{len(nd['facts'])} "
                f"| rank=#{best_rank} | scan={scan_ms:.0f}ms ttft={ttft_ms:.0f}ms dec={dec_tps:.1f}t/s",
                flush=True,
            )

        # Evaluate 4 abstention traps
        abs_hits = 0
        abs_out = []
        for trap in ABSTENTION_TRAPS:
            q_suf, q_map, zc_ms = q_cache[trap["id"]]
            sel_wins, _, win_rank_map, scan_ms = bank.scan_windows(
                q_map, top_windows=args.top_windows, pad_neighbors=args.pad_neighbors
            )
            cache, M_sub, _, _, mount_ms = bank.mount_selected_windows(
                header_packed, sel_wins, win_rank_map
            )
            ans, prefill_ms, dec_tps = generate_answer(
                lm, lm_head, tok, cache, M_sub, q_suf, stop_ids, max_new_tokens=64
            )
            del cache
            torch.cuda.empty_cache()
            ok = any(c in ans.lower() for c in abstain_cues)
            if ok:
                abs_hits += 1
            abs_out.append({"id": trap["id"], "abstained": ok, "answer": ans})

        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del bank
        gc.collect()
        torch.cuda.empty_cache()

        results["scales"][str(scale)] = {
            "M_tokens": int(sum(s["n_tok"] for s in tier_slots)),
            "pct_native_1m": pct_native,
            "n_windows": n_windows,
            "gpu_idx_mb": round(gpu_idx_mb, 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "facts_hit": total_facts_hit,
            "facts_total": total_facts,
            "fact_recall": round(total_facts_hit / max(1, total_facts), 4),
            "exact_needles": f"{exact_needles}/{len(NEEDLES)}",
            "window_recall": f"{win_hits}/{len(NEEDLES)}",
            "abstention": f"{abs_hits}/{len(ABSTENTION_TRAPS)}",
            "median_scan_ms": round(sorted(x["scan_ms"] for x in items_out)[len(items_out) // 2], 1),
            "median_ttft_ms": round(sorted(x["ttft_ms"] for x in items_out)[len(items_out) // 2], 1),
            "median_decode_tok_s": round(sorted(x["decode_tok_s"] for x in items_out)[len(items_out) // 2], 2),
            "items": items_out,
            "abstention_items": abs_out,
        }
        print(
            f"  ==> SCALE {scale:,}: facts={total_facts_hit}/{total_facts} ({100*total_facts_hit/total_facts:.1f}%) "
            f"| exact={exact_needles}/{len(NEEDLES)} | win_rec={win_hits}/{len(NEEDLES)} "
            f"| abs={abs_hits}/{len(ABSTENTION_TRAPS)} | peak_vram={peak_vram_gb:.2f}GB",
            flush=True,
        )
        # Save incrementally after each tier
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\n[Done] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
