#!/usr/bin/env python3
"""benchmarks/eval_dossiers_qsa_plus_r4json.py — Orthogonal Composition of QSA-10 Memory
(Public 30-Entity Structured Dossiers, STUB2GEN_ADAPTIVE_GATED) + Rank-4 DeltaNet ΔS_json
(1.97 MB FP16, 0 JSON prompt tokens) on n=80 single-entity queries + 10 abstention traps.

Evaluates orthogonal memory + steering composition comparing:
  1. `baseline`         : QSA-10 STUB2GEN_ADAPTIVE_GATED, 0 DeltaNet steering (0 JSON tokens)
  2. `sys_prompt_json`  : Explicit JSON system prompt instruction (upper-bound prompt baseline)
  3. `r4_json_a4.0`     : Rank-4 ΔS_json (1.97 MB FP16, α=4.0, 0 JSON prompt tokens)
  4. `r4_json_a6.0`     : Rank-4 ΔS_json (1.97 MB FP16, α=6.0, 0 JSON prompt tokens)
"""
from __future__ import annotations

import argparse
import json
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
    encode_ids_qsa10,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
    pack_qsa10_raw,
)
from benchmarks.eval_cross_arch_3dossiers_stubs import REALISTIC_DUMMY_DOSSIERS
from benchmarks.eval_structured_dossiers import (
    GENERIC_PLACEHOLDERS,
    NULL_QUERIES,
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    build_queries,
    score_prediction,
    score_slots_raw,
)
from experiments.memslot_qwen4.probe_rp_mech_fixes import encode_with_hooks
from experiments.memslot_qwen4.probe_deltanet_multitopic_svd import (
    JSON_PAIRS,
    avg_delta_states,
    svd_truncate_delta,
)
from experiments.memslot_qwen4.probe_qsa10_plus_rank4_deltaS import (
    classify_format,
    generate_qsa10_with_delta_s,
)

JSON_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + " Always respond ONLY with a valid JSON object containing the requested fields."
)


def bootstrap_ci(vals: list[float], seed: int = 42, n_boot: int = 2000) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(vals)
    means = []
    for _ in range(n_boot):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return [round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)]


def is_semantic_abstention(ans: str) -> bool:
    low = ans.lower()
    cues = [
        "not found", "not present", "not mentioned", "no record", "no information",
        "does not contain", "do not contain", "cannot find", "could not find",
        "no dossier", "not in the provided", "not included", "no personnel",
        "not listed", "unable to find", "no data", "no context", "no dossiers",
    ]
    return any(c in low for c in cues)


def strict_raw_json_valid(ans: str) -> bool:
    s = ans.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return False
    try:
        obj = json.loads(s)
        return isinstance(obj, dict)
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-entities", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratio-thresh", type=float, default=1.8)
    ap.add_argument("--gate-thresh", type=float, default=3.5)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--stub-mode", choices=["generic", "realistic"], default="generic")
    ap.add_argument(
        "--out",
        type=str,
        default="results/paper_bench/dossiers30_qsa10_plus_r4json",
    )
    args = ap.parse_args()

    out_prefix = ROOT / args.out
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    dossiers = build_dossiers(n_entities=args.n_entities, seed=args.seed)
    all_queries = build_queries(dossiers, seed=args.seed)
    # 80 single-entity queries + 10 abstention traps = 90 queries
    queries = [q for q in all_queries if len(q["target_idxs"]) == 1 or q["expect_abstain"]]
    bleed_sigs = build_bleed_signatures(dossiers)
    n_single = sum(1 for q in queries if not q["expect_abstain"])
    n_abs = sum(1 for q in queries if q["expect_abstain"])
    print(f"[Data] {len(dossiers)} dossiers, {n_single} single-entity + {n_abs} abstention = {len(queries)} queries", flush=True)

    eng = load_qwen4_qsa10()
    tok = eng["tok"]
    lm = eng["lm"]
    lm_head = eng["lm_head"]
    qsa_layers = eng["qsa_layers"]
    linear_layers = eng["linear_layers"]
    stop_ids = set(eng["stop_ids"])
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids

    header_ids, _ = get_qsa10_header_and_query_ids(
        tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    hdr_raw, _ = encode_ids_qsa10(lm, header_ids, qsa_layers)
    header_packed = pack_qsa10_raw(hdr_raw, qsa_layers)
    hdr_len = len(header_ids)

    json_header_ids, _ = get_qsa10_header_and_query_ids(
        tok, JSON_SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    jhdr_raw, _ = encode_ids_qsa10(lm, json_header_ids, qsa_layers)
    json_header_packed = pack_qsa10_raw(jhdr_raw, qsa_layers)

    # 1. Build Rank-4 ΔS_json cartridges (~1.96 MB FP16)
    print("\n[DeltaS] Building 5-pair Rank-4 ΔS_json cartridges (α=4.0, α=6.0)...", flush=True)
    d_json_full = avg_delta_states(lm, tok, JSON_PAIRS, linear_layers)
    r4_json_4, m_j4 = svd_truncate_delta(d_json_full, rank=4, alpha=4.0)
    r4_json_6, m_j6 = svd_truncate_delta(d_json_full, rank=4, alpha=6.0)
    print(f"  Rank-4 energy kept: {m_j4['mean_energy_kept']*100:.2f}%", flush=True)
    del d_json_full
    torch.cuda.empty_cache()

    # 2. Encode slots + router bank
    for d in dossiers:
        d["ids"] = tok(d["text"], add_special_tokens=False).input_ids

    t0 = time.perf_counter()
    stub_src = REALISTIC_DUMMY_DOSSIERS if args.stub_mode == "realistic" else GENERIC_PLACEHOLDERS
    stub_ids = [
        t for s in stub_src for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids
    ]
    s2g_slots = []
    for d in dossiers:
        packed, _ = encode_with_hooks(
            lm, list(header_ids) + stub_ids + d["ids"] + sep_ids, qsa_layers, drop_prefix=hdr_len + len(stub_ids)
        )
        s2g_slots.append({"id": f"s2_{d['idx']:02d}", "q4_kv": packed})

    if args.stub_mode == "realistic":
        # Match eval_dossiers30_stub_and_minibatch.py: route directly over STUB_2DUMMY slots
        router_slots = s2g_slots
        print(f"[Encode] STUB_2DUMMY 30 slots in {time.perf_counter() - t0:.1f}s", flush=True)
    else:
        raw_slots = []
        for d in dossiers:
            packed, _ = encode_with_hooks(lm, list(header_ids) + d["ids"] + sep_ids, qsa_layers, drop_prefix=hdr_len)
            raw_slots.append({"id": f"raw_{d['idx']:02d}", "q4_kv": packed})
        router_slots = raw_slots
        print(f"[Encode] RAW + STUB_2GENERIC 30 slots in {time.perf_counter() - t0:.1f}s", flush=True)

    # 3. Hubness-debiased L3+L7 routing
    bank = QSA10PagedBank(lm, router_slots, qsa_layers, window_tokens=128)
    null_scores = []
    for nq in NULL_QUERIES:
        _, q_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": nq}], reasoning_effort="off"
        )
        qn, _ = bank.capture_zerocontext_q(header_ids, q_suf)
        null_scores.append(score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75))
    hub_bias = torch.stack(null_scores, dim=0).mean(dim=0)

    routing_by_q: dict[str, list[int]] = {}
    q_suffix_by_q: dict[str, list[int]] = {}
    q_suffix_json_by_q: dict[str, list[int]] = {}
    r1_hits = 0
    for q in queries:
        _, q_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
        )
        _, q_suf_j = get_qsa10_header_and_query_ids(
            tok, JSON_SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
        )
        q_suffix_by_q[q["id"]] = q_suf
        q_suffix_json_by_q[q["id"]] = q_suf_j

        qn, _ = bank.capture_zerocontext_q(header_ids, q_suf)
        deb_sc = (score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75) - hub_bias).tolist()
        ranked = sorted(range(len(deb_sc)), key=lambda i: deb_sc[i], reverse=True)
        s1, s2 = deb_sc[ranked[0]], deb_sc[ranked[1]]
        r12 = s1 / max(0.25, s2)
        if s1 < args.gate_thresh:
            chosen = []
        elif r12 >= args.ratio_thresh:
            chosen = [ranked[0]]
        else:
            chosen = sorted(ranked[:2])
        routing_by_q[q["id"]] = chosen
        if not q["expect_abstain"] and q["target_idxs"][0] == ranked[0]:
            r1_hits += 1
    print(f"[Router] Single-entity R@1: {r1_hits}/{n_single} ({100*r1_hits/max(1,n_single):.1f}%)", flush=True)
    del bank
    if args.stub_mode != "realistic":
        del router_slots
    torch.cuda.empty_cache()

    conditions = [
        ("baseline", header_packed, q_suffix_by_q, None),
        ("sys_prompt_json", json_header_packed, q_suffix_json_by_q, None),
        ("r4_json_a4.0", header_packed, q_suffix_by_q, r4_json_4),
        ("r4_json_a6.0", header_packed, q_suffix_by_q, r4_json_6),
    ]

    all_records: list[dict[str, Any]] = []
    cond_summaries: dict[str, Any] = {}

    for cname, h_pack, q_suf_map, delta_s in conditions:
        print(f"\n================ {cname} ================", flush=True)
        t_c = time.perf_counter()
        fact_hits = fact_tot = bleeds = 0
        valid_json_n = strict_raw_n = json_like_n = md_table_n = prose_n = 0
        abs_sem_n = abs_no_halluc_json = 0
        per_q_valid_json: list[float] = []
        per_q_facts: list[float] = []
        inj_ms_list: list[float] = []

        for qi, q in enumerate(queries, 1):
            chosen = routing_by_q[q["id"]]
            sel_slots = [s2g_slots[i] for i in chosen]
            cache, M, _, _ = mount_qsa10_direct(lm, h_pack, sel_slots, qsa_layers)
            ans, meta = generate_qsa10_with_delta_s(
                lm, lm_head, tok, stop_ids, cache, M, q_suf_map[q["id"]],
                delta_s=delta_s, max_new=args.max_new_tokens,
            )
            del cache
            torch.cuda.empty_cache()

            fmt = classify_format(ans)
            raw_ok = strict_raw_json_valid(ans)
            inj_ms_list.append(meta["inj_ms"])

            if q["expect_abstain"]:
                sem_ok = is_semantic_abstention(ans)
                abs_sem_n += int(sem_ok)
                if fmt not in ("valid_json", "json_like") or sem_ok:
                    abs_no_halluc_json += 1
                rec = {
                    "condition": cname,
                    "query_id": q["id"],
                    "expect_abstain": True,
                    "format": fmt,
                    "strict_raw_json": raw_ok,
                    "semantic_abstention": sem_ok,
                    "inj_ms": meta["inj_ms"],
                    "prediction": ans,
                }
            else:
                sc = score_prediction(q, ans, bleed_sigs)
                fact_hits += sc["facts_hit"]
                fact_tot += sc["facts_total"]
                bleeds += int(sc["bleed"])
                valid_json_n += int(fmt == "valid_json")
                strict_raw_n += int(raw_ok)
                json_like_n += int(fmt == "json_like")
                md_table_n += int(fmt == "md_table")
                prose_n += int(fmt == "prose")
                per_q_valid_json.append(1.0 if fmt == "valid_json" else 0.0)
                per_q_facts.append(sc["facts_hit"] / max(1, sc["facts_total"]))
                rec = {
                    "condition": cname,
                    "query_id": q["id"],
                    "expect_abstain": False,
                    "facts_hit": sc["facts_hit"],
                    "facts_total": sc["facts_total"],
                    "bleed": sc["bleed"],
                    "format": fmt,
                    "strict_raw_json": raw_ok,
                    "inj_ms": meta["inj_ms"],
                    "prediction": ans,
                }
            all_records.append(rec)
            if qi % 30 == 0 or qi == len(queries):
                print(
                    f"  [{cname}] {qi:2d}/{len(queries)} | facts={fact_hits}/{fact_tot} "
                    f"| valid_json={valid_json_n}/{min(qi, n_single)} | bleeds={bleeds}",
                    flush=True,
                )

        cond_summaries[cname] = {
            "n_single": n_single,
            "facts_hit": fact_hits,
            "facts_total": fact_tot,
            "fact_recall": round(fact_hits / max(1, fact_tot), 4),
            "fact_recall_ci95": bootstrap_ci(per_q_facts),
            "bleeds": bleeds,
            "valid_json": f"{valid_json_n}/{n_single}",
            "valid_json_rate": round(valid_json_n / max(1, n_single), 4),
            "valid_json_ci95": bootstrap_ci(per_q_valid_json),
            "strict_raw_json": f"{strict_raw_n}/{n_single}",
            "strict_raw_json_rate": round(strict_raw_n / max(1, n_single), 4),
            "json_like": json_like_n,
            "md_table": md_table_n,
            "prose": prose_n,
            "abstention_semantic": f"{abs_sem_n}/{n_abs}",
            "median_inj_ms": round(statistics.median(inj_ms_list), 3),
            "wall_s": round(time.perf_counter() - t_c, 1),
        }
        print(f"[Summary {cname}] {json.dumps(cond_summaries[cname])}", flush=True)

    jsonl_path = Path(f"{out_prefix}.jsonl")
    with jsonl_path.open("w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    summary_path = Path(f"{out_prefix}_summary.json")
    summary_payload = {
        "benchmark": "dossiers30_qsa10_plus_r4json_v1",
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "rank4_energy_kept": round(m_j4["mean_energy_kept"], 4),
        "single_r1": f"{r1_hits}/{n_single}",
        "conditions": cond_summaries,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2))
    print(f"\n[Done] Wrote {summary_path} and {jsonl_path}", flush=True)


if __name__ == "__main__":
    main()
