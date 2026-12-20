#!/usr/bin/env python3
"""benchmarks/eval_sinkstate_rank8_and_rawperp.py — Follow-up SinkState controls
on Qwen4-35B-A3B-FP8 (n=80 routed single-entity queries / 220 facts + 10 traps,
max_new=160, α=6.0):

Directly resolves two remaining mathematical/methodological questions from Table 4:
  1. Un-truncated Rank-8 exact A + B (ZERO rank-4 mode eviction, ZERO norm-matching)
     on both pair-mean S_raw (`pair_raw_cross_both_rank8_a6.0`) and independent
     WikiText-103 S_neutral (`neut_raw_cross_both_rank8_a6.0`), separating true
     Sink-Value (P_V4) antagonism from rank-4 capacity displacement of A.
  2. Un-normalized Rank-4 Pure Complement `(I-P_U4) ΔS (I-P_V4)` on independent
     WikiText-103 S_neutral (`neut_raw_perp_r4_a6.0`, 39.7% raw energy), testing
     whether the complement fires without Frobenius rescaling inflation.

Also logs exact fraction of A = P_U4 ΔS (I-P_V4) energy retained vs evicted when
Rank-4 truncating A + B, plus explicit trap-bleed counts on the 10 abstention traps.

Saves incrementally after every arm to `results/paper_bench/sinkstate_rank8_and_rawperp_n80.json`.
"""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parent.parent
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
from benchmarks.eval_dossiers30_clean_and_sinkstate5way import (
    build_neutral_wikitext_raw_state,
    decompose_sink_blocks,
)
from benchmarks.eval_dossiers_qsa_plus_r4json import (
    bootstrap_ci,
    is_semantic_abstention,
    strict_raw_json_valid,
)
from benchmarks.eval_prior_art_challenges import collect_raw_and_delta
from benchmarks.eval_structured_dossiers import (
    NULL_QUERIES,
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    build_queries,
    score_prediction,
    score_slots_raw,
)
from experiments.memslot_qwen4.probe_deltanet_multitopic_svd import JSON_PAIRS, svd_truncate_delta
from experiments.memslot_qwen4.probe_qsa10_plus_rank4_deltaS import (
    classify_format,
    generate_qsa10_with_delta_s,
)
from experiments.memslot_qwen4.probe_rp_mech_fixes import encode_with_hooks


def micro_bootstrap_ci(hits_totals: list[tuple[int, int]], n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(hits_totals)
    vals = []
    for _ in range(n_boot):
        h = t = 0
        for _ in range(n):
            hi, ti = hits_totals[rng.randrange(n)]
            h += hi
            t += ti
        vals.append(h / max(1, t))
    vals.sort()
    return [round(vals[int(0.025 * n_boot)], 4), round(vals[int(0.975 * n_boot)], 4)]


def measure_rank4_eviction(
    basis_raw: dict[int, torch.Tensor],
    blocks: dict[str, dict[int, torch.Tensor]],
    linear_layers: list[int],
) -> dict[str, float]:
    """Measure exact fraction of A = P_U4 ΔS (I-P_V4) and B = (I-P_U4) ΔS P_V4
    energy surviving inside Rank-4 SVD(A + B)."""
    r4_both, _ = svd_truncate_delta(blocks["cross_both"], rank=4, alpha=1.0)
    a_kept_list, b_kept_list = [], []
    for l in linear_layers:
        rf = basis_raw[l].float().cuda()
        Ur, _, Vhr = torch.linalg.svd(rf, full_matrices=False)
        Uk = Ur[..., :, :4]
        Vk = Vhr[..., :4, :]
        cb4 = r4_both[l].float().cuda()
        a_full = blocks["cross_left_sink"][l].float().cuda()
        b_full = blocks["cross_right_sink"][l].float().cuda()

        # Project Rank-4(A+B) back onto A's and B's mutually orthogonal subspaces
        l_p = Uk @ (Uk.transpose(-2, -1) @ cb4)
        r_p = (cb4 @ Vk.transpose(-2, -1)) @ Vk
        c_p = Uk @ (Uk.transpose(-2, -1) @ cb4 @ Vk.transpose(-2, -1)) @ Vk
        a_in_cb4 = l_p - c_p
        b_in_cb4 = r_p - c_p

        a_e = (a_full ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
        b_e = (b_full ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
        a_kept_list.append(((a_in_cb4 ** 2).sum(dim=(-2, -1)) / a_e).mean().item())
        b_kept_list.append(((b_in_cb4 ** 2).sum(dim=(-2, -1)) / b_e).mean().item())

    return {
        "A_energy_kept_in_rank4_AB": round(sum(a_kept_list) / len(a_kept_list), 4),
        "B_energy_kept_in_rank4_AB": round(sum(b_kept_list) / len(b_kept_list), 4),
    }


def main() -> None:
    t_all = time.time()
    out_dir = ROOT / "results" / "paper_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "sinkstate_rank8_and_rawperp_n80.json"

    dossiers = build_dossiers(n_entities=30, seed=42)
    all_queries = build_queries(dossiers, seed=42)
    bleed_sigs_30 = build_bleed_signatures(dossiers)

    eng = load_qwen4_qsa10()
    tok, lm, lm_head = eng["tok"], eng["lm"], eng["lm_head"]
    qsa_layers, linear_layers = eng["qsa_layers"], eng["linear_layers"]
    stop_ids = set(eng["stop_ids"])
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids

    header_ids, _ = get_qsa10_header_and_query_ids(
        tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    hdr_raw, _ = encode_ids_qsa10(lm, header_ids, qsa_layers)
    header_packed = pack_qsa10_raw(hdr_raw, qsa_layers)
    hdr_len = len(header_ids)

    for d in dossiers:
        d["ids"] = tok(d["text"], add_special_tokens=False).input_ids
    stub_dum_ids = [t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]

    # 1. Encode 30 clean STUB_2DUMMY slots
    t_enc = time.perf_counter()
    s2d_slots = []
    for i, d in enumerate(dossiers):
        p_d, _ = encode_with_hooks(
            lm,
            list(header_ids) + stub_dum_ids + d["ids"] + sep_ids,
            qsa_layers,
            drop_prefix=hdr_len + len(stub_dum_ids),
        )
        s2d_slots.append({"id": f"s2d_{i:02d}", "q4_kv": p_d})
    torch.cuda.empty_cache()
    print(f"[Encode] 30 STUB_2DUMMY slots in {time.perf_counter() - t_enc:.1f}s", flush=True)

    # 2. Exact same L3+L7 hubness-debiased router (ratio=1.75, thresh=3.5, floor=0.25)
    q_suf_map: dict[str, list[int]] = {}
    for q in all_queries:
        _, q_suf_map[q["id"]] = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
        )

    bank = QSA10PagedBank(lm, s2d_slots, qsa_layers, window_tokens=128)
    null_scores = []
    for nq in NULL_QUERIES:
        _, nq_suf = get_qsa10_header_and_query_ids(tok, SYSTEM_PROMPT, [{"role": "user", "content": nq}], reasoning_effort="off")
        qn, _ = bank.capture_zerocontext_q(header_ids, nq_suf)
        null_scores.append(score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75))
    hub_bias = torch.stack(null_scores, dim=0).mean(dim=0)

    queries_80_plus_10 = [q for q in all_queries if len(q["target_idxs"]) == 1 or q["expect_abstain"]]
    routing_175: dict[str, list[int]] = {}
    r1_hits = 0
    for q in queries_80_plus_10:
        qn, _ = bank.capture_zerocontext_q(header_ids, q_suf_map[q["id"]])
        deb_sc = (score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75) - hub_bias).tolist()
        ranked = sorted(range(len(deb_sc)), key=lambda i: deb_sc[i], reverse=True)
        s1, s2 = deb_sc[ranked[0]], deb_sc[ranked[1]]
        r12 = s1 / max(0.25, s2)
        chosen = [] if s1 < 3.5 else ([ranked[0]] if r12 >= 1.75 else sorted(ranked[:2]))
        routing_175[q["id"]] = chosen
        if not q["expect_abstain"] and q["target_idxs"][0] == ranked[0]:
            r1_hits += 1
    del bank
    torch.cuda.empty_cache()
    print(f"[Router] single_r1={r1_hits}/80", flush=True)

    # 3. Collect pair S_raw, ΔS_json, and independent WikiText-103 S_neutral
    raw_pair_json, d_json = collect_raw_and_delta(lm, tok, JSON_PAIRS, linear_layers)
    neutral_raw = build_neutral_wikitext_raw_state(lm, tok, linear_layers, n_passages=10)

    e_pair, blocks_pair = decompose_sink_blocks(raw_pair_json, d_json, linear_layers, seed=42)
    e_neut, blocks_neut = decompose_sink_blocks(neutral_raw, d_json, linear_layers, seed=42)
    evict_pair = measure_rank4_eviction(raw_pair_json, blocks_pair, linear_layers)
    evict_neut = measure_rank4_eviction(neutral_raw, blocks_neut, linear_layers)
    print(f"[Rank-4 Eviction pair   ] {json.dumps(evict_pair)}", flush=True)
    print(f"[Rank-4 Eviction neutral] {json.dumps(evict_neut)}", flush=True)

    r4_a6, _ = svd_truncate_delta(d_json, rank=4, alpha=6.0)

    def make_raw_exact(mat_dict: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        tr, _ = svd_truncate_delta(mat_dict, rank=None, alpha=6.0)
        return tr

    def make_raw_r4(mat_dict: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        tr, _ = svd_truncate_delta(mat_dict, rank=4, alpha=6.0)
        return tr

    def mean_norm_ratio(cand: dict[int, torch.Tensor]) -> float:
        ratios = []
        for l in linear_layers:
            rn = r4_a6[l].float().norm().item()
            cn = cand[l].float().norm().item()
            if rn > 1e-12:
                ratios.append(cn / rn)
        return round(sum(ratios) / len(ratios), 4)

    arms = [
        # Exact un-truncated rank-8 A + B (ZERO rank-4 eviction, ZERO norm-matching)
        ("pair_raw_cross_both_rank8_a6.0", make_raw_exact(blocks_pair["cross_both"])),
        ("neut_raw_cross_both_rank8_a6.0", make_raw_exact(blocks_neut["cross_both"])),
        # Un-normalized Rank-4 Pure Complement on WikiText S_neutral (39.7% raw energy)
        ("neut_raw_perp_r4_a6.0", make_raw_r4(blocks_neut["perp"])),
    ]

    arm_summaries: dict[str, Any] = {}
    for cname, ds in arms:
        t_arm = time.perf_counter()
        fh = ft = bl = trap_bl = vj = sr = ab_sem = 0
        per_q_vj, per_q_f, hits_totals, inj_list = [], [], [], []
        for q in queries_80_plus_10:
            sel = [s2d_slots[i] for i in routing_175[q["id"]]]
            cache, M, _, _ = mount_qsa10_direct(lm, header_packed, sel, qsa_layers)
            ans, meta = generate_qsa10_with_delta_s(
                lm, lm_head, tok, stop_ids, cache, M, q_suf_map[q["id"]], delta_s=ds, max_new=160
            )
            del cache
            fmt = classify_format(ans)
            raw_ok = strict_raw_json_valid(ans)
            inj_list.append(meta["inj_ms"])
            if q["expect_abstain"]:
                sem_ok = is_semantic_abstention(ans) or ('"found": false' in ans.lower())
                ab_sem += int(sem_ok)
                sc_t = score_prediction(q, ans, bleed_sigs_30)
                trap_bl += int(sc_t["bleed"])
            else:
                sc = score_prediction(q, ans, bleed_sigs_30)
                fh += sc["facts_hit"]
                ft += sc["facts_total"]
                bl += int(sc["bleed"])
                vj += int(fmt == "valid_json")
                sr += int(raw_ok)
                per_q_vj.append(1.0 if fmt == "valid_json" else 0.0)
                per_q_f.append(sc["facts_hit"] / max(1, sc["facts_total"]))
                hits_totals.append((sc["facts_hit"], sc["facts_total"]))

        arm_summaries[cname] = {
            "norm_ratio_vs_r4_a6": mean_norm_ratio(ds),
            "valid_json": f"{vj}/80",
            "valid_json_rate": round(vj / 80.0, 4),
            "valid_json_ci95": bootstrap_ci(per_q_vj),
            "strict_raw_json": f"{sr}/80",
            "strict_raw_json_rate": round(sr / 80.0, 4),
            "facts": f"{fh}/{ft}",
            "fact_recall": round(fh / ft, 4),
            "fact_recall_micro_ci95": micro_bootstrap_ci(hits_totals),
            "fact_recall_macro_ci95": bootstrap_ci(per_q_f),
            "bleeds": bl,
            "trap_bleeds": trap_bl,
            "abstention_semantic": f"{ab_sem}/10",
            "median_inj_ms_synced": round(statistics.median(inj_list), 3),
            "arm_wall_s": round(time.perf_counter() - t_arm, 1),
        }
        print(
            f"  [{cname:32s}] norm={arm_summaries[cname]['norm_ratio_vs_r4_a6']:.2f}x "
            f"valid={vj:2d}/80 strict={sr:2d}/80 facts={fh}/{ft} ({100*fh/ft:.1f}%) "
            f"bl={bl} trap_bl={trap_bl} abs={ab_sem}/10 ({arm_summaries[cname]['arm_wall_s']:.0f}s)",
            flush=True,
        )
        payload = {
            "single_r1": f"{r1_hits}/80",
            "subspace_energies": {
                "vs_pair_mean_S_raw": e_pair,
                "vs_wikitext103_S_neutral": e_neut,
            },
            "rank4_AB_eviction": {
                "vs_pair_mean_S_raw": evict_pair,
                "vs_wikitext103_S_neutral": evict_neut,
            },
            "arms": arm_summaries,
            "wall_s": round(time.time() - t_all, 1),
        }
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n[Done] Wrote {out_file} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
