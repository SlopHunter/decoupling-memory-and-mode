#!/usr/bin/env python3
"""benchmarks/eval_prior_art_challenges_part2.py —
1. Completes the 4-way SinkState causal decomposition by testing the cross-subspace coupling
   ΔS_cross4 = P_U4 ΔS (I - P_V4) + (I - P_U4) ΔS P_V4 (norm-matched, Rank-4, α=6.0) on n=20 queries.
2. Re-runs Exp 2 (LinearKV 1-cached-state vs Zero-DeltaNet) using cache.update_recurrent_state /
   cache.update_conv_state (with explicit assertion that get_recurrent_state is non-None before prefill).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch

from apps.qwen4_qsa10_engine import (
    encode_ids_qsa10,
    get_qsa10_header_and_query_ids,
    load_qwen4_qsa10,
    mount_qsa10_direct,
    pack_qsa10_raw,
)
from benchmarks.eval_cross_arch_3dossiers import build_3dossier_queries
from benchmarks.eval_cross_arch_3dossiers_stubs import REALISTIC_DUMMY_DOSSIERS
from benchmarks.eval_dossiers_qsa_plus_r4json import strict_raw_json_valid
from benchmarks.eval_prior_art_challenges import collect_raw_and_delta, norm_match_like
from benchmarks.eval_structured_dossiers import (
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    build_queries,
    score_prediction,
)
from experiments.memslot_qwen4.probe_deltanet_multitopic_svd import JSON_PAIRS, svd_truncate_delta
from experiments.memslot_qwen4.probe_qsa10_plus_rank4_deltaS import (
    classify_format,
    generate_qsa10_with_delta_s,
)
from experiments.memslot_qwen4.probe_rp_mech_fixes import encode_with_hooks, snapshot_linear_states


def inject_linear_snapshot_verified(cache, snap: dict[int, dict[str, dict]], linear_layers: list[int]) -> None:
    """Properly seed all 30 DeltaNet layers via DynamicCache.update_recurrent_state/update_conv_state."""
    for lidx in linear_layers:
        for k, v in snap[lidx]["rec"].items():
            if v is not None:
                cache.update_recurrent_state(v.detach().clone(), lidx, state_idx=k)
        for k, v in snap[lidx]["conv"].items():
            if v is not None:
                cache.update_conv_state(v.detach().clone(), lidx, state_idx=k)
    # Hard verification that DynamicCache now reports has_previous_state=True
    s0 = cache.get_recurrent_state(linear_layers[0], state_idx=0)
    assert s0 is not None and s0.abs().sum().item() > 0.0, "LinearKV state injection failed!"


@torch.no_grad()
def build_cross4_delta(raw: dict[int, torch.Tensor], delta: dict[int, torch.Tensor], linear_layers: list[int]):
    cross4 = {}
    cross_e_list = []
    for l in linear_layers:
        rf = raw[l].float()
        df = delta[l].float()
        Ur, _, Vhr = torch.linalg.svd(rf, full_matrices=False)
        Uk = Ur[..., :, :4]
        Vk = Vhr[..., :4, :]
        l_proj = Uk @ (Uk.transpose(-2, -1) @ df)
        r_proj = (df @ Vk.transpose(-2, -1)) @ Vk
        j_proj = Uk @ (Uk.transpose(-2, -1) @ df @ Vk.transpose(-2, -1)) @ Vk
        # Cross-subspace coupling: P_U4 ΔS (I - P_V4) + (I - P_U4) ΔS P_V4 = l_proj + r_proj - 2*j_proj
        c4 = l_proj + r_proj - 2.0 * j_proj
        df_norm2 = (df ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
        cross_e_list.append(((c4 ** 2).sum(dim=(-2, -1)) / df_norm2).mean().item())
        cross4[l] = c4.to(delta[l].dtype)
    return cross4, round(sum(cross_e_list) / len(cross_e_list), 4)


def main() -> None:
    out_path = ROOT / "results" / "paper_bench" / "prior_art_challenges_part2.json"
    eng = load_qwen4_qsa10()
    tok = eng["tok"]
    lm = eng["lm"]
    lm_head = eng["lm_head"]
    qsa_layers = eng["qsa_layers"]
    linear_layers = eng["linear_layers"]
    num_layers = lm.config.num_hidden_layers
    stop_ids = set(eng["stop_ids"])
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids

    header_ids, _ = get_qsa10_header_and_query_ids(
        tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    hdr_raw, _ = encode_ids_qsa10(lm, header_ids, qsa_layers)
    header_packed = pack_qsa10_raw(hdr_raw, qsa_layers)
    hdr_len = len(header_ids)

    # 1. Cross-subspace causal arm for Exp 1
    print("\n================ EXP 1B: Cross-Subspace Coupling Arm ================", flush=True)
    raw_json, d_json = collect_raw_and_delta(lm, tok, JSON_PAIRS, linear_layers)
    d_cross4, cross4_energy = build_cross4_delta(raw_json, d_json, linear_layers)
    r4_std, _ = svd_truncate_delta(d_json, rank=4, alpha=6.0)
    r4_cross4_raw, _ = svd_truncate_delta(d_cross4, rank=4, alpha=6.0)
    r4_cross4_nm = norm_match_like(r4_cross4_raw, r4_std)
    del raw_json, d_json, d_cross4, r4_std, r4_cross4_raw
    torch.cuda.empty_cache()

    dossiers = build_dossiers(n_entities=30, seed=42)
    for d in dossiers:
        d["ids"] = tok(d["text"], add_special_tokens=False).input_ids
    bleed_sigs_30 = build_bleed_signatures(dossiers)
    stub_ids = [
        t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids
    ]

    # Encode slots needed for single_q20 + first 3 dossiers with snapshots
    all_q30 = build_queries(dossiers, seed=42)
    single_q20 = [q for q in all_q30 if len(q["target_idxs"]) == 1 and not q["expect_abstain"]][:20]
    needed_idxs = sorted(set([0, 1, 2] + [q["target_idxs"][0] for q in single_q20]))

    s2_slots: dict[int, dict] = {}
    s2_snaps: dict[int, dict] = {}
    raw_slots_3 = []
    raw_snaps_3 = []
    for i in needed_idxs:
        d = dossiers[i]
        if i < 3:
            p_s2, c_s2 = encode_with_hooks(
                lm, list(header_ids) + stub_ids + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len + len(stub_ids), use_cache=True,
            )
            s2_snaps[i] = snapshot_linear_states(c_s2, qsa_layers, num_layers)
            del c_s2
            s2_slots[i] = {"id": f"s2_{i:02d}", "q4_kv": p_s2}

            p_raw, c_raw = encode_with_hooks(
                lm, list(header_ids) + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len, use_cache=True,
            )
            raw_snaps_3.append(snapshot_linear_states(c_raw, qsa_layers, num_layers))
            del c_raw
            raw_slots_3.append({"id": f"raw_{i:02d}", "q4_kv": p_raw})
        else:
            p_s2, _ = encode_with_hooks(
                lm, list(header_ids) + stub_ids + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len + len(stub_ids),
            )
            s2_slots[i] = {"id": f"s2_{i:02d}", "q4_kv": p_s2}
    torch.cuda.empty_cache()

    vj = sraw = f_hit = f_tot = 0
    for q in single_q20:
        _, q_suf = get_qsa10_header_and_query_ids(
            tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
        )
        cache, M, _, _ = mount_qsa10_direct(lm, header_packed, [s2_slots[q["target_idxs"][0]]], qsa_layers)
        ans, _ = generate_qsa10_with_delta_s(
            lm, lm_head, tok, stop_ids, cache, M, q_suf, delta_s=r4_cross4_nm, max_new=160
        )
        del cache
        sc = score_prediction(q, ans, bleed_sigs_30)
        f_hit += sc["facts_hit"]
        f_tot += sc["facts_total"]
        vj += int(classify_format(ans) == "valid_json")
        sraw += int(strict_raw_json_valid(ans))
    cross4_res = {
        "cross4_energy_fraction": cross4_energy,
        "n_queries": len(single_q20),
        "valid_json": f"{vj}/{len(single_q20)}",
        "valid_json_rate": round(vj / len(single_q20), 4),
        "strict_raw_json": f"{sraw}/{len(single_q20)}",
        "strict_raw_json_rate": round(sraw / len(single_q20), 4),
        "fact_recall": f"{f_hit}/{f_tot}",
        "fact_recall_rate": round(f_hit / max(1, f_tot), 4),
    }
    print(f"[Causal Steering r4_cross4_normmatched_a6.0] {json.dumps(cross4_res)}", flush=True)
    del r4_cross4_nm
    torch.cuda.empty_cache()

    # 2. Verified Exp 2: LinearKV (1-Cached-State) vs Zero-DeltaNet on 3 Dossiers
    print("\n================ EXP 2 (VERIFIED): LinearKV (1-State) vs Zero-DeltaNet ================", flush=True)
    dossiers_3 = dossiers[:3]
    q3 = build_3dossier_queries(dossiers_3)
    bleed_sigs_3 = build_bleed_signatures(dossiers_3)
    linearkv_results: dict[str, Any] = {}

    for enc_name, slots_3, snaps_3 in [
        ("INDEP_RAW", raw_slots_3, raw_snaps_3),
        ("STUB_2DUMMY", [s2_slots[0], s2_slots[1], s2_slots[2]], [s2_snaps[0], s2_snaps[1], s2_snaps[2]]),
    ]:
        for init_name, snap in [
            ("zero_S (Ours)", None),
            ("LinearKV_first (chunk0 S)", snaps_3[0]),
            ("LinearKV_last (chunk2 S)", snaps_3[2]),
        ]:
            key = f"{enc_name}__{init_name}"
            f_hit = f_tot = exact_n = bleeds_n = 0
            bleed_by_target = {0: 0, 1: 0, 2: 0}
            for q in q3:
                _, q_suf = get_qsa10_header_and_query_ids(
                    tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
                )
                cache, M, _, _ = mount_qsa10_direct(lm, header_packed, slots_3, qsa_layers)
                if snap is not None:
                    inject_linear_snapshot_verified(cache, snap, linear_layers)
                ans, _ = generate_qsa10_with_delta_s(
                    lm, lm_head, tok, stop_ids, cache, M, q_suf, delta_s=None, max_new=96
                )
                del cache
                sc = score_prediction(q, ans, bleed_sigs_3)
                f_hit += sc["facts_hit"]
                f_tot += sc["facts_total"]
                exact_n += int(sc["facts_hit"] == sc["facts_total"] and not sc["bleed"])
                bleeds_n += int(sc["bleed"])
                if sc["bleed"]:
                    bleed_by_target[q["target_idxs"][0]] += 1
            linearkv_results[key] = {
                "facts": f"{f_hit}/{f_tot}",
                "fact_recall": round(f_hit / max(1, f_tot), 4),
                "exact": f"{exact_n}/{len(q3)}",
                "bleeds": bleeds_n,
                "bleeds_by_query_target_idx": bleed_by_target,
            }
            print(f"[LinearKV {key}] {json.dumps(linearkv_results[key])}", flush=True)

    payload = {
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "exp1b_cross4_causal": cross4_res,
        "exp2_linearkv_3dossiers_verified": linearkv_results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[Done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
