#!/usr/bin/env python3
"""benchmarks/eval_prior_art_challenges.py — Two targeted empirical tests directly engaging 2026 prior art:

1. Direct Subspace & Causal Projection Test vs. SinkState (arXiv:2611.14246):
   - Computes raw S_raw (mean of S_pos, S_neg) and contrastive ΔS = mean(S_pos - S_neg) for JSON and ANTISLOP.
   - Measures principal subspace overlap between ΔS and SinkState's top-r (r=1,4,8) singular subspaces of S_raw,
     plus the Rank-1/Rank-4 energy of the sink-orthogonal residual ΔS_perp = (I - P_U4) ΔS (I - P_V4).
   - Causally evaluates 3-way steering on n=20 public 30-dossier queries (STUB_2DUMMY, α=6.0):
       (a) Standard Rank-4 ΔS_json
       (b) Sink-Orthogonal Rank-4 ΔS_json_perp4 (zero overlap with top-4 left/right sink subspaces, norm-matched)
       (c) Sink-Only ΔS_json_sink4 = P_U4 ΔS_json P_V4 (restricted strictly to top-4 sink subspace, norm-matched)

2. Direct Empirical Test vs. LinearKV (arXiv:2608.11231, "One Cached State Suffices"):
   - On the exact public 3-dossier co-mounted benchmark (n=12 queries / 30 facts, both RAW and STUB_2DUMMY),
     compares:
       (a) Zero-DeltaNet (Ours, S=0)
       (b) LinearKV-First (init 30 DeltaNet rec+conv states from chunk 0's cached end-state)
       (c) LinearKV-Last  (init 30 DeltaNet rec+conv states from chunk 2's cached end-state)
"""
from __future__ import annotations

import json
import os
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
from benchmarks.eval_cross_arch_3dossiers import build_3dossier_queries
from benchmarks.eval_cross_arch_3dossiers_stubs import REALISTIC_DUMMY_DOSSIERS
from benchmarks.eval_dossiers_qsa_plus_r4json import strict_raw_json_valid
from benchmarks.eval_structured_dossiers import (
    NULL_QUERIES,
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    build_queries,
    score_prediction,
    score_slots_raw,
)
from experiments.memslot_qwen4.probe_deltanet_multitopic_svd import (
    ANTISLOP_PAIRS,
    JSON_PAIRS,
    svd_truncate_delta,
)
from experiments.memslot_qwen4.probe_deltanet_postprefill import encode_open_assistant_style
from experiments.memslot_qwen4.probe_qsa10_plus_rank4_deltaS import (
    classify_format,
    generate_qsa10_with_delta_s,
)
from experiments.memslot_qwen4.probe_rp_mech_fixes import encode_with_hooks, snapshot_linear_states


@torch.no_grad()
def collect_raw_and_delta(
    lm, tok, pairs: list[tuple[str, str]], linear_layers: list[int]
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    acc_delta = None
    acc_raw = None
    dtype = None
    for pos_txt, neg_txt in pairs:
        s_pos = encode_open_assistant_style(lm, tok, pos_txt, linear_layers)
        s_neg = encode_open_assistant_style(lm, tok, neg_txt, linear_layers)
        if acc_delta is None:
            dtype = s_pos[linear_layers[0]].dtype
            acc_delta = {l: (s_pos[l] - s_neg[l]).float() for l in linear_layers}
            acc_raw = {l: (s_pos[l] + s_neg[l]).float() for l in linear_layers}
        else:
            for l in linear_layers:
                acc_delta[l] += (s_pos[l] - s_neg[l]).float()
                acc_raw[l] += (s_pos[l] + s_neg[l]).float()
    n = float(len(pairs))
    delta = {l: (acc_delta[l] / n).to(dtype) for l in linear_layers}
    raw = {l: (acc_raw[l] / (2.0 * n)).to(dtype) for l in linear_layers}
    return raw, delta


@torch.no_grad()
def analyze_sink_vs_delta_subspaces(
    raw: dict[int, torch.Tensor],
    delta: dict[int, torch.Tensor],
    linear_layers: list[int],
) -> tuple[dict[str, Any], dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Measure subspace overlap between SinkState raw S_raw and contrastive ΔS,
    and return (metrics, delta_perp4, delta_sink4) for causal steering verification."""
    raw_r1, raw_r4 = [], []
    d_r1, d_r4 = [], []
    ov_joint = {1: [], 4: [], 8: []}
    ov_left = {1: [], 4: [], 8: []}
    ov_right = {1: [], 4: [], 8: []}
    perp4_energy = []
    perp4_r1, perp4_r4 = [], []

    delta_perp4: dict[int, torch.Tensor] = {}
    delta_sink4: dict[int, torch.Tensor] = {}

    for l in linear_layers:
        rf = raw[l].float()    # [1, H, Dk, Dv]
        df = delta[l].float()
        Ur, Sr, Vhr = torch.linalg.svd(rf, full_matrices=False)
        Ud, Sd, Vhd = torch.linalg.svd(df, full_matrices=False)

        r_tot = (Sr ** 2).sum(dim=-1).clamp_min(1e-12)
        d_tot = (Sd ** 2).sum(dim=-1).clamp_min(1e-12)
        raw_r1.append(((Sr[..., :1] ** 2).sum(dim=-1) / r_tot).mean().item())
        raw_r4.append(((Sr[..., :4] ** 2).sum(dim=-1) / r_tot).mean().item())
        d_r1.append(((Sd[..., :1] ** 2).sum(dim=-1) / d_tot).mean().item())
        d_r4.append(((Sd[..., :4] ** 2).sum(dim=-1) / d_tot).mean().item())

        df_norm2 = (df ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
        for r in (1, 4, 8):
            Uk = Ur[..., :, :r]     # [1, H, Dk, r]
            Vk = Vhr[..., :r, :]    # [1, H, r, Dv]
            # Left projection: Uk (Uk^T df)
            l_proj = Uk @ (Uk.transpose(-2, -1) @ df)
            # Right projection: (df Vk^T) Vk
            r_proj = (df @ Vk.transpose(-2, -1)) @ Vk
            # Joint bilinear projection: Uk (Uk^T df Vk^T) Vk
            j_proj = Uk @ (Uk.transpose(-2, -1) @ df @ Vk.transpose(-2, -1)) @ Vk

            ov_left[r].append(((l_proj ** 2).sum(dim=(-2, -1)) / df_norm2).mean().item())
            ov_right[r].append(((r_proj ** 2).sum(dim=(-2, -1)) / df_norm2).mean().item())
            ov_joint[r].append(((j_proj ** 2).sum(dim=(-2, -1)) / df_norm2).mean().item())

            if r == 4:
                # Completely orthogonal to BOTH left and right top-4 sink subspaces
                perp = df - l_proj - r_proj + j_proj
                perp4_energy.append(((perp ** 2).sum(dim=(-2, -1)) / df_norm2).mean().item())
                _, Sp, _ = torch.linalg.svd(perp, full_matrices=False)
                p_tot = (Sp ** 2).sum(dim=-1).clamp_min(1e-12)
                perp4_r1.append(((Sp[..., :1] ** 2).sum(dim=-1) / p_tot).mean().item())
                perp4_r4.append(((Sp[..., :4] ** 2).sum(dim=-1) / p_tot).mean().item())
                delta_perp4[l] = perp.to(delta[l].dtype)
                delta_sink4[l] = j_proj.to(delta[l].dtype)

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4)

    metrics = {
        "raw_S_rank1": _mean(raw_r1),
        "raw_S_rank4": _mean(raw_r4),
        "deltaS_rank1": _mean(d_r1),
        "deltaS_rank4": _mean(d_r4),
        "overlap_joint_r1": _mean(ov_joint[1]),
        "overlap_joint_r4": _mean(ov_joint[4]),
        "overlap_joint_r8": _mean(ov_joint[8]),
        "overlap_left_r4": _mean(ov_left[4]),
        "overlap_right_r4": _mean(ov_right[4]),
        "perp4_surviving_energy": _mean(perp4_energy),
        "perp4_rank1": _mean(perp4_r1),
        "perp4_rank4": _mean(perp4_r4),
    }
    return metrics, delta_perp4, delta_sink4


@torch.no_grad()
def norm_match_like(
    src: dict[int, torch.Tensor], ref: dict[int, torch.Tensor]
) -> dict[int, torch.Tensor]:
    """Match per-layer Frobenius norm of `src` to `ref` for fair steering comparison."""
    out = {}
    for l, t in src.items():
        s_n = t.float().norm().clamp_min(1e-8)
        r_n = ref[l].float().norm()
        out[l] = (t.float() * (r_n / s_n)).to(t.dtype)
    return out


def inject_linear_snapshot(cache, snap: dict[int, dict[str, dict]], linear_layers: list[int]) -> None:
    """LinearKV-style initialization: seed all 30 DeltaNet layers' rec + conv states from 1 cached chunk."""
    for lidx in linear_layers:
        lay = cache.layers[lidx]
        for k, v in snap[lidx]["rec"].items():
            if v is not None:
                lay.recurrent_states[k] = v.detach().clone()
        for k, v in snap[lidx]["conv"].items():
            if v is not None:
                lay.conv_states[k] = v.detach().clone()


def main() -> None:
    out_path = ROOT / "results" / "paper_bench" / "prior_art_challenges_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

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

    # =========================================================================
    # EXPERIMENT 1: SinkState Subspace Overlap & Causal Projection Test
    # =========================================================================
    print("\n================ EXP 1: SinkState Subspace Overlap ================", flush=True)
    raw_json, d_json = collect_raw_and_delta(lm, tok, JSON_PAIRS, linear_layers)
    m_json, d_json_perp4, d_json_sink4 = analyze_sink_vs_delta_subspaces(raw_json, d_json, linear_layers)
    print(f"[SinkState vs ΔS_json]     {json.dumps(m_json)}", flush=True)

    raw_anti, d_anti = collect_raw_and_delta(lm, tok, ANTISLOP_PAIRS, linear_layers)
    m_anti, _, _ = analyze_sink_vs_delta_subspaces(raw_anti, d_anti, linear_layers)
    print(f"[SinkState vs ΔS_antislop] {json.dumps(m_anti)}", flush=True)
    del raw_json, raw_anti, d_anti
    torch.cuda.empty_cache()

    # Build 3 norm-matched Rank-4 cartridges for causal steering test (n=20 single-entity queries)
    r4_std, _ = svd_truncate_delta(d_json, rank=4, alpha=6.0)
    r4_perp4_raw, _ = svd_truncate_delta(d_json_perp4, rank=4, alpha=6.0)
    r4_perp4_nm = norm_match_like(r4_perp4_raw, r4_std)
    r4_sink4_nm = norm_match_like(d_json_sink4, r4_std)
    del d_json, d_json_perp4, d_json_sink4, r4_perp4_raw
    torch.cuda.empty_cache()

    # Encode 30 public dossiers with STUB_2DUMMY (needed for both Exp 1 causal steering & Exp 2!)
    dossiers = build_dossiers(n_entities=30, seed=42)
    for d in dossiers:
        d["ids"] = tok(d["text"], add_special_tokens=False).input_ids
    bleed_sigs_30 = build_bleed_signatures(dossiers)

    stub_ids = [
        t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids
    ]

    # Encode first 3 dossiers WITH linear state snapshots (for Exp 2 LinearKV), and rest normally
    s2_slots = []
    s2_snaps = []
    raw_slots_3 = []
    raw_snaps_3 = []
    for i, d in enumerate(dossiers):
        if i < 3:
            p_s2, c_s2 = encode_with_hooks(
                lm, list(header_ids) + stub_ids + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len + len(stub_ids), use_cache=True,
            )
            s2_snaps.append(snapshot_linear_states(c_s2, qsa_layers, num_layers))
            del c_s2
            s2_slots.append({"id": f"s2_{i:02d}", "q4_kv": p_s2})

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
            s2_slots.append({"id": f"s2_{i:02d}", "q4_kv": p_s2})
    torch.cuda.empty_cache()

    # Causal steering check on n=20 single-entity queries (oracle single slot for speed/clarity)
    all_q30 = build_queries(dossiers, seed=42)
    single_q20 = [q for q in all_q30 if len(q["target_idxs"]) == 1 and not q["expect_abstain"]][:20]
    causal_sink_results: dict[str, Any] = {}
    for cname, ds in [
        ("r4_std_a6.0", r4_std),
        ("r4_perp4_normmatched_a6.0", r4_perp4_nm),
        ("sink4_only_normmatched_a6.0", r4_sink4_nm),
    ]:
        vj = sraw = f_hit = f_tot = 0
        for q in single_q20:
            _, q_suf = get_qsa10_header_and_query_ids(
                tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off"
            )
            sel = [s2_slots[q["target_idxs"][0]]]
            cache, M, _, _ = mount_qsa10_direct(lm, header_packed, sel, qsa_layers)
            ans, _ = generate_qsa10_with_delta_s(
                lm, lm_head, tok, stop_ids, cache, M, q_suf, delta_s=ds, max_new=160
            )
            del cache
            sc = score_prediction(q, ans, bleed_sigs_30)
            f_hit += sc["facts_hit"]
            f_tot += sc["facts_total"]
            vj += int(classify_format(ans) == "valid_json")
            sraw += int(strict_raw_json_valid(ans))
        causal_sink_results[cname] = {
            "n_queries": len(single_q20),
            "valid_json": f"{vj}/{len(single_q20)}",
            "valid_json_rate": round(vj / len(single_q20), 4),
            "strict_raw_json": f"{sraw}/{len(single_q20)}",
            "strict_raw_json_rate": round(sraw / len(single_q20), 4),
            "fact_recall": f"{f_hit}/{f_tot}",
            "fact_recall_rate": round(f_hit / max(1, f_tot), 4),
        }
        print(f"[Causal Steering {cname}] {json.dumps(causal_sink_results[cname])}", flush=True)
    del r4_std, r4_perp4_nm, r4_sink4_nm
    torch.cuda.empty_cache()

    # =========================================================================
    # EXPERIMENT 2: LinearKV (1-Cached-State) vs Zero-DeltaNet (S=0) on 3 Dossiers
    # =========================================================================
    print("\n================ EXP 2: LinearKV (1-State) vs Zero-DeltaNet ================", flush=True)
    dossiers_3 = dossiers[:3]
    q3 = build_3dossier_queries(dossiers_3)
    bleed_sigs_3 = build_bleed_signatures(dossiers_3)
    linearkv_results: dict[str, Any] = {}

    for enc_name, slots_3, snaps_3 in [
        ("INDEP_RAW", raw_slots_3, raw_snaps_3),
        ("STUB_2DUMMY", s2_slots[:3], s2_snaps),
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
                    inject_linear_snapshot(cache, snap, linear_layers)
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
        "exp1_sinkstate_subspace": {
            "json": m_json,
            "antislop": m_anti,
            "causal_steering_n20": causal_sink_results,
        },
        "exp2_linearkv_3dossiers": linearkv_results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[Done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
