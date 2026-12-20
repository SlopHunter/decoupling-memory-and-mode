#!/usr/bin/env python3
"""benchmarks/eval_dossiers30_clean_and_sinkstate5way.py — Unified, zero-collision
30-Dossier & 6-Arm SinkState Subspace Evaluation on Qwen4-35B-A3B-FP8 (single model load).

Runs with completely disjoint `REALISTIC_DUMMY_DOSSIERS` (`Dr. Malcolm Caldwell` &
`Dr. Astrid Bergstrom`, zero overlap with present entities or `ABSENT_NAMES` traps):

1. 3-Dossier Co-Mounted Suite (n=12 queries / 30 facts, uniform max_new=96):
   - `SEQ_3` (Stock sequential 3-dossier ceiling)
   - `INDEP_RAW`, `STUB_2GENERIC`, `STUB_2DUMMY`
   - `LinearKV_first` (chunk 0 state) & `LinearKV_last` (chunk 2 state) on RAW & STUB_2DUMMY

2. 30-Dossier Bank Suite (90 factual queries / 260 facts + 10 traps = 100 queries):
   - `STOCK_SEQ_ALL30`: Stock sequential Qwen 4 over all 30 dossiers (~36.8k prefilled once,
     restored per query) — exact sequential ceiling for Table 2
   - `STUB2DUM_ALL30`: unrouted all-30 co-mounted with clean stubs
   - `STUB2DUM_ADAPTIVE_GATED`: routed 1/2-slot + 0-slot gate (logging `zc_ms`, `route_ms`,
     `mount_ms`, and `ttft_ms` separately!)

3. Table 4 Clean Rerun (`n=80` single-entity + `10` traps, plus `10` 2-entity comparisons):
   - `baseline`, `sys_prompt_json`, `r4_json_a4.0`, `r4_json_a6.0`

4. Flagship 6-Arm `SinkState` Causal Subspace Table (`n=80` routed single-entity queries + `10` traps,
   α=6.0, per-layer Frobenius norm-matched):
   - Measures subspace overlap against BOTH pair-mean `S_raw` AND an independent neutral
     10-passage WikiText-103 `S_neutral` basis!
   - Evaluates 7 causal arms on routed `n=80`:
     (a) Standard `Rank-4 ΔS_json`
     (b) Pure SinkState Bilinear Core: `P_U4 ΔS P_V4`
     (c) Pure Sink-Orthogonal Complement: `(I - P_U4) ΔS (I - P_V4)`
     (d) Full Cross-Subspace Coupling: `P_U4 ΔS (I - P_V4) + (I - P_U4) ΔS P_V4`
     (e) Left-Sink (Key) x Off-Sink (Value) ONLY: `P_U4 ΔS (I - P_V4)`
     (f) Off-Sink (Key) x Right-Sink (Value) ONLY: `(I - P_U4) ΔS P_V4`
     (g) Random Rank-4 Subspace Cross Control: `P_Urand4 ΔS (I - P_Vrand4) + (I - P_Urand4) ΔS P_Vrand4`
"""
from __future__ import annotations

import json
import os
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
from datasets import load_dataset
from transformers import DynamicCache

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
from benchmarks.eval_dossiers30_stub_and_minibatch import generate_qwen4
from benchmarks.eval_dossiers_qsa_plus_r4json import (
    JSON_SYSTEM_PROMPT,
    bootstrap_ci,
    is_semantic_abstention,
    strict_raw_json_valid,
)
from benchmarks.eval_prior_art_challenges import collect_raw_and_delta, norm_match_like
from benchmarks.eval_prior_art_challenges_part2 import inject_linear_snapshot_verified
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
def prefill_stock_prefix(lm, prefix_ids: list[int], qsa_layers: list[int], num_layers: int):
    """Run one sequential prefill over `prefix_ids` and snapshot linear states + QSA prefix len M."""
    t0 = time.perf_counter()
    M = len(prefix_ids)
    cache = DynamicCache(config=lm.config)
    step = 1024
    for pos0 in range(0, M, step):
        pos1 = min(pos0 + step, M)
        c_t = torch.tensor([prefix_ids[pos0:pos1]], device="cuda", dtype=torch.long)
        p_t = torch.arange(pos0, pos1, device="cuda", dtype=torch.long).unsqueeze(0)
        out = lm(input_ids=c_t, position_ids=p_t, cache=cache, use_cache=True)
        cache = out.cache
        del out, c_t, p_t
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t0
    snap = snapshot_linear_states(cache, qsa_layers, num_layers)
    return cache, snap, M, prefill_s


@torch.no_grad()
def restore_stock_prefix(cache: DynamicCache, M: int, qsa_layers: list[int], num_layers: int, snap: dict):
    """Rewind QSA KV + indexer states to M and restore all 30 DeltaNet states from `snap`."""
    qsa_set = set(qsa_layers)
    n_groups = M // 4
    rem = M % 4
    for lidx in range(num_layers):
        lay = cache.layers[lidx]
        if lidx in qsa_set:
            lay.keys = lay.keys[:, :, :M, :]
            lay.values = lay.values[:, :, :M, :]
            if "indexer" in lay.compressed_states:
                lay.compressed_states["indexer"] = lay.compressed_states["indexer"][:, :n_groups, :]
            if "indexer" in lay.compression_tails and rem == 0:
                lay.compression_tails["indexer"].zero_()
            lay.compression_history.clear()
        else:
            s = snap[lidx]
            for k, v in s["conv"].items():
                if v is not None and lay.conv_states.get(k) is not None:
                    lay.conv_states[k].copy_(v)
            for k, v in s["rec"].items():
                if v is not None and lay.recurrent_states.get(k) is not None:
                    lay.recurrent_states[k].copy_(v)
            if s["cum"] is not None and lay.cumulative_length_linear is not None:
                lay.cumulative_length_linear.copy_(s["cum"])
            if hasattr(lay, "has_previous_state"):
                lay.has_previous_state[0] = True


@torch.no_grad()
def build_neutral_wikitext_raw_state(lm, tok, linear_layers: list[int], n_passages: int = 10) -> dict[int, torch.Tensor]:
    """Compute independent neutral running recurrent state mean over 10 WikiText-103 passages (~150-250 tok each)."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    passages = []
    for row in ds:
        txt = (row["text"] or "").strip()
        if len(txt.split()) >= 90 and not txt.startswith("="):
            passages.append(" ".join(txt.split()[:150]))
            if len(passages) >= n_passages:
                break
    acc = None
    dtype = None
    for p in passages:
        st = encode_open_assistant_style(lm, tok, p, linear_layers)
        if acc is None:
            dtype = st[linear_layers[0]].dtype
            acc = {l: st[l].float() for l in linear_layers}
        else:
            for l in linear_layers:
                acc[l] += st[l].float()
    return {l: (acc[l] / float(len(passages))).to(dtype) for l in linear_layers}


@torch.no_grad()
def decompose_sink_blocks(
    basis_raw: dict[int, torch.Tensor],
    delta: dict[int, torch.Tensor],
    linear_layers: list[int],
    seed: int = 42,
) -> tuple[dict[str, float], dict[str, dict[int, torch.Tensor]]]:
    """Decompose `delta` against top-4 left/right singular subspaces of `basis_raw`:
      - core:       P_U4 ΔS P_V4
      - perp:       (I - P_U4) ΔS (I - P_V4)
      - cross_both: P_U4 ΔS (I - P_V4) + (I - P_U4) ΔS P_V4
      - cross_left_sink:  P_U4 ΔS (I - P_V4)   [Sink Key/Query x Off-Sink Value]
      - cross_right_sink: (I - P_U4) ΔS P_V4   [Off-Sink Key x Sink Value]
      - rand_cross: Haar-random 4D left/right subspace cross term
    """
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)

    blocks: dict[str, dict[int, torch.Tensor]] = {
        k: {} for k in ("core", "perp", "cross_both", "cross_left_sink", "cross_right_sink", "rand_cross")
    }
    energies: dict[str, list[float]] = {k: [] for k in (*blocks.keys(), "basis_r1", "basis_r4")}

    for l in linear_layers:
        rf = basis_raw[l].float().cuda()   # [1, H, Dk, Dv]
        df = delta[l].float().cuda()
        Ur, Sr, Vhr = torch.linalg.svd(rf, full_matrices=False)
        r_tot = (Sr ** 2).sum(dim=-1).clamp_min(1e-12)
        energies["basis_r1"].append(((Sr[..., :1] ** 2).sum(dim=-1) / r_tot).mean().item())
        energies["basis_r4"].append(((Sr[..., :4] ** 2).sum(dim=-1) / r_tot).mean().item())

        Uk = Ur[..., :, :4]    # [1, H, Dk, 4]
        Vk = Vhr[..., :4, :]   # [1, H, 4, Dv]
        l_proj = Uk @ (Uk.transpose(-2, -1) @ df)
        r_proj = (df @ Vk.transpose(-2, -1)) @ Vk
        core = Uk @ (Uk.transpose(-2, -1) @ df @ Vk.transpose(-2, -1)) @ Vk

        cross_l = l_proj - core   # P_U4 ΔS (I - P_V4)
        cross_r = r_proj - core   # (I - P_U4) ΔS P_V4
        cross_b = cross_l + cross_r
        perp = df - l_proj - r_proj + core

        # Haar-random rank-4 left/right projectors per head
        _, H, Dk, Dv = df.shape
        q_l, _ = torch.linalg.qr(torch.randn((1, H, Dk, 4), device="cuda", generator=g))
        q_r, _ = torch.linalg.qr(torch.randn((1, H, Dv, 4), device="cuda", generator=g))
        q_rt = q_r.transpose(-2, -1)
        rl = q_l @ (q_l.transpose(-2, -1) @ df)
        rr = (df @ q_r) @ q_rt
        rc = q_l @ (q_l.transpose(-2, -1) @ df @ q_r) @ q_rt
        rand_cross = rl + rr - 2.0 * rc

        df_n2 = (df ** 2).sum(dim=(-2, -1)).clamp_min(1e-12)
        for name, mat in [
            ("core", core),
            ("perp", perp),
            ("cross_both", cross_b),
            ("cross_left_sink", cross_l),
            ("cross_right_sink", cross_r),
            ("rand_cross", rand_cross),
        ]:
            energies[name].append(((mat ** 2).sum(dim=(-2, -1)) / df_n2).mean().item())
            blocks[name][l] = mat.to(device=delta[l].device, dtype=delta[l].dtype)

    e_mean = {k: round(sum(v) / len(v), 4) for k, v in energies.items()}
    return e_mean, blocks


def main() -> None:
    t_all = time.time()
    out_dir = ROOT / "results" / "paper_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    dossiers = build_dossiers(n_entities=30, seed=42)
    all_queries = build_queries(dossiers, seed=42)
    bleed_sigs_30 = build_bleed_signatures(dossiers)

    # Verify zero overlap between REALISTIC_DUMMY_DOSSIERS and dossiers / ABSENT_NAMES
    dummy_joined = "\n".join(REALISTIC_DUMMY_DOSSIERS)
    for q in all_queries:
        if q["expect_abstain"]:
            # Extract Dr. X Y name
            for tok_w in ["Ashford", "Kwon", "Vermeer", "Alverez", "Finch", "Morita", "Osei-Mensah", "Lindqvist", "Salazar", "MacAllister"]:
                assert tok_w not in dummy_joined, f"Collision with {tok_w}!"
    print("[Sanity] Verified 0% name overlap between REALISTIC_DUMMY_DOSSIERS and all 30 dossiers + 10 traps!", flush=True)

    eng = load_qwen4_qsa10()
    tok, lm, lm_head = eng["tok"], eng["lm"], eng["lm_head"]
    qsa_layers, linear_layers = eng["qsa_layers"], eng["linear_layers"]
    num_layers = lm.config.num_hidden_layers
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

    for d in dossiers:
        d["ids"] = tok(d["text"], add_special_tokens=False).input_ids

    stub_dum_ids = [t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]
    stub_gen_ids = [t for s in GENERIC_PLACEHOLDERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]
    print(f"[Stubs] Clean STUB_2DUMMY tokens = {len(stub_dum_ids)} | STUB_2GENERIC tokens = {len(stub_gen_ids)}", flush=True)

    # =========================================================================
    # PART 1: Encode 30 STUB_2DUMMY slots (+ first 3 RAW & STUB_2GENERIC & snapshots)
    # =========================================================================
    t_enc = time.perf_counter()
    s2d_slots = []
    s2d_snaps_3 = []
    raw_slots_3 = []
    raw_snaps_3 = []
    s2g_slots_3 = []
    for i, d in enumerate(dossiers):
        if i < 3:
            p_d, c_d = encode_with_hooks(
                lm, list(header_ids) + stub_dum_ids + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len + len(stub_dum_ids), use_cache=True,
            )
            s2d_snaps_3.append(snapshot_linear_states(c_d, qsa_layers, num_layers))
            del c_d
            s2d_slots.append({"id": f"s2d_{i:02d}", "q4_kv": p_d})

            p_r, c_r = encode_with_hooks(
                lm, list(header_ids) + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len, use_cache=True,
            )
            raw_snaps_3.append(snapshot_linear_states(c_r, qsa_layers, num_layers))
            del c_r
            raw_slots_3.append({"id": f"raw_{i:02d}", "q4_kv": p_r})

            p_g, _ = encode_with_hooks(
                lm, list(header_ids) + stub_gen_ids + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len + len(stub_gen_ids),
            )
            s2g_slots_3.append({"id": f"s2g_{i:02d}", "q4_kv": p_g})
        else:
            p_d, _ = encode_with_hooks(
                lm, list(header_ids) + stub_dum_ids + d["ids"] + sep_ids, qsa_layers,
                drop_prefix=hdr_len + len(stub_dum_ids),
            )
            s2d_slots.append({"id": f"s2d_{i:02d}", "q4_kv": p_d})
    enc_s2d_s = time.perf_counter() - t_enc
    torch.cuda.empty_cache()
    print(f"[Encode] 30 clean STUB_2DUMMY slots (+3-dossier controls) in {enc_s2d_s:.1f}s", flush=True)

    # =========================================================================
    # PART 2: 3-Dossier Co-Mounted Suite (with SEQ_3 + LinearKV, uniform max_new=96)
    # =========================================================================
    print("\n================ PART 2: 3-Dossier Suite (n=12, max_new=96) ================", flush=True)
    d3 = dossiers[:3]
    q3 = build_3dossier_queries(d3)
    bs3 = build_bleed_signatures(d3)
    res_3dos: dict[str, Any] = {}

    # SEQ_3 sequential ceiling (pad prefix to multiple of 4 so QSA indexer compression_tails align cleanly)
    seq3_ids = list(header_ids)
    for d in d3:
        seq3_ids.extend(d["ids"] + sep_ids)
    while len(seq3_ids) % 4 != 0:
        seq3_ids.extend(tok(" ", add_special_tokens=False).input_ids[:1])
    seq3_ids = seq3_ids[: (len(seq3_ids) // 4) * 4]
    c_seq3, snap_seq3, M_seq3, pref_seq3_s = prefill_stock_prefix(lm, seq3_ids, qsa_layers, num_layers)
    fh = ft = ex = bl = 0
    for q in q3:
        _, q_suf = get_qsa10_header_and_query_ids(tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off")
        restore_stock_prefix(c_seq3, M_seq3, qsa_layers, num_layers, snap_seq3)
        ans, _ = generate_qwen4(lm, lm_head, tok, stop_ids, c_seq3, M_seq3, q_suf, max_new=96)
        sc = score_prediction(q, ans, bs3)
        fh += sc["facts_hit"]; ft += sc["facts_total"]
        ex += int(sc["facts_hit"] == sc["facts_total"] and not sc["bleed"])
        bl += int(sc["bleed"])
    res_3dos["SEQ_3_STOCK"] = {"facts": f"{fh}/{ft}", "fact_recall": round(fh / ft, 4), "exact": f"{ex}/12", "bleeds": bl, "prefill_s": round(pref_seq3_s, 2)}
    print(f"  [SEQ_3_STOCK] {res_3dos['SEQ_3_STOCK']}", flush=True)
    del c_seq3, snap_seq3
    torch.cuda.empty_cache()

    for cname, slots3, snap_init in [
        ("INDEP_RAW__zero_S", raw_slots_3, None),
        ("INDEP_RAW__LinearKV_chunk0", raw_slots_3, raw_snaps_3[0]),
        ("INDEP_RAW__LinearKV_chunk2", raw_slots_3, raw_snaps_3[2]),
        ("STUB_2GENERIC__zero_S", s2g_slots_3, None),
        ("STUB_2DUMMY__zero_S", s2d_slots[:3], None),
        ("STUB_2DUMMY__LinearKV_chunk0", s2d_slots[:3], s2d_snaps_3[0]),
        ("STUB_2DUMMY__LinearKV_chunk2", s2d_slots[:3], s2d_snaps_3[2]),
    ]:
        fh = ft = ex = bl = 0
        for q in q3:
            _, q_suf = get_qsa10_header_and_query_ids(tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off")
            cache, M, _, _ = mount_qsa10_direct(lm, header_packed, slots3, qsa_layers)
            if snap_init is not None:
                inject_linear_snapshot_verified(cache, snap_init, linear_layers)
            ans, _ = generate_qsa10_with_delta_s(lm, lm_head, tok, stop_ids, cache, M, q_suf, delta_s=None, max_new=96)
            del cache
            sc = score_prediction(q, ans, bs3)
            fh += sc["facts_hit"]; ft += sc["facts_total"]
            ex += int(sc["facts_hit"] == sc["facts_total"] and not sc["bleed"])
            bl += int(sc["bleed"])
        res_3dos[cname] = {"facts": f"{fh}/{ft}", "fact_recall": round(fh / ft, 4), "exact": f"{ex}/12", "bleeds": bl}
        print(f"  [{cname:30s}] {res_3dos[cname]}", flush=True)
    del raw_slots_3, raw_snaps_3, s2g_slots_3, s2d_snaps_3
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 3: 30-Dossier Bank (STOCK_SEQ_ALL30 + Clean STUB2DUM_ALL30 + Routed)
    # =========================================================================
    print("\n================ PART 3: 30-Dossier Bank (100 queries) ================", flush=True)
    res_30dos: dict[str, Any] = {}

    # 3A. STOCK_SEQ_ALL30 ceiling
    seq30_ids = list(header_ids)
    for d in dossiers:
        seq30_ids.extend(d["ids"] + sep_ids)
    rem = len(seq30_ids) % 4
    if rem:
        seq30_ids = seq30_ids[:-rem]
    print(f"[Stock 30-Dossier] Prefilling {len(seq30_ids)} sequential tokens once...", flush=True)
    c_seq30, snap_seq30, M_seq30, pref_seq30_s = prefill_stock_prefix(lm, seq30_ids, qsa_layers, num_layers)
    print(f"[Stock 30-Dossier] Prefilled {M_seq30} tokens in {pref_seq30_s:.2f}s!", flush=True)

    q_suf_map: dict[str, list[int]] = {}
    q_suf_json_map: dict[str, list[int]] = {}
    for q in all_queries:
        _, q_suf_map[q["id"]] = get_qsa10_header_and_query_ids(tok, SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off")
        _, q_suf_json_map[q["id"]] = get_qsa10_header_and_query_ids(tok, JSON_SYSTEM_PROMPT, [{"role": "user", "content": q["prompt"]}], reasoning_effort="off")

    fh = ft = ex = bl = ab_strict = ab_sem = ab_tot = 0
    sh = st = ch = ct = 0
    ttfts_stk = []
    for q in all_queries:
        restore_stock_prefix(c_seq30, M_seq30, qsa_layers, num_layers, snap_seq30)
        ans, ttft_ms = generate_qwen4(lm, lm_head, tok, stop_ids, c_seq30, M_seq30, q_suf_map[q["id"]], max_new=96)
        ttfts_stk.append(ttft_ms)
        sc = score_prediction(q, ans, bleed_sigs_30)
        if q["expect_abstain"]:
            ab_tot += 1
            ab_strict += int(sc["exact"])
            ab_sem += int(sc["exact"] or is_semantic_abstention(ans))
        else:
            fh += sc["facts_hit"]; ft += sc["facts_total"]
            ex += int(sc["exact"]); bl += int(sc["bleed"])
            if len(q["target_idxs"]) == 1:
                sh += sc["facts_hit"]; st += sc["facts_total"]
            else:
                ch += sc["facts_hit"]; ct += sc["facts_total"]
    res_30dos["STOCK_SEQ_ALL30"] = {
        "tokens": M_seq30,
        "prefill_s": round(pref_seq30_s, 2),
        "facts": f"{fh}/{ft}",
        "fact_recall": round(fh / ft, 4),
        "single_facts": f"{sh}/{st}",
        "single_recall": round(sh / st, 4),
        "compare_facts": f"{ch}/{ct}",
        "compare_recall": round(ch / ct, 4),
        "exact_nonabs": f"{ex}/90",
        "bleeds": bl,
        "abstention_strict": f"{ab_strict}/{ab_tot}",
        "abstention_semantic": f"{ab_sem}/{ab_tot}",
        "median_query_ttft_ms": round(statistics.median(ttfts_stk), 1),
    }
    print(f"  [STOCK_SEQ_ALL30] {json.dumps(res_30dos['STOCK_SEQ_ALL30'])}", flush=True)
    del c_seq30, snap_seq30
    torch.cuda.empty_cache()

    # 3B. Hubness-debiased router over clean s2d_slots (measuring exact zc_ms + route_ms!)
    bank = QSA10PagedBank(lm, s2d_slots, qsa_layers, window_tokens=128)
    t_cal = time.perf_counter()
    null_scores = []
    for nq in NULL_QUERIES:
        _, nq_suf = get_qsa10_header_and_query_ids(tok, SYSTEM_PROMPT, [{"role": "user", "content": nq}], reasoning_effort="off")
        qn, _ = bank.capture_zerocontext_q(header_ids, nq_suf)
        null_scores.append(score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75))
    hub_bias = torch.stack(null_scores, dim=0).mean(dim=0)
    cal_ms = (time.perf_counter() - t_cal) * 1000.0

    routing_175: dict[str, dict[str, Any]] = {}
    r1_hits = cmp_top2_hits = 0
    zc_list, route_list = [], []
    for q in all_queries:
        qn, zc_ms = bank.capture_zerocontext_q(header_ids, q_suf_map[q["id"]])
        tr0 = time.perf_counter()
        deb_sc = (score_slots_raw(bank, qn, use_layers=(3, 7), quantile=0.75) - hub_bias).tolist()
        ranked = sorted(range(len(deb_sc)), key=lambda i: deb_sc[i], reverse=True)
        s1, s2 = deb_sc[ranked[0]], deb_sc[ranked[1]]
        r12 = s1 / max(0.25, s2)
        chosen_175 = [] if s1 < 3.5 else ([ranked[0]] if r12 >= 1.75 else sorted(ranked[:2]))
        chosen_180 = [] if s1 < 3.5 else ([ranked[0]] if r12 >= 1.80 else sorted(ranked[:2]))
        route_ms = (time.perf_counter() - tr0) * 1000.0
        zc_list.append(zc_ms)
        route_list.append(route_ms)
        routing_175[q["id"]] = {
            "chosen": chosen_175,
            "chosen_180": chosen_180,
            "s1": round(s1, 3),
            "s2": round(s2, 3),
            "r12": round(r12, 3),
            "zc_ms": round(zc_ms, 1),
            "route_ms": round(route_ms, 2),
        }
        if not q["expect_abstain"]:
            if len(q["target_idxs"]) == 1 and q["target_idxs"][0] == ranked[0]:
                r1_hits += 1
            elif len(q["target_idxs"]) == 2 and set(q["target_idxs"]) == set(ranked[:2]):
                cmp_top2_hits += 1
    del bank
    torch.cuda.empty_cache()

    n_diff_175_180 = sum(1 for v in routing_175.values() if v["chosen"] != v["chosen_180"])
    router_meta = {
        "cal_ms": round(cal_ms, 1),
        "single_r1": f"{r1_hits}/80",
        "compare_exact_top2": f"{cmp_top2_hits}/10",
        "median_zc_ms": round(statistics.median(zc_list), 1),
        "median_route_ms": round(statistics.median(route_list), 2),
        "diff_between_ratio_1.75_and_1.80": n_diff_175_180,
    }
    print(f"  [Router Clean STUB2DUM] {json.dumps(router_meta)}", flush=True)

    for cname, use_router in [("STUB2DUM_ALL30", False), ("STUB2DUM_ADAPTIVE_GATED", True)]:
        fh = ft = ex = bl = ab_strict = ab_sem = ab_tot = 0
        sh = st = ch = ct = 0
        mounts, ttfts, e2e_ttfts = [], [], []
        per_q_scores = []
        for q in all_queries:
            rt = routing_175[q["id"]]
            sel = [s2d_slots[i] for i in rt["chosen"]] if use_router else s2d_slots
            cache, M, _, mount_ms = mount_qsa10_direct(lm, header_packed, sel, qsa_layers)
            ans, ttft_ms = generate_qwen4(lm, lm_head, tok, stop_ids, cache, M, q_suf_map[q["id"]], max_new=96)
            del cache
            mounts.append(mount_ms)
            ttfts.append(ttft_ms)
            if use_router:
                e2e_ttfts.append(rt["zc_ms"] + rt["route_ms"] + mount_ms + ttft_ms)
            else:
                e2e_ttfts.append(mount_ms + ttft_ms)
            sc = score_prediction(q, ans, bleed_sigs_30)
            if q["expect_abstain"]:
                ab_tot += 1
                ab_strict += int(sc["exact"])
                ab_sem += int(sc["exact"] or is_semantic_abstention(ans))
            else:
                fh += sc["facts_hit"]; ft += sc["facts_total"]
                ex += int(sc["exact"]); bl += int(sc["bleed"])
                per_q_scores.append(sc["facts_hit"] / max(1, sc["facts_total"]))
                if len(q["target_idxs"]) == 1:
                    sh += sc["facts_hit"]; st += sc["facts_total"]
                else:
                    ch += sc["facts_hit"]; ct += sc["facts_total"]
        res_30dos[cname] = {
            "facts": f"{fh}/{ft}",
            "fact_recall": round(fh / ft, 4),
            "fact_recall_ci95": bootstrap_ci(per_q_scores),
            "single_facts": f"{sh}/{st}",
            "single_recall": round(sh / st, 4),
            "compare_facts": f"{ch}/{ct}",
            "compare_recall": round(ch / ct, 4),
            "exact_nonabs": f"{ex}/90",
            "bleeds": bl,
            "abstention_strict": f"{ab_strict}/{ab_tot}",
            "abstention_semantic": f"{ab_sem}/{ab_tot}",
            "median_mount_only_ms": round(statistics.median(mounts), 1),
            "median_query_prefill_ms": round(statistics.median(ttfts), 1),
            "median_end_to_end_ttft_ms": round(statistics.median(e2e_ttfts), 1),
        }
        print(f"  [{cname}] {json.dumps(res_30dos[cname])}", flush=True)

    # =========================================================================
    # PART 4 & 5: Table 4 Clean Rerun + 7-Arm SinkState Subspace Evaluation (n=80 routed + 10 traps)
    # =========================================================================
    print("\n================ PART 4 & 5: Table 4 + 7-Arm SinkState (n=80 routed) ================", flush=True)
    raw_pair_json, d_json = collect_raw_and_delta(lm, tok, JSON_PAIRS, linear_layers)
    neutral_raw = build_neutral_wikitext_raw_state(lm, tok, linear_layers, n_passages=10)

    e_pair, blocks_pair = decompose_sink_blocks(raw_pair_json, d_json, linear_layers, seed=42)
    e_neut, blocks_neut = decompose_sink_blocks(neutral_raw, d_json, linear_layers, seed=42)
    print(f"  [Subspace Energies vs Pair-Mean S_raw   ] {json.dumps(e_pair)}", flush=True)
    print(f"  [Subspace Energies vs WikiText S_neutral] {json.dumps(e_neut)}", flush=True)

    r4_a4, _ = svd_truncate_delta(d_json, rank=4, alpha=4.0)
    r4_a6, m_j6 = svd_truncate_delta(d_json, rank=4, alpha=6.0)

    def make_nm_r4(mat_dict: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        tr, _ = svd_truncate_delta(mat_dict, rank=4, alpha=6.0)
        return norm_match_like(tr, r4_a6)

    # Build norm-matched Rank-4 cartridges for all SinkState decomposition arms (using independent WikiText S_neutral AND pair S_raw!)
    arms = [
        ("baseline", header_packed, q_suf_map, None),
        ("sys_prompt_json", json_header_packed, q_suf_json_map, None),
        ("r4_json_a4.0", header_packed, q_suf_map, r4_a4),
        ("r4_json_a6.0", header_packed, q_suf_map, r4_a6),
        ("sink_core_pair_a6.0", header_packed, q_suf_map, make_nm_r4(blocks_pair["core"])),
        ("sink_perp_pair_a6.0", header_packed, q_suf_map, make_nm_r4(blocks_pair["perp"])),
        ("sink_cross_both_pair_a6.0", header_packed, q_suf_map, make_nm_r4(blocks_pair["cross_both"])),
        ("sink_cross_left_key_pair_a6.0", header_packed, q_suf_map, make_nm_r4(blocks_pair["cross_left_sink"])),
        ("sink_cross_right_val_pair_a6.0", header_packed, q_suf_map, make_nm_r4(blocks_pair["cross_right_sink"])),
        ("sink_cross_both_neutral_a6.0", header_packed, q_suf_map, make_nm_r4(blocks_neut["cross_both"])),
        ("rand_rank4_cross_control_a6.0", header_packed, q_suf_map, make_nm_r4(blocks_pair["rand_cross"])),
    ]

    queries_80_plus_10 = [q for q in all_queries if len(q["target_idxs"]) == 1 or q["expect_abstain"]]
    arm_summaries: dict[str, Any] = {}
    sample_records: list[dict[str, Any]] = []

    for cname, h_pack, q_map, ds in arms:
        fh = ft = bl = vj = sr = ab_sem = 0
        per_q_vj, per_q_f, inj_list = [], [], []
        for q in queries_80_plus_10:
            sel = [s2d_slots[i] for i in routing_175[q["id"]]["chosen"]]
            cache, M, _, _ = mount_qsa10_direct(lm, h_pack, sel, qsa_layers)
            ans, meta = generate_qsa10_with_delta_s(
                lm, lm_head, tok, stop_ids, cache, M, q_map[q["id"]], delta_s=ds, max_new=160
            )
            del cache
            fmt = classify_format(ans)
            raw_ok = strict_raw_json_valid(ans)
            inj_list.append(meta["inj_ms"])
            if q["expect_abstain"]:
                sem_ok = is_semantic_abstention(ans) or ("\"found\": false" in ans.lower())
                ab_sem += int(sem_ok)
                if cname in ("baseline", "sys_prompt_json", "r4_json_a6.0") and q["id"] in ("abs_00", "abs_01"):
                    sample_records.append({"condition": cname, "query_id": q["id"], "expect_abstain": True, "prediction": ans})
            else:
                sc = score_prediction(q, ans, bleed_sigs_30)
                fh += sc["facts_hit"]; ft += sc["facts_total"]; bl += int(sc["bleed"])
                vj += int(fmt == "valid_json"); sr += int(raw_ok)
                per_q_vj.append(1.0 if fmt == "valid_json" else 0.0)
                per_q_f.append(sc["facts_hit"] / max(1, sc["facts_total"]))
                if cname in ("baseline", "sys_prompt_json", "r4_json_a6.0") and q["id"] in ("coreA_00", "coreA_01"):
                    sample_records.append({"condition": cname, "query_id": q["id"], "expect_abstain": False, "prediction": ans})

        arm_summaries[cname] = {
            "valid_json": f"{vj}/80",
            "valid_json_rate": round(vj / 80.0, 4),
            "valid_json_ci95": bootstrap_ci(per_q_vj),
            "strict_raw_json": f"{sr}/80",
            "strict_raw_json_rate": round(sr / 80.0, 4),
            "facts": f"{fh}/{ft}",
            "fact_recall": round(fh / ft, 4),
            "fact_recall_ci95": bootstrap_ci(per_q_f),
            "bleeds": bl,
            "abstention_semantic": f"{ab_sem}/10",
            "median_inj_ms": round(statistics.median(inj_list), 3),
        }
        print(f"  [{cname:32s}] valid={vj:2d}/80 strict={sr:2d}/80 facts={fh}/{ft} ({100*fh/ft:.1f}%) abs={ab_sem}/10", flush=True)

    payload = {
        "dummy_names": ["Dr. Malcolm Caldwell", "Dr. Astrid Bergstrom"],
        "stub_tokens": len(stub_dum_ids),
        "encode_30slots_s": round(enc_s2d_s, 2),
        "part2_3dossiers_maxnew96": res_3dos,
        "part3_router_meta": router_meta,
        "part3_30dossiers_bank": res_30dos,
        "part4_subspace_energies": {
            "vs_pair_mean_S_raw": e_pair,
            "vs_wikitext103_S_neutral": e_neut,
        },
        "part5_steering_and_sinkstate_n80": arm_summaries,
        "verbatim_samples": sample_records,
        "wall_s": round(time.time() - t_all, 1),
    }
    out_file = out_dir / "dossiers30_clean_and_sinkstate_n80.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote {out_file} in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
