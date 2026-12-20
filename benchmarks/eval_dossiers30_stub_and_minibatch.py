#!/usr/bin/env python3
"""benchmarks/eval_dossiers30_stub_and_minibatch.py — Bank-scale (N=30 public dossiers,
100 queries / 270 facts + 10 traps) test of:
  1. `STUB2DUM_ALL30`           : 2 realistic same-schema dummy dossiers (dropped), all 30 co-mounted
  2. `STUB2DUM_ADAPTIVE_GATED`  : `STUB_2DUMMY` + hubness-debiased L3+L7 adaptive 1/2-slot + 0-slot gate
  3. `BATCH5_WRAP_ALL30`        : Zero-dummy mini-batch co-encoding (30 dossiers in 6 forward passes of 5
                                  with 2 real wrapped corpus siblings dropped as prefix), sliced into 30
                                  independent QSA-10 slots, all 30 co-mounted
  4. `BATCH5_WRAP_ADAPTIVE_GATED`: Same `BATCH5_WRAP` slots + hubness-debiased L3+L7 adaptive routing

Compares directly against `results/paper_bench/structured_dossiers_30e_qwen4_summary.json`
(`INDEP_RAW`, `STUB_2GENERIC`, `RAW_ADAPTIVE_GATED`, `STUB2GEN_ADAPTIVE_GATED`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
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
    NULL_QUERIES,
    SYSTEM_PROMPT,
    build_bleed_signatures,
    build_dossiers,
    build_queries,
    score_prediction,
    score_slots_raw,
)
from experiments.memslot_qwen4.probe_rp_mech_fixes import encode_with_hooks


@torch.no_grad()
def encode_minibatch_slots(
    lm,
    seq_ids: list[int],
    spans: list[tuple[int, int, str]],
    qsa_layers: list[int],
) -> list[dict[str, Any]]:
    """Run 1 forward pass over a concatenated mini-batch of real dossiers and slice
    each `(s0, s1, slot_id)` into its own independent INT4-g64 QSA-10 slot."""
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
        slots.append({"id": slot_id, "q4_kv": packed})
        del sub
    del captured
    torch.cuda.empty_cache()
    return slots


def calibrate_and_route(
    lm, tok, qsa_layers, slots: list[dict[str, Any]], header_ids: list[int],
    queries: list[dict[str, Any]], gate_thresh: float = 3.5, ratio_thresh: float = 1.75
) -> tuple[dict[str, dict[str, Any]], dict[str, list[int]], dict[str, Any]]:
    bank = QSA10PagedBank(lm, slots, qsa_layers, window_tokens=128)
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

    routing_by_q: dict[str, dict[str, Any]] = {}
    q_suffix_by_q: dict[str, list[int]] = {}
    r1_hits = r2_hits = r_single = cmp_hits = cmp_total = 0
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
        if s1 < gate_thresh:
            chosen = []
        elif r12 >= ratio_thresh:
            chosen = [ranked[0]]
        else:
            chosen = sorted(ranked[:2])
        routing_by_q[q["id"]] = {"chosen": chosen, "s1": round(s1, 3), "s2": round(s2, 3), "r12": round(r12, 3), "zc_ms": round(zc_ms, 1)}
        if not q["expect_abstain"]:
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

    del bank
    torch.cuda.empty_cache()
    summary = {
        "cal_ms": round(cal_ms, 1),
        "single_r1": f"{r1_hits}/{r_single} ({100*r1_hits/max(1,r_single):.1f}%)",
        "compare_exact_top2": f"{cmp_hits}/{cmp_total} ({100*cmp_hits/max(1,cmp_total):.1f}%)",
    }
    return routing_by_q, q_suffix_by_q, summary


@torch.no_grad()
def generate_qwen4(lm, lm_head, tok, stop_ids: set[int], cache, M: int, q_ids: list[int], max_new: int = 96) -> tuple[str, float]:
    t0 = time.perf_counter()
    device = torch.device("cuda")
    q_t = torch.tensor([q_ids], device=device, dtype=torch.long)
    Q = q_t.shape[1]
    pos = torch.arange(M, M + Q, device=device, dtype=torch.long).unsqueeze(0)
    out = lm(input_ids=q_t, position_ids=pos, cache=cache, use_cache=True)
    past = out.cache
    nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
    ttft_ms = (time.perf_counter() - t0) * 1000.0
    gen = [nxt]
    cur = M + Q
    for _ in range(max_new - 1):
        if nxt in stop_ids:
            break
        nt = torch.tensor([[nxt]], device=device, dtype=torch.long)
        p = torch.tensor([[cur]], device=device, dtype=torch.long)
        out = lm(input_ids=nt, position_ids=p, cache=past, use_cache=True)
        past = out.cache
        nxt = int(lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1).item())
        gen.append(nxt)
        cur += 1
    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    return tok.decode(gen, skip_special_tokens=True).strip(), ttft_ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default=str(ROOT / "results" / "paper_bench" / "dossiers30_stub_and_minibatch_summary.json"))
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--wrap-k", type=int, default=2)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_path.with_suffix(".jsonl")

    dossiers = build_dossiers(n_entities=30, seed=42)
    queries = build_queries(dossiers, seed=42)
    bleed_sigs = build_bleed_signatures(dossiers)
    print(f"[Data] 30 dossiers, {len(queries)} queries", flush=True)

    eng = load_qwen4_qsa10()
    tok = eng["tok"]
    lm = eng["lm"]
    lm_head = eng["lm_head"]
    qsa_layers = eng["qsa_layers"]
    stop_ids = set(eng["stop_ids"])

    header_ids, _ = get_qsa10_header_and_query_ids(
        tok, SYSTEM_PROMPT, [{"role": "user", "content": "placeholder"}], reasoning_effort="off"
    )
    hdr_raw, _ = encode_ids_qsa10(lm, header_ids, qsa_layers)
    header_packed = pack_qsa10_raw(hdr_raw, qsa_layers)
    sep_ids = tok("\n\n", add_special_tokens=False).input_ids
    hdr_len = len(header_ids)

    for d in dossiers:
        d["ids"] = tok(d["text"], add_special_tokens=False).input_ids

    # 1. Encode STUB_2DUMMY (2 realistic dummy dossiers)
    t0 = time.perf_counter()
    stub_dum_ids = [t for s in REALISTIC_DUMMY_DOSSIERS for t in tok(s.strip() + "\n\n", add_special_tokens=False).input_ids]
    s2d_slots = []
    for d in dossiers:
        seq = list(header_ids) + stub_dum_ids + d["ids"] + sep_ids
        packed, _ = encode_with_hooks(lm, seq, qsa_layers, drop_prefix=hdr_len + len(stub_dum_ids))
        s2d_slots.append({"id": f"s2d_{d['idx']:02d}", "q4_kv": packed})
    enc_s2d_s = time.perf_counter() - t0
    print(f"[Encode] STUB_2DUMMY 30 slots in {enc_s2d_s:.2f}s (stub_toks={len(stub_dum_ids)})", flush=True)

    # 2. Encode BATCH5_WRAP (6 forward passes of 5 real dossiers, 2 wrapped real siblings dropped, ZERO dummy text!)
    t0 = time.perf_counter()
    K = args.batch_size
    W = args.wrap_k
    batch_slots: list[dict[str, Any]] = []
    n_passes = 0
    for b0 in range(0, len(dossiers), K):
        batch = dossiers[b0 : b0 + K]
        # Wrap W preceding real dossiers from the corpus (cyclic for batch 0)
        wrap_docs = [dossiers[(b0 - W + j) % len(dossiers)] for j in range(W)]
        seq = list(header_ids)
        for wd in wrap_docs:
            seq.extend(wd["ids"])
            seq.extend(sep_ids)
        spans: list[tuple[int, int, str]] = []
        for d in batch:
            s0 = len(seq)
            seq.extend(d["ids"])
            seq.extend(sep_ids)
            s1 = len(seq)
            spans.append((s0, s1, f"b5w_{d['idx']:02d}"))
        batch_slots.extend(encode_minibatch_slots(lm, seq, spans, qsa_layers))
        n_passes += 1
    enc_batch_s = time.perf_counter() - t0
    print(f"[Encode] BATCH{K}_WRAP{W} 30 slots in {n_passes} passes, {enc_batch_s:.2f}s (ZERO dummy text!)", flush=True)

    # Calibrate hubness-debiased routers directly on each slot bank
    s2d_routing, q_suffix_by_q, s2d_rsum = calibrate_and_route(lm, tok, qsa_layers, s2d_slots, header_ids, queries)
    print(f"[Router STUB2DUM] {json.dumps(s2d_rsum)}", flush=True)
    b5w_routing, _, b5w_rsum = calibrate_and_route(lm, tok, qsa_layers, batch_slots, header_ids, queries)
    print(f"[Router BATCH5W ] {json.dumps(b5w_rsum)}", flush=True)

    conditions = [
        ("STUB2DUM_ALL30", s2d_slots, None),
        ("STUB2DUM_ADAPTIVE_GATED", s2d_slots, s2d_routing),
        ("BATCH5_WRAP_ALL30", batch_slots, None),
        ("BATCH5_WRAP_ADAPTIVE_GATED", batch_slots, b5w_routing),
    ]

    all_records = []
    summaries: dict[str, Any] = {}

    for cname, slots_src, routing in conditions:
        print(f"\n================ {cname} ================", flush=True)
        t_c = time.perf_counter()
        fact_hits = fact_tot = exact_hits = bleeds = abs_hits = abs_tot = 0
        single_hits = single_tot = cmp_hits = cmp_tot = 0
        single_bleeds = cmp_bleeds = 0
        mounts = []
        ttfts = []

        for q in queries:
            q_suf = q_suffix_by_q[q["id"]]
            active = slots_src if routing is None else [slots_src[i] for i in routing[q["id"]]["chosen"]]
            cache, M, _, mount_ms = mount_qsa10_direct(lm, header_packed, active, qsa_layers)
            pred, ttft_ms = generate_qwen4(lm, lm_head, tok, stop_ids, cache, M, q_suf)
            del cache
            torch.cuda.empty_cache()

            sc = score_prediction(q, pred, bleed_sigs)
            mounts.append(mount_ms)
            ttfts.append(ttft_ms)
            if q["expect_abstain"]:
                abs_tot += 1
                abs_hits += int(sc["exact"])
            else:
                fact_hits += sc["facts_hit"]
                fact_tot += sc["facts_total"]
                exact_hits += int(sc["exact"])
                bleeds += int(sc["bleed"])
                if len(q["target_idxs"]) == 1:
                    single_hits += sc["facts_hit"]
                    single_tot += sc["facts_total"]
                    single_bleeds += int(sc["bleed"])
                else:
                    cmp_hits += sc["facts_hit"]
                    cmp_tot += sc["facts_total"]
                    cmp_bleeds += int(sc["bleed"])

            all_records.append({
                "condition": cname,
                "id": q["id"],
                "kind": q["kind"],
                "facts_hit": sc["facts_hit"],
                "facts_total": sc["facts_total"],
                "exact": sc["exact"],
                "bleed": sc["bleed"],
                "pred": pred,
            })

        summaries[cname] = {
            "facts": f"{fact_hits}/{fact_tot}",
            "fact_recall": round(fact_hits / max(1, fact_tot), 4),
            "single_facts": f"{single_hits}/{single_tot}",
            "single_recall": round(single_hits / max(1, single_tot), 4),
            "compare_facts": f"{cmp_hits}/{cmp_tot}",
            "compare_recall": round(cmp_hits / max(1, cmp_tot), 4),
            "exact_nonabs": f"{exact_hits}/90",
            "bleeds": bleeds,
            "single_bleeds": single_bleeds,
            "compare_bleeds": cmp_bleeds,
            "abstention_strict": f"{abs_hits}/{abs_tot}",
            "median_mount_ms": round(statistics.median(mounts), 1),
            "median_ttft_ms": round(statistics.median(ttfts), 1),
            "wall_s": round(time.perf_counter() - t_c, 1),
        }
        print(f"  [{cname}] {json.dumps(summaries[cname])}", flush=True)

    with open(jsonl_path, "w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    payload = {
        "benchmark": "public_30dossiers_stub_and_minibatch_v1",
        "encode_s2d_s": round(enc_s2d_s, 2),
        "encode_batch5_wrap2_s": round(enc_batch_s, 2),
        "n_batch_passes": n_passes,
        "routers": {"STUB2DUM": s2d_rsum, "BATCH5_WRAP": b5w_rsum},
        "conditions": summaries,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n[Done] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
