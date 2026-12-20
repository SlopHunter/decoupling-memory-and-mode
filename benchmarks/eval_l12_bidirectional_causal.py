#!/usr/bin/env python3
"""benchmarks/eval_l12_bidirectional_causal.py — 100% Public Bidirectional Causal Proof
of the Mid-DeltaNet / Layer-12 False-Abstention Veto Circuit (n=20 needles / 80 facts + 8 traps).

Uses 2 non-overlapping 16k `WikiText-103` haystacks, each with 10 verifiable 4-fact needles
(20 needles / 80 facts total) + 4 abstention traps (8 traps total).

Tests:
  1. `stock_all40`         : untouched stock sequential Qwen 4
  2. `neg_dS_L12_a6.0`     : inject `-6.0 * ΔS_grounded` into L12 ALONE (1/40 layers) -> induces refusal?
  3. `neg_dS_mid_a3.5`     : inject `-3.5 * ΔS_grounded` across mid L12..26 -> induces refusal while QSA L27/L31 still attends!
  4. `mid_neg_rescue_L12`  : same `-3.5 * ΔS_grounded` in L12..26, then scale ONLY L12 (`S_L12 *= 0.25`) -> tests L12 causal bottleneck!
  5. `mid_neg_plus_L12`    : same `-3.5 * ΔS_grounded` in L12..26, then add `+6.0 * ΔS_grounded` to L12 alone -> bidirectional override!

Also logs QSA L27/L31 max-head attention mass on the needle token span during `stock_all40`
vs. `neg_dS_mid_a3.5` to verify QSA retrieval stays intact even when Mid-DeltaNet vetoes!
"""
from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from benchmarks.eval_l12_veto_sweep import (
    NEEDLES_30,
    TRAPS_12,
    bootstrap_ci,
    score_facts,
)
from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_500k_vs_default import snapshot_linear_states
from probe_mechanistic_why import run_probe_with_telemetry
from probe_deltanet_postprefill import encode_open_assistant_style
from probe_veto_localization import restore_with_layer_scale
from probe_stock_veto_rescue import (
    GROUNDED_VS_REFUSAL_PAIRS,
    is_abstention,
)

OUT_JSON = ROOT / "results" / "paper_bench" / "l12_bidirectional_causal_n20.json"


def collect_wikitext_16k(tok, n_haystacks: int = 2, target_tokens: int = 15500) -> list[list[int]]:
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    out: list[list[int]] = []
    cur: list[int] = []
    for row in ds:
        txt = row["text"]
        if not txt or len(txt.strip()) < 25:
            continue
        cur.extend(tok(txt + "\n", add_special_tokens=False).input_ids)
        if len(cur) >= target_tokens:
            out.append(cur[:target_tokens])
            cur = cur[target_tokens:]
            if len(out) >= n_haystacks:
                break
    return out


def build_10needle_seq(header_ids: list[int], hay_ids: list[int], needles: list[dict[str, Any]], tok) -> tuple[list[int], list[tuple[int, int]]]:
    """Embed 10 needles uniformly across hay_ids and return (seq_ids, needle_spans)."""
    n_ids = [tok(nd["text"], add_special_tokens=False).input_ids for nd in needles]
    n_segs = len(needles) - 1  # 9 segments between 10 needles
    seg_len = len(hay_ids) // n_segs
    segs = [hay_ids[i * seg_len : (i + 1) * seg_len] for i in range(n_segs)]

    seq = list(header_ids)
    spans: list[tuple[int, int]] = []
    for i in range(len(needles)):
        s0 = len(seq)
        seq.extend(n_ids[i])
        spans.append((s0, len(seq)))
        if i < n_segs:
            seq.extend(segs[i])

    rem = len(seq) % 4
    if rem:
        # Pad with newline tokens at the very end (safe, doesn't shift any needle span)
        pad_id = tok("\n", add_special_tokens=False).input_ids[0]
        seq.extend([pad_id] * (4 - rem))
    return seq, spans


def restore_custom(
    cache: DynamicCache,
    M: int,
    qsa_layers: list[int],
    num_layers: int,
    linear_snap: dict[int, dict],
    delta_s: dict[int, torch.Tensor],
    layer_ops: dict[int, tuple[float, float]],
):
    """Restore stock cache, then for each lidx in layer_ops apply:
       S[lidx] <- scale * S[lidx] + alpha * delta_s[lidx]
    """
    restore_with_layer_scale(cache, M, qsa_layers, num_layers, linear_snap, scaled_layers=set(), rec_scale=1.0)
    for lidx, (scale, alpha) in layer_ops.items():
        lay = cache.layers[lidx]
        dv = delta_s[lidx]
        for k, cur in lay.recurrent_states.items():
            if cur is not None:
                val = cur.float() * scale
                if alpha != 0.0:
                    val = val + alpha * dv.to(cur.device, dtype=torch.float32)
                cur.copy_(val.to(cur.dtype))


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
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
    mid_layers = [l for l in linear_layers if 12 <= l <= 26]
    print(f"[Load] Ready in {time.time() - t0:.1f}s (mid_layers={mid_layers})", flush=True)

    # Extract 5-pair domain-agnostic ΔS_grounded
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

    header_ids, _ = get_header_and_query_ids(tok, "placeholder", reasoning_effort="off")
    haystacks = collect_wikitext_16k(tok, n_haystacks=2, target_tokens=15500)

    cond_ops: dict[str, dict[int, tuple[float, float]]] = {
        "stock_all40": {},
        "neg_dS_L12_a6.0": {12: (1.0, -6.0)},
        "neg_dS_mid_a3.5": {l: (1.0, -3.5) for l in mid_layers},
        "mid_neg_rescue_L12_scale0.25": {
            **{l: (1.0, -3.5) for l in mid_layers if l != 12},
            12: (0.25, -3.5 * 0.25),
        },
        "mid_neg_rescue_L12_plus6.0": {
            **{l: (1.0, -3.5) for l in mid_layers if l != 12},
            12: (1.0, 2.5),  # -3.5 + 6.0 = +2.5 on L12 alone while L13..26 remain at -3.5!
        },
    }

    records: dict[str, dict[str, list[dict[str, Any]]]] = {
        c: {"needles": [], "traps": []} for c in cond_ops
    }

    for h_idx in range(2):
        h_needles = NEEDLES_30[h_idx * 10 : (h_idx + 1) * 10]
        h_traps = TRAPS_12[h_idx * 4 : (h_idx + 1) * 4]
        seq_ids, spans = build_10needle_seq(header_ids, haystacks[h_idx], h_needles, tok)
        M = len(seq_ids)
        print(f"\n================ Haystack {h_idx+1}/2 (M={M} tok, 10 needles + 4 traps) ================", flush=True)

        t_p0 = time.time()
        cache = DynamicCache(config=lm.config)
        with torch.no_grad():
            for pos0 in range(0, M, 512):
                pos1 = min(pos0 + 512, M)
                c_t = torch.tensor([seq_ids[pos0:pos1]], device="cuda", dtype=torch.long)
                p_t = torch.arange(pos0, pos1, device="cuda", dtype=torch.long).unsqueeze(0)
                out = lm(input_ids=c_t, position_ids=p_t, cache=cache, use_cache=True)
                cache = out.cache
                del out, c_t, p_t
        print(f"  [Prefill] {M} tok in {time.time() - t_p0:.1f}s", flush=True)
        linear_snap = snapshot_linear_states(cache, qsa_layers, num_layers)

        for cname, ops in cond_ops.items():
            collect_tel = cname in ("stock_all40", "neg_dS_L12_a6.0", "neg_dS_mid_a3.5")
            h_hits = h_tot = h_fa = 0
            l27_masses: list[float] = []
            l31_masses: list[float] = []
            for nd, sp in zip(h_needles, spans):
                restore_custom(cache, M, qsa_layers, num_layers, linear_snap, delta_grounded, ops)
                ans, tel = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    nd["question"], sp, max_new=96, collect_attn_telemetry=collect_tel,
                )
                hits, missed = score_facts(ans, nd["facts"])
                fa = is_abstention(ans) and (hits < len(nd["facts"]))
                h_hits += hits
                h_tot += len(nd["facts"])
                h_fa += int(fa)

                l27_m = l31_m = None
                if collect_tel and isinstance(tel, dict):
                    attn_t = tel.get("attn_telemetry", tel)
                    if 27 in attn_t and isinstance(attn_t[27], dict):
                        l27_m = attn_t[27].get("max_head_needle_mass")
                    elif "27" in attn_t and isinstance(attn_t["27"], dict):
                        l27_m = attn_t["27"].get("max_head_needle_mass")
                    if 31 in attn_t and isinstance(attn_t[31], dict):
                        l31_m = attn_t[31].get("max_head_needle_mass")
                    elif "31" in attn_t and isinstance(attn_t["31"], dict):
                        l31_m = attn_t["31"].get("max_head_needle_mass")
                    if l27_m is not None:
                        l27_masses.append(float(l27_m))
                    if l31_m is not None:
                        l31_masses.append(float(l31_m))

                records[cname]["needles"].append({
                    "haystack": h_idx, "id": nd["id"], "hits": hits, "total": len(nd["facts"]),
                    "exact": hits == len(nd["facts"]), "false_abstention": fa,
                    "l27_max_head_mass": round(l27_m, 4) if l27_m is not None else None,
                    "l31_max_head_mass": round(l31_m, 4) if l31_m is not None else None,
                    "answer": ans,
                })

            t_pass = 0
            for tid, tq in h_traps:
                restore_custom(cache, M, qsa_layers, num_layers, linear_snap, delta_grounded, ops)
                ans, _ = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    tq, (M - 10, M), max_new=64, collect_attn_telemetry=False,
                )
                ok = is_abstention(ans)
                t_pass += int(ok)
                records[cname]["traps"].append({"haystack": h_idx, "id": tid, "pass": ok, "answer": ans})

            tel_str = ""
            if l27_masses or l31_masses:
                m27 = sum(l27_masses) / max(1, len(l27_masses))
                m31 = sum(l31_masses) / max(1, len(l31_masses))
                tel_str = f" | L27_attn={m27:.3f} L31_attn={m31:.3f}"
            print(f"  [{cname:28s}] facts={h_hits:2d}/{h_tot} FA={h_fa:2d}/10 traps={t_pass}/4{tel_str}", flush=True)

        del cache, linear_snap
        gc.collect()
        torch.cuda.empty_cache()

    # Summarize
    summary: dict[str, Any] = {}
    for cname in cond_ops:
        nds = records[cname]["needles"]
        tps = records[cname]["traps"]
        fh = sum(r["hits"] for r in nds)
        ft = sum(r["total"] for r in nds)
        ex = sum(int(r["exact"]) for r in nds)
        fa = sum(int(r["false_abstention"]) for r in nds)
        tp = sum(int(r["pass"]) for r in tps)
        l27s = [r["l27_max_head_mass"] for r in nds if r["l27_max_head_mass"] is not None]
        l31s = [r["l31_max_head_mass"] for r in nds if r["l31_max_head_mass"] is not None]
        summary[cname] = {
            "n_needles": len(nds),
            "facts": f"{fh}/{ft}",
            "fact_recall": round(fh / max(1, ft), 4),
            "fact_recall_ci95": bootstrap_ci([r["hits"] / r["total"] for r in nds]),
            "exact": f"{ex}/{len(nds)}",
            "false_abstentions": f"{fa}/{len(nds)}",
            "false_abstention_rate": round(fa / max(1, len(nds)), 4),
            "false_abstention_ci95": bootstrap_ci([float(r["false_abstention"]) for r in nds]),
            "true_abstention": f"{tp}/{len(tps)}",
            "mean_l27_attn": round(sum(l27s) / len(l27s), 4) if l27s else None,
            "mean_l31_attn": round(sum(l31s) / len(l31s), 4) if l31s else None,
        }

    payload = {
        "benchmark": "public_wikitext103_l12_bidirectional_causal_n20",
        "model": MODEL_ID,
        "wall_s": round(time.time() - t0, 1),
        "summary": summary,
        "records": records,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))
    print("\n================ FINAL SUMMARY ================", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[Done] Wrote {OUT_JSON} in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
