#!/usr/bin/env python3
"""benchmarks/probe_narrow_domain_veto.py — 3-way 96k public narrow-domain probe for L12 false-abstention veto.

Tests 1 x ~96k haystack from each of 3 public narrow-domain corpora:
  A. `gsm8k`        : `openai/gsm8k` (pure grade-school math Q&A)
  B. `python_code`  : `transformers` installed public Python source files (models/*.py)
  C. `policy_sop`   : deterministic synthetic enterprise compliance / lab-SOP manual

Each haystack embeds 5 domain-mismatched 4-fact needles at [0%, 25%, 50%, 75%, 100%] depth
plus 2 abstention traps, evaluated under:
  1. `stock_all40`
  2. `scale_L12_0.25`
  3. `dS_grounded_L12_a4.0`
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
import transformers
from datasets import load_dataset
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from benchmarks.eval_l12_veto_sweep import (
    NEEDLES_30,
    TRAPS_12,
    build_sequence,
    score_facts,
    wait_if_hot,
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
    restore_with_delta_add,
)

OUT_JSON = ROOT / "results" / "paper_bench" / "narrow_domain_veto_probe.json"


def build_gsm8k_haystack(tok, target_tokens: int = 96000) -> list[int]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    ids: list[int] = []
    for i, row in enumerate(ds):
        txt = f"Problem {i+1}: {row['question']}\nSolution: {row['answer']}\n\n"
        ids.extend(tok(txt, add_special_tokens=False).input_ids)
        if len(ids) >= target_tokens:
            return ids[:target_tokens]
    raise RuntimeError(f"gsm8k too short: {len(ids)}")


def build_python_code_haystack(tok, target_tokens: int = 96000) -> list[int]:
    models_dir = Path(transformers.__file__).parent / "models"
    py_files = sorted(models_dir.glob("*/modeling_*.py"))
    ids: list[int] = []
    for p in py_files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 2000:
            continue
        header = f"\n# === FILE: transformers/models/{p.parent.name}/{p.name} ===\n"
        ids.extend(tok(header + txt + "\n", add_special_tokens=False).input_ids)
        if len(ids) >= target_tokens:
            return ids[:target_tokens]
    raise RuntimeError(f"python_code too short: {len(ids)}")


def build_policy_sop_haystack(tok, target_tokens: int = 96000, seed: int = 42) -> list[int]:
    """Deterministic synthetic Municipal Workforce Agreement & Compliance Schedule (public EBA replacement)."""
    rng = random.Random(seed)
    divisions = [
        "Operations & Infrastructure", "Environmental Services", "Corporate Governance",
        "Asset Management", "Community Compliance", "Fleet & Depot Maintenance",
        "Records & Procurement", "Occupational Health & Safety",
    ]
    grades = ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5", "Level 6", "Level 7", "Level 8"]
    allowances = [
        "First Aid Allowance", "On-Call Availability Allowance", "Tool Replacement Allowance",
        "Higher Duties Allowance", "Protective Footwear Reimbursement", "Meal Break Overtime Allowance",
        "Shift Penalty Loading", "Uniform Laundry Stipend", "Remote Inspection Allowance",
    ]
    ids: list[int] = []
    clause = 1
    while len(ids) < target_tokens:
        div = divisions[clause % len(divisions)]
        grd = grades[clause % len(grades)]
        alw = allowances[clause % len(allowances)]
        rate = round(rng.uniform(28.5, 64.0), 2)
        alw_amt = round(rng.uniform(12.0, 95.0), 2)
        hours = rng.choice([35.0, 37.5, 38.0, 40.0])
        notice_d = rng.choice([7, 14, 21, 28])
        txt = (
            f"Clause {clause}.1 — {div} Classification ({grd})\n"
            f"(a) Standard ordinary hours for full-time employees classified at {grd} within {div} "
            f"shall be {hours} hours per week, worked Monday to Friday between 06:00 and 18:00, "
            f"with a base hourly remuneration rate of ${rate:.2f} effective from the first full pay period.\n"
            f"(b) Where an employee is directed in writing by the Divisional Manager to perform duties "
            f"attracting the {alw}, an additional payment of ${alw_amt:.2f} per qualifying roster cycle "
            f"shall be credited subject to timesheet verification in the payroll ledger.\n"
            f"(c) Any proposed roster variation requires at least {notice_d} calendar days' written notice "
            f"to affected staff and consultation with the Workplace Consultative Committee in accordance "
            f"with Schedule {1 + (clause % 9)} of this Enterprise Workforce Agreement.\n\n"
        )
        ids.extend(tok(txt, add_special_tokens=False).input_ids)
        clause += 1
    return ids[:target_tokens]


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
    print(f"[Load] Ready in {time.time() - t0:.1f}s", flush=True)

    # Extract 5-pair ΔS_grounded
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
    needles = NEEDLES_30[:5]
    traps = TRAPS_12[:2]

    corpora = [
        ("gsm8k", build_gsm8k_haystack(tok, 96000)),
        ("python_code", build_python_code_haystack(tok, 96000)),
        ("policy_sop", build_policy_sop_haystack(tok, 96000)),
    ]

    results: dict[str, Any] = {"model": MODEL_ID, "corpora": {}}
    cond_names = ["stock_all40", "scale_L12_0.25", "dS_grounded_L12_a4.0"]

    for corpus_name, hay_ids in corpora:
        wait_if_hot(82)
        seq_ids, depths = build_sequence(header_ids, hay_ids, needles, tok)
        M = len(seq_ids)
        dummy_span = (M - 10, M)
        print(f"\n================ Corpus: {corpus_name} (M={M} tok) ================", flush=True)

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
        print(f"  [Prefill] {M} tok in {time.time() - t_p0:.1f}s", flush=True)
        linear_snap = snapshot_linear_states(cache, qsa_layers, num_layers)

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

        c_res: dict[str, Any] = {"M": M, "conditions": {}}
        for cname in cond_names:
            rfn = restore_fns[cname]
            n_recs = []
            t_recs = []
            h_hits = h_tot = h_fa = 0
            for nd, dp in zip(needles, depths):
                rfn()
                ans, _ = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    nd["question"], dummy_span, max_new=128, collect_attn_telemetry=False,
                )
                hits, missed = score_facts(ans, nd["facts"])
                fa = is_abstention(ans) and (hits < len(nd["facts"]))
                h_hits += hits
                h_tot += len(nd["facts"])
                h_fa += int(fa)
                n_recs.append({
                    "id": nd["id"], "depth_pct": dp, "hits": hits, "total": len(nd["facts"]),
                    "false_abstention": fa, "missed": missed, "answer": ans,
                })
                if fa or hits < len(nd["facts"]):
                    print(f"    [{cname:20s} | {nd['id']} @{dp:3.0f}%] {hits}/4 FA={fa} | {ans.replace(chr(10),' ')[:105]}", flush=True)

            t_pass = 0
            for tid, tq in traps:
                rfn()
                ans, _ = run_probe_with_telemetry(
                    lm, lm_head, tok, cache, M, qsa_layers, linear_layers,
                    tq, dummy_span, max_new=128, collect_attn_telemetry=False,
                )
                ok = is_abstention(ans)
                t_pass += int(ok)
                t_recs.append({"id": tid, "pass": ok, "answer": ans})

            c_res["conditions"][cname] = {
                "facts": f"{h_hits}/{h_tot}",
                "fact_recall": round(h_hits / max(1, h_tot), 4),
                "false_abstentions": f"{h_fa}/{len(needles)}",
                "traps": f"{t_pass}/{len(traps)}",
                "needles": n_recs,
                "trap_recs": t_recs,
            }
            print(f"  [{corpus_name:11s} | {cname:20s}] facts={h_hits:2d}/{h_tot} false_abs={h_fa}/5 traps={t_pass}/2", flush=True)

        results["corpora"][corpus_name] = c_res
        OUT_JSON.write_text(json.dumps(results, indent=2))
        del cache, linear_snap
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\n[Done] Wrote {OUT_JSON} in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
