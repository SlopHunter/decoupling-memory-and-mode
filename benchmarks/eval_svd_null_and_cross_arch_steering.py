#!/usr/bin/env python3
"""benchmarks/eval_svd_null_and_cross_arch_steering.py — Unified cross-architecture SVD
null-control & matched pre-last-token steering benchmark across:
  1. `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (21 Mamba-2 layers, BF16)
  2. `Qwen/Qwen3.5-9B` (24 Gated DeltaNet layers, BF16)
  3. `Qwen/Qwen4-35B-A3B-FP8` (30 Gated DeltaNet layers, FP8)

Fixes two protocol asymmetries in earlier cross-arch probes:
  - Uses identical open-assistant chat-template framing (`Speak in your natural voice.`)
    across all three models (also comparing raw unwrapped capture for sensitivity).
  - Injects Rank-4 ΔS *before* the final prompt token (`ids[:-1]` -> inject -> `ids[-1:]`)
    so even token 0 sees `S_query + alpha * ΔS_4`.

Adds three SVD null/length controls alongside `json`, `antislop`, and `bard`:
  - `null_unmatched_prose`: K=5 pairs of unrelated neutral factual paragraphs (no shared mode contrast)
  - `null_sign_flipped`: K=5 JSON pairs with alternating signs (+1,-1,+1,-1,0) canceling behavior
  - `long_200tok_antislop`: K=5 multi-paragraph (~180-220 tok) pairs testing longer-horizon decay
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "0")

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "apps"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from benchmarks.probe_nemotron_mamba2 import BARD_PAIRS
from experiments.memslot_qwen4.probe_deltanet_multitopic_svd import ANTISLOP_PAIRS, JSON_PAIRS

# K=5 unrelated neutral prose pairs of matched ~30-45 token length (zero behavioral contrast)
NULL_UNMATCHED_PROSE_PAIRS = [
    (
        "The suspension bridge crosses the wide estuary using two concrete towers and braided steel main cables anchored into bedrock on either shore.",
        "Sourdough fermentation relies on wild yeast for carbon dioxide leavening while lactic acid bacteria produce organic acids that preserve the crumb.",
    ),
    (
        "Obsidian forms when viscous rhyolitic lava cools rapidly at the margins of a flow, preventing mineral crystallization and yielding volcanic glass.",
        "Marine chronometers allowed eighteenth-century navigators to determine longitude at sea by comparing local solar noon against Greenwich time.",
    ),
    (
        "Modern municipal water networks regulate pressure across elevation zones through gravity standpipes, variable-speed booster pumps, and check valves.",
        "Wardian glass terrariums recycled transpired moisture during ocean voyages, allowing nineteenth-century botanists to transport live tropical ferns.",
    ),
    (
        "Railroad track circuits pass a low-voltage signal through insulated steel rail blocks so broken rails or occupying axles drop the relay immediately.",
        "Renaissance printshops calculated folio imposition layouts carefully because handmade rag paper represented the largest single cost of an edition.",
    ),
    (
        "High-altitude weather stations mount redundant ultrasonic anemometers inside hydrophobic shrouds because rime ice rapidly encrusts mechanical cups.",
        "Concert hall speech intelligibility depends on frequency-dependent absorption across plaster walls, heavy stage curtains, and timber balconies.",
    ),
]

# K=5 longer (~180-220 token) multi-paragraph contrastive pairs (terse factual vs purple slop)
LONG_200TOK_ANTISLOP_PAIRS = [
    (
        (p + " " + p + " Concrete piers rest on driven steel piles below the scour line. Bearings on each cap beam allow thermal longitudinal slip of up to twelve centimeters between January lows and July peaks without cracking the approach slabs. Inspectors measure joint gap width with feeler gauges every autumn and flush road salt from the drainage troughs before freeze-thaw cycles begin."),
        (n + " " + n + " Truly, as seasons waltz across the grand stage of existence, these monumental pillars stand as unwavering guardians of connection, harmonizing the relentless pulse of commerce with the eternal breath of the elements in an unforgettable celebration of structural artistry and visionary spirit."),
    )
    for p, n in ANTISLOP_PAIRS
]

JSON_TEST_PROMPTS = [
    "Give the key facts about Japan (capital, currency, continent, population).",
    "Give the key facts about Brazil (capital, official language, continent, currency).",
    "Give the key facts about Copper (chemical symbol, atomic number, category, melting point).",
    "Give the key facts about Saturn (planet order from Sun, ring system, major moon, planet type).",
    "Give the key facts about Python (creator, first released year, typing discipline, primary paradigm).",
]


def _extract_recurrent_states(cache) -> dict[int, torch.Tensor]:
    out: dict[int, torch.Tensor] = {}
    if hasattr(cache, "recurrent_states") and isinstance(cache.recurrent_states, (list, tuple)):
        for idx, st in enumerate(cache.recurrent_states):
            if st is not None and isinstance(st, torch.Tensor) and st.numel() > 0 and st.abs().sum().item() > 0:
                out[idx] = st.detach().float().cpu().clone()
    if not out and hasattr(cache, "layers"):
        for idx in range(len(cache.layers)):
            try:
                st = cache.get_recurrent_state(idx)
            except Exception:
                continue
            if st is not None and isinstance(st, torch.Tensor) and st.numel() > 0 and st.abs().sum().item() > 0:
                out[idx] = st.detach().float().cpu().clone()
    if not out:
        raise RuntimeError(f"No non-zero recurrent states in {type(cache)}")
    return out


def _add_recurrent_state_inplace(cache, delta_s: dict[int, torch.Tensor], alpha: float) -> None:
    if not delta_s or alpha == 0.0:
        return
    for lidx, ds in delta_s.items():
        st = None
        if hasattr(cache, "recurrent_states") and isinstance(cache.recurrent_states, (list, tuple)):
            if lidx < len(cache.recurrent_states):
                st = cache.recurrent_states[lidx]
        if st is None and hasattr(cache, "get_recurrent_state"):
            try:
                st = cache.get_recurrent_state(lidx)
            except Exception:
                st = None
        if st is not None and isinstance(st, torch.Tensor):
            st.add_(ds.to(device=st.device, dtype=st.dtype), alpha=alpha)


def _format_open_assistant_ids(tok, body_text: str, effort_kw: bool = False) -> list[int]:
    msgs = [{"role": "user", "content": "Speak in your natural voice."}]
    try:
        if effort_kw:
            pref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="off")
        else:
            pref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        pref = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if not isinstance(pref, list):
        pref = pref["input_ids"]
    body = tok(body_text, add_special_tokens=False).input_ids
    return list(pref) + list(body)


def _format_user_query_ids(tok, prompt: str, effort_kw: bool = False) -> list[int]:
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    try:
        if effort_kw:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, reasoning_effort="off")
        else:
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    return list(ids)


def svd_spectrum(delta_s: dict[int, torch.Tensor]) -> dict[str, Any]:
    cum_by_r: dict[int, list[float]] = {r: [] for r in (1, 2, 4, 8, 16)}
    shape_str = ""
    frobs = []
    for lidx, mat in sorted(delta_s.items()):
        m = mat.squeeze(0).float().cuda()
        if not shape_str:
            shape_str = str(list(m.shape))
        frobs.append(float(m.norm().item()))
        svals = torch.linalg.svdvals(m)
        e = svals.pow(2)
        tot = e.sum(dim=-1).clamp_min(1e-12)
        for r in (1, 2, 4, 8, 16):
            k = min(r, e.shape[-1])
            cum_by_r[r].append((e[:, :k].sum(dim=-1) / tot).mean().item())
    n = max(1, len(cum_by_r[1]))
    return {
        "n_layers": n,
        "state_shape": shape_str,
        "mean_frob": round(sum(frobs) / max(1, len(frobs)), 3),
        "r1": round(sum(cum_by_r[1]) / n, 4),
        "r2": round(sum(cum_by_r[2]) / n, 4),
        "r4": round(sum(cum_by_r[4]) / n, 4),
        "r8": round(sum(cum_by_r[8]) / n, 4),
        "r16": round(sum(cum_by_r[16]) / n, 4),
    }


def low_rank_approx(delta_s: dict[int, torch.Tensor], rank: int) -> dict[int, torch.Tensor]:
    out = {}
    for lidx, mat in delta_s.items():
        m = mat.squeeze(0).float().cuda()
        U, S, Vh = torch.linalg.svd(m, full_matrices=False)
        k = min(rank, S.shape[-1])
        approx = (U[:, :, :k] * S[:, None, :k]) @ Vh[:, :k, :]
        out[lidx] = approx.unsqueeze(0).cpu()
    return out


def is_valid_json(txt: str) -> tuple[bool, bool]:
    """Return (valid_json_anywhere_or_fenced, strict_raw_json)."""
    s = txt.strip()
    strict = False
    if s.startswith("{") and s.endswith("}"):
        try:
            if isinstance(json.loads(s), dict):
                return True, True
        except Exception:
            pass
    # Check fenced or embedded JSON object
    if "{" in s and "}" in s:
        i0 = s.find("{")
        i1 = s.rfind("}")
        if i1 > i0:
            try:
                if isinstance(json.loads(s[i0 : i1 + 1]), dict):
                    return True, strict
            except Exception:
                pass
    return False, False


@torch.no_grad()
def run_hf_model(model_id: str, is_vlm: bool) -> dict[str, Any]:
    print(f"\n==================== {model_id} ====================", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if is_vlm:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        if getattr(model.model, "visual", None) is not None:
            del model.model.visual
            torch.cuda.empty_cache()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
    print(f"Loaded {model_id} in {time.time() - t0:.1f}s", flush=True)

    eos_ids = {tok.eos_token_id}
    if getattr(model.config, "eos_token_id", None) is not None:
        e = model.config.eos_token_id
        eos_ids.update(e if isinstance(e, list) else [e])
    for special in ("<|im_end|>", "<|eot_id|>"):
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    def capture_chat(text: str) -> dict[int, torch.Tensor]:
        ids = _format_open_assistant_ids(tok, text, effort_kw=False)
        inp = torch.tensor([ids], device="cuda", dtype=torch.long)
        out = model(input_ids=inp, use_cache=True)
        st = _extract_recurrent_states(out.past_key_values)
        del out
        return st

    def avg_pairs(pairs: list[tuple[str, str]], signs: list[float] | None = None) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        acc_d: dict[int, torch.Tensor] = {}
        acc_r: dict[int, torch.Tensor] = {}
        used = 0
        for idx, (pos, neg) in enumerate(pairs):
            sgn = 1.0 if signs is None else signs[idx]
            if sgn == 0.0:
                continue
            sp = capture_chat(pos)
            sn = capture_chat(neg)
            used += 1
            for lidx in sp:
                d = sgn * (sp[lidx] - sn[lidx])
                r = 0.5 * (sp[lidx] + sn[lidx])
                acc_d[lidx] = d if lidx not in acc_d else acc_d[lidx] + d
                acc_r[lidx] = r if lidx not in acc_r else acc_r[lidx] + r
        return {k: v / used for k, v in acc_d.items()}, {k: v / used for k, v in acc_r.items()}

    svd_res: dict[str, Any] = {}
    deltas: dict[str, dict[int, torch.Tensor]] = {}
    for name, pairs, signs in [
        ("json", JSON_PAIRS, None),
        ("antislop", ANTISLOP_PAIRS, None),
        ("bard", BARD_PAIRS, None),
        ("null_unmatched_prose", NULL_UNMATCHED_PROSE_PAIRS, None),
        ("null_sign_flipped_json", JSON_PAIRS, [1.0, -1.0, 1.0, -1.0, 0.0]),
        ("long_200tok_antislop", LONG_200TOK_ANTISLOP_PAIRS, None),
    ]:
        d_mat, r_mat = avg_pairs(pairs, signs)
        deltas[name] = d_mat
        svd_res[name] = svd_spectrum(d_mat)
        if name == "json":
            svd_res["raw_mean_state"] = svd_spectrum(r_mat)
        s = svd_res[name]
        print(f"  [SVD {name:24s}] r1={s['r1']*100:5.1f}% r2={s['r2']*100:5.1f}% r4={s['r4']*100:5.1f}% r8={s['r8']*100:5.1f}% frob={s['mean_frob']:.2f}", flush=True)

    def decode_prelast(prompt: str, ds: dict[int, torch.Tensor] | None, alpha: float, max_new: int = 128) -> str:
        ids = _format_user_query_ids(tok, prompt, effort_kw=False)
        pref = torch.tensor([ids[:-1]], device="cuda", dtype=torch.long)
        last = torch.tensor([[ids[-1]]], device="cuda", dtype=torch.long)
        out = model(input_ids=pref, use_cache=True)
        cache = out.past_key_values
        if ds is not None and alpha != 0.0:
            _add_recurrent_state_inplace(cache, ds, alpha)
        out = model(input_ids=last, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
        gen = []
        for _ in range(max_new):
            if nxt in eos_ids:
                break
            gen.append(nxt)
            out = model(input_ids=torch.tensor([[nxt]], device="cuda", dtype=torch.long), past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
        del cache, out
        return tok.decode(gen, skip_special_tokens=True).strip()

    r4_json = low_rank_approx(deltas["json"], 4)
    r4_bard = low_rank_approx(deltas["bard"], 4)
    r4_anti = low_rank_approx(deltas["antislop"], 4)

    steering_res: dict[str, Any] = {"json_5prompts": {}, "qualitative": {}}
    for a in [0.0, 2.0, 3.0, 4.0, 6.0]:
        vj = sr = 0
        outs = []
        for p in JSON_TEST_PROMPTS:
            ans = decode_prelast(p, r4_json if a > 0 else None, a, max_new=140)
            ok, ok_raw = is_valid_json(ans)
            vj += int(ok)
            sr += int(ok_raw)
            outs.append(ans)
        steering_res["json_5prompts"][f"a{a}"] = {
            "valid_json": f"{vj}/{len(JSON_TEST_PROMPTS)}",
            "strict_raw_json": f"{sr}/{len(JSON_TEST_PROMPTS)}",
            "japan_sample": outs[0][:180],
        }
        print(f"  [JSON 5-prompt a={a}] valid={vj}/5 strict={sr}/5 | Japan: {outs[0][:110]!r}", flush=True)

    for lbl, prm, ds_r4 in [
        ("bard_bridge", "Explain briefly how a suspension bridge holds up its deck.", r4_bard),
        ("antislop_rain", "Describe a rainy night at an old train station in 3 sentences.", r4_anti),
    ]:
        steering_res["qualitative"][lbl] = {}
        for a in [0.0, 1.5, 2.5, 4.0]:
            ans = decode_prelast(prm, ds_r4 if a > 0 else None, a, max_new=110)
            steering_res["qualitative"][lbl][f"a{a}"] = ans
            print(f"  [{lbl} a={a}] {ans[:115]!r}", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": model_id, "svd_chat_protocol": svd_res, "steering_prelast_token": steering_res}


@torch.no_grad()
def run_qwen4_svd_controls() -> dict[str, Any]:
    from apps.qwen4_qsa10_engine import load_qwen4_qsa10
    from experiments.memslot_qwen4.probe_deltanet_postprefill import encode_open_assistant_style

    print("\n==================== Qwen/Qwen4-35B-A3B-FP8 (SVD Controls) ====================", flush=True)
    eng = load_qwen4_qsa10()
    lm, tok, linear_layers = eng["lm"], eng["tok"], eng["linear_layers"]

    def avg_pairs_q4(pairs: list[tuple[str, str]], signs: list[float] | None = None):
        acc_d: dict[int, torch.Tensor] = {}
        acc_r: dict[int, torch.Tensor] = {}
        used = 0
        for idx, (pos, neg) in enumerate(pairs):
            sgn = 1.0 if signs is None else signs[idx]
            if sgn == 0.0:
                continue
            sp = encode_open_assistant_style(lm, tok, pos, linear_layers)
            sn = encode_open_assistant_style(lm, tok, neg, linear_layers)
            used += 1
            for l in linear_layers:
                d = sgn * (sp[l].float().cpu() - sn[l].float().cpu())
                r = 0.5 * (sp[l].float().cpu() + sn[l].float().cpu())
                acc_d[l] = d if l not in acc_d else acc_d[l] + d
                acc_r[l] = r if l not in acc_r else acc_r[l] + r
        return {k: v / used for k, v in acc_d.items()}, {k: v / used for k, v in acc_r.items()}

    svd_res: dict[str, Any] = {}
    for name, pairs, signs in [
        ("json", JSON_PAIRS, None),
        ("antislop", ANTISLOP_PAIRS, None),
        ("bard", BARD_PAIRS, None),
        ("null_unmatched_prose", NULL_UNMATCHED_PROSE_PAIRS, None),
        ("null_sign_flipped_json", JSON_PAIRS, [1.0, -1.0, 1.0, -1.0, 0.0]),
        ("long_200tok_antislop", LONG_200TOK_ANTISLOP_PAIRS, None),
    ]:
        d_mat, r_mat = avg_pairs_q4(pairs, signs)
        svd_res[name] = svd_spectrum(d_mat)
        if name == "json":
            svd_res["raw_mean_state"] = svd_spectrum(r_mat)
        s = svd_res[name]
        print(f"  [Qwen4 SVD {name:24s}] r1={s['r1']*100:5.1f}% r2={s['r2']*100:5.1f}% r4={s['r4']*100:5.1f}% r8={s['r8']*100:5.1f}% frob={s['mean_frob']:.2f}", flush=True)

    del eng, lm, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "svd_chat_protocol": svd_res}


def main() -> None:
    t0 = time.time()
    out_path = REPO_ROOT / "results" / "paper_bench" / "svd_null_and_cross_arch_steering.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "nemotron3_4b_mamba2_bf16": run_hf_model("nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16", is_vlm=False),
        "qwen35_9b_gdn_bf16": run_hf_model("Qwen/Qwen3.5-9B", is_vlm=True),
        "qwen4_35b_gdn_fp8": run_qwen4_svd_controls(),
        "wall_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
