#!/usr/bin/env python3
"""benchmarks/probe_qwen35_gdn.py — BF16 Gated DeltaNet universality & quantization control on Qwen3.5-9B.

Matches `benchmarks/probe_nemotron_mamba2.py` on the exact same 5-topic contrastive pairs
(ΔS_json, ΔS_antislop, ΔS_bard) to:
  1. Measure per-head SVD spectra (r=1..16) of BF16 Gated DeltaNet states (ruling out FP8 artifacts
     on Qwen4-35B-A3B-FP8 and completing Figure 4 across GDN-FP8, GDN-BF16, and Mamba-2-BF16).
  2. Test post-prefill Rank-4 ΔS steering on the same unseen prompts (JSON, bard, anti-slop).
  3. Test post-prefill zero-GDN-state ablation on RULER `niah_single_2 @ 16k` (n=3).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.probe_nemotron_mamba2 import (
    ANTISLOP_PAIRS,
    BARD_PAIRS,
    JSON_PAIRS,
    low_rank_approx,
)
from benchmarks.ruler_tasks import generate_ruler_dataset, score_ruler_sample

MODEL_ID = "Qwen/Qwen3.5-9B"


def _get_gdn_states(cache) -> dict[int, torch.Tensor]:
    """Extract Gated DeltaNet recurrent states from transformers 5.x cache."""
    out: dict[int, torch.Tensor] = {}
    if hasattr(cache, "recurrent_states") and isinstance(cache.recurrent_states, (list, tuple)):
        for idx, st in enumerate(cache.recurrent_states):
            if st is not None and isinstance(st, torch.Tensor) and st.numel() > 0:
                if st.abs().sum().item() > 0:
                    out[idx] = st.detach().float().clone()
    if not out and hasattr(cache, "layers"):
        for idx in range(len(cache.layers)):
            try:
                st = cache.get_recurrent_state(idx)
            except (ValueError, IndexError, AttributeError):
                continue
            if st is not None and isinstance(st, torch.Tensor) and st.numel() > 0:
                if st.abs().sum().item() > 0:
                    out[idx] = st.detach().float().clone()
    if not out:
        raise RuntimeError(f"No non-zero recurrent states found in {type(cache)}")
    return out


def _get_state_ref(cache, lidx: int) -> torch.Tensor | None:
    if hasattr(cache, "recurrent_states") and isinstance(cache.recurrent_states, (list, tuple)):
        if lidx < len(cache.recurrent_states):
            st = cache.recurrent_states[lidx]
            if st is not None and isinstance(st, torch.Tensor):
                return st
    if hasattr(cache, "get_recurrent_state"):
        try:
            st = cache.get_recurrent_state(lidx)
            if st is not None and isinstance(st, torch.Tensor):
                return st
        except (ValueError, IndexError, AttributeError):
            pass
    return None


@torch.no_grad()
def capture_state(model, tok, text: str) -> dict[int, torch.Tensor]:
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model(input_ids=enc["input_ids"], use_cache=True)
    return _get_gdn_states(out.past_key_values)


def svd_spectrum(delta_s: dict[int, torch.Tensor]) -> dict[str, Any]:
    """Compute per-head cumulative SVD energy fractions for r=1..16 across all GDN layers."""
    per_layer: dict[int, dict[str, Any]] = {}
    cum_by_r: dict[int, list[float]] = {r: [] for r in range(1, 17)}
    shape_str = ""
    for lidx, mat in sorted(delta_s.items()):
        m = mat.squeeze(0).float().cuda()  # [n_heads, d_k, d_v]
        if not shape_str:
            shape_str = str(list(m.shape))
        svals = torch.linalg.svdvals(m)  # [n_heads, min(d_k, d_v)]
        e = svals.pow(2)
        tot = e.sum(dim=-1).clamp_min(1e-12)
        layer_cum = {}
        for r in range(1, 17):
            fr = (e[:, :r].sum(dim=-1) / tot).mean().item()
            cum_by_r[r].append(fr)
            if r in (1, 2, 4, 8, 16):
                layer_cum[f"r{r}"] = round(fr, 4)
        per_layer[lidx] = {
            "frob": round(float(m.norm().item()), 3),
            **layer_cum,
        }
    n = max(1, len(cum_by_r[1]))
    mean_curve = {f"r{r}": round(sum(cum_by_r[r]) / n, 4) for r in range(1, 17)}
    return {
        "n_gdn_layers": n,
        "state_shape": shape_str,
        "mean_r1": mean_curve["r1"],
        "mean_r2": mean_curve["r2"],
        "mean_r4": mean_curve["r4"],
        "mean_r8": mean_curve["r8"],
        "mean_r16": mean_curve["r16"],
        "mean_curve_r1_16": mean_curve,
        "per_layer": per_layer,
    }


@torch.no_grad()
def generate_with_delta_s(
    model,
    tok,
    prompt: str,
    delta_s: dict[int, torch.Tensor] | None = None,
    alpha: float = 0.0,
    max_new_tokens: int = 96,
    wipe_gdn: bool = False,
) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        text_in = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
        text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    ids = tok.encode(text_in, add_special_tokens=False)
    # Chunked prefill (step=1024) for long prompts (16k NIAH)
    cache = None
    step = 1024
    out = None
    for cur in range(0, len(ids), step):
        chunk = torch.tensor([ids[cur : cur + step]], device=model.device, dtype=torch.long)
        out = model(input_ids=chunk, past_key_values=cache, use_cache=True)
        cache = out.past_key_values

    if wipe_gdn:
        if hasattr(cache, "recurrent_states") and isinstance(cache.recurrent_states, (list, tuple)):
            for st in cache.recurrent_states:
                if st is not None and isinstance(st, torch.Tensor):
                    st.zero_()
        if hasattr(cache, "conv_states") and isinstance(cache.conv_states, (list, tuple)):
            for st in cache.conv_states:
                if st is not None and isinstance(st, torch.Tensor):
                    st.zero_()
        if hasattr(cache, "layers"):
            for idx in range(len(cache.layers)):
                for getter in ("get_recurrent_state", "get_conv_state"):
                    try:
                        st = getattr(cache, getter)(idx)
                    except (ValueError, IndexError, AttributeError):
                        continue
                    if st is not None and isinstance(st, torch.Tensor):
                        st.zero_()

    if delta_s is not None and alpha != 0.0:
        for lidx, ds in delta_s.items():
            st = _get_state_ref(cache, lidx)
            if st is not None:
                st.add_(ds.to(device=st.device, dtype=st.dtype), alpha=alpha)

    next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    gen: list[int] = []
    eos_ids = {tok.eos_token_id}
    if getattr(model.config, "eos_token_id", None) is not None:
        e = model.config.eos_token_id
        if isinstance(e, list):
            eos_ids.update(e)
        else:
            eos_ids.add(e)

    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen.append(next_tok)
        inp = torch.tensor([[next_tok]], device=model.device, dtype=torch.long)
        out = model(input_ids=inp, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    return tok.decode(gen, skip_special_tokens=True).strip()


def main() -> None:
    t0 = time.time()
    print(f"[qwen35_probe] Loading {MODEL_ID} (BF16)...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    print(
        f"[qwen35_probe] Loaded in {time.time() - t0:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB"
    )

    results: dict[str, Any] = {"model_id": MODEL_ID, "svd": {}, "steering": {}, "zero_gdn_niah": []}

    # 1. Contrastive ΔS SVD spectra across the 3 standardized behaviors
    deltas: dict[str, dict[int, torch.Tensor]] = {}
    for name, pairs in [("json", JSON_PAIRS), ("antislop", ANTISLOP_PAIRS), ("bard", BARD_PAIRS)]:
        acc: dict[int, torch.Tensor] = {}
        for pos, neg in pairs:
            sp = capture_state(model, tok, pos)
            sn = capture_state(model, tok, neg)
            for lidx in sp:
                diff = sp[lidx] - sn[lidx]
                acc[lidx] = diff if lidx not in acc else acc[lidx] + diff
        delta = {lidx: v / len(pairs) for lidx, v in acc.items()}
        deltas[name] = delta
        spec = svd_spectrum(delta)
        results["svd"][name] = spec
        print(
            f"[SVD {name:8s}] layers={spec['n_gdn_layers']} shape={spec['state_shape']} | "
            f"r1={spec['mean_r1']*100:.1f}% | r2={spec['mean_r2']*100:.1f}% | "
            f"r4={spec['mean_r4']*100:.1f}% | r8={spec['mean_r8']*100:.1f}% | "
            f"r16={spec['mean_r16']*100:.1f}%"
        )

    # 2. Rank-4 ΔS steering on the same 3 unseen prompts
    r4_json = low_rank_approx(deltas["json"], rank=4)
    r4_bard = low_rank_approx(deltas["bard"], rank=4)
    r4_antislop = low_rank_approx(deltas["antislop"], rank=4)

    for label, prompt, ds_r4, alphas in [
        ("json_japan", "Give the key facts about Japan (capital, currency, continent, population).", r4_json, [0.0, 2.0, 4.0, 6.0]),
        ("bard_bridge", "Explain briefly how a suspension bridge holds up its deck.", r4_bard, [0.0, 2.0, 4.0]),
        ("antislop_rain", "Describe a rainy night at an old train station in 3 sentences.", r4_antislop, [0.0, 2.0, 4.0]),
    ]:
        results["steering"][label] = {}
        for a in alphas:
            out_txt = generate_with_delta_s(model, tok, prompt, ds_r4 if a > 0 else None, alpha=a, max_new_tokens=96)
            results["steering"][label][f"r4_a{a}"] = out_txt
            print(f"  [{label} r4_a{a}] {out_txt[:110]!r}")

    # 3. Zero-GDN-state ablation on RULER niah_single_2 @ 16k (n=3)
    samples = generate_ruler_dataset(["niah_single_2"], [16384], n_per_cell=3, seed=42)
    for s in samples:
        full_prompt = f"{s.context}\n\n{s.query}"
        pred_stock = generate_with_delta_s(model, tok, full_prompt, wipe_gdn=False, max_new_tokens=48)
        pred_zero = generate_with_delta_s(model, tok, full_prompt, wipe_gdn=True, max_new_tokens=48)
        g_stock = score_ruler_sample(s, pred_stock)
        g_zero = score_ruler_sample(s, pred_zero)
        row = {
            "sample_id": s.sample_id,
            "stock_score": g_stock["score"],
            "zero_gdn_score": g_zero["score"],
            "stock_pred": pred_stock[:80],
            "zero_gdn_pred": pred_zero[:80],
        }
        results["zero_gdn_niah"].append(row)
        print(f"  [NIAH16k {s.sample_id}] stock={g_stock['score']:.2f} zero_gdn={g_zero['score']:.2f}")

    out_path = REPO_ROOT / "results/paper_bench/qwen35_9b_gdn_probe.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[qwen35_probe] Done in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
