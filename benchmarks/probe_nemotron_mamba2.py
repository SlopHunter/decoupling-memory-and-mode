#!/usr/bin/env python3
"""benchmarks/probe_nemotron_mamba2.py — Fast 5-min Mamba-2 universality probe on NVIDIA-Nemotron-3-Nano-4B-BF16.

Tests whether our two core Gated DeltaNet discoveries generalize to Mamba-2 SSMs:
  1. Matrix-Valued Contrastive State Steering (ΔS = S_pos - S_neg):
     - Per-head SVD spectrum of Mamba-2 ssm_states [96, 80, 128] across ΔS_json, ΔS_antislop, ΔS_bard
     - Post-prefill injection (full & Rank-4) on unseen prompts (JSON format, anti-slop, bard voice)
  2. Zero-SSM-State Ablation on RULER niah_single_2 @ 16k (sequential vs. wipe Mamba-2 ssm_states
     post-prefill on a model with ONLY 4 attention layers out of 42!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.ruler_tasks import generate_ruler_dataset, score_ruler_sample

MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"

# Same 5-topic contrastive pairs used in Qwen4 multi-topic SVD experiments
JSON_PAIRS = [
    (
        '{"country": "France", "capital": "Paris", "currency": "Euro", "continent": "Europe"}',
        "France is a country in Europe. Its capital city is Paris, and its official currency is the Euro.",
    ),
    (
        '{"planet": "Mars", "moons": 2, "order_from_sun": 4, "type": "terrestrial"}',
        "Mars is the fourth planet from the Sun. It is a terrestrial planet with two small moons.",
    ),
    (
        '{"element": "Gold", "symbol": "Au", "atomic_number": 79, "category": "transition metal"}',
        "Gold is a transition metal with the chemical symbol Au and atomic number 79.",
    ),
    (
        '{"river": "Nile", "continent": "Africa", "length_km": 6650, "outflow": "Mediterranean Sea"}',
        "The Nile is a major river in Africa, roughly 6,650 kilometers long, flowing into the Mediterranean Sea.",
    ),
    (
        '{"instrument": "Violin", "family": "strings", "strings": 4, "tuning": ["G3", "D4", "A4", "E5"]}',
        "The violin is a four-stringed instrument in the string family, tuned to G3, D4, A4, and E5.",
    ),
]

ANTISLOP_PAIRS = [
    (
        "The harbor smelled of diesel and wet rope. Three trawlers banged against the rubber tires on pier four while a gull tore at a plastic bait bag.",
        "A tapestry of twilight unfolded over the whispering harbor, where the timeless symphony of waves danced in a poignant testament to maritime heritage—a breathtaking reminder of nature's quiet majesty.",
    ),
    (
        "The server fan whined at 90 percent load. Two capacitors on the power rail had bulged, leaving a faint burnt-resin smell inside the rack.",
        "In the humming cathedral of modern silicon, an intricate ballet of electrons surged forward—a stark testament to human ingenuity, weaving a digital symphony that echoed through the corridors of innovation.",
    ),
    (
        "She set the chipped mug on the formica table, wiped the coffee ring with her sleeve, and checked the bus schedule taped to the fridge.",
        "In a quiet, luminous moment of everyday grace, she gently cradled the weathered vessel, its delicate warmth weaving a tender tapestry of nostalgia—a silent testament to life's fleeting rhythms.",
    ),
    (
        "Rain hammered the tin awning. Water pooled in the rutted gravel outside the ticket booth, soaking through the postman's boots.",
        "The heavens wept a silver symphony upon the earth, each droplet a shimmering jewel cascading in a poetic testament to the tempest's raw, untamed majesty.",
    ),
    (
        "He tightened the axle nut with a 14mm wrench, spun the front wheel, and listened for the brake pad rub.",
        "With quiet mastery and deliberate grace, he embarked upon a timeless dance of precision and craft—each turn of the wrench a subtle testament to mechanical harmony.",
    ),
]

BARD_PAIRS = [
    (
        "Hark, good sir! Lo, yon iron bridge doth span the silver flood, its mighty cables taut as bowstrings against the tempest's wrath!",
        "The suspension bridge crosses the wide river using two steel towers and heavy main cables.",
    ),
    (
        "Prithee attend, gentle traveler, for the autumn wind doth whisper through the gilded boughs of this ancient wood!",
        "The autumn wind blows through the yellow leaves of the old forest.",
    ),
    (
        "Forsooth, what wondrous craft lies within this brazen timepiece, whose ticking gears measure out our fleeting mortal hours!",
        "The brass clock uses interlocking gears to keep accurate time.",
    ),
    (
        "Mark well mine utterance, noble friend: the northern star abideth steadfast above the dark and rolling sea!",
        "The North Star stays in a fixed position in the night sky above the ocean.",
    ),
    (
        "Behold the crimson dawn, which scattereth the shadows of night and waketh every slumbering hamlet to its daily toil!",
        "The red sunrise brightens the sky and wakes up the small towns below.",
    ),
]


def _get_ssm_states(cache) -> dict[int, torch.Tensor]:
    """Extract Mamba-2 recurrent states via transformers 5.x DynamicCache API."""
    out: dict[int, torch.Tensor] = {}
    n_layers = len(cache.layers) if hasattr(cache, "layers") else 0
    for idx in range(n_layers):
        try:
            st = cache.get_recurrent_state(idx)
        except (ValueError, IndexError, AttributeError):
            continue
        if st is not None and isinstance(st, torch.Tensor) and st.numel() > 0:
            if st.abs().sum().item() > 0:
                out[idx] = st.detach().float().clone()
    if not out:
        raise RuntimeError(f"No non-zero recurrent states found in {type(cache)} (n_layers={n_layers})")
    return out


@torch.no_grad()
def capture_state(model, tok, text: str) -> dict[int, torch.Tensor]:
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model(**enc, use_cache=True)
    return _get_ssm_states(out.past_key_values)


def svd_spectrum(delta_s: dict[int, torch.Tensor]) -> dict[str, Any]:
    """Compute per-head SVD energy fractions for rank 1, 2, 4, 8 across all Mamba-2 layers."""
    per_layer = {}
    r1_all, r2_all, r4_all, r8_all = [], [], [], []
    for lidx, mat in sorted(delta_s.items()):
        # mat shape: [1, n_heads, head_dim, state_size] -> [n_heads, head_dim, state_size]
        m = mat.squeeze(0).float().cuda()
        svals = torch.linalg.svdvals(m)  # [n_heads, min(hd, ss)]
        e = svals.pow(2)
        tot = e.sum(dim=-1).clamp_min(1e-12)
        f1 = (e[:, :1].sum(dim=-1) / tot).mean().item()
        f2 = (e[:, :2].sum(dim=-1) / tot).mean().item()
        f4 = (e[:, :4].sum(dim=-1) / tot).mean().item()
        f8 = (e[:, :8].sum(dim=-1) / tot).mean().item()
        per_layer[lidx] = {
            "frob": round(float(m.norm().item()), 3),
            "r1": round(f1, 4),
            "r4": round(f4, 4),
            "r8": round(f8, 4),
        }
        r1_all.append(f1)
        r2_all.append(f2)
        r4_all.append(f4)
        r8_all.append(f8)
    n = max(1, len(r1_all))
    return {
        "n_mamba_layers": n,
        "mean_r1": round(sum(r1_all) / n, 4),
        "mean_r2": round(sum(r2_all) / n, 4),
        "mean_r4": round(sum(r4_all) / n, 4),
        "mean_r8": round(sum(r8_all) / n, 4),
        "per_layer": per_layer,
    }


def low_rank_approx(delta_s: dict[int, torch.Tensor], rank: int) -> dict[int, torch.Tensor]:
    out = {}
    for lidx, mat in delta_s.items():
        m = mat.squeeze(0).float().cuda()
        U, S, Vh = torch.linalg.svd(m, full_matrices=False)
        approx = (U[:, :, :rank] * S[:, None, :rank]) @ Vh[:, :rank, :]
        out[lidx] = approx.unsqueeze(0).cpu()
    return out


@torch.no_grad()
def generate_with_delta_s(
    model,
    tok,
    prompt: str,
    delta_s: dict[int, torch.Tensor] | None = None,
    alpha: float = 0.0,
    max_new_tokens: int = 120,
    wipe_ssm: bool = False,
) -> str:
    msgs = [{"role": "user", "content": prompt}]
    try:
        text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        text_in = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text_in, return_tensors="pt").to(model.device)
    out = model(**enc, use_cache=True)
    cache = out.past_key_values

    if wipe_ssm and hasattr(cache, "layers"):
        for idx in range(len(cache.layers)):
            for getter in ("get_recurrent_state", "get_conv_state"):
                try:
                    st = getattr(cache, getter)(idx)
                except (ValueError, IndexError, AttributeError):
                    continue
                if st is not None and isinstance(st, torch.Tensor):
                    st.zero_()

    if delta_s is not None and alpha != 0.0 and hasattr(cache, "get_recurrent_state"):
        for lidx, ds in delta_s.items():
            try:
                st = cache.get_recurrent_state(lidx)
            except (ValueError, IndexError, AttributeError):
                continue
            if st is not None and isinstance(st, torch.Tensor):
                st.add_(ds.to(device=st.device, dtype=st.dtype), alpha=alpha)

    next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    gen = []
    for _ in range(max_new_tokens):
        if next_tok == tok.eos_token_id:
            break
        gen.append(next_tok)
        inp = torch.tensor([[next_tok]], device=model.device, dtype=torch.long)
        out = model(input_ids=inp, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
    return tok.decode(gen, skip_special_tokens=True).strip()


def main() -> None:
    t0 = time.time()
    print(f"[nemotron_probe] Loading {MODEL_ID}...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    print(f"[nemotron_probe] Loaded in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")

    results: dict[str, Any] = {"model_id": MODEL_ID, "svd": {}, "steering": {}, "zero_ssm_niah": []}

    # 1. Contrastive ΔS SVD spectra across 3 behaviors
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
            f"[SVD {name:8s}] layers={spec['n_mamba_layers']} | "
            f"r1={spec['mean_r1']*100:.1f}% | r2={spec['mean_r2']*100:.1f}% | "
            f"r4={spec['mean_r4']*100:.1f}% | r8={spec['mean_r8']*100:.1f}%"
        )

    # 2. Test Rank-4 ΔS steering on unseen prompts
    r4_json = low_rank_approx(deltas["json"], rank=4)
    r4_bard = low_rank_approx(deltas["bard"], rank=4)
    r4_antislop = low_rank_approx(deltas["antislop"], rank=4)

    for label, prompt, ds_full, ds_r4, alphas in [
        ("json_japan", "Give the key facts about Japan (capital, currency, continent, population).", deltas["json"], r4_json, [0.0, 2.0, 4.0, 6.0]),
        ("bard_bridge", "Explain briefly how a suspension bridge holds up its deck.", deltas["bard"], r4_bard, [0.0, 2.0, 4.0]),
        ("antislop_rain", "Describe a rainy night at an old train station in 3 sentences.", deltas["antislop"], r4_antislop, [0.0, 2.0, 4.0]),
    ]:
        results["steering"][label] = {}
        for a in alphas:
            out_txt = generate_with_delta_s(model, tok, prompt, ds_r4 if a > 0 else None, alpha=a, max_new_tokens=96)
            results["steering"][label][f"r4_a{a}"] = out_txt
            print(f"  [{label} r4_a{a}] {out_txt[:110]!r}")

    # 3. Zero-SSM-state ablation on RULER niah_single_2 @ 16k (n=3)
    samples = generate_ruler_dataset(["niah_single_2"], [16384], n_per_cell=3, seed=42)
    for s in samples:
        full_prompt = f"{s.context}\n\n{s.query}"
        pred_stock = generate_with_delta_s(model, tok, full_prompt, wipe_ssm=False, max_new_tokens=48)
        pred_zero = generate_with_delta_s(model, tok, full_prompt, wipe_ssm=True, max_new_tokens=48)
        g_stock = score_ruler_sample(s, pred_stock)
        g_zero = score_ruler_sample(s, pred_zero)
        row = {
            "sample_id": s.sample_id,
            "stock_score": g_stock["score"],
            "zero_ssm_score": g_zero["score"],
            "stock_pred": pred_stock[:80],
            "zero_ssm_pred": pred_zero[:80],
        }
        results["zero_ssm_niah"].append(row)
        print(f"  [NIAH16k {s.sample_id}] stock={g_stock['score']:.2f} zero_ssm={g_zero['score']:.2f}")

    out_path = REPO_ROOT / "results/paper_bench/nemotron_mamba2_probe.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[nemotron_probe] Done in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
