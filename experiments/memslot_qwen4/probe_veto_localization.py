#!/usr/bin/env python3
"""probe_veto_localization.py — Pinpoint the L12..L26 DeltaNet False-Abstention Veto on N3_Moss (103k).

Runs ONE 103k stock prefill (identical to probe_mechanistic_why.py), snapshots all 30 DeltaNet states,
and runs fast (~2s each) surgical interventions on N3_Moss:
  1. Sub-band zeroing inside L12..26: L12..14, L16..18, L20..22, L24..26 (and pairwise halves)
  2. Leave-one-out (zero ONLY single layer L_i) & Keep-one-in (zero all of L12..26 EXCEPT L_i)
  3. Fine-grained rec_scale sweep on L12..26 ONLY: {0.50, 0.25, 0.15, 0.10, 0.05, 0.02, 0.0}
  4. Residual-stream logit-lens of Delta_h = h_stock - h_zero_mid at L26 and L39
  5. Verify minimal culprit mask across ALL 4 needles (N0..N3) + True Abstention (Zephyr-88)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "experiments" / "memslot_qwen4"))

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache

from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import get_header_and_query_ids
from probe_qsa10_100k import NEEDLES, score_answer
from probe_qsa10_500k import collect_500k_haystack_chunks
from probe_qsa10_500k_vs_default import snapshot_linear_states
from probe_mechanistic_why import restore_with_deltanet_mask, run_probe_with_telemetry

OUT_JSON = ROOT / "results" / "qwen4_veto_localization.json"

ABSTENTION_Q = (
    "What is the clearance level and vault code for Vault Zephyr-88 in the context? "
    "If not present, say so clearly."
)


def restore_with_layer_scale(
    cache: DynamicCache,
    M: int,
    qsa_layers: list[int],
    num_layers: int,
    linear_snap: dict[int, dict],
    scaled_layers: set[int],
    rec_scale: float,
    zero_conv_layers: set[int] | None = None,
):
    """Restore QSA-10 to exact 103k prefix; scale recurrent_states by rec_scale ONLY on scaled_layers."""
    qsa_set = set(qsa_layers)
    zero_conv_layers = zero_conv_layers or set()
    n_groups = M // 4
    for lidx in range(num_layers):
        lay = cache.layers[lidx]
        if lidx in qsa_set:
            lay.keys = lay.keys[:, :, :M, :]
            lay.values = lay.values[:, :, :M, :]
            if "indexer" in lay.compressed_states:
                lay.compressed_states["indexer"] = lay.compressed_states["indexer"][:, :n_groups, :]
            if "indexer" in lay.compression_tails:
                lay.compression_tails["indexer"].zero_()
            lay.compression_history.clear()
        else:
            s = linear_snap[lidx]
            scale = rec_scale if lidx in scaled_layers else 1.0
            for k, v in s["conv"].items():
                if v is not None and lay.conv_states.get(k) is not None:
                    if lidx in zero_conv_layers:
                        lay.conv_states[k].zero_()
                    else:
                        lay.conv_states[k].copy_(v)
            for k, v in s["rec"].items():
                if v is not None and lay.recurrent_states.get(k) is not None:
                    lay.recurrent_states[k].copy_(v * scale)
            if s["cum"] is not None and lay.cumulative_length_linear is not None:
                lay.cumulative_length_linear.copy_(s["cum"])
            if hasattr(lay, "has_previous_state"):
                lay.has_previous_state[0] = True


@torch.no_grad()
def capture_last_token_residuals(
    lm,
    tok,
    cache: DynamicCache,
    M: int,
    user_prompt: str,
    probe_layers: list[int],
) -> dict[int, torch.Tensor]:
    """Run query prefill only (no decode) and capture last-token hidden state after each layer in probe_layers."""
    _, q_suf = get_header_and_query_ids(tok, user_prompt, reasoning_effort="off")
    q_ids = torch.tensor([q_suf], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]
    captured: dict[int, torch.Tensor] = {}
    handles = []

    for lidx in probe_layers:
        def mk(li):
            def hk(_m, _a, out):
                t = out[0] if isinstance(out, tuple) else out
                captured[li] = t[0, -1].detach().float().clone()
            return hk
        handles.append(lm.layers[lidx].register_forward_hook(mk(lidx)))

    pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
    try:
        out = lm(input_ids=q_ids, position_ids=pos_ids, cache=cache, use_cache=True)
        captured["final"] = out.last_hidden_state[0, -1].detach().float().clone()
    finally:
        for h in handles:
            h.remove()
    return captured


def logit_lens_topk(lm, lm_head, tok, vec: torch.Tensor, k: int = 12) -> dict:
    """Project a residual/delta vector through final norm (optional) + lm_head."""
    with torch.no_grad():
        # Raw unembedding projection (linear, preserves sign of delta!)
        w = lm_head.weight.float()  # [V, D]
        logits = torch.matmul(w, vec.to(w.device))
        top_pos = torch.topk(logits, k)
        top_neg = torch.topk(-logits, k)
        return {
            "norm": round(float(vec.norm().item()), 3),
            "top_pos": [(tok.decode([int(i)]), round(float(v), 3)) for v, i in zip(top_pos.values, top_pos.indices)],
            "top_neg": [(tok.decode([int(i)]), round(-float(v), 3)) for v, i in zip(top_neg.values, top_neg.indices)],
        }




