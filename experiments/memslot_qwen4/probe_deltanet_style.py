#!/usr/bin/env python3
"""probe_deltanet_style.py — Test Qwen4's 30 Gated DeltaNet Recurrent States as an Orthogonal,
Linearly-Dialable & Blendable Style Lane (`α * S_style`, `α1 * S_A + α2 * S_B`) Composed with QSA-10 Cartridges.

Key property:
  Each of the 30 Gated DeltaNet layers holds a fixed-size associative-memory matrix S [1, 32, 128, 128]
  (~63 MB FP32 total across all 30 layers). When we encode a style exemplar and DISCARD all 10 QSA KV states
  and all conv_states, ONLY the 30 recurrent matrices S_style remain.

Tests:
  1. Pure Strength Dial: α * S_noir for α in {0.0, 0.5, 1.0, 1.5, 2.0} (zero QSA tokens, 0 conv_state)
  2. Zero-Cost Linear Style Blending (no re-encoding!):
       - S_noir (1.0), S_bard (1.0), S_dry (1.0)
       - 0.7 * S_noir + 0.7 * S_bard
       - 0.8 * S_noir + 0.8 * S_dry
       - 1.0 * S_noir - 0.5 * S_dry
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

from test_qsa10_kv_zeroshot import EBA_QA, MODEL_ID, build_qsa10_cache, chunk_markdown_paragraphs
from test_qsa10_sink_framing import encode_chunk_with_sink, encode_ids_qsa10, get_header_and_query_ids

STYLE_EXEMPLARS = {
    "noir": (
        "Adopt a hardboiled 1940s noir detective voice in all answers: cynical, world-weary, "
        "short punchy sentences, rain-slicked metaphors, first-person gumshoe cadence.\n\n"
        "The rain came down like a cheap alibi, washing the neon red off the asphalt. "
        "I lit a crumpled smoke and stared at the ledger. Numbers don't lie, pal—people do. "
        "Every dame, every boss, every brass-knuckle bureaucrat in this town wants a cut, "
        "and the fine print is where they bury the bodies. You want the truth? Pull up a chair, "
        "keep your coat on, and listen close. The street remembers what the suits try to forget. "
        "Two bucks says the whole racket folds before midnight, and I'm the sap left holding the tab."
    ),
    "bard": (
        "Speak solely in Shakespearean Early Modern English verse-prose: use 'thou', 'thee', 'thy', "
        "'doth', 'hath', 'hark', 'forsooth', and theatrical Elizabethan cadence in every answer.\n\n"
        "Hark, gentle friend, and lend thy attentive ear to the chronicle set before thee! "
        "Forsooth, what wisdom doth lie within these parchment scrolls, more precious than gold of Ophir? "
        "Mark well the decree, for the ink hath scarcely dried upon the royal ledger, and whoso heedeth "
        "not the letter thereof shall find himself adrift upon a tempestuous sea. Speak plainly yet with "
        "noble grace, as players upon the Globe's bright stage, declaring truth in measured Elizabethan tongue."
    ),
    "dry": (
        "Adopt an ultra-terse, dry, telegraphic register. Zero filler, zero preamble, zero hedging, "
        "zero pleasantries. State only bare facts in the fewest words possible.\n\n"
        "Status: nominal. Output: compressed. Rules: no introductions, no apologies, no filler adjectives, "
        "no closing remarks. Numbers first. Clauses cited inline. Maximum brevity. "
        "Example: 'Rate: 4.2%. Effective: 1 Jan. Cap: $500.' Never pad. Never speculate. Stop immediately once answered."
    ),
}

NEUTRAL_PROMPTS = [
    ("Fridge", "Explain how a refrigerator keeps food cold in 3 short sentences."),
    ("Station", "Describe a rainy Tuesday morning at a commuter train station in 3 short sentences."),
]


@torch.no_grad()
def encode_deltanet_style_state(
    lm,
    tok,
    style_text: str,
    linear_layers: list[int],
) -> dict[int, torch.Tensor]:
    """Encode a style exemplar and extract ONLY the 30 DeltaNet recurrent state matrices S [1, 32, 128, 128].
    Discards all QSA KV states and all conv_states!
    """
    ids = tok.apply_chat_template(
        [{"role": "system", "content": style_text}],
        tokenize=True,
        add_generation_prompt=False,
        reasoning_effort="off",
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    ids_t = torch.tensor([ids], device="cuda", dtype=torch.long)
    cache = DynamicCache(config=lm.config)
    out = lm(input_ids=ids_t, cache=cache, use_cache=True)
    past = out.cache

    state_dict: dict[int, torch.Tensor] = {}
    for lidx in linear_layers:
        s = past.get_recurrent_state(lidx, state_idx=0)
        state_dict[lidx] = s.detach().clone()
    del cache, past, out
    torch.cuda.empty_cache()
    return state_dict


def blend_style_states(
    terms: list[tuple[float, dict[int, torch.Tensor]]],
    linear_layers: list[int],
) -> dict[int, torch.Tensor] | None:
    """Compute linear combination Σ α_i * S_i across all 30 DeltaNet layers (<1 ms, zero forward passes!)."""
    active = [(a, s) for a, s in terms if a != 0.0]
    if not active:
        return None
    blended: dict[int, torch.Tensor] = {}
    for lidx in linear_layers:
        acc = active[0][0] * active[0][1][lidx]
        for a, s in active[1:]:
            acc = acc + a * s[lidx]
        blended[lidx] = acc
    return blended


def inject_deltanet_state(cache: DynamicCache, style_state: dict[int, torch.Tensor] | None):
    """Inject pre-computed/blended DeltaNet recurrent matrices into a DynamicCache (conv_states stay empty!)."""
    if style_state is None:
        return
    for lidx, s in style_state.items():
        cache.update_recurrent_state(s.clone(), lidx)
        cache.layers[lidx].has_previous_state[0] = True
        assert cache.get_recurrent_state(lidx, 0) is not None, f"Failed to activate DeltaNet state at L{lidx}"


@torch.no_grad()
def generate_with_deltanet_and_qsa(
    lm,
    lm_head,
    tok,
    user_prompt: str,
    style_state: dict[int, torch.Tensor] | None = None,
    qsa_chunks: list[dict[int, dict[str, torch.Tensor]]] | None = None,
    qsa_layers: list[int] | None = None,
    quant_int4: bool = True,
    max_new: int = 120,
) -> tuple[str, float]:
    """Generate with optional QSA-10 cartridge in 10 QSA layers AND optional DeltaNet style state in 30 linear layers."""
    if qsa_chunks is not None and qsa_layers is not None:
        cache, M = build_qsa10_cache(lm, qsa_chunks, qsa_layers, quant_int4=quant_int4)
        _, q_ids_list = get_header_and_query_ids(tok, user_prompt, reasoning_effort="off")
    else:
        cache = DynamicCache(config=lm.config)
        M = 0
        q_ids_list = tok.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": user_prompt},
            ],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
        )
        if not isinstance(q_ids_list, list):
            q_ids_list = q_ids_list["input_ids"]

    t_inj0 = time.time()
    inject_deltanet_state(cache, style_state)
    inj_ms = (time.time() - t_inj0) * 1000.0

    q_ids = torch.tensor([q_ids_list], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]
    pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)

    out = lm(input_ids=q_ids, position_ids=pos_ids, cache=cache, use_cache=True)
    past = out.cache
    nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)

    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        stop_ids.add(im_end)

    gen = [nxt.item()]
    for step in range(1, max_new):
        if gen[-1] in stop_ids:
            break
        cur_pos = torch.tensor([[M + Q + step - 1]], device="cuda", dtype=torch.long)
        out = lm(input_ids=nxt, position_ids=cur_pos, cache=past, use_cache=True)
        past = out.cache
        nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())

    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]
    del cache, past, out
    return tok.decode(gen, skip_special_tokens=False), inj_ms




