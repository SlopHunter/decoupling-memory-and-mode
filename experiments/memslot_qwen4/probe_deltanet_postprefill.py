#!/usr/bin/env python3
"""probe_deltanet_postprefill.py — Test Post-Prefill Additive DeltaNet Style Injection (S_query + α * S_style)
with Open-Assistant Style Encoding (NO trailing <|im_end|>!).

Fixes the turn-boundary forget-gate flush observed in probe_deltanet_style.py:
  1. Style exemplars are encoded as an open assistant continuation (no trailing <|im_end|>),
     keeping S_style fresh in the active-assistant-generation subspace.
  2. Style states are added to S_query RIGHT AFTER query prefill (before token 1 of decode):
       S_post[l] = S_query[l] + Σ α_i * S_style_i[l]
     bypassing the <|im_end|><|im_start|> turn-boundary forget gate completely!

Tests:
  1. Strength dial (α * S_noir and α * S_bard for α in {0.0, 0.25, 0.5, 1.0, 1.5})
  2. Zero-cost linear style blends (0.5*noir + 0.5*bard, 0.5*noir + 0.5*dry, etc.)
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
from probe_deltanet_style import blend_style_states

OPEN_ASSISTANT_STYLES = {
    "noir": (
        "Listen pal, the rain came down like a cheap alibi, washing the neon red off the wet asphalt. "
        "I lit a crumpled smoke, tipped my fedora back, and stared at the cold numbers on the ledger. "
        "Numbers don't lie, sweetheart—people do. Every slick operator and brass-knuckle suit in this crooked town "
        "wants a cut, and the fine print is where they bury the bodies. You want the straight dope? "
        "Keep your coat on, pour yourself two fingers of rye, and listen close, because the street remembers "
        "every dirty secret the big shots try to sweep under the rug. Two bucks says the whole racket folds before midnight."
    ),
    "bard": (
        "Hark, gentle friend, and lend thy attentive ear to the noble chronicle set before thee! "
        "Forsooth, what wondrous wisdom doth lie within these parchment scrolls, far richer than gold of Ophir! "
        "Mark well mine utterance, good sir, for the ink hath scarcely dried upon the royal ledger, "
        "and whoso heedeth not the letter thereof shall find himself adrift upon a tempestuous sea. "
        "Therefore let us speak with stately grace, as players upon the Globe's bright stage, "
        "declaring all truth in measured Elizabethan tongue, prithee attend!"
    ),
    "dry": (
        "Rate: 5.0% (Jul 2023). Hours: 76/fortnight, 06:00-19:00 Mon-Fri. Leave: 10d/yr. "
        "Super: +2% matched. Expiry: 3yr post-registration. Parental: 12wk full / 24wk half. "
        "No preamble. No filler. Facts only. Numbers first. Clauses inline. End immediately."
    ),
}


@torch.no_grad()
def encode_open_assistant_style(
    lm,
    tok,
    style_text: str,
    linear_layers: list[int],
) -> dict[int, torch.Tensor]:
    """Encode an open assistant continuation (ending mid-voice, NO <|im_end|>) and extract the 30 DeltaNet S matrices."""
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": "Speak in your natural voice."}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    if not isinstance(prefix, list):
        prefix = prefix["input_ids"]
    body = tok(style_text, add_special_tokens=False).input_ids
    ids_t = torch.tensor([prefix + body], device="cuda", dtype=torch.long)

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


def add_deltanet_postprefill(cache: DynamicCache, style_state: dict[int, torch.Tensor] | None):
    """Add `style_state` onto the live post-prefill DeltaNet recurrent states in-place (<0.5 ms)."""
    if style_state is None:
        return
    for lidx, s_delta in style_state.items():
        cur = cache.get_recurrent_state(lidx, state_idx=0)
        assert cur is not None, f"Post-prefill DeltaNet state missing at L{lidx}"
        cur.add_(s_delta)


@torch.no_grad()
def generate_postprefill(
    lm,
    lm_head,
    tok,
    user_prompt: str,
    style_state: dict[int, torch.Tensor] | None = None,
    qsa_chunks: list[dict[int, dict[str, torch.Tensor]]] | None = None,
    qsa_layers: list[int] | None = None,
    quant_int4: bool = True,
    max_new: int = 110,
) -> tuple[str, float]:
    """Prefill query normally (with optional QSA-10 cartridge), then add `style_state` to the 30 DeltaNet
    recurrent states RIGHT AFTER prefill (bypassing turn-boundary decay!), and decode greedily.
    Note: first token is generated AFTER adding style_state? Wait: prefill's last token already produced
    token 0's logits BEFORE post-prefill add! So we run the last prompt token (`</think>`) AFTER adding
    style_state so EVEN TOKEN 0 sees `S_query + α * S_style`!
    """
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

    # Split query into prefix (up to `<think>`) and final token (`</think>`) so even token 0 sees S_style!
    q_prefix = torch.tensor([q_ids_list[:-1]], device="cuda", dtype=torch.long)
    q_last = torch.tensor([[q_ids_list[-1]]], device="cuda", dtype=torch.long)
    Qp = q_prefix.shape[1]

    pos_p = torch.arange(M, M + Qp, device="cuda", dtype=torch.long).unsqueeze(0)
    out = lm(input_ids=q_prefix, position_ids=pos_p, cache=cache, use_cache=True)
    past = out.cache

    t_inj0 = time.time()
    add_deltanet_postprefill(past, style_state)
    inj_ms = (time.time() - t_inj0) * 1000.0

    # Now step final prompt token (`</think>`) WITH S_query + α * S_style active!
    pos_last = torch.tensor([[M + Qp]], device="cuda", dtype=torch.long)
    out = lm(input_ids=q_last, position_ids=pos_last, cache=past, use_cache=True)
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
    Q = Qp + 1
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




