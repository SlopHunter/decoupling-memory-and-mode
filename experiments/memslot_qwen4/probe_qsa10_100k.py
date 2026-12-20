#!/usr/bin/env python3
"""probe_qsa10_100k.py — 10k -> 100k Token Capacity Sweep for Framed QSA-10 INT4-g64 Cartridges on Qwen4-35B-A3B-FP8.

Directly compares Qwen4's native top-2048 QSA sparse indexer against Gemma-4's G5 dense-global
capacity curve (which held ~25k cleanly and cliffed at 50k-75k due to softmax dilution).

Setup:
  - Haystack: real repo prose/code files (*.md, *.py from the repository root), independently chunked
    into ~1,600-tok chunks, encoded ONCE with throwaway QSA_SYS_HEADER sink, stored as packed INT4-g64.
  - 4 diverse needles (16 atomic sub-facts total) inserted at 0%, 33%, 66%, and 100% of the haystack:
      0%  : Technical vault (Maren Solberg / Rust / 8920 / amber-314)
      33% : Astronomy / history (Valdris Observatory / 1887 / Helena Lindstrom / 42 / VLD-904)
      66% : Legal / EBA clause (Clause 19.4 / $37.80 / 21:30 / Gareth Pendelton)
      100%: Biology / field note (2,840 meters / Nadia Okafor / 518 nm / Caldera Ridge)
  - Scales: 10k, 25k, 50k, 75k, 100k tokens (0 DeltaNet state!).
  - Also tests 100k abstention (unmounted Vault Zephyr-88) and logs L23/L31 indexer hit rates.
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
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,
    prepare_compression_groups,
)

from test_qsa10_kv_zeroshot import MODEL_ID
from test_qsa10_sink_framing import (
    encode_ids_qsa10,
    get_header_and_query_ids,
)

NEEDLES = [
    {
        "id": "N0_Maren",
        "pos_label": "0%",
        "text": (
            "Vault Kestrel-42: lead is Maren Solberg, primary language Rust, "
            "staging port 8920, deployment codeword amber-314.\n\n"
        ),
        "question": "For Vault Kestrel-42, what are the lead, primary language, staging port, and deployment codeword?",
        "facts": [
            ("lead", ["maren solberg"]),
            ("lang", ["rust"]),
            ("port", ["8920"]),
            ("codeword", ["amber-314"]),
        ],
    },
    {
        "id": "N1_Valdris",
        "pos_label": "33%",
        "text": (
            "The Valdris Observatory was founded in 1887 on Mount Korvath by astronomer "
            "Helena Lindstrom; its brass refractor had an aperture of 42 centimeters and its catalog code is VLD-904.\n\n"
        ),
        "question": "When was the Valdris Observatory founded, by whom, what was its refractor aperture, and what is its catalog code?",
        "facts": [
            ("year", ["1887"]),
            ("founder", ["helena lindstrom"]),
            ("aperture", ["42"]),
            ("code", ["vld-904"]),
        ],
    },
    {
        "id": "N2_Halcyon",
        "pos_label": "66%",
        "text": (
            "Under Clause 19.4 of the Port Halcyon Dockworkers Agreement 2025, the night-shift meal "
            "allowance is $37.80 per shift, payable after 21:30 hours, and the nominated union delegate is Gareth Pendelton.\n\n"
        ),
        "question": "Under the Port Halcyon Dockworkers Agreement 2025, which clause sets the night-shift meal allowance, how much is it, after what time is it payable, and who is the nominated union delegate?",
        "facts": [
            ("clause", ["19.4"]),
            ("amount", ["37.80"]),
            ("time", ["21:30"]),
            ("delegate", ["gareth pendelton"]),
        ],
    },
    {
        "id": "N3_Moss",
        "pos_label": "100%",
        "text": (
            "Specimen B-712 (Luminous Moss of Caldera Ridge) was collected at elevation 2,840 meters "
            "by Dr. Nadia Okafor; its peak bioluminescence wavelength is 518 nanometers.\n\n"
        ),
        "question": "Where was Specimen B-712 collected, at what elevation, by whom, and what is its peak bioluminescence wavelength?",
        "facts": [
            ("site", ["caldera ridge"]),
            ("elev", ["2,840", "2840"]),
            ("collector", ["nadia okafor"]),
            ("wavelength", ["518"]),
        ],
    },
]

SCALES = [10_000, 25_000, 50_000, 75_000, 100_000]


def pack_int4_g64(x: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize tensor to int8 in [-7, 7] + fp16 per-group scales, moved to CPU for compact storage."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, group_size)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0).to(torch.int8)
    return q.reshape(orig_shape).cpu(), scale.reshape(*orig_shape[:-1], orig_shape[-1] // group_size).to(torch.float16).cpu()


def unpack_int4_g64(q: torch.Tensor, scale: torch.Tensor, device: torch.device, dtype: torch.dtype, group_size: int = 64) -> torch.Tensor:
    """Dequantize packed int8 [-7, 7] + fp16 scales onto GPU."""
    qf = q.to(device=device, dtype=dtype).reshape(*q.shape[:-1], -1, group_size)
    sf = scale.to(device=device, dtype=dtype).unsqueeze(-1)
    return (qf * sf).reshape(q.shape)


@torch.no_grad()
def encode_packed_chunk(
    lm,
    seq_ids: list[int],
    qsa_layers: list[int],
    drop_prefix: int = 0,
) -> tuple[dict[int, dict[str, object]], int]:
    """Encode token IDs and pack K/V to INT4-g64 + idx_k to BF16 on CPU."""
    raw, n_tok = encode_ids_qsa10(lm, seq_ids, qsa_layers, drop_prefix=drop_prefix)
    packed: dict[int, dict[str, object]] = {}
    for lidx in qsa_layers:
        kq, ks = pack_int4_g64(raw[lidx]["k"], group_size=64)
        vq, vs = pack_int4_g64(raw[lidx]["v"], group_size=64)
        packed[lidx] = {
            "kq": kq,
            "ks": ks,
            "vq": vq,
            "vs": vs,
            "idx_k": raw[lidx]["idx_k"].cpu(),
        }
    return packed, n_tok


@torch.no_grad()
def build_qsa10_cache_from_packed(
    lm,
    packed_chunks: list[dict[int, dict[str, object]]],
    qsa_layers: list[int],
) -> tuple[DynamicCache, int]:
    """Unpack INT4-g64 chunks onto GPU, apply k_norm + RoPE, build compressed indexer states,
    and populate ONLY the 10 QSA layers (0 DeltaNet state).
    """
    device = torch.device("cuda")
    dtype = torch.bfloat16

    M = sum(ch[qsa_layers[0]]["kq"].shape[1] for ch in packed_chunks)
    pos_ids = torch.arange(M, device=device, dtype=torch.long).view(1, 1, M).expand(3, 1, M)
    dummy = torch.empty((1, M, lm.config.hidden_size), device=device, dtype=dtype)
    cos, sin = lm.rotary_emb(dummy, pos_ids)
    rope_dim = cos.shape[-1]
    comp_mask = torch.arange(0, M + 1, device=device, dtype=torch.long).unsqueeze(0)

    cache = DynamicCache(config=lm.config)
    for lidx in qsa_layers:
        attn = lm.layers[lidx].self_attn
        indexer = attn.indexer

        k_raw = torch.cat(
            [unpack_int4_g64(ch[lidx]["kq"], ch[lidx]["ks"], device, dtype) for ch in packed_chunks],
            dim=1,
        )
        v_raw = torch.cat(
            [unpack_int4_g64(ch[lidx]["vq"], ch[lidx]["vs"], device, dtype) for ch in packed_chunks],
            dim=1,
        )
        ik = torch.cat([ch[lidx]["idx_k"] for ch in packed_chunks], dim=1).to(device=device, dtype=dtype)

        k_states = attn.k_norm(k_raw).transpose(1, 2)
        k_states = apply_rotary_pos_emb(k_states, cos=cos, sin=sin, unsqueeze_dim=1)
        v_states = v_raw.transpose(1, 2)
        cache.update(k_states, v_states, lidx)

        states = torch.cat((ik, cos, sin), dim=-1)
        groups, tail = prepare_compression_groups(
            states, comp_mask, group_size=indexer.compress_ratio, tail=None
        )
        keys, cos_g, sin_g = groups.split([indexer.index_head_dim, rope_dim, rope_dim], dim=-1)
        k_comp = indexer.k_layernorm(keys.float().mean(dim=2).to(ik.dtype))
        k_comp = apply_rotary_pos_emb(
            k_comp.unsqueeze(2), cos=cos_g[:, :, 0], sin=sin_g[:, :, 0], unsqueeze_dim=2
        ).squeeze(2)
        cache.update_compressed_states(
            k_comp,
            lidx,
            comp_mask,
            M,
            group_size=indexer.compress_ratio,
            tail=tail,
            groups=groups,
        )

    return cache, M


def collect_repo_haystack_chunks(tok, target_tokens: int = 105_000, chunk_toks: int = 1600) -> list[list[int]]:
    """Collect real prose/code files from the repository root and split into ~chunk_toks token chunks."""
    candidates: list[Path] = []
    for ext in ("*.md", "*.py"):
        for p in sorted(ROOT.glob(ext)):
            if p.is_file() and p.stat().st_size >= 1500:
                candidates.append(p)
        for sub in ("notes", "experiments/memslot", "experiments/memslot_gemma4", "src"):
            sp = ROOT / sub
            if sp.is_dir():
                for p in sorted(sp.glob(ext)):
                    if p.is_file() and p.stat().st_size >= 1500:
                        candidates.append(p)

    # Deduplicate while preserving deterministic order
    seen = set()
    files = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            files.append(p)

    chunks: list[list[int]] = []
    total = 0
    for p in files:
        try:
            txt = p.read_text(errors="ignore")
        except Exception:
            continue
        ids = tok(f"\n### FILE: {p.name}\n{txt}\n", add_special_tokens=False).input_ids
        for i in range(0, len(ids), chunk_toks):
            sl = ids[i : i + chunk_toks]
            if len(sl) < 256:
                continue
            chunks.append(sl)
            total += len(sl)
            if total >= target_tokens:
                return chunks
    return chunks


@torch.no_grad()
def query_qsa10_cache(
    lm,
    lm_head,
    tok,
    packed_chunks: list[dict[int, dict[str, object]]],
    qsa_layers: list[int],
    user_prompt: str,
    max_new: int = 96,
    record_indexer_layers: list[int] = (23, 31),
) -> tuple[str, dict[str, float], dict[int, list[int]]]:
    t_m0 = time.time()
    cache, M = build_qsa10_cache_from_packed(lm, packed_chunks, qsa_layers)
    torch.cuda.synchronize()
    mount_ms = (time.time() - t_m0) * 1000.0

    _, q_suffix_ids = get_header_and_query_ids(tok, user_prompt, reasoning_effort="off")
    q_ids = torch.tensor([q_suffix_ids], device="cuda", dtype=torch.long)
    Q = q_ids.shape[1]

    idx_selected: dict[int, list[int]] = {}
    handles = []
    for lidx in record_indexer_layers:
        def make_hook(li: int):
            def hook(_m, _args, output):
                if li not in idx_selected:
                    idx_selected[li] = output[0, -1].detach().cpu().tolist()
            return hook
        handles.append(lm.layers[lidx].self_attn.indexer.register_forward_hook(make_hook(lidx)))

    t_p0 = time.time()
    try:
        pos_ids = torch.arange(M, M + Q, device="cuda", dtype=torch.long).unsqueeze(0)
        out = lm(input_ids=q_ids, position_ids=pos_ids, cache=cache, use_cache=True)
    finally:
        for h in handles:
            h.remove()
    torch.cuda.synchronize()
    prefill_ms = (time.time() - t_p0) * 1000.0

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
    t_d0 = time.time()
    for step in range(1, max_new):
        if gen[-1] in stop_ids:
            break
        cur_pos = torch.tensor([[M + Q + step - 1]], device="cuda", dtype=torch.long)
        out = lm(input_ids=nxt, position_ids=cur_pos, cache=past, use_cache=True)
        past = out.cache
        nxt = lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nxt.item())
    torch.cuda.synchronize()
    decode_s = max(time.time() - t_d0, 1e-6)
    n_gen = len(gen)
    tok_s = max(n_gen - 1, 1) / decode_s

    if gen and gen[-1] in stop_ids:
        gen = gen[:-1]

    del cache, past
    torch.cuda.empty_cache()

    metrics = {
        "M": M,
        "mount_ms": mount_ms,
        "prefill_ms": prefill_ms,
        "decode_tok_s": tok_s,
        "gen_tok": n_gen,
    }
    return tok.decode(gen, skip_special_tokens=False), metrics, idx_selected


def score_answer(ans: str, facts: list[tuple[str, list[str]]]) -> tuple[int, list[str]]:
    al = ans.lower()
    hits = 0
    missed = []
    for fname, alts in facts:
        if any(a in al for a in alts):
            hits += 1
        else:
            missed.append(fname)
    return hits, missed




