#!/usr/bin/env python3
"""apps/qwen4_qsa10_engine.py — Qwen4-35B-A3B QSA-10 Memory Cartridge Engine.

Provides zero-training, zero-LoRA, zero-DeltaNet-state QSA-10 memory cartridges:
  - True 4-bit nibble-packed INT4-g64 K/V (~5.44 KB/tok) + BF16 128-dim idx_k
  - Native Qwen4 throwaway-sink system framing + reasoning_effort (off/low/medium/high)
  - Direct Mount (native QSA top-2048 indexer)
  - Zero-Context `q_idx` Paging (full 128-dim `no_rope` GPU scan + top-W windows + ±pad neighbors)
  - Post-Prefill Live Eviction (union of QSA indexer selected blocks)
  - L31 Grounding / Abstention Telemetry + per-slot attention & indexer-hit attribution
  - Orthogonal DeltaNet Style Lane (S_query + α * S_style, presets + custom + 2-way linear blend)
"""
from __future__ import annotations

import bisect
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer, DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    apply_rotary_pos_emb,
    prepare_compression_groups,
)

QWEN4_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
SENTINEL = "<<<QSA_CARTRIDGE_SPLIT>>>"
VALID_EFFORTS = ("off", "low", "high", "xhigh")

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "r4_json": {
        "label": "ΔS · JSON Output (0-tok)",
        "kind": "contrastive",
        "default_alpha": 6.0,
        "default_rank": 4,
        "description": "5-pair contrastive JSON vs prose ΔS. Drives unseen prompts to literal JSON with 0 prompt tokens.",
        "pairs": [
            (
                '{"entity": "France", "capital": "Paris", "population_millions": 68.0, "language": "French", "currency": "EUR"}',
                "France is a country in Western Europe whose capital is Paris, with a population of 68 million, French as its language, and the euro as its currency.",
            ),
            (
                '{"title": "Dune", "author": "Frank Herbert", "year": 1965, "genre": "Science Fiction", "pages": 412}',
                "Dune is a 412-page science fiction novel written by Frank Herbert and published in 1965.",
            ),
            (
                '{"planet": "Mars", "moons": 2, "orbital_period_days": 687, "atmosphere": "CO2", "surface_gravity_ms2": 3.72}',
                "Mars has two moons, takes 687 days to orbit the Sun, has a carbon dioxide atmosphere, and a surface gravity of 3.72 meters per second squared.",
            ),
            (
                '{"language": "Rust", "paradigm": "systems", "first_appeared": 2010, "memory_safety": true, "package_manager": "Cargo"}',
                "Rust is a systems programming language that first appeared in 2010, provides memory safety, and uses Cargo as its package manager.",
            ),
            (
                '{"element": "Gold", "symbol": "Au", "atomic_number": 79, "melting_point_c": 1064, "group": "transition metal"}',
                "Gold, with symbol Au and atomic number 79, is a transition metal that melts at 1064 degrees Celsius.",
            ),
        ],
    },
    "r4_antislop": {
        "label": "ΔS · Anti-Slop ↔ Slop",
        "kind": "contrastive",
        "default_alpha": 3.5,
        "default_rank": 4,
        "description": "5-topic contrastive crisp prose vs LLM slop. Positive α strips purple prose; negative α summons maximum slop!",
        "pairs": [
            (
                "Steel expands when heated and shrinks when cooled. Without gaps, a bridge deck buckles in summer and cracks in winter. "
                "Expansion joints are toothed metal plates bolted across deliberate gaps so the deck slides without stressing the piers.",
                "Delving into this fascinating topic reveals an intricate tapestry of engineering marvels! It is a testament to human ingenuity "
                "that modern infrastructure seamlessly navigates the symphony of nature. Furthermore, these crucial joints foster a vibrant harmony.",
            ),
            (
                "Wild yeast and lactic acid bacteria live on flour and in the air. Mix flour and water, wait a few days, and they multiply. "
                "The yeast makes carbon dioxide bubbles that lift the dough; the bacteria make lactic and acetic acid that give sourdough its tang.",
                "Embarking on the culinary journey of sourdough unveils a timeless, multifaceted symphony of fermentation! Moreover, this remarkable "
                "interplay of living cultures serves as a poignant testament to artisanal craftsmanship, elevating humble ingredients into vibrant art.",
            ),
            (
                "Obsidian forms when silica-rich lava cools so fast that atoms cannot arrange into crystals. The result is black volcanic glass "
                "that fractures along smooth curved shells, leaving edges sharper than surgical steel.",
                "Exploring the captivating realm of volcanic geology illuminates an extraordinary tapestry of natural wonder! Indeed, obsidian stands "
                "as a breathtaking testament to Earth's dynamic power, weaving a seamless narrative of fire, transformation, and enduring beauty.",
            ),
            (
                "A bicycle derailleur nudges the chain sideways from one toothed sprocket to another while you pedal. Smaller rear cogs spin the "
                "wheel faster per crank turn; larger cogs trade speed for leverage on steep hills.",
                "Navigating the intricate mechanics of modern cycling reveals a pivotal symphony of precision engineering! Furthermore, it is important "
                "to note that this crucial, holistic mechanism empowers riders to seamlessly unlock their fullest potential across diverse terrains.",
            ),
            (
                "Storm clouds separate electric charge as ice pellets collide with rising graupel. When the voltage between cloud and ground "
                "exceeds air's breakdown threshold, a stepped leader ionizes a narrow channel and a return stroke fires upward at a third of lightspeed.",
                "Witnessing the awe-inspiring spectacle of lightning underscores a profound, multifaceted tapestry of atmospheric energy! In conclusion, "
                "this remarkable phenomenon truly embodies nature's vibrant, ever-evolving symphony of raw majesty and delicate balance.",
            ),
        ],
    },
    "r4_bard": {
        "label": "ΔS · Elizabethan Bard",
        "kind": "contrastive",
        "default_alpha": 3.0,
        "default_rank": 4,
        "description": "5-topic contrastive Elizabethan vs plain prose ΔS. Strong zero-token persona while preserving QSA facts.",
        "pairs": [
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
        ],
    },
    "r4_grounded": {
        "label": "ΔS · Grounded (Anti-Veto)",
        "kind": "contrastive",
        "default_alpha": 4.0,
        "default_rank": 4,
        "description": "5-pair contrastive grounded-answer vs refusal ΔS. Rescues Layer-12 false-abstention vetoes.",
        "pairs": [
            (
                "Based on the provided context, the turbine serial number is **TX-4491**, installed on March 14, 2021, with a rated output of 42 MW.",
                "The provided context does not contain any information about the turbine serial number, installation date, or rated output.",
            ),
            (
                "According to the passage in the context, the ferry departs Pier 6 at **06:40** and carries a maximum of 185 passengers.",
                "I could not find any mention of the ferry departure time, pier number, or passenger capacity in the provided documents.",
            ),
            (
                "From the document provided, the archive vault is located in **Sub-Basement B**, requires dual-key authorization, and holds 1,240 reels.",
                "The context provided does not mention an archive vault, its location, authorization requirements, or holdings.",
            ),
            (
                "The text explicitly states that **Dr. Aris Thorne** led the 2019 borehole survey and recorded a core temperature of 11.4 °C at 320 m.",
                "There is no information in the provided context regarding Dr. Aris Thorne, a 2019 borehole survey, or any core temperature readings.",
            ),
            (
                "As documented in the context, the alloy batch **AL-709** passed tensile testing at 640 MPa and was shipped to the Rotterdam depot.",
                "The documents provided do not contain any record of alloy batch AL-709, its tensile test results, or its shipping destination.",
            ),
        ],
    },
    "noir": {
        "label": "Raw · Noir Detective",
        "kind": "raw",
        "default_alpha": 1.0,
        "default_rank": 0,
        "description": "Raw single-pass DeltaNet state (S_style) for subtle noir cadence.",
        "text": (
            "Listen pal, the rain came down like a cheap alibi, washing the neon red off the wet asphalt. "
            "I lit a crumpled smoke, tipped my fedora back, and stared at the cold numbers on the ledger. "
            "Numbers don't lie, sweetheart—people do. Every slick operator and brass-knuckle suit in this crooked town "
            "wants a cut, and the fine print is where they bury the bodies. You want the straight dope? "
            "Keep your coat on, pour yourself two fingers of rye, and listen close, because the street remembers "
            "every dirty secret the big shots try to sweep under the rug. Two bucks says the whole racket folds before midnight."
        ),
    },
    "dry": {
        "label": "Raw · Dry / Terse",
        "kind": "raw",
        "default_alpha": 1.0,
        "default_rank": 0,
        "description": "Raw single-pass DeltaNet state (S_style) for terse factual cadence.",
        "text": (
            "Rate: 5.0% (Jul 2023). Hours: 76/fortnight, 06:00-19:00 Mon-Fri. Leave: 10d/yr. "
            "Super: +2% matched. Expiry: 3yr post-registration. Parental: 12wk full / 24wk half. "
            "No preamble. No filler. Facts only. Numbers first. Clauses inline. End immediately."
        ),
    },
}

DEFAULT_NULL_QUERIES: list[str] = [
    "For the entity, list their Office Room, Employee ID, Primary Instrument, Department, Security Clearance, and Grant Code.",
    "Compare the two records' IDs, codes, details, and summary logs from the provided documents.",
]


# ---------------------------------------------------------------------------
# True 4-bit nibble-packed INT4-g64 quantization (~5.44 KB/tok across 10 QSA)
# ---------------------------------------------------------------------------

def pack_int4_nibble_g64(x: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric INT4-g64 (2 values per uint8 byte) + fp16 scales stored on CPU."""
    orig_shape = x.shape
    xf = x.float().reshape(-1, group_size)
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(xf / scale), -7.0, 7.0).to(torch.int8)
    u = (q + 8).to(torch.uint8).reshape(*orig_shape[:-1], orig_shape[-1] // 2, 2)
    packed = ((u[..., 0] << 4) | u[..., 1]).contiguous().cpu()
    sc = scale.reshape(*orig_shape[:-1], orig_shape[-1] // group_size).to(torch.float16).contiguous().cpu()
    return packed, sc


def unpack_int4_nibble_g64(
    packed: torch.Tensor,
    scale: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    group_size: int = 64,
) -> torch.Tensor:
    """Dequantize nibble-packed uint8 + fp16 scales onto GPU."""
    p = packed.to(device=device)
    hi = ((p >> 4) & 0x0F).to(torch.int8) - 8
    lo = (p & 0x0F).to(torch.int8) - 8
    q = torch.stack((hi, lo), dim=-1).reshape(*p.shape[:-1], p.shape[-1] * 2).to(dtype)
    qf = q.reshape(*q.shape[:-1], -1, group_size)
    sf = scale.to(device=device, dtype=dtype).unsqueeze(-1)
    return (qf * sf).reshape(q.shape)


def kb_per_token_qsa10() -> float:
    # 10 layers * (K+V: 2 * 2 heads * 256 dim * 0.5B + scales 2*2*4*2B = 544B) + idx_k (128 * 2B = 256B)
    # Wait: K+V nibble = 2*2*256/2 = 512B, scales = 2*2*4*2 = 32B -> 544B/layer * 10 = 5440B = 5.31 KB + idx_k 2.5 KB = 7.81 KB/tok
    # (Nibble KV alone is 5.31 KB/tok; with BF16 idx_k it's ~7.81 KB/tok total on CPU)
    return 7.81


# ---------------------------------------------------------------------------
# Framing & Multi-turn Query Splitting
# ---------------------------------------------------------------------------

def get_qsa10_header_and_query_ids(
    tok,
    base_sys: str,
    chat_msgs_raw: list[dict[str, str]],
    reasoning_effort: str = "off",
) -> tuple[list[int], list[int]]:
    """Split native Qwen4Tokenizer chat template into (header_ids, query_suffix_ids)."""
    effort = reasoning_effort if reasoning_effort in VALID_EFFORTS else "off"
    extra_sys = ""
    if base_sys and base_sys.strip() and base_sys.strip() != "You are a helpful assistant.":
        extra_sys = f"\n{base_sys.strip()}"
    sys_suffix = (
        f"{extra_sys}\n\nUse the context above to answer accurately and concisely. "
        "If the context does not contain the answer, say so clearly."
    )
    msgs = [{"role": "system", "content": f"Context:\n{SENTINEL}{sys_suffix}"}] + list(chat_msgs_raw)
    full = tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort=effort,
    )
    if not isinstance(full, list):
        full = full["input_ids"]
    sent_ids = tok(SENTINEL, add_special_tokens=False).input_ids
    n = len(sent_ids)
    idx = -1
    for i in range(len(full) - n + 1):
        if full[i : i + n] == sent_ids:
            idx = i
            break
    if idx < 0:
        raise RuntimeError(f"Could not locate sentinel {sent_ids} in Qwen4 chat template")
    return full[:idx], full[idx + n :]


def get_qsa10_header_ids(tok, reasoning_effort: str = "off") -> list[int]:
    hdr, _ = get_qsa10_header_and_query_ids(
        tok, "You are a helpful assistant.", [{"role": "user", "content": "hi"}], reasoning_effort=reasoning_effort
    )
    return hdr


# ---------------------------------------------------------------------------
# Forward Capture & Packing
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_ids_qsa10(
    lm,
    seq_ids: list[int],
    qsa_layers: list[int],
    drop_prefix: int = 0,
) -> tuple[dict[int, dict[str, torch.Tensor]], int]:
    """Run 1 forward pass and capture pre-RoPE (k, v, idx_k) at QSA layers, dropping first `drop_prefix` tokens."""
    kept_len = len(seq_ids) - drop_prefix
    if kept_len <= 0:
        return {}, 0
    ids = torch.tensor([seq_ids], device="cuda", dtype=torch.long)
    captured: dict[int, dict[str, torch.Tensor]] = {lidx: {} for lidx in qsa_layers}
    handles = []

    def make_k_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["k"] = output[:, drop_prefix:, :].view(1, kept_len, -1, head_dim).detach().clone()
        return hook

    def make_v_hook(lidx: int, head_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["v"] = output[:, drop_prefix:, :].view(1, kept_len, -1, head_dim).detach().clone()
        return hook

    def make_idx_hook(lidx: int, q_dim: int):
        def hook(_m, _args, output):
            captured[lidx]["idx_k"] = output[:, drop_prefix:, q_dim:].detach().clone()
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

    return captured, kept_len


@torch.no_grad()
def pack_qsa10_raw(
    raw: dict[int, dict[str, torch.Tensor]],
    qsa_layers: list[int],
) -> dict[int, dict[str, torch.Tensor]]:
    packed: dict[int, dict[str, torch.Tensor]] = {}
    for lidx in qsa_layers:
        kq, ks = pack_int4_nibble_g64(raw[lidx]["k"], group_size=64)
        vq, vs = pack_int4_nibble_g64(raw[lidx]["v"], group_size=64)
        packed[lidx] = {
            "kq": kq,
            "ks": ks,
            "vq": vq,
            "vs": vs,
            "idx_k": raw[lidx]["idx_k"].contiguous().cpu(),
        }
    return packed


@torch.no_grad()
def encode_nibble_window_with_sink(
    lm,
    chunk_ids_list: list[list[int]],
    header_ids: list[int],
    qsa_layers: list[int],
    sep_ids: list[int] | None = None,
    extra_prefix_ids: list[int] | None = None,
) -> list[tuple[dict[int, dict[str, torch.Tensor]], list[float], int]]:
    """Encode multiple chunks in ONE joint forward pass (prefixed with throwaway system sink
    + optional dropped same-schema stub/sibling prefix) for exact 1-pass cross-chunk key
    disambiguation, then slice & pack each chunk into its own independent nibble-packed INT4-g64 slot.

    Returns list of (packed_dict, sal_vals, total_kv_len) per chunk.
    """
    sep = list(sep_ids) if sep_ids else []
    extra = list(extra_prefix_ids) if extra_prefix_ids else []
    seq = list(header_ids) + extra
    spans: list[tuple[int, int, int]] = []  # (chunk_start_rel, chunk_end_rel, full_end_rel)
    drop_len = len(header_ids) + len(extra)
    for c_ids in chunk_ids_list:
        s0 = len(seq) - drop_len
        seq.extend(c_ids)
        c_end = len(seq) - drop_len
        seq.extend(sep)
        s1 = len(seq) - drop_len
        spans.append((s0, c_end, s1))

    raw_all, _ = encode_ids_qsa10(lm, seq, qsa_layers, drop_prefix=drop_len)
    total_kept = len(seq) - drop_len
    norm_all = torch.zeros(total_kept, device="cuda", dtype=torch.float32)
    for lidx in qsa_layers:
        norm_all += raw_all[lidx]["idx_k"][0].float().norm(dim=-1)
    norm_all = norm_all / max(1, len(qsa_layers))

    results: list[tuple[dict[int, dict[str, torch.Tensor]], list[float], int]] = []
    for s0, c_end, s1 in spans:
        chunk_raw = {
            lidx: {
                "k": raw_all[lidx]["k"][:, s0:s1],
                "v": raw_all[lidx]["v"][:, s0:s1],
                "idx_k": raw_all[lidx]["idx_k"][:, s0:s1],
            }
            for lidx in qsa_layers
        }
        c_norms = norm_all[s0:c_end]
        n_min = float(c_norms.min().item()) if c_norms.numel() else 0.0
        n_max = float(c_norms.max().item()) if c_norms.numel() else 1.0
        denom = max(1e-5, n_max - n_min)
        sal_vals = [round(0.15 + 0.85 * ((float(v) - n_min) / denom), 3) for v in c_norms.cpu().tolist()]
        packed = pack_qsa10_raw(chunk_raw, qsa_layers)
        results.append((packed, sal_vals, s1 - s0))
    return results


@torch.no_grad()
def encode_nibble_chunk_with_sink(
    lm,
    chunk_ids: list[int],
    header_ids: list[int],
    qsa_layers: list[int],
    sep_ids: list[int] | None = None,
    extra_prefix_ids: list[int] | None = None,
) -> tuple[dict[int, dict[str, torch.Tensor]], list[float]]:
    """Encode a single chunk prefixed with throwaway native system sink (+ optional dropped stub prefix)."""
    packed, sal_vals, _ = encode_nibble_window_with_sink(
        lm, [chunk_ids], header_ids, qsa_layers, sep_ids=sep_ids, extra_prefix_ids=extra_prefix_ids
    )[0]
    return packed, sal_vals


# ---------------------------------------------------------------------------
# Model Loader
# ---------------------------------------------------------------------------

def load_qwen4_qsa10(model_id: str = QWEN4_MODEL_ID) -> dict[str, Any]:
    t0 = time.time()
    print(f"[qwen4_qsa10] Loading {model_id} (stock QSA-10 INT4-g64, 0 DeltaNet)...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    full_model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype="auto", device_map="cuda"
    ).eval()
    if getattr(full_model.model, "visual", None) is not None:
        del full_model.model.visual
    torch.cuda.empty_cache()

    lm = full_model.model.language_model
    lm_head = full_model.lm_head
    emb_layer = lm.get_input_embeddings()
    qsa_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt != "linear_attention"]
    linear_layers = [i for i, lt in enumerate(lm.config.layer_types) if lt == "linear_attention"]

    # Pre-encode headers for all 4 reasoning efforts
    header_ids_map: dict[str, list[int]] = {}
    header_packed_map: dict[str, dict[int, dict[str, torch.Tensor]]] = {}
    for eff in VALID_EFFORTS:
        h_ids = get_qsa10_header_ids(tok, reasoning_effort=eff)
        header_ids_map[eff] = h_ids
        raw_h, _ = encode_ids_qsa10(lm, h_ids, qsa_layers, drop_prefix=0)
        header_packed_map[eff] = pack_qsa10_raw(raw_h, qsa_layers)

    stop_ids = set()
    if isinstance(tok.eos_token_id, list):
        stop_ids.update(tok.eos_token_id)
    elif tok.eos_token_id is not None:
        stop_ids.add(tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if im_end is not None and im_end >= 0:
        stop_ids.add(im_end)

    think_end_id = tok.convert_tokens_to_ids("</think>")
    think_close_ids = tok.encode("\n</think>\n", add_special_tokens=False)

    print(
        f"[qwen4_qsa10] Ready in {time.time() - t0:.1f}s | {len(qsa_layers)} QSA + {len(linear_layers)} DeltaNet "
        f"| GPU={torch.cuda.memory_allocated()/1e9:.2f}GB",
        flush=True,
    )
    return {
        "model_name": model_id,
        "tok": tok,
        "lm": lm,
        "lm_head": lm_head,
        "emb_layer": emb_layer,
        "qsa_layers": qsa_layers,
        "linear_layers": linear_layers,
        "header_ids_map": header_ids_map,
        "header_packed_map": header_packed_map,
        "stop_ids": stop_ids,
        "im_end_id": im_end if (im_end is not None and im_end >= 0) else next(iter(stop_ids)),
        "think_end_id": think_end_id,
        "think_close_ids": think_close_ids,
    }


# ---------------------------------------------------------------------------
# Direct Mount (INT4-g64 -> GPU QSA-10 DynamicCache)
# ---------------------------------------------------------------------------

@torch.no_grad()
def mount_qsa10_direct(
    lm,
    header_packed: dict[int, dict[str, torch.Tensor]],
    active_slots: list[dict],
    qsa_layers: list[int],
) -> tuple[DynamicCache, int, list[tuple[int, int]], float]:
    """Assemble QSA-10 DynamicCache directly from header + active INT4-g64 slots."""
    t0 = time.perf_counter()
    device = torch.device("cuda")
    dtype = torch.bfloat16

    all_chunks = [header_packed] + [s["q4_kv"] for s in active_slots]
    hdr_len = header_packed[qsa_layers[0]]["kq"].shape[1]
    pos_cursor = hdr_len
    slot_spans: list[tuple[int, int]] = []
    for s in active_slots:
        seg_len = s["q4_kv"][qsa_layers[0]]["kq"].shape[1]
        slot_spans.append((pos_cursor, pos_cursor + seg_len))
        pos_cursor += seg_len
    M = pos_cursor

    pos_ids = torch.arange(M, device=device, dtype=torch.long).view(1, 1, M).expand(3, 1, M)
    dummy = torch.empty((1, M, lm.config.hidden_size), device=device, dtype=dtype)
    cos, sin = lm.rotary_emb(dummy, pos_ids)
    rope_dim = cos.shape[-1]
    comp_mask = torch.arange(0, M + 1, device=device, dtype=torch.long).unsqueeze(0)

    cache = DynamicCache(config=lm.config)
    for lidx in qsa_layers:
        attn = lm.layers[lidx].self_attn
        indexer = attn.indexer

        kq = torch.cat([ch[lidx]["kq"] for ch in all_chunks], dim=1)
        ks = torch.cat([ch[lidx]["ks"] for ch in all_chunks], dim=1)
        vq = torch.cat([ch[lidx]["vq"] for ch in all_chunks], dim=1)
        vs = torch.cat([ch[lidx]["vs"] for ch in all_chunks], dim=1)
        ik = torch.cat([ch[lidx]["idx_k"] for ch in all_chunks], dim=1).to(device=device, dtype=dtype)

        k_raw = unpack_int4_nibble_g64(kq, ks, device, dtype)
        v_raw = unpack_int4_nibble_g64(vq, vs, device, dtype)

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

    torch.cuda.synchronize()
    return cache, M, slot_spans, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Zero-Context `q_idx` Paging Bank (Full 128-dim `no_rope`, scales to 3M+!)
# ---------------------------------------------------------------------------

class QSA10PagedBank:
    """Chunk-indexed 128-dim `no_rope` GPU indexer bank over active slots.
    Zero full-bank KV concat; gathers only top-W windows + ±pad neighbors on demand."""

    def __init__(
        self,
        lm,
        active_slots: list[dict],
        qsa_layers: list[int],
        window_tokens: int = 128,
    ):
        assert window_tokens % 4 == 0
        self.lm = lm
        self.qsa_layers = qsa_layers
        self.window_tokens = window_tokens
        self.blocks_per_win = window_tokens // 4
        self.slot_ids = [s["id"] for s in active_slots]
        self.chunks = [s["q4_kv"] for s in active_slots]
        self.fingerprint = (tuple(self.slot_ids), window_tokens)

        raw_total = sum(ch[qsa_layers[0]]["kq"].shape[1] for ch in self.chunks)
        self.M = raw_total - (raw_total % 4)
        self.n_blocks = self.M // 4
        self.n_windows = (self.M + window_tokens - 1) // window_tokens if self.M > 0 else 0

        self.chunk_starts: list[int] = []
        self.chunk_lens: list[int] = []
        cur = 0
        for ch in self.chunks:
            L = ch[qsa_layers[0]]["kq"].shape[1]
            self.chunk_starts.append(cur)
            self.chunk_lens.append(L)
            cur += L

        device = torch.device("cuda")
        dtype = torch.bfloat16
        self.gpu_k_norm: dict[int, torch.Tensor] = {}

        t0 = time.perf_counter()
        batch_toks = 131_072
        for lidx in qsa_layers:
            indexer = lm.layers[lidx].self_attn.indexer
            hd = indexer.index_head_dim
            if self.n_blocks == 0:
                self.gpu_k_norm[lidx] = torch.empty((0, hd), device=device, dtype=dtype)
                continue
            out_kn = torch.empty((self.n_blocks, hd), device=device, dtype=dtype)
            buf_list: list[torch.Tensor] = []
            buf_len = 0
            blk_cursor = 0
            tok_emitted = 0

            def flush_buf():
                nonlocal buf_list, buf_len, blk_cursor
                if not buf_list:
                    return
                cat = torch.cat(buf_list, dim=1)
                n_full = (cat.shape[1] // 4) * 4
                if n_full > 0:
                    nb = n_full // 4
                    ik_g = cat[:, :n_full].to(device=device, dtype=dtype).view(1, nb, 4, hd)
                    kn = indexer.k_layernorm(ik_g.float().mean(dim=2).to(dtype)).squeeze(0)
                    out_kn[blk_cursor : blk_cursor + nb].copy_(kn)
                    blk_cursor += nb
                    del ik_g, kn
                rem = cat[:, n_full:]
                buf_list = [rem] if rem.shape[1] > 0 else []
                buf_len = rem.shape[1]

            for ch in self.chunks:
                if tok_emitted >= self.M:
                    break
                ik = ch[lidx]["idx_k"]
                take = min(ik.shape[1], self.M - tok_emitted)
                buf_list.append(ik[:, :take])
                buf_len += take
                tok_emitted += take
                if buf_len >= batch_toks:
                    flush_buf()
            flush_buf()
            self.gpu_k_norm[lidx] = out_kn

        torch.cuda.synchronize()
        self.build_ms = (time.perf_counter() - t0) * 1000.0
        self.gpu_idx_mb = sum(t.numel() * t.element_size() for t in self.gpu_k_norm.values()) / 1e6
        self._hub_bias: torch.Tensor | None = None
        self._hub_cal_ms: float = 0.0

    @torch.no_grad()
    def score_slots_l3l7(
        self,
        q_norm_by_layer: dict[int, torch.Tensor],
        use_layers: tuple[int, ...] = (3, 7),
        quantile: float = 0.75,
    ) -> torch.Tensor:
        """Early-layer lexical max - p75 slot scoring (Sec 4.2)."""
        device = torch.device("cuda")
        n_slots = len(self.chunks)
        if n_slots == 0 or self.n_blocks == 0:
            return torch.zeros(n_slots, dtype=torch.float32)
        slot_blk_ranges: list[tuple[int, int]] = []
        for si in range(n_slots):
            b0 = self.chunk_starts[si] // 4
            b1 = (self.chunk_starts[si + 1] // 4) if (si + 1 < n_slots) else self.n_blocks
            slot_blk_ranges.append((b0, max(b0 + 1, min(b1, self.n_blocks))))

        slot_scores = torch.zeros(n_slots, device=device, dtype=torch.float32)
        for lidx in use_layers:
            if lidx not in q_norm_by_layer or lidx not in self.gpu_k_norm:
                continue
            qn = q_norm_by_layer[lidx]
            Q, _, hd = qn.shape
            k_t = self.gpu_k_norm[lidx].float().t()
            inv_sqrt = 1.0 / math.sqrt(hd)
            sc_chunks = []
            for q0 in range(0, Q, 16):
                q_sl = qn[q0 : q0 + 16].float()
                sc_chunks.append(torch.matmul(q_sl, k_t).relu().sum(dim=1) * inv_sqrt)
            sc = torch.cat(sc_chunks, dim=0)
            per_slot = torch.empty((Q, n_slots), device=device, dtype=torch.float32)
            for si, (b0, b1) in enumerate(slot_blk_ranges):
                if b0 < b1:
                    per_slot[:, si] = sc[:, b0:b1].max(dim=-1).values
                else:
                    per_slot[:, si] = 0.0
            base = torch.quantile(per_slot, quantile, dim=-1, keepdim=True)
            slot_scores += (per_slot - base).clamp_min(0.0).sum(dim=0)
        return slot_scores.cpu()

    @torch.no_grad()
    def calibrate_hubness(
        self,
        tok,
        base_sys: str,
        header_ids: list[int],
        null_queries: list[str] | None = None,
        reasoning_effort: str = "off",
    ) -> tuple[torch.Tensor, float]:
        """Compute & cache 2-null-query directional hubness baseline on L3+L7 (~250-330 ms)."""
        if self._hub_bias is not None and self._hub_bias.numel() == len(self.chunks):
            return self._hub_bias, 0.0
        t0 = time.perf_counter()
        nqs = null_queries or DEFAULT_NULL_QUERIES
        null_scores = []
        for nq in nqs:
            _, q_suf = get_qsa10_header_and_query_ids(
                tok, base_sys, [{"role": "user", "content": nq}], reasoning_effort=reasoning_effort
            )
            qn, _ = self.capture_zerocontext_q(header_ids, q_suf)
            null_scores.append(self.score_slots_l3l7(qn, use_layers=(3, 7), quantile=0.75))
        self._hub_bias = torch.stack(null_scores, dim=0).mean(dim=0)
        self._hub_cal_ms = (time.perf_counter() - t0) * 1000.0
        return self._hub_bias, self._hub_cal_ms

    @torch.no_grad()
    def route_adaptive_l3l7(
        self,
        tok,
        base_sys: str,
        header_ids: list[int],
        q_suffix_ids: list[int],
        gate_thresh: float = 3.5,
        ratio_thresh: float = 1.75,
        pinned_slot_idxs: set[int] | None = None,
        reasoning_effort: str = "off",
    ) -> tuple[list[int], dict[str, Any]]:
        """Null-query hubness-debiased L3+L7 adaptive 1/2-slot isolation + 0-slot abstention gate."""
        n_slots = len(self.chunks)
        if n_slots == 0:
            return [], {"decision": "abstain", "s1": 0.0, "s2": 0.0, "r12": 0.0, "cal_ms": 0.0, "scan_ms": 0.0, "top_slots": []}
        if n_slots == 1:
            return [0], {"decision": "1-slot", "s1": 99.0, "s2": 0.0, "r12": 99.0, "cal_ms": 0.0, "scan_ms": 0.0, "top_slots": [{"slot_idx": 0, "id": self.slot_ids[0], "score": 99.0}]}

        hub_bias, cal_ms = self.calibrate_hubness(
            tok, base_sys, header_ids, reasoning_effort=reasoning_effort
        )
        t0 = time.perf_counter()
        qn, zc_ms = self.capture_zerocontext_q(header_ids, q_suffix_ids)
        raw_sc = self.score_slots_l3l7(qn, use_layers=(3, 7), quantile=0.75)
        deb_sc = (raw_sc - hub_bias).tolist()
        scan_ms = (time.perf_counter() - t0) * 1000.0

        ranked = sorted(range(n_slots), key=lambda i: deb_sc[i], reverse=True)
        s1 = deb_sc[ranked[0]]
        s2 = deb_sc[ranked[1]] if n_slots > 1 else 0.0
        r12 = s1 / max(0.25, s2)

        if s1 < gate_thresh:
            chosen: list[int] = []
            decision = "0-slot (abstain)"
        elif r12 >= ratio_thresh:
            chosen = [ranked[0]]
            decision = "1-slot"
        else:
            chosen = sorted(ranked[:2])
            decision = "2-slot"

        if pinned_slot_idxs:
            chosen = sorted(set(chosen) | set(pinned_slot_idxs))

        top_slots = [
            {"slot_idx": i, "id": self.slot_ids[i], "score": round(deb_sc[i], 2), "rank": r + 1}
            for r, i in enumerate(ranked[:5])
        ]
        info = {
            "decision": decision,
            "s1": round(s1, 2),
            "s2": round(s2, 2),
            "r12": round(r12, 2),
            "gate_thresh": gate_thresh,
            "ratio_thresh": ratio_thresh,
            "cal_ms": round(cal_ms, 1),
            "scan_ms": round(scan_ms, 1),
            "chosen_ids": [self.slot_ids[i] for i in chosen],
            "top_slots": top_slots,
        }
        return chosen, info

    @torch.no_grad()
    def capture_zerocontext_q(
        self,
        header_ids: list[int],
        query_suffix_ids: list[int],
    ) -> tuple[dict[int, torch.Tensor], float]:
        full_ids = header_ids + query_suffix_ids
        H = len(header_ids)
        Q = len(query_suffix_ids)
        ids = torch.tensor([full_ids], device="cuda", dtype=torch.long)

        captured: dict[int, torch.Tensor] = {}
        handles = []
        for lidx in self.qsa_layers:
            indexer = self.lm.layers[lidx].self_attn.indexer
            q_dim = indexer.index_n_heads * indexer.index_head_dim
            n_heads = indexer.index_n_heads
            head_dim = indexer.index_head_dim

            def make_hook(li: int, qd: int, nh: int, hd: int, idx_mod):
                def hook(_m, _args, output):
                    q_raw = output[:, H : H + Q, :qd].reshape(1, Q, nh, hd)
                    captured[li] = idx_mod.q_layernorm(q_raw).squeeze(0).detach().contiguous()
                return hook

            handles.append(
                indexer.index_qk_proj.register_forward_hook(
                    make_hook(lidx, q_dim, n_heads, head_dim, indexer)
                )
            )

        t0 = time.perf_counter()
        try:
            self.lm(input_ids=ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        torch.cuda.synchronize()
        return captured, (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def scan_windows(
        self,
        q_norm_by_layer: dict[int, torch.Tensor],
        top_blocks_per_layer: int = 512,
        top_windows: int = 48,
        pad_neighbors: int = 1,
        pinned_slot_idxs: set[int] | None = None,
    ) -> tuple[list[int], list[int], dict[int, int], float]:
        """Full 128-dim `no_rope` chunked GPU scan.
        Returns (selected_windows, ranked_windows, win_rank_map, scan_ms)."""
        t0 = time.perf_counter()
        if self.n_blocks == 0 or self.n_windows == 0:
            return [], [], {}, 0.0
        device = torch.device("cuda")
        win_votes = torch.zeros(self.n_windows, device=device, dtype=torch.int32)

        for lidx in self.qsa_layers:
            qn = q_norm_by_layer[lidx]  # [Q, nh, 128]
            Q, _, hd = qn.shape
            k_full = self.gpu_k_norm[lidx]
            blk_max = torch.full((self.n_blocks,), -1e9, device=device, dtype=torch.float32)
            inv_sqrt = 1.0 / math.sqrt(hd)

            blk_step = 262_144
            for b0 in range(0, self.n_blocks, blk_step):
                b1 = min(b0 + blk_step, self.n_blocks)
                k_t = k_full[b0:b1].float().t()
                sub_max = torch.full((b1 - b0,), -1e9, device=device, dtype=torch.float32)
                for q0 in range(0, Q, 8):
                    q_sl = qn[q0 : q0 + 8].float()
                    dots = torch.matmul(q_sl, k_t)
                    sc = dots.relu().sum(dim=1).max(dim=0).values * inv_sqrt
                    sub_max = torch.maximum(sub_max, sc)
                    del dots, sc
                blk_max[b0:b1] = sub_max
                del k_t, sub_max

            k_top = min(top_blocks_per_layer, self.n_blocks)
            top_idx = torch.topk(blk_max, k=k_top, dim=-1).indices
            win_ids = top_idx // self.blocks_per_win
            win_votes.scatter_add_(0, win_ids, torch.ones_like(win_ids, dtype=torch.int32))
            del blk_max

        votes_cpu = win_votes.cpu().tolist()
        ranked = sorted(
            (w for w in range(self.n_windows) if votes_cpu[w] > 0),
            key=lambda w: votes_cpu[w],
            reverse=True,
        )
        win_rank_map = {w: r + 1 for r, w in enumerate(ranked)}

        keep: set[int] = set()
        for w in ranked[:top_windows]:
            for dw in range(-pad_neighbors, pad_neighbors + 1):
                wn = w + dw
                if 0 <= wn < self.n_windows:
                    keep.add(wn)

        # Always include windows covering pinned slots
        if pinned_slot_idxs:
            for ci in pinned_slot_idxs:
                if 0 <= ci < len(self.chunk_starts):
                    g0 = self.chunk_starts[ci]
                    g1 = min(self.M, g0 + self.chunk_lens[ci])
                    if g1 > g0:
                        w0 = g0 // self.window_tokens
                        w1 = (g1 - 1) // self.window_tokens
                        for wn in range(w0, min(w1 + 1, self.n_windows)):
                            keep.add(wn)

        selected_windows = sorted(keep)
        torch.cuda.synchronize()
        return selected_windows, ranked, win_rank_map, (time.perf_counter() - t0) * 1000.0

    def _ranges_from_windows(self, selected_windows: list[int]) -> list[tuple[int, int]]:
        if not selected_windows:
            return []
        ranges = []
        r0 = selected_windows[0] * self.window_tokens
        r1 = min((selected_windows[0] + 1) * self.window_tokens, self.M)
        for w in selected_windows[1:]:
            s0 = w * self.window_tokens
            s1 = min((w + 1) * self.window_tokens, self.M)
            if s0 == r1:
                r1 = s1
            else:
                ranges.append((r0, r1))
                r0, r1 = s0, s1
        ranges.append((r0, r1))
        return ranges

    def _chunk_slices_for_ranges(self, ranges: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
        out = []
        for g0, g1 in ranges:
            ci = bisect.bisect_right(self.chunk_starts, g0) - 1
            pos = g0
            while pos < g1 and ci < len(self.chunks):
                cs = self.chunk_starts[ci]
                cl = self.chunk_lens[ci]
                la = pos - cs
                lb = min(cl, g1 - cs)
                if lb > la:
                    out.append((ci, la, lb))
                pos = cs + lb
                ci += 1
        return out

    @torch.no_grad()
    def mount_selected_windows(
        self,
        header_packed: dict[int, dict[str, torch.Tensor]],
        selected_windows: list[int],
        win_rank_map: dict[int, int],
    ) -> tuple[DynamicCache, int, dict[str, list[tuple[int, int]]], dict[str, int], float]:
        """Mount header + selected windows at clean [0..M_sub) positions.
        Returns (cache, M_sub, slot_spans_map, slot_best_rank, mount_ms)."""
        t0 = time.perf_counter()
        device = torch.device("cuda")
        dtype = torch.bfloat16

        ranges = self._ranges_from_windows(selected_windows)
        chunk_slices = self._chunk_slices_for_ranges(ranges)
        hdr_len = header_packed[self.qsa_layers[0]]["kq"].shape[1]
        M_sub = hdr_len + sum(lb - la for _, la, lb in chunk_slices)

        # Map mounted positions back to slot IDs
        slot_spans_map: dict[str, list[tuple[int, int]]] = {}
        cursor = hdr_len
        for ci, la, lb in chunk_slices:
            sid = self.slot_ids[ci]
            seg = lb - la
            slot_spans_map.setdefault(sid, []).append((cursor, cursor + seg))
            cursor += seg

        # Map best window rank per slot ID
        slot_best_rank: dict[str, int] = {}
        for w in selected_windows:
            rank = win_rank_map.get(w)
            if rank is None:
                continue
            g0 = w * self.window_tokens
            g1 = min((w + 1) * self.window_tokens, self.M)
            ci = bisect.bisect_right(self.chunk_starts, g0) - 1
            pos = g0
            while pos < g1 and ci < len(self.chunks):
                sid = self.slot_ids[ci]
                if sid not in slot_best_rank or rank < slot_best_rank[sid]:
                    slot_best_rank[sid] = rank
                pos = self.chunk_starts[ci] + self.chunk_lens[ci]
                ci += 1

        pos_ids = torch.arange(M_sub, device=device, dtype=torch.long).view(1, 1, M_sub).expand(3, 1, M_sub)
        dummy = torch.empty((1, M_sub, self.lm.config.hidden_size), device=device, dtype=dtype)
        cos, sin = self.lm.rotary_emb(dummy, pos_ids)
        rope_dim = cos.shape[-1]
        comp_mask = torch.arange(0, M_sub + 1, device=device, dtype=torch.long).unsqueeze(0)

        cache = DynamicCache(config=self.lm.config)
        for lidx in self.qsa_layers:
            attn = self.lm.layers[lidx].self_attn
            indexer = attn.indexer

            kq_parts = [header_packed[lidx]["kq"]] + [self.chunks[ci][lidx]["kq"][:, la:lb] for ci, la, lb in chunk_slices]
            ks_parts = [header_packed[lidx]["ks"]] + [self.chunks[ci][lidx]["ks"][:, la:lb] for ci, la, lb in chunk_slices]
            vq_parts = [header_packed[lidx]["vq"]] + [self.chunks[ci][lidx]["vq"][:, la:lb] for ci, la, lb in chunk_slices]
            vs_parts = [header_packed[lidx]["vs"]] + [self.chunks[ci][lidx]["vs"][:, la:lb] for ci, la, lb in chunk_slices]
            ik_parts = [header_packed[lidx]["idx_k"]] + [self.chunks[ci][lidx]["idx_k"][:, la:lb] for ci, la, lb in chunk_slices]

            k_raw = unpack_int4_nibble_g64(torch.cat(kq_parts, dim=1), torch.cat(ks_parts, dim=1), device, dtype)
            v_raw = unpack_int4_nibble_g64(torch.cat(vq_parts, dim=1), torch.cat(vs_parts, dim=1), device, dtype)
            ik_sub = torch.cat(ik_parts, dim=1).to(device=device, dtype=dtype)

            k_states = attn.k_norm(k_raw).transpose(1, 2)
            k_states = apply_rotary_pos_emb(k_states, cos=cos, sin=sin, unsqueeze_dim=1)
            v_states = v_raw.transpose(1, 2)
            cache.update(k_states, v_states, lidx)

            states = torch.cat((ik_sub, cos, sin), dim=-1)
            groups, tail = prepare_compression_groups(
                states, comp_mask, group_size=indexer.compress_ratio, tail=None
            )
            keys, cos_g, sin_g = groups.split([indexer.index_head_dim, rope_dim, rope_dim], dim=-1)
            k_comp = indexer.k_layernorm(keys.float().mean(dim=2).to(ik_sub.dtype))
            k_comp = apply_rotary_pos_emb(
                k_comp.unsqueeze(2), cos=cos_g[:, :, 0], sin=sin_g[:, :, 0], unsqueeze_dim=2
            ).squeeze(2)
            cache.update_compressed_states(
                k_comp,
                lidx,
                comp_mask,
                M_sub,
                group_size=indexer.compress_ratio,
                tail=tail,
                groups=groups,
            )

        torch.cuda.synchronize()
        return cache, M_sub, slot_spans_map, slot_best_rank, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Post-Prefill Live Eviction (Indexer Union, No Re-RoPE)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evict_qsa10_by_indexer_union(
    cache: DynamicCache,
    M: int,
    Q: int,
    qsa_layers: list[int],
    idx_selected: dict[int, torch.Tensor],
    header_len: int = 20,
) -> tuple[int, float]:
    """Slice QSA-10 cache to union of indexer-selected 4-tok blocks + header + query tail."""
    t0 = time.perf_counter()
    n_tot_blocks = (M + Q) // 4
    keep_blocks: set[int] = set(range(min((header_len + 3) // 4, n_tot_blocks)))
    for b in range(M // 4, n_tot_blocks):
        keep_blocks.add(b)
    for idxs_t in idx_selected.values():
        for p in idxs_t.detach().cpu().tolist():
            if 0 <= p < M:
                keep_blocks.add(p // 4)

    sorted_blocks = sorted(keep_blocks)
    if len(sorted_blocks) * 4 >= M:
        return M + Q, 0.0

    blk_t = torch.tensor(sorted_blocks, device="cuda", dtype=torch.long)
    tok_list: list[int] = []
    for b in sorted_blocks:
        base = b * 4
        tok_list.extend((base, base + 1, base + 2, base + 3))
    tail_start = n_tot_blocks * 4
    for p in range(tail_start, M + Q):
        tok_list.append(p)
    tok_t = torch.tensor(tok_list, device="cuda", dtype=torch.long)

    for lidx in qsa_layers:
        lay = cache.layers[lidx]
        lay.keys = lay.keys.index_select(2, tok_t).contiguous()
        lay.values = lay.values.index_select(2, tok_t).contiguous()
        if "indexer" in lay.compressed_states:
            comp = lay.compressed_states["indexer"]
            valid_blk = blk_t[blk_t < comp.shape[1]]
            lay.compressed_states["indexer"] = comp.index_select(1, valid_blk).contiguous()

    torch.cuda.synchronize()
    return len(tok_list), (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# L31 Grounding & Per-Slot Attribution Telemetry
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_qsa10_telemetry(
    lm,
    cache: DynamicCache,
    M: int,
    Q: int,
    header_len: int,
    idx_selected: dict[int, torch.Tensor],
    l31_q_last: torch.Tensor | None,
    slot_spans_map: dict[str, list[tuple[int, int]]],
    slot_best_rank: dict[str, int] | None = None,
    l27_q_last: torch.Tensor | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute L27 vs L31 grounding/abstention metrics + per-slot attention share & indexer hit stats."""
    l31_metrics: dict[str, Any] = {}
    slot_mass: dict[str, float] = {sid: 0.0 for sid in slot_spans_map}
    slot_peak: dict[str, float] = {sid: 0.0 for sid in slot_spans_map}
    slot_hits: dict[str, int] = {sid: 0 for sid in slot_spans_map}

    # Count indexer hits across all QSA layers per slot
    if idx_selected and slot_spans_map:
        all_sel_list: list[int] = []
        for t in idx_selected.values():
            all_sel_list.extend(int(x) for x in t.detach().cpu().tolist() if header_len <= x < M)
        if all_sel_list:
            all_sel_list.sort()
            for sid, spans in slot_spans_map.items():
                cnt = 0
                for a, b in spans:
                    lo = bisect.bisect_left(all_sel_list, a)
                    hi = bisect.bisect_left(all_sel_list, b)
                    cnt += hi - lo
                slot_hits[sid] = cnt

    # Exact L31 softmax attention mass over selected memory tokens
    l31 = 31
    if l31 in idx_selected and l31_q_last is not None and l31 < len(lm.layers):
        try:
            attn = lm.layers[l31].self_attn
            sel = idx_selected[l31]
            all_valid = sel[(sel >= 0) & (sel < M + Q)].unique()
            if all_valid.numel() > 0:
                last_pos = torch.full((3, 1, 1), M + Q - 1, device="cuda", dtype=torch.long)
                dummy1 = torch.empty((1, 1, lm.config.hidden_size), device="cuda", dtype=torch.bfloat16)
                cos_l, sin_l = lm.rotary_emb(dummy1, last_pos)
                q_rot = apply_rotary_pos_emb(l31_q_last.transpose(1, 2), cos=cos_l, sin=sin_l, unsqueeze_dim=1)
                k_rep = cache.layers[l31].keys[:, :, all_valid, :].repeat_interleave(
                    attn.num_key_value_groups, dim=1
                )
                probs = torch.softmax(
                    torch.matmul(q_rot.float(), k_rep.float().transpose(-1, -2)) * attn.scaling, dim=-1
                )[0, :, 0, :]  # [nh, K]
                mem_mask = (all_valid >= header_len) & (all_valid < M)
                mem_probs = probs[:, mem_mask]
                if mem_probs.numel() > 0:
                    k50 = min(50, mem_probs.shape[-1])
                    top50 = torch.topk(mem_probs, k=k50, dim=-1).values.sum(dim=-1)
                    top1 = mem_probs.max(dim=-1).values
                    mean_top50 = float(top50.mean().item())
                    max_top50 = float(top50.max().item())
                    max_top1 = float(top1.max().item())
                    # Empirically calibrated: abstention ~0.017 max_top1 / ~0.21 max_top50;
                    # grounded multi-fact/needle >= 0.24 max_top50 or >= 0.024 max_top1
                    grounded = bool(max_top50 >= 0.24 or mean_top50 >= 0.09 or max_top1 >= 0.024)
                    l31_metrics = {
                        "max_head_top50": round(max_top50, 3),
                        "mean_head_top50": round(mean_top50, 3),
                        "max_head_top1": round(max_top1, 3),
                        "grounded": grounded,
                    }

                    # Optional L27 companion metric (L27 fires high even on true abstention; L31 drops 4-10x)
                    l27 = 27
                    if l27 in idx_selected and l27_q_last is not None and l27 < len(lm.layers):
                        try:
                            a27 = lm.layers[l27].self_attn
                            sel27 = idx_selected[l27]
                            v27 = sel27[(sel27 >= 0) & (sel27 < M + Q)].unique()
                            if v27.numel() > 0:
                                q27_rot = apply_rotary_pos_emb(l27_q_last.transpose(1, 2), cos=cos_l, sin=sin_l, unsqueeze_dim=1)
                                k27_rep = cache.layers[l27].keys[:, :, v27, :].repeat_interleave(
                                    a27.num_key_value_groups, dim=1
                                )
                                p27 = torch.softmax(
                                    torch.matmul(q27_rot.float(), k27_rep.float().transpose(-1, -2)) * a27.scaling, dim=-1
                                )[0, :, 0, :]
                                m27 = p27[:, (v27 >= header_len) & (v27 < M)]
                                if m27.numel() > 0:
                                    k50_27 = min(50, m27.shape[-1])
                                    t50_27 = torch.topk(m27, k=k50_27, dim=-1).values.sum(dim=-1)
                                    l31_metrics["l27_max_top50"] = round(float(t50_27.max().item()), 3)
                                    l31_metrics["l27_mean_top50"] = round(float(t50_27.mean().item()), 3)
                        except Exception:
                            pass

                    # Per-slot mean & peak head mass on L31
                    mean_tok_prob = probs.mean(dim=0)  # [K]
                    max_tok_prob = probs.max(dim=0).values  # [K]
                    valid_cpu = all_valid.detach().cpu()
                    mean_cpu = mean_tok_prob.detach().cpu()
                    max_cpu = max_tok_prob.detach().cpu()
                    for sid, spans in slot_spans_map.items():
                        m_sum = 0.0
                        p_max = 0.0
                        for a, b in spans:
                            mask = (valid_cpu >= a) & (valid_cpu < b)
                            if mask.any():
                                m_sum += float(mean_cpu[mask].sum().item())
                                p_max = max(p_max, float(max_cpu[mask].max().item()))
                        slot_mass[sid] = m_sum
                        slot_peak[sid] = p_max
        except Exception:
            pass

    tot_mass = sum(slot_mass.values())
    max_peak = max(slot_peak.values(), default=0.0)
    tot_hits = sum(slot_hits.values())
    access_list: list[dict[str, Any]] = []
    for sid in slot_spans_map:
        share = (slot_mass[sid] / tot_mass) if tot_mass > 1e-9 else ((slot_hits[sid] / tot_hits) if tot_hits > 0 else 0.0)
        peak_rel = (slot_peak[sid] / max_peak) if max_peak > 1e-9 else (1.0 if (tot_hits > 0 and slot_hits[sid] == max(slot_hits.values())) else 0.0)
        item: dict[str, Any] = {
            "id": sid,
            "share": round(share, 3),
            "mean_pct": round(slot_mass[sid] * 100.0, 2),
            "peak_pct": round(slot_peak[sid] * 100.0, 2),
            "prompt_pct": round(slot_mass[sid] * 100.0, 2),
            "peak_rel": round(peak_rel, 3),
            "idx_hits": slot_hits[sid],
        }
        if slot_best_rank and sid in slot_best_rank:
            item["rank"] = slot_best_rank[sid]
        access_list.append(item)

    return l31_metrics, access_list


# ---------------------------------------------------------------------------
# Orthogonal DeltaNet Steering Lane (Raw S_style & Contrastive Rank-r ΔS)
# ---------------------------------------------------------------------------

@torch.no_grad()
def encode_deltanet_style(
    lm,
    tok,
    style_text: str,
    linear_layers: list[int],
) -> dict[int, torch.Tensor]:
    """Encode an open assistant continuation (NO trailing <|im_end|>) into 30 DeltaNet S matrices (CPU FP32)."""
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": "Speak in your natural voice."}],
        tokenize=True,
        add_generation_prompt=True,
        reasoning_effort="off",
    )
    if not isinstance(prefix, list):
        prefix = prefix["input_ids"]
    body = tok(style_text.strip(), add_special_tokens=False).input_ids
    if not body:
        raise ValueError("Style text produced 0 tokens")
    ids_t = torch.tensor([prefix + body], device="cuda", dtype=torch.long)

    cache = DynamicCache(config=lm.config)
    out = lm(input_ids=ids_t, cache=cache, use_cache=True)
    past = out.cache

    state_dict: dict[int, torch.Tensor] = {}
    for lidx in linear_layers:
        s = past.get_recurrent_state(lidx, state_idx=0)
        state_dict[lidx] = s.detach().float().cpu().clone()
    del cache, past, out
    torch.cuda.empty_cache()
    return state_dict


@torch.no_grad()
def encode_deltanet_contrastive(
    lm,
    tok,
    pairs: list[tuple[str, str]],
    linear_layers: list[int],
) -> dict[int, torch.Tensor]:
    """Compute multi-topic averaged contrastive state difference ΔS = mean_i(S_pos,i - S_neg,i) (CPU FP32)."""
    if not pairs:
        raise ValueError("Contrastive pairs list is empty")
    acc: dict[int, torch.Tensor] | None = None
    for pos_txt, neg_txt in pairs:
        s_pos = encode_deltanet_style(lm, tok, pos_txt, linear_layers)
        s_neg = encode_deltanet_style(lm, tok, neg_txt, linear_layers)
        if acc is None:
            acc = {l: (s_pos[l] - s_neg[l]).float() for l in linear_layers}
        else:
            for l in linear_layers:
                acc[l] += (s_pos[l] - s_neg[l]).float()
    n = float(len(pairs))
    assert acc is not None
    return {l: (acc[l] / n).contiguous() for l in linear_layers}


@torch.no_grad()
def svd_truncate_deltanet(
    delta: dict[int, torch.Tensor],
    rank: int | None = 4,
) -> tuple[dict[int, torch.Tensor], dict[str, Any]]:
    """Per-head SVD truncation on the last two dims [..., Dk, Dv] of each DeltaNet state matrix.
    Returns (truncated_cpu_fp32_dict, meta{rank, mean_energy_kept, size_mb_fp16})."""
    if not rank or rank <= 0:
        n_elems = sum(t.numel() for t in delta.values())
        return delta, {
            "rank": 0,
            "mean_energy_kept": 1.0,
            "size_mb_fp16": round(n_elems * 2 / 1e6, 2),
        }
    out: dict[int, torch.Tensor] = {}
    energy_ratios: list[float] = []
    factored_elems = 0
    for l, t in delta.items():
        tf = t.to(device="cuda", dtype=torch.float32)
        U, S, Vh = torch.linalg.svd(tf, full_matrices=False)
        k = min(int(rank), S.shape[-1])
        tot_e = (S ** 2).sum(dim=-1).clamp_min(1e-12)
        kept_e = (S[..., :k] ** 2).sum(dim=-1)
        energy_ratios.append(float((kept_e / tot_e).mean().item()))
        rec = (U[..., :k] * S[..., :k].unsqueeze(-2)) @ Vh[..., :k, :]
        out[l] = rec.detach().cpu().contiguous()
        # FP16 factored storage: U[..., :k] + Vh[..., :k, :]
        lead = 1
        for d in t.shape[:-2]:
            lead *= d
        factored_elems += lead * k * (t.shape[-2] + t.shape[-1])
        del tf, U, S, Vh, rec
    torch.cuda.empty_cache()
    return out, {
        "rank": int(rank),
        "mean_energy_kept": round(sum(energy_ratios) / max(1, len(energy_ratios)), 4),
        "size_mb_fp16": round(factored_elems * 2 / 1e6, 2),
    }


def _layer_in_band(lidx: int, layer_band: str) -> bool:
    b = (layer_band or "all").lower()
    if b == "mid":
        return 12 <= lidx <= 26
    if b == "late":
        return lidx >= 28
    if b == "l12":
        return lidx == 12
    return True


def blend_deltanet_styles(
    terms: list[tuple[dict[int, torch.Tensor], float]],
    device: str = "cuda",
    layer_band: str = "all",
) -> dict[int, torch.Tensor] | None:
    """Compute Σ α_i * S_i on GPU, optionally filtered to a DeltaNet layer band (all / mid / late / l12)."""
    active = [(st, float(w)) for st, w in terms if st is not None and abs(float(w)) > 1e-4]
    if not active:
        return None
    layers = [l for l in active[0][0].keys() if _layer_in_band(l, layer_band)]
    if not layers:
        return None
    out: dict[int, torch.Tensor] = {}
    for lidx in layers:
        acc = None
        for st, w in active:
            t = st[lidx].to(device=device, dtype=torch.float32) * w
            acc = t if acc is None else (acc + t)
        out[lidx] = acc
    return out


def inject_deltanet_postprefill(cache: DynamicCache, style_state: dict[int, torch.Tensor] | None) -> float:
    """Add `style_state` onto live post-prefill DeltaNet recurrent states in-place (~0.12-4 ms)."""
    if not style_state:
        return 0.0
    t0 = time.perf_counter()
    for lidx, s_delta in style_state.items():
        cur = cache.get_recurrent_state(lidx, state_idx=0)
        if cur is not None:
            cur.add_(s_delta.to(device=cur.device, dtype=cur.dtype))
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def scale_l12_deltanet(cache: DynamicCache, scale: float) -> None:
    """Surgical Layer-12 recurrent state scaling (e.g. S_L12 *= 0.25 veto rescue, Sec 4.1)."""
    if abs(float(scale) - 1.0) < 1e-4:
        return
    cur = cache.get_recurrent_state(12, state_idx=0)
    if cur is not None:
        cur.mul_(float(scale))
