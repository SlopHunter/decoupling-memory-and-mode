"""benchmarks/backends.py — Unified evaluation backends for Qwen4 QSA-10, Hybrid/Dense HF models, and External RAG.

Supported backends:
  - qwen4_stock         : Full sequential Qwen4-35B-A3B-FP8 (40L: 30 DeltaNet + 10 QSA)
  - qwen4_l12_rescue    : Full sequential Qwen4 + single-layer S_L12 *= 0.25 rescue
  - qwen4_qsa10_direct  : Independently-encoded QSA-10 INT4-g64 slots (0 DeltaNet), direct mount
  - qwen4_qsa10_paged   : Zero-context 128d `no_rope` `q_idx` paging (top-W + ±1 pad, scales to 3M+)
  - qwen4_qsa10_debiased: Null-query hubness-debiased L3+L7 slot routing + adaptive top-K mount
  - rag_ext             : External dense RAG (Qwen3-Embedding-0.6B) + target LLM
  - hf_stock            : Generic HF sequential baseline (Qwen3.5-9B, Nemotron-3-Nano-4B, Mistral-7B, Gemma-4)
  - hf_zero_state       : Sequential prefill then wipe recurrent/Mamba/DeltaNet states before decode
"""
from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from benchmarks.ruler_tasks import BenchmarkSample

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question directly and concisely "
    "using only the provided context. Do not add preamble."
)


@dataclass
class EvalResult:
    prediction: str
    ttft_ms: float
    mount_ms: float
    decode_tok_s: float
    peak_vram_gb: float
    mounted_tokens: int
    meta: dict[str, Any] = field(default_factory=dict)


class EvalBackend:
    name: str = "base"

    def evaluate(self, sample: BenchmarkSample, max_new_tokens: int = 96) -> EvalResult:
        raise NotImplementedError

    def evaluate_multi(
        self, sample: BenchmarkSample, max_new_tokens: int = 96
    ) -> dict[str, EvalResult]:
        """Default single-mode wrapper; multi-mode backends override to share encode/prefill."""
        return {self.name: self.evaluate(sample, max_new_tokens=max_new_tokens)}

    def close(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _clone_cache_tensors(obj: Any, device: str | torch.device | None = None) -> Any:
    """Recursively clone torch.Tensors (including inside transformers 5.x CacheLayer objects)."""
    import copy

    if isinstance(obj, torch.Tensor):
        return obj.to(device).clone() if device is not None else obj.clone()
    if isinstance(obj, list):
        return [_clone_cache_tensors(x, device=device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_cache_tensors(x, device=device) for x in obj)
    if isinstance(obj, dict):
        return {k: _clone_cache_tensors(v, device=device) for k, v in obj.items()}
    if hasattr(obj, "__dict__"):
        dup = copy.copy(obj)
        for k, v in obj.__dict__.items():
            if isinstance(v, (torch.Tensor, list, tuple, dict)):
                setattr(dup, k, _clone_cache_tensors(v, device=device))
        return dup
    return obj


def _clone_dynamic_cache(cache, device: str | torch.device | None = None):
    import copy

    new_cache = copy.copy(cache)
    for k, v in cache.__dict__.items():
        if isinstance(v, (torch.Tensor, list, tuple, dict)):
            setattr(new_cache, k, _clone_cache_tensors(v, device=device))
    return new_cache


# ---------------------------------------------------------------------------
# Helpers for Qwen4 greedy generation from a pre-populated DynamicCache
# ---------------------------------------------------------------------------

@torch.no_grad()
def _qwen4_prefill_and_decode(
    lm,
    lm_head,
    tok,
    cache,
    M: int,
    query_suffix_ids: list[int],
    max_new_tokens: int = 96,
    post_prefill_hook=None,
) -> tuple[str, float, float, int]:
    """Run query suffix prefill on top of `cache` at positions [M..M+Q), then greedy decode."""
    device = torch.device("cuda")
    Q = len(query_suffix_ids)
    q_ids = torch.tensor([query_suffix_ids], device=device, dtype=torch.long)
    pos_ids = torch.arange(M, M + Q, device=device, dtype=torch.long).view(1, 1, Q).expand(3, 1, Q)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = lm(
        input_ids=q_ids,
        position_ids=pos_ids,
        past_key_values=cache,
        use_cache=True,
    )
    if post_prefill_hook is not None:
        post_prefill_hook(cache)

    next_tok = int(lm_head(out.last_hidden_state[:, -1, :]).argmax(dim=-1).item())
    torch.cuda.synchronize()
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(tok.eos_token_id)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(im_end)

    gen: list[int] = []
    cur_pos = M + Q
    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens):
        if next_tok in eos_ids:
            break
        gen.append(next_tok)
        inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        p = torch.tensor([cur_pos], device=device, dtype=torch.long).view(1, 1, 1).expand(3, 1, 1)
        out = lm(input_ids=inp, position_ids=p, past_key_values=cache, use_cache=True)
        next_tok = int(lm_head(out.last_hidden_state[:, -1, :]).argmax(dim=-1).item())
        cur_pos += 1
    torch.cuda.synchronize()
    dec_s = max(1e-6, time.perf_counter() - t_dec0)
    decode_tok_s = len(gen) / dec_s if gen else 0.0
    text = tok.decode(gen, skip_special_tokens=True).strip()
    return text, ttft_ms, decode_tok_s, len(gen)


# ---------------------------------------------------------------------------
# Qwen4 Stock & L12-Rescue Backend
# ---------------------------------------------------------------------------

class Qwen4StockBackend(EvalBackend):
    """Full sequential Qwen4-35B-A3B-FP8 (all 40L), with optional S_L12 scaling rescue.
    When `multi_modes=True`, prefills ONCE and decodes both `qwen4_stock` and `qwen4_l12_rescue`."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen4-35B-A3B-FP8",
        l12_scale: float | None = None,
        reasoning_effort: str = "off",
        multi_modes: bool = False,
    ):
        from apps.qwen4_qsa10_engine import load_qwen4_qsa10

        self.multi_modes = multi_modes
        self.l12_scale = l12_scale if l12_scale is not None else (0.25 if multi_modes else None)
        if multi_modes:
            self.name = "qwen4_stock_multi"
        else:
            self.name = "qwen4_l12_rescue" if self.l12_scale is not None else "qwen4_stock"
        self.reasoning_effort = reasoning_effort
        self.bundle = load_qwen4_qsa10(model_id=model_id)
        self.lm = self.bundle["lm"]
        self.lm_head = self.bundle["lm_head"]
        self.tok = self.bundle["tok"]

    @torch.no_grad()
    def _prefill_base(self, sample: BenchmarkSample):
        from transformers import DynamicCache

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{sample.context}\n\n{sample.query}"},
        ]
        prompt = self.tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=self.reasoning_effort,
        )
        ids = self.tok.encode(prompt, add_special_tokens=False)
        n_ctx = len(ids)

        device = torch.device("cuda")
        cache = DynamicCache(config=self.lm.config)
        step = 1024
        cur = 0
        split_at = max(1, n_ctx - 64)
        prefill_s = 0.0
        while cur < split_at:
            end = min(cur + step, split_at)
            chunk = torch.tensor([ids[cur:end]], device=device, dtype=torch.long)
            pos = torch.arange(cur, end, device=device, dtype=torch.long).view(1, 1, end - cur).expand(3, 1, end - cur)
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            self.lm(input_ids=chunk, position_ids=pos, past_key_values=cache, use_cache=True)
            torch.cuda.synchronize()
            prefill_s += time.perf_counter() - tc0
            cur = end
            if cur < split_at:
                # Thermal/VRM breather between chunks for GB10 stability (excluded from mount_ms)
                time.sleep(0.5)
        mount_ms = prefill_s * 1000.0
        return cache, ids, split_at, n_ctx, mount_ms

    @torch.no_grad()
    def evaluate_multi(
        self, sample: BenchmarkSample, max_new_tokens: int = 96
    ) -> dict[str, EvalResult]:
        if not self.multi_modes:
            return {self.name: self.evaluate(sample, max_new_tokens=max_new_tokens)}

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        base_cache, ids, split_at, n_ctx, mount_ms = self._prefill_base(sample)
        tail_ids = ids[split_at:]

        # Branch 1: snapshot rescue cache to CPU BEFORE stock mutates base_cache (avoids double-counting GPU VRAM)
        rescue_cache_cpu = _clone_dynamic_cache(base_cache, device="cpu")

        text_s, ttft_s, dec_s, ngen_s = _qwen4_prefill_and_decode(
            self.lm, self.lm_head, self.tok, base_cache, split_at, tail_ids, max_new_tokens=max_new_tokens
        )
        peak_gb_s = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del base_cache
        torch.cuda.empty_cache()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rescue_cache = _clone_dynamic_cache(rescue_cache_cpu, device="cuda")
        del rescue_cache_cpu
        if hasattr(rescue_cache, "get_recurrent_state"):
            st12 = rescue_cache.get_recurrent_state(12)
            if st12 is not None and isinstance(st12, torch.Tensor):
                st12.mul_(self.l12_scale)
        elif hasattr(rescue_cache, "recurrent_states"):
            if len(rescue_cache.recurrent_states) > 12 and rescue_cache.recurrent_states[12] is not None:
                rescue_cache.recurrent_states[12].mul_(self.l12_scale)

        text_r, ttft_r, dec_r, ngen_r = _qwen4_prefill_and_decode(
            self.lm, self.lm_head, self.tok, rescue_cache, split_at, tail_ids, max_new_tokens=max_new_tokens
        )
        peak_gb_r = max(peak_gb_s, torch.cuda.max_memory_allocated() / (1024 ** 3))
        del rescue_cache
        torch.cuda.empty_cache()
        # Brief inter-sample cooldown to prevent VRM/thermal soak across long sweeps
        time.sleep(2.0)

        return {
            "qwen4_stock": EvalResult(
                prediction=text_s,
                ttft_ms=ttft_s,
                mount_ms=mount_ms,
                decode_tok_s=dec_s,
                peak_vram_gb=round(peak_gb_s, 3),
                mounted_tokens=n_ctx,
                meta={"n_gen": ngen_s, "l12_scale": None, "shared_prefill": True},
            ),
            "qwen4_l12_rescue": EvalResult(
                prediction=text_r,
                ttft_ms=ttft_r,
                mount_ms=mount_ms,
                decode_tok_s=dec_r,
                peak_vram_gb=round(peak_gb_r, 3),
                mounted_tokens=n_ctx,
                meta={"n_gen": ngen_r, "l12_scale": self.l12_scale, "shared_prefill": True},
            ),
        }

    @torch.no_grad()
    def evaluate(self, sample: BenchmarkSample, max_new_tokens: int = 96) -> EvalResult:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        cache, ids, split_at, n_ctx, mount_ms = self._prefill_base(sample)
        if self.l12_scale is not None:
            if hasattr(cache, "get_recurrent_state"):
                st12 = cache.get_recurrent_state(12)
                if st12 is not None and isinstance(st12, torch.Tensor):
                    st12.mul_(self.l12_scale)
            elif hasattr(cache, "recurrent_states"):
                if len(cache.recurrent_states) > 12 and cache.recurrent_states[12] is not None:
                    cache.recurrent_states[12].mul_(self.l12_scale)

        tail_ids = ids[split_at:]
        text, ttft_ms, dec_tps, n_gen = _qwen4_prefill_and_decode(
            self.lm, self.lm_head, self.tok, cache, split_at, tail_ids, max_new_tokens=max_new_tokens
        )
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del cache
        torch.cuda.empty_cache()
        time.sleep(1.5)
        return EvalResult(
            prediction=text,
            ttft_ms=ttft_ms,
            mount_ms=mount_ms,
            decode_tok_s=dec_tps,
            peak_vram_gb=round(peak_gb, 3),
            mounted_tokens=n_ctx,
            meta={"n_gen": n_gen, "l12_scale": self.l12_scale},
        )


# ---------------------------------------------------------------------------
# Qwen4 QSA-10 Memory Slot Backend (Direct / Zero-Context Paged / Debiased)
# ---------------------------------------------------------------------------

class Qwen4QSA10Backend(EvalBackend):
    """Zero-training, zero-DeltaNet QSA-10 INT4-g64 memory slot backend.
    Supports single mode ('direct'|'paged'|'debiased') or 'multi' (encodes chunks ONCE,
    then evaluates direct + paged + debiased on the identical encoded slot bank — 3x faster!)."""

    def __init__(
        self,
        mode: str = "paged",  # "direct" | "paged" | "debiased" | "multi"
        model_id: str = "Qwen/Qwen4-35B-A3B-FP8",
        reasoning_effort: str = "off",
        top_windows: int = 48,
        pad_neighbors: int = 1,
        window_tokens: int = 128,
        top_slots_debiased: int = 3,
        multi_modes: tuple[str, ...] = ("direct", "paged", "debiased"),
    ):
        from apps.qwen4_qsa10_engine import (
            encode_ids_qsa10,
            get_qsa10_header_ids,
            load_qwen4_qsa10,
            pack_qsa10_raw,
        )

        assert mode in ("direct", "paged", "debiased", "multi")
        self.mode = mode
        self.multi_modes = multi_modes
        self.name = f"qwen4_qsa10_{mode}"
        self.reasoning_effort = reasoning_effort
        self.top_windows = top_windows
        self.pad_neighbors = pad_neighbors
        self.window_tokens = window_tokens
        self.top_slots_debiased = top_slots_debiased

        self.bundle = load_qwen4_qsa10(model_id=model_id)
        self.lm = self.bundle["lm"]
        self.lm_head = self.bundle["lm_head"]
        self.tok = self.bundle["tok"]
        self.qsa_layers = self.bundle["qsa_layers"]
        self.header_ids = self.bundle["header_ids_map"][reasoning_effort]
        self.header_packed = self.bundle["header_packed_map"][reasoning_effort]

    def _encode_chunks(self, chunks: list[str]) -> tuple[list[dict[str, Any]], float]:
        from apps.qwen4_qsa10_engine import encode_nibble_chunk_with_sink

        encode_s = 0.0
        slots: list[dict[str, Any]] = []
        n_chunks = len(chunks)
        for idx, ch in enumerate(chunks):
            ch_ids = self.tok.encode(ch + "\n\n", add_special_tokens=False)
            if not ch_ids:
                continue
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            q4_kv, _ = encode_nibble_chunk_with_sink(
                self.lm, ch_ids, self.header_ids, self.qsa_layers
            )
            torch.cuda.synchronize()
            encode_s += time.perf_counter() - tc0
            slots.append({"id": f"chunk_{idx:04d}", "q4_kv": q4_kv, "n_tok": len(ch_ids)})
            if idx + 1 < n_chunks:
                # Brief GB10 VRM/thermal breather between 2k-tok chunk prefills (excluded from encode_ms)
                time.sleep(0.2)
        return slots, encode_s * 1000.0

    @torch.no_grad()
    def _route_debiased_slots(
        self,
        bank,
        q_norm_by_layer: dict[int, torch.Tensor],
        slots: list[dict[str, Any]],
    ) -> tuple[list[int], dict[str, Any]]:
        """Null-query hubness-debiased early-layer (L3+L7) slot routing."""
        early_layers = [l for l in (3, 7) if l in q_norm_by_layer]
        if not early_layers:
            early_layers = self.qsa_layers[:2]

        # Capture 2 null queries to estimate per-slot directional hubness
        null_queries = [
            "What is the summary of the provided text?",
            "List the main details mentioned above.",
        ]
        from apps.qwen4_qsa10_engine import get_qsa10_header_and_query_ids

        def slot_scores_for_q(q_by_layer: dict[int, torch.Tensor]) -> torch.Tensor:
            n_slots = len(slots)
            scores = torch.zeros(n_slots, device="cuda", dtype=torch.float32)
            for lidx in early_layers:
                qn = q_by_layer[lidx].float()  # [Q, nh, 128]
                inv_sqrt = 1.0 / math.sqrt(qn.shape[-1])
                k_full = bank.gpu_k_norm[lidx].float()  # [B, 128]
                # Per-query-token block score: [Q, B] (Eq. 3)
                tok_blk = torch.matmul(qn, k_full.t()).relu().sum(dim=1) * inv_sqrt
                Q_len = tok_blk.shape[0]
                per_tok_slot = torch.zeros((Q_len, n_slots), device="cuda", dtype=torch.float32)
                for si, (g0, L) in enumerate(zip(bank.chunk_starts, bank.chunk_lens)):
                    b0 = g0 // 4
                    b1 = min(bank.n_blocks, (g0 + L) // 4)
                    if b1 > b0:
                        per_tok_slot[:, si] = tok_blk[:, b0:b1].max(dim=1).values
                p75 = torch.quantile(per_tok_slot, 0.75, dim=1, keepdim=True) if n_slots > 1 else 0.0
                scores += (per_tok_slot - p75).clamp_min(0.0).sum(dim=0)
            return scores

        raw_scores = slot_scores_for_q(q_norm_by_layer)
        null_acc = torch.zeros_like(raw_scores)
        for nq in null_queries:
            h_ids, q_ids = get_qsa10_header_and_query_ids(
                self.tok, SYSTEM_PROMPT, [{"role": "user", "content": nq}], self.reasoning_effort
            )
            nq_map, _ = bank.capture_zerocontext_q(h_ids, q_ids)
            null_acc += slot_scores_for_q(nq_map)
        null_base = null_acc / len(null_queries)
        debiased = (raw_scores - null_base).cpu().tolist()

        ranked = sorted(range(len(slots)), key=lambda i: debiased[i], reverse=True)
        top_k = ranked[: min(self.top_slots_debiased, len(slots))]
        return sorted(top_k), {
            "ranked_top5": [(i, round(debiased[i], 3)) for i in ranked[:5]],
        }

    def _compute_paged_needle_metrics(
        self,
        sample: BenchmarkSample,
        bank,
        sel_wins: list[int],
        win_rank_map: dict[int, int],
    ) -> tuple[float | None, int | None, float]:
        """Compute exact token/window-level needle recall for paged window mounting."""
        ranges = bank._ranges_from_windows(sel_wins)
        chunk_slices = bank._chunk_slices_for_ranges(ranges)
        mounted_toks = sum(lb - la for _, la, lb in chunk_slices)
        mounted_frac = round(mounted_toks / max(1, bank.M), 4)

        if not sample.needle_texts:
            return None, None, mounted_frac

        mounted_by_chunk: dict[int, list[tuple[int, int]]] = {}
        for ci, la, lb in chunk_slices:
            mounted_by_chunk.setdefault(ci, []).append((la, lb))

        hits = 0
        total = 0
        best_rank: int | None = None
        win_sz = bank.window_tokens

        for nt in sample.needle_texts:
            if not nt:
                continue
            found_span = None
            for ci, ch in enumerate(sample.chunks):
                pos = ch.find(nt)
                if pos != -1:
                    t0 = len(self.tok.encode(ch[:pos], add_special_tokens=False))
                    t1 = len(self.tok.encode(ch[: pos + len(nt)], add_special_tokens=False))
                    if t1 <= t0:
                        t1 = t0 + 1
                    found_span = (ci, t0, t1)
                    break
            if found_span is None:
                continue
            total += 1
            ci, t0, t1 = found_span
            ov = sum(
                max(0, min(t1, lb) - max(t0, la))
                for la, lb in mounted_by_chunk.get(ci, [])
            )
            if ov / max(1, t1 - t0) >= 0.5:
                hits += 1
            if ci < len(bank.chunk_starts):
                g0 = bank.chunk_starts[ci] + t0
                g1 = bank.chunk_starts[ci] + t1
                for w in range(g0 // win_sz, (max(g0, g1 - 1) // win_sz) + 1):
                    r = win_rank_map.get(w)
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r

        recall = round(hits / total, 4) if total > 0 else None
        return recall, best_rank, mounted_frac

    @torch.no_grad()
    def _eval_one_mode(
        self,
        mode: str,
        sample: BenchmarkSample,
        slots: list[dict[str, Any]],
        encode_ms: float,
        hdr_ids: list[int],
        q_suffix_ids: list[int],
        bank=None,
        q_map=None,
        zc_ms: float = 0.0,
        max_new_tokens: int = 96,
    ) -> EvalResult:
        from apps.qwen4_qsa10_engine import mount_qsa10_direct

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        meta: dict[str, Any] = {"encode_ms": round(encode_ms, 1), "n_slots": len(slots)}

        if mode == "direct":
            cache, M, _, mount_ms = mount_qsa10_direct(
                self.lm, self.header_packed, slots, self.qsa_layers
            )
        elif mode == "paged":
            meta["zc_q_ms"] = round(zc_ms, 1)
            sel_wins, _, win_rank_map, scan_ms = bank.scan_windows(
                q_map,
                top_windows=self.top_windows,
                pad_neighbors=self.pad_neighbors,
            )
            cache, M, _, slot_ranks, mount_ms = bank.mount_selected_windows(
                self.header_packed, sel_wins, win_rank_map
            )
            meta["scan_ms"] = round(scan_ms, 1)
            meta["n_selected_windows"] = len(sel_wins)
            win_recall, best_rank, mounted_frac = self._compute_paged_needle_metrics(
                sample, bank, sel_wins, win_rank_map
            )
            meta["mounted_frac"] = mounted_frac
            meta["needle_window_recall"] = win_recall
            meta["needle_best_window_rank"] = best_rank
            meta["needle_chunk_recall"] = (
                win_recall
                if win_recall is not None
                else (mounted_frac if sample.needle_chunk_indices else None)
            )
        else:  # debiased
            meta["zc_q_ms"] = round(zc_ms, 1)
            chosen_idxs, route_info = self._route_debiased_slots(bank, q_map, slots)
            chosen_slots = [slots[i] for i in chosen_idxs]
            cache, M, _, mount_ms = mount_qsa10_direct(
                self.lm, self.header_packed, chosen_slots, self.qsa_layers
            )
            meta["chosen_slots"] = chosen_idxs
            meta.update(route_info)
            hit_chunks = [ci for ci in sample.needle_chunk_indices if ci in chosen_idxs]
            meta["needle_chunk_recall"] = (
                round(len(hit_chunks) / len(sample.needle_chunk_indices), 4)
                if sample.needle_chunk_indices
                else None
            )

        text, ttft_ms, dec_tps, n_gen = _qwen4_prefill_and_decode(
            self.lm, self.lm_head, self.tok, cache, M, q_suffix_ids, max_new_tokens=max_new_tokens
        )
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        meta["n_gen"] = n_gen
        del cache
        torch.cuda.empty_cache()
        time.sleep(1.5)
        return EvalResult(
            prediction=text,
            ttft_ms=ttft_ms,
            mount_ms=mount_ms,
            decode_tok_s=dec_tps,
            peak_vram_gb=round(peak_gb, 3),
            mounted_tokens=M,
            meta=meta,
        )

    @torch.no_grad()
    def evaluate_multi(
        self, sample: BenchmarkSample, max_new_tokens: int = 96
    ) -> dict[str, EvalResult]:
        from apps.qwen4_qsa10_engine import QSA10PagedBank, get_qsa10_header_and_query_ids

        modes = self.multi_modes if self.mode == "multi" else (self.mode,)
        slots, encode_ms = self._encode_chunks(sample.chunks)
        hdr_ids, q_suffix_ids = get_qsa10_header_and_query_ids(
            self.tok,
            SYSTEM_PROMPT,
            [{"role": "user", "content": sample.query}],
            reasoning_effort=self.reasoning_effort,
        )

        need_bank = any(m in ("paged", "debiased") for m in modes)
        bank = None
        q_map = None
        zc_ms = 0.0
        if need_bank:
            bank = QSA10PagedBank(self.lm, slots, self.qsa_layers, window_tokens=self.window_tokens)
            q_map, zc_ms = bank.capture_zerocontext_q(hdr_ids, q_suffix_ids)

        results: dict[str, EvalResult] = {}
        try:
            for m in modes:
                results[f"qwen4_qsa10_{m}"] = self._eval_one_mode(
                    m,
                    sample,
                    slots,
                    encode_ms,
                    hdr_ids,
                    q_suffix_ids,
                    bank=bank,
                    q_map=q_map,
                    zc_ms=zc_ms,
                    max_new_tokens=max_new_tokens,
                )
        finally:
            if bank is not None:
                del bank
            del slots
            gc.collect()
            torch.cuda.empty_cache()
            time.sleep(1.5)
        return results

    @torch.no_grad()
    def evaluate(self, sample: BenchmarkSample, max_new_tokens: int = 96) -> EvalResult:
        res_map = self.evaluate_multi(sample, max_new_tokens=max_new_tokens)
        return next(iter(res_map.values()))


# ---------------------------------------------------------------------------
# External Dense RAG Baseline (Qwen3-Embedding-0.6B + target LLM)
# ---------------------------------------------------------------------------

class ExternalRAGBackend(EvalBackend):
    """External dense embedding (Qwen3-Embedding-0.6B) or Okapi BM25 RAG baseline + sequential LLM.
    Supports optional fine-grained re-chunking (`rag_subchunk_words`, e.g. 192 words ~= 256 tokens)
    over `sample.context` so identical samples can be evaluated at 256-token vs 2,048-token granularity
    without truncating long CWE chunks."""

    def __init__(
        self,
        llm_backend: EvalBackend,
        embed_model_id: str = "Qwen/Qwen3-Embedding-0.6B",
        top_k: int = 8,
        retriever_mode: str = "dense",
        rag_subchunk_words: int | None = None,
    ):
        self.retriever_mode = retriever_mode
        self.rag_subchunk_words = rag_subchunk_words
        gran = f"sub{rag_subchunk_words}w" if rag_subchunk_words else "slot2k"
        if retriever_mode == "bm25":
            self.name = f"rag_bm25_{gran}_{llm_backend.name}"
            self.emb_tok = None
            self.emb_model = None
        else:
            from transformers import AutoModel, AutoTokenizer

            self.name = (
                f"rag_ext_{llm_backend.name}"
                if rag_subchunk_words is None
                else f"rag_ext_{gran}_{llm_backend.name}"
            )
            self.emb_tok = AutoTokenizer.from_pretrained(embed_model_id, trust_remote_code=True)
            self.emb_model = AutoModel.from_pretrained(
                embed_model_id, dtype=torch.bfloat16, trust_remote_code=True
            ).to("cuda").eval()
        self.llm_backend = llm_backend
        self.top_k = top_k

    @staticmethod
    def _rechunk_by_words(text: str, max_words: int) -> list[str]:
        """Split text into ~max_words passages while respecting paragraph/line boundaries where possible."""
        out: list[str] = []
        cur: list[str] = []
        cur_w = 0
        for line in text.splitlines():
            line_s = line.strip()
            if not line_s:
                continue
            words = line_s.split()
            if len(words) > max_words:
                if cur:
                    out.append(" ".join(cur))
                    cur, cur_w = [], 0
                for i in range(0, len(words), max_words):
                    out.append(" ".join(words[i : i + max_words]))
                continue
            if cur_w + len(words) > max_words and cur:
                out.append(" ".join(cur))
                cur, cur_w = [], 0
            cur.append(line_s)
            cur_w += len(words)
        if cur:
            out.append(" ".join(cur))
        return out if out else [text]

    @staticmethod
    def _bm25_topk(chunks: list[str], query: str, k: int, k1: float = 1.5, b: float = 0.75) -> tuple[list[int], float, float]:
        import math
        import re
        from collections import Counter

        t0 = time.perf_counter()
        tok_re = re.compile(r"[a-z0-9_]+")
        doc_toks = [tok_re.findall(c.lower()) for c in chunks]
        n_docs = len(doc_toks)
        avgdl = sum(len(d) for d in doc_toks) / max(1, n_docs)
        df: Counter[str] = Counter()
        tfs = []
        for d in doc_toks:
            c = Counter(d)
            tfs.append(c)
            for w in c:
                df[w] += 1
        offline_ms = (time.perf_counter() - t0) * 1000.0

        tq = time.perf_counter()
        q_terms = tok_re.findall(query.lower())
        scores = []
        for i, c in enumerate(tfs):
            dl = len(doc_toks[i])
            sc = 0.0
            for w in q_terms:
                f = c.get(w, 0)
                if f == 0:
                    continue
                n_w = df.get(w, 0)
                idf = math.log(1.0 + (n_docs - n_w + 0.5) / (n_w + 0.5))
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1e-6, avgdl)))
            scores.append(sc)
        ranked = sorted(range(n_docs), key=lambda idx: scores[idx], reverse=True)[:k]
        online_q_ms = (time.perf_counter() - tq) * 1000.0
        return sorted(ranked), offline_ms, online_q_ms

    @torch.no_grad()
    def _embed(self, texts: list[str], batch_size: int = 16) -> torch.Tensor:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.emb_tok(
                batch, padding=True, truncation=True, max_length=2048, return_tensors="pt"
            ).to("cuda")
            out = self.emb_model(**enc)
            # Last-token pooling (standard for Qwen3-Embedding)
            seq_lens = enc["attention_mask"].sum(dim=1) - 1
            pooled = out.last_hidden_state[torch.arange(len(batch), device="cuda"), seq_lens]
            vecs.append(F.normalize(pooled.float(), p=2, dim=-1))
        return torch.cat(vecs, dim=0)

    def evaluate(self, sample: BenchmarkSample, max_new_tokens: int = 96) -> EvalResult:
        chunks = (
            self._rechunk_by_words(sample.context, self.rag_subchunk_words)
            if self.rag_subchunk_words
            else sample.chunks
        )
        k = min(self.top_k, len(chunks))
        if self.retriever_mode == "bm25":
            top_idxs, offline_ms, online_q_ms = self._bm25_topk(chunks, sample.query, k=k)
        else:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            chunk_vecs = self._embed(chunks)
            torch.cuda.synchronize()
            offline_ms = (time.perf_counter() - t0) * 1000.0

            tq = time.perf_counter()
            q_vec = self._embed([f"Instruct: Retrieve passages that answer the query.\nQuery: {sample.query}"])
            sims = (chunk_vecs @ q_vec.t()).squeeze(-1)
            top_idxs = sorted(torch.topk(sims, k=k).indices.cpu().tolist())
            torch.cuda.synchronize()
            online_q_ms = (time.perf_counter() - tq) * 1000.0

        rag_ms = offline_ms + online_q_ms
        sub_chunks = [chunks[i] for i in top_idxs]
        joined_sub = "\n\n".join(sub_chunks)
        sub_sample = BenchmarkSample(
            sample_id=sample.sample_id,
            suite=sample.suite,
            task=sample.task,
            target_length=sample.target_length,
            context=joined_sub,
            chunks=sub_chunks,
            query=sample.query,
            answers=sample.answers,
            needle_chunk_indices=sample.needle_chunk_indices,
            needle_texts=sample.needle_texts,
            meta=sample.meta,
        )
        res = self.llm_backend.evaluate(sub_sample, max_new_tokens=max_new_tokens)
        llm_prefill_ms = res.mount_ms
        if self.rag_subchunk_words is None and sample.needle_chunk_indices:
            hit_chunks = [ci for ci in sample.needle_chunk_indices if ci in top_idxs]
            n_rec = round(len(hit_chunks) / len(sample.needle_chunk_indices), 4)
        elif sample.needle_texts:
            hits = sum(1 for nt in sample.needle_texts if nt.strip() and nt.strip() in joined_sub)
            n_rec = round(hits / len(sample.needle_texts), 4)
        else:
            n_rec = None

        res.meta["rag_ms"] = round(rag_ms, 1)
        res.meta["rag_offline_embed_ms"] = round(offline_ms, 1)
        res.meta["rag_online_query_ms"] = round(online_q_ms, 1)
        res.meta["llm_prefill_ms"] = round(llm_prefill_ms, 1)
        res.meta["rag_n_total_chunks"] = len(chunks)
        res.meta["rag_k_retrieved"] = k
        res.meta["rag_top_idxs"] = top_idxs
        res.meta["needle_chunk_recall"] = n_rec
        # Keep res.mount_ms compatible while storing exact online_mount_ms = llm_prefill_ms + online_q_ms
        res.meta["online_mount_ms"] = round(llm_prefill_ms + online_q_ms, 1)
        res.mount_ms = llm_prefill_ms + online_q_ms
        return res


# ---------------------------------------------------------------------------
# Generic HuggingFace Hybrid/Dense Backend (Qwen3.5-9B, Nemotron-3-Nano-4B, Mistral-7B)
# ---------------------------------------------------------------------------

class GenericHFBackend(EvalBackend):
    """Generic HF backend for BF16 models (Qwen3.5-9B, Nemotron-3-Nano-4B, Mistral-7B, Gemma-4)."""

    def __init__(
        self,
        model_id: str,
        zero_recurrent_state: bool = False,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.zero_recurrent_state = zero_recurrent_state
        self.name = "hf_zero_state" if zero_recurrent_state else "hf_stock"
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        ).eval()

    @torch.no_grad()
    def evaluate(self, sample: BenchmarkSample, max_new_tokens: int = 96) -> EvalResult:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{sample.context}\n\n{sample.query}"},
        ]
        try:
            prompt = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            prompt = f"{SYSTEM_PROMPT}\n\n{sample.context}\n\n{sample.query}\nAnswer:"

        enc = self.tok(prompt, return_tensors="pt").to(self.model.device)
        n_ctx = int(enc["input_ids"].shape[1])

        t0 = time.perf_counter()
        if not self.zero_recurrent_state:
            out_ids = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
            torch.cuda.synchronize()
            total_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = out_ids[0, n_ctx:].tolist()
            text = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            return EvalResult(
                prediction=text,
                ttft_ms=total_ms,
                mount_ms=0.0,
                decode_tok_s=len(gen_ids) / max(1e-6, total_ms / 1000.0),
                peak_vram_gb=round(peak_gb, 3),
                mounted_tokens=n_ctx,
                meta={"n_gen": len(gen_ids), "model_id": self.model_id},
            )

        # Prefill context, wipe recurrent/Mamba/DeltaNet states, then decode
        out = self.model(**enc, use_cache=True)
        cache = out.past_key_values
        wiped = 0
        if hasattr(cache, "layers") and hasattr(cache, "get_recurrent_state"):
            for i in range(len(cache.layers)):
                for getter in ("get_recurrent_state", "get_conv_state"):
                    try:
                        st = getattr(cache, getter)(i)
                    except (ValueError, IndexError, AttributeError):
                        continue
                    if st is not None and isinstance(st, torch.Tensor):
                        st.zero_()
                        wiped += 1
        for attr in ("recurrent_states", "ssm_states", "conv_states"):
            states = getattr(cache, attr, None)
            if states is not None:
                for st in states:
                    if st is not None and isinstance(st, torch.Tensor):
                        st.zero_()
                        wiped += 1

        next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        gen_ids: list[int] = []
        t_dec0 = time.perf_counter()
        for _ in range(max_new_tokens):
            if next_tok == self.tok.eos_token_id:
                break
            gen_ids.append(next_tok)
            inp = torch.tensor([[next_tok]], device=self.model.device, dtype=torch.long)
            out = self.model(input_ids=inp, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_tok = int(out.logits[:, -1, :].argmax(dim=-1).item())
        torch.cuda.synchronize()
        dec_s = max(1e-6, time.perf_counter() - t_dec0)
        text = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        del cache
        torch.cuda.empty_cache()
        time.sleep(1.5)
        return EvalResult(
            prediction=text,
            ttft_ms=ttft_ms,
            mount_ms=0.0,
            decode_tok_s=len(gen_ids) / dec_s if gen_ids else 0.0,
            peak_vram_gb=round(peak_gb, 3),
            mounted_tokens=n_ctx,
            meta={"n_gen": len(gen_ids), "wiped_state_tensors": wiped, "model_id": self.model_id},
        )
