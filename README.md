# Decoupling Memory and Mode in Hybrid Attention–Recurrence LLMs

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](paper/main.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25444469.svg)](https://doi.org/10.5281/zenodo.25444469)

Sparse-indexed hybrid attention–recurrence LLMs (`Qwen4-35B-A3B`, with BF16 cross-architecture controls on `Qwen3.5-9B`, `Nemotron-3-Nano-4B`, and `Mistral-7B`) naturally split labor between an **episodic memory lane** (sparse attention) and a **low-rank global mode lane** (Gated DeltaNet / Mamba-2 recurrence). Decoupling them—instead of stitching recurrent states across cached chunks—turns standard pretrained hybrid weights into a modular serving substrate with **zero training**:

* **Multi-million-token modular memory on consumer RAM/NVMe:** Pre-encode documents once into `INT4-g64` QSA KV cartridges (`5.44 GB / 10^6` tokens, decimal SI) + GPU-resident indexer keys (`640 MB / 10^6` tokens), and dynamically page/mount relevant windows **per turn** with no positional context cap—evaluated up to **3.2M unique tokens** ($>3\times$ the $2^{20}$ native limit; linear storage extrapolates past `10M+` tokens, with retrieval crowding beyond 3.2M untested) at **1.33 s end-to-end TTFT** and **93.8% synthetic multi-fact needle recall**—running **~10–13× faster end-to-end** than budget-matched fine-chunk ($\le 192$-word, $\sim 256$-token-target, top-56) dense (`ExtRAG-256`) and lexical (`BM25-256`) RAG on single-hop NIAH/QA at 64k under eager prefill (**17–20× faster** and **+48.0 pp** higher on `niah_single_2@64k` vs. slot-matched 2k-token dense RAG).
* **Bleed-free multi-entity document banks:** Reconcile sequential wiping via *state-coupled key drift* (`Qwen 4`, `Qwen3.5-9B`, `Nemotron-3-Nano-4B`), diagnose identical-template *rank-1 key collapse* across four architectures (including pure dense GQA `Mistral-7B` and pure-NoPE `Nemotron-3-Nano-4B`), and eliminate cross-entity bleed on `Qwen 4` (**256/260 = 98.5% recall**, **88/90 exact**, **0 bleeds**, **309 ms end-to-end TTFT** vs. **28.98 s** cold Stock sequential ceiling = **94× faster**) via trap-disjoint encode-time stubs + hubness-debiased early-layer routing (alongside a zero-dummy mini-batch co-encoding alternative).
* **Per-turn, zero-prompt-token behavioral & format steering:** Hot-swap, scale, or remove **1.97 MB** `Rank-4` contrastive state differences ($\Delta S$) post-prefill in **~0.95 ms per turn** (synchronized)—no weight edits, no re-prefill, and **0 prompt tokens**—matching an explicit JSON system prompt (**80/80 = 100.0% valid JSON**, **98.2% fact recall**, **0 factual bleeds**; weaker soft prior on unconstrained prose). Decomposing $\Delta S$ against both pair-mean and independent `WikiText-103` `SinkState` subspaces ($n=80$, norm-matched, un-normalized, and un-truncated `Rank-8` controls) shows Sink-Value blocks score **0/80** everywhere while **Sink-Key × Off-Sink-Value** ($P_{U_4}\Delta S(I-P_{V_4})$) drives **80/80 (100.0%) strict raw JSON** (`10/10` abstention) on independent `WikiText-103` (`75/80` on the pair basis), beats higher-energy un-normalized Pure Complement **3.5×** on valid JSON (`14/80` valid / `9/80` strict raw vs. `4/80`; `26/80` on the pair basis vs. `0/80` Haar-random), and confirms genuine $P_{V_4}$ antagonism under exact `Rank-8` both-cross-blocks on the pair basis (`26/80 → 12/80`).

---

## Headline Results

### Beyond-Native Scaling on `WikiText-103` (§3.2)
`Qwen4-35B-A3B-FP8`, training-free, 0-DeltaNet state. All storage footprints in decimal SI (`640 MB / 10^6` GPU `idx_k`, `5.44 GB / 10^6` chunk-indexed `INT4-g64` KV); `% 1M` relative to $2^{20} = 1{,}048{,}576$.

| Unique Tokens | % of 1M Native | GPU `idx_k` | Peak VRAM (SI) | TTFT | Decode | Needles | Fact Recall |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512,000 | 48.8% | 328 MB | 60.18 GB | 0.84 s | 15.0 tok/s | 14/16 | 58/64 (90.6%) |
| 999,424 | 95.3% | 640 MB | 61.12 GB | 0.88 s | 15.1 tok/s | 15/16 | **60/64 (93.8%)** |
| 2,000,896 | 190.8% | 1.28 GB | 63.04 GB | 1.25 s | 15.0 tok/s | 15/16 | **60/64 (93.8%)** |
| **3,198,976** | **305.1%** | **2.05 GB** | **65.35 GB** | **1.33 s** | **14.9 tok/s** | **15/16** | **60/64 (93.8%)** |

### Orthogonal `Rank-4` $\Delta S_{\text{json}}$ Steering over 30-Entity QSA-10 Memory (§5)
1.97 MB `FP16` state cartridge (`0.95 ms` synchronized injection, **0 JSON prompt tokens**) composed over the clean, trap-disjoint `STUB_2DUMMY` adaptive-routed 30-dossier bank ($n=80$ single-entity queries / 220 facts + 10 traps).

| Condition | State Size | Valid JSON | Strict Raw JSON | Fact Recall [95% CI] | Bleeds / Abs. |
|---|---:|---:|---:|---:|---:|
| Baseline (`STUB_2DUMMY`, no $\Delta S$) | 0 MB | 0/80 (0.0%) | 0/80 (0.0%) | 217/220 (98.6%) [95.4, 100.0] | 0 / 10/10 |
| Explicit JSON System Prompt | 0 MB* | 80/80 (100.0%) | 52/80 (65.0%) | 209/220 (95.0%) [87.5, 98.8] | 0 / 10/10 |
| `Rank-4` $\Delta S_{\text{json}}$ ($\alpha=4.0$) | 1.97 MB | 61/80 (76.2%) | 18/80 (22.5%) | 214/220 (97.3%) [93.8, 99.6] | 0 / 10/10 |
| **`Rank-4` $\Delta S_{\text{json}}$ ($\alpha=6.0$)** | **1.97 MB** | **80/80 (100.0%)** | **53/80 (66.2%)** | **216/220 (98.2%) [95.0, 100.0]** | **0 / 10/10** |

*\*Consumes extra prompt tokens on every query.*

---

## Interactive Demo

[demo.py](demo.py) provides an interactive CLI for testing QSA-10 paged banks (`dossiers`, `200k`, `2m`, or your own `.txt`/`.md` files) and hot-swapping 1.97 MB `Rank-4` $\Delta S$ steering cartridges (`json`, `bard`, `noir`, `dry`, `antislop`, `grounded`, plus linear blends like `/steer bard:3.5+antislop:2.0`):

```bash
python demo.py --preset dossiers   # Quick start (~15s first-time encode, cached in .demo_cache/)
python demo.py --preset 200k       # 200k WikiText-103 bank + 6 dossiers (~3 min one-time encode)
python demo.py --preset 2m         # 2.0M WikiText-103 bank (~22 min one-time encode)
python demo.py --load ./my_docs    # Encode your own text/markdown folder (--minibatch for templated files)
python demo.py --race 200k         # Side-by-side QSA-10 vs. Stock sequential measurement + 1x replay
```

---

## Repository Map

```text
demo.py                                   # Interactive CLI & side-by-side race demo
paper/
  main.pdf                                # Compiled paper (14 pp. main + 4 pp. refs + 4 pp. appendix)
  main.tex / appendix.tex / references.bib
  figures/                                # Native TikZ / PGFPlots figures

apps/
  qwen4_qsa10_engine.py                   # QSA-10 INT4-g64 KV cartridge engine, zero-context pager, & ΔS hooks

benchmarks/
  backends.py                             # QSA-10 INT4-g64 cartridge, paging, ExtRAG-2k/256, and BM25-256
  eval_public_3m_paging.py                # §3.2: 512k → 3.2M WikiText-103 scaling
  eval_cross_arch_3dossiers*.py           # §4.2: Cross-arch 3-dossier collapse & clean stub fixes
  eval_dossiers30_clean_and_sinkstate5way.py # §4.2/§5: Clean 30-dossier Stock ceiling, Tables 3–5, & SinkState
  eval_sinkstate_neutral_and_rawenergy.py    # §5: Independent WikiText 4-block & un-normalized raw-energy SinkState
  eval_sinkstate_rank8_and_rawperp.py        # §5: Un-truncated Rank-8 A+B & un-normalized WikiText Pure Complement
  eval_svd_null_and_cross_arch_steering.py   # §5: Unified SVD null controls & pre-last-token steering
  eval_svd_tail_disjoint_200tok.py           # §5: Tail-disjoint multi-paragraph SVD + matched-length nulls
  eval_sink_header_ablation.py            # §3.1: 5-way throwaway sink header pilot ablation
  eval_nolima_matched_prompt.py           # §6: 2×2 matched-prompt role/abstention control on NoLiMa-Hard@16k
  eval_l12_veto_sweep.py                  # §7: Public 96k L12 veto safety controls
  eval_l12_bidirectional_causal.py        # §7: Public 16k bidirectional L12 controls
  run_ruler_table1_n25.sh                 # §6: Standardized RULER (n=25) core + qa64k sweep (see runner.py for NoLiMa-Hard & ExtRAG-256/BM25-256)

experiments/memslot_qwen4/                # Shared probe helpers imported by benchmarks/
results/paper_bench/                      # Logged JSON/JSONL outputs backing public benchmark tables & figures
```

## Models, Hardware & Build

* **Models:** `Qwen/Qwen4-35B-A3B-FP8` (primary), `Qwen/Qwen3.5-9B` (BF16), `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16`, `mistralai/Mistral-7B-Instruct-v0.3` (BF16), and `Qwen/Qwen3-Embedding-0.6B` (ExtRAG baselines).
* **Hardware:** Single NVIDIA GB10 workstation (128 GB unified memory); chunk-indexed KV + GPU-resident `idx_k` maps directly to discrete-GPU + host RAM/NVMe setups (PCIe/NVMe streaming overheads not yet directly measured).
* **Setup:** `pip install -r requirements.txt` (requires `transformers>=5.26.0` with `qwen4_moe` support).
* **Build paper:** `cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex`
* **Offline runs:** Set `HF_HUB_OFFLINE=1` in your shell if weights/datasets are pre-cached locally.

## Citation

```bibtex
@misc{slophunter2026decoupling,
  title  = {Decoupling Memory and Mode in Hybrid Attention--Recurrence {LLMs}},
  author = {SlopHunter},
  year   = {2026},
  doi    = {10.5281/zenodo.25444469},
  url    = {https://github.com/SlopHunter/decoupling-memory-and-mode}
}
```
