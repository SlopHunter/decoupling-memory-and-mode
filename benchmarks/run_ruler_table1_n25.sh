#!/usr/bin/env bash
# Scaled Table 1 RULER benchmark sweep (n=25, 16k + 64k, effort=off, max_new_tokens=64)
# Note: qa_1 & qa_2 @ 16k (n=25) are already complete in results/paper_bench/qa16k_n25_*.
# Safe for GB10 long runs: chunk breathers + inter-sample cooldowns + GPU temp guard (82C) + --resume.
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
OUT_DIR="${OUT_DIR:-results/paper_bench_repro}"
LOG=logs/ruler_table1_n25.log
mkdir -p logs "$OUT_DIR"

log() {
    echo "[$(date '+%F %T')] $*" | tee -a "$LOG"
}

run_step() {
    local name="$1"; shift
    log "=== START $name ==="
    "$@" 2>&1 | tee -a "$LOG"
    log "=== DONE  $name ==="
    sleep 15
}

# 1. QSA-10 (Direct + Paged only; skips debiased for ~15-20% zero-impact speedup)
run_step "qsa10_core_16k_64k" \
    "$PY" -u -m benchmarks.runner \
    --suite ruler \
    --backend qwen4_qsa10_multi \
    --qsa-modes direct paged \
    --tasks niah_single_2 niah_multikey_2 vt cwe \
    --lengths 16384 65536 \
    --n 25 --seed 42 --max-new-tokens 64 --effort off --temp-limit 82 --resume \
    --out "$OUT_DIR/ruler_n25_core_qwen4_qsa10_dp"

run_step "qsa10_qa64k" \
    "$PY" -u -m benchmarks.runner \
    --suite ruler \
    --backend qwen4_qsa10_multi \
    --qsa-modes direct paged \
    --tasks qa_1 qa_2 \
    --lengths 65536 \
    --n 25 --seed 42 --max-new-tokens 64 --effort off --temp-limit 82 --resume \
    --out "$OUT_DIR/ruler_n25_qa64k_qwen4_qsa10_dp"

# 2. External Dense RAG (Qwen3-Embedding-0.6B + Qwen4)
run_step "rag_core_16k_64k" \
    "$PY" -u -m benchmarks.runner \
    --suite ruler \
    --backend rag_ext_qwen4 \
    --tasks niah_single_2 niah_multikey_2 vt cwe \
    --lengths 16384 65536 \
    --n 25 --seed 42 --max-new-tokens 64 --effort off --temp-limit 82 --resume \
    --out "$OUT_DIR/ruler_n25_core_rag_ext_qwen4"

run_step "rag_qa64k" \
    "$PY" -u -m benchmarks.runner \
    --suite ruler \
    --backend rag_ext_qwen4 \
    --tasks qa_1 qa_2 \
    --lengths 65536 \
    --n 25 --seed 42 --max-new-tokens 64 --effort off --temp-limit 82 --resume \
    --out "$OUT_DIR/ruler_n25_qa64k_rag_ext_qwen4"

# 3. Stock Sequential + L12x0.25 Rescue (shared prefill)
run_step "stock_core_16k_64k" \
    "$PY" -u -m benchmarks.runner \
    --suite ruler \
    --backend qwen4_stock_multi \
    --tasks niah_single_2 niah_multikey_2 vt cwe \
    --lengths 16384 65536 \
    --n 25 --seed 42 --max-new-tokens 64 --effort off --temp-limit 82 --resume \
    --out "$OUT_DIR/ruler_n25_core_qwen4_stock_multi"

run_step "stock_qa64k" \
    "$PY" -u -m benchmarks.runner \
    --suite ruler \
    --backend qwen4_stock_multi \
    --tasks qa_1 qa_2 \
    --lengths 65536 \
    --n 25 --seed 42 --max-new-tokens 64 --effort off --temp-limit 82 --resume \
    --out "$OUT_DIR/ruler_n25_qa64k_qwen4_stock_multi"

log "ALL RULER TABLE 1 (n=25) RUNS COMPLETE!"
