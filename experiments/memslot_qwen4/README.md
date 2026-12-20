# Shared Probe Helpers (`experiments/memslot_qwen4/`)

These modules are shared library helpers (encoding hooks, QSA-10 KV mounting, SVD truncation, and steering utilities) imported by the public evaluation scripts in `benchmarks/`. Their standalone internal-corpus `main()` entrypoints have been stripped for the public release; run evaluations via `benchmarks/` instead.
