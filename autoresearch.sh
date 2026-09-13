#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONHASHSEED=1729
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
export UV_OFFLINE=1

# Start the local production preview and a dedicated Chrome before this command.
base="${BENCHMARK_URL:-http://127.0.0.1:4173}"
cdp="${BENCHMARK_CDP:-http://127.0.0.1:9224}"
mkdir -p runs/benchmark
uv run --offline --frozen python -m unittest discover -s tests -p 'test_*.py'
bun run test
uv run --offline --frozen python -m training.export
bun run build
node scripts/assets.mjs
uv run --offline --frozen python -m training.benchmark
node scripts/browser-check.mjs "$base" "$cdp" runs/benchmark/browser.json runs/benchmark/browser-corpus.json
uv run --offline --frozen python scripts/benchmark-summary.py
