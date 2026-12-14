#!/usr/bin/env bash
set -euo pipefail
python3 -u colab_kill_test_4_prompt_and_swa_eviction.py \
  --bench-path "${BENCH_PATH:-/content/scaling_bench.json}" \
  --out-json "${OUT_JSON:-/content/kill_test_4_prompt_and_swa_eviction_result.json}"
