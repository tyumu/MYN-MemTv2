#!/usr/bin/env bash
set -euo pipefail
python3 -u colab_kill_test_1_swa_bench.py \
  --bench-path /content/scaling_bench.json \
  --out-json /content/kill_test_1_swa_bench_result.json \
  --per-bucket 16
