#!/usr/bin/env bash
set -euo pipefail
python3 -u colab_kill_test_3_lsm_and_blend.py \
  --bench-path /content/scaling_bench.json \
  --out-json /content/kill_test_3_lsm_and_blend_result.json \
  --chunk-size 512
