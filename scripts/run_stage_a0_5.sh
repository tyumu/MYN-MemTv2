#!/usr/bin/env bash
set -euo pipefail

python3 /content/colab_stage_a0_5_bos_cassette.py \
  --bench-path /content/scaling_bench.json \
  --out-json /content/stage_a0_5_bos_cassette_result.json \
  --max-new 48
