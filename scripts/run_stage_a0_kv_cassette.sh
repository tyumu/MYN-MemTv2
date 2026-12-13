#!/usr/bin/env bash
set -euo pipefail

python3 /content/colab_stage_a0_kv_cassette.py \
  --spot-path /content/spot_20.jsonl \
  --bench-path /content/scaling_bench.json \
  --out-json /content/stage_a0_kv_cassette_result.json \
  --max-new 48
