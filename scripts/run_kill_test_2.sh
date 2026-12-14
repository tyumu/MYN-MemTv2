#!/usr/bin/env bash
set -euo pipefail
python3 -u colab_kill_test_2_kv_quant_rag.py \
  --bench-path /content/scaling_bench.json \
  --out-json /content/kill_test_2_kv_quant_rag_result.json \
  --per-bucket 16 \
  --chunk-size 512
