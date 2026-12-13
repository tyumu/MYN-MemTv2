#!/usr/bin/env bash
set -euo pipefail
WORKDIR=/home/gemini/work/myn/work/memt
COLAB=/home/gemini/venv-colab/bin/colab
SESSION=ct165-memt-kt2

cleanup() {
    echo "[runner] stopping session $SESSION..."
    "$COLAB" stop -s "$SESSION" || true
    echo "[runner] stopped."
}
trap cleanup EXIT

echo "RUNNING" > "$WORKDIR/kt2.status"
CREATED=0
for GPU in L4 A100 T4 G4; do
    echo "[runner] trying GPU=$GPU for session $SESSION..."
    if "$COLAB" new -s "$SESSION" --gpu "$GPU"; then
        echo "[runner] created with GPU=$GPU"
        CREATED=1
        break
    fi
    echo "[runner] GPU=$GPU unavailable, trying next..."
done

if [ "$CREATED" -ne 1 ]; then
    echo "FAILED_NO_GPU" > "$WORKDIR/kt2.status"
    exit 1
fi

echo "[runner] installing bitsandbytes..."
"$COLAB" install -s "$SESSION" bitsandbytes || true
sleep 5
echo "[runner] uploading v2.1 modules and benchmark data..."
"$COLAB" upload -s "$SESSION" "$WORKDIR/memt_v2_1_block.py" /content/memt_v2_1_block.py
"$COLAB" upload -s "$SESSION" "$WORKDIR/eval_metrics.py" /content/eval_metrics.py
"$COLAB" upload -s "$SESSION" "$WORKDIR/data/train_v2_1.jsonl" /content/train_v2_1.jsonl
"$COLAB" upload -s "$SESSION" "$WORKDIR/data/spot_20.jsonl" /content/spot_20.jsonl
"$COLAB" upload -s "$SESSION" "$WORKDIR/data/scaling_bench.json" /content/scaling_bench.json
echo "[runner] executing colab_memt_killtest2.py..."
"$COLAB" exec -s "$SESSION" -f "$WORKDIR/colab_memt_killtest2.py" --timeout 0
echo "[runner] downloading results..."
"$COLAB" download -s "$SESSION" /content/memt_v2_1_killtest2_result.json "$WORKDIR/memt_v2_1_killtest2_result.json"
"$COLAB" download -s "$SESSION" /content/memt_v2_1_gemma4_best.pt "$WORKDIR/memt_v2_1_gemma4_best.pt"
echo "DONE" > "$WORKDIR/kt2.status"
echo "[runner] ALL DONE!"
