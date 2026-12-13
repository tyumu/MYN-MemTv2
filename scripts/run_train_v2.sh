#!/usr/bin/env bash
set -euo pipefail
WORKDIR=/home/gemini/work/myn/work/memt
COLAB=/home/gemini/venv-colab/bin/colab
SESSION=ct165-memt-v2

cleanup() {
    echo "[runner] stopping session $SESSION..."
    "$COLAB" stop -s "$SESSION" || true
    echo "[runner] stopped."
}
trap cleanup EXIT

echo "RUNNING" > "$WORKDIR/v2.status"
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
    echo "FAILED_NO_GPU" > "$WORKDIR/v2.status"
    exit 1
fi

echo "[runner] installing bitsandbytes..."
"$COLAB" install -s "$SESSION" bitsandbytes || true
sleep 5
echo "[runner] uploading v2 modules and high-diversity data..."
"$COLAB" upload -s "$SESSION" "$WORKDIR/memt_v2_block.py" /content/memt_v2_block.py
"$COLAB" upload -s "$SESSION" "$WORKDIR/eval_metrics.py" /content/eval_metrics.py
"$COLAB" upload -s "$SESSION" "$WORKDIR/data/train_10k.jsonl" /content/train_10k.jsonl
"$COLAB" upload -s "$SESSION" "$WORKDIR/data/spot_20.jsonl" /content/spot_20.jsonl
echo "[runner] executing colab_memt_train_v2.py..."
"$COLAB" exec -s "$SESSION" -f "$WORKDIR/colab_memt_train_v2.py" --timeout 0
echo "[runner] downloading results..."
"$COLAB" download -s "$SESSION" /content/memt_v2_smoke_result.json "$WORKDIR/memt_v2_smoke_result.json"
"$COLAB" download -s "$SESSION" /content/memt_v2_gemma4_smoke.pt "$WORKDIR/memt_v2_gemma4_smoke.pt"
echo "DONE" > "$WORKDIR/v2.status"
echo "[runner] ALL DONE!"
