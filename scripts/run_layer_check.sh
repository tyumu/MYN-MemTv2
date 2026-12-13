#!/usr/bin/env bash
set -euo pipefail
WORKDIR=/home/gemini/work/myn/work/memt
COLAB=/home/gemini/venv-colab/bin/colab
SESSION=ct165-memt-check

cleanup() {
    echo "[runner] stopping session $SESSION..."
    "$COLAB" stop -s "$SESSION" || true
    echo "[runner] stopped."
}
trap cleanup EXIT

echo "RUNNING" > "$WORKDIR/run.status"
CREATED=0
for GPU in T4 L4 A100 G4; do
    echo "[runner] trying GPU=$GPU for session $SESSION..."
    if "$COLAB" new -s "$SESSION" --gpu "$GPU"; then
        echo "[runner] created with GPU=$GPU"
        CREATED=1
        break
    fi
    echo "[runner] GPU=$GPU unavailable, trying next..."
done

if [ "$CREATED" -ne 1 ]; then
    echo "FAILED_NO_GPU" > "$WORKDIR/run.status"
    exit 1
fi

echo "[runner] ensuring bitsandbytes is installed..."
"$COLAB" install -s "$SESSION" bitsandbytes || true
echo "[runner] executing colab_memt_layer_check.py..."
"$COLAB" exec -s "$SESSION" -f "$WORKDIR/colab_memt_layer_check.py" --timeout 0
echo "[runner] downloading results..."
"$COLAB" download -s "$SESSION" /content/memt_layer_check_result.json "$WORKDIR/memt_layer_check_result.json"
echo "DONE" > "$WORKDIR/run.status"
echo "[runner] ALL DONE!"
