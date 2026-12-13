#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$SCRIPT_DIR/memt_v2_3_rls_moh_block.py" ]; then
    DEFAULT_WORKDIR="$SCRIPT_DIR"
else
    DEFAULT_WORKDIR="$(cd "$SCRIPT_DIR/.." && pwd)"
fi

WORKDIR="${WORKDIR:-$DEFAULT_WORKDIR}"
COLAB="${COLAB:-colab}"
SESSION="${SESSION:-memt-v23-s2-$(date +%H%M%S)}"
POLL_INTERVAL="${POLL_INTERVAL:-30}"
MAX_POLL_FAILS="${MAX_POLL_FAILS:-6}"

cleanup() {
    echo "[runner] stopping session $SESSION..."
    "$COLAB" stop -s "$SESSION" || true
    echo "[runner] stopped."
}
trap cleanup EXIT

retry_cmd() {
    local max_try="$1"
    local delay="$2"
    shift 2
    local attempt=1
    while true; do
        if "$@"; then
            return 0
        fi
        if [ "$attempt" -ge "$max_try" ]; then
            return 1
        fi
        echo "[runner] retry $attempt/$max_try failed, waiting ${delay}s..."
        sleep "$delay"
        attempt=$((attempt + 1))
    done
}

echo "RUNNING" > "$WORKDIR/v23_step2.status"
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
    echo "FAILED_NO_GPU" > "$WORKDIR/v23_step2.status"
    exit 1
fi

# Give cold Colab runtime a brief settle window to avoid early WebSocket handshake drops
sleep 8

echo "[runner] uploading v2.3 Step 2 (G=4 MoH) scripts and benchmark data..."
retry_cmd 3 5 "$COLAB" upload -s "$SESSION" "$WORKDIR/memt_v2_3_rls_moh_block.py" /content/memt_v2_3_rls_moh_block.py
retry_cmd 3 5 "$COLAB" upload -s "$SESSION" "$WORKDIR/eval_metrics.py" /content/eval_metrics.py
retry_cmd 3 5 "$COLAB" upload -s "$SESSION" "$WORKDIR/colab_memt_v2_3_step2.py" /content/colab_memt_v2_3_step2.py
retry_cmd 3 5 "$COLAB" upload -s "$SESSION" "$WORKDIR/data/train_v2_1.jsonl" /content/train_v2_1.jsonl
retry_cmd 3 5 "$COLAB" upload -s "$SESSION" "$WORKDIR/data/spot_20.jsonl" /content/spot_20.jsonl
retry_cmd 3 5 "$COLAB" upload -s "$SESSION" "$WORKDIR/data/scaling_bench.json" /content/scaling_bench.json

echo "[runner] launching detached background job on Colab VM..."
LAUNCH_CODE=$(cat <<'PYEOF'
import os, subprocess
bg_sh = """#!/usr/bin/env bash
set -o pipefail
python3 -c "import bitsandbytes" 2>/dev/null || pip install -q bitsandbytes
python3 -u /content/colab_memt_v2_3_step2.py
rc=$?
echo "$rc" > /content/step2.exit
exit "$rc"
"""
with open("/content/run_bg.sh", "w") as f:
    f.write(bg_sh)
os.chmod("/content/run_bg.sh", 0o755)
for p in ("/content/step2.exit", "/content/step2.pid"):
    if os.path.exists(p):
        os.remove(p)
log_f = open("/content/step2_bg.log", "w")
proc = subprocess.Popen(
    ["bash", "/content/run_bg.sh"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    stdin=subprocess.DEVNULL,
    start_new_session=True,
)
with open("/content/step2.pid", "w") as f:
    f.write(str(proc.pid))
print(f"LAUNCHED_PID={proc.pid}")
PYEOF
)

if ! retry_cmd 3 10 bash -c 'printf "%s\n" "$1" | "$2" exec -s "$3" --timeout 60' _ "$LAUNCH_CODE" "$COLAB" "$SESSION"; then
    echo "FAILED_LAUNCH" > "$WORKDIR/v23_step2.status"
    exit 1
fi

echo "[runner] polling detached job every ${POLL_INTERVAL}s (resilient to WebSocket drops)..."
OFFSET=0
CONSEC_FAIL=0
EXIT_CODE=""

while true; do
    sleep "$POLL_INTERVAL"
    POLL_CODE=$(cat <<PYEOF
import os, sys
log_path = "/content/step2_bg.log"
off = ${OFFSET}
new_text = ""
new_off = off
if os.path.exists(log_path):
    sz = os.path.getsize(log_path)
    if sz > off:
        with open(log_path, "rb") as f:
            f.seek(off)
            chunk = f.read(sz - off)
        new_text = chunk.decode("utf-8", errors="replace")
        new_off = sz
done_code = ""
if os.path.exists("/content/step2.exit"):
    done_code = open("/content/step2.exit").read().strip()
alive = "0"
if os.path.exists("/content/step2.pid"):
    pid = int(open("/content/step2.pid").read().strip())
    try:
        os.kill(pid, 0)
        alive = "1"
    except OSError:
        alive = "0"
if new_text:
    sys.stdout.write(new_text)
    if not new_text.endswith("\n"):
        sys.stdout.write("\n")
print(f"__POLL_META__ offset={new_off} alive={alive} exit={done_code}")
PYEOF
)
    if POLL_OUT=$(printf "%s\n" "$POLL_CODE" | "$COLAB" exec -s "$SESSION" --timeout 45 2>&1); then
        CONSEC_FAIL=0
        META_LINE=$(printf "%s\n" "$POLL_OUT" | grep "__POLL_META__" | tail -n 1 || true)
        printf "%s\n" "$POLL_OUT" \
            | grep -v "__POLL_META__" \
            | grep -v "^\[colab\]" \
            | grep -v "^Warning: Could not .* OAuth token from the OS keyring" || true
        if [ -n "$META_LINE" ]; then
            NEW_OFF=$(echo "$META_LINE" | sed -n 's/.*offset=\([0-9]*\).*/\1/p')
            ALIVE=$(echo "$META_LINE" | sed -n 's/.*alive=\([0-9]*\).*/\1/p')
            EXIT_CODE=$(echo "$META_LINE" | sed -n 's/.*exit=\([^ ]*\).*/\1/p')
            if [ -n "$NEW_OFF" ]; then
                OFFSET="$NEW_OFF"
            fi
            if [ -n "$EXIT_CODE" ]; then
                echo "[runner] remote job exited with code=$EXIT_CODE"
                break
            fi
            if [ "$ALIVE" = "0" ]; then
                echo "[runner] remote process not alive and no exit marker; checking once more..."
                sleep 5
                FINAL_CHECK=$(printf 'import os; print("FINAL_EXIT=" + (open("/content/step2.exit").read().strip() if os.path.exists("/content/step2.exit") else "MISSING"))\n' | "$COLAB" exec -s "$SESSION" --timeout 30 2>&1 || true)
                EXIT_CODE=$(printf "%s\n" "$FINAL_CHECK" | sed -n 's/.*FINAL_EXIT=\([0-9]*\).*/\1/p' | tail -n 1)
                EXIT_CODE="${EXIT_CODE:-99}"
                echo "[runner] final check exit code=$EXIT_CODE"
                break
            fi
        fi
    else
        CONSEC_FAIL=$((CONSEC_FAIL + 1))
        echo "[runner] transient poll error ($CONSEC_FAIL/$MAX_POLL_FAILS) — session may still be running"
        if [ "$CONSEC_FAIL" -ge "$MAX_POLL_FAILS" ]; then
            echo "[runner] aborting after $MAX_POLL_FAILS consecutive poll failures (VM likely lost/preempted)."
            echo "FAILED_VM_LOST" > "$WORKDIR/v23_step2.status"
            exit 1
        fi
    fi
done

if [ "$EXIT_CODE" != "0" ]; then
    echo "FAILED_EXIT_${EXIT_CODE:-unknown}" > "$WORKDIR/v23_step2.status"
    exit 1
fi

echo "[runner] downloading results..."
retry_cmd 3 5 "$COLAB" download -s "$SESSION" /content/memt_v2_3_step2_result.json "$WORKDIR/memt_v2_3_step2_result.json"
retry_cmd 3 5 "$COLAB" download -s "$SESSION" /content/memt_v2_3_step2_gemma4_best.pt "$WORKDIR/memt_v2_3_step2_gemma4_best.pt"

echo "DONE" > "$WORKDIR/v23_step2.status"
echo "[runner] ALL DONE!"
