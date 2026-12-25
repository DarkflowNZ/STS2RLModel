#!/usr/bin/env bash
set -u

# Self-healing launcher for SpireNet Phase 2 co-op PPO (coop-multichar-v1).
# Runs in the benchmark-winning WSL2/RX 7900 XT mode: threads + 1x44 (batch=44, wait=15ms) + fast=false + blocking_sync=true + SPIRE_GPU_LOCK=1.
# Drop runs/coop-multichar-v1/STOP to stop cleanly (both spire.train and this watchdog will exit).

PY="/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python"
REPO="/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel"
RUN_DIR="$REPO/runs/coop-multichar-v1"
STOP_FILE="$RUN_DIR/STOP"
LOCK_FILE="/tmp/spirenet_watchdog.lock"
WD_LOG="$REPO/runs/phase2_watchdog_$(date +%Y%m%d_%H%M%S).log"
MAX_RESTARTS=50
BACKOFF_S=15

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "Another spirenet watchdog is already running (lock: $LOCK_FILE)." >&2
    exit 1
fi

echo "$$" > /tmp/spirenet_watchdog.pid
cleanup_pid() {
    rm -f /tmp/spirenet_watchdog.pid
}
trap cleanup_pid EXIT

echo "=== [$(date -Is)] WATCHDOG START pid=$$ ===" | tee -a "$WD_LOG"
echo "Config: $REPO/py/configs/runs/coop_multichar_v1.json" | tee -a "$WD_LOG"
echo "STOP file: $STOP_FILE" | tee -a "$WD_LOG"

cd "$REPO/py" || exit 1

if [ -f "$STOP_FILE" ]; then
    echo "=== [$(date -Is)] STOP file already present; exiting without launch. ===" | tee -a "$WD_LOG"
    exit 0
fi

restarts=0
while true; do
    if [ -f "$STOP_FILE" ]; then
        echo "=== [$(date -Is)] STOP file detected; exiting cleanly. ===" | tee -a "$WD_LOG"
        exit 0
    fi

    attempt=$((restarts + 1))
    RUN_LOG="$REPO/runs/phase2_resume_$(date +%Y%m%d_%H%M%S)_a${attempt}.log"
    echo "=== [$(date -Is)] Launching attempt $attempt -> $RUN_LOG ===" | tee -a "$WD_LOG"

    SPIRE_GPU_LOCK=1 "$PY" -B -u -m spire.train \
        --config configs/runs/coop_multichar_v1.json \
        --resume \
        </dev/null >>"$RUN_LOG" 2>&1 &
    TRAIN_PID=$!
    echo "$TRAIN_PID" > /tmp/phase2.pid

    wait "$TRAIN_PID"
    RC=$?
    echo "=== [$(date -Is)] Attempt $attempt (pid=$TRAIN_PID) exited with code $RC ===" | tee -a "$WD_LOG"

    if [ -f "$STOP_FILE" ]; then
        echo "=== [$(date -Is)] STOP file present after exit; watchdog done. ===" | tee -a "$WD_LOG"
        exit 0
    fi

    if [ "$RC" -eq 0 ]; then
        echo "=== [$(date -Is)] Training exited cleanly (code 0); watchdog done. ===" | tee -a "$WD_LOG"
        exit 0
    fi

    restarts=$((restarts + 1))
    if [ "$restarts" -gt "$MAX_RESTARTS" ]; then
        echo "=== [$(date -Is)] Exceeded MAX_RESTARTS=$MAX_RESTARTS; stopping. ===" | tee -a "$WD_LOG"
        exit "$RC"
    fi

    echo "=== [$(date -Is)] Unexpected exit (code $RC); cleaning up leftover procs and resuming in ${BACKOFF_S}s (restart $restarts/$MAX_RESTARTS)... ===" | tee -a "$WD_LOG"
    pkill -9 -f 'spire\.train' 2>/dev/null || true
    pkill -9 -f 'SpireHost\.dll' 2>/dev/null || true
    sleep "$BACKOFF_S"
done
