#!/usr/bin/env bash
set -u

# Self-healing launcher for SpireNet co-op PPO (coop-multichar-v3-moe8: char_experts=8, fight_win_head, solo_anchor).
# Runs in the benchmark-winning WSL2/RX 7900 XT mode: threads + 1x44 (batch=44, wait=15ms) + fast=false + blocking_sync=true + SPIRE_GPU_LOCK=1.
# Drop runs/coop-multichar-v3-moe8/STOP to stop cleanly (both spire.train and this watchdog will exit).

PY="/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python"
REPO="/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel"
RUN_DIR="$REPO/runs/coop-multichar-v3-moe8"
CONFIG_REL="configs/runs/coop_multichar_v3_moe8.json"
SEED_CKPT="$REPO/checkpoints/coop/coop_multichar_v3_moe8_seed.pt"
STOP_FILE="$RUN_DIR/STOP"
LOCK_FILE="/tmp/spirenet_watchdog.lock"
WD_LOG="$REPO/runs/phase2_watchdog_$(date +%Y%m%d_%H%M%S).log"
MAX_RESTARTS=50
BACKOFF_S=15
RAM_MIN_AVAIL_MB=2500
RAM_CHECK_INTERVAL_S=60
RAM_GRACE_S=300
KEEP_MILESTONES=6
RECYCLE_FLAG="/tmp/spirenet_ram_recycle"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "Another spirenet watchdog is already running (lock: $LOCK_FILE)." >&2
    exit 1
fi

echo "$$" > /tmp/spirenet_watchdog.pid
cleanup_pid() {
    rm -f /tmp/spirenet_watchdog.pid "$RECYCLE_FLAG"
}
trap cleanup_pid EXIT

prune_milestones() {
    local ckpt_dir="$RUN_DIR/ckpt"
    [ -d "$ckpt_dir" ] || return 0
    local milestones=()
    mapfile -t milestones < <(find "$ckpt_dir" -maxdepth 1 -type f -name 'u*.pt' | sort)
    local count="${#milestones[@]}"
    if [ "$count" -gt "$KEEP_MILESTONES" ]; then
        local remove_n=$((count - KEEP_MILESTONES))
        local i
        for ((i = 0; i < remove_n; i++)); do
            echo "=== [$(date -Is)] Pruning old milestone: ${milestones[$i]} (keeping newest $KEEP_MILESTONES) ===" | tee -a "$WD_LOG"
            rm -f "${milestones[$i]}"
        done
    fi
}

echo "=== [$(date -Is)] WATCHDOG START pid=$$ ===" | tee -a "$WD_LOG"
echo "Config: $REPO/py/$CONFIG_REL" | tee -a "$WD_LOG"
echo "Seed:   $SEED_CKPT" | tee -a "$WD_LOG"
echo "STOP file: $STOP_FILE" | tee -a "$WD_LOG"
echo "RAM guard: recycle if MemAvailable < ${RAM_MIN_AVAIL_MB} MiB (check every ${RAM_CHECK_INTERVAL_S}s after ${RAM_GRACE_S}s grace)" | tee -a "$WD_LOG"
echo "Milestones: keep newest ${KEEP_MILESTONES} (u*.pt); latest.pt is never pruned" | tee -a "$WD_LOG"

rm -f "$RECYCLE_FLAG"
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

    prune_milestones
    rm -f "$RECYCLE_FLAG"

    attempt=$((restarts + 1))
    RUN_LOG="$REPO/runs/phase2_resume_$(date +%Y%m%d_%H%M%S)_a${attempt}.log"
    echo "=== [$(date -Is)] Launching attempt $attempt -> $RUN_LOG ===" | tee -a "$WD_LOG"

    if [ -f "$RUN_DIR/ckpt/latest.pt" ]; then
        SPIRE_GPU_LOCK=1 MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25 "$PY" -B -u -m spire.train \
            --config "$CONFIG_REL" \
            --resume \
            --resume-from "$RUN_DIR/ckpt/latest.pt" \
            </dev/null >>"$RUN_LOG" 2>&1 &
    elif [ -f "$SEED_CKPT" ]; then
        echo "=== [$(date -Is)] Bootstrapping from seed checkpoint $SEED_CKPT ===" | tee -a "$WD_LOG"
        SPIRE_GPU_LOCK=1 MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25 "$PY" -B -u -m spire.train \
            --config "$CONFIG_REL" \
            --resume \
            --resume-from "$SEED_CKPT" \
            </dev/null >>"$RUN_LOG" 2>&1 &
    else
        echo "=== [$(date -Is)] ERROR: neither $RUN_DIR/ckpt/latest.pt nor $SEED_CKPT exists. ===" | tee -a "$WD_LOG"
        exit 1
    fi
    TRAIN_PID=$!
    echo "$TRAIN_PID" > /tmp/phase2.pid

    (
        elapsed=0
        while [ "$elapsed" -lt "$RAM_GRACE_S" ]; do
            kill -0 "$TRAIN_PID" 2>/dev/null || exit 0
            [ -f "$STOP_FILE" ] && exit 0
            sleep 10
            elapsed=$((elapsed + 10))
        done
        while kill -0 "$TRAIN_PID" 2>/dev/null; do
            [ -f "$STOP_FILE" ] && exit 0
            avail_mb=$(awk '/^MemAvailable:/ {printf "%d\n", int($2/1024)}' /proc/meminfo 2>/dev/null)
            if [[ "$avail_mb" =~ ^[0-9]+$ ]] && [ "$avail_mb" -lt "$RAM_MIN_AVAIL_MB" ]; then
                echo "=== [$(date -Is)] RAM guard triggered: MemAvailable=${avail_mb} MiB < ${RAM_MIN_AVAIL_MB} MiB; sending SIGTERM to pid=${TRAIN_PID} ===" | tee -a "$WD_LOG"
                touch "$RECYCLE_FLAG"
                kill -TERM "$TRAIN_PID" 2>/dev/null || true
                exit 0
            fi
            slept=0
            while [ "$slept" -lt "$RAM_CHECK_INTERVAL_S" ]; do
                kill -0 "$TRAIN_PID" 2>/dev/null || exit 0
                [ -f "$STOP_FILE" ] && exit 0
                sleep 10
                slept=$((slept + 10))
            done
        done
    ) &
    RAM_GUARD_PID=$!

    wait "$TRAIN_PID"
    RC=$?
    kill "$RAM_GUARD_PID" 2>/dev/null || true
    wait "$RAM_GUARD_PID" 2>/dev/null || true

    echo "=== [$(date -Is)] Attempt $attempt (pid=$TRAIN_PID) exited with code $RC ===" | tee -a "$WD_LOG"
    prune_milestones

    if [ -f "$STOP_FILE" ]; then
        rm -f "$RECYCLE_FLAG"
        echo "=== [$(date -Is)] STOP file present after exit; watchdog done. ===" | tee -a "$WD_LOG"
        exit 0
    fi

    if [ -f "$RECYCLE_FLAG" ]; then
        rm -f "$RECYCLE_FLAG"
        echo "=== [$(date -Is)] Clean RAM recycle completed; cleaning up leftover procs and resuming in ${BACKOFF_S}s (restarts still $restarts/$MAX_RESTARTS)... ===" | tee -a "$WD_LOG"
        pkill -9 -f 'spire\.train' 2>/dev/null || true
        pkill -9 -f 'SpireHost\.dll' 2>/dev/null || true
        sleep "$BACKOFF_S"
        continue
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
