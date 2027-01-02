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
KEEP_MILESTONES=2
RECYCLE_FLAG="/tmp/spirenet_ram_recycle"
EVAL_FLAG="/tmp/spirenet_eval_pause"
ENABLE_AUTO_EVAL="${ENABLE_AUTO_EVAL:-1}"
EVAL_EVERY="${EVAL_EVERY:-500}"
EVAL_START="${EVAL_START:-1850}"
EVAL_PARALLEL="${EVAL_PARALLEL:-16}"
EVAL_SOLO_GAMES="${EVAL_SOLO_GAMES:-16}"
EVAL_COOP_GAMES="${EVAL_COOP_GAMES:-12}"
EVAL_ASCENSION="${EVAL_ASCENSION:-10}"
EVAL_SEED_BASE="${EVAL_SEED_BASE:-2000}"
EVAL_BASELINE="$REPO/checkpoints/coop/v3_moe8_v1074_baseline.json"
EVAL_OUT_DIR="$REPO/checkpoints/coop"
LAST_FAILED_EVAL_VER=""

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    echo "Another spirenet watchdog is already running (lock: $LOCK_FILE)." >&2
    exit 1
fi

echo "$$" > /tmp/spirenet_watchdog.pid
cleanup_pid() {
    rm -f /tmp/spirenet_watchdog.pid "$RECYCLE_FLAG" "$EVAL_FLAG"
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

check_due_eval() {
    [ "$ENABLE_AUTO_EVAL" = "1" ] || return 1
    local due_ver
    due_ver=$("$PY" -B "$REPO/py/scripts/auto_eval_milestones.py" \
        --run coop-multichar-v3-moe8 \
        --run-dir "$RUN_DIR" \
        --out-dir "$EVAL_OUT_DIR" \
        --every "$EVAL_EVERY" \
        --start "$EVAL_START" \
        --require-checkpoint \
        --check-only 2>/dev/null) || return 1
    if [ -n "$LAST_FAILED_EVAL_VER" ] && [ "$due_ver" = "$LAST_FAILED_EVAL_VER" ]; then
        return 1
    fi
    echo "$due_ver"
    return 0
}

run_gpu_eval() {
    local due_ver="$1"
    local eval_log="$REPO/runs/milestone_eval_v${due_ver}_$(date +%Y%m%d_%H%M%S).log"
    echo "=== [$(date -Is)] Starting GPU greedy eval for milestone v${due_ver} (parallel=${EVAL_PARALLEL}, solo=${EVAL_SOLO_GAMES}, coop=${EVAL_COOP_GAMES}) -> $eval_log ===" | tee -a "$WD_LOG"
    pkill -9 -f 'spire\.train' 2>/dev/null || true
    pkill -9 -f 'SpireHost\.dll' 2>/dev/null || true
    sleep 5
    "$PY" -B -u "$REPO/py/scripts/auto_eval_milestones.py" \
        --run coop-multichar-v3-moe8 \
        --run-dir "$RUN_DIR" \
        --out-dir "$EVAL_OUT_DIR" \
        --baseline "$EVAL_BASELINE" \
        --every "$EVAL_EVERY" \
        --start "$EVAL_START" \
        --require-checkpoint \
        --device cuda \
        --parallel "$EVAL_PARALLEL" \
        --solo-games "$EVAL_SOLO_GAMES" \
        --coop-games "$EVAL_COOP_GAMES" \
        --ascension "$EVAL_ASCENSION" \
        --seed-base "$EVAL_SEED_BASE" \
        --stream \
        --once </dev/null >>"$eval_log" 2>&1
    local eval_rc=$?
    pkill -9 -f 'SpireHost\.dll' 2>/dev/null || true
    if [ "$eval_rc" -eq 0 ]; then
        echo "=== [$(date -Is)] GPU greedy eval for milestone v${due_ver} completed successfully ===" | tee -a "$WD_LOG"
        LAST_FAILED_EVAL_VER=""
    else
        echo "=== [$(date -Is)] GPU greedy eval for milestone v${due_ver} FAILED (rc=${eval_rc}); see $eval_log. Skipping retry for v${due_ver} and resuming training. ===" | tee -a "$WD_LOG"
        LAST_FAILED_EVAL_VER="$due_ver"
    fi
}

echo "=== [$(date -Is)] WATCHDOG START pid=$$ ===" | tee -a "$WD_LOG"
echo "Config: $REPO/py/$CONFIG_REL" | tee -a "$WD_LOG"
echo "Seed:   $SEED_CKPT" | tee -a "$WD_LOG"
echo "STOP file: $STOP_FILE" | tee -a "$WD_LOG"
echo "RAM guard: recycle if MemAvailable < ${RAM_MIN_AVAIL_MB} MiB (check every ${RAM_CHECK_INTERVAL_S}s after ${RAM_GRACE_S}s grace)" | tee -a "$WD_LOG"
echo "Auto GPU eval: enabled=${ENABLE_AUTO_EVAL} every=${EVAL_EVERY} start=${EVAL_START} parallel=${EVAL_PARALLEL} solo=${EVAL_SOLO_GAMES} coop=${EVAL_COOP_GAMES}" | tee -a "$WD_LOG"
echo "Milestones: keep newest ${KEEP_MILESTONES} (u*.pt); latest.pt is never pruned" | tee -a "$WD_LOG"

rm -f "$RECYCLE_FLAG" "$EVAL_FLAG"
cd "$REPO/py" || exit 1

if [ -f "$STOP_FILE" ]; then
    echo "=== [$(date -Is)] STOP file already present; exiting without launch. ===" | tee -a "$WD_LOG"
    exit 0
fi

restarts=0
gpu_faults=0
MAX_GPU_FAULTS=3
while true; do
    if [ -f "$STOP_FILE" ]; then
        echo "=== [$(date -Is)] STOP file detected; exiting cleanly. ===" | tee -a "$WD_LOG"
        exit 0
    fi

    prune_milestones
    rm -f "$RECYCLE_FLAG" "$EVAL_FLAG"

    if due_ver=$(check_due_eval); then
        run_gpu_eval "$due_ver"
        [ -f "$STOP_FILE" ] && exit 0
    fi

    attempt=$((restarts + 1))
    RUN_LOG="$REPO/runs/phase2_resume_$(date +%Y%m%d_%H%M%S)_a${attempt}.log"
    echo "=== [$(date -Is)] Launching attempt $attempt -> $RUN_LOG ===" | tee -a "$WD_LOG"

    if [ -f "$RUN_DIR/ckpt/latest.pt" ]; then
        SPIRE_GPU_LOCK=1 SPIRE_COMPILE_MECHS="${SPIRE_COMPILE_MECHS:-1}" MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25 "$PY" -B -u -m spire.train \
            --config "$CONFIG_REL" \
            --resume \
            --resume-from "$RUN_DIR/ckpt/latest.pt" \
            </dev/null >>"$RUN_LOG" 2>&1 &
    elif [ -f "$SEED_CKPT" ]; then
        echo "=== [$(date -Is)] Bootstrapping from seed checkpoint $SEED_CKPT ===" | tee -a "$WD_LOG"
        SPIRE_GPU_LOCK=1 SPIRE_COMPILE_MECHS="${SPIRE_COMPILE_MECHS:-1}" MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25 "$PY" -B -u -m spire.train \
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

    STOP_GRACE_S="${STOP_GRACE_S:-120}"
    stop_train_gracefully() {
        local pid="$1"
        local waited=0
        kill -TERM "$pid" 2>/dev/null || return 0
        while [ "$waited" -lt "$STOP_GRACE_S" ]; do
            kill -0 "$pid" 2>/dev/null || return 0
            sleep 5
            waited=$((waited + 5))
        done
        if kill -0 "$pid" 2>/dev/null; then
            echo "=== [$(date -Is)] SIGTERM grace (${STOP_GRACE_S}s) expired for pid=${pid}; escalating to SIGKILL ===" | tee -a "$WD_LOG"
            kill -KILL "$pid" 2>/dev/null || true
            pkill -9 -f 'SpireHost\.dll' 2>/dev/null || true
        fi
    }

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
                stop_train_gracefully "$TRAIN_PID"
                exit 0
            fi
            if due_ver=$(check_due_eval); then
                echo "=== [$(date -Is)] Milestone v${due_ver} due; pausing training (SIGTERM pid=${TRAIN_PID}) for GPU greedy eval ===" | tee -a "$WD_LOG"
                echo "$due_ver" > "$EVAL_FLAG"
                stop_train_gracefully "$TRAIN_PID"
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
        rm -f "$RECYCLE_FLAG" "$EVAL_FLAG"
        echo "=== [$(date -Is)] STOP file present after exit; watchdog done. ===" | tee -a "$WD_LOG"
        exit 0
    fi

    if [ -f "$EVAL_FLAG" ]; then
        due_ver=$(cat "$EVAL_FLAG" 2>/dev/null || true)
        rm -f "$EVAL_FLAG" "$RECYCLE_FLAG"
        if [ -z "$due_ver" ]; then
            due_ver=$(check_due_eval || true)
        fi
        if [ -n "$due_ver" ]; then
            run_gpu_eval "$due_ver"
        fi
        if [ -f "$STOP_FILE" ]; then
            echo "=== [$(date -Is)] STOP file present after GPU eval; watchdog done. ===" | tee -a "$WD_LOG"
            exit 0
        fi
        sleep "$BACKOFF_S"
        continue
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

    if [ "$RC" -eq 134 ] || [ "$RC" -eq 139 ] || grep -q "HSA_STATUS_ERROR" "$RUN_LOG" 2>/dev/null; then
        gpu_faults=$((gpu_faults + 1))
        echo "=== [$(date -Is)] GPU fault detected (rc=$RC, consecutive=$gpu_faults/$MAX_GPU_FAULTS); tailing log: ===" | tee -a "$WD_LOG"
        tail -n 20 "$RUN_LOG" 2>/dev/null | tee -a "$WD_LOG" || true
        pkill -9 -f 'spire\.train' 2>/dev/null || true
        pkill -9 -f 'SpireHost\.dll' 2>/dev/null || true
        if ! "$PY" -B -c "import torch; assert torch.cuda.is_available(); x=torch.ones(64,64,device='cuda'); (x@x).sum().item(); torch.cuda.synchronize()" >/dev/null 2>&1; then
            echo "=== [$(date -Is)] HIP health check FAILED after GPU fault; stopping watchdog. ===" | tee -a "$WD_LOG"
            exit "$RC"
        fi
        if [ "$gpu_faults" -ge "$MAX_GPU_FAULTS" ]; then
            echo "=== [$(date -Is)] Circuit breaker tripped after $gpu_faults consecutive GPU faults; stopping. ===" | tee -a "$WD_LOG"
            exit "$RC"
        fi
        fault_backoff=$((30 * (1 << (gpu_faults - 1))))
        echo "=== [$(date -Is)] HIP health check passed; backing off ${fault_backoff}s before resume... ===" | tee -a "$WD_LOG"
        sleep "$fault_backoff"
        continue
    fi
    gpu_faults=0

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
