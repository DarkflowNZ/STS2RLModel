#!/usr/bin/env bash
set -euo pipefail

# Unattended overnight + next-day pipeline for SpireNet v0.111.1 multi-character co-op.
# Phase 1: Stage 1 v3 distillation (20 pinned hosts, balanced replay buffer, EMA warmup, cosine LR)
# Phase 1b: Paired A10 solo eval (20 seeds x 5 chars) + zero-shot 2p/3p/4p co-op baselines
# Phase 2: Stage 2 H5 multi-character co-op PPO (runs continuously; drop runs/coop-multichar-v1/STOP to stop cleanly)

PY="/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python"
REPO="/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel"
LOG_DIR="$REPO/runs"
mkdir -p "$LOG_DIR" "$REPO/checkpoints/coop"
LOG="$LOG_DIR/overnight_$(date +%Y%m%d_%H%M%S).log"

echo "=== OVERNIGHT PIPELINE START: $(date -Is) ===" | tee -a "$LOG"
echo "Log file: $LOG" | tee -a "$LOG"

cd "$REPO/py"

# Clean up old looped smoke artifact (originals in checkpoints/ are untouched)
rm -f "$REPO/checkpoints/coop/unified_stage1.pt" "$REPO/checkpoints/coop/live_test_stage1.pt"

# --- Phase 1: Stage 1 v3 Distillation (~60-80 min on 7900 XT + 20 lean hosts) ---
echo "=== [PHASE 1] Stage 1 v3 distillation (800 iters, 20 hosts, replay=3000/char, grad_steps=2) ===" | tee -a "$LOG"
"$PY" -u scripts/distill_multichar.py \
    --out ../checkpoints/coop/unified_stage1_v3.pt \
    --iters 800 \
    --hosts 20 \
    --batch-size 256 \
    --collect-size 256 \
    --grad-steps 2 \
    --replay-per-char 3000 \
    --lr 2e-4 \
    --min-lr 3e-5 \
    --warmup 40 \
    --ema-decay 0.995 \
    --teacher-prob 1.0 \
    --teacher-prob-end 0.15 \
    --log-every 10 \
    --save-every 100 \
    2>&1 | tee -a "$LOG"

# --- Phase 1b: Paired A10 Solo + Zero-Shot Co-op Eval (~8-10 min) ---
echo "=== [PHASE 1b] Paired A10 solo eval (20 seeds x 5 chars) ===" | tee -a "$LOG"
"$PY" -u scripts/eval_v01111_baseline.py \
    --unified ../checkpoints/coop/unified_stage1_v3.pt \
    --games 20 --parallel 16 \
    --out ../checkpoints/coop/eval_unified_stage1_v3.json \
    2>&1 | tee -a "$LOG"

echo "=== [PHASE 1b] Zero-shot 2p co-op eval (IRONCLAD+SILENT, 12 games) ===" | tee -a "$LOG"
"$PY" -u scripts/eval_v01111_baseline.py \
    --unified ../checkpoints/coop/unified_stage1_v3.pt \
    --party IRONCLAD,SILENT \
    --games 12 --parallel 12 \
    --out ../checkpoints/coop/eval_coop2p_stage1_v3.json \
    2>&1 | tee -a "$LOG"

echo "=== [PHASE 1b] Zero-shot 4p co-op eval (1p each core 4, 8 games) ===" | tee -a "$LOG"
"$PY" -u scripts/eval_v01111_baseline.py \
    --unified ../checkpoints/coop/unified_stage1_v3.pt \
    --party IRONCLAD,SILENT,DEFECT,REGENT \
    --games 8 --parallel 8 \
    --out ../checkpoints/coop/eval_coop4p_stage1_v3.json \
    2>&1 | tee -a "$LOG"

# --- Phase 2: Stage 2 H5 Co-op + Multi-Character PPO (continuous until STOP file or Ctrl+C) ---
echo "=== [PHASE 2] Stage 2 H5 co-op PPO (coop-multichar-v1) ===" | tee -a "$LOG"
if [ -f "$REPO/runs/coop-multichar-v1/ckpt/latest.pt" ]; then
    echo "Resuming existing coop-multichar-v1 checkpoint..." | tee -a "$LOG"
    "$PY" -B -u -m spire.train \
        --config configs/runs/coop_multichar_v1.json \
        --resume \
        2>&1 | tee -a "$LOG"
else
    echo "Preparing native spire.train seed checkpoint from unified_stage1_v3.pt..." | tee -a "$LOG"
    "$PY" -u scripts/prepare_ppo_seed.py \
        --src ../checkpoints/coop/unified_stage1_v3.pt \
        --config configs/runs/coop_multichar_v1.json \
        --out ../checkpoints/coop/coop_multichar_v1_seed.pt \
        2>&1 | tee -a "$LOG"
    echo "Starting coop-multichar-v1 from coop_multichar_v1_seed.pt..." | tee -a "$LOG"
    "$PY" -B -u -m spire.train \
        --config configs/runs/coop_multichar_v1.json \
        --resume \
        --resume-from ../checkpoints/coop/coop_multichar_v1_seed.pt \
        2>&1 | tee -a "$LOG"
fi

echo "=== OVERNIGHT PIPELINE END: $(date -Is) ===" | tee -a "$LOG"
