# `py/scripts/` Index

Grouped map of CLI scripts under `py/scripts/`. Prefer root wrappers (`scripts/test-py.ps1`, `scripts/lint-py.ps1`, `scripts/train-ctl.ps1`) for day-to-day operations.

## Training Operations & Checkpoints
- `run_phase2_watchdog.sh` — Active WSL2 watchdog launcher for `coop-multichar-v3-moe8` (RAM guard + milestone pruning).
- `watch_training.py` — Read-only live training status monitor (`--run coop-multichar-v3-moe8 --once`).
- `coop_curriculum.py` / `solo_curriculum.py` — Curriculum stage helpers.
- `slim_checkpoint.py` — Strip optimizer/training state from checkpoints (`~682 MB -> ~170 MB`).
- `prepare_ppo_seed.py` / `distill_multichar.py` — Seed checkpoint preparation and distillation.
- `overnight_train.sh` — Legacy overnight launcher.

## ONNX Export & Mod Parity
- `export_onnx.py` — Export a `.pt` checkpoint to `.onnx` + `.manifest.json` for `SpireNetMod`.
- `dump_golden_parity.py` — Generate golden Python tokenizer/model vectors to verify `SpireNetMod.Core` parity.
- `build_removal_ratings.py` — Build `py/configs/removal-ratings-v01111.json`.

## Evaluation & Analysis
- `eval_coop_suite.py` — Greedy co-op/solo evaluation suite (1p–4p).
- `analyze_coop_eval.py` / `analyze_plan_eval.py` — Post-eval breakdown and baseline comparison.
- `auto_eval_milestones.py` — Automated evaluation over saved milestone checkpoints.
- `eval_v01111_baseline.py` / `eval_concentration.py` / `h5_zero_shot.py` / `critic_gates.py` / `forecast_check.py` / `temp_check.py` — Targeted diagnostic evals.

## Benchmarks & Smoke Tests
- `bench_*.py` (13 scripts) — Micro-benchmarks for actor, learner, model, parsing, PPO, topology, and `v3-moe8` perf.
- `smoke_train.py` / `smoke_real_host.py` / `verify_4gpu_replica_parity.py` — Quick end-to-end smoke & parity checks.
- `fake_spirehost.py` / `fake_gym_server.py` — Fake host/gym processes used by offline tests.
- `practice_real.py` / `practice_game_real.py` — Real-host practice runners.

## Legacy Checkpoint Migrations
- `migrate_*.py` (12 scripts) — One-shot CLI wrappers for historical checkpoint/config migrations.
