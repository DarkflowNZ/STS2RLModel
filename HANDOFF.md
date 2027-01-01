# SpireNet Co-op PPO Handoff (`coop-multichar-v3-moe8`)

Last updated: `2027-01-01` (operational playbooks moved to `.agents/skills/training-ops/SKILL.md`).

> For repo rules, generation boundaries, and checkpoint compatibility, see [AGENTS.md](AGENTS.md).
> For launch, resume, hourly monitoring, healthy ranges, and stop playbooks, see [training-ops/SKILL.md](.agents/skills/training-ops/SKILL.md).
> For tuning history and eval trajectory, see [docs/local/TRAINING_DIARY.md](docs/local/TRAINING_DIARY.md).
> For full v3 upgrade rationale, see [docs/IMPROVEMENTS_LOG_2026_12_26.md](docs/IMPROVEMENTS_LOG_2026_12_26.md).

## 1. Active Run State & Key Paths

- **Status:** `STOPPED` gracefully at `2027-01-01 20:08` (`STOP` file present, `SpireHost: 0/44`).
- **Progress:** `v3536` (`86.0M` decisions, `69,510` games, `errors.jsonl: 54`), ~34 updates into the Jan 1 tuning pass. Next scheduled greedy A10 eval is **`v3850`**.
- **Greedy A10 evals (`176` games, EMA weights):**
  - Latest (`v3350_new`): `59.7%` overall (`1p 50.0%` | `2p 47.9%` | `3p 83.3%` | `4p 91.7%` | co-op `67.7%`).
  - Pre-fork peak (`v2600`): `61.9%` overall (`1p 50.0%` | `2p 50.0%` | `3p 87.5%` | `4p 100.0%` | co-op `71.9%`).
  - Initial v3 baseline (`checkpoints/coop/v3_moe8_v1074_baseline.json`): `1p 46.2%` | `2p 33.3%` | `3p 75.0%` | `4p 50.0%`.
- **Standalone mod (`SpireNetMod`):** `host/SpireNetMod/` (in-process ONNX Runtime; supersedes removed `STS2Agent` HTTP sidecar).

| Item | Path |
| --- | --- |
| Windows repo | `c:\Users\ashlin\OneDrive\Documents\STS2RLModel` |
| WSL repo | `/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel` |
| WSL Python (ROCm, RX 7900 XT) | `/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python` |
| Run directory | `runs/coop-multichar-v3-moe8/` |
| Config | `py/configs/runs/coop_multichar_v3_moe8.json` |
| Seed checkpoint | `checkpoints/coop/coop_multichar_v3_moe8_seed.pt` (~682 MiB, migrated from `v2` `v1073`) |
| Latest checkpoint | `runs/coop-multichar-v3-moe8/ckpt/latest.pt` (~682 MiB, `v3536`) |
| Watchdog / monitor / curriculum | `py/scripts/run_phase2_watchdog.sh`, `py/scripts/watch_training.py`, `py/scripts/coop_curriculum.py` |
| Desktop launchers | `Start_SpireNet_Training.cmd`, `Stop_SpireNet_Training.cmd`, `Watch_SpireNet_Training.cmd`, `Open_SpireNet_Dashboard.cmd` |

## 2. Active Configuration (`coop-multichar-v3-moe8`)

- **Architecture:** `19m` trunk + grouped-GEMM `char_experts=8, char_expert_ff=512` (acting-seat routed for co-op `seat_symmetry=true`), `fight_win_head=true` (`aux_fight_win=0.2`), `plan_slots=0`, `random_ban_input=false`.
- **Solo KL anchoring:** Cached `SoloAnchorBank` (`pi_coef=0.08`, `v_coef=0.0`, `solo_only=true`) against all **5/5** v0.111.1 solo specialists in `checkpoints/v01111/`:
  - `IRONCLAD-S49-v41954-ema.pt`
  - `DEFECT-S48-v31332-ema.pt`
  - `NECROBINDER-S50-v43692-ema.pt`
  - `REGENT-S58-v8515-ema.pt`
  - `SILENT-S35v3-v133333-ema.pt`
- **PPO & curriculum:** `epochs=2`, `envs=44`, `micro_batch=512`, `micro_tokens=16384`, `lr=1.5e-5`, `kl_lr_target=0.004`, `ema_decay=0.9985`, `combat_temperature=0.85`, failure-stratified `midrun_fork` (`p_hard=0.25`, `fork_floor_min=24`, `fork_floor_max=48`), base lineup weights `1p 0.480 / 2p 0.325 / 3p 0.125 / 4p 0.070`, baseline-anchored `coop_curriculum.py`, `EVAL_EVERY=500`.
- **Runtime / WSL2 stability:** `threads + 1x44`, `fast=false`, `blocking_sync=true`, `SPIRE_GPU_LOCK=1`, `MALLOC_ARENA_MAX=2`, `SPIRE_TRIM_EVERY_UPDATES=25` (glibc `malloc_trim(0)` every 25 updates via `spire/sysutil.py`), watchdog RAM guard (`MemAvailable < 2500 MiB` → `SIGTERM` + resume from `latest.pt`), milestone pruning (keeps `6` newest `ckpt/u*.pt`; `latest.pt` is never pruned).

## 3. Operations

Use `powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action status|start|stop` (all WSL commands require `BypassSandbox: true`).
See [.agents/skills/training-ops/SKILL.md](.agents/skills/training-ops/SKILL.md) for the full launch/resume, hourly monitoring, healthy range, escalation, and graceful stop playbooks.

## 4. Legacy Runs (Frozen — Do Not Resume)

- **`coop-multichar-v2`:** Frozen at `v1073` (`26,503,269` decisions, `21,582` games). `runs/coop-multichar-v2/ckpt/latest.pt` is preserved read-only. Baseline A10 WR at `v1073`:
  - `1p A10`: `23.3%` (`IRONCLAD 51.9%`, `DEFECT 28.1%`, `REGENT 23.1%`, `NECROBINDER 14.6%`, `SILENT 12.9%`)
  - `2p A5`: `68.8%` | `2p A10`: `16.3%` | `3p A10`: `32.6%` | `4p A10`: `51.3%`
- **`coop-multichar-v1`:** Superseded v1 run (run directory cleaned up).
