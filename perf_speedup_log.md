# SpireNet Training Speedup Log (`perf/sts2-speedups`)

- **Branch:** `perf/sts2-speedups` (branched from `port/v0.111.1` @ `9118b79`)
- **Perf config copy:** `py/configs/runs/coop_multichar_v3_moe8_perf.json` (live `coop_multichar_v3_moe8.json` untouched)
- **Hardware / Runtime:** AMD Radeon RX 7900 XT (20 GiB VRAM), WSL2 ROCm, PyTorch `2.14.0+rocm10.2.0`
- **Live training status during benchmarks:** idle (no `spire.train` or `run_phase2_watchdog` process active)

## Baseline Config Defaults (`coop_multichar_v3_moe8.json`)

| Key | Value |
| --- | --- |
| `model.preset` | `"19m"` |
| `model.char_experts` / `char_expert_ff` | `8` / `512` |
| `model.fight_win_head` | `true` |
| `ppo.aux_fight_win` | `0.2` |
| `ppo.solo_anchor` | 5 teachers, `pi_coef=0.05`, `v_coef=0.0`, `solo_only=true` |
| `ppo.epochs` / `minibatch` / `micro_batch` / `micro_tokens` | `2` / `4096` / `512` / `16384` |
| `learner.fast` | `false` |
| `learner.pipeline_prepare` | `false` |
| `learner.confident_keep` / `confident_tau` | `0.2` / `0.9` |
| `learner.checkpoint_interval_s` | `180.0` |
| `actor.compile` / `learner.compile` | `false` / `false` |
| `actor.use_graphs` | `false` |

## Phase 0 Baseline Metrics

### `bench_model.py` (`19m-moe`, 41.78M params, synthetic mix)

| Metric | Value |
| --- | --- |
| Infer `T=64 B=44` graph | `3462/s` (`12.71 ms`) |
| Infer `T=64 B=44` eager | `1931/s` (`22.78 ms`) |
| Infer `T=224 B=44` graph | `1477/s` (`29.79 ms`) |
| Infer `T=224 B=44` eager | `2413/s` (`18.23 ms`) |
| Train `mix` budget `16384` | `2370 samples/s` (`1728 ms/step`, peak `7.7 GB`) |
| Train `T=64` budget `16384` | `1994 samples/s` (`2054 ms/step`, peak `5.8 GB`) |
| Train `T=224` budget `16384` | `670 samples/s` (`6111 ms/step`, peak `4.8 GB`) |
| Contention `inference_alone` | `3379.2/s` (`p50=17.8 ms`, `p99=29.4 ms`) |
| Contention `training_alone` | `2358.5/s` |
| Contention `concurrent` | `inf=535.0/s` (`p50=97.2 ms`, `p99=173.2 ms`), `train=2075.2/s` |

### `bench_perf_v3_moe8.py` (`19m` + `char_experts=8` + `fight_win_head` + 5-teacher `SoloAnchorBank`, 43.60M params, 4096 samples, `epochs=2`, `minibatch=2048`, `micro_batch=512`, `micro_tokens=16384`, `fast=false`)

| Metric | Baseline Value |
| --- | --- |
| Actor infer `T=64 B=44` (eager) | `1862.7/s` (`23.621 ms`) |
| Actor infer `T=128 B=44` (eager) | `2117.2/s` (`20.782 ms`) |
| Learner `time_prep_s` | `0.0095 s` |
| Learner `time_train_s` | `9.3924 s` |
| Learner `wall_s` | `9.4050 s` |
| Learner `samples_per_s` | `872.2` |
| Learner `peak_vram_mb` | `8112.0 MiB` |

## Phase A Log

| Item | Status | Commit | Parity Max Diff | Infer T=64 B=44 | Learner `time_train_s` | Learner SPS | Peak VRAM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | baseline | `5fa09a3` | — | `1862.7/s` (`23.62 ms`) | `9.3924 s` | `872.2` | `8112.0 MiB` | Eager, uncached 5-teacher anchor, `bmm` MoE (`bench_model` train mix: `2370/s`, `7.7 GB`) |
| `#1` `char_experts` grouped GEMM | kept | `9697783` | f32 `2.38e-7` / bf16 `atol=3e-2` | `2818.6/s` (`15.61 ms`) | `9.5795 s` | `855.4` | `5380.0 MiB` | **-33.7% VRAM** (`bench_model` train mix: `3130/s`, `4.2 GB`, **+32.1%**); learner wall still dominated by uncached 5-teacher anchor |
| `#2` Cache `SoloAnchorBank` outputs | kept | `0bb35a9` | `0.000e+00` (CPU f32, 2 epochs) | — | `4.9242 s` | `1663.7` | `5375.7 MiB` | **-48.6% learner time (1.95×)** vs `#1`; bit-exact parity across 2 epochs |
| `#3` Unlock `learner.fast=true` | reverted (stop rule) | — | `max_param_delta=3.32e-5`, `loss_fight_win=1.59e-7`, `anchor_kl=4.62e-9` (22/22 passed) | — | `5.1410 s` (`wall=5.5391 s`) | `1593.5` | `5146.4 MiB` | Reverted due to throughput regression vs `#2` (`wall_s` `+12.2%`, `SPS` `-4.2%`, `time_prep_s=0.3963 s` incl. anchor precompute on `SampleBlock`); VRAM dropped `-229.3 MiB` (`-4.3%`). Likely caused by `MicroStepper` per-bucket splitting + `pad_batch` + `round_dim` 25% headroom overhead on `19m-moe` when `graphs=false` |
| `#8` `learner.pipeline_prepare=true` | skipped (config/constraint) | — | — | — | `5.3146 s` (`wall=5.3251 s`) | `1541.4` | `5375.7 MiB` | Kept `false`: `py/spire/train.py:556,558` assert `learner.fast=true` and `topology="processes"`. Empirically `time_prep_s=0.0179 s` (~0.3% of learner wall) and overlapping it with `update_prepared` slowed `wall_s` by `+7.9%` (`4.9364 -> 5.3251 s`, `SPS` `1663.7 -> 1541.4`) likely due to Python GIL/thread contention |

## Phase A Cumulative Summary (`Baseline` → `#2`)

| Metric | Baseline (`5fa09a3`) | After `#1` (`9697783`) | After `#2` (`0bb35a9`) | Delta vs Baseline |
| --- | --- | --- | --- | --- |
| `bench_perf_v3_moe8.py` Infer `T=64 B=44` (eager) | `1862.7/s` (`23.62 ms`) | `2818.6/s` (`15.61 ms`) | `2818.6/s` (unchanged) | **+51.3%** (`-33.9%` ms) |
| `bench_model.py` Train `mix` (`16384` tok) | `2370/s` (`7.7 GB`) | `3130/s` (`4.2 GB`) | — | **+32.1%** (`-45.5%` GB) |
| `bench_perf_v3_moe8.py` Learner `time_train_s` | `9.3924 s` | `9.5795 s` | `4.9242 s` | **-47.6%** (`1.91×` faster) |
| `bench_perf_v3_moe8.py` Learner `wall_s` | `9.4050 s` | `9.5917 s` | `4.9364 s` | **-47.5%** (`1.91×` faster) |
| `bench_perf_v3_moe8.py` Learner SPS | `872.2` | `855.4` | `1663.7` | **+90.7%** |
| `bench_perf_v3_moe8.py` Peak VRAM | `8112.0 MiB` | `5380.0 MiB` | `5375.7 MiB` | **-33.7%** (`-2736.3 MiB`) |

## Phase B — Compiler, Graph & I/O Knobs

### `#4` / `#5` ROCm Benchmarks (`19m` + `char_experts=8` + `fight_win_head`, `B=44`)

| Item / Mode | Status | Parity Max Diff | `T=64 B=44` (ms / SPS / VRAM) | `T=128 B=44` (ms / SPS / VRAM) | Cold / Capture | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| Eager (post-`#1` grouped GEMM) | baseline | `0.0` (ref) | `15.03–29.76 ms` (`1479–2927/s`, `369.5 MiB`) | `24.41–30.28 ms` (`1453–1803/s`, `496.8 MiB`) | `0.024 s` | Post-`#1` eager ref; high WSL2 clock jitter across short loops (initial `bench_perf_v3_moe8.py` saw `15.61 ms` / `2818.6/s` at `T=64`, `20.78 ms` / `2117.2/s` at `T=128`) |
| `#4a` `actor.compile=true` (eager `TorchPolicy._eager`) | **reverted (live recompile stalls)** | `test_eager_actor_compile_parity` PASSED (`atol=3e-2`, incl. `load_state_dict` reload) | **`10.528 ms` (`4179.5/s`, `351.4 MiB`)** vs `19.572 ms` (`2248.1/s`, `369.5 MiB`) | **`16.512 ms` (`2664.7/s`, `378.7 MiB`)** vs `26.520 ms` (`1659.1/s`, `496.7 MiB`) | `109.3 s` / `88.2 s` | Kept `false` after live test on `v2543`: real 13-bucket game shapes triggered consecutive `130.5 s`, `161.9 s`, `114.3 s` recompile stalls (`DPS=0.0–0.3`, `HOST_P99=161.9 s` near `step_timeout=180 s`) and dropped host RAM avail `18 → 4.6 GiB` |
| `#4b` `learner.compile=true` (eager `Learner`) | **reverted (live RAM guard)** | `loss_pi=5e-6`, `loss_v=3e-6`, `fw=0`, `anchor_kl=1e-6`, `approx_kl=6e-6` (`test_eager_learner_compile_parity` PASSED) | `bench_perf_v3_moe8.py`: **`4.1647 s` (`wall=4.1803 s`, `1967.2 SPS`, `6860.8 MiB`)** | — | `266.8 s` | Synthetic win (`+18.2% SPS` vs `#2`), but kept `false` after live `v2544` test: 13-bucket micro-batches stayed in compile >6.5 min, spiked host RAM to `17 GiB / 19 GiB` (`MemAvailable=2133 MiB`), triggered watchdog RAM guard, and dropped C: free space `33.9 → 16.3 GB` |
| `#5a` `actor.use_graphs=true` standalone | kept `false` | `logits=0.00195`, `val=3.7e-5`, `fw=0.0` | `17.735 ms` (`2481.0/s`, `674.8 MiB`) | `26.233 ms` (`1677.3/s`, `925.9 MiB`) | `0.225 s` / `0.220 s` | Slower and **+82–86% VRAM** vs best eager because `Block.forward` falls back to `bmm` during CUDA graph capture |
| `#5b` `actor.use_graphs=true` + `actor.compile=true` | reverted (ROCm fault) | — | CRASH | — | — | First crashed with Dynamo guard break on `torch.cuda.is_current_stream_capturing()` (fixed in `0939fc6`); re-run hit `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (`__amd_rocclr_copyBuffer`) + GPU stall. GPU recovered cleanly on health probe |

### `#7` Checkpoint & Eval Cadence

- **`py/configs/runs/coop_multichar_v3_moe8_perf.json`:** raised `learner.checkpoint_interval_s` from `180.0` to `600.0` (cuts 682 MiB 9p checkpoint writes by **3.3×** while capping crash rollback at ≤10 min).
- **`py/scripts/run_phase2_watchdog.sh`:** verified `EVAL_EVERY="${EVAL_EVERY:-250}"` is already env-configurable with unchanged default `250`, and `bash -n` passes cleanly.

#### Opt-In WSL2 Native ext4 (`~/spire_runs`) Migration & Sync Checklist (NOT Executed)

1. **Stop live training cleanly:**
   ```bash
   touch /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/STOP
   ```
   Confirm no `spire.train` or `run_phase2_watchdog` process remains.
2. **Copy active run state to native WSL2 ext4:**
   ```bash
   mkdir -p ~/spire_runs/coop-multichar-v3-moe8/ckpt
   rsync -ah --progress /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/ckpt/latest.pt ~/spire_runs/coop-multichar-v3-moe8/ckpt/
   rsync -ah /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/metrics.jsonl ~/spire_runs/coop-multichar-v3-moe8/
   rsync -ah /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/train_state.json ~/spire_runs/coop-multichar-v3-moe8/
   ```
3. **Point run config / env var at ext4:**
   - Set `"run_root": "/home/ashlin/spire_runs"` in the promoted run config (and `RUN_DIR="$HOME/spire_runs/coop-multichar-v3-moe8"` / `SPIRE_RUN_ROOT="$HOME/spire_runs"` for helper scripts like `coop_curriculum.py`).
4. **Periodic backup back to Windows OneDrive (`/mnt/c/...`):**
   ```bash
   rsync -a --update ~/spire_runs/coop-multichar-v3-moe8/ckpt/latest.pt /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/ckpt/
   rsync -a --update ~/spire_runs/coop-multichar-v3-moe8/metrics.jsonl ~/spire_runs/coop-multichar-v3-moe8/train_state.json /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/
   ```
5. **Rollback:** Touch `$RUN_DIR/STOP`, copy newest `latest.pt` + `metrics.jsonl` + `train_state.json` back to `/mnt/c/.../runs/coop-multichar-v3-moe8/`, and restore `"run_root": "../runs"`.

## Phase C — Opt-In Sample-Efficiency Experiments (Prepared-Only, NOT Enabled)

None of the items below are enabled in `py/configs/runs/coop_multichar_v3_moe8_perf.json`. Each should be tested independently as a controlled A/B run against the current baseline using `py/scripts/auto_eval_milestones.py`:

```bash
PY=/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python
$PY -B py/scripts/auto_eval_milestones.py \
  --run coop-multichar-v3-moe8 \
  --run-dir /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8 \
  --out-dir /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/checkpoints/coop \
  --baseline /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/checkpoints/coop/v3_moe8_v1074_baseline.json \
  --device cuda --parallel 16 --solo-games 16 --coop-games 12 --ascension 10 --seed-base 2000 --once
```

### `#6` Confident-Step Downsampling (`learner.confident_keep` / `learner.confident_tau`)

- **Current baseline:** `"confident_keep": 0.2, "confident_tau": 0.9, "confident_exempt_kinds": [1, 5, 6, 7, 8]`
- **Candidate A/B diffs (test one at a time; keep exempt kinds intact):**
  ```json
  { "learner": { "confident_tau": 0.85, "confident_keep": 0.2, "confident_exempt_kinds": [1, 5, 6, 7, 8] } }
  ```
  or
  ```json
  { "learner": { "confident_tau": 0.9, "confident_keep": 0.1, "confident_exempt_kinds": [1, 5, 6, 7, 8] } }
  ```
- **Watch metrics:** `kept / iteration_samples`, `loss_pi`, `approx_kl`, greedy solo/co-op win rate across 2 milestones.

### `#11` Failure-Stratified Hard-Case Forks (`hard_case.failure_stratified`, `hard_case.fork_floor_max`)

- **Prerequisite (`py/spire/train.py:739`):** `mode` in `("midrun_fork", "mixed")` requires a `--search` host launch spec via `hard_case.host_config` or `hosts.real_config` (never with `--allow-debug-options`).
- **Schema verified from `py/spire/hard_case.py` (`HardCaseConfig`):**
  ```json
  {
    "hard_case": {
      "mode": "midrun_fork",
      "p_hard": 0.25,
      "failure_stratified": true,
      "fork_floor_min": 6,
      "fork_floor_max": 48,
      "fork_bank_size": 4,
      "max_pending_forks": 4,
      "max_replays": 3,
      "max_age_updates": 3000,
      "fork_on_card_reward": true,
      "max_snapshots_per_ep": 2,
      "fork_min_floor_gap": 1
    }
  }
  ```
- **Watch metrics:** `hard_case` outcome bucket win rates (kept separate from `normal` outcomes), RAM usage (~5.5 MiB COW per parked snapshot), and greedy eval win rate on Act 2/3 floors.

### `#12` Adaptive Co-op Curriculum (`py/scripts/coop_curriculum.py`)

- Polls newest `"kind": "train"` row in `runs/<run>/metrics.jsonl` and rebalances `sampling.json` (re-read live every `sampling_poll_s: 30.0 s` without restarting training).
- **Dry-run preview:**
  ```bash
  cd /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py
  python3 -B scripts/coop_curriculum.py --run coop-multichar-v3-moe8 --once --dry-run
  ```
- **Live loop (every 20 min):**
  ```bash
  cd /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py
  python3 -B scripts/coop_curriculum.py --run coop-multichar-v3-moe8 --interval 1200
  ```
- **Watch metrics:** per-lineup win rates within 1p/2p/3p/4p seat groups (seat-group totals remain fixed by default).

### `#13` PPO Epochs & LR Sweep (`ppo.epochs=3` / `ppo.lr`)

- **Calibration context:** observed `approx_kl` is `0.0039–0.0062` vs `target_kl=0.03` and `kl_lr_target=0.006`. After `#1` + `#2` cut learner wall time by `47.5%` (`9.4050 → 4.9364 s`), a 3rd PPO epoch (~`+50%` learner compute) is now affordable if sample efficiency improves.
- **Candidate A/B diffs (test separately):**
  ```json
  { "ppo": { "epochs": 3 } }
  ```
  or conservative LR bump (still below `target_kl=0.03`):
  ```json
  { "ppo": { "lr": 2.0e-5, "kl_lr_target": 0.008 } }
  ```
- **Watch metrics:** `approx_kl` (abort/revert if sustained `> 0.02`), `clipfrac`, `anchor_kl`, and greedy milestone win rate.
