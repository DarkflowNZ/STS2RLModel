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
| `#2` Cache `SoloAnchorBank` outputs | kept | pending | `0.000e+00` (CPU f32, 2 epochs) | — | `4.9242 s` | `1663.7` | `5375.7 MiB` | **-48.6% learner time (1.95×)** vs `#1`; bit-exact parity across 2 epochs |
