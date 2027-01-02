# SpireNet Training Pipeline, RL Setup & Architecture Technical Audit

- **Repository HEAD:** `25d5c99` (`port/v0.111.1`)
- **Mode:** Strictly read-only audit (no source, config, dependency, or checkpoint modifications; no training runs launched)
- **Active Run Audited:** `coop-multichar-v3-moe8` (`py/configs/runs/coop_multichar_v3_moe8.json`) at checkpoint `v4307` (`106,092,944` decisions, `88,085` games, `starts=62`), `44,658,029` total parameters (`22,587,757` active per forward, `9,458,688` dead)
- **Hardware / Runtime:** AMD Radeon RX 7900 XT (20 GiB VRAM, `gfx1100`), WSL2 ROCm (`topology="threads"`, `1x44`, `fast=false`, `blocking_sync=true`, `SPIRE_GPU_LOCK=1`)
- **Latest Greedy A10 Milestone Eval (`v3851`, 176 games):** `58.5%` overall (`1p 55.0%` | `2p 37.5%` | `3p 75.0%` | `4p 95.8%`; solo `IRONCLAD 68.8%`, `SILENT 81.2%`, `DEFECT 68.8%`, `REGENT 31.2%`, `NECROBINDER 25.0%`). Pre-fork peak `v2600`: `61.9%` (`1p 50.0%` | `2p 50.0%` | `3p 87.5%` | `4p 100.0%`).
- **Live Normal Stochastic Training WR (`episodes.jsonl`, last 5,000 episodes):** `1p 23.6%` | `2p 26.5%` | `3p 52.4%` | `4p 71.1%` (decision share: `1p 27.7%`, `2p 35.5%`, `3p 23.2%`, `4p 13.6%`).

---

## 1. Executive Summary

### Current Pipeline Architecture Overview

```text
44x C# .NET 9 SpireHost (--serve --search, linux_wsl_search.toml)
   │  stdio (88 Python daemon reader/stderr threads)
   ▼
proto.py  ──►  spire_native.c / tokenize.py (Entity tokenizer, 13 token buckets 20..384)
   │
   ▼
Single Actor Thread (TorchPolicy, eager BF16, max_batch=min_group=44, max_wait_ms=15.0)
   │  SPIRE_GPU_LOCK=1 (priority-contested single RX 7900 XT)
   ▼
RolloutStore (segment_len=256, max_pending_steps=4096, keep_bootstrap_sample=true)
   │  SegmentRing (capacity=131,072)
   ▼
Learner Thread (eager PPO, epochs=2, iter=24,576, mb=4,096, micro_tokens=16,384)
   │  HL-Gauss 51-bin critic | aux_fight_win=0.2 | cached 5-teacher SoloAnchorBank (pi_coef=0.08)
   │  AdamW (lr=1.5e-5, kl_lr_target=0.004, grad_clip=1.0, ema_decay=0.9985)
   ▼
SpireNet (19m 8-layer d=384 entity transformer + 8-slot char_experts + 5 bolt-on mech modules)
   │
   ▼
ONNX Export (coop_v3_moe8_u2793.onnx: 185.6 MB, 5,011 nodes)  ──►  SpireNetMod (CPU ORT)
```

### Top 5 Highest-Leverage Bottlenecks & Opportunities

| Rank | ID(s) | Area | Headline Finding | Measured Impact |
| --- | --- | --- | --- | --- |
| **1** | `[SPEED-01]`, `[SPEED-02]`, `[SPEED-08]` | RAM / Stability | WSL2 RAM-guard recycle storm & exit-134 ROCm fault: `25d5c99` (`P2-B1`) switched `SPIRE_COMPILE_MECHS=1` to per-instance `self._compiled_mech_fns` across 7 models × 2 `has_map` (driving recycles from 4 in 8.3h / 107–133 min / 0 crashes under `7f1994a` to **12 in 9.1h / 34–53 min — 2.6×–3× worse — plus exit-134 `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`**), compounded by in-process 543.7 MiB `metrics.jsonl` parsing every 300 s and `keep_bootstrap_sample=true` pinning 44× `EncodedBatch` views | Multi-GiB transient RAM spikes, 35–84 s shutdown stalls, repeated restart churn (`starts=62`), and confirmed ROCm exit-134 aperture fault (`runs/phase2_resume_20270102_130740_a1.log`). |
| **2** | `[QUAL-01]` | RL Quality | Action-dependent `confident_keep=0.2` (`confident_unbiased_mode="off"`, `confident_policy_only=false`) — **precedent validated:** 100%-WR Defect teacher (`py/configs/runs/S48-defect-19m-kick-v01140.json:331`) already uses `"state_only"` | Drops 20.9% of rows (`5,160/24,698`), overweights blunders **5×**, biases `V(s)` downward, breaks baseline invariance, and drops **78.1%** of `REWARD` bootstrap states. **Config-only fix already in code.** |
| **3** | `[QUAL-03]` | Hard-Case / Fork | `hard_case` `midrun_fork` suffered **13,947 `fork_failures`**, starved 2p/3p/4p replays **1.9×–2.9×**, evicted **45.7%** of snapshots early, and pinned forks at floor **27.2** (directly explaining the Jan 1 `TRAINING_DIARY.md` mystery after `fork_floor_min: 6→24`) | Preserving `36cf473`'s strict C# fair-play guard (`HasUnopenedCardRewardOnStack`), Python rollback + `fork_on_card_reward: false` + `fork_min_floor_gap: 6` redirects replays to co-op Act 3 double-boss floors (`45–46`). |
| **4** | `[ARCH-01]`, `[ARCH-02]` | Architecture / Co-op | Simultaneous co-op combat (`G.ACTING_SEAT == -1`) collapses MoE routing to alphabetically-first Seat 0 + `turn_b` / `DMG_SEAT0..3` blindness (**Layer 3**, extending `c73fb6b` and `bug_hunt.md` `C-1`), plus 11×–21× under-trained active MoE experts (`exp_w2` residual `0.027–0.056` vs `ff2` `0.612`) | Directly explains why `2p` lags `3p`/`4p` (`37.5%` vs `75.0%/95.8%` greedy A10 WR): Seat 1's cards/powers/relics/threats are misrouted or compared against Seat 0's HP/block until Seat 0 ends turn. |
| **5** | `[QUAL-02]`, `[ARCH-06]` | Curriculum / Mod UX | `coop_curriculum.py` froze **0/35** co-op lineups across 62 restarts (3p/4p burn **36.8%** of decisions at 52–71% WR), preserving `c7433c2`'s immutable baseline anchoring; `SpireNetMod` ONNX (`185.6 MB`, `23.1 ms` CPU p50) suffers double `in_proj` GEMM, unfolded `StaticPrior`, and `37.8 MB` dead experts | Rebalancing decision share targets lagging `2p`/`NECROBINDER`/`REGENT`; exact export optimizations (scoping 4-col delta to `is_in_onnx_export()` to keep `25d5c99` CPU OpenBLAS parity) cut `.onnx` to `< 135 MB` FP32 / `< 50 MB` INT8. |

### Historical Reconciliation Summary (Changes vs. Initial Audit)

Reconciled against `docs/local/TRAINING_DIARY.md`, `docs/IMPROVEMENTS_LOG_2026_12_26.md`, `docs/IMPROVEMENTS_LOG_2027_01_02.md`, `docs/local/analysis/2026-12-30-training-speedup-analysis.md`, `docs/local/analysis/2026-12-31-greedy-wr-regression-and-rollback.md`, `docs/local/archive/perf_speedup_log.md`, `docs/local/archive/bug_hunt.md`, `docs/EVAL_LEAKS_V1609.md`, `docs/TRAINING.md`, watchdog logs, and git history (`00d2395`, `36cf473`, `7f1994a`, `c7433c2`, `25d5c99`):

| Finding | Initial → Revised Severity | Initial → Revised Risk | Key Historical Evidence & Scope Change |
| --- | --- | --- | --- |
| `[SPEED-08]` | `HIGH` → **`CRITICAL`** | `LOW` → `LOW-MEDIUM` | Smoking gun: `7f1994a` global `_COMPILED_MECH_CACHE` had 4 recycles in 8.3h (107–133 min, 0 crashes, `phase2_watchdog_20270102_000440.log`) vs `25d5c99` `P2-B1` per-instance `_compiled_mech_fns` had **12 recycles in 9.1h (34–53 min) + exit-134** (`phase2_watchdog_20270102_083227.log`). |
| `[SPEED-03]` | `CRITICAL` → **`HIGH`** | `MEDIUM` → **`HIGH`** | `SPIRE_GPU_LOCK=1` (`00d2395`) prevents WSL2 ROCDXG single-queue hangs (`bug_hunt.md` H-2). Removed `current_stream().synchronize()` and unsynchronized async `max_inflight=2` on WSL2; gated async eager on `not _gpu_lock.ENABLED` (Native Linux). |
| `[SPEED-04]` | `HIGH` → **`MEDIUM`** | `LOW` → `MEDIUM` | `1x44, wait=15ms` is the benchmark-winning WSL2 mode (`run_phase2_watchdog.sh:5`); splitting to `min_group=16` multiplies full-device sync preemptions 2×–3× under `SPIRE_GPU_LOCK=1`. Requires concurrent A/B sweep. |
| `[SPEED-05]` | `HIGH` → **`MEDIUM`** | `MEDIUM` → `MEDIUM` | `perf_speedup_log.md` `#3` (`fast=true` w/o graphs) regressed `+12.2%`; `#8` (`pipeline_prepare`) regressed `+7.9%`; `25d5c99` already added eager `collate_block`. Defer `fast=true` until `[ARCH-04]`. |
| `[SPEED-06]` | `HIGH` → **`MEDIUM`** | `LOW` → `MEDIUM` | `7f1994a` profiled pipe IPC at only `~6.4%` of actor step time (`TRAINING_DIARY.md:86`); `bug_hunt.md` H-5 notes POSIX pipe edge-case risk. |
| `[SPEED-07]` | `HIGH` → **`MEDIUM`** | `LOW` → `LOW` | `238401a` raised `checkpoint_interval_s` `180→600 s`; `25d5c99` (`P1-B2`) added `MemoryWeightChannel` and moved disk I/O out of `gpu_guard()`. Same-device D2D copy **must** use `sync_cuda=True` under `SPIRE_GPU_LOCK=1`. |
| `[SPEED-10]`, `[SPEED-11]` | `MEDIUM` → **`LOW`** | `LOW` → `LOW` | `time_prep` (~0.1–0.2 s) and `SpireHost` wait (`~1.6%`) are not bottlenecks (`2026-12-30-training-speedup-analysis.md:15-16`, `TRAINING_DIARY.md:86`). |
| `[QUAL-01]` | `CRITICAL` (unchanged) | `LOW` (unchanged) | **Validated:** `S48-defect-19m-kick-v01140.json:331` already uses `"state_only"`. Stage `state_only` + `Kind.REWARD` exempt first (0 cost), A/B `confident_policy_only` separately (~+20% learner cost). Do NOT run `perf_speedup_log.md` `#6` (`keep=0.1`) while `"off"`. |
| `[QUAL-02]` | `CRITICAL` → **`HIGH`** | `LOW` → `LOW-MEDIUM` | `2p|A5` was already `72–79%` (`EVAL_LEAKS_V1609.md:118`). Strictly preserve `c7433c2`'s immutable `config.json` baseline anchoring + `min_mult >= 0.5` floor after Dec 30 collapse. |
| `[QUAL-03]` | `CRITICAL` (unchanged) | `LOW` → `LOW-MEDIUM` | **Do NOT weaken C# `HasUnopenedCardRewardOnStack` (`36cf473` fair-play guard / `MacroLeakTests.cs`).** Cap WSL2 `fork_bank_size` at `8–10` (not `24`) due to `.NET` COW RAM, staged after RAM fixes. |
| `[QUAL-04]` | `HIGH` → **`LOW`** | `MEDIUM` → **`HIGH`** | `9118b79`/`ee32b9d` (`kl_lr_target` `0.004→0.006→0.008`, `lr 2.0e-5`) caused `-12.5 pp` greedy WR collapse (`64.8%→52.3%`, Dec 31 rollback). Removed `kl_lr_target=0.008–0.010` recommendation; keep `0.004`. |
| `[QUAL-05]` | `HIGH` → **`MEDIUM`** | `LOW` → **`HIGH`** (global) / `LOW-MEDIUM` (MoE) | `grad_clip=1.0, adam_eps=1e-5` is universal across all 20 configs; raising global `grad_clip` to `3.0` risks trunk instability. Keep global `grad_clip=1.0`; use MoE-only `adam_eps=1e-6` + `char_experts_lr_mult=3.0–5.0`. |
| `[QUAL-06]` | `HIGH` → **`MEDIUM`** | `LOW` (unchanged) | `c7433c2` raised `pi_coef: 0.05→0.08` to halt `1p` drift; Silent solo jumped `43.8%→81.2%` (`v3851`). Ship `SILENT` `DISCARD_POTION` mask fix only; defer fading `pi_coef=0.08`. |
| `[QUAL-07]`, `[QUAL-08]` | `MEDIUM` → **`LOW`** | `LOW` → `MEDIUM` | `TRAINING_DIARY.md:65` deliberately avoids premature cooling (`combat_temperature=0.85`, `ent_coef=0.0028`). `4p` is already `95.8%` greedy A10 under `lam=0.99`. |
| `[ARCH-01]` | `CRITICAL` (unchanged) | `MEDIUM` → `MEDIUM-HIGH` | Layer 3 extending `c73fb6b` and `bug_hunt.md` `C-1`; even in-place mech fix alters `v4307` feature semantics and needs fine-tune + ONNX parity refresh. |
| `[ARCH-02]` | `HIGH` (unchanged) | `LOW` → `LOW-MEDIUM` | `char_experts=8` reserves `e1` for v0.114.0 `FOOL`; prefer pruning dead slots at ONNX export time (`[ARCH-06]`) and use conservative `char_experts_lr_mult: 3.0–5.0`. |
| `[ARCH-03]`, `[ARCH-04]` | `HIGH` → **`MEDIUM`** | `MEDIUM` → `MEDIUM-HIGH`/`HIGH` | `perf_speedup_log.md` `#4a/#4b` (`389c34d`/`2acbff1`) & `#5a/#5b` hit compile stalls, `+82–86%` graph VRAM bloat, and `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`. Gate on probes & Native Linux. |
| `[ARCH-05]` | `HIGH` → **`MEDIUM`** | `LOW` → `MEDIUM` | `7f1994a` gated `_ent_mask` and `25d5c99` cached eval `StaticPrior`; `P2-B2` warns against data-dependent branches in Dynamo ONNX export. Precompute active indices on CPU. |
| `[ARCH-06]` | `HIGH` (Mod UX) | `LOW` (unchanged) | `25d5c99` kept CPU full-GEMM in `_project_entities` for `test_seat_migration.py` OpenBLAS parity; scope 4-col delta strictly to `torch.onnx.is_in_onnx_export()`. |

### Suggested Implementation Order

1. **Phase 1 — Immediate WSL2 Stability & Zero-Risk Quality Wins:**
   `[SPEED-01]` (`dashboard_interval_s: 0.0` + lean `metrics.jsonl`) → `[SPEED-08]` (disable `_compile_mechs` on frozen teachers / share config-keyed extractor or `SPIRE_COMPILE_MECHS=0`, plus `empty_cache()`) → `[SPEED-02]` (`keep_bootstrap_sample: false` + copy on seal) → `[QUAL-01]` (`state_only` + `Kind.REWARD` exempt first; A/B `confident_policy_only` separately) → `[QUAL-09]` (`max_pending_steps: 8192`, strictly **after** `[SPEED-02]`) → `[QUAL-03]` (Python `_hc_cancel_capture` rollback + `fork_on_card_reward: false` + `fork_min_floor_gap: 6`; defer `fork_bank_size: 8–10` until RAM verified) → `[QUAL-02]` (persistent `episodes.jsonl` + pooled `group_wr` + `c7433c2` baseline anchoring & `min_mult >= 0.5`) → `[ARCH-02]`/`[QUAL-05]` (MoE-only `char_experts_lr_mult: 3.0–5.0` & `adam_eps: 1e-6`, keeping global `grad_clip=1.0`) → `[QUAL-06]` (`SILENT` dominated `DISCARD_POTION` mask fix only; keep `pi_coef=0.08`) → `[ARCH-06]` (ONNX 4-col delta under `is_in_onnx_export()`, folded `StaticPrior`, export-time dead-expert pruning, INT8) → `[SPEED-07]` (dedup milestone save + `sync_cuda=True` D2D publish) → `[SPEED-09]` (direct byte-unpack in `observe_seats`).
2. **Phase 2 — Medium Effort (Benchmarked Under WSL2 Constraints):**
   `[SPEED-03]` (mid-microbatch `yield_if_contended(sync_cuda=True)` only on WSL2; gate async `max_inflight=2` on `not _gpu_lock.ENABLED` for Native Linux) → `[SPEED-04]` (concurrent `SPIRE_GPU_LOCK=1` A/B sweep before changing `min_group=44`) → `[SPEED-05]` (eager pinned staging + exact-shape bucketing; defer `fast=true` until `[ARCH-04]`) → `[SPEED-06]` (Linux `PosixPipeMux` for `hard_case` with soak test) → `[ARCH-05]` (CPU-precomputed active indices gated off during ONNX/compile) → `[ARCH-03]` (gated on Open Question #1 SDPA probe) → `[SPEED-10]` / `[SPEED-11]` (low-priority CPU hygiene).
3. **Phase 3 — Structural / Native Linux ROCm / v4:**
   Native Linux dual-boot (`scripts/setup_native_linux_rocm.sh` to drop `SPIRE_GPU_LOCK=1` cleanly) → `[ARCH-01]` (in-place mech fix w/ fine-tune & ONNX refresh; token-level seat-owned MoE for v4) → `[ARCH-04]` (fused grouped-GEMM MoE to unlock HIP graphs without `bmm` VRAM bloat) → `[ARCH-07]` (seat-order permutation augmentation + extended FiLM) → `[ARCH-08]` (detached `CriticTower` + action cross-attention + trunk preview `VAR`s; leave `fight_win_head` untouched on v3) → `[ARCH-09]` (RMSNorm + QK-Norm + SwiGLU + AdaLN-Zero + unified encoder).
4. **Explicitly Deferred / Do Not Change Mid-Run:**
   `[QUAL-04]` (do **not** raise `kl_lr_target=0.004`), global `[QUAL-05]` (keep `grad_clip=1.0`), `[QUAL-06]` `pi_coef=0.08` fade, `[QUAL-07]` premature `combat_temperature=0.85` / `ent_coef=0.0028` cooling, `[QUAL-08]` `lam=0.99` retuning.

---

## 2. Detailed Findings & Recommendations

### 2.1 Speed & Throughput

#### [SPEED-01] In-process full-file parsing of 543.7 MiB `metrics.jsonl` every 300 s drives WSL2 RAM spikes and 35–84 s shutdown stalls
- **ID & Title:** `[SPEED-01]` In-process full-file parsing of 543.7 MiB `metrics.jsonl` every 300 s drives WSL2 RAM spikes and 35–84 s shutdown stalls
- **Severity / Impact:** `CRITICAL`
- **Effort / Risk:** `LOW`
- **Location:** `py/configs/runs/coop_multichar_v3_moe8.json:706`, `py/spire/train.py:1633-1634`, `py/spire/train.py:1661-1669` (`Supervisor.run`, `_poll_sampling`, `_dashboard`), `py/spire/dashboard.py:71-89`, `py/spire/dashboard.py:661-672` (`RunData.load`, `write_dashboard`), `py/spire/metrics.py:126-163`, `py/spire/metrics.py:390-413` (`JsonlWriter`, `OutcomeTracker.summary`)
- **Issue:** Every 300 s during training (and again during graceful shutdown at `train.py:1633-1634`), the supervisor thread inside the **live training process** invokes `write_dashboard(self.run_dir)` → `RunData.load(metrics_path)`. `RunData.load` parses every single line of `runs/coop-multichar-v3-moe8/metrics.jsonl` (**570,085,049 bytes = 543.7 MiB**; average `train` row is 17.2 KB because `OutcomeTracker.summary()` embeds full `death_floor`, `death_room`, `top_killers`, and `failures` dicts for all ~40 lineups every 30 s) into nested Python dicts simultaneously. Note that commit `25d5c99` bounded caches in `web_dashboard/data.py` but did not modify `spire/dashboard.py`. Materializing 544 MiB of JSON in-process spikes transient RAM by ~2.5–4.5 GiB, holds the GIL for tens of seconds, fragments pymalloc/glibc arenas (even with `MALLOC_ARENA_MAX=2`), drives clockwork 34–52 min RAM-guard recycles (11 recycles in 8 hrs in `runs/phase2_watchdog_20270102_083227.log`), and produces 35–84 s shutdown stalls.
- **Recommendation:**
  1. Immediately set `"dashboard_interval_s": 0.0` in `py/configs/runs/coop_multichar_v3_moe8.json` (use the standalone out-of-process `web_dashboard` instead).
  2. If keeping static HTML generation, spawn `write_dashboard` in a short-lived subprocess so the OS reclaims 100% of parser memory on exit, and stream/retain only scalar chart fields in `RunData.load`.
  3. Move bulky per-lineup `death_floor`/`top_killers` dicts to a 300–600 s cadence (or `train_state.json`) and add 50 MiB rotation to `JsonlWriter`.
  ```json
  "dashboard_interval_s": 0.0
  ```
- **Rationale & Sources:** CPython's pymalloc and glibc's malloc do not reliably return fragmented arena pages after freeing millions of transient JSON dicts inside a long-lived process. Isolating full-log parsing out-of-process completely removes both the peak RAM spike and GIL pause from the hot training process. **Historical context:** Phase 5 RSS mitigation (`docs/IMPROVEMENTS_LOG_2026_12_26.md:57-64`) added `MALLOC_ARENA_MAX=2` and `malloc_trim(0)`, and commit `25d5c99` (`docs/IMPROVEMENTS_LOG_2027_01_02.md:80`) bounded caches only in `web_dashboard/data.py`, leaving `spire/dashboard.py` untouched.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test confirming `Supervisor._dashboard` is never invoked when `dashboard_interval_s == 0.0` and that rotated `metrics.jsonl` segments remain valid newline-delimited JSON.
  - **Benchmark / Metric:** Run a 60-minute soak and measure `MemAvailable` slope, watchdog recycle count, and graceful shutdown time. **Pass:** `MemAvailable` drop `< 500 MiB/hr`, `0` RAM-guard recycles/hr, shutdown time `< 10 s`.

#### [SPEED-02] `keep_bootstrap_sample=true` pins 44-frame `EncodedBatch` NumPy views per `CUT` segment (~44× dead RAM)
- **ID & Title:** `[SPEED-02]` `keep_bootstrap_sample=true` pins 44-frame `EncodedBatch` NumPy views per `CUT` segment (~44× dead RAM)
- **Severity / Impact:** `CRITICAL`
- **Effort / Risk:** `LOW`
- **Location:** `py/configs/runs/coop_multichar_v3_moe8.json:253`, `py/spire/actor.py:2007` (`Actor._launch_rows`), `py/spire/tokenize.py:1404` (`EncodedBatch.samples`), `py/spire/rollout.py:366-388` (`_Open.seal`), `py/spire/rollout.py:595-597` (`RolloutStore.add_step`)
- **Issue:** `actor.py:2007` calls `enc.samples()` with `copy=False`, producing `Sample` objects whose NumPy arrays are **views** into the entire 44-frame `EncodedBatch`. `_Open.seal()` (`rollout.py:366-375`) compacts `self.samples` into a dense `SampleBlock.from_samples(self.samples)` specifically so those 44-frame batch buffers can be freed — **but** `rollout.py:595-597` passes the uncompacted `sample` as `boot_sample`, and `rollout.py:388` stores `bootstrap_sample=boot_sample` without copying. Even though `recompute_values=false` and `practice.enabled=false` (so `bootstrap_sample` is never read), every `CUT` segment sitting in `tr.pending` (up to 44 envs × 16 segments) and `SegmentRing` (~85 `CUT`s per iteration, up to 512 segments) pins an entire 44-frame `EncodedBatch` in RAM (up to ~22,500 dead frames). Open `_Open.samples` lists across 44 envs likewise hold up to 255 views pinning distinct batches until `seal()`.
- **Recommendation:**
  1. Set `"keep_bootstrap_sample": false` in `py/configs/runs/coop_multichar_v3_moe8.json` (and `coop_multichar_v3_moe8_linux.json`).
  2. Permanently fix `_Open.seal()` in `py/spire/rollout.py:388` to clone `boot_sample` before storing it:
  ```python
  if boot_sample is not None and type(boot_sample) is Sample:
      boot_sample = SampleBlock.from_samples([boot_sample])[0]
  ```
  3. Optionally compact `_Open.samples` every 32–64 steps to release open-segment `EncodedBatch` views sooner.
- **Rationale & Sources:** Standard NumPy view lifetime hazard: a small slice/view keeps the entire underlying `ndarray` allocation alive until the last view is garbage-collected. Deep-copying only the single bootstrap row breaks the reference chain immediately. **Historical context:** `keep_bootstrap_sample=true` is strictly asserted for `practice`, `constructed`, and `plans` configs (`py/spire/train_config.py:521,559,616`, `py/tests/test_plans.py:700-706`, e.g., `S44g`, `S50v2`). Setting `false` is safe specifically for `coop-multichar-v3-moe8` (which disables all three); cloning `boot_sample` in `_Open.seal()` permanently fixes both modes.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test calling `enc.samples(copy=False)` → `RolloutStore.add_step` → `seal()`, asserting `seg.bootstrap_sample.raw.base is None` (or owns a 1-row buffer, not the 44-row batch buffer).
  - **Benchmark / Metric:** Track Python process RSS (`VmRSS` in `/proc/<pid>/status`) over 50 consecutive updates. **Pass:** RSS plateaus after warmup (`< 100 MiB` growth from updates 10 to 50) with no change in `explained_variance` or `gae_joined_cuts`.

#### [SPEED-03] `SPIRE_GPU_LOCK=1` coarse hold + inert `max_inflight=2` collapses actor throughput 3.5×–4.5× during learner updates
- **ID & Title:** `[SPEED-03]` `SPIRE_GPU_LOCK=1` coarse hold + inert `max_inflight=2` collapses actor throughput 3.5×–4.5× during learner updates
- **Severity / Impact:** `HIGH` *(revised from `CRITICAL` — `SPIRE_GPU_LOCK=1` is a mandatory WSL2 ROCDXG stability invariant)*
- **Effort / Risk:** `HIGH` *(revised from `MEDIUM` — relaxing device sync or lock boundaries carries WSL2 ROCDXG hang/aperture-fault risk)*
- **Location:** `py/spire/_gpu_lock.py:19-91` (`yield_if_contended`, `_locked_sync`, `gpu_guard`), `py/spire/actor.py:856-880` (`TorchPolicy._eager`), `py/spire/actor.py:894-940` (`TorchPolicy._launch_encoded`), `py/spire/learner.py:2443`, `py/spire/learner.py:2475` (`Learner._minibatch`), `py/spire/solo_anchor.py:268-295` (`SoloAnchorBank.precompute`), `py/spire/train.py:365`, `py/spire/train.py:789-793`
- **Issue:** Because `actor.use_graphs=false`, `TorchPolicy._launch_encoded` (`actor.py:894-940`) runs `_eager()` synchronously and calls `torch.cat(cols, 1).cpu().numpy()` (`actor.py:880`), returning `event=None`. Thus `max_inflight=2` is completely inert (`stage_us.gpu = 0.003 us/dec`, 0% host/GPU overlap). Simultaneously, the learner holds `gpu_guard()` for entire `micro_tokens=16384` forward+backward micro-batches (~80–250 ms) and `SoloAnchorBank.precompute` forces `t_cap = max(65536, micro_tokens)` (`solo_anchor.py:270`, 4× larger than learner!) before yielding. Every yield/release calls full-device `torch.cuda.synchronize()` (`_gpu_lock.py:31, 78`). Live `metrics.jsonl` (`v4304–v4307`): actor drops from **820–840 dec/s** (learner idle, `infer_ms_p50=29–34 ms`) to **173–222 dec/s** (learner active, `infer_ms_p50=176–205 ms`, `p99=641 ms`), leaving the learner waiting `wait_s=3.6–21.6 s` per update.
- **Recommendation:**
  1. **Safe on WSL2 (`SPIRE_GPU_LOCK=1`):** Call `yield_if_contended(sync_cuda=True)` **between** `loss.backward()` setup and forward inside `Learner._minibatch` (cutting max uninterrupted GPU hold in half while keeping full-device drain intact).
  2. **Optional WSL2 A/B:** Test lowering `solo_anchor.py:269-270` `t_cap` from `65536` to `16384–32768` (explicitly measure net upd/hr since `7f1994a` raised `t_cap` to `65536` to cut standalone precompute from `0.74 s` to `0.52–0.56 s`).
  3. **Do NOT do on WSL2:** Do **not** replace `torch.cuda.synchronize()` in `_gpu_lock.py:31, 78` with `torch.cuda.current_stream().synchronize()`, and do **not** run unsynchronized async `max_inflight=2` actor launches on `self.stream` while releasing `gpu_guard()` under `SPIRE_GPU_LOCK=1`.
  4. **Native Linux ROCm only (`not _gpu_lock.ENABLED`):** Gate async `TorchPolicy._eager` (recycled pinned readback buffer + `torch.cuda.Event()`, synchronized in `finish()`) strictly on `not _gpu_lock.ENABLED` so `max_inflight=2` accelerates Native Linux `/dev/kfd` (`scripts/setup_native_linux_rocm.sh:5,17`) without risking WSL2 ROCDXG hangs.
- **Rationale & Sources:** **Historical context:** `SPIRE_GPU_LOCK=1` was introduced in commit `00d2395` (`py/spire/_gpu_lock.py`) specifically for WSL2 ROCDXG single-queue stability (`docs/local/analysis/2026-12-30-training-speedup-analysis.md:106-108`). Commit `7f1994a` (`docs/local/TRAINING_DIARY.md:104-114`) upgraded it to an actor-priority condition lock (recovering actor throughput during learner updates from `0 → 150–165 dec/s` and cutting max stall 40×), and `25d5c99` (`P1-B2`/`P1-B3`, `docs/IMPROVEMENTS_LOG_2027_01_02.md:17-18`) hardened CUDA startup and sync-exception cleanup. Releasing the lock without full-device drain violates the WSL2 single-queue invariant flagged in `docs/local/archive/bug_hunt.md:73-79` (**H-2**).
- **Verification & Test Plan:**
  - **Correctness Test:** Run `scripts/test-py.ps1 py/tests/test_sweep_phase1.py` plus an async-eager parity test asserting `torch.allclose(async_out, sync_out, atol=1e-5)` across variable batch sizes.
  - **Benchmark / Metric:** Measure live `decisions_per_s`, `infer_ms_p50`/`p99`, `stage_us.gpu`, and learner `wait_s` over 20 updates. **Pass:** actor maintains `>= 400 dec/s` during learner updates, `infer_ms_p99 < 150 ms`, and learner `wait_s < 1.0 s`.

#### [SPEED-04] `min_group=44, max_batch=44, envs_per_actor=44` destroys token-bucket grouping (4×–10× attention padding waste + straggler stalls)
- **ID & Title:** `[SPEED-04]` `min_group=44, max_batch=44, envs_per_actor=44` destroys token-bucket grouping (4×–10× attention padding waste + straggler stalls)
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — `1x44, wait=15ms` is the benchmark-winning WSL2 `SPIRE_GPU_LOCK=1` mode)*
- **Effort / Risk:** `MEDIUM` *(revised from `LOW` — smaller batches multiply full-device `torch.cuda.synchronize()` learner preemptions 2×–3× on WSL2)*
- **Location:** `py/configs/runs/coop_multichar_v3_moe8.json:630-633`, `py/spire/actor.py:1391-1406` (`group_ranges`), `py/spire/actor.py:1711-1715` (`Actor.run`), `py/spire/actor.py:2076` (`Actor._launch_rows`)
- **Issue:** Setting `min_group = max_batch = envs_per_actor = 44` forces `group_ranges` to merge all 44 bucket-sorted frames into a single batch (`batch_mean = 43.86–43.92`). In a mixed 1p/2p/3p/4p run, a single 4-seat combat or MAP frame in bucket `256–384` forces all 43 other frames (including 20–80 token solo/menu screens) to pad to `T=256–384`, multiplying quadratic `O(T^2)` self-attention FLOPs and KV memory by 4×–10×. Waiting for the 44th ready env also stalls 43 ready envs up to `max_wait_ms = 15.0` whenever any host hits a GC pause or `fork()` (`host_latency_ms_p99 = 23.6–27.3 ms`).
- **Recommendation:** Do **not** apply blindly on WSL2. First sweep `min_group` in `{16, 22, 32, 44}` during a live **concurrent actor + learner** run under `SPIRE_GPU_LOCK=1` to verify that reduced attention padding outweighs 2×–3× more lock-preemption syncs. Prioritize smaller groups (`max_batch=32, min_group=16, max_wait_ms=5.0`) on Native Linux (`SPIRE_GPU_LOCK=0`):
  ```json
  "max_batch": 32,
  "min_group": 16,
  "max_wait_ms": 5.0
  ```
- **Rationale & Sources:** **Historical context:** `py/scripts/run_phase2_watchdog.sh:5` documents `threads + 1x44 (batch=44, wait=15ms)` as the benchmark-winning WSL2 RX 7900 XT config (and `docs/IMPROVEMENTS_LOG_2026_12_26.md:117-119` confirmed `56` regressed sharply). Under `SPIRE_GPU_LOCK=1`, splitting one batch into 2–3 batches triggers 2–3× more full-device `torch.cuda.synchronize()` barriers, which can **regress** total WSL2 upd/hr unless measured concurrently.
- **Verification & Test Plan:**
  - **Correctness Test:** Existing `actor.py` `group_ranges` unit tests pass with `min_group=16, max_batch=32`.
  - **Benchmark / Metric:** Sweep `min_group` in `{8, 16, 22, 32, 44}` with `py/scripts/bench_actor_inference.py` and verify live `decisions_per_s` and mean padded token fraction. **Pass:** `>= 15%` higher actor `decisions_per_s` with zero increase in `acting_staleness_mean`.

#### [SPEED-05] `learner.fast=false` forced by `solo_anchor`/`aux_fight_win` assertions + eager cross-bucket padding + pageable `non_blocking=True` H2D copies
- **ID & Title:** `[SPEED-05]` `learner.fast=false` forced by `solo_anchor`/`aux_fight_win` assertions + eager cross-bucket padding + pageable `non_blocking=True` H2D copies
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — `fast=true` without graphs already regressed `+12.2%`, and `25d5c99` already ported eager C `collate_block`)*
- **Effort / Risk:** `MEDIUM`
- **Location:** `py/spire/learner.py:849-853` (`Learner.__init__`), `py/spire/learner.py:1074-1107` (`_forward`, `_micro_batches`), `py/spire/learner.py:1806-1953` (`_minibatch_fast`), `py/spire/learner.py:2295` (`_minibatch`), `py/spire/trainstep.py:484-605` (`MicroStepper._body`), `py/spire/model.py:428-515` (`prepare_batch_for_device`), `py/spire/solo_anchor.py:301`, `py/spire/actor.py:863`, `py/spire/actor.py:874`
- **Issue:** Three compounding learner/transfer inefficiencies exist on the active path:
  1. Every eager `prepare_batch_for_device(..., non_blocking=True)` caller (`learner.py:1078`, `solo_anchor.py:301`, `actor.py:863`) passes **pageable** CPU tensors (`pin_memory=False`), which silently falls back to synchronous H2D staging copies on ~14 tensors per micro-batch (`learner.py:2295`, `actor.py:874` also do synchronous pageable H2D copies).
  2. Eager `_micro_batches` (`learner.py:1096-1107`) merges consecutive samples across token-bucket boundaries into the larger bucket's `T`, wasting padding vs `trainstep.bucket_micros`.
  3. `solo_anchor.on` (`learner.py:849`) and `aux_fight_win > 0` (`learner.py:853`) hard-assert `fast=False`, and `_minibatch_fast` lacks both `yield_if_contended()` and `_Accum` NaN rollback.
- **Recommendation:**
  1. **Short-term (eager path):** Port `bucket_micros` (at natural exact shapes, **no** 25% `round_dim` over-padding) into eager `_micro_batches`, and stage collated micro-batch tensors into a single reusable pinned host arena before `to(device, non_blocking=True)`.
  2. **Medium-term (deferred until `[ARCH-04]`):** Add `aux_fight_win` (~5 LOC using existing `C_HP`/`C_HPM`), cached `AnchorCache` logits, `yield_if_contended()`, and `_Accum.snapshot()/restore()` rollback to `trainstep.py` / `_minibatch_fast`.
- **Rationale & Sources:** Asynchronous CUDA/HIP DMA transfers strictly require page-locked (`pin_memory=True`) host buffers; reusing a pre-allocated pinned arena avoids `.pin_memory()` allocator churn. **Historical context:** `docs/local/archive/perf_speedup_log.md:67-68` confirmed `#3` (`fast=true` with `cuda_graphs=false`) regressed `wall_s +12.2%` (`SPS -4.2%`) and was reverted, and `#8` (`pipeline_prepare=true`) regressed `+7.9%` and was skipped. Commit `25d5c99` (`docs/IMPROVEMENTS_LOG_2027_01_02.md:69`) already brought GIL-free native C `collate_block` at exact natural shapes to the eager learner.
- **Verification & Test Plan:**
  - **Correctness Test:** Extend `py/tests/test_learner_fast.py` to assert eager vs fast loss/grad parity (`atol=1e-5`) with `aux_fight_win=0.2` and `solo_anchor.on`.
  - **Benchmark / Metric:** Run `py/scripts/bench_perf_v3_moe8.py` comparing eager baseline vs pinned-staging/bucketed eager vs graph-safe fast path. **Pass:** `>= 15%` learner `samples_per_s` gain on eager pinned staging (`>= 40%` once graph-safe `fast=true` lands).

#### [SPEED-06] `transport="stdio"` spawns 88 host threads (93+ GIL threads), disables `spin_wait`, and artificially blocks Linux `PosixPipeMux`
- **ID & Title:** `[SPEED-06]` `transport="stdio"` spawns 88 host threads (93+ GIL threads), disables `spin_wait`, and artificially blocks Linux `PosixPipeMux`
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — `7f1994a` profiled pipe IPC at only `~6.4%` of actor step time)*
- **Effort / Risk:** `MEDIUM` *(revised from `LOW` — `PosixPipeMux` had prior FD/errno bugs and wake-pipe + `GymPool` interleaving needs soak testing)*
- **Location:** `py/configs/runs/coop_multichar_v3_moe8.json:657`, `py/spire/train_config.py:647` (`check_hard_case`), `py/spire/actor.py:1682` (`Actor.run`), `py/spire/actor.py:1757-1763` (`Actor._pump`), `py/spire/actor.py:3442-3484` (`_hc_init`), `py/spire/host.py:718-777`, `py/spire/pipes.py:507-595` (`PosixPipeMux`)
- **Issue:** Because `hard_case` asserts `transport == "stdio"`, all 44 hosts spawn 2 Python daemon threads each (`_pump_stdout` + `_pump_stderr` = 88 threads, plus `GymPool`, `weight-poll`, actor, learner, supervisor = **93+ threads** sharing one GIL at default 5 ms switch interval) and `reader_threads=True` disables `spin_wait` (`actor.py:1682`). Live telemetry measures `stage_us.recv = 208–254 us/dec` + `send = 92–296 us/dec` (**300–550 us/dec** pure Python I/O + GIL handoff). On Linux, `PosixPipeMux` (`pipes.py:507`) still binds plain stdin/stdout pipes completely transparently to `--search`/`fork()`; the only reason `actor.py:3484` rejected `self.mux is not None` is that `_pump()` returns early after `mux.poll()` without draining `self.q` (`GymPool` child frames).
- **Recommendation:** Update `Actor._pump()` (`actor.py:1757-1763`) to drain `self.q.get_nowait()` alongside `mux.poll()` (waking `PosixPipeMux` via an `eventfd`/wake-pipe when `GymPool` pushes), and relax `check_hard_case` / `_hc_init` on Linux (`sys.platform != "win32"`) to allow `"transport": "pipe"`.
- **Rationale & Sources:** Replacing 44 Python blocking-read threads with a single C `epoll` multiplexer (`pipemux.c`) eliminates 44 active GIL contenders and removes per-frame `queue.Queue` locking overhead. **Historical context:** `docs/local/TRAINING_DIARY.md:86` (`7f1994a`) measured pipe IPC at only `~6.4%` of actor step time (vs `~92%` GPU + `SPIRE_GPU_LOCK`), and `docs/local/archive/bug_hunt.md:95-101` (**H-5**) + `docs/IMPROVEMENTS_LOG_2027_01_02.md:34` (`25d5c99` **P2-B4**) document prior `PosixPipeMux` non-blocking/FD error-handling fixes, warranting soak testing before enabling in production.
- **Verification & Test Plan:**
  - **Correctness Test:** Run `test_posix_pipes.py` plus a new integration test running `transport="pipe"` with `hard_case.mode="midrun_fork"` verifying child fork frames and parent frames are both delivered cleanly.
  - **Benchmark / Metric:** Measure live `stage_us.recv + stage_us.send`. **Pass:** drops from `300–550 us/dec` to `< 60 us/dec` with `0` lost or bad frames.

#### [SPEED-07] Double 682 MiB milestone save (`1.36 GiB` over `/mnt/c` 9p), unyielded `Learner.save` lock stall, and same-device GPU→CPU→Pinned→GPU weight publish round-trip
- **ID & Title:** `[SPEED-07]` Double 682 MiB milestone save (`1.36 GiB` over `/mnt/c` 9p), unyielded `Learner.save` lock stall, and same-device GPU→CPU→Pinned→GPU weight publish round-trip
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — `238401a` raised `checkpoint_interval_s` to `600 s` and `25d5c99` already eliminated disk weight-publish I/O)*
- **Effort / Risk:** `LOW`
- **Location:** `py/spire/train.py:746-753` (`_learner_loop` `save`), `py/spire/learner.py:405-413` (`MemoryWeightChannel.publish`), `py/spire/learner.py:1369-1445`, `py/spire/learner.py:2848-2865` (`state_cpu`, `save`), `py/spire/learner.py:3304`, `py/spire/actor.py:701-739` (`TorchPolicy._poll_once`, `refresh`), `py/spire/model.py:1700-1750` (`state_to_cpu`, `PinnedState`)
- **Issue:**
  1. On every 250-update milestone, `train.py:748` and `train.py:751` call `learner.save()` **twice**, cloning ~700 MiB from GPU under `gpu_guard()` twice with **zero `yield_if_contended()` calls**, and writing **1.36 GiB** synchronously over WSL2's `/mnt/c` 9p filesystem.
  2. On every update in single-GPU `threads` mode, `Learner.publish()` calls `state_to_cpu` (~175 MiB D2H), `TorchPolicy._poll_once` (`actor.py:703-704`) holds `gpu_guard(sync_cuda=False)` while allocating a brand-new 175 MiB `PinnedState` and running CPU `memcpy`, and `refresh()` (`actor.py:731`) holds `gpu_guard(high_priority=True, sync_cuda=True)` to copy it back CPU→GPU + full `cuda.synchronize()`.
  3. End-of-update metrics issue 5–6 separate tiny D2H syncs (`learner.py:1369, 1376, 1381, 1442, 1445, 3304`) under `gpu_guard()`.
- **Recommendation:**
  1. Replace the second `learner.save()` at `train.py:751` with `os.link(ckpt, milestone_path)` (falling back to `shutil.copy2` on EXDEV) or reuse the already-cloned `st` dict; offload `torch.save` + `os.replace` to a single background writer thread; yield between `model`/`ema`/`optimizer` flat-buffer copies in `state_cpu()`.
  2. In same-device `threads` mode, publish via a direct device-to-device copy into one pre-allocated device shadow buffer under **`gpu_guard(sync_cuda=True)`** (required while `SPIRE_GPU_LOCK=1` so actor `self.stream` cannot race the learner's copy).
  3. Concatenate `_anchor_acc`, `_fw_acc`, `_rules_acc`, `calc_gate`, and `ahead_gate` into the single `_Accum.result()` `torch.cat(...).cpu()` call.
- **Rationale & Sources:** **Historical context:** `238401a` (`docs/local/archive/perf_speedup_log.md:99-101`) already raised `checkpoint_interval_s` `180 → 600 s`, and `25d5c99` (**P1-B2**, `docs/IMPROVEMENTS_LOG_2027_01_02.md:17,67`) deliberately placed `state_cpu()` inside `gpu_guard()`, moved slow disk I/O outside, and added `MemoryWeightChannel` to eliminate ~350 MiB/update disk publish I/O. The remaining wins are deduplicating the double milestone save, removing redundant 175 MiB pinned allocations, and keeping `sync_cuda=True` on any same-device D2D copy under `SPIRE_GPU_LOCK=1`.
- **Verification & Test Plan:**
  - **Correctness Test:** Checkpoint round-trip test verifying `latest.pt` and `u*.pt` load identical `model`, `ema`, and `optimizer` tensors; same-device weight publish parity test.
  - **Benchmark / Metric:** Measure checkpoint save stall on actor loop and `weight_load_ms_total`. **Pass:** actor stall `< 0.5 s` on milestone saves and `weight_load_ms_total < 5 ms` per update.

#### [SPEED-08] Uncapped 44–63 `.NET 9` processes, broken ROCm `cuda_blocking_sync` no-op, per-instance `SPIRE_COMPILE_MECHS=1` regression (`25d5c99` `P2-B1`), and `trim_process_memory` missing `empty_cache()`
- **ID & Title:** `[SPEED-08]` Uncapped 44–63 `.NET 9` processes, broken ROCm `cuda_blocking_sync` no-op, per-instance `SPIRE_COMPILE_MECHS=1` regression (`25d5c99` `P2-B1`), and `trim_process_memory` missing `empty_cache()`
- **Severity / Impact:** `CRITICAL` *(upgraded from `HIGH` — smoking-gun 2.6×–3× watchdog recycle-rate jump + exit-134 ROCm fault immediately after `25d5c99` `P2-B1`)*
- **Effort / Risk:** `LOW-MEDIUM`
- **Location:** `py/configs/hosts/linux_wsl_search.toml:1-15`, `py/spire/sysutil.py:146-163` (`cuda_blocking_sync`), `py/spire/sysutil.py:242-251` (`trim_process_memory`), `py/spire/train.py:384`, `py/spire/train.py:609`, `py/spire/train.py:615-618`, `py/scripts/run_phase2_watchdog.sh:150-157`, `py/spire/model.py:346-419` (`_get_compiled_mech_fn`), `py/spire/model.py:641`, `py/spire/solo_anchor.py:210`, `py/spire/solo_anchor.py:274`
- **Issue:** Four runtime stability/memory amplifiers compound on WSL2 ROCm — with a **direct historical smoking gun** on #3:
  1. `linux_wsl_search.toml` sets `DOTNET_GCConserveMemory=9` and `DOTNET_TieredCompilation=0` across 44 root + ~8 parked COW + ~11 active fork `.NET 9` processes with **no `DOTNET_GCHeapHardLimit`**, allowing monotonic managed-heap growth and bursty 180 s `RESET` timeouts (52 timeouts in `errors.jsonl`).
  2. `cuda_blocking_sync()` unconditionally returns `False` on ROCm (`torch.version.cuda is None`, per `25d5c99` `P1-B10`) AND is skipped in `threads` topology (`train.py:618`), so HIP sync spins CPU cores competing with 44 hosts despite `blocking_sync=true` in config.
  3. `run_phase2_watchdog.sh:150` silently defaults `SPIRE_COMPILE_MECHS=1`. Under `7f1994a` (global `_COMPILED_MECH_CACHE`), `runs/phase2_watchdog_20270102_000440.log` suffered **4 RAM recycles in 8.3 hrs (every 107–133 min, 0 crashes)**. Immediately after `25d5c99` (`P2-B1`, `docs/IMPROVEMENTS_LOG_2027_01_02.md:31`) replaced that global cache with per-instance `self._compiled_mech_fns` keyed on `(str(dev), out_dtype, has_map)` — compiling **separate Dynamo/Triton graphs for all 7 `SpireNet` instances (student, actor, 5 teachers) × 2 `has_map` states** — `runs/phase2_watchdog_20270102_083227.log` exploded to **12 RAM recycles in 9.1 hrs (every 34–53 min, 2.6×–3× worse!) + exit-134 `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`** (`runs/phase2_resume_20270102_130740_a1.log`)!
  4. `trim_process_memory()` never calls `torch.cuda.empty_cache()`, `GcPolicy` is disabled in `threads` (`train.py:384, 609`), and `SoloAnchorBank` keeps all 5 teachers FP32 in VRAM while caching BF16 autocast copies of all 5 simultaneously (`solo_anchor.py:274`).
- **Recommendation:**
  1. **Immediate:** Disable `_compile_mechs` on frozen `SoloAnchorBank` teachers AND either key a shared stateless compiled extractor on the exact mech config fingerprint (fixing `P2-B1`'s collision/leak cleanly without 7×–14× graph duplication) or fall back to `SPIRE_COMPILE_MECHS=0` as `docs/local/TRAINING_DIARY.md:136` explicitly recommends.
  2. Call `torch.cuda.empty_cache()` under `gpu_guard()` inside `trim_process_memory()`, enable `gc_policy()` in `threads`, and store frozen `SoloAnchorBank` teachers directly in BF16 (or scope `autocast(cache_enabled=False)` per teacher).
  3. Gate `DOTNET_GCHeapHardLimit` on Open Question #4's live RSS probe (preserving `57cfea6`'s intentional `TieredCompilation=0`, `WriteXorExecute=0`, and `GCgen0size=0x400000` fork flags in `linux_wsl_search.toml:9-15`) and stagger concurrent host `RESET`s (max 4–8 in flight).
  4. Gate a `torch.version.hip is not None` `hipSetDeviceFlags(0x04)` (`hipDeviceScheduleBlockingSync`) branch in `sysutil.py:146` on Open Question #5's WSL2 ROCDXG probe.
- **Rationale & Sources:** .NET GC runtime configuration (`https://learn.microsoft.com/en-us/dotnet/core/runtime-config/garbage-collector`); AMD ROCm HIP Runtime API (`https://rocm.docs.amd.com/`). **Historical context:** Directly reconciles `7f1994a` (`docs/local/TRAINING_DIARY.md:99-103,136`, which warned to fall back to `SPIRE_COMPILE_MECHS=0` if RAM recycles spiked), `25d5c99` `P2-B1` & `P1-B10` (`docs/IMPROVEMENTS_LOG_2027_01_02.md:25,31`), and `57cfea6` (`linux_wsl_search.toml`).
- **Verification & Test Plan:**
  - **Correctness Test:** Update `test_cuda_blocking_sync_rocm_no_assert` to verify `hipSetDeviceFlags` call behavior on ROCm; verify `anchor_kl` matches within `atol=1e-3` with BF16 teachers.
  - **Benchmark / Metric:** 4-hour soak with `MemAvailable` logged every 60 s and host `RESET` timeout count. **Pass:** `0` exit-134 faults, `0` `HostTimeout` bursts, `~400 MiB` lower VRAM footprint, stable `MemAvailable > 4 GiB`.

#### [SPEED-09] `_Env.observe_seats` forces full 16-table `Frame.tables` materialization on every OBS frame and breaks `frame_facts` fast byte-unpack
- **ID & Title:** `[SPEED-09]` `_Env.observe_seats` forces full 16-table `Frame.tables` materialization on every OBS frame and breaks `frame_facts` fast byte-unpack
- **Severity / Impact:** `MEDIUM`
- **Effort / Risk:** `LOW`
- **Location:** `py/spire/actor.py:1169-1188` (`_Env.observe_seats`), `py/spire/actor.py:1872-1873` (`Actor._handle`), `py/spire/proto.py:261-270` (`Frame.tables`, `Frame.table`), `py/spire/rewards.py:174-182` (`frame_facts`)
- **Issue:** `Frame` keeps `_words` and `_tables` lazy so the actor hot path never allocates NumPy table views (`proto.py:177-182`). However, `Actor._handle` calls `env.observe_seats(f)` on every OBS frame, which calls `frame.table(Table.SEATS)` — forcing `Frame.tables` to build `self._words` and **all 16 reshaped NumPy arrays**. That also makes `frame._tables is None` permanently `False` inside `frame_facts()` (`rewards.py:174-182`), silently disabling its `struct.Struct` fast byte-unpack path on every decision.
- **Recommendation:** Unpack `SEATS` straight from `frame.payload` using `struct.Struct` at `frame.offsets[Table.SEATS] * 4` inside `_Env.observe_seats` (mirroring `rewards.py:174-182`), and update `Frame.table(t)` to lazily slice only table `t` instead of all 16.
- **Rationale & Sources:** Eliminates 17+ NumPy object allocations per decision inside the GIL-held actor hot loop; consistent with `25d5c99`'s zero-copy `ObsFrame.Parse` optimization in C# (`docs/IMPROVEMENTS_LOG_2027_01_02.md:78`).
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test asserting `frame._tables is None` after calling `env.observe_seats(f)` and `frame_facts(f)`, with outputs exactly equal to `frame.table(Table.SEATS)` extraction.
  - **Benchmark / Metric:** Measure `stage_us.recv + stage_us.facts` in `metrics.jsonl` (or `py/scripts/bench_parse.py`). **Pass:** `>= 10–20 us/dec` reduction in actor CPU parse/facts overhead.

#### [SPEED-10] `spire_native.c` holds GIL in 4/5 C hot loops, double-runs `frame_dir`+`frame_v5` AHEAD BFS, `O(N_vars * N_actions)` VARS scan, and pure-Python `_gae_stitched`
- **ID & Title:** `[SPEED-10]` `spire_native.c` holds GIL in 4/5 C hot loops, double-runs `frame_dir`+`frame_v5` AHEAD BFS, `O(N_vars * N_actions)` VARS scan, and pure-Python `_gae_stitched`
- **Severity / Impact:** `LOW` *(revised from `MEDIUM` — `time_prep` and `py_collate` are only ~0.3–1% of learner wall time)*
- **Effort / Risk:** `LOW`
- **Location:** `py/native/spire_native.c:375-402` (`encode_plan`), `py/native/spire_native.c:483-540` (`encode_fill`), `py/native/spire_native.c:775-797` (`vkey` VARS loop), `py/native/spire_native.c:843-848` (`collate_fill`), `py/native/spire_native.c:1033` (`collate_idx` `Py_BEGIN_ALLOW_THREADS`), `py/native/spire_native.c:1138-1142` (`concat_into`), `py/spire/tokenize.py:1521-1545` (`Tokenizer.encode_batch`), `py/spire/rollout.py:905-976` (`_gae_stitched`)
- **Issue:** Only `collate_idx` (`spire_native.c:1033`) releases the GIL; `encode_plan`, `encode_fill`, `collate_fill`, and `concat_into` all hold the GIL across actor, learner, and 88 host threads. Additionally: (1) `tokenize.py:1542` copies all 44 raw frames (1–2.5 MB) via `b"".join(parts)` on every batch; (2) `encode_plan` runs `frame_dir` + `frame_v5` (AHEAD BFS) and discards `ah[]`, then `encode_fill` immediately runs both a second time; (3) `encode_fill:777-792` executes an `O(N_vars * N_actions)` nested scan per per-target var; (4) `_gae_stitched` runs a scalar Python loop over all 24,576 steps holding the GIL for `time_prep = 0.25–0.37 s/update`.
- **Recommendation:** Wrap the pure-C loops of `encode_plan`, `encode_fill`, `collate_fill`, and `concat_into` in `Py_BEGIN_ALLOW_THREADS` / `Py_END_ALLOW_THREADS` (returning an error code int before raising Python exceptions, matching `collate_idx`); cache `o[]`/`n[]`/`ah[]` from `encode_plan` into a small buffer passed to `encode_fill`; pre-index actions by `(src_table, src_row, tgt)` for `O(N_actions + N_vars)`; port `_gae_stitched` to `spire_native.c` (GIL-free).
- **Rationale & Sources:** CPython C-API Thread State & GIL release guidelines (`https://docs.python.org/3/c-api/init.html`). **Historical context:** `docs/local/analysis/2026-12-30-training-speedup-analysis.md:16`, `docs/local/archive/perf_speedup_log.md:68` (`0.0179 s`), and `docs/local/TRAINING_DIARY.md:90` (`py_collate ~1%`) confirmed CPU prep/collation is **not** a bottleneck relative to GPU compute.
- **Verification & Test Plan:**
  - **Correctness Test:** Run `test_tokenize.py` and `test_rollout.py` asserting bit-exact parity (`np.array_equal`) for encoded tensors and `_gae_stitched` advantages/returns.
  - **Benchmark / Metric:** Measure `stage_us.encode` and learner `time_prep`. **Pass:** `stage_us.encode` reduced `>= 35%`, `time_prep` drops from `0.25–0.37 s` to `< 0.02 s`.

#### [SPEED-11] C# `FrameWriter.Build` hashes all 27 tables byte-by-byte with unused FNV-1a + `O(N^2)` insertion sorts + `StreamTransport` full-frame copy
- **ID & Title:** `[SPEED-11]` C# `FrameWriter.Build` hashes all 27 tables byte-by-byte with unused FNV-1a + `O(N^2)` insertion sorts + `StreamTransport` full-frame copy
- **Severity / Impact:** `LOW` *(revised from `MEDIUM` — `SpireHost` wait is only `~1.6%` of actor step time)*
- **Effort / Risk:** `LOW`
- **Location:** `host/SpireHost.Obs/Encoding/FrameWriter.cs:799-950`, `host/SpireHost.Obs/Encoding/FrameWriter.cs:1023-1216` (`Fnv1a`), `host/SpireHost.Obs/Protocol/Transport.cs:112-130` (`StreamTransport.Write`), `host/SpireHost.Search/SocketTransport.cs:81-101`, `py/configs/runs/coop_multichar_v3_moe8.json:640` (`reset_flags=15131`), `py/spire/host.py:553` (`verify_hashes=False`)
- **Issue:** `ResetFlag.ELIDE_UNCHANGED` (bit 5 = `32`) is OFF in `reset_flags=15131` and Python sets `verify_hashes=False`, yet `FrameWriter.Build` unconditionally computes byte-by-byte `Fnv1a` over all 27 tables (20–60 KB/frame) producing hashes nothing reads. It also runs 4 `O(N^2)` insertion sorts (`_structRefOrder`, `_pubCardMetaOrder`, `_pubCardRowExtraOrder`, `_pubParentMenuOrder`) per frame, and `StreamTransport.Write` / `SocketTransport.Write` copy the entire 20–60 KB payload a second time just to prepend the 4-byte length prefix. `host-logs/a0-h00.stderr.log` confirms the encoder averages **648–810 us/frame**.
- **Recommendation:** Skip `Fnv1a` when `ELIDE_UNCHANGED` is off and `--verify-hashes` is unset; switch to `Span.Sort` when count `> 16`; reserve a 4-byte length prefix at `FrameWriter._out[0..4]` so transports write directly with zero copy.
- **Rationale & Sources:** Eliminating unused hashing and redundant full-frame copies cuts CPU load across all 44 concurrent `SpireHost` processes on WSL2. **Historical context:** `docs/local/analysis/2026-12-30-training-speedup-analysis.md:15` and `docs/local/TRAINING_DIARY.md:86` measured `SpireHost` wait at only `~1.6%` (not a bottleneck). Note `25d5c99` (`P2-B3`, `docs/IMPROVEMENTS_LOG_2027_01_02.md:33`): skip `Fnv1a` strictly when `!elideUnchanged && !verifyHashes` so `table_bytes()` hashing remains valid when elision is enabled.
- **Verification & Test Plan:**
  - **Correctness Test:** Run `SpireHost obs --selftest` (`SPIREHOST_EXACT_CHECK=1`) and `scripts/test-mod.ps1` (`55/55` parity tests).
  - **Benchmark / Metric:** Measure host encoder `us/frame` in `host-logs/a0-h00.stderr.log` and `host_latency_ms_p50`. **Pass:** `>= 20%` encoder CPU time reduction (e.g. `< 550 us/frame`).

### 2.2 Training Quality & Effectiveness

#### [QUAL-01] Action-dependent `confident_keep=0.2` (`confident_unbiased_mode="off"`, `confident_policy_only=false`) injects 5× blunder overweighting, downward value bias, and 78% `REWARD` bootstrap starvation
- **ID & Title:** `[QUAL-01]` Action-dependent `confident_keep=0.2` (`confident_unbiased_mode="off"`, `confident_policy_only=false`) injects 5× blunder overweighting, downward value bias, and 78% `REWARD` bootstrap starvation
- **Severity / Impact:** `CRITICAL`
- **Effort / Risk:** `LOW`
- **Location:** `py/configs/runs/coop_multichar_v3_moe8.json:685-696`, `py/spire/train_config.py:189-190`, `py/spire/learner.py:1237-1248` (`update_prepared`), `py/spire/learner.py:1480-1511` (`_kept_rows`), `py/spire/learner.py:1767-1772` (`_columns`), `py/spire/learner.py:2201-2209` (`_tensors`)
- **Issue:** In the active config, `confident_keep=0.2` and `confident_tau=0.9` run with **`confident_unbiased_mode="off"`** and **`confident_policy_only=False`**. `_kept_rows` (`learner.py:1501`) filters on `np.exp(rb.logp) >= 0.9` — the probability of the **sampled action `a_t`**, not the state-level max probability `max_a pi_beh(a|s)`. Four compounding distortions result:
  1. **5× blunder overweighting:** At any non-exempt state (`COMBAT`, `CARD_SELECT`, `REWARD`, `TREASURE`, `CRYSTAL`) where the optimal action `a*` has `p* >= 0.9` and a blunder `a_bad` has `1 - p* < 0.9`, `a*` is kept 20% of the time while `a_bad` is kept 100% of the time.
  2. **Broken baseline invariance:** For a 2-action state `(a*, a_bad)` with `p* >= 0.9`, any baseline error $b(s) = V_\pi(s) - V(s)$ yields biased expected policy gradient $-(1 - k) p^*(1 - p^*) b(s) = -0.8\,p^*(1 - p^*)\,b(s) \neq 0$.
  3. **Self-reinforcing downward value bias:** Because value/aux losses train on the same unfiltered-by-IPW subset where blunders are 5× overrepresented, $V(s)$ is biased downward ($b(s) > 0$), feeding Distortion #2 and pushing probability *away* from confident optimal combat actions (`combat_nonargmax = 37.2%`, `COMBAT entropy = 1.355`).
  4. **Pre-filter `adv_norm` shift & 78% `REWARD` bootstrap starvation:** `adv_norm` runs over all `n` rows before dropping `5,160 / 24,698` (`20.9%`) confident rows (shifting kept mean advantage negative). Worse, `REWARD` (`conf_share = 97.6%`, NOT in `confident_exempt_kinds=[1,5,6,7,8]`) loses **78.1%** of its value updates despite being the exact bootstrap bridge of `macro_micro` combat GAE (`REWARD` EV `0.626` vs `COMBAT` `0.926`).
  Crucially, `confident_unbiased_mode="state_only"` and `confident_policy_only=True` are **already implemented** in `learner.py:1480-1511`!
- **Recommendation:** Stage in two steps in `py/configs/runs/coop_multichar_v3_moe8.json` (and normalize `adv` over `kept_rows & pol` when `confident_keep < 1.0`):
  1. **Immediate (0% wall-time cost, matches `S48-defect`):**
     ```json
     "confident_unbiased_mode": "state_only",
     "confident_exempt_kinds": [1, 4, 5, 6, 7, 8]
     ```
  2. **Follow-up A/B (separate, ~+20–26% learner compute since all rows stay in forward/backward for value/aux):**
     ```json
     "confident_policy_only": true
     ```
  **Warning:** Do **not** run `docs/local/archive/perf_speedup_log.md:142-151` (`#6` tightening `confident_keep=0.1`) while `confident_unbiased_mode == "off"` — that would double blunder overweighting from `5×` to `10×`.
- **Rationale & Sources:** Standard PPO/REINFORCE baseline invariance requires sample inclusion probabilities to be independent of the sampled action $a_t$ (Schulman et al., 2017 `https://arxiv.org/abs/1707.06347`; Huang et al., 2022 `https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/`). **Historical precedent:** Commit `70ba588` introduced `confident_unbiased_mode`, and the strongest solo teacher (`py/configs/runs/S48-defect-19m-kick-v01140.json:331`, 100% A10 WR) already runs `"confident_unbiased_mode": "state_only"`.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test on a 2-action bandit with $p^* = 0.95$ verifying zero expected policy-gradient bias and unbiased $V(s)$ under `state_only` + `confident_policy_only=True`, contrasting with non-zero bias under `"off"`.
  - **Benchmark / Metric:** Track over 250–500 updates. **Pass:** `REWARD` EV rises (`0.626 -> >= 0.72`), `combat_nonargmax` drops (`37.2% -> < 30%`), and greedy A10 `1p`/`2p` WR improves without KL spike.

#### [QUAL-02] `coop_curriculum.py` never rebalances any of the 35 co-op lineups across restarts, wastes 36.8% of decisions on 52–71% WR 3p/4p, and prematurely locked all 15 2p lineups at 100% A10
- **ID & Title:** `[QUAL-02]` `coop_curriculum.py` never rebalances any of the 35 co-op lineups across restarts, wastes 36.8% of decisions on 52–71% WR 3p/4p, and prematurely locked all 15 2p lineups at 100% A10
- **Severity / Impact:** `HIGH` *(revised from `CRITICAL` — `2p|A5` was already 72–79% WR, so locking 2p at 100% A10 was largely intentional)*
- **Effort / Risk:** `LOW-MEDIUM` *(revised from `LOW` — must preserve `c7433c2` baseline anchoring and minimum per-lineup floors after the Dec 30 collapse)*
- **Location:** `py/scripts/coop_curriculum.py:45-68`, `py/scripts/coop_curriculum.py:127-275` (`compute_rebalanced_sampling`), `py/spire/train.py:1033`, `py/spire/metrics.py:362-406` (`OutcomeTracker`)
- **Issue:** `OutcomeTracker` is purely in-memory and resets on every watchdog restart (`starts=62`, ~1,050 normal games per start). Consequently, every single one of the 35 co-op lineups stays below `min_games=30` (`curriculum.log` `v4298`: 2p `n=3..21`, 3p `n=4..11`, 4p `n=0..9`, all `src=low`), leaving all 35 co-op lineups frozen at base weights while 3p (`52.4%` WR, `2,351` dec/ep) and 4p (`71.1%` WR, `3,180` dec/ep) consume **36.8% of all decisions**, starving 1p (`23.6%` WR) and 2p (`26.5%` WR). Even when `--rebalance-seat-groups` is passed, `coop_curriculum.py:179-182` computes `group_wr` only over lineups where `wr is not None` (`n >= 30`), so `group_wr` remains `None` for 2p/3p/4p! Meanwhile, the pooled 2p A10 ramp threshold `a10_wr >= 0.30` (`coop_curriculum.py:268`) irreversibly locked all 15 2p lineups (including ~20% WR Silent/Defect pairs) at 100% A10.
- **Recommendation:**
  1. Read rolling normal-episode outcomes (e.g., last 4,000 normal episodes) directly from the tail of `episodes.jsonl` so curriculum state survives restarts.
  2. Fix `coop_curriculum.py:179-182` to pool **all** episodes in each seat group regardless of per-lineup `min_games`.
  3. Enable `--rebalance-seat-groups` weighted by **decision share** (not episode count) so 3p/4p drop from `36.8%` to `~15–20%` decision share.
  4. **Strictly preserve** `c7433c2`'s immutable `config.json` baseline anchoring and enforce a minimum per-lineup floor (`min_mult >= 0.5`) so solo experts and their `solo_only` anchors can never be starved again.
  5. Keep `2p` at 100% A10 by default (per `EVAL_LEAKS_V1609.md:118`), optionally allowing individual weak 2p pairs (`a10_wr < 0.15`) to backfill A5; use Empirical Bayes character-marginal shrinkage for co-op pairs with `n < 30`.
- **Rationale & Sources:** Prioritized Level Replay (Jiang et al., ICML 2021 `https://arxiv.org/abs/2010.03934`). **Historical context:** `docs/EVAL_LEAKS_V1609.md:118` confirmed `2p|A5` was already `72–79%` WR (justifying the A10 ramp). However, the Dec 30 compounding bug in `coop_curriculum.py` (`docs/local/analysis/2026-12-31-greedy-wr-regression-and-rollback.md:19,26`) collapsed solo `IRONCLAD` (`7.2%→1.26%`), `DEFECT` (`9.6%→2.18%`), and `REGENT` (`9.6%→3.53%`), forcing `c7433c2` baseline anchoring (`docs/local/TRAINING_DIARY.md:45-53`). Commit `25d5c99` (`P1-B8`, `docs/IMPROVEMENTS_LOG_2027_01_02.md:23`) further fixed ascension weight normalization deadlock.
- **Verification & Test Plan:**
  - **Correctness Test:** Extend `py/tests/test_coop_curriculum.py` with a synthetic 2p/3p/4p state where every lineup has `n=10 < min_games=30`, asserting `group_wr` is populated and decision-share rebalancing shifts weight toward 1p/2p.
  - **Benchmark / Metric:** Over 1,000 updates, verify `sampling.json` dynamically shifts `>= 15%` decision share from 3p/4p to lagging 2p and solo `NECROBINDER`/`REGENT`/`SILENT`, lifting 2p greedy A10 WR (`37.5% -> >= 50%`) and solo `NECROBINDER`/`REGENT` WR (`25–31% -> >= 45%`).

#### [QUAL-03] `hard_case` `midrun_fork` causes 13,947 `fork_failures`, starves co-op replays 1.9×–2.9×, evicts 45.7% of snapshots early, and pins forks at floor 27.2 instead of Act 3 double-boss
- **ID & Title:** `[QUAL-03]` `hard_case` `midrun_fork` causes 13,947 `fork_failures`, starves co-op replays 1.9×–2.9×, evicts 45.7% of snapshots early, and pins forks at floor 27.2 instead of Act 3 double-boss
- **Severity / Impact:** `CRITICAL`
- **Effort / Risk:** `LOW-MEDIUM` *(revised from `LOW` — raising bank size on WSL2 increases `.NET` COW process RAM pressure)*
- **Location:** `host/SpireHost.Search/SearchExtension.cs:239-336` (`CanForkAt`, `HasUnopenedCardRewardOnStack`), `py/spire/actor.py:3576-3600`, `py/spire/actor.py:3664-3728` (`_hc_maybe_capture`, `_hc_cancel_capture`), `py/spire/hard_case.py:330-342` (`is_midrun_fork_candidate`), `py/spire/hard_case.py:744-890` (`ForkSnapshotBank`), `py/configs/runs/coop_multichar_v3_moe8.json:718-735`
- **Issue:** Forensic analysis of `train_state.json` (`fork_failures=13,947`, root `host.errors=13,949`, `normal error=0`) and all `90,824` episodes in `episodes.jsonl` exposes four compounding bugs:
  1. **Co-op sibling refusal:** With `fork_on_card_reward=true`, when Seat 0 opens `CARD_REWARD`, sibling seats' `CardReward` objects are still unopened on `states[s].rewardsStack`. `HasUnopenedCardRewardOnStack` (`SearchExtension.cs:266-328`) scans **all seats** and returns `ErrForkRefused=4` (`card_reward_unopened_sibling`) **100% of the time**.
  2. **Missing rollback locks out co-op seats:** `actor.py:3664-3665` eagerly increments `env.hc_snaps_attempted` and sets `env.hc_last_snap_floor = floor` *before* host acceptance, and `_hc_cancel_capture` (`actor.py:3712-3724`) never rolls them back. This locks out the last seat on floor `F` (when `CanForkAt` would succeed!) and exhausts `max_snapshots_per_ep=2` within 2 floors. Measured replay bias: 1p gets **75.7%** of `hard_fork` replays (vs 50.9% of `>= F24` losses), while 2p gets **17.9%** (1.9× starved), 3p **4.5%** (2.2× starved), and 4p **2.0%** (2.9× starved).
  3. **Severe bank churn:** `fork_bank_size=4` causes **45.7% capacity eviction** (`3,197 / 6,994` committed; `>= 1,224` evicted with 0 replays); `max_pending_forks=4` drops late-floor candidates immediately.
  4. **Floor pinning at 27.2:** With `fork_floor_min=24`, `fork_min_floor_gap=1`, and `max_snapshots_per_ep=2`, both snapshots fire at floors 24–28 (`hard_fork_floor_mean = 27.2`), never covering the Act 3 double-boss floors (`45–46`) where 74% of co-op losses occur.
- **Recommendation:**
  1. **Strictly preserve** C# `HasUnopenedCardRewardOnStack` in `host/SpireHost.Search/SearchExtension.cs` (fair-play / no-leak guard from commit `36cf473`).
  2. Roll back `env.hc_snaps_attempted` and `env.hc_last_snap_floor` inside `_hc_cancel_capture` on `ErrForkRefused` (recording refused `(floor, acting_seat)` so the same refused state isn't retried).
  3. Switch to `"fork_on_card_reward": false` (restricting to `Kind.MAP`/`REST`/`SHOP`, which are 100% co-op fork-safe) and set `"fork_min_floor_gap": 6`.
  4. **WSL2 RAM-capped sizing (stage AFTER `[SPEED-01]`/`[SPEED-02]`/`[SPEED-08]`):** Raise `"fork_bank_size"` only to `8–10` and `"max_pending_forks"` to `6–8` on WSL2 (not `24/16`, reserving larger banks for Native Linux).
- **Rationale & Sources:** Prioritized Level Replay (Jiang et al., ICML 2021 `https://arxiv.org/abs/2010.03934`). **Historical context:** Commit `36cf473` (`host/SpireHost.Search/SearchExtension.cs:182-186,251-276`, `MacroLeakTests.cs`) added `HasUnopenedCardRewardOnStack` as an intentional **fair-play / no-leak guard** — do **not** weaken it in C#. This finding directly explains why `docs/local/TRAINING_DIARY.md:36,44` (Jan 1 `c7433c2`) observed 72% 1p skew and floor-23.0 pinning even after raising `fork_floor_min: 6 → 24`. Commit `57cfea6` (`docs/local/archive/perf_speedup_log.md:173`) chose small `fork_bank_size=4, max_pending_forks=4` specifically to bound `.NET` COW process RAM on WSL2.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test in `test_hard_case.py` simulating `ErrForkRefused` on Seat 0 followed by successful capture on Seat 1 on the same floor.
  - **Benchmark / Metric:** Track over 200 updates. **Pass:** `fork_failures` drops `> 95%`, `hard_fork` seat distribution matches `>= F24` loss distribution within `±5 pp`, `evicted_capacity < 10%`, and `hard_fork_floor_mean` moves into `36–44`.

#### [QUAL-04] Staleness-induced KL brake (`kl_lr_target=0.004`) + disabled `decoupled_clip_anchor` throttles AdamW before minibatch 0
- **ID & Title:** `[QUAL-04]` Staleness-induced KL brake (`kl_lr_target=0.004`) + disabled `decoupled_clip_anchor` throttles AdamW before minibatch 0
- **Severity / Impact:** `LOW` *(revised from `HIGH` — Dec 31 rollback proved `kl_lr_target=0.004` is essential for stability on `v3-moe8`)*
- **Effort / Risk:** `HIGH` *(revised from `MEDIUM` — loosening the KL brake caused a `-12.5 pp` greedy WR collapse)*
- **Location:** `py/spire/learner.py:1947-1968` (`_minibatch_lr`), `py/spire/learner.py:2157-2197` (`_recompute`), `py/spire/learner.py:2320-2333`, `py/spire/learner.py:2427` (`_minibatch`), `py/spire/temperature.py:57-72` (`check_temperature`), `py/configs/runs/coop_multichar_v3_moe8.json:164`, `py/configs/runs/coop_multichar_v3_moe8.json:175`, `py/configs/runs/coop_multichar_v3_moe8.json:198`
- **Issue:** Across `v4060..v4307` (`staleness_mean = 1.96`, `lag_s p50 = 132.7 s`), **before minibatch 0 executes a single gradient step**, rollout staleness alone drives `first_minibatch_kl` to mean **`0.00378`** (max **`0.00723`**) and `clipfrac_epoch0` to **`4.66%`** (vs overall `clipfrac = 5.15%`, meaning 2 full epochs of 10 AdamW steps add only **`+0.00075` KL**!). Because `_minibatch_lr` (`learner.py:1947-1968`) compares total `KL(q_beh || q_theta)` (Schulman k3 estimator) against `kl_lr_target=0.004` and latches `acc.lr_scale_min` downward monotonically, it throttles `lr` to `kl_lr_scale_mean = 0.831` (`min = 0.453`) solely due to actor-learner lag rather than update step size. `decoupled_clip_anchor=true` is currently forbidden with `combat_temperature=0.85` at `temperature.py:72` only because `_recompute` omits `beh_temp`.
- **Recommendation:** **Do NOT raise `kl_lr_target` above `0.004` on `coop-multichar-v3-moe8`** (removed prior `0.008–0.010` suggestion). Keep `kl_lr_target=0.004` intact and reduce `staleness_mean=1.96` organically via throughput improvements (`[SPEED-08]`, Native Linux). Only as a deferred opt-in experiment: pass stored `beh_temp` into `tempered_log_probs` inside `Learner._recompute` (`learner.py:2157-2197`) and enable `decoupled_clip_anchor=true` **paired with a lowered base `lr` (`~1.2e-5`)** to preserve the effective step size that `kl_lr_scale_mean ~0.75–0.85` currently enforces.
- **Rationale & Sources:** Schulman's k3 KL approximation (`http://joschu.net/blog/kl-approx.html`), IMPALA off-policy correction (Espeholt et al., ICML 2018 `https://arxiv.org/abs/1802.01561`), and DAPO decoupled clipping (Yu et al., 2025 `https://arxiv.org/abs/2503.14476`). **Historical evidence against loosening:** Commits `9118b79`/`ee32b9d` (`kl_lr_target` `0.004→0.006→0.008` + `lr 1.5e-5→2.0e-5`) caused a **`-12.5 pp` greedy A10 WR collapse** (`64.8%→52.3%`, `EV 0.833→0.729`, `CARD_REWARD EV 0.639→0.418`), forcing rollback to `u002753.pt` (`docs/local/analysis/2026-12-31-greedy-wr-regression-and-rollback.md:1-21`). Even `kl_lr_target=0.006` at `lr=1.5e-5` pushed `kl_lr_scale_mean` to `0.95–0.96` with entropy creep (`1.230→1.302`) and 26–30% flip rate, prompting `c7433c2` to revert to `0.004` (`docs/local/TRAINING_DIARY.md:37,42`). All v2.0 19M lines use `kl_lr_target=0.004` (`docs/TRAINING.md:203`), and `.agents/skills/training-ops/SKILL.md:47` lists `kl_lr_scale_mean ~0.75–0.85` as healthy.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test confirming `_recompute` + `decoupled_clip_anchor=True` with `combat_temperature=0.85` yields `first_minibatch_kl == 0.0` at zero intra-update drift while preserving exact `anchor_weight = exp(logp_ref - logp_b)`.
  - **Benchmark / Metric:** Track over 100 updates. **Pass:** `kl_lr_scale_mean >= 0.95`, `clipfrac_epoch0 < 0.015`, and `approx_kl` remains `< 0.015`.

#### [QUAL-05] 100% `grad_clip=1.0` saturation (`grad_norm` mean `3.24`, max `11.37`) crushes sparse MoE expert gradients into `adam_eps=1e-5`
- **ID & Title:** `[QUAL-05]` 100% `grad_clip=1.0` saturation (`grad_norm` mean `3.24`, max `11.37`) crushes sparse MoE expert gradients into `adam_eps=1e-5`
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — global `grad_clip=1.0` is universal across all 20 configs and healthy runs)*
- **Effort / Risk:** `HIGH` (global `grad_clip=3.0`) / `LOW-MEDIUM` (MoE-only `adam_eps=1e-6` + `char_experts_lr_mult`)
- **Location:** `py/configs/runs/coop_multichar_v3_moe8.json:151-162`, `py/spire/learner.py:944` (`AdamW`), `py/spire/learner.py:2448-2457` (`_minibatch`)
- **Issue:** Over `v4060..v4307`, `grad_norm` has **mean `3.236`**, **min `1.415`**, and **max `11.369`** — meaning **100% of minibatches** are globally clipped by `1.4×–11.4×`. On a `44.66M`-parameter model, clipping global L2 norm to `1.0` scales per-parameter RMS gradient down to `~1.5e-4`, and sparsely routed MoE experts (seeing `~1/5` of samples per batch) drop to `O(1e-5)` — right at `adam_eps=1e-5`, severely damping expert updates. Meanwhile, HL-Gauss `0.5 * loss_v = 0.903` and `aux_win` spikes disproportionately suppress `loss_pi` (`0.0055`) inside the joint global norm clip.
- **Recommendation:** **Do NOT raise global `grad_clip` to `3.0` on the shared 19M trunk.** Keep global `"grad_clip": 1.0` intact, and address sparse MoE damping surgically via a MoE-only AdamW param group with `"eps": 1e-6` paired with conservative `char_experts_lr_mult: 3.0–5.0` (see `[ARCH-02]`).
- **Rationale & Sources:** Standard PPO optimization best practices (Huang et al., 2022 `https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/`). **Historical context:** All 20 configs in `py/configs/runs/*.json` use `grad_clip=1.0, adam_eps=1e-5`, healthy `v1074` had `grad_norm=4.25` (`docs/IMPROVEMENTS_LOG_2026_12_26.md:107`), and the Dec 31 rollback (`docs/local/analysis/2026-12-31-greedy-wr-regression-and-rollback.md:18`) demonstrated high sensitivity to larger effective steps on the shared trunk.
- **Verification & Test Plan:**
  - **Correctness Test:** Smoke run of 10 updates verifying finite losses and `nonfinite_skipped == 0`.
  - **Benchmark / Metric:** Track over 250 updates. **Pass:** `< 15%` of minibatches trigger clipping, `nonfinite_skipped == 0`, `approx_kl < 0.01`, and active MoE `exp_w2` RMS grows faster than baseline (`0.0015 -> 0.005+`).

#### [QUAL-06] `SoloAnchorBank` unadapted `SILENT-S35v3` tokenizer mismatches leak untrained `DISCARD_POTION` logits and unmerged draw rows; weak `REGENT-S58-v8515` teacher
- **ID & Title:** `[QUAL-06]` `SoloAnchorBank` unadapted `SILENT-S35v3` tokenizer mismatches leak untrained `DISCARD_POTION` logits and unmerged draw rows; weak `REGENT-S58-v8515` teacher
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — `pi_coef=0.08` helped lift Silent solo A10 from `43.8% → 81.2%`)*
- **Effort / Risk:** `LOW`
- **Location:** `py/spire/solo_anchor.py:160-203` (`SoloAnchorBank.load`), `py/spire/solo_anchor.py:286-305` (`precompute`), `py/spire/kickstart.py:135-153` (`kick_terms`), `py/spire/tokenize.py:797-799`, `py/configs/runs/coop_multichar_v3_moe8.json:211-235`
- **Issue:** `SILENT-S35v3-v133333-ema.pt` differs from the active student on 5 tokenizer flags: `mask_dominated_potion_discard=True` (vs student `False`), `known_draw_positions=False`, `structured_obs=False`, `public_inputs_v2=False`, and `mask_reward_relic_before_card=False`. `SoloAnchorBank.load` lists `mask_dominated_potion_discard` in `adaptable` (`solo_anchor.py:160`) **without adapting it**: because the Silent teacher never received gradients on dominated `DISCARD_POTION` actions, `kick_terms` injects completely untrained `DISCARD_POTION` logits into Forward KL `KL(pi_T || pi_S)`. Clearing `CardCol.POS=-1` (`solo_anchor.py:286-291`) also leaves split `count=1` draw-pile rows unmerged, feeding duplicate OOD tokens. Meanwhile, `REGENT-S58-v8515` is 5×–15× younger than peers, and all 5 teachers were migrated from v0.114.0 (`anchor_kl = 0.275`, so `0.08 * 0.275 = 0.022` — **4× larger than `loss_pi = 0.0055`**!).
- **Recommendation:**
  1. Mask dominated `DISCARD_POTION` out of `t_logits` (or skip those rows in Silent anchor KL) when teacher had `mask_dominated_potion_discard=True`.
  2. **Defer fading `solo_anchor.pi_coef=0.08`** until `1p` greedy A10 WR consistently exceeds `65%+` (respecting Jan 1 `TRAINING_DIARY.md:43`); once ready, add per-character `pi_coef` (or fade toward `0.02–0.03`).
  3. Later consider testing reverse KL `KL(pi_S || pi_T)` once `1p` stabilizes.
- **Rationale & Sources:** Mode-covering Forward KL penalizes the student heavily for dropping mass on untrained teacher actions. **Historical context:** Commit `9e371ec` enabled the 5th `SILENT` anchor (note `.agents/rules/python-rl.md:17`'s "kept off" phrasing predates `9e371ec`), and `c7433c2` (`docs/local/TRAINING_DIARY.md:43`) deliberately raised `pi_coef: 0.05 → 0.08` to halt `1p` drift; Silent solo A10 subsequently climbed from `43.8%` to `81.2%` at `v3851` (`runs/coop-multichar-v3-moe8/milestone_evals.md:567`).
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test in `test_solo_anchor.py` verifying dominated `DISCARD_POTION` rows contribute `0.0` KL for `SILENT-S35v3`.
  - **Benchmark / Metric:** Track over 500–1,000 updates. **Pass:** `SILENT` normal training WR improves (`19.5% -> >= 26%`) and `REGENT` greedy solo A10 WR recovers (`31.2% -> >= 50%`).

#### [QUAL-07] Unscaled `uniform_kl_by_kind`, `eps`-mixed entropy bonus, and ~98.5% exploration-mixture gradient vanishing on rare macro actions
- **ID & Title:** `[QUAL-07]` Unscaled `uniform_kl_by_kind`, `eps`-mixed entropy bonus, and ~98.5% exploration-mixture gradient vanishing on rare macro actions
- **Severity / Impact:** `LOW` *(revised from `MEDIUM` — premature cooling is deliberately avoided at ~106M samples)*
- **Effort / Risk:** `MEDIUM` *(revised from `LOW`)*
- **Location:** `py/spire/learner.py:1553-1560` (`_ent_coef`), `py/spire/learner.py:2305-2348` (`_minibatch`), `py/spire/trainstep.py:510-552`, `py/spire/distributions.py:154-184`, `py/configs/runs/coop_multichar_v3_moe8.json:74-124`
- **Issue:**
  1. `ent_coef_seat_scaled=true` divides `ent_coef` by `n_seats`, but `uniform_kl_by_kind` is **not** seat-scaled (`loss_uniform_ce = 0.00291 > loss_ent_bonus = 0.00255`), so in 4p combat the unscaled uniform KL pull dominates the seat-scaled entropy bonus.
  2. The entropy bonus optimizes `H(q)` on `eps`-mixed `logp_all` rather than base `H(pi)` (`base_logp`).
  3. Differentiating `log((1 - eps)*pi(a) + eps*u(a))` directly scales base-logit gradients by `(1 - eps)*pi / q`: on a rare winning macro pick (`pi=1e-4`, `eps=0.025`, `u=0.25`), **98.5% of the positive PPO gradient vanishes**!
  4. Combat `T=0.85` amplifies combat logit gradients by `1 / 0.85 = 1.1765×` relative to untempered macro screens (`MAP base_entropy = 0.059`, `EVENT = 0.095` while `COMBAT = 1.355`).
- **Recommendation:** Seat-scale `uniform_kl_by_kind` alongside `ent_coef_seat_scaled`; compute the entropy bonus on `base_logp`; lower `exploration_by_kind` `eps` (`0.025 -> 0.01`) relying on `uniform_kl_by_kind` to prevent collapse without killing rare-action gradients; add a gentle `MAP`/`EVENT` entropy floor (`0.005–0.01`) while trimming combat `ent_coef`/`uniform_kl` after `[QUAL-01]`.
- **Rationale & Sources:** Direct chain-rule derivative of epsilon-mixed categorical policies; PPO regularization balance (Huang et al., 2022 `https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/`). **Historical context:** `docs/local/TRAINING_DIARY.md:65` explicitly kept `combat_temperature=0.85` and `ent_coef=0.0028` unchanged to match v2.0 19M specialists and avoid premature strategy lock-in at ~106M samples (vs 700M–10.3B solo). Defer `eps`/`ent_coef` retuning until post-`[QUAL-01]` entropy stabilizes; keep `uniform_kl` seat-scaling and `base_logp` entropy as clean post-`[QUAL-01]` A/B follow-ups.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test confirming `uniform_kl` scales by `1 / n_seats` and entropy gradient matches `∇H(pi)`.
  - **Benchmark / Metric:** Track per-kind entropy over 300 updates. **Pass:** `MAP`/`EVENT` `base_entropy_norm >= 0.12`, `COMBAT` `base_entropy_norm` tightens to `0.35–0.45`, and greedy A10 WR improves.

#### [QUAL-08] High co-op GAE trace variance (`gamma=1.0, lam_macro=0.99, lam_micro=0.99` → `0.9975` in 4p), `hp_coef` 1/n_seats dilution, and HL-Gauss bin utilization under `shaping_fade`
- **ID & Title:** `[QUAL-08]` High co-op GAE trace variance (`gamma=1.0, lam_macro=0.99, lam_micro=0.99` → `0.9975` in 4p), `hp_coef` 1/n_seats dilution, and HL-Gauss bin utilization under `shaping_fade`
- **Severity / Impact:** `LOW` *(revised from `MEDIUM` — universal proven v2.0 19M setting; `4p` already at `95.8%` greedy A10)*
- **Effort / Risk:** `MEDIUM` *(revised from `LOW`)*
- **Location:** `py/spire/rollout.py:840-954` (`seat_trace_decay`, `_gae_stitched`), `py/spire/rewards.py:130-137`, `py/spire/rewards.py:267-350` (`team_hp_fraction`, `episode_targets`), `py/spire/model.py:222-228` (`hl_gauss_probs`), `py/configs/runs/coop_multichar_v3_moe8.json:52-55`, `py/configs/runs/coop_multichar_v3_moe8.json:199-235`
- **Issue:**
  1. With `gamma=1.0` and `lam_macro=lam_micro=0.99`, `seat_trace_decay` yields `0.9950` (2p) to `0.9975` (4p, **276-step half-life**). On the macro stream (where each hop already spans an entire combat), `0.99–0.9975` approaches pure Monte Carlo over the full 3-act run, driving lower macro EV (`MAP 0.508`, `REST 0.553`, `SHOP 0.581`, `EVENT 0.589`, `CARD_REWARD 0.668` vs `COMBAT 0.926`).
  2. `team_hp_fraction` averages over `n_seats`, diluting per-seat HP shaping by `1/n_seats` (`0.05` in 2p, `0.025` in 4p) while terminal `win=1.0` remains fixed.
  3. HL-Gauss support `[-0.5, 2.5]` (`sigma / bin_width = 0.85`) has **0/2,732 clipped wins** (`G in [-0.20, 2.13]`), but as `shaping_scale -> 0.35`, returns contract to `[-0.20, 1.44]`, leaving ~45% (~23/51) of bins inactive.
- **Recommendation:** A/B test lowering `lam_macro` (`0.99 -> 0.95`) and `lam_micro` (`0.99 -> 0.96–0.97`) to improve bias-variance tradeoff across multi-seat credit assignment. Keep HL-Gauss support unchanged on the active checkpoint; tighten to `[-0.35, 1.75]` (`sigma = 0.75 * bin_width`) only on a fresh v4 run.
- **Rationale & Sources:** Farebrother et al., *Stop Regressing* (ICML 2024 `https://arxiv.org/abs/2403.03950`); Schulman et al. GAE (`https://arxiv.org/abs/1707.06347`). **Historical context:** `gamma=1.0, lam=0.99` and HL-Gauss `[-0.5, 2.5]` are universal across all proven v2.0 19M lines (`docs/TRAINING.md:38-45,200-217`), and `4p` has already reached `95.8%` greedy A10 (`runs/coop-multichar-v3-moe8/milestone_evals.md:559`). Treat as a low-priority v4/A-B experiment.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test verifying `seat_trace_decay` exact values in `_gae_stitched` for `n_seats in {1, 2, 3, 4}`.
  - **Benchmark / Metric:** 500-update A/B test tracking macro EV and `adv_std`. **Pass:** `MAP`/`CARD_REWARD`/`SHOP` EV improve by `>= +0.05` without destabilizing `COMBAT` EV.

#### [QUAL-09] `max_pending_steps=4096` censors `win_mask=0` / `floors_left=0` 3× more often on long 3–4p wins than losses
- **ID & Title:** `[QUAL-09]` `max_pending_steps=4096` censors `win_mask=0` / `floors_left=0` 3× more often on long 3–4p wins than losses
- **Severity / Impact:** `MEDIUM`
- **Effort / Risk:** `LOW`
- **Location:** `py/configs/runs/coop_multichar_v3_moe8.json:252`, `py/spire/rollout.py:628-629` (`RolloutStore.add_step`), `py/spire/rollout.py:785-794` (`RolloutStore._force_release`)
- **Issue:** `train_state.json` (`win_decision_counts`) records hundreds of winning 3p/4p runs between `4,097` and `4,836` decisions. Across `metrics.jsonl`, `143` forced releases censored **`376,832` win steps (0.90%)** vs **`188,416` loss steps (0.30%)** — a **3× higher win-censoring rate** that masks `win_mask=0` and `floors_left=0` on early segments of winning co-op runs, biasing `pwin_logit`/`floors_pred` slightly downward on 4p runs. It also triggers `O(L^2)` `episode_targets` recomputation every 256 steps past 4,096.
- **Recommendation:** Raise `"max_pending_steps": 8192` in `py/configs/runs/coop_multichar_v3_moe8.json` (still safely below `max_episode_decisions=12000`), **sequenced strictly AFTER `[SPEED-02]`** so longer pending queues do not double leaked `EncodedBatch` views on WSL2.
- **Rationale & Sources:** Eliminates differential outcome censoring on long cooperative games (`docs/EVAL_LEAKS_V1609.md:99` measured normal `4p p50 = 3,314` steps, confirming why `4,096` truncates winning 4p runs) at minimal RAM cost once `[SPEED-02]` lands.
- **Verification & Test Plan:**
  - **Correctness Test:** Existing `test_rollout.py` suite passes with `max_pending_steps=8192`.
  - **Benchmark / Metric:** Observe `rollout.forced_releases` and `censored_win_steps` over 500 updates. **Pass:** `forced_releases == 0` and `censored_win_steps == 0` with `< 15 MiB` extra steady-state RAM.

### 2.3 Model Architecture

#### [ARCH-01] Simultaneous co-op combat (`G.ACTING_SEAT == -1`) collapses MoE routing to alphabetically-first Seat 0 AND blinds/corrupts `RelicMech` / `ClassMech` / `TacticalMech` / `StructuredObs` for Seats 1..3
- **ID & Title:** `[ARCH-01]` Simultaneous co-op combat (`G.ACTING_SEAT == -1`) collapses MoE routing to alphabetically-first Seat 0 AND blinds/corrupts `RelicMech` / `ClassMech` / `TacticalMech` / `StructuredObs` for Seats 1..3
- **Severity / Impact:** `CRITICAL`
- **Effort / Risk:** `MEDIUM-HIGH` *(revised from `MEDIUM` — even the in-place mech fix alters feature semantics on a `v4307` checkpoint trained 106M steps with the bug)*
- **Location:** `host/SpireHost.Driver.Combat/CombatHandler.cs:72-73`, `host/SpireHost.Driver.Combat/CombatHandler.cs:194-197`, `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:682-725` (`CalcCombat`), `py/spire/model.py:474-478` (`prepare_batch_for_device`), `py/spire/model.py:1348-1352` (`SpireNet._forward`), `py/spire/actor.py:245-252` (`parse_lineup`), `py/spire/relic_mech.py:244-325` (`build_mech_shared`), `py/spire/relic_mech.py:886-905`, `py/spire/class_mech.py:657`, `py/spire/class_mech.py:727`, `py/spire/class_mech.py:770`, `py/spire/class_mech.py:841-855`, `py/spire/tactical_mech.py:557`, `py/spire/tactical_mech.py:754-763`, `py/spire/tactical_mech.py:782-832`, `py/spire/structured_obs.py:354-412`, `py/spire/public_inputs_v2.py:501-505`
- **Issue:** Four coupled co-op defects affect every mixed 2p/3p/4p combat turn:
  1. **MoE collapse to Seat 0:** Whenever `acting != 1` (≥2 seats can act simultaneously — most of co-op combat), `CombatHandler.cs:194` sets `G.ACTING_SEAT = -1`. `model.py:1348-1352` falls back to `slot=0` (`cond[:, 2]`, alphabetically first seat: `DEFECT < IRONCLAD < NECROBINDER < REGENT < SILENT`), routing **all** teammates' tokens through Seat 0's MoE expert until Seat 0 ends turn, then flipping mid-turn.
  2. **Team-summed `turn_b` vs Seat-0-only `seat_b` corruption:** `ObsEncoder.Calc.cs:706-715` emits one `Ent.TURN` row per active seat. `build_mech_shared` (`relic_mech.py:307-315`) `index_add`s **all** seats' `Ent.TURN` rows into `turn_b`, while pooling `seat_b` (HP, Block, Energy, Orbs, Stars, Frost, Osty, Plating) for only `min_act` (Seat 0)! Consequently `turn_safe` (`relic_mech.py:887`), `frost_saves_lethal` (`class_mech.py:845`), and `osty_saves_lethal` (`class_mech.py:851`) compare **2×–4× team-summed HP loss** against **Seat-0-only** HP and block.
  3. **Seats 1..3 mechanism blindness:** Until Seat 0 ends turn, Seats 1..3 receive zero `card_live_dt`, `pot_live_dt`, `pw_on_p` power globals (Buffer/Intangible/Strength/Weak/Vuln/Frail), Osty/Blade/Orb/Relic globals, and Seat-0-only `PUB_RUN` removal affordability (`public_inputs_v2.py:501-505`).
  4. **Hardcoded `DMG_SEAT0` threat math:** `TacticalMech` (`tactical_mech.py:557, 828`) reads only `ForecastCol.DMG_SEAT0`, comparing Seat 0's incoming damage against `min_act`'s HP (even comparing Seat 0 damage vs Seat 1 HP after Seat 0 ends turn!). `structured_obs.py:379` likewise aggregates only `cand_tot_dmg0`.
- **Recommendation:**
  1. **Immediate in-place fix (lossless/fine-tune):** Filter `is_turn` in `relic_mech.py:307` to `min_act`'s creature; aggregate `DMG_SEAT0..3` across all living seats in `tactical_mech.py:782-832` and `structured_obs.py:379`.
  2. **Migration / v4 structural fix:** Upgrade MoE routing from sample-level Seat-0 to **token-level seat-owned routing** (route `SEAT`/`CARD`/`CREATURE`/`RELIC`/`POTION`/`ORB` tokens through *their own seat's* character expert; shared tokens use shared `ff1`/`ff2` or mean of active seats), and attach `RelicMech`/`ClassMech`/`TacticalMech` features per-seat directly onto each `Ent.SEAT` / `Ent.CREATURE` token.
- **Rationale & Sources:** DeepSeekMoE (Dai et al., 2024 `https://arxiv.org/abs/2401.06066`) demonstrates separating always-active shared experts from specialized routed experts. In cooperative multi-agent play, Seat 1 represents 50% of the team's HP and defense in `2p` — directly explaining why `2p` lags `3p`/`4p` (`37.5%` vs `75.0%/95.8%` greedy A10 WR). **Historical lineage:** This is **Layer 3** of the co-op routing fixes, following `c73fb6b` (`docs/IMPROVEMENTS_LOG_2026_12_26.md:26-32`, Layer 1 `G.ACTING_SEAT` extraction) and `73a6698` (`docs/local/archive/bug_hunt.md:35-48` **C-1**, Layer 2 fixing `G.TREASURE_PHASE` slot-index bug). Because `v4307` trained 106M steps under the corrupted features, even the in-place `turn_b` / `DMG_SEAT0..3` fix requires fine-tuning and an `onnx-mod-release` golden parity refresh.
- **Verification & Test Plan:**
  - **Correctness Test:** Synthetic 2p (`DEFECT+SILENT`) unit tests with `G.ACTING_SEAT == -1` asserting: (i) `turn_b` equals single-seat `TURN` (not 2× team sum), (ii) `DMG_SEAT1` triggers lethal forecast features for Seat 1, and (iii) token-level routing sends Silent cards to Silent's expert regardless of seat order.
  - **Benchmark / Metric:** Track greedy A10 eval over 1,000 updates post-fix. **Pass:** `2p` WR rises (`37.5% -> >= 55%`) and `SILENT` co-op WR rises (`60.0% -> >= 72%`).

#### [ARCH-02] 3 of 8 MoE experts are 100% dead (9.46M wasted params = 21.2% of model) + active experts 11×–21× under-trained + `mend_target_gate` frozen at `-0.00034`
- **ID & Title:** `[ARCH-02]` 3 of 8 MoE experts are 100% dead (9.46M wasted params = 21.2% of model) + active experts 11×–21× under-trained + `mend_target_gate` frozen at `-0.00034`
- **Severity / Impact:** `HIGH`
- **Effort / Risk:** `LOW-MEDIUM` *(revised from `LOW` — keep `8`-slot training checkpoint compatible with future v0.114.0 `FOOL` migration)*
- **Location:** `py/spire/model.py:733` (`mend_target_gate`), `py/spire/model.py:851-865` (`_char_to_expert`), `py/spire/model.py:890-895` (`reset_parameters`), `py/spire/model.py:1381-1390`, `py/spire/learner.py:585-676` (`_param_groups`), `runs/coop-multichar-v3-moe8/ckpt/latest.pt`
- **Issue:** Direct inspection of `latest.pt` (`v4307`, `44,658,029` params) shows:
  - **Dead experts (`e1=FOOL, e6, e7`):** exact `0.000000` weight RMS across all 8 layers — **`9,458,688` dead parameters (`21.18%` of model)**, `37.8 MB` dead FP32 weights in ONNX/EMA/online, and `75.7 MB` dead AdamW state in VRAM. Moreover, if `SpireNet` is instantiated with `catalog=None`, `_char_to_expert` (`model.py:853`) falls back to `arange.clamp(0, 7)`, colliding `REGENT (8)` and `SILENT (10)` onto Expert 7!
  - **Under-trained active experts (`e0, e2, e3, e4, e5`):** `exp_w2` RMS is `0.00114–0.00254` (residual norm `sqrt(512) * 0.0012..0.0025 ≈ 0.027..0.056`, **11×–21× smaller** than shared `ff2 ≈ 0.612`), and `exp_w1` RMS (`0.01984–0.02001`) has barely moved from `N(0, 0.02)` init due to sharing `lr=1.5e-5` + 100% grad-clip saturation + ~1/5 sample frequency.
  - **Frozen `mend_target_gate`:** Equals `-0.00034` after `106.4M` samples, effectively zeroing out the target teammate's `SEAT` token state during co-op MEND scoring (`model.py:1386-1389`).
- **Recommendation:**
  1. Add a dedicated conservative `char_experts_lr_mult` (`3.0–5.0`, not `10.0`, mirroring `public_inputs_v2_lr_mult`) paired with MoE-only `adam_eps=1e-6` (see `[QUAL-05]`), and boost/un-zero `mend_target_gate` (`5–10×` LR or small non-zero init `0.1`).
  2. Prefer pruning dead experts `1, 6, 7` **at ONNX export time (`[ARCH-06]`)** rather than mutating the live training checkpoint if future v0.114.0 `FOOL` migration is planned; still fix the `catalog=None` `_char_to_expert` collision (`model.py:853`).
- **Rationale & Sources:** DeepSeekMoE (`https://arxiv.org/abs/2401.06066`). Zero-initialized residual expert branches updated only on ~1/5 of samples require a higher learning rate multiplier to specialize meaningfully alongside a mature shared trunk. **Historical context:** `docs/IMPROVEMENTS_LOG_2026_12_26.md:26-32` notes `char_experts=8` intentionally leaves slots for v0.114.0 `FOOL` (`e1`) + 2 spare slots; keeping `lr_mult` conservative (`3.0–5.0`) avoids repeating the Dec 31 effective-LR overshoot (`docs/local/analysis/2026-12-31-greedy-wr-regression-and-rollback.md:18`).
- **Verification & Test Plan:**
  - **Correctness Test:** Assert bit-exact forward parity (`max |diff| == 0.0`) before and after `8 → 5` expert pruning migration, including `catalog=None`.
  - **Benchmark / Metric:** Track over 500 updates. **Pass:** active `exp_w2` residual RMS increases from `0.027–0.056` to `>= 0.15`, `|mend_target_gate| > 0.05`, and model size drops by `9.46M` params (`75.7 MB` AdamW VRAM saved).

#### [ARCH-03] Bool `attn_mask` `(B, 1, 1, T)` disqualifies FlashAttention-2 + non-contiguous `q,k,v` + `d_head=48` + padded token compute waste
- **ID & Title:** `[ARCH-03]` Bool `attn_mask` `(B, 1, 1, T)` disqualifies FlashAttention-2 + non-contiguous `q,k,v` + `d_head=48` + padded token compute waste
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — unverified on RDNA3 `gfx1100` WSL2; gated on Open Question #1 SDPA probe)*
- **Effort / Risk:** `MEDIUM-HIGH` *(revised from `MEDIUM` — experimental AOTriton / jagged layouts carry ROCm stability risk)*
- **Location:** `py/spire/model.py:570-574` (`Block.forward`), `py/spire/model.py:1340` (`SpireNet._forward`)
- **Issue:** `Block.forward` passes a boolean mask `tok_mask[:, None, None, :]` (shape `(B, 1, 1, T)`) to `F.scaled_dot_product_attention(q, k, v, attn_mask=mask)`. FlashAttention-2 (CUDA & ROCm/AOTriton) rejects any non-None `attn_mask`, forcing fallback to Memory-Efficient Attention (which on many ROCm/AOTriton builds rejects bool broadcast masks or allocates float bias) or unfused `O(T^2)` `math` SDPA. In addition, `q, k, v` are non-contiguous strided views (`permute(2, 0, 3, 1, 4)`), `d_head = 48` is non-power-of-2 (suboptimal MFMA tile alignment), and QKV/`proj`/`ff1`/`ff2`/MoE all run over padded tokens (`~tok_mask`).
- **Recommendation:**
  1. Profile the active SDPA backend on the RX 7900 XT (command in Section 4) and test `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` with float additive mask if falling back to `math`.
  2. Test `torch.nested` jagged tensors (`layout=torch.jagged`) or `flash_attn_varlen_func` to eliminate padded token compute AND re-enable FlashAttention-2 (**checkpoint-compatible weights**).
  3. On a fresh v4 model, align `d_head = 64` (e.g., `d_model=384, n_heads=6` or `d_model=512, n_heads=8`).
- **Rationale & Sources:** PyTorch `scaled_dot_product_attention` docs (`https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html`), PyTorch Nested Tensors / Jagged layout docs (`https://pytorch.org/docs/stable/nested.html`), and official PyTorch SDPA + Nested Tensors tutorial (`https://pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html`). **Historical context:** Given the ROCm fault history in `docs/local/archive/perf_speedup_log.md:94` (`#5b`), gate experimental AOTriton and jagged layouts strictly behind Open Question #1's standalone probe on `gfx1100`.
- **Verification & Test Plan:**
  - **Correctness Test:** Parity test comparing masked dense SDPA vs jagged/varlen SDPA on random variable-length token batches (`atol=1e-3` BF16, `1e-5` FP32).
  - **Benchmark / Metric:** Run `py/scripts/bench_model.py` and `torch.profiler`. **Pass:** zero `math` SDPA fallback kernels and `>= 20%` faster transformer forward+backward ms/batch.

#### [ARCH-04] `Block.forward` MoE runs 168 small sequential kernel launches in eager mode AND reverts to catastrophic `[B, 384, 512]` `bmm` weight materialization under `compile`/graphs
- **ID & Title:** `[ARCH-04]` `Block.forward` MoE runs 168 small sequential kernel launches in eager mode AND reverts to catastrophic `[B, 384, 512]` `bmm` weight materialization under `compile`/graphs
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — `7f1994a` already cut permutations 16→2; main payoff unlocks Native Linux HIP graphs)*
- **Effort / Risk:** `HIGH` *(revised from `MEDIUM` — prior 13-bucket compile/graph attempts hit stalls, VRAM bloat, and ROCm faults on WSL2)*
- **Location:** `py/spire/model.py:520-531` (`_group_char_ids`), `py/spire/model.py:575-616` (`Block.forward`)
- **Issue:** On the active eager `pre_sorted=True` path (`model.py:599-606`), each of 8 blocks runs a Python loop `for e, lo, hi in slices:` — launching up to **~168 sequential small-tile kernels + 8 `torch.cat` copies** per forward (and ~168 more in backward). Worse, under `torch.compiler.is_compiling()` or `is_current_stream_capturing()` (`model.py:578-588`), it executes `w1 = self.exp_w1[char_id]` + `torch.bmm`, materializing `(B, 384, 512)` and `(B, 512, 384)` per sample (**3.22 GB redundant activation memory** at `B=512` across 8 layers; measured `+50–86%` VRAM bloat and ROCm `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` crash in `perf_speedup_log.md` #5). Any caller skipping `prepare_batch_for_device` also hits a GPU→CPU `.tolist()` sync in `_group_char_ids:523`.
- **Recommendation:** Replace both branches with a single fused grouped-GEMM kernel (`torch._grouped_mm` if supported by the installed ROCm PyTorch wheel, or a compact Triton grouped-GEMM kernel over sorted contiguous slices using a fixed-shape device offset tensor). This removes the Python launch loop AND eliminates `[B, d, d_ff]` weight materialization, making MoE safe for both `torch.compile` and HIP graphs.
- **Rationale & Sources:** DeepSeekMoE (`https://arxiv.org/abs/2401.06066`). **Historical context:** `docs/local/archive/perf_speedup_log.md:65,91-94` documents `#1` grouped GEMM (`9697783`, `-33.7%` VRAM), `#4a/#4b` live 13-bucket `torch.compile` failures (`389c34d`/`2acbff1`), `#5a` `+82–86%` graph VRAM bloat, and `#5b` `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, while `7f1994a` (`docs/local/TRAINING_DIARY.md:96`) already added sort-once `pre_sorted=True` and `docs/local/archive/bug_hunt.md:73-79` (**H-2**) flags unguarded graph launches under `SPIRE_GPU_LOCK=1`. The goal of fused grouped-GEMM is eager kernel reduction + unlocking **Native Linux** HIP graphs (not full-model 13-bucket `torch.compile` on WSL2).
- **Verification & Test Plan:**
  - **Correctness Test:** Run `test_char_experts_migration.py` asserting parity (`atol=1e-4` FP32, `1e-2` BF16) across eager, compiled, and CUDA/HIP-graph captured paths.
  - **Benchmark / Metric:** Run `py/scripts/bench_model.py`. **Pass:** graph-mode VRAM within `+5%` of eager VRAM (down from `+50–86%`), and `>= 15%` faster forward+backward ms/batch.

#### [ARCH-05] Dense-on-sparse MLP waste in `StructuredObsModule` / `PublicInputsV2Module` (95–99% zeros), `StaticPrior` dead rows, and redundant `FORECAST`/`FOOL` encoding
- **ID & Title:** `[ARCH-05]` Dense-on-sparse MLP waste in `StructuredObsModule` / `PublicInputsV2Module` (95–99% zeros), `StaticPrior` dead rows, and redundant `FORECAST`/`FOOL` encoding
- **Severity / Impact:** `MEDIUM` *(revised from `HIGH` — `7f1994a` gated `_ent_mask` and `25d5c99` cached eval `StaticPrior`)*
- **Effort / Risk:** `MEDIUM` *(revised from `LOW` — data-dependent branches break Dynamo ONNX export per `25d5c99` `P2-B2`)*
- **Location:** `py/spire/structured_obs.py:181-259` (`apply_struct_refs_v0`), `py/spire/structured_obs.py:285-473` (`apply_forecast_grouping_tok`, `apply_aoe_var_binding_tok`), `py/spire/public_inputs_v2.py:303-505` (`apply_pre_kid_v0`, `apply_post_kid_tok`, `relic_armed_out`), `py/spire/model.py:315-319` (`StaticPrior.forward`), `py/spire/model.py:1022-1053`, `py/spire/model.py:1246`, `py/spire/class_mech.py:727-741`, `py/spire/tokenize.py:2418-2467` (`FeatureDecoder.forward`)
- **Issue:**
  1. `apply_forecast_grouping_tok`, `apply_struct_refs_v0`, `apply_aoe_var_binding_tok` (called unconditionally at `model.py:1246` with no `ent_mask` guard!), and all 6 `PublicInputsV2` kid channels run dense MLPs over **all `Nk`/`Nv` rows** (`1,000–4,000` rows) when `95–99%` are masked zeros; `relic_armed_out` runs a 2-layer MLP over all 448 relic rows even with 0 armed relics.
  2. `StaticPrior.forward` recomputes all `4,992` rows (`1,859 = 37.2%` retired/slack zeros) and `torch.cat` copies `(15832, 96)` on every training micro-batch.
  3. `forecast_in`, `calc_in`, and `ahead_in` (`model.py:1048-1053`) run dense GEMMs over all `M` rows (`AHEAD` is `< 1%` of `M`); `types >= Ent.STRUCT_REF` still pass through `FeatureDecoder`, `in_proj`, and `phi_kid` before being zeroed out (`model.py:1237`).
  4. `FORECAST` is decoded/encoded 3 separate times (`forecast_in`, `TacticalMech`, `StructuredObs`), and `ClassMech` computes retired `FOOL` Arrow/Melody features (`ArrowSlots=0` in v0.111.1) every forward pass.
- **Recommendation:** On the eager path, **precompute active row indices on CPU inside `prepare_batch_for_device`** (never call `.nonzero()` on GPU!) and guard compaction off under `torch.onnx.is_in_onnx_export()` / `torch.compiler.is_compiling()` (avoiding the Dynamo specialization failures fixed in `25d5c99` `P2-B2`). Guard `apply_aoe_var_binding_tok` with `ent_mask` / `in_combat`, restrict `StaticPrior` training MLPs to the `3,133` valid catalog rows, and skip `FOOL` Arrow/Melody computation when no `Ent.ARROW` bit is set in `ent_mask`.
- **Rationale & Sources:** Pre-transformer sparse MLPs launch large wasted GEMMs over masked zeros; compacting CPU-indexed active rows preserves exact math without introducing GPU syncs or ONNX export bugs. **Historical context:** `7f1994a` (`docs/local/TRAINING_DIARY.md:97`) already added `_ent_mask` gating to most sub-modules, `25d5c99` (`docs/IMPROVEMENTS_LOG_2027_01_02.md:75`) already cached frozen `StaticPrior` tables in `eval()` + `no_grad()`, and `25d5c99` (`P2-B2`, `docs/IMPROVEMENTS_LOG_2027_01_02.md:32`) explicitly removed Python `if Nk > 1:` guards that broke Dynamo ONNX export.
- **Verification & Test Plan:**
  - **Correctness Test:** Run `test_structured_obs.py`, `test_public_inputs_v2.py`, and `test_sweep_phase2.py` verifying parity (`atol=1e-6`).
  - **Benchmark / Metric:** Measure pre-transformer encoder GPU time in `py/scripts/bench_model.py`. **Pass:** `>= 10–18%` reduction in encoder time with exact numerical parity.

#### [ARCH-06] `SpireNetMod` ONNX export bottlenecks (185.6 MB, 5,011 nodes, 23.1 ms CPU p50): double `in_proj` GEMM, unfolded `StaticPrior`, 37.8 MB dead experts, unconditional Map DP, FP32 weights
- **ID & Title:** `[ARCH-06]` `SpireNetMod` ONNX export bottlenecks (185.6 MB, 5,011 nodes, 23.1 ms CPU p50): double `in_proj` GEMM, unfolded `StaticPrior`, 37.8 MB dead experts, unconditional Map DP, FP32 weights
- **Severity / Impact:** `HIGH`
- **Effort / Risk:** `LOW`
- **Location:** `py/spire/model.py:931-958` (`_project_entities`), `py/spire/model.py:991-1035` (`_forward`), `py/spire/model.py:1398` (`_rules_policy`), `py/spire/tactical_mech.py:838-935`, `py/scripts/export_onnx.py:47-55` (`_onnx_bag_sum`), `py/scripts/export_onnx.py:241-243` (`BitShift`), `host/out/dist/SpireNetMod/models/coop_v3_moe8_u2793.onnx`
- **Issue:** Verified directly on `coop_v3_moe8_u2793.onnx` (`185.6 MB`, `5,011` nodes, `p50=23.1 ms`, `p95=32.6 ms` CPU ORT):
  1. On CPU/ONNX (`not base.is_cuda` at `model.py:950`), `_project_entities` runs the **entire `(M, 290) @ (290, 384)` `in_proj` GEMM twice** instead of the 4-column residual delta used on CUDA (`lines 955-957`, 72× cheaper!).
  2. `StaticPrior` is **not** constant-folded (`19` initializers, `x_card [3584, 97] = 1.39 MB`, 5 MLPs remain live in the graph).
  3. Dead experts `e1, e6, e7` waste **`37.75 MB`** of literal zeros in `.onnx`.
  4. With `ent_mask=None`, `TacticalMech`'s 16-step Map DAG DP (`tactical_mech.py:930`) and all `99` `ScatterND` ops execute on every combat frame; `_rules_policy` runs `removal_terms()` during inference (`coef_removal=0`); `_onnx_bag_sum` expands `(M, 13, 96)` unnecessarily; and 62 `BitShift` ops expand into ~500 nodes.
  5. Weights remain FP32 (`185.6 MB`).
- **Recommendation:** Use the 4-column residual delta **strictly under `if base.is_cuda or torch.onnx.is_in_onnx_export():`** (preserving CPU eager full-GEMM for `test_seat_migration.py` OpenBLAS bitwise parity per `25d5c99`, `docs/IMPROVEMENTS_LOG_2027_01_02.md:75`), constant-fold `table = torch.cat([ids.weight, static(ids.weight)])` inside `OnnxExportWrapper`, prune dead experts `1, 6, 7` during export, skip `removal_terms()` when `not self.training`, gate Map DP with ONNX `If(Ne > 0)` (or export combat/non-combat pair), and benchmark ORT `quantize_dynamic` (INT8 `MatMulInteger`).
- **Rationale & Sources:** ONNX Runtime Quantization (`https://onnxruntime.ai/docs/performance/model-optimizations/quantization`). All changes except INT8 are mathematically exact and checkpoint-compatible; INT8 reduces weight bandwidth by ~4× on CPU.
- **Verification & Test Plan:**
  - **Correctness Test:** Run `onnx-mod-release` parity suite (`dump_golden_parity.py` + `scripts/test-mod.ps1` `OnnxInferenceParityTests`). **Pass:** max abs logit diff `< 1e-4` for FP32 optimizations; `< 2e-2` with top-1 agreement `>= 99.5%` for INT8.
  - **Benchmark / Metric:** Measure `.onnx` file size and CPU ORT latency. **Pass:** FP32 `< 135 MB` (INT8 `< 50 MB`) and `p50` latency drops from `23.1 ms` to `< 12 ms`.

#### [ARCH-07] Canonical alphabetical seat ordering breaks real-lobby seat equivariance; `character_condition` omits seat-slot identity & `G.KIND` from FiLM; `cond_asc` clamps at 15
- **ID & Title:** `[ARCH-07]` Canonical alphabetical seat ordering breaks real-lobby seat equivariance; `character_condition` omits seat-slot identity & `G.KIND` from FiLM; `cond_asc` clamps at 15
- **Severity / Impact:** `MEDIUM`
- **Effort / Risk:** `HIGH`
- **Location:** `py/spire/actor.py:245-252` (`parse_lineup`), `py/spire/actor.py:284` (`MAX_ASCENSION=20`), `py/spire/model.py:660` (`cond_asc`), `py/spire/model.py:925-928` (`character_condition`), `py/spire/model.py:1291-1315` (`_forward`), `py/spire/seat_migration.py:36-80`
- **Issue:** `seat_symmetry=True` only split 4 `in_proj` columns at migration and does not rotate or permute seats. Because `parse_lineup` always sorts lineups alphabetically, `DEFECT` is almost always `p:seat=1` (`DMG_SEAT0`) and `SILENT` is never `p:seat=1` in mixed co-op — creating an OOD shift for real `SpireNetMod` lobbies with arbitrary seat orders. `character_condition` averages `cond_char` over seats (discarding seat-to-character assignment, `G.KIND`, and `ACT_INDEX` from FiLM), and `cond_asc` clamps at `15` while `MAX_ASCENSION = 20`.
- **Recommendation:** After fixing `[ARCH-01]` Seat-0 biases, add training-time random seat-order permutation augmentation; in v4 expand `cond_asc` to `24` and include `G.KIND`, `ACT_INDEX`, and per-seat ready status in FiLM conditioning.
- **Rationale & Sources:** Data augmentation via seat permutation enforces true multi-agent equivariance so live lobby seating order cannot degrade policy quality. **Historical note:** `docs/IMPROVEMENTS_LOG_2027_01_02.md:89` (`25d5c99` §3) confirms `eval_coop_suite.py` (`DEFAULT_3P`/`DEFAULT_4P`) already contains 3 unsorted co-op parties, directly motivating this test.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test verifying `parse_lineup` / sampler produces valid permuted seat tuples with consistent `cond[:, 2:]` ordering.
  - **Benchmark / Metric:** Eval greedy co-op WR on both canonical (`DEFECT+SILENT`) and reversed (`SILENT+DEFECT`) seat orders. **Pass:** `< 3 pp` gap between permutations.

#### [ARCH-08] Single-target preview `VAR`s bypass the transformer trunk; independent action scoring lacks co-op cross-action interaction; bare `Linear(384,1)` `fight_win_head` & shared policy/critic trunk interference
- **ID & Title:** `[ARCH-08]` Single-target preview `VAR`s bypass the transformer trunk; independent action scoring lacks co-op cross-action interaction; bare `Linear(384,1)` `fight_win_head` & shared policy/critic trunk interference
- **Severity / Impact:** `MEDIUM`
- **Effort / Risk:** `HIGH`
- **Location:** `py/spire/model.py:668-682` (`act_refs`, `act_ctx`, `act_score`, `val_dist`, `aux_head`), `py/spire/model.py:867-872` (`fight_win_head`), `py/spire/model.py:1200`, `py/spire/model.py:1378-1413`, `py/spire/critic.py:39-49` (`CriticConfig`), `py/spire/critic.py:154-215` (`CriticTower`)
- **Issue:**
  1. Single-target preview `Ent.VAR` rows (`Damage`, `CalculatedDamage`, `Block`) pool exclusively into `P_act` (`model.py:1200`), never entering the 8 transformer layers — so `h[:, 0]` (value/`fight_win`) and card/enemy tokens cannot attend to exact single-target lethal/block numbers.
  2. Competing actions across 2–4 seats are scored independently via an additive MLP with no action-to-action cross-attention for turn ordering (e.g., Vulnerable before teammate attack). `act_ctx(h[:, 0]).repeat_interleave(A, 0)` (`model.py:1390`) also allocates/copies instead of broadcasting `(B, 1, d)`.
  3. `fight_win_head` (`model.py:870`) is a bare 385-param `Linear(384, 1)` applied after unnormalized `mech_post_delta` (no LayerNorm, no hidden layer).
  4. `CriticTower` (`critic.py:154-215`, which reads `h.detach()` to stop critic→policy trunk interference) is OFF and hardcoded to `224/2/7/896` (`critic.py:48-49`), so `val_dist` (`loss_v=1.81`), `aux_head`, `fight_win_head`, `solo_anchor`, and PPO all fight over the single 384-d vector `h[:, 0]`.
- **Recommendation:**
  - **Migration-compatible:** Replace `repeat_interleave` with `(B, 1, d)` broadcast. **Do NOT modify `fight_win_head` mid-run on v3** — `fight_win_head` already achieves `+84.0 pp` separation at `v3851` (`99.5%` wins vs `15.5%` losses, `runs/coop-multichar-v3-moe8/milestone_evals.md:577`).
  - **v4 Structural:** Upgrade `fight_win_head` to `_norm_mlp(384, 1)`, pool per-card max/sum preview `VAR`s into card/enemy tokens pre-trunk, add a 1-layer action self-attention block before `act_score`, and generalize `CriticTower` into a public detached 2-layer Value/Aux tower.
- **Rationale & Sources:** Phasic Policy Gradient (Cobbe et al., ICML 2021 `https://arxiv.org/abs/2009.04416`) shows separating value/auxiliary representation learning from policy gradients reduces destructive trunk interference in high-variance RL.
- **Verification & Test Plan:**
  - **Correctness Test:** Unit test confirming zero gradient flow from `loss_v`/`aux_*` into the policy trunk when detached `CriticTower` is enabled.
  - **Benchmark / Metric:** A/B over 1,000 updates comparing `CARD_REWARD`/`MAP` EV, `grad_norm` variance, and greedy A10 WR. **Pass:** higher macro EV (`>= +0.05`) and lower `grad_norm` std.

#### [ARCH-09] Modernize Transformer `Block` (QK-Norm, RMSNorm, SwiGLU, AdaLN-Zero) and unify the 5 bolt-on encoders for v4
- **ID & Title:** `[ARCH-09]` Modernize Transformer `Block` (QK-Norm, RMSNorm, SwiGLU, AdaLN-Zero) and unify the 5 bolt-on encoders for v4
- **Severity / Impact:** `MEDIUM`
- **Effort / Risk:** `HIGH`
- **Location:** `py/spire/model.py:534-575` (`Block`), `py/spire/model.py:1058-1260` (`SpireNet._forward`), `py/spire/tactical_mech.py:157-189`
- **Issue:** `Block` uses plain `LayerNorm`, `GELU`, unbounded QK dot-products, and additive FiLM without zero-init residual gates. Pre-transformer encoding has accumulated 5 separate bolt-on modules (`RelicMech`, `ClassMech`, `TacticalMech`, `StructuredObs`, `PublicInputsV2`) with overlapping scans, ~80+ small eager kernels, post-`out_norm` unnormalized residual injection (`mech_post_delta`), and text-regex localization coupling (`tactical_mech.py:157-189`).
- **Recommendation:** For a fresh v4 backbone, adopt **RMSNorm**, **QK-Norm**, **SwiGLU**, **AdaLN-Zero** residual gating, `d_head = 64`, and consolidate the 5 bolt-on modules into a single typed per-entity encoder with per-seat pooling.
- **Rationale & Sources:** RMSNorm (Zhang & Sennrich, NeurIPS 2019 `https://arxiv.org/abs/1910.07467`), SwiGLU (Shazeer, 2020 `https://arxiv.org/abs/2002.05202`), QK-Norm (Dehghani et al., ICML 2023 `https://arxiv.org/abs/2302.05442`), and AdaLN-Zero (Peebles & Xie, ICCV 2023 `https://arxiv.org/abs/2212.09748`). Strictly scoped to a fresh v4 run to preserve lossless checkpoint lineage on v3 (`docs/TRAINING.md:145-190`).
- **Verification & Test Plan:**
  - **Correctness Test:** Shape, gradient-flow, and BF16 numerical stability unit tests on the v4 block.
  - **Benchmark / Metric:** Matched ~22M active-param benchmark via `py/scripts/bench_model.py` + 2,000-update training comparison vs v3. **Pass:** `max |QK^T / sqrt(d)| < 30`, equal or higher throughput, and higher A10 WR at matched sample budget.

---

## 3. Additions & Missing Safeguards

| # | Missing Safeguard / Diagnostic | Current Location & Gap | Recommended Addition & Pass Criteria |
| --- | --- | --- | --- |
| **1** | **Per-module & per-expert gradient norms** | `py/spire/learner.py:2448` (`_minibatch`) computes one global `clip_grad_norm_` scalar; cannot attribute spikes to attention, shared FFN, MoE experts, heads, or mechs. | Log grouped L2 norms (`trunk_attn`, `trunk_ff`, `moe_exp[0..N]`, `heads`, `mechs`, `emb`) every 10 updates inside the single batched D2H transfer. |
| **2** | **MoE expert utilization & dead-slot weight-decay tracking** | `py/spire/model.py:851-865`, `py/spire/learner.py:599-602`: unused experts (`e1, e6, e7`) still sit in `weight_decay=1e-4` and no utilization/residual norm telemetry exists. | Log per-expert sample share, grad norm, `||exp_w2||`, and expert-vs-shared residual RMS every 25 updates; mask WD on zero-grad slots. |
| **3** | **Parameter norms (`\|\|w\|\|`) & update ratios (`\|\|Δw\|\| / \|\|w\|\|`)** | Absent in `py/spire/learner.py`. | Compute per-group `\|\|w\|\|` and `\|\|Δw\|\| / \|\|w\|\|` every 25–50 updates via `torch._foreach_norm` to catch weight drift or Adam freezing. |
| **4** | **NaN/Inf root-cause event logging & fast-path `_Accum` rollback** | `py/spire/learner.py:1923-1934`, `py/spire/learner.py:2424`, `py/spire/learner.py:2453-2475`: non-finite grads silently increment `nonfinite_skipped += 1`; `25d5c99` (`P1-B4`) already added `_Accum.snapshot()/restore()` rollback on eager `_minibatch`, but `_minibatch_fast` still lacks it. | On `not ok`, emit an `"event"` (`what="nonfinite_grad"`) naming top-5 offending parameter tensors, loss components, `max |logits|`, and `lr`; port `_Accum.snapshot()/restore()` rollback to `_minibatch_fast`. |
| **5** | **ROCm GPU telemetry + real VRAM fragmentation & host RSS logging** | `py/spire/metrics.py:416-459` (`query_gpu`/`GpuSampler`) hardcodes `nvidia-smi` (**0 `"gpu"` records on ROCm**!); `py/spire/train.py:470, 821-823` logs lifetime `max_memory_allocated` without ever calling `reset_peak_memory_stats()`. | Add `amd-smi`/`rocm-smi` fallback in `query_gpu()`, log `cuda_alloc_mb`, `cuda_reserved_mb`, per-update `cuda_peak_mb` (with `reset_peak_memory_stats()`), `py_rss_mb`, aggregate `hosts_rss_mb`, and `wsl_mem_avail_mb`. |
| **6** | **Dead-neuron / Dormant Ratio & saturation tracking** | Absent across `py/spire/model.py` and `py/spire/learner.py`. | Following Sokar et al. (ICML 2023 `https://arxiv.org/abs/2302.12902`), log dormant activation fraction in `ff1`/`exp_w1`, `logits_abs_max`, and `val_dist` bin entropy every 50 updates. |
| **7** | **Eval regression gate, best-checkpoint pinning, & watchdog flag drift** | `py/scripts/run_phase2_watchdog.sh:21, 47-97` keeps only `KEEP_MILESTONES=2` (C: free-space trade-off, but deletes peak `v2850`!) and still omits `--require-checkpoint` (already added to `auto_eval_milestones.py` by `25d5c99` `P1-B7`); `py/scripts/auto_eval_milestones.py:115, 196` hardcodes `latest.pt`; `py/scripts/watch_training.py:19` defaults to frozen legacy `coop-multichar-v2`. | Pin `ckpt/best.pt` + `best.json`, emit `REGRESSION_ALERT.json` on `> 5 pp` drop, wire `--require-checkpoint` into `run_phase2_watchdog.sh`, resolve `u{milestone:06d}.pt`, and update `watch_training.py` default to `coop-multichar-v3-moe8`. |
| **8** | **Restart-safe seeding & thread-local PyTorch RNGs** | `py/spire/train.py:361, 405, 624`, `py/spire/learner.py:3199-3207`: `TorchPolicy` seed omits `cfg.run_start` (replaying identical Gumbel stream across 62 restarts!), and `actor_main`/`_learner_loop`/`Learner.load` race on process-global `torch.manual_seed`. | Include `cfg.run_start` in `TorchPolicy` seed (`(cfg.seed, cfg.run_start, slot, incarnation)`), seed `random.seed`, and use local `torch.Generator` instances in `threads` topology. |
| **9** | **PyTorch Profiler & ROCTX (`nvtx`) trace hooks** | Only CPU `cProfile` (`SPIRE_PROFILE_LEARNER` at `py/spire/train.py:756-758`) exists. | Add opt-in `SPIRE_TORCH_PROFILE=<dir>` exporting Perfetto/Chrome GPU+CPU traces (`wait=2, warmup=1, active=2`) and ROCTX ranges around `anchor_precompute`, `micro_fwd`, `micro_bwd`, `opt_step`, `weight_publish`, and `actor_infer`. |
| **10** | **Watchdog GPU-fault (exit 134) diagnosis & health check** | `py/scripts/run_phase2_watchdog.sh:215-275` restarts blindly on confirmed exit-134 `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (`runs/phase2_resume_20270102_130740_a1.log`). | Parse exit `134`/`139` + `HSA_STATUS_ERROR` tail, log to `metrics.jsonl`, run a 2 s HIP smoke test before relaunching, and apply circuit-breaker backoff on repeated faults. |

---

## 4. Open Questions / Unverified Assumptions

All WSL2 commands below require `BypassSandbox: true` and use the ROCm Python path `/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python`.

1. **Which SDPA kernel actually runs on RX 7900 XT (`gfx1100`) with bool `(B, 1, 1, T)` `attn_mask` vs float mask vs `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` vs `torch.nested` jagged?**
   - **Verify with:**
     ```bash
     wsl -e bash -lc 'PY=/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python; TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 $PY -c "import torch, torch.nn.functional as F; q=k=v=torch.randn(32,8,192,48,device=\"cuda\",dtype=torch.bfloat16); m=torch.ones(32,1,1,192,device=\"cuda\",dtype=torch.bool); print(\"backends:\", torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled()); print(\"bool_mask ok:\", F.scaled_dot_product_attention(q,k,v,attn_mask=m).shape); [print(n, \"ok\") for n, ctx in [(\"flash\", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION)), (\"eff\", torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION))] if True]"'
     ```
2. **What is the exact wall-time, RAM, and exit-134 stability difference between `SPIRE_COMPILE_MECHS=0`, current per-instance `SPIRE_COMPILE_MECHS=1` (`25d5c99` `P2-B1`), and shared-stateless actor/student-only compilation (teachers uncompiled)?**
   - **Verify with:** Run `py/scripts/bench_perf_v3_moe8.py` comparing all three modes, recording `time_train`, peak VRAM, compile latency, and cumulative `VmRSS` growth across all 7 models (student + actor + 5 teachers).
3. **Is `torch._grouped_mm` (or `F.grouped_mm`) available and faster than the Python slice loop in `Block.forward` on this ROCm PyTorch wheel?**
   - **Verify with:**
     ```bash
     wsl -e bash -lc 'PY=/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python; $PY -c "import torch, torch.nn.functional as F; print(torch.__version__, torch.version.hip, hasattr(torch, \"_grouped_mm\"), hasattr(F, \"grouped_mm\"))"'
     ```
4. **What is the exact per-process steady-state RSS of all 44 `--search` `SpireHost` processes, and what is the lowest safe `DOTNET_GCHeapHardLimit`?**
   - **Verify with:** While training is running, run:
     ```bash
     wsl -e bash -lc 'for p in $(pgrep -f "SpireHost\.dll"); do awk "/^VmRSS:|^RssAnon:/{printf \"%s %s \",\$1,\$2} END{print \"\"}" /proc/$p/status; done | sort -k2 -n | awk "NR==1{min=\$2} {sum+=\$2; max=\$2} END{printf \"n=%d min=%.1fMB mean=%.1fMB max=%.1fMB total=%.1fGB\n\",NR,min/1024,sum/NR/1024,max/1024,sum/1048576}"'
     ```
5. **Does `hipSetDeviceFlags(0x04)` (`hipDeviceScheduleBlockingSync`) measurably reduce WSL2 CPU load and `host_latency_ms_p99`?**
   - **Verify with:** Short `ctypes.CDLL("libamdhip64.so").hipSetDeviceFlags(0x04)` probe followed by a 5-minute live A/B comparing `host_latency_ms_p99` and `decisions_per_s`.
6. **Is `Resampler.Rerandomise` safe if `HasUnopenedCardRewardOnStack` checks only the acting seat (vs switching to `fork_on_card_reward=false` on `Kind.MAP`)?**
   - **Verify with:** Run `SpireHost` search/fork self-test across 2p/4p `CARD_REWARD` vs `MAP` states (`Resampler.cs` determinism/invariant check) before altering `HasUnopenedCardRewardOnStack`.
7. **What is the optimal `(min_group, max_batch, max_wait_ms)` triple on RX 7900 XT under concurrent actor + learner `SPIRE_GPU_LOCK=1` contention (WSL2) vs `SPIRE_GPU_LOCK=0` (Native Linux)?**
   - **Verify with:** Run a short live **concurrent actor + learner** A/B sweep with `min_group` in `{16, 22, 32, 44}` under `SPIRE_GPU_LOCK=1` so lock-preemption `torch.cuda.synchronize()` overhead is measured honestly (do not rely solely on standalone `py/scripts/bench_actor_inference.py`).
8. **What is the exact GPU-kernel-level breakdown of the `45.5 s` learner update (`anchor_precompute` vs `collate_block` vs H2D vs `fwd` vs `bwd` vs `opt.step` vs `yield_if_contended` wait)?**
   - **Verify with:** Run a 3-update trace with `SPIRE_PROFILE_LEARNER=1` (CPU) and a temporary `torch.profiler.profile(activities=[CPU, CUDA])` trace exporting Chrome/Perfetto JSON to `<run_dir>/profile/`.
