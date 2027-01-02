# SpireNet Audit Remediation Changelog (2027-01-02)

- **Base Commit:** `25d5c99` (`port/v0.111.1`)
- **Active Run:** `coop-multichar-v3-moe8` (cleanly stopped at `v4307`; `runs/coop-multichar-v3-moe8/STOP` preserved; no training run started)
- **Audit Report:** [training_audit.md](../training_audit.md) (29 findings, historically reconciled)
- **Compatibility Invariants Preserved:** v0.111.1 `vocab_hash=0x3B9BAE78`, `catalog_hash=0xF62F5B3D`, all `SpireNet` checkpoint `state_dict` keys, `coop-multichar-v2` legacy checkpoints/configs, and `runs/coop-multichar-v3-moe8/ckpt/latest.pt` (read-only verification only).

---

## 1. Historical Reconciliation Context

Before implementing recommendations from [training_audit.md](../training_audit.md), all 29 findings were checked against recorded run history, rollbacks, and regression logs:

1. **Watchdog RAM-Recycle Regression (`7f1994a` vs `25d5c99` `P2-B1`):**
   - Under `7f1994a` (global `_COMPILED_MECH_CACHE`), `phase2_watchdog_20270102_000440.log` recycled every **107–133 min** (4 recycles in 8.3 h, 0 crashes).
   - Immediately after `25d5c99` (`P2-B1`) switched to per-instance `_compiled_mech_fns` across 7 models × 2 `has_map` flags, recycles jumped **2.6×–3×** to every **34–53 min** (12 recycles in 9.1 h) plus exit-134 `HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION` (`phase2_resume_20270102_130740_a1.log`).
   - Disabling `torch.compile` on the 5 frozen teachers (`net._compile_mechs = False`) eliminates 5/7 (**71%**) of compiled instances while keeping `test_compiled_mech_cache_is_not_global` intact.
2. **Dec 31 Rollback Guardrails:** `lr=1.5e-5`, `kl_lr_target=0.004`, global `grad_clip=1.0`, global `adam_eps=1e-5`, `solo_anchor.pi_coef=0.08`, `combat_temperature=0.85`, `ent_coef=0.0028`, and `lam_macro/micro=0.99` were intentionally left unchanged.
3. **`S48-defect` `state_only` Precedent:** `confident_unbiased_mode: "state_only"` with `confident_exempt_kinds: [1, 4, 5, 6, 7, 8]` restores the validated precedent without dropping decision diversity on non-combat/event screens.
4. **WSL2 `SPIRE_GPU_LOCK=1`:** Kept full `torch.cuda.synchronize()` on WSL2 ROCDXG. New async overlap (`_eager_async`) is strictly gated on `self.cuda and not _gpu_lock.ENABLED` (native Linux only).
5. **Pre-Existing User Edits Preserved:** `KEEP_MILESTONES=2` in `py/scripts/run_phase2_watchdog.sh` and `_proc_status` direct/fork/orphan tracking in `py/scripts/watch_training.py`.

---

## 2. Implemented Changes

### 2.1 WSL2 RAM & Stability

| ID | File / Symbol | Change | Rationale |
| --- | --- | --- | --- |
| `[SPEED-01]` | `py/spire/rollout.py` (`_Open.seal`) | Clones `boot_sample` arrays when `type(boot_sample) is Sample` while keeping the immutable `boot_sample.counts` tuple. | Prevents a single 1-row bootstrap reference from pinning an entire 44-frame `EncodedBatch` in pending rollout memory. |
| `[SPEED-02]` | `py/spire/solo_anchor.py` (`SoloAnchorBank.load`, `precompute`, `compute_loss`) | Sets `net._compile_mechs = False` on all 5 frozen teachers and scopes `torch.autocast(..., cache_enabled=False)` per teacher. | Eliminates 5/7 of `25d5c99` per-instance `torch.compile` bloat and saves ~400 MiB VRAM from autocast weight caches. |
| `[SPEED-08]` | `py/spire/sysutil.py` (`trim_process_memory`), `py/spire/train.py` (`_learner_loop`) | Added `empty_cuda_cache: bool = False` calling `torch.cuda.empty_cache()` when CUDA is initialized; enabled `gc_policy()` in `threads` topology and wrapped trim inside `with gpu_guard(): trim_process_memory(empty_cuda_cache=device.type == "cuda")`. | Actively reclaims fragmented host RSS and ROCm/CUDA caching-allocator blocks during long `threads`-mode runs without risking concurrent GPU frees. |
| `[QUAL-09]` | `py/spire/train.py` (`Supervisor._dashboard`, `import subprocess`) | Isolated dashboard generation into a short-lived subprocess (`python -B -m spire.dashboard --run <run_dir>`, 120 s timeout) and disabled periodic runs via `dashboard_interval_s: 0.0` in active configs. | Prevents matplotlib/HTML report generation from accumulating RSS inside the long-lived supervisor process. |

### 2.2 RL Quality, Hard-Case, Curriculum & MoE Optimization

| ID | File / Symbol | Change | Rationale |
| --- | --- | --- | --- |
| `[QUAL-01]` | `py/configs/runs/coop_multichar_v3_moe8.json`, `coop_multichar_v3_moe8_linux.json` | Set `confident_unbiased_mode: "state_only"` and added kind `4` to `confident_exempt_kinds: [1, 4, 5, 6, 7, 8]`. | Matches the `S48-defect` precedent so confident-state downweighting does not distort non-combat/reward/event action distributions. |
| `[QUAL-02]` | `py/scripts/coop_curriculum.py` (`rolling_outcomes_from_episodes`, `step`, `compute_rebalanced_sampling`) | Reads rolling outcomes from `episodes.jsonl` tail (`ep_source in ("normal", "", None)`, `result in ("win", "loss")`), preferred over `metrics.jsonl`; pools all episodes per seat group in `group_wr` regardless of per-lineup `min_games`; added `--episode-window` and `--decision-share` (`decision_share_groups`). Preserves `c7433c2` immutable `config.json` baseline anchoring and `min_mult >= 0.5`. | Eliminates biased/missing `metrics.jsonl` windowing and lets curriculum rebalance seat groups by actual decision share rather than raw game count (3p/4p games generate 2–3× more decisions per episode). |
| `[QUAL-03]` | `py/spire/actor.py` (`_Env`, `_hc_maybe_capture`, `_hc_cancel_capture`) | Added `hc_prev_snap_floor` and `hc_refused_keys` (reset on `_start_episode`); skips already-refused `(floor, acting_seat)` keys; on `count=True` cancellation, decrements `hc_snaps_attempted`, restores `hc_last_snap_floor = hc_prev_snap_floor`, and records `(floor, acting_seat)`. | Stops failed fork attempts from permanently burning a run's `max_snapshots_per_ep` budget or repeatedly retrying known-refused decision frames. |
| `[QUAL-06]` | `py/spire/solo_anchor.py` (`SoloAnchorBank.load`, `_dominated_potion_discard_mask`) | Detects `mask_dom_potion` per teacher and masks dominated `Verb.DISCARD_POTION` teacher logits to `-inf` (conservatively skipped when Entropic Brew is held in `Ent.POTION`). | Puts `0.0` probability mass on untrained `SILENT-S35v3` discard actions in `kick_terms`. |
| `[ARCH-02]` / `[QUAL-05]` | `py/spire/tokenize.py` (`TokenLayout.char_entries`), `py/spire/model.py` (`SpireNet.__init__`), `py/spire/learner.py` (`PPOConfig`, `_param_groups`, `Learner.load`), `py/spire/migrate_public_inputs_v2.py` (`repartition_public_inputs_v2_optimizer`), `py/spire/train_config.py`, `py/spire/train.py` | Persisted `TokenLayout.char_entries` so `catalog=None` preserves exact `_char_to_expert` mapping (no `REGENT`/`SILENT` collision on Expert 7). Added opt-in `PPOConfig` fields `char_experts_lr_mult=1.0`, `char_experts_adam_eps=None`, `mend_target_lr_mult=1.0` (omitted from serialized dicts at defaults) with dedicated AdamW param groups, bit-exact optimizer state repartitioning on `allow_config_change=True`, and `char_experts_lr` / `mend_target_lr` logging. | Gives slower-updating per-character MoE experts (`4×` LR, `eps=1e-6`) and the gated `mend_target_gate` (`5×` LR) targeted adaptation without disturbing trunk `lr=1.5e-5` / `eps=1e-5`. |

### 2.3 Safe Throughput

| ID | File / Symbol | Change | Rationale |
| --- | --- | --- | --- |
| `[SPEED-07]` | `py/spire/learner.py` (`Learner.state_cpu`, `Learner.save`, `_minibatch`), `py/spire/train.py`, `py/spire/actor.py` (`TorchPolicy._poll_once`) | Calls `yield_if_contended()` between `model`/`ema`/`optimizer` clones in `state_cpu()`; `Learner.save(..., also_path=...)` hardlinks (fallback `shutil.copy2`) milestone checkpoints from a single snapshot; batches `_anchor_acc`/`_fw_acc`/`_rules_acc`/`calc_gate`/`ahead_gate` into 1 `torch.cat(...).cpu()` transfer; `MemoryWeightChannel(device=...)` performs same-device D2D publish under `gpu_guard(sync_cuda=True)` and skips `PinnedState` allocation when already on device. | Reduces checkpoint I/O, host-device sync overhead, and weight-publish copies with identical math and weights. |
| `[SPEED-09]` | `py/spire/actor.py` (`_Env.observe_seats`), `py/spire/proto.py` (`Frame.table`) | Unpacks `Table.SEATS` directly from `frame.payload` via `struct.unpack_from`, keeping `frame._tables is None`; `Frame.table(t)` slices only table `t` lazily instead of materializing all 16 tables. | Cuts Python per-frame table allocation overhead on actor CPUs. |
| `[SPEED-03]` | `py/spire/learner.py` (`Learner._minibatch`), `py/spire/actor.py` (`TorchPolicy._eager_async`) | Added pre-backward `yield_if_contended()` in `Learner._minibatch`; added `TorchPolicy._eager_async` strictly gated on `self.cuda and not _gpu_lock.ENABLED`. | Improves learner yield responsiveness on WSL2 and enables async actor inference on native Linux without altering WSL2 ROCDXG concurrency. |

### 2.4 ONNX Export Optimization (`SpireNetMod`)

| ID | File / Symbol | Change | Rationale |
| --- | --- | --- | --- |
| `[ARCH-06]` | `py/spire/model.py` (`_project_entities`, `_rules_policy`, `TransformerBlock.forward`, `SpireNet.forward`), `py/scripts/export_onnx.py` (`_prune_dead_char_experts`, `main`) | `_project_entities` uses the 4-col delta under `torch.onnx.is_in_onnx_export()` while keeping CPU eager full GEMM; `_rules_policy` skips `removal_terms` during eval ONNX export; constant-folds `ids + static` table at export; `--prune-dead-experts` (default `True`) checks `exp_w2`/`exp_b2 == 0`, prunes dead slots `[1, 6, 7]` (`9,458,688` params, `37.83 MB` FP32 on `v4307`), and registers non-persistent `_char_expert_valid` so dead/unmapped `char_id`s multiply expert residual by `0.0` (exact parity vs unpruned `ref_net` for **all** `char_id`s, zero training ops/state_dict keys); added optional `--int8` dynamic quantization; added synthetic verify batches covering all 5 real v0.111.1 character IDs (`[2, 5, 6, 8]` and `[10]`). | Shrinks `v4307` ONNX model from `~189 MB` to **`151.5 MB`** (`151,505,586` bytes) with `9/9` argmax match and `max_abs_diff <= 8.58e-6`. |

### 2.5 Production Safeguards

| Safeguard | File / Symbol | Change | Rationale |
| --- | --- | --- | --- |
| `#4` NaN Diagnostics & Rollback | `py/spire/learner.py`, `py/spire/train.py` | Records top-5 offending parameter grad norms into `nonfinite_details` (emitted as `what="nonfinite_grad"` event); adds `_Accum.snapshot()` / `restore()` rollback on non-pipeline `_minibatch_fast`. | Makes any future non-finite gradient immediately actionable and prevents poisoned metric accumulators. |
| `#5` Best Checkpoint & Alert | `py/scripts/auto_eval_milestones.py` (`_update_best_and_alert`) | Prefers `ckpt/u{milestone:06d}.pt` (fallback `latest.pt`), pins `ckpt/best.pt` + `ckpt/best.json` on new best overall WR, and writes `REGRESSION_ALERT.json` on `> 5 pp` drop. | Protects peak policy weights against late-run regression and flags drops automatically. |
| `#7` GPU-Fault Watchdog | `py/scripts/run_phase2_watchdog.sh` | Wired `--require-checkpoint` into both `auto_eval_milestones.py` calls; detects exit `134`/`139`/`HSA_STATUS_ERROR` with a 2 s HIP health check and escalating backoff (`30s/60s/120s`, circuit-breaker at 3). Preserves `KEEP_MILESTONES=2`. | Prevents tight crash loops on ROCm/DXG faults and guarantees milestone evals match saved checkpoints. |
| `#8` GPU/Host Telemetry | `py/spire/metrics.py` (`query_gpu`), `py/spire/train.py` (`_learner_fields`) | Added `rocm-smi --json` fallback in `query_gpu()`; logs `cuda_alloc_mb`, `cuda_reserved_mb`, `cuda_peak_mb` (with `reset_peak_memory_stats()`), `py_rss_mb`, and `wsl_mem_avail_mb`. | Gives live visibility into VRAM peaks, ROCm utilization, and WSL2 RAM headroom. |
| `#10` `run_start` Seeding | `py/spire/train.py` (`acting_policy`) | Mixes `cfg.run_start` into `TorchPolicy` seed when `cfg.run_start > 1` (bit-identical for `run_start == 1`). | Prevents identical actor sampling RNG streams across restarted runs. |
| Monitoring Default | `py/scripts/watch_training.py` | Updated `DEFAULT_RUN_NAME = "coop-multichar-v3-moe8"` while preserving `_proc_status` direct/fork/orphan edits. | Targets the active run by default. |

---

## 3. Active Run Config Diffs

### `py/configs/runs/coop_multichar_v3_moe8.json`

| Key | Before | After | Rationale |
| --- | --- | --- | --- |
| `ppo.char_experts_lr_mult` | *(default 1.0)* | `4.0` | Accelerate per-character MoE adaptation (`6.0e-5`) |
| `ppo.char_experts_adam_eps` | *(default `null` → `1e-5`)* | `1e-06` | Sharper adaptive steps on sparser expert grads |
| `ppo.mend_target_lr_mult` | *(default 1.0)* | `5.0` | Faster `mend_target_gate` movement (`7.5e-5`) |
| `rollout.max_pending_steps` | `4096` | `8192` | Smoother batching/decoupling once `keep_bootstrap_sample=false` |
| `rollout.keep_bootstrap_sample` | `true` | `false` | Drops retained bootstrap tensor overhead |
| `train.confident_unbiased_mode` | *(absent)* | `"state_only"` | Restores `S48-defect` precedent (`[QUAL-01]`) |
| `train.confident_exempt_kinds` | `[1, 5, 6, 7, 8]` | `[1, 4, 5, 6, 7, 8]` | Exempts kind `4` alongside existing kinds |
| `dashboard_interval_s` | `300.0` | `0.0` | Disables in-loop dashboard generation (`[QUAL-09]`) |
| `hard_case.fork_bank_size` | `4` | `8` | Deeper hard-case snapshot diversity |
| `hard_case.max_pending_forks` | `4` | `6` | Allows more in-flight hard-case forks |
| `hard_case.fork_on_card_reward` | `true` | `false` | Avoids noisy card-reward fork points |
| `hard_case.fork_min_floor_gap` | `1` | `6` | Spreads snapshots across floors |

### `py/configs/runs/coop_multichar_v3_moe8_linux.json`

Applied the matching non-WSL2 subset: `char_experts_lr_mult: 4.0`, `char_experts_adam_eps: 1e-06`, `mend_target_lr_mult: 5.0`, `max_pending_steps: 8192`, `keep_bootstrap_sample: false`, `confident_unbiased_mode: "state_only"`, `confident_exempt_kinds: [1, 4, 5, 6, 7, 8]`, `dashboard_interval_s: 0.0` (left `hard_case` and `solo_anchor.pi_coef: 0.05` untouched).

---

## 4. Intentionally Unchanged / Deferred Guardrails

| Item | Status | Reason |
| --- | --- | --- |
| `lr=1.5e-5`, `kl_lr_target=0.004`, global `grad_clip=1.0`, global `adam_eps=1e-5` | Unchanged | Protected by Dec 31 rollback guardrails; destabilized prior updates when raised globally. |
| `solo_anchor.pi_coef=0.08`, `combat_temperature=0.85`, `ent_coef=0.0028`, `lam_macro/micro=0.99` | Unchanged | Tuned active-run stability anchors; avoided mid-run policy distribution shock. |
| `fight_win_head` | Unchanged | Active auxiliary head kept intact for checkpoint/eval compatibility. |
| C# `HasUnopenedCardRewardOnStack` (`36cf473`) | Unchanged | Fair-play fork guard; do not bypass. |
| `SPIRE_GPU_LOCK=1` full `torch.cuda.synchronize()` on WSL2 | Unchanged | Required for WSL2 ROCDXG stability; async actor path gated behind `not _gpu_lock.ENABLED`. |
| `[ARCH-01]` Layer 3 co-op mech feature-semantic shift | Deferred | Changes observation/feature semantics mid-run; belongs in a fresh v4 run. |
| `[ARCH-03]` / `[ARCH-04]` experimental ROCm SDPA / Triton grouped-GEMM | Deferred | High ROCm driver/compiler risk on WSL2; benchmark separately on Linux first. |
| `[ARCH-05]` sparse MLP compaction | Deferred | Checkpoint-layout breaking refactor. |
| `[SPEED-04]` / `[SPEED-05]` / `[SPEED-06]` / `[SPEED-10]` / `[SPEED-11]` | Deferred | Higher structural/IPC/C# scope than safe mid-run remediation. |
| `[ARCH-07..09]` v4 backbone items | Deferred | Reserved for next-generation architecture training from scratch. |

---

## 5. Verification Summary

| Check | Command / Target | Result |
| --- | --- | --- |
| New remediation & parity suite | `scripts/test-py.ps1 py/tests/test_audit_remediation.py` | **14/14 passed** (`5.28 s`), incl. `_hc_cancel_capture` rollback and `_prune_dead_char_experts` active+dead `char_id` parity (`< 1e-6`) |
| Core regression batch (5 files) | `test_audit_remediation`, `test_char_experts_migration`, `test_gpu_perf_optimizations`, `test_sweep_phase2`, `test_phase6_configs` | **36/37** before fixture fix in `test_prune_dead_char_experts`; fixed test re-verified **14/14 passed** |
| Broad pytest sweep (16 files, prior pass) | `test_phase6_configs`, `test_coop_curriculum`, `test_solo_anchor`, `test_hard_case`, `test_hard_case_failure_stratified`, `test_ban_input_and_unbiased_filter`, `test_conf_policy_and_potion_explore`, `test_gpu_perf_optimizations`, `test_sweep_phase1`, `test_sweep_phase2`, `test_auto_eval_milestones`, `test_char_experts_migration`, `test_rollout`, `test_proto` | **All passed** (`test_seat_migration.py` had only documented pre-existing `test_full_reset_is_explicit_and_keeps_saved_group_settings`) |
| Real `v4307` CPU resume | `latest.pt` + 5 v0.111.1 teachers | **Passed**: `compile_mechs={5:False, 2:False, 6:False, 8:False, 10:False}`, `mask_dom_potion={10:True}`, 7 AdamW groups (trunk `1.5e-5/1e-5`, `char_experts` `6e-5/1e-6`, `mend_target_gate` `7.5e-5`) |
| Real `v4307` pruned ONNX export | `py/scripts/export_onnx.py` → `/tmp/test_export_pruned.onnx` (deleted after verify) | **Passed**: `pruned_dead_experts=3` slots `[1, 6, 7]` (`9,458,688` params / `37.83 MB` FP32 saved), **`151,505,586` bytes** (`~151.5 MB`), **`9/9` argmax match** across synthetic + all 5 real v0.111.1 chars `[2, 5, 6, 8, 10]`, `max_abs_diff`: `logits=8.58e-6`, `value=1.79e-7`, `pwin_logit=6.56e-7`, `fight_win_logit=2.40e-6`, `p50=24.73 ms`, `p95=35.77 ms` |
| Ruff bug-only lint | `scripts/lint-py.ps1 py/spire/train.py py/spire/model.py py/scripts/export_onnx.py py/tests/test_audit_remediation.py` | **All checks passed** (0 errors) |
| Watchdog shell syntax | `bash -n py/scripts/run_phase2_watchdog.sh` | **Passed** |
| Code style (`AGENTS.md`) | Python `git diff` comment/docstring scan | **0 added comments/docstrings** |
| Training run state | `runs/coop-multichar-v3-moe8/STOP` | **Present** (stopped cleanly at `v4307`) |
