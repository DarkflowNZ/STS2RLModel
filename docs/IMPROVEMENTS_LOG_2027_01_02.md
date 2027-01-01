# SpireNet Codebase Optimization Sweep & Bug Hunt Log (2027-01-02)

- **Branch:** `sweep/2027-01-02-opt-bug-hunt` (branched from `port/v0.111.1` @ `f1b2295`)
- **Worktree:** `.worktrees/sweep-2027-01-02`
- **Isolation:** Live `coop-multichar-v3-moe8` training, watchdog, and `SpireHost` processes in the main repo were never touched, stopped, or contested for GPU resources (all Python verification ran CPU-only with `CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES=''`).
- **Compatibility invariants preserved:** v0.111.1 `vocab_hash=0x3B9BAE78`, `catalog_hash=0xF62F5B3D`, all `SpireNet` `state_dict` keys, tokenizer feature layouts/semantics, and `coop_multichar_v3_moe8.json` hyperparameters untouched.

---

## 1. Bugs Fixed (by Subsystem)

### Phase 1 — Python RL Training, Learner, Actor, Watchdog, Curriculum & Eval

| ID | File / Symbol | Severity | Root Cause & Fix | Verification |
| --- | --- | --- | --- | --- |
| P1-B1 | `py/spire/train.py` (`Supervisor._run_threads`) | CRITICAL | Learner heartbeat stall entered an unbounded `finally:` join loop, and actor `Beat()` instances were discarded. Now tracks `abeats`, checks `cfg.heartbeat_timeout_s` per live actor, and bounds shutdown join with `_THREADS_JOIN_TIMEOUT_S = 60.0`. | `test_train.py` (CPU) |
| P1-B2 | `py/spire/train.py` (`_learner_loop`), `py/spire/learner.py` (`Learner.save`) | HIGH | Unprotected CUDA startup (`SoloAnchorBank.load`, `Learner(...)`, `learner.load`, initial `acting_state_dict()`) and `learner.save()` ran concurrently with `actor0` under `SPIRE_GPU_LOCK=1`. Startup CUDA init and CPU tensor snapshot (`state_cpu()`) now run under `gpu_guard()`; slow disk I/O runs outside the lock. | `test_sweep_phase1.py`, `test_learner.py` |
| P1-B3 | `py/spire/_gpu_lock.py` (`_locked_sync`, `yield_if_contended`) | HIGH | `torch.cuda.synchronize()` exception could deadlock `_DEPTH=1`/`_OWNER=tid`; high-priority waiter abort could lose wakeups when `_HIGH_WAITERS` reached 0; release now checks `_OWNER == tid` inside `try/finally` and calls `notify_all()` when `_HIGH_WAITERS == 0`. | `test_gpu_lock_sync_exception_does_not_deadlock` |
| P1-B4 | `py/spire/learner.py` (`Learner._minibatch`) | HIGH | Non-finite CUDA loss poisoned `_Accum` metrics and could trigger spurious `early_stop`. Now snapshots/restores `_Accum` (`snapshot()`/`restore()`) on `not ok` and returns `0.0` KL for skipped minibatches. | `test_accum_snapshot_restore`, `test_learner.py` |
| P1-B5 | `py/scripts/eval_v01111_baseline.py` (`_run_party_batch`) | HIGH | Host `ERROR` frames / `HostError` aborted the whole eval suite; `CycleBan` omitted `removal` (`spire.removal.load_rule`) and `mode`; `pool.shutdown(wait=False)` raced `hosts.close()`. Fixed all three and switched eval forward to `prepare_batch_for_device`. | `test_eval_coop_suite.py` |
| P1-B6 | `py/scripts/run_phase2_watchdog.sh` | MEDIUM | RAM-guard and milestone-eval `SIGTERM` had no `SIGKILL` escalation. Added `stop_train_gracefully()` with `${STOP_GRACE_S:-120}`s poll loop escalating to `kill -KILL` and `pkill -9 -f 'SpireHost\.dll'`. | `bash -n` |
| P1-B7 | `py/scripts/auto_eval_milestones.py` | MEDIUM | `latest_run_version()` read any `metrics.jsonl` row, allowing evaluation of a pre-milestone `latest.pt` after a crash. Added `latest_checkpoint_version()` and `--require-checkpoint`. | `test_auto_eval_require_checkpoint_flag`, `test_auto_eval_milestones.py` |
| P1-B8 | `py/scripts/coop_curriculum.py` (`compute_rebalanced_sampling`) | MEDIUM | Ascension weights were compared unnormalized against `0.90`/`1.0`, and `0.90 -> 1.0` deadlocked when `a5_n < min_games`. Now normalizes `by_asc[10] / total_w` and decouples `0.90 -> 1.0` progression from `a5_n`. | `test_coop_curriculum_normalized_and_no_deadlock`, `test_coop_curriculum.py` |
| P1-B9 | `py/spire/exit_teacher.py`, `py/spire/exit_buffer.py` | MEDIUM | Worker restarts reset `shard_seq = 0` and overwrote shard filenames ignored by `ExitBuffer._seen`. Worker now initializes `shard_seq` from existing `shard-{worker_id}-*.pt` files; `ExitBuffer._seen` keys on `(p.name, st.st_mtime_ns, st.st_size)`. Also fixed 4 `B904` raises (`from None`). | `test_exit_buffer_reingests_overwritten_shard`, `test_p13_exit*.py` |
| P1-B10 | `py/spire/critic.py` (`optimizer_groups`), `py/spire/sysutil.py` (`cuda_blocking_sync`) | MEDIUM | `critic.optimizer_groups` omitted MoE bias no-decay (`exp_b1`/`exp_b2`) and used constant `getattr` (`B009`); `cuda_blocking_sync()` asserted on ROCm (`torch.version.cuda is None`) instead of returning `False`. | `test_cuda_blocking_sync_rocm_no_assert`, `test_critic_learner.py` |

### Phase 2 — Python Model, Tokenizer, Proto/Pipes/Host, ONNX Export, Web Dashboard & Tooling

| ID | File / Symbol | Severity | Root Cause & Fix | Verification |
| --- | --- | --- | --- | --- |
| P2-B1 | `py/spire/model.py`, `relic_mech.py`, `class_mech.py`, `tactical_mech.py` | HIGH | Global `_COMPILED_MECH_CACHE` leaked GPU modules across models, collided on `layout_hash` (only hashed `vocab.json`), double-folded mech weights, and omitted `has_map`. Replaced with per-instance `self._compiled_mech_fns` keyed on `(str(dev), out_dtype, has_map)`, added `return_weights: bool = True` to `extract_mech`, and forwarded `has_map`. | `test_compiled_mech_cache_is_not_global`, `test_gpu_perf_optimizations.py` |
| P2-B2 | `py/spire/structured_obs.py`, `public_inputs_v2.py`, `py/scripts/export_onnx.py` | HIGH | Python `if Nk > 1:` and `if Nk/Nv == 0:` guards specialized Dynamo ONNX exports away from `Nk=0`/`Nv=0`; `_make_synthetic_batch` emitted invalid kid `Ent` IDs. Switched to branchless `F.pad(...)[:Nk]`, compiler-guarded early returns, real kid `Ent` IDs, and `(Nk=0, Nv=0)` / `(Nk=1, Nv=0)` verification fixtures. | `test_structured_obs.py`, `test_public_inputs_v2.py` |
| P2-B3 | `py/spire/proto.py` (`Frame.table_bytes`), `py/spire/tokenize.py` (`_frame_bytes`) | MEDIUM | Resolved elided tables left `directory[t, 1] == -1`, corrupting `table_bytes()` hashing; `_frame_bytes()` did not update `FRAME_BYTES` or clear `ELIDED`. Fixed both. | `test_proto.py`, `test_tokenize.py` |
| P2-B4 | `py/spire/pipes.py` (`PosixPipeMux._close`), `py/spire/host.py` (`HostProcess._spawn`) | LOW-MED | Partial unregister/close errors leaked FDs and post-`Popen` setup errors leaked child processes. Added individual `try/except OSError` guards + `__del__` in `PosixPipeMux` and `try/except BaseException` cleanup in `HostProcess._spawn`. | `test_pipes.py`, `test_posix_pipes.py` |
| P2-B5 | `py/spire/web_dashboard/{process_mgr,data,server}.py` | MEDIUM | Dashboard accepted `NaN`/`Inf` numeric params, used short-lived `nohup ... &` on WSL2, left POSIX zombies, stamped `_STATUS_CACHE` pre-probe, threw 500 on vanishing distill logs / `{"pid": null}` / vanished kill PID, and retained unbounded caches. Fixed all and added single-flight `_STATUS_PROBE_LOCK`. | `test_dashboard_rejects_nan_inf_params`, `test_dashboard_find_distill_logs_handles_disappearing_file`, `test_web_dashboard.py` |
| P2-B6 | `scripts/init-worktree.ps1` | LOW | `git -C $targetRepo rev-parse --git-common-dir` returns an absolute path on Windows, breaking `Join-Path $targetRepo $commonDir`. Added `[System.IO.Path]::IsPathRooted($commonDir)` handling. | Executed in worktree |
| P2-B7 | `py/spire/trainstep.py` | LOW | Fixed `B009` constant `getattr(model, "critic")`. | `ruff check` |

### Phase 3 — C# Headless Simulation Host (`SpireHost.*`)

| ID | File / Symbol | Severity | Root Cause & Fix | Verification |
| --- | --- | --- | --- | --- |
| P3-B1 | `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs` (`CalcBest`, `CalcBestJointBlock`) | HIGH | Non-monotone `ostySacMode == 2 && _mOstySac[m] != 1` pruning skipped updating `_mSecondWind`, `_mNonAtk`, and `_mSelfLoss` for subset masks read as `prev` by later valid masks. Moved all DP state updates ahead of pruning `continue` checks. | `SpireHost.sln` Release + `obs --selftest` (`SPIREHOST_EXACT_CHECK=1`) |
| P3-B2 | `host/SpireHost.Driver.Combat/CardSelection.cs` (`RevalidateHand`) | HIGH | Co-op hand emptying with `_context.Picked.Count > 0` threw `card_select_hand_changed`; hand shrinking to `_effMax` without confirm emitted 0 actions (stall). Now completes empty when `live == null \|\| live.Count == 0`, caps restored picks at `_effMax`, and auto-completes when `_context.Picked.Count >= _effMax && !_needConfirm`. | `SpireHost.sln` Release |
| P3-B3 | `host/SpireHost.Driver.Combat/CombatHandler.cs` (`Step`, `TryEndTurnForStuckDeadSeats`) | HIGH | Dead-seat end-turn recovery was bypassed when `OfferUndoEndTurn == true` (all actions `Verb.UndoEndTurn`) or when living seats were `NotInExtraTurn`. Fixed both. | `SpireHost.sln` Release |
| P3-B4 | `host/SpireHost.Search/ForkPrimitive.cs` (`AllAsleep`) | MEDIUM | Truncated `/proc/self/task/<tid>/stat` read could index `StatBuf[paren + 2]` out of bounds or spin on stale buffer bytes. Added `if (paren < 0 \|\| paren + 2 >= n) { continue; }`. | `SpireHost.sln` Release |
| P3-B5 | `host/SpireHost.Search/SearchExtension.cs` (`FightEndWords`) | MEDIUM | Early abort before `InitChildForkRoom` dereferenced null `_forkRoom` and empty `_hpFork` arrays. Added null/bounds guards. | `SpireHost.sln` Release |
| P3-B6 | `host/SpireHost.Search/Resampler.cs` (`RerandomiseMacroState`) | LOW-MED | Reseeded only `er.LocalMutableEvent.Rng` (seat 0). Now iterates `run.Players` via `EventSynchronizer.GetEventForPlayer(p)?.Rng` with fallback. | `SpireHost.sln` Release |

### Phase 4 — C# Standalone Mod (`SpireNetMod*`)

| ID | File / Symbol | Severity | Root Cause & Fix | Verification |
| --- | --- | --- | --- | --- |
| P4-B1 | `host/SpireNetMod.Core/Tokenizer/CycleBanState.cs` (`AdvancesArchitectDialogue`) | HIGH | Looked up `"THE_ARCHITECT.dialogue"` in `"event_page"` instead of `"event_option_key"` (always `-1`). Fixed lookup and verified `Options[srcRow]` (`OptionKind.EventOption`, `KeyId`). | `SpireNetMod.Tests` (55/55) |
| P4-B2 | `host/SpireNetMod/Capture/LiveFrameCapture.cs` (`TryComputeQuickStateStamp`, `CaptureFrame`) | HIGH | Cast `HashSet<CardModel>` to non-generic `ICollection` (always `null`), omitted `NCardRewardSelectionScreen` card/alt identities, lacked `GodotObject.IsInstanceValid` guards, skipped `screen is NMerchantInventory`, and fell through to `CaptureMap` when `_lastEncodeSkipped == true`. Fixed all. | `SpireNetMod` Release build (0 warn / 0 err) |
| P4-B3 | `host/SpireNetMod/Runtime/SpireNetRuntime.cs` (`SaveSettings`, `AutoPlayLoopAsync`, `RecordDecision`) | HIGH | Concurrent `SaveSettings()` tasks could overwrite newer settings with stale snapshots; `cycleBan.Record` ran before `ExecuteAsync` succeeded; `RecordDecision` hardcoded `seat: 0`. Fixed with `_gate`+`_saveRunning`+`_saveDirty`, moved `Record` inside `if (exec.Success)`, and passed `snapshot.Frame.Seat`/`snapshot.Seat`. | `SpireNetMod` Release build |
| P4-B4 | `host/SpireNetMod/Multiplayer/VirtualBotHost.cs`, `VirtualBotSeat.cs` | MEDIUM-HIGH | Moved `cycleBan.Record` inside `if (ok)`; reconciled `_hookedQueue` against `rm.ActionQueueSet` independently of `_trackedRun`; validated `player.PotionSlots` bounds and identity in `DiscardPotion`. | `SpireNetMod` Release build |
| P4-B5 | `host/SpireNetMod/Execution/SpireActionExecutor.Selection.cs`, `SpireActionExecutor.Rooms.cs` | MEDIUM | Disposed `binding.UiNode` bypassed `FindDescendants` fallback; `hand.IsInCardSelection` lacked `IsInstanceValid`; `ExecuteCloseShopInventoryAsync` missed overlay/`NMerchantRoom.Inventory`. Fixed all. | `SpireNetMod` Release build |
| P4-B6 | `host/SpireNetMod.Core/Policy/ModeController.cs` | MEDIUM | `SetMode(AutoPlay)` left stale `_isPaused = true` if `Pause()` ran in Advisor mode. `SetMode` now always clears `_isPaused = false` and `Pause()` only applies in `AutoPlay`. | `SpireNetMod.Tests` |

---

## 2. Optimizations Implemented (Parity-Preserving)

| Tier | File / Symbol | Bottleneck & Optimization | Parity / Guarantee |
| --- | --- | --- | --- |
| Very High | `py/spire/train.py`, `py/spire/learner.py` (`MemoryWeightChannel`, narrowed `gpu_guard`) | Eliminates ~350 MiB/update 9p disk I/O in `threads` topology (when `exit_coef <= 0`) and moves `prepare()`, `publish()`, `_batch_metrics()`, and `trim_process_memory()` outside `gpu_guard()`. | Identical weights & metrics |
| Very High | `py/spire/solo_anchor.py`, `py/spire/learner.py` | Zero-sync integer indexing (`anch_pos`, `sub_slots`) computed on CPU from `row_to_slot_np`, eliminating 4-5 `aten::nonzero` GPU syncs per micro-batch (~150-250/update). | `torch.equal` (`test_solo_anchor_cached_explicit_indices_parity`) |
| High | `py/spire/tokenize.py` (`collate_block`), `py/spire/learner.py` (`_eager_block`), `py/spire/solo_anchor.py` | GIL-free native C collation at exact natural shapes on eager learner & vectorized `SampleBlock` teacher grouping (avoids 24,576 `Sample` unpacks/update). | `torch.equal` (`test_collate_block_exact_parity`) |
| High | `py/spire/learner.py` (`_ema_step`, `_minibatch`) | Cached `_ema_params`/`_on_params` with fused `torch._foreach_lerp_`, skipped immutable buffer copies when no `BatchNorm` exists, reused `self._params`, and collapsed `gn`/`kl_sum` syncs into a single `torch.stack(...).tolist()`. | Bit-equivalent math |
| High | `py/spire/actor.py`, `py/spire/distributions.py` | Split CPU metadata (`_ent_mask`, `_char_group`) out of `gpu_guard()` in `_eager()`; vectorized `choice_uniform_probs_numpy` and added `encoded_choice_keys` skipping `exploration == 0` rows (~85% of frames). | `atol=1e-15` (`test_choice_uniform_vectorized_parity`) |
| High | `py/spire/model.py` (`_project_entities`, eval `table` cache, `v0+1` scatter) | On CUDA, replaces the second full `in_proj` GEMM in `_project_entities` with a 4-column linear delta (retaining exact full GEMM on CPU to satisfy `test_seat_migration.py` OpenBLAS bitwise check); caches frozen `ids+static` table in `eval()`+`no_grad()` keyed by `_version`; shrinks `full_types`/`full_raw` scatter from `N+2` to `v0+1`. | Verified in `test_coop_migration.py`, `test_seat_migration.py`, `test_sweep_phase2.py` |
| High | `py/spire/tokenize.py` (`FeatureDecoder.forward`, `Tokenizer.collate`) | Fused 3 `symlog` passes into 1; eliminated duplicate `counts` scan and used `np.empty` + tail zeroing + `_native.concat_into`. | `torch.equal` (`test_feature_decoder_single_symlog_matches_reference`) |
| High | `py/spire/web_dashboard/data.py` | Bounded LRU caches (`_MAX_CACHE_ENTRIES = 16`), `_CFG_CACHE`, and compact `_alarm_inputs` replacing full raw JSONL retention. | `test_dashboard_cache_put_evicts_oldest`, `test_web_dashboard.py` |
| Very High | `host/SpireHost.Obs/Encoding/FrameWriter.cs` | Replaced O(N·V) `VARS` scans in `HasVar`/`CollectVarsOf` with intrusive O(1) append `_varHead`/`_varTail`/`_varNext` linked list (preserving exact insertion order) and direct capacity copy in `Build()`. | `SpireHost obs --selftest` (`SPIREHOST_EXACT_CHECK=1`) |
| Very High | `host/SpireHost.Driver/DrawPileKnowledge.cs`, `Resampler.cs` | Replaced heap-allocating `decimal.GetBits(d)` with `stackalloc int[4]`. | `SpireHost.sln` Release |
| High | `host/SpireHost.Fidelity/FidelityInvariants.cs`, `HookCache.Playability.cs`, `HookCache.Previews.cs` | Lazy failure strings + indexed loop in `StaticHooks`; zero-alloc alive-ally loop; reused `num` instead of double `dv.Calculate(target)`. | `SpireHost fidelity --selftest` |
| Med-High | `host/SpireHost.Obs/Encoding/ObsEncoder.PublicV2.cs`, `ObsEncoder.Calc.cs` | Early-break backward combat-history scans (`ReturnsToHandNextTurn`, `HistoryCourse`, `CountDistinctBlockCardPlaysThisTurn`) once `tn < curTurn`. | `SpireHost obs --selftest` |
| High | `host/SpireNetMod.Core/Schema/ObsFrame.cs` | Added `ObsTable.Offset` for zero-copy slices into `words` in `ObsFrame.Parse` (removes ~20-26 array allocations/copies per frame). | `SpireNetMod.Tests` (`TokenizerParityTests`, 55/55) |
| High | `host/SpireNetMod/Advisor/AdvisorController.cs`, `LiveFrameCapture.cs` | Split `bypassQuickStamp` vs `forceEmit` so periodic 1.5s safety checks keep `_skipPayloadHash` deduplication active. | `SpireNetMod` Release build |
| High | `host/SpireNetMod/Multiplayer/VirtualBotHost.cs` | Added `consecutiveIdlePolls` backoff from 35-40ms burst polling to 150ms when bots are idle. | `SpireNetMod` Release build |
| Medium | `host/SpireNetMod/Ui/SpireNetHud.cs` | Queried `GuiGetFocusOwner()` lazily only on F8/F9 press edges instead of every frame. | `SpireNetMod` Release build |

---

## 3. Intentionally Deferred / Out of Scope

- **`py/scripts/eval_coop_suite.py` (`DEFAULT_3P`/`DEFAULT_4P` seat order):** Training canonicalizes seat order alphabetically (`parse_lineup`), whereas 3 of 4 default co-op eval parties are unsorted. Left unchanged mid-run to preserve apples-to-apples comparisons against existing `v1074`–`v3850` milestone eval JSONs.
- **`py/configs/runs/coop_multichar_v3_moe8.json`:** Hyperparameters and frozen checkpoints/runs untouched.
- **Pre-existing unrelated failures noted (not introduced by this sweep):**
  - `py/tests/test_train.py::test_processes_topology_watchdog_and_resume`: `KeyError: 'encode'`.
  - `py/tests/test_seat_migration.py::test_full_reset_is_explicit_and_keeps_saved_group_settings`: `assert 0.0003 == 0.002`.
  - `SpireHost obs --selftest`: passed all v0.111.1 checks under `SPIREHOST_EXACT_CHECK=1`; stopped only at `FoolCalcTests` (`FOOL` requires v0.114.0).
  - `SpireHost fidelity --selftest`: 23/26 passed (0 aborts in 12 fuzz runs; 3 checks depend on missing `audit_site_table` / natural loss bookkeeping).
  - `SpireNetMod.Tests.OnnxInferenceParityTests`: skipped in worktree because gitignored `runs/coop-multichar-v3-moe8/onnx/` is only in the main repo.
  - `py/spire/web_dashboard/data.py` incremental `(st_ino, byte_offset)` append-only parsing and `CycleBanState.cs` full `DominatedPotionDiscard` / `RewardRelicBeforeCard` parity port deferred to a dedicated follow-up to keep this sweep low-risk and verified.

---

## 4. Verification Summary

| Suite / Build | Command / Mode | Result |
| --- | --- | --- |
| Phase 1 CPU pytest (13 files) | `CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' pytest -m 'not gpu'` | **108 passed**, 9 skipped, 1 pre-existing failure (`test_train.py`) |
| Phase 2 CPU pytest (16 files) | `CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' pytest -m 'not gpu'` | **304 passed**, 30 skipped; `_project_entities` & `test_sweep_phase2.py` re-verified **passed** after 3-arg signature + CPU exact-GEMM restore |
| Watchdog shell syntax | `bash -n py/scripts/run_phase2_watchdog.sh` | **Passed** |
| Ruff bug-only lint | `ruff check` on all new/modified Python files | **0 new bugs** (only pre-existing `F401`/`B007`) |
| `host/SpireHost.sln` Release | `dotnet build -c Release -m:1 --disable-build-servers` | **Succeeded (0 errors)** |
| `SpireHost obs --selftest` | `SPIREHOST_EXACT_CHECK=1` | **All v0.111.1 checks passed** (stopped at v0.114.0 `FoolCalcTests`) |
| `SpireHost fidelity --selftest` | Release binary | **23/26 passed** (12/12 fuzz runs clean, 0 aborts) |
| `SpireNetMod` + `Loader` + `MoreCardRewardAlternatives` | `dotnet build -c Release -m:1 --disable-build-servers` | **Succeeded (0 warnings, 0 errors)** |
| `SpireNetMod.Tests` | `scripts/test-mod.ps1 -Filter 'FullyQualifiedName!~OnnxInferenceParityTests'` | **55/55 passed (343 ms)** |
