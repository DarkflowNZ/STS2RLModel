# STS2RLModel Bug Hunt & Fix Report

> **Remediation status:** All **56** findings (`2 CRITICAL`, `11 HIGH`, `22 MEDIUM`, `21 LOW`) have been fixed using TDD (minimal failing repro test → confirmed failure → minimal root-cause fix → verified passing with zero regressions). See **Section 8: Fix Verification Summary** below for the complete status table, repro test references, and diff summaries.

Read-only audit performed across 5 logical modules covering Python training/RL, Python model/tokenizer/IPC/ONNX, C# headless simulation host & observation encoding, standalone mod runtime/execution/multiplayer, and mod core inference/tokenizer + web dashboard.

## 1. Audit Scope & Module Plan

| # | Module | Scope | Failure Modes Checked |
| --- | --- | --- | --- |
| 1 | Python RL Training, Learner, Actor & Watchdog | `py/spire/train.py`, `learner.py`, `trainstep.py`, `actor.py`, `rollout.py`, `rewards.py`, `critic.py`, `solo_anchor.py`, `exit_buffer.py`, `exit_teacher.py`, `replica.py`, `temperature.py`, `cycle.py`, `_gpu_lock.py`, `sysutil.py`, `py/scripts/run_phase2_watchdog.sh`, `coop_curriculum.py`, `watch_training.py` | Silent exceptions, GPU lock/weight-sync/checkpoint races, numerical/RL edge cases, resource leaks |
| 2 | Python Model, Tokenizer, Schema, IPC & ONNX Export | `py/spire/model.py`, `tokenize.py`, `structured_obs.py`, `public_inputs_v2.py`, `pubv2_rms.py`, `schema.py`, `proto.py`, `ipc.py`, `host.py`, `pipes.py`, `vocab.py`, `native_batch.py`, `distributions.py`, `seat_switch.py`, `py/scripts/export_onnx.py`, `dump_golden_parity.py` | Schema/tokenizer/model/ONNX parity (`char_experts` MoE, `public_inputs_v2`, masks, hashes), empty/out-of-range/truncated IPC edge cases, pipe/buffer/subprocess leaks |
| 3 | C# Headless Simulation Host, Drivers & Obs Encoding | `host/SpireHost/`, `SpireHost.Core/`, `SpireHost.Driver/`, `SpireHost.Driver.Combat/`, `SpireHost.Driver.Events/`, `SpireHost.Driver.Rooms/`, `SpireHost.Obs/` | Softlocks, dead seats, empty choice lists, silent catch-alls, static/RNG leaks, obs/action-mask mismatches, undisposed resources |
| 4 | Standalone Mod Runtime, Execution, Capture & Multiplayer | `host/SpireNetMod/` (`Advisor/`, `Capture/`, `Execution/`, `Multiplayer/`, `Runtime/`, `Ui/`), `host/SpireNetMod.Loader/` | Main-thread vs. background-thread races, Harmony/`AssemblyLoadContext` edge cases, Virtual Bots/co-op stuck states, silent catches, leaked signals/nodes/timers |
| 5 | Mod Core Inference/Tokenizer & Web Dashboard | `host/SpireNetMod.Core/` (`Config/`, `Diagnostics/`, `Inference/`, `Policy/`, `Schema/`, `Tokenizer/`), `py/spire/web_dashboard/` (`data.py`, `process_mgr.py`, `server.py`) | C#/Python tokenizer/policy/ONNX parity, NaN/zero-mask softmax, reload disposal races, subprocess leaks, path traversal/CSRF, concurrent log read races |

> **Coverage note:** All production files in the listed scopes—including the full 6,127 lines of `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs` (see Section 7)—have been audited read-only.

## 2. Severity Summary

| Severity | Initial Audit | `ObsEncoder.Calc.cs` Follow-Up | Total |
| --- | ---: | ---: | ---: |
| `CRITICAL` | 2 | 0 | **2** |
| `HIGH` | 9 | 2 | **11** |
| `MEDIUM` | 17 | 5 | **22** |
| `LOW` | 18 | 3 | **21** |
| **Total** | **46** | **10** | **56** |

---

## 3. CRITICAL Findings

### C-1. `SpireNet._decision_acting_seat_col` reads `G.TREASURE_PHASE` instead of `G.ACTING_SEAT`, breaking `char_experts` MoE routing in co-op
- **Severity:** `CRITICAL`
- **Module:** Module 2 (Python Model, Tokenizer, Schema, IPC & ONNX Export)
- **File / Lines:** `py/spire/model.py:635-641` (used at `py/spire/model.py:764`); layout defined at `py/spire/tokenize.py:306-310`
- **Trigger / Repro:** Any model with `char_experts > 0` (including the active run `coop-multichar-v3-moe8`) evaluating any multi-seat (`cond[:, 1] > 1`) decision where seat != 0 is acting, or any decision inside a Treasure room.
- **Actual vs. Expected:**
  - `SpireNet.__init__` sets `self._decision_acting_seat_col` to the index of `G.ACTING_SEAT` in `layout.specs[Ent.DECISION].ids`, which is **9**.
  - However, `Id("prompt_source", "@")` at index 4 of `SPECS[Ent.DECISION].ids` is a derived string column, so `TokenLayout.__init__` omits it from `slot_cols[Ent.DECISION]` and appends it after all numeric columns.
  - In `batch["raw"]`, `G.ACTING_SEAT` is therefore at slot **8**, while slot **9** is **`G.TREASURE_PHASE`** (`0` outside Treasure rooms, `1`/`2` inside).
  - At `py/spire/model.py:764`, `dec_acting_seat` always evaluates to `-1` outside Treasure rooms (routing **all** co-op seats' tokens through seat 0's character expert) and `0`/`1` inside Treasure rooms regardless of the acting seat.
  - For comparison, `py/spire/public_inputs_v2.py:133` does this correctly via `layout.slot(Ent.DECISION, G.ACTING_SEAT)`.
- **Proposed Minimal Fix:** Replace lines 635–641 with:
  ```python
  self._decision_acting_seat_col = layout.slot(Ent.DECISION, G.ACTING_SEAT)
  ```

### C-2. Shared single-slot `InferenceWorker` silently drops callbacks, permanently deadlocking `AutoPlayLoopAsync` and `VirtualBotHost`
- **Severity:** `CRITICAL`
- **Module:** Module 4 (Standalone Mod Runtime, Execution, Capture & Multiplayer)
- **File / Lines:**
  - `host/SpireNetMod.Core/Inference/InferenceWorker.cs:51-70` (`Submit`) and `112-133` (`Dispose`)
  - `host/SpireNetMod/Runtime/SpireNetRuntime.cs:834-865` (`InferAsync`)
  - `host/SpireNetMod/Multiplayer/VirtualBotHost.cs:783-811` (`InferAsync`)
- **Trigger / Repro:**
  1. Co-op + Auto-Play (or Co-op + Advisor): `AutoPlayLoopAsync`, `AdvisorController`, and `VirtualBotHost` all submit to the same `InferenceWorker` instance.
  2. Model hot-swap / reload (`SelectModel` → `TryLoadModel` → `DisposeInference`) while `AutoPlayLoopAsync` or `VirtualBotHost.StepSeatAsync` is awaiting `InferAsync`.
- **Actual vs. Expected:** `InferenceWorker` has only a single `_pending` slot. When a second request overwrites `_pending`, or when `Dispose()` sets `_pending = null`, the overwritten/discarded `WorkItem.Callback` is **never invoked**. Because both `InferAsync` helpers return a `TaskCompletionSource<InferenceResult?>` with no timeout (and broken cancellation; see **H-3**), the awaiting loop **hangs permanently** for the rest of the session instead of completing with `null` or retrying.
- **Proposed Minimal Fix:** Invoke the dropped item's callback with `(item.Generation, null, null)` (or an `OperationCanceledException`) when overwriting `_pending` in `Submit()` and clearing `_pending` in `Dispose()`; add a bounded timeout to both `InferAsync` helpers.

---

## 4. HIGH Findings

### H-1. Watchdog `SIGTERM` kills `spire.train` ungracefully (no final checkpoint, orphaned hosts)
- **Severity:** `HIGH`
- **Module:** Module 1 (Python RL Training, Learner, Actor & Watchdog)
- **File / Lines:** `py/spire/train.py:2457` (and `py/scripts/run_phase2_watchdog.sh:183, 189`)
- **Trigger / Repro:** Watchdog hits the RAM guard (`MemAvailable < 2500 MiB`) or auto GPU eval pause and sends `kill -TERM "$TRAIN_PID"`.
- **Actual vs. Expected:** `Supervisor.run()` only registers `signal.SIGINT`, not `signal.SIGTERM`. Default `SIGTERM` terminates `spire.train` immediately without running `finally`: up to `checkpoint_interval_s = 180s` of progress is lost on every recycle/eval pause, `train_state.json` and the `"stop"` event are never flushed, and `SpireHost.dll` children are orphaned until `pkill -9`. Expected: `SIGTERM` sets `self.stop_reason` for a clean shutdown and final checkpoint save.
- **Proposed Minimal Fix:** Register `signal.signal(signal.SIGTERM, self._on_sigint)` alongside `SIGINT` in `Supervisor.run()` and restore it in `finally`.

### H-2. `SPIRE_GPU_LOCK=1` does not guard CUDA-graph inference launches in `threads` topology
- **Severity:** `HIGH`
- **Module:** Module 1 (Python RL Training, Learner, Actor & Watchdog)
- **File / Lines:** `py/spire/actor.py:811-840` (`TorchPolicy._launch`), `919-943` (`_launch_encoded`), `953-965` (`finish`)
- **Trigger / Repro:** Running `topology="threads"` with `SPIRE_GPU_LOCK=1` and `actor.use_graphs=True` (the default; currently mitigated in `coop-multichar-v3-moe8` only because `use_graphs: false`).
- **Actual vs. Expected:** Only `_eager`, `refresh`, and `_poll_once` acquire `gpu_guard()`. CUDA-graph `runner.run` / `runner.run_packed` launches, device-to-host copies, and `handle.event.synchronize()` execute without holding `_gpu_lock._LOCK`, allowing concurrent GPU submission with `learner.update()` and defeating WSL2 ROCDXG single-queue serialization.
- **Proposed Minimal Fix:** Acquire `gpu_guard(sync_cuda=False)` around the CUDA-graph launch and event-wait sections in `_launch`, `_launch_encoded`, and `finish`, or assert `not (use_graphs and topology == "threads" and SPIRE_GPU_LOCK=1)`.

### H-3. `CancellationTokenRegistration` immediately disposed in non-`async` `InferAsync` helpers (cancellation never fires)
- **Severity:** `HIGH`
- **Module:** Module 4 (Standalone Mod Runtime, Execution, Capture & Multiplayer)
- **File / Lines:** `host/SpireNetMod/Runtime/SpireNetRuntime.cs:845`; `host/SpireNetMod/Multiplayer/VirtualBotHost.cs:791`
- **Trigger / Repro:** Shutdown (`SpireNetRuntime.Shutdown()` / `VirtualBotHost.Stop()`) while `AutoPlayLoopAsync` or `VirtualBotHost.StepSeatAsync` is awaiting `InferAsync`.
- **Actual vs. Expected:** Both methods are non-`async` and return `tcs.Task` directly, so `using var reg = ct.Register(() => tcs.TrySetCanceled(ct));` disposes the registration immediately on return **before** the caller awaits `tcs.Task`. Canceling `ct` never cancels `tcs`, causing `Shutdown()` / `Stop()`'s `_loopTask?.Wait(1500)` to stall and leave the loop running concurrently with `DisposeInference()`.
- **Proposed Minimal Fix:** Dispose `reg` inside a completion continuation (`tcs.Task.ContinueWith(_ => reg.Dispose(), CancellationToken.None, TaskContinuationOptions.ExecuteSynchronously, TaskScheduler.Default)`) or make `InferAsync` `async` and `await tcs.Task.ConfigureAwait(false)`.

### H-4. `CaptureMerchantRoom` mutates `_lastOpenedShop` before the shop is actually opened
- **Severity:** `HIGH`
- **Module:** Module 4 (Standalone Mod Runtime, Execution, Capture & Multiplayer)
- **File / Lines:** `host/SpireNetMod/Capture/LiveFrameCapture.Screens.cs:778-787`
- **Trigger / Repro:** Entering a Merchant Room in Advisor mode before opening the shop, or in Auto-Play mode when `EncodeAndValidate` returns `null` or `ExecuteOpenShopInventoryAsync` fails/times out.
- **Actual vs. Expected:** `CaptureMerchantRoom` sets `_lastOpenedShop = key` as a side effect of capturing a frame, **before** the shop inventory is opened. On the next poll (120–300 ms later), `alreadyOpened` is `true`, so Advisor immediately switches from recommending `Open Shop` to `Leave Shop`, and Auto-Play permanently skips the shop for that floor after a single dropped/failed open attempt.
- **Proposed Minimal Fix:** Only record `_lastOpenedShop` when the shop inventory is actually observed open (`CaptureMerchantInventory` already does this at line 824), or in `ExecuteOpenShopInventoryAsync` after `inv.IsOpen` becomes `true`.

### H-5. `PosixPipeMux._read` does not handle `BlockingIOError` / `OSError` on non-blocking stdout pipe
- **Severity:** `HIGH`
- **Module:** Module 2 (Python Model, Tokenizer, Schema, IPC & ONNX Export)
- **File / Lines:** `py/spire/pipes.py:569` (non-blocking fd set at line 552)
- **Trigger / Repro:** Linux `epoll` transport receives a spurious wakeup (`EAGAIN`/`EWOULDBLOCK`) or peer reset (`ECONNRESET`/`EIO`) on a host's stdout pipe.
- **Actual vs. Expected:** `os.readv` raises an uncaught `BlockingIOError` or `OSError`, crashing the actor thread instead of returning on `BlockingIOError` or calling `self._fail(conn, e)` on `OSError`.
- **Proposed Minimal Fix:** Wrap `os.readv` in `try: ... except BlockingIOError: return except OSError as e: self._fail(conn, e); return`.

### H-6. Cross-origin CSRF → RCE on Web Dashboard state-changing POST endpoints
- **Severity:** `HIGH`
- **Module:** Module 5 (Mod Core Inference/Tokenizer & Web Dashboard)
- **File / Lines:** `py/spire/web_dashboard/server.py:43-58, 228-293`; `py/spire/web_dashboard/process_mgr.py:79-110, 290-308, 355-362, 429-437`
- **Trigger / Repro:** While the dashboard listens on `127.0.0.1:8765`, any external webpage sends a simple cross-origin `POST` with `Content-Type: text/plain` (no CORS preflight) and a JSON body.
- **Actual vs. Expected:** `_read_json_body()` never checks `Content-Type: application/json`, and `do_POST` has no `Origin`, `Referer`, `Host`, or CSRF token validation. An external site can `POST /api/settings` to set `wsl_python` to an arbitrary executable (or `wsl_distro` to arbitrary flags) and then `POST /api/control/launch-ppo` or `/api/control/launch-distill` (or `kill`, `configs/save`, `sampling`).
- **Proposed Minimal Fix:** Validate `Host` against allowed local addresses, enforce `Origin` matches `Host` (when present) and `Content-Type: application/json` in `do_POST` / `_read_json_body()`, and consider a per-process CSRF token injected into `index.html`.

### H-7. `CycleBanState.cs` reward-relic masking diverges severely from Python (`py/spire/cycle.py`)
- **Severity:** `HIGH`
- **Module:** Module 5 (Mod Core Inference/Tokenizer & Web Dashboard)
- **File / Lines:** `host/SpireNetMod.Core/Tokenizer/CycleBanState.cs:76-80, 371-416` vs. `py/spire/cycle.py:25-32, 102-177`
- **Trigger / Repro:** Any `Kind.Reward` screen containing a relic or card reward.
- **Actual vs. Expected:**
  1. **Wrong relic list:** C# `RewardRelicBeforeCardNames` contains 11 relics (`MOLTEN_EGG`, `TOXIC_EGG`, `FROZEN_EGG`, `LIZARD_TAIL`, `OMAMORI`, `DARKSTONE_PERIAPT`, `CERAMIC_FISH`, `MINION_BLASTER`, `PAELS_HORN`, `LEAD_PAPERWEIGHT`, `TINY_MAILBOX`), missing Python's `BOOK_OF_FIVE_RINGS`, `LUCKY_FYSH`, and `FRESNEL_LENS` and erroneously including non-card-add relics (`LIZARD_TAIL`, `TINY_MAILBOX`).
  2. **Missing gold-relic masking:** Python masks `Gold` rewards when `BOWLER_HAT` or `DRAGON_FRUIT` is unclaimed (unless `ECTOPLASM` is owned); C# does not.
  3. **Missing eligibility checks:** C# `RewardRelicBeforeCardRows` does not check `ItemZone.OFFER` (already-owned relics can falsely trigger), `OptionFlag.LOCKED | OptionFlag.WAS_CHOSEN`, or whether a legal `CHOOSE_OPTION` action actually claims that relic.
- **Proposed Minimal Fix:** Sync `RewardRelicBeforeCardNames` (and add gold-relic/Ectoplasm logic) with `py/spire/cycle.py`, and filter relic rows by `ItemZone.OFFER`, unblocked option flags, and existence of a legal claiming `CHOOSE_OPTION` action.

### H-8. `CycleBanState.cs` missing `Kind.Map`, `all_banned` guard, and `THE_ARCHITECT` dialogue break
- **Severity:** `HIGH`
- **Module:** Module 5 (Mod Core Inference/Tokenizer & Web Dashboard)
- **File / Lines:** `host/SpireNetMod.Core/Tokenizer/CycleBanState.cs:60-71, 318-341, 354-368` vs. `py/spire/cycle.py:407-408, 651-656, 668-680, 686-718`
- **Trigger / Repro:**
  - Any `Kind.Map` menu loop.
  - Any screen where `core.Count == sample.NActions` (`allBanned == true`).
  - Any `THE_ARCHITECT` event dialogue advance while holding a potion.
  - Any `CardSelect` `DECK_ENCHANT` prompt with `SEL_MAX > 1 && SEL_COUNT < SEL_MAX` for `SHARP`/`ADROIT`, or where `CANCEL` is the sole action.
- **Actual vs. Expected:**
  1. `MenuKinds` omits `Kind.Map`.
  2. Lines 318–323 write `ActiveBans` and `sample.History` even when `allBanned == true` (Python skips both via `if merged and not all_banned:`).
  3. `Record()` omits `_advances_architect_dialogue` (`THE_ARCHITECT` / `THE_ARCHITECT.dialogue`), causing false cycle-bans.
  4. `AddCancelRows()` lacks the `rows.Count < acts.Rows` guard and omits early `CONFIRM_SELECTION` masking on beneficial multi-select `DECK_ENCHANT`.
- **Proposed Minimal Fix:** Add `Kind.Map` to `MenuKinds`, guard ban/history writes with `if (core.Count > 0 && !allBanned)`, clear path on `THE_ARCHITECT.dialogue` in `Record()`, and port the guards/beneficial-enchant logic in `AddCancelRows()`.

### H-9. `ActionSampler.Select` produces `NaN` / all-zero probabilities and returns action `0` on all-masked or non-finite logits
- **Severity:** `HIGH`
- **Module:** Module 5 (Mod Core Inference/Tokenizer & Web Dashboard)
- **File / Lines:** `host/SpireNetMod.Core/Inference/ActionSampler.cs:66-130`
- **Trigger / Repro:** ONNX output contains all `-Infinity`, any `+Infinity`, or any `NaN` in the first `nActions` logits (or `bannedActions` leaves only non-finite logits).
- **Actual vs. Expected:**
  - All `-Infinity`: `maxLogit` stays `-Infinity`, `sum == 0.0`, `probs` is all `0f`, and `argmax` silently returns `0` (potentially illegal/banned).
  - Any `NaN` or `+Infinity`: `MathF.Exp((masked[i] - maxLogit) * invTemp)` produces `NaN` (`+Inf - +Inf = NaN`), `probs` contains `NaN`, and `all.Sort` floats `NaN` to `TopK[0]`.
- **Proposed Minimal Fix:** Skip `!float.IsFinite(masked[i])` when computing `maxLogit` and `exp`, and if no finite unbanned logit exists (or `sum <= 0.0` / `!double.IsFinite(sum)`), fall back to a uniform distribution over allowed indices (or fail safely).

---

## 5. MEDIUM Findings

### M-1. `learner.heartbeat_s` is silently ignored in `threads` topology
- **Severity:** `MEDIUM`
- **Module:** Module 1
- **File / Lines:** `py/spire/train.py:2656, 2673-2677` (compare `_run_processes` at `2580-2584`)
- **Trigger / Repro:** Active run `coop-multichar-v3-moe8` (`topology: "threads"`, `learner.heartbeat_s: 1800.0`) experiences a hung/deadlocked learner thread so `lbeat.value` stops advancing.
- **Actual vs. Expected:** `_run_threads()` creates `lbeat = Beat()` and passes it to `learner_main`, which updates it, but the supervisor loop never checks `time.time() - lbeat.value > cfg.learner.heartbeat_s`. The process hangs indefinitely instead of exiting with code `1` and writing `FAILED.json`.
- **Proposed Minimal Fix:** Add the same heartbeat timeout check inside `_run_threads()`'s supervisor loop; when exceeded, set `self.stop_reason`, call `stop.set()`, and return `1`.

### M-2. `coop_curriculum.py` crashes on a single torn/partial JSONL line
- **Severity:** `MEDIUM`
- **Module:** Module 1
- **File / Lines:** `py/scripts/coop_curriculum.py:32-41` (`newest_train_row`)
- **Trigger / Repro:** `metrics.jsonl` ends with a partially written `"kind": "train"` line during concurrent write or unclean exit.
- **Actual vs. Expected:** `newest_train_row()` calls `json.loads(line)` with no exception handling, crashing the curriculum loop instead of skipping backwards to the previous valid row (unlike `py/scripts/watch_training.py:60-64`).
- **Proposed Minimal Fix:** Catch `json.JSONDecodeError` and `continue` to the previous line.

### M-3. `PosixPipeMux.open` leaks 4 pipe fds (and leaves stale `_conns` entry) on failure
- **Severity:** `MEDIUM`
- **Module:** Module 2
- **File / Lines:** `py/spire/pipes.py:550-558`
- **Trigger / Repro:** `os.set_blocking(out_r, False)` or `self._ep.register(out_r, self._in)` raises an exception.
- **Actual vs. Expected:** `out_r`, `out_w`, `in_r`, and `in_w` are never closed, and if `self._ep.register` fails, `out_r` remains in `self._conns`.
- **Proposed Minimal Fix:** Close the created pipe fds and pop `out_r` from `self._conns` in an `except BaseException:` block before re-raising.

### M-4. `HostProcess.__init__` leaks `mux` ref and stderr `RotatingFileHandler` if `_spawn()` raises
- **Severity:** `MEDIUM`
- **Module:** Module 2
- **File / Lines:** `py/spire/host.py:645-647, 663-664, 699-711`
- **Trigger / Repro:** `subprocess.Popen` raises `OSError` during initial host startup (raising `HostUnrecoverable` out of `__init__`).
- **Actual vs. Expected:** Because `__init__` never completes, callers cannot invoke `close()`. `self.mux.acquire()` is never matched with `release()`, and `self._handler` remains attached and open on `self._logger`.
- **Proposed Minimal Fix:** Wrap `self._spawn()` in `try ... except BaseException:` to call `self.mux.release()` (if set) and remove/close `self._handler` before re-raising.

### M-5. Stale row-mapping buffers not cleared per frame in `ObsEncoder`
- **Severity:** `MEDIUM`
- **Module:** Module 3
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.cs:169-185` (`Begin`); `host/SpireHost.Obs/Encoding/ObsEncoder.Actions.cs:65-72, 79-80` (`SourceRow`)
- **Trigger / Repro:** Any `SelectCard`, `PickOfferCard`, or `CrystalClick` action whose `s.Index` is `< buffer.Length` but `>=` the current frame's actual option/cell count.
- **Actual vs. Expected:** `Begin()` resets `_seatCreatureRow` and `_potionRow` to `-1`, but never resets `_choiceRow`, `_offerCardRow`, or `_cellRow`. `SourceRow()` bounds-checks against the reused array capacity rather than the current frame's row count, returning a stale index instead of `-1` and skipping `Stats.UnmappedActionRefs`.
- **Proposed Minimal Fix:** Add `Array.Fill(_choiceRow, -1); Array.Fill(_offerCardRow, -1); Array.Fill(_cellRow, -1);` in `ObsEncoder.Begin()`, and/or bounds-check against the current frame's row count in `SourceRow()`.

### M-6. `FrameWriter.Build` omits tables 25 & 26 from the `publicInputsV2 == false` guard
- **Severity:** `MEDIUM`
- **Module:** Module 3
- **File / Lines:** `host/SpireHost.Obs/Encoding/FrameWriter.cs:555-558`
- **Trigger / Repro:** Calling `AddPubMapNodeOdds(...)` or `AddPubParentMenu(...)` and then `Build(..., publicInputsV2: false)`.
- **Actual vs. Expected:** Line 555 omits `_pubMapNodeOddsRows` and `_pubParentMenuRows`, silently dropping staged rows instead of throwing `InvalidOperationException` like tables 21–24.
- **Proposed Minimal Fix:** Include `| _pubMapNodeOddsRows | _pubParentMenuRows` in the guard bitmask.

### M-7. Missing `act >= 0` lower-bound check before indexing `MapPointHistory[act]`
- **Severity:** `MEDIUM`
- **Module:** Module 3
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Map.cs:55`
- **Trigger / Repro:** Encoding a visited/current `Unknown` map node when `run.CurrentActIndex < 0`.
- **Actual vs. Expected:** Checks `act < history.Count` without `act >= 0` (unlike `ObsEncoder.PublicV2.cs:357`), throwing `ArgumentOutOfRangeException` on `-1`.
- **Proposed Minimal Fix:** Change `act < history.Count` to `act >= 0 && act < history.Count`.

### M-8. Unchecked `branches[0]` access on empty `RandomBranchState.States`
- **Severity:** `MEDIUM`
- **Module:** Module 3
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Forecast.cs:213-222`
- **Trigger / Repro:** A `RandomBranchState` whose `States` list is empty (`sum == 0`).
- **Actual vs. Expected:** Indexes `branches[0].stateId` directly, throwing `ArgumentOutOfRangeException` instead of a contextual `InvalidOperationException`.
- **Proposed Minimal Fix:** Guard `if (branches.Count == 0) throw new InvalidOperationException("forecast: empty random branch state " + rnd.Id);` before the `sum == 0` check.

### M-9. `SpireNetHud.Uninstall()` and `AdvisorHighlighter.Uninstall()` skip teardown off the main thread
- **Severity:** `MEDIUM`
- **Module:** Module 4
- **File / Lines:** `host/SpireNetMod/Ui/SpireNetHud.cs:71-79`; `host/SpireNetMod/Advisor/AdvisorHighlighter.cs:33-43`; called from `host/SpireNetMod/ModEntry.cs:108-120`
- **Trigger / Repro:** `ModBootstrap.Shutdown()` runs from `AppDomain.CurrentDomain.ProcessExit` or `DomainUnload` off the Godot main thread (`GameThread.IsCurrentThread == false`).
- **Actual vs. Expected:** Both `Uninstall()` methods silently skip `inst.TearDown()`, never unsubscribing `_tree.ProcessFrame -= OnProcessFrame` and never calling `_layer.QueueFree()`.
- **Proposed Minimal Fix:** Marshal `inst.TearDown()` onto the game thread via `GameThread.InvokeAsync(inst.TearDown)` when `!GameThread.IsCurrentThread`.

### M-10. `OnRewardsBeforeLeavingRoom` repeatedly targets `stack[^1]` instead of iterating distinct reward sets
- **Severity:** `MEDIUM`
- **Module:** Module 4
- **File / Lines:** `host/SpireNetMod/Multiplayer/VirtualBotHost.cs:351-364`
- **Trigger / Repro:** Host leaves a room while a virtual bot has 2+ reward sets on `state.rewardsStack` and `SendMessageToAllHandlers` does not pop `rewardsStack` synchronously.
- **Actual vs. Expected:** Every iteration reads `stack[^1]` and emits `RewardSetSkippedMessage` for the same `set.Id`, leaving lower reward sets unskipped.
- **Proposed Minimal Fix:** Snapshot distinct set IDs from `stack.Count - 1` down to `0` and send `RewardSetSkippedMessage` once per set ID.

### M-11. `OnnxInferenceBackend` ignores `Manifest.InputNames` and never supplies `ban_card_ids`
- **Severity:** `MEDIUM`
- **Module:** Module 5
- **File / Lines:** `host/SpireNetMod.Core/Inference/OnnxInferenceBackend.cs:68-81` vs. `py/scripts/export_onnx.py:295-296`
- **Trigger / Repro:** Loading an ONNX model exported from a checkpoint where `net.ban_cond_proj is not None`.
- **Actual vs. Expected:** `export_onnx.py` appends `"ban_card_ids"` as a 12th input, but `OnnxInferenceBackend.Infer` hardcodes only the 11 base inputs and fails at `_session.Run(inputs)` with a missing-input runtime error.
- **Proposed Minimal Fix:** Validate `Manifest.InputNames` in the constructor (fail fast with a clear message on unsupported inputs) or wire `ban_card_ids` into `CollatedBatch` and `Infer`.

### M-12. `InferenceWorker.Dispose()` can crash process with uncaught `ObjectDisposedException` on slow inference
- **Severity:** `MEDIUM`
- **Module:** Module 5
- **File / Lines:** `host/SpireNetMod.Core/Inference/InferenceWorker.cs:77-79, 117-128`
- **Trigger / Repro:** `_backend.Infer(...)` takes longer than 2000 ms when `InferenceWorker.Dispose()` is called.
- **Actual vs. Expected:** `_thread.Join(2000)` returns while `_thread` is still inside `Infer`, then `_signal.Dispose()` disposes the `AutoResetEvent`. When `Infer` finishes, `RunLoop` calls `_signal.WaitOne()` and throws an uncaught `ObjectDisposedException` on the background thread, terminating the .NET process.
- **Proposed Minimal Fix:** Only dispose `_signal` if `_thread.Join(2000)` returns `true` (and check `_stopping` before `_signal.WaitOne()` / catch `ObjectDisposedException` in `RunLoop`).

### M-13. `process_mgr.py:kill_process` allows substring-matching non-training processes (including the dashboard itself)
- **Severity:** `MEDIUM`
- **Module:** Module 5
- **File / Lines:** `py/spire/web_dashboard/process_mgr.py:23, 443-478`
- **Trigger / Repro:** `POST /api/control/kill` with the PID of a process whose command line contains `spire.train`, `distill_multichar.py`, or `run_phase2_watchdog.sh` as an argument (e.g., `grep`, `cat`, `less`, or the dashboard itself).
- **Actual vs. Expected:** Unlike `_parse_ps_and_mem`, `kill_process` does not exclude `web_dashboard`, `sh -c ps`, or `grep `. Additionally, if the PID does not exist, `ps -p {pid_i}` raises `CalledProcessError` → HTTP 500 instead of 404.
- **Proposed Minimal Fix:** Apply the same exclusion filter (or match argv tokens rather than raw substring) and map `CalledProcessError` from `ps` to `FileNotFoundError` (404).

### M-14. Concurrent write race on fixed `.tmp` path in `web_dashboard` and `SettingsStore.cs`
- **Severity:** `MEDIUM`
- **Module:** Module 5
- **File / Lines:** `py/spire/web_dashboard/data.py:131-135`; `py/spire/web_dashboard/process_mgr.py:104-109`; `host/SpireNetMod.Core/Config/SettingsStore.cs:40-52`
- **Trigger / Repro:** Concurrent POST requests in `ThreadingHTTPServer` saving the same config, `sampling.json`, or `.dashboard_settings.json` (or concurrent `SettingsStore.Save` calls in C#).
- **Actual vs. Expected:** Writers share a fixed `<path>.tmp` filename, so one writer can overwrite or replace the other's temp file mid-write (causing corruption or `FileNotFoundError`).
- **Proposed Minimal Fix:** Use `tempfile.NamedTemporaryFile(dir=path.parent, delete=False)` in Python and a unique GUID suffix or lock in `SettingsStore.Save`.

### M-15. `data.py:_read_jsonl` silently swallows `OSError` and caches empty/partial parses
- **Severity:** `MEDIUM`
- **Module:** Module 5
- **File / Lines:** `py/spire/web_dashboard/data.py:80-97, 488-495, 664-665`
- **Trigger / Repro:** Transient `OSError` (e.g., OneDrive sync lock) or mid-line flush while `load_ppo_run` reads `metrics.jsonl`.
- **Actual vs. Expected:** `_read_jsonl` catches `OSError` and returns `[]`, and `load_ppo_run` caches that empty result under the pre-read `(st_mtime_ns, st_size)` signature—serving an empty dashboard until the file changes again.
- **Proposed Minimal Fix:** Let `OSError` propagate (or return a sentinel to skip caching) and only populate `_PPO_CACHE` when the read succeeded and the trailing `stat()` still matches `sig`.

### M-16. `data.py:load_ppo_run` raises `TypeError` (HTTP 500) on `null` `"lo"` in `outcomes`
- **Severity:** `MEDIUM`
- **Module:** Module 5
- **File / Lines:** `py/spire/web_dashboard/data.py:712-716`
- **Trigger / Repro:** `metrics.jsonl` contains an outcome record with `{"n": 1, "lo": null}`.
- **Actual vs. Expected:** `o.get("lo", 0)` returns `None`, so `float(None)` raises `TypeError` → HTTP 500.
- **Proposed Minimal Fix:** Use `float(o.get("lo") or 0.0)` and `float(best_train["lo"] or 0.0)`.

### M-17. Unscoped file reads in `/api/distill` & `/api/logs/tail`, and unscoped write target in `build_distill_args`
- **Severity:** `MEDIUM`
- **Module:** Module 5
- **File / Lines:** `py/spire/web_dashboard/server.py:180-185, 200-210`; `py/spire/web_dashboard/data.py:1327-1340`; `py/spire/web_dashboard/process_mgr.py:368-370`
- **Trigger / Repro:**
  - `GET /api/logs/tail?file=<run>/config.json` or `GET /api/distill?file=.dashboard_settings.json`
  - `POST /api/control/launch-distill` with `"out": "py/spire/web_dashboard/server.py"`
- **Actual vs. Expected:** `server.py` / `data.py` do not check `_is_log_file(p)`, allowing arbitrary non-log files under `runs/` to be read. `build_distill_args` uses `resolve_under(repo, out_rel)`, allowing distill output to target any file in the repo instead of restricting to `checkpoints/` or `runs/` `.pt` files.
- **Proposed Minimal Fix:** Require `_is_log_file(p)` (or `.log`/`.out`/`.jsonl`) on log/distill read endpoints, and restrict `out_rel` to `checkpoints/` (or `runs/`) with a `.pt` suffix.

---

## 6. LOW Findings

### L-1. Eager `_minibatch` diagnostic accumulators not rolled back on skipped non-finite minibatch
- **Module:** Module 1 | **File / Lines:** `py/spire/learner.py:2229-2263`
- **Trigger:** Multi-microbatch minibatch where an earlier microbatch is finite and a later one triggers `if not torch.isfinite(loss): ok = False; break`.
- **Actual vs. Expected:** Gradients are cleared and `acc.skipped += 1`, but in-place updates to `_fw_acc`, `_anchor_acc`, `_kick_acc`, and `_rules_acc` remain committed, skewing logged metrics.
- **Proposed Minimal Fix:** Accumulate per-minibatch sums into temporary tensors and `.add_()` into the learner accumulators only when `ok` is `True`.

### L-2. `export_onnx.py` synthetic batch checks class attribute instead of instance attribute for acting seat column
- **Module:** Module 2 | **File / Lines:** `py/scripts/export_onnx.py:130`
- **Trigger:** Exporting/verifying ONNX without `--verify-frames` (synthetic fallback path).
- **Actual vs. Expected:** `hasattr(spire_model.SpireNet, "_decision_acting_seat_col")` is always `False` (it is an instance attribute), so `0` is written to raw slot `1` (`G.COMBAT_SIDE`) instead of `tok.layout.slot(Ent.DECISION, G.ACTING_SEAT)`.
- **Proposed Minimal Fix:** Write `raw[1, tok.layout.slot(Ent.DECISION, G.ACTING_SEAT)] = 0`.

### L-3. `dump_golden_parity.py` omits `ban_card_ids` when `random_ban_input` is enabled
- **Module:** Module 2 | **File / Lines:** `py/scripts/dump_golden_parity.py:155-169`
- **Trigger:** Dumping golden parity fixtures from a checkpoint with `model.random_ban_input=True`.
- **Actual vs. Expected:** Only the 11 base tensors are serialized into `case_*.expected.json`; `ban_card_ids` is omitted.
- **Proposed Minimal Fix:** Conditionally include `"ban_card_ids_i16_b64"` when `"ban_card_ids"` is in `batch` and record it in `index.json`.

### L-4. `ShmRing.close()` is not idempotent
- **Module:** Module 2 | **File / Lines:** `py/spire/ipc.py:330-335`
- **Trigger:** Calling `ring.close()` twice (e.g., error cleanup followed by `finally`).
- **Actual vs. Expected:** Second call raises `AttributeError` on `del self.ctr`.
- **Proposed Minimal Fix:** Guard with `if not hasattr(self, "ctr"): return` at the top of `close()`.

### L-5. `_default_command()` silently swallows malformed `real_host.toml` errors
- **Module:** Module 2 | **File / Lines:** `py/spire/host.py:494-498`
- **Trigger:** `py/configs/real_host.toml` exists with invalid TOML, unknown keys, or placeholders.
- **Actual vs. Expected:** `except (OSError, ValueError, KeyError): return ()` discards the error and produces a misleading `"no host command"` error.
- **Proposed Minimal Fix:** Catch only `FileNotFoundError` to return `()`, allowing malformed-config errors to propagate or log.

### L-6. `Catalog.entry()` does not clamp negative `level` to `0`
- **Module:** Module 2 | **File / Lines:** `py/spire/vocab.py:236`
- **Trigger:** Calling `catalog.entry("card", card_id, level=-1)`.
- **Actual vs. Expected:** `e[min(level, len(e) - 1)]` evaluates to `e[-1]`, returning the highest upgrade level instead of level `0`.
- **Proposed Minimal Fix:** Use `e[max(0, min(level, len(e) - 1))]`.

### L-7. Binary frame loaders silently stop on truncated/zero-length records
- **Module:** Module 2 | **File / Lines:** `py/scripts/export_onnx.py:183-184`; `py/scripts/dump_golden_parity.py:37-38`
- **Trigger:** Input `.bin` frame file ends with length `0` or a truncated payload.
- **Actual vs. Expected:** Both functions silently `break` and return a partial prefix of frames.
- **Proposed Minimal Fix:** Raise `ValueError` on `length == 0 or pos + length > len(data)` (or log a warning).

### L-8. Silent catch-all swallows exceptions during deck `SourceModel` inference
- **Module:** Module 3 | **File / Lines:** `host/SpireHost.Driver.Combat/SelectionCapture.cs:497-500`
- **Trigger:** Any exception while inspecting stack trace or `EventSynchronizer.GetEventForPlayer(player)` in `InferDeckSourceModel`.
- **Actual vs. Expected:** Bare `catch {}` silently returns `null`, degrading `GLOBAL[PromptSourceCat/Id]` to unknown with no counter or log.
- **Proposed Minimal Fix:** Narrow the catch or increment a diagnostic counter / log once.

### L-9. Fragile fallback iterating `Dictionary<PotionModel, CardType>` by index in `TheFutureOfPotions`
- **Module:** Module 3 | **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Options.cs:367-377`
- **Trigger:** `TryGetFutureOfPotionsCardType` when `fop.Owner == null` or `b.Index` exceeds `fop.Owner.Potions`.
- **Actual vs. Expected:** Falls back to indexing `fop._cardTypes` by enumeration order, which is not guaranteed to match event button indices.
- **Proposed Minimal Fix:** Remove the unordered dictionary fallback and return `false` when `fop.Owner` lacks a potion at `b.Index`.

### L-10. Duplicate reset calls & dead code in `RunDriver.cs`
- **Module:** Module 3 | **File / Lines:** `host/SpireHost.Driver/RunDriver.cs:935-938, 1938-1949, 2061-2064`
- **Trigger:** `HandleCombatRestart`, `Teardown`, and `RecordActDomain`.
- **Actual vs. Expected:** `DrawPileKnowledgePatches.ResetTransientState(); ctx.DrawKnowledge.Clear();` is duplicated consecutively in both reset methods; `RecordActDomain` has an unconditional `return;` on line 1938 leaving lines 1939–1949 unreachable.
- **Proposed Minimal Fix:** Remove the duplicate calls and dead code block.

### L-11. Silent `catch {}` blocks hiding real errors in runtime/lobby paths
- **Module:** Module 4 | **File / Lines:** `host/SpireNetMod/Multiplayer/VirtualBotLobbyBridge.cs:54-56, 104-106`; `host/SpireNetMod/Runtime/SpireNetRuntime.cs:209-211, 666-668, 791-793`; `host/SpireNetMod/Multiplayer/VirtualBotHost.cs:513-516, 722-724`
- **Trigger:** Runtime exceptions in lobby checks, `TurboController` marshal, `CycleBan.Record`, or `SyncRosterOnGameThread`.
- **Actual vs. Expected:** Exceptions are swallowed silently with no log line.
- **Proposed Minimal Fix:** Log `ex.GetType().Name: ex.Message` at `Log.Warn` (throttled in hot loops).

### L-12. `SpireFrameTokenizer.cs` missing negative row/seat guards in `RefTarget` and `ACTION` relation wiring
- **Module:** Module 5 | **File / Lines:** `host/SpireNetMod.Core/Tokenizer/SpireFrameTokenizer.cs:663, 994-1002`
- **Trigger:** An action row with `seat == -1` or an entity referencing `table >= 0` with `row < 0`.
- **Actual vs. Expected:** `RefTarget` returns `b - 1` (aliasing an unrelated token) instead of `-1`; line 663 maps `seat == -1` to `bs - 1` (`DECISION`).
- **Proposed Minimal Fix:** Add `if (row < 0) return -1;` in `RefTarget` and `seat >= 0 && seat < seats.Rows` on line 663.

### L-13. `data.py:_wilson_interval` can raise `ValueError` on out-of-range `wins` / `games`
- **Module:** Module 5 | **File / Lines:** `py/spire/web_dashboard/data.py:120-128`
- **Trigger:** Evaluation JSON contains `wins > games` or `wins < 0`.
- **Actual vs. Expected:** `p * (1.0 - p)` can go negative, making the radicand negative and raising `ValueError: math domain error`.
- **Proposed Minimal Fix:** Clamp `p = max(0.0, min(1.0, wins / n))`.

### L-14. `data.py:save_sampling` does not validate `lineup_ascensions` elements
- **Module:** Module 5 | **File / Lines:** `py/spire/web_dashboard/data.py:1068-1072`
- **Trigger:** `POST /api/sampling` with malformed entries inside `lineup_ascensions`.
- **Actual vs. Expected:** Only `isinstance(la, list)` is checked; invalid nested structures are persisted to `sampling.json`.
- **Proposed Minimal Fix:** Validate each entry's shape and finite positive weights, matching `lineups` and `ascensions`.

### L-15. `data.py:list_ppo_runs` and `load_ppo_run` TOCTOU `exists()` before `stat()`
- **Module:** Module 5 | **File / Lines:** `py/spire/web_dashboard/data.py:324-326, 488-490`
- **Trigger:** `metrics.jsonl` is atomically removed/replaced between `exists()` and `stat()`.
- **Actual vs. Expected:** Unhandled `FileNotFoundError` / `OSError` propagates to HTTP 500.
- **Proposed Minimal Fix:** Call `stat()` inside `try ... except OSError:` directly.

### L-16. `CycleBanState.cs` ignores `mask_dominated_potion_discard`
- **Module:** Module 5 | **File / Lines:** `host/SpireNetMod.Core/Tokenizer/CycleBanState.cs:113-141`
- **Trigger:** Using `SpireNetMod.Core` with a checkpoint/config where `mask_dominated_potion_discard=True` (note: active `coop-multichar-v3-moe8` keeps it `false`).
- **Actual vs. Expected:** Dominated `DISCARD_POTION` actions are never masked.
- **Proposed Minimal Fix:** Port `dominated_potion_discard_rows` if compatibility with those checkpoints is required.

### L-17. `FrameRecorder.ReadBinaryFrames` unbounded allocation on corrupt length header
- **Module:** Module 5 | **File / Lines:** `host/SpireNetMod.Core/Diagnostics/FrameRecorder.cs:253-255`
- **Trigger:** Corrupted `frames_XXX.bin` with a huge 4-byte length prefix.
- **Actual vs. Expected:** `new byte[len]` throws `OutOfMemoryException` or `OverflowException` on `(int)len`.
- **Proposed Minimal Fix:** Reject `len > maxFrameBytes` (e.g., 64 MiB) with `InvalidDataException`.

### L-18. `data.py:parse_distill_log` drops iteration lines containing `nan` / `inf`
- **Module:** Module 5 | **File / Lines:** `py/spire/web_dashboard/data.py:23-28`
- **Trigger:** Distill log outputs `loss=nan` or `kl=inf`.
- **Actual vs. Expected:** `_DISTILL_ITER_RE` only matches `[\d.]+` (and `[\deE.+-]+` for `lr`), silently hiding diverged iterations on the dashboard.
- **Proposed Minimal Fix:** Allow `(?:[\d.]+|nan|inf)` (case-insensitive) in the regex or emit `None` for non-finite values.

---

## 7. Follow-Up Audit: `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs`

Full read-only audit across all 6,127 lines of `ObsEncoder.Calc.cs` (split into 4 slices: 1–1600, 1601–3500, 3501–4774, 4775–6127). Verified clean areas include `CalcResolve`/`CalcOptId` guards, `RouteMaxRows = 96` within the 128-bit `_rReachLo`/`_rReachHi` bitset, `_rChild[512]` explicit bounds check, `RouteInf`/`RoutePlus` overflow guard, `SchemaX1.CalcMaxItems = 12` knapsack/stackalloc bounds, and `CalcBest` subset DP initialization.

### CALC-H1. Shared `_ktShivDmgBuf` overwritten when multiple `KnifeTrap` cards are in hand
- **Severity:** `HIGH`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:3940-4023` (consumers at `5254-5257`, `5295`)
- **Trigger / Repro:** Hand holds ≥ 2 `KnifeTrap` cards with different per-Shiv damage (e.g., `KnifeTrap+` and unupgraded `KnifeTrap`), `Options.CalcClassTruthMisc && limits.MaxCards < int.MaxValue`, and ≥ 1 Shiv in the exhaust pile.
- **Actual vs. Expected:** Each `KnifeTrap` candidate overwrites the single shared `_ktShivDmgBuf[0..ktCnt-1]` array, so after the loop only the **last** `KnifeTrap`'s sorted Shiv damages remain. In `CalcBest`, earlier `KnifeTrap` candidates compute `allGenDmg` and re-add capped Shiv plays using the wrong card's damages (`KnifeTrap+` followed by `KnifeTrap` leaves phantom uncapped damage; `KnifeTrap` followed by `KnifeTrap+` over-subtracts and can corrupt `v` negative).
- **Proposed Minimal Fix:** Store KnifeTrap Shiv damage lists per candidate/paying item (e.g., an offset/slice per `i` in a resized buffer or per-`k` array of size `SchemaX1.CalcMaxItems`) instead of overwriting a single shared `_ktShivDmgBuf[0..]`.

### CALC-H2. `FoeFlag.Kill` is not gated by `Hook.ShouldDie` in the non-`guarded` branch
- **Severity:** `HIGH`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:3214-3255, 3306` (compare guarded branch at `3264`)
- **Trigger / Repro:** A non-`guarded` enemy whose `Hook.ShouldDie(_run, _cs, _cs._enemies[ei], out _)` returns `false` (death-prevention hook not covered by `guarded[]`), when reachable damage/poison/doom would bring HP `<= 0`.
- **Actual vs. Expected:** `canDie` is checked only when setting `_calcFoePhaseFlags[e]` (line `3229`), so `kill` still sets `FoeFlag.Kill` (line `3306`) even when `Hook.ShouldDie` returns `false`. The guarded branch immediately below (line `3264`) properly gates `kill = true` on `canDie`.
- **Proposed Minimal Fix:** Evaluate `canDie` before assigning `kill` / `killBeforeAct` (or clear both when `!canDie`).

### CALC-M1. `_ktShivDmgBuf` silently truncates at 64 exhausted Shivs while `ktNoBaseSum` sums all of them
- **Severity:** `MEDIUM`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:4003, 4009-4012` (consumers at `5254-5257`, `5295`)
- **Trigger / Repro:** Exhaust pile contains `> 64` Shiv cards, `KnifeTrap` targets `e`, and `Options.CalcClassTruthMisc && limits.MaxCards < int.MaxValue`.
- **Actual vs. Expected:** `ktNoBaseSum` accumulates every exhausted Shiv, but `_ktShivDmgBuf` stops writing at index `64` *before* sorting descending. In `CalcBest`, `allGenDmg` only subtracts `_kKtShivCount[k]` (64) entries, leaving all unrecorded Shivs permanently baked into `v` even when `limits.MaxCards` prevents playing them.
- **Proposed Minimal Fix:** Store the full list (dynamically growing/per-candidate buffer sized to `exhaust.Count`) or retain the top `min(limits.MaxCards, _ktShivDmgBuf.Length)` values and subtract the exact `ktNoBaseSum` when capping in `CalcBest`.

### CALC-M2. `maxTaintedPlays` hardcoded `+ 12` cap under-allocates `_taintedHitBuf` / `_taintedExtraDmgBuf` relative to `maxExtraPw`
- **Severity:** `MEDIUM`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:5459-5462, 5571, 5742, 5751`
- **Trigger / Repro:** `taintedActive == true` and `hasParticleWall == true` with a Tainted repeatable `ParticleWall` where `exPw * _kTaintedPlays[pwK] > 12` (e.g., 13–20 extra casts at `ReplayMult == 1`, or 7 casts at `ReplayMult == 2`).
- **Actual vs. Expected:** `maxTaintedPlays` adds a fixed `12` for `hasParticleWall` (line `5461`), while line `5742` allows `maxExtraPw` up to `20` and line `5751` multiplies by `_kTaintedPlays[pwK]`. `EvalCandidate` silently clamps `ti = Math.Min(taintedPlays, maxTaintedPlays)` (line `5571`), under-counting Tainted incoming/extra damage in `CalcBestJointBlock`.
- **Proposed Minimal Fix:** Compute the maximum `_kTaintedPlays[k]` across items with `_kParticleWall[k] && _kIsTainted[k]` and add `20 * maxPwTainted` to `maxTaintedPlays` (or cap `maxExtraPw` consistently).

### CALC-M3. Non-acting co-op seat unconditionally applies `sandpitEscapeLossMin` without checking killability
- **Severity:** `MEDIUM`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:2975-2978, 3000` (contrast with `3310-3322`)
- **Trigger / Repro:** Co-op combat against TheInsatiable with `SandpitPower` (`Amount <= 1`) targeting a non-acting seat (`emitFoe == false`) while the enemy can be killed before acting.
- **Actual vs. Expected:** For `emitFoe == true`, `TURN.HpLossMin` and `TurnFlag.LethalUnavoidable` are only patched with `sandpitEscapeLossMin` when `!allSandpitKillableBeforeAct`. For `emitFoe == false`, line `2975` unconditionally sets `lossMin = sandpitEscapeLossMin` and returns early at line `3000`.
- **Proposed Minimal Fix:** Leave `lossMin` unpatched when `emitFoe == false` until foe killability is known, or guard/document the conservative bound explicitly.

### CALC-M4. `FranticEscape` loop ignores `MaxSkills` and `FreeBitSkill`
- **Severity:** `MEDIUM`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:2930-2973`
- **Trigger / Repro:** Evaluating `FranticEscape` for `sandpitLethalNow` under a skill-play limit (`limits.MaxSkills < int.MaxValue`) or when a `FreeBitSkill` waiver applies (if `FranticEscape` is a Skill in v0.111.1).
- **Actual vs. Expected:** The loop decrements `baseLim.MaxCards` and checks `FreeBitAnyBoth`, `FreeBitAnyEng`, and `FreeBitEthereal`, but never decrements `baseLim.MaxSkills` or checks `FreeBitSkill`.
- **Proposed Minimal Fix:** When `cc.IsSkill`, check/decrement `baseLim.MaxSkills` (if `< int.MaxValue`) and add a `FreeBitSkill` waiver branch matching `FreeBitAnyEng`.

### CALC-M5. `BuildBlockCands` unconditionally folds 0-cost block cards into `bFreeSum`, disabling `RippleBasin` / reducing `CloakClasp`
- **Severity:** `MEDIUM`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:2656-2680` (consumed at `2761-2762, 2778-2779, 2793-2794`)
- **Trigger / Repro:** Hand holds a 0-cost block card passing `!mustOptimize` while `CloakClasp` is active (card block `< _cCloakClaspBlock`) or `RippleBasin` is active with `attacksPlayedTurn == 0` and the card is an Attack (card block `< _cRippleBasinBlock`).
- **Actual vs. Expected:** `bFreeCount++` unconditionally reduces `CloakClasp` block and `bFreeUsedAttack = true` unconditionally disables `RippleBasin` block in `SolveBlockBudget`. `Math.Min(bLossNow, ...)` protects against playing *no* cards, not against playing only higher-value/non-attack cards.
- **Proposed Minimal Fix:** Include `cloakClasp` and `(rippleBasin && attacksPlayedTurn == 0 && c.IsAttack)` in `mustOptimize`.

### CALC-L1. `CalcSimLoss` triggers `ThornsPower` and `ExplosivePower` after player is already dead
- **Severity:** `LOW`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:638-653`
- **Trigger / Repro:** `Options.UseThornsTruncCalc` enabled, `thorns > 0`, and multiple enemy attacks where an earlier hit already brings `totalLoss >= playerHp`, followed by a powered hit from a foe with `foeCanDie[sf] == true` (especially with `foeExplosive[sf] > 0`).
- **Actual vs. Expected:** The `BeforeDamageReceived` Thorns block at line `638` lacks `&& totalLoss < playerHp`, so Thorns recoil and `ExplosivePower` death damage continue to be applied after lethal damage, inflating `totalLoss` above `playerHp`.
- **Proposed Minimal Fix:** Add `&& totalLoss < playerHp` to the condition at line `638`.

### CALC-L2. `CalcCheck(toKill, 1, "FOE.TO_KILL")` can throw if a 0-HP, 0-block enemy is in `_calcFoes`
- **Severity:** `LOW`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:3104-3108`
- **Trigger / Repro:** An enemy row with `ehp == 0 && eBlock == 0` remains in `_calcFoes` (other loops in the method allow `ehp >= 0`).
- **Actual vs. Expected:** `toKill` is `0` (not `-1`), so `CalcCheck(0, 1, "FOE.TO_KILL")` throws.
- **Proposed Minimal Fix:** Guard with `ehp > 0` / `toKill > 0` or pass `lo: 0` if 0-HP enemies can legitimately appear.

### CALC-L3. Unreachable dead code after unconditional `continue;` in `Judgement` loop
- **Severity:** `LOW`
- **File / Lines:** `host/SpireHost.Obs/Encoding/ObsEncoder.Calc.cs:3055-3081`
- **Trigger / Repro:** Always (v0.111.1 has no `Judgement` card).
- **Actual vs. Expected:** Line `3056` executes `continue;` unconditionally, making lines `3057-3080` dead code (`judgementAffordableAlone` is always `false`).
- **Proposed Minimal Fix:** Remove the unreachable body or guard it cleanly behind a constant/option.

---

## 8. Fix Verification Summary (All 56 Findings — `FIXED`)

| ID | Status | Repro Test | Minimal Diff Summary |
| --- | --- | --- | --- |
| C-1 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_c1_decision_acting_seat_col_uses_slot_8_not_treasure_phase` | `py/spire/model.py`: replaced index scan with `layout.slot(Ent.DECISION, G.ACTING_SEAT)`. Also fixed matching off-by-one in `py/tests/test_char_experts_migration.py`. |
| C-2 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::C2_InferenceWorker_InvokesDroppedCallbacksOnOverwriteAndDispose`, `BugHuntModTests.cs::C2_H3_InferAsync_Helper_CancelsAndTimesOutProperly` | `InferenceWorker.cs`: invoke dropped callback with `(gen, null, null)` on overwrite/reject/dispose; `SpireNetRuntime.cs` & `VirtualBotHost.cs`: added 10s linked timeout & `async`/`await` in `InferAsync`. |
| H-1 | `FIXED` | `py/tests/test_bug_hunt_batch2.py::test_h1_supervisor_run_registers_and_restores_sigterm` | `py/spire/train.py`: register and restore `signal.SIGTERM` with `self._on_sigint` in `Supervisor.run()`. |
| H-2 | `FIXED` | `py/tests/test_bug_hunt_batch2.py::test_h2_torch_policy_graph_paths_use_gpu_guard` | `py/spire/actor.py`: wrap CUDA-graph launch/event-record in `_launch`, `_launch_encoded`, and `event.synchronize()` in `finish` with `gpu_guard(sync_cuda=False)`. |
| H-3 | `FIXED` | `host/SpireNetMod.Tests/BugHuntModTests.cs::C2_H3_InferAsync_Helper_CancelsAndTimesOutProperly` | `SpireNetRuntime.cs` & `VirtualBotHost.cs`: converted `InferAsync` to `async`/`await` so `using var reg` stays alive until task completion. |
| H-4 | `FIXED` | `host/SpireNetMod.Tests/BugHuntModTests.cs::H4_CaptureMerchantRoom_DoesNotMutateLastOpenedShopBeforeOpen` | `LiveFrameCapture.Screens.cs`: removed premature `_lastOpenedShop = key;` assignment before shop opens. |
| H-5 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_h5_posix_pipe_mux_read_handles_blocking_and_oserror` | `py/spire/pipes.py`: wrapped `os.readv` with `except BlockingIOError: return` and `except OSError as e: self._fail(conn, e); return`. |
| H-6 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_h6_server_rejects_cross_origin_and_non_json_post` | `py/spire/web_dashboard/server.py`: added `_check_same_origin()` (`Host`/`Origin`) and enforced `Content-Type: application/json` in `_read_json_body()`. |
| H-7 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::H7_CycleBan_RewardRelicListMatchesPython` | `CycleBanState.cs`: synced `RewardRelicBeforeCardNames`, added `BOWLER_HAT`/`DRAGON_FRUIT`/`ECTOPLASM` gold-relic masking, checked `ItemZone.Offer`, blocked option flags, and legal claiming `CHOOSE_OPTION`. |
| H-8 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::H8_CycleBan_IncludesMapKindAndRespectsAllBanned` | `CycleBanState.cs`: added `Kind.Map`, guarded `ActiveBans`/history writes with `!allBanned`, added `THE_ARCHITECT.dialogue` path reset, guarded `AddCancelRows` and added beneficial multi-select `DECK_ENCHANT` confirm masking. |
| H-9 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::H9_ActionSampler_HandlesAllNegInfAndNonFiniteLogits` | `ActionSampler.cs`: skipped non-finite logits in max/exp and fell back to uniform distribution over allowed indices when no finite sum exists. |
| M-1 | `FIXED` | `py/tests/test_bug_hunt_batch2.py::test_m1_supervisor_run_threads_enforces_learner_heartbeat` | `py/spire/train.py`: added `learner.heartbeat_s` stall check in `_run_threads()`. |
| M-2 | `FIXED` | `py/tests/test_bug_hunt_batch2.py::test_m2_coop_curriculum_skips_torn_jsonl_line` | `py/scripts/coop_curriculum.py`: catch `json.JSONDecodeError` and continue in `newest_train_row()`. |
| M-3 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_m3_posix_pipe_mux_open_cleans_up_fds_on_register_error` | `py/spire/pipes.py`: pop `_conns` and close all 4 pipe fds on exception in `PosixPipeMux.open()`. |
| M-4 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_m4_host_process_init_cleans_up_mux_and_handler_on_spawn_error` | `py/spire/host.py`: release `mux` and remove/close `_handler` in `except BaseException:` around `self._spawn()`. |
| M-5 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`M-5_ObsEncoder_Begin_ClearsChoiceOfferCellRows`) | `ObsEncoder.cs`: added `Array.Fill(..., -1)` for `_choiceRow`, `_offerCardRow`, and `_cellRow` in `Begin()`. |
| M-6 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`M-6_FrameWriter_Build_GuardsPubTables25And26`) | `FrameWriter.cs`: added `_pubMapNodeOddsRows | _pubParentMenuRows` to the `!publicInputsV2` guard. |
| M-7 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`M-7_ObsEncoder_Map_ChecksActLowerBound`) | `ObsEncoder.Map.cs`: added `act >= 0 &&` before `history[act]` access. |
| M-8 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`M-8_ObsEncoder_Forecast_EmptyRandomBranchGuard`) | `ObsEncoder.Forecast.cs`: throw `InvalidOperationException` when `branches.Count == 0`. |
| M-9 | `FIXED` | `host/SpireNetMod.Tests/BugHuntModTests.cs::M9_HudAndHighlighter_Uninstall_MarshalsOffGameThread` | `SpireNetHud.cs` & `AdvisorHighlighter.cs`: marshal `inst.TearDown()` via `GameThread.InvokeAsync` when off game thread. |
| M-10 | `FIXED` | `host/SpireNetMod.Tests/BugHuntModTests.cs::M10_OnRewardsBeforeLeavingRoom_SnapshotsDistinctSetIds` | `VirtualBotHost.cs`: snapshot distinct reward set IDs from top to bottom and send once per set ID. |
| M-11 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::M11_OnnxInferenceBackend_ChecksManifestInputNames` | `OnnxInferenceBackend.cs`: fail fast with `NotSupportedException` if `Manifest.InputNames` requires `ban_card_ids`. |
| M-12 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::M12_InferenceWorker_DisposeDoesNotDisposeSignalWhileThreadAlive` | `InferenceWorker.cs`: only dispose `_signal` when `_thread.Join(2000)` returns `true` and catch `ObjectDisposedException` on `_signal` wait/set. |
| M-13 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_m13_kill_process_rejects_non_training_and_missing_pid` | `py/spire/web_dashboard/process_mgr.py`: added `_is_killable_cmdline()` exclusion filter and mapped `CalledProcessError` to `FileNotFoundError`. |
| M-14 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_m14_python_atomic_writes_use_unique_temp_files`, `BugHuntCoreTests.cs::M14_SettingsStore_ConcurrentSavesDoNotCollideOnFixedTempFile` | `data.py` & `process_mgr.py`: use `tempfile.mkstemp`; `SettingsStore.cs`: lock + unique GUID `.tmp` filename. |
| M-15 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_m15_read_jsonl_oserror_does_not_poison_ppo_cache` | `py/spire/web_dashboard/data.py`: let `OSError` propagate out of `_read_jsonl()` instead of caching `[]`. |
| M-16 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_m16_load_ppo_run_handles_null_outcome_lo` | `py/spire/web_dashboard/data.py`: coerce `o.get("lo") or 0.0` and `best_train["lo"] or 0.0`. |
| M-17 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_m17_unscoped_log_reads_and_distill_out` | `server.py` & `data.py`: enforce `_is_log_file()` on `/api/distill` and `tail_log()`; `process_mgr.py`: restrict distill `out` to `.pt` under `checkpoints/` or `runs/`. |
| L-1 | `FIXED` | `py/tests/test_bug_hunt_batch2.py::test_l1_learner_minibatch_does_not_commit_aux_accs_on_nonfinite` | `py/spire/learner.py`: accumulate aux/diagnostic sums in temp tensors and `.add_()` only when `ok` is `True`. |
| L-2 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_l2_export_onnx_synthetic_batch_sets_acting_seat_slot` | `py/scripts/export_onnx.py`: write acting seat to `tok.layout.slot(spire_model.Ent.DECISION, G.ACTING_SEAT)`. |
| L-3 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_l3_dump_golden_parity_includes_ban_card_ids` | `py/scripts/dump_golden_parity.py`: include `ban_card_ids_i16_b64` when present and `has_ban_card_ids` in `index.json`. |
| L-4 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_l4_shm_ring_close_is_idempotent` | `py/spire/ipc.py`: guard `if not hasattr(self, "ctr"): return` in `ShmRing.close()`. |
| L-5 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_l5_default_command_propagates_malformed_toml` | `py/spire/host.py`: catch only `FileNotFoundError` in `_default_command()`. |
| L-6 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_l6_catalog_entry_clamps_negative_level` | `py/spire/vocab.py`: clamp `max(0, min(level, len(e) - 1))` in `Catalog.entry()`. |
| L-7 | `FIXED` | `py/tests/test_bug_hunt_batch1.py::test_l7_binary_frame_loaders_reject_zero_and_truncated` | `export_onnx.py` & `dump_golden_parity.py`: raise `ValueError` on zero-length or truncated frames. |
| L-8 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`L-8_SelectionCapture_InferDeckSourceModel_NotSilentCatch`) | `SelectionCapture.cs`: catch `Exception ex`, increment `_deckSourceInferErrors`, and log first error to stderr. |
| L-9 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`L-9_ObsEncoder_Options_NoUnorderedDictFallback`) | `ObsEncoder.Options.cs`: removed unordered dictionary index enumeration fallback in `TryGetFutureOfPotionsCardType`. |
| L-10 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`L-10_RunDriver_NoDuplicateResetCalls`) | `RunDriver.cs`: removed duplicate `DrawPileKnowledgePatches.ResetTransientState(); ctx.DrawKnowledge.Clear();` lines. |
| L-11 | `FIXED` | `host/SpireNetMod.Tests/BugHuntModTests.cs::L11_SilentCatchBlocks_LogWarnings` | `VirtualBotLobbyBridge.cs`, `SpireNetRuntime.cs`, `VirtualBotHost.cs`: replaced silent `catch {}` blocks with `Log.Warn(...)`. |
| L-12 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::L12_SpireFrameTokenizer_RefTargetAndSeatGuards` | `SpireFrameTokenizer.cs`: added `row < 0` check in `RefTarget` and `seat >= 0 && seat < seats.Rows` for action seat relation. |
| L-13 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_l13_wilson_interval_clamps_out_of_range` | `py/spire/web_dashboard/data.py`: clamped `p` to `[0.0, 1.0]` and radicand to `>= 0.0` in `_wilson_interval()`. |
| L-14 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_l14_save_sampling_validates_lineup_ascensions` | `py/spire/web_dashboard/data.py`: validated shape, ascension range, and positive finite weights in `lineup_ascensions`. |
| L-15 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_l15_list_and_load_ppo_run_handle_stat_toctou` | `py/spire/web_dashboard/data.py`: replaced `exists()` + `stat()` with `try: stat() except OSError:`. |
| L-16 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::L16_CycleBan_SupportsMaskDominatedPotionDiscardOption` | `CycleBanState.cs`: added optional `maskDominatedPotionDiscard` parameter and `DominatedPotionDiscardRows()`. |
| L-17 | `FIXED` | `host/SpireNetMod.Tests/BugHuntCoreTests.cs::L17_FrameRecorder_RejectsHugeCorruptLengthHeader` | `FrameRecorder.cs`: reject frame lengths `> 64 MiB` with `InvalidDataException` before allocating. |
| L-18 | `FIXED` | `py/tests/test_bug_hunt_batch3.py::test_l18_parse_distill_log_handles_nan_and_inf` | `py/spire/web_dashboard/data.py`: matched `nan`/`inf` in `_DISTILL_ITER_RE` and converted non-finite floats to `None`. |
| CALC-H1 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-H1_M1_KnifeTrap_PerCandidateDynamicBuffer`) | `ObsEncoder.Calc.cs`: stored per-candidate/item offsets in `_kKtShivOff[k]` so multiple `KnifeTrap` cards no longer overwrite index `0`. |
| CALC-H2 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-H2_NonGuarded_Kill_GatedByShouldDie`) | `ObsEncoder.Calc.cs`: gated `kill` and `killBeforeAct` in the non-guarded branch on `Hook.ShouldDie` (or prior `diesBeforeEnemyActsNow`/`diesToOrbAtEnd`). |
| CALC-M1 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-H1_M1_KnifeTrap_PerCandidateDynamicBuffer`) | `ObsEncoder.Calc.cs`: dynamically resized `_ktShivDmgBuf` via `Array.Resize` instead of truncating at 64 entries. |
| CALC-M2 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-M2_MaxTaintedPlays_ScalesWithParticleWall`) | `ObsEncoder.Calc.cs`: scaled `maxTaintedPlays += 20 * maxPwTainted` instead of fixed `+ 12`. |
| CALC-M3 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-M3_NonActingSeat_DoesNotUnconditionallyApplySandpitLoss`) | `ObsEncoder.Calc.cs`: removed unconditional `if (!emitFoe) { lossMin = sandpitEscapeLossMin; }`. |
| CALC-M4 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-M4_FranticEscape_RespectsMaxSkillsAndFreeBitSkill`) | `ObsEncoder.Calc.cs`: checked/decremented `baseLim.MaxSkills` and added `FreeBitSkill` (`FreeSkl`) waiver in `FranticEscape` loop. |
| CALC-M5 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-M5_BuildBlockCands_IncludesCloakClaspAndRippleBasin`) | `ObsEncoder.Calc.cs`: added `cloakClasp` and `(rippleBasin && attacksPlayedTurn == 0 && c.IsAttack)` to `mustOptimize`. |
| CALC-L1 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-L1_ThornsReflect_ChecksPlayerAlive`) | `ObsEncoder.Calc.cs`: added `&& totalLoss < playerHp` to `BeforeDamageReceived` Thorns condition. |
| CALC-L2 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-L2_FoeToKill_GuardsZeroHp`) | `ObsEncoder.Calc.cs`: changed `if (toKill != -1)` to `if (toKill > 0)`. |
| CALC-L3 | `FIXED` | `host/SpireHost.Obs/Tests/BugHuntObsTests.cs` (`CALC-L3_JudgementLoop_NoUnreachableCode`) | `ObsEncoder.Calc.cs`: removed unreachable `Judgement` loop body (eliminated `CS0162` warning on `ObsEncoder.Calc.cs`). |

### Verification Commands & Results
- **Python (WSL ROCm Python):** `test_bug_hunt_batch1.py`, `test_bug_hunt_batch2.py`, `test_bug_hunt_batch3.py`, `test_web_dashboard.py`, `test_char_experts_migration.py`, `test_coop_curriculum.py`, `test_fight_win_head.py` → **48 passed, 0 failed** (10.61s).
- **C# Mod Core & Runtime Tests:** `dotnet test host/SpireNetMod.Tests/SpireNetMod.Tests.csproj -c Release --no-restore -m:1 --disable-build-servers` → **38 passed, 0 failed** (2s).
- **C# Mod Build:** `dotnet build host/SpireNetMod/SpireNetMod.csproj -c Release --no-restore -m:1 --disable-build-servers -nodeReuse:false -p:UseSharedCompilation=false` → **0 warnings, 0 errors**.
- **C# SpireHost Build & Selftest:** `dotnet build host/SpireHost/SpireHost.csproj -c Release --no-restore -m:1 --disable-build-servers -nodeReuse:false -p:UseSharedCompilation=false` → **0 errors** (1 pre-existing warning in `ObsEncoder.Structured.cs`), `SpireHost.dll obs --selftest --cases bug_hunt,keys,vocab,audit` → **5/5 passed** (`bug_hunt`: all 16/16 checks passed).
- **Note on pre-existing v0.114.0 selftest cases:** `public_inputs_v2` (`fool-arrows`, `orb-explosive`, `wuppy`), `calc_insatiable` (`INSATIABLE_DOMINION_POWER`), and `calc_shiv` (expected v0.114.0 hashes `-2099757099` / `-1799481386`) failed only due to pre-existing v0.114.0 vs. v0.111.1 host/vocab mismatches; all `calc_shiv` numeric damage checks (`dr`, `blk`, `kill0`, `kill1`) matched without regression.
