# SpireNet Co-op PPO Handoff (`coop-multichar-v3-moe8`)

Last updated: `2026-12-27` (live training running cleanly past `v1206`; `resume_from` recycle bug fixed in `1b1b27a`/`8f00ef9`; hybrid sidecar + expanded LiveAdapter ready).

> For repo rules, generation boundaries, and checkpoint compatibility, see [AGENTS.md](AGENTS.md).
> For full change history and rationale behind the v3 upgrade, see [docs/IMPROVEMENTS_LOG_2026_12_26.md](docs/IMPROVEMENTS_LOG_2026_12_26.md).

## 1. Active Run State & Key Paths

- **Status:** `RUNNING` cleanly (watchdog PID `260,375`, train PID `374`, `SpireHost: 44/44`, `v1206` as of `2026-12-27 08:10`).
- **Progress so far:** `v1206` (`7.46M` decisions, `5,702` games, `errors.jsonl: 1` transient `HostTimeout` at `v1199` under CPU test contention; auto-recovered to `44/44`). Overnight RAM-guard recycle bug (`resume_from` pointing to seed) was fixed in `1b1b27a` + `8f00ef9` (`milestone_every_updates=250`, explicit `latest.pt` resume in watchdog, config guard test).
- **Hybrid sidecar & launcher:** `py/scripts/spirenet_sidecar.py` now supports hybrid mode (`--unified` + `--per-char`: `1p -> solo_specialist`, `>=2p`/unmapped -> `unified`), empty-body `POST /reload`, and `--watch-interval` hot-reload; launcher script at `scripts/start_spirenet_sidecar.ps1`. `slim_checkpoint.py` verified on `v3-moe8` (`681.8 MB -> 170.4 MB`).
- **LiveAdapter coverage:** `host/SpireHost.LiveAdapter/` (`LiveFrameAdapter.cs` + `LiveFrameAdapter.Screens.cs`, built Release 0 warnings/0 errors) now covers Combat, Map, `NRewardsScreen`, `NCardRewardSelectionScreen` (fail-closed on non-SKIP alts), `NChooseACardSelectionScreen`, and `NRestSiteRoom` (fail-closed on co-op `MEND`), all zero-Harmony and strictly read-only with `UnmappedActionRefs`/`ActionOrderViolations` checks.
- **Windows repo:** `c:\Users\ashlin\OneDrive\Documents\STS2RLModel`
- **WSL repo:** `/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel`
- **WSL Python (ROCm, RX 7900 XT):** `/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python`
- **Run directory:** `runs/coop-multichar-v3-moe8/`
- **Config:** `py/configs/runs/coop_multichar_v3_moe8.json`
- **Seed checkpoint:** `checkpoints/coop/coop_multichar_v3_moe8_seed.pt` (~682 MiB, migrated from `v2` `v1073`)
- **Latest checkpoint:** `runs/coop-multichar-v3-moe8/ckpt/latest.pt` (~682 MiB, `v1074`)
- **Greedy eval baseline:** `checkpoints/coop/v3_moe8_v1074_baseline.json` (`1p 46.2%` | `2p 33.3%` | `3p 75.0%` | `4p 50.0%`; `74%` of co-op losses at Act 3 double-boss `f45–46`; use as `--baseline` for `eval_coop_suite.py` & `analyze_coop_eval.py`)
- **Watchdog launcher:** `py/scripts/run_phase2_watchdog.sh`
- **Monitor (read-only):** `py/scripts/watch_training.py`
- **Optional curriculum helper:** `py/scripts/coop_curriculum.py`
- **Desktop launchers:** `Start_SpireNet_Training.cmd`, `Stop_SpireNet_Training.cmd`, `Watch_SpireNet_Training.cmd`, `Open_SpireNet_Dashboard.cmd`

## 2. What Is Enabled in `coop-multichar-v3-moe8`

1. **Architecture:** `19m` trunk + `char_experts=8, char_expert_ff=512` (acting-seat routed for co-op `seat_symmetry`), `fight_win_head=true` (`aux_fight_win=0.2`), `plan_slots=0`, `random_ban_input=false`, `seat_symmetry=true`.
2. **Solo KL anchoring:** `solo_anchor` (`pi_coef=0.05`, `v_coef=0.0`, `solo_only=true`) against 4/5 v0.111.1 solo specialists in `checkpoints/v01111/`:
   - `IRONCLAD-S49-v41954-ema.pt` (exact match)
   - `DEFECT-S48-v31332-ema.pt` (zero-init `public_inputs_v2` adapter in `solo_anchor.py`)
   - `NECROBINDER-S50-v43692-ema.pt` (exact match)
   - `REGENT-S58-v8515-ema.pt` (exact match)
   *(Note: `SILENT-S35v3-v133333-ema.pt` is now auto-adaptable via `SoloAnchorBank` — zero-init `structured_obs` + `public_inputs_v2` and draw-position masking — kept disabled for now to preserve the Silent vs. Necrobinder A/B signal. To enable 5/5 anchoring later, add `["SILENT", "checkpoints/v01111/SILENT-S35v3-v133333-ema.pt"]` to `solo_anchor.teachers` in `py/configs/runs/coop_multichar_v3_moe8.json`.)*
3. **Runtime / WSL2 stability:** `threads + 1x44`, `fast=false`, `blocking_sync=true`, `SPIRE_GPU_LOCK=1`, `MALLOC_ARENA_MAX=2`, `SPIRE_TRIM_EVERY_UPDATES=25` (glibc `malloc_trim(0)` every 25 updates via `spire/sysutil.py`).
4. **PPO cadence (`epochs=2`):** Verified by live A/B benchmark (`v1075–v1076`) — **+23% effective gradient passes/hr** (`53.7` vs `43.7`), `early_stop=false`, `kl_lr_scale_mean=1.0`, `approx_kl≈0.00255`, `EV 0.780` (vs `0.667`), `VRAM ~8.2 GiB`. Keep `envs=44, micro_batch=512, micro_tokens=16384` (larger `1024/32768` regressed speed sharply on ROCm).
5. **Watchdog safeguards (`py/scripts/run_phase2_watchdog.sh`):**
   - Checks `/proc/meminfo` `MemAvailable` every `60s` (after `300s` grace); sends `SIGTERM` if `< 2500 MiB` and resumes cleanly from `latest.pt`.
   - Auto-prunes `ckpt/u*.pt` to keep only the `6` newest milestones (`latest.pt` is never pruned).
6. **Post-smoke metrics fix:** `anchor_kl`, `anchor_v_mse`, `anchor_agree`, `anchor_steps`, `loss_fight_win`, `fight_win_acc` are now in `py/spire/train.py`'s learner-row allowlist (verified live in the A/B benchmark).

### Smoke Test Snapshot (`v1073 → v1074`, RX 7900 XT)
- `time_prep`: `0.104s` | `time_train`: `24.336s` | `samples_per_s`: `1,011.5` (24,615 samples, 16,286 kept)
- `approx_kl`: `0.00043` | `clipfrac`: `0.00234` | `explained_variance`: `0.649` | `entropy`: `0.823` | `grad_norm`: `4.25`
- `actor_cuda_mem_mb`: `8,229.8 MiB` (~8.0 / 20 GiB VRAM)
- `host_latency_ms_p50 / p99`: `9.35 / 21.36 ms`
- `errors.jsonl`: `0` | `nonfinite_skipped`: `0` | `SpireHost`: `44/44` (0 leftover on stop)

## 3. How to Resume Training

> **Important WSL2 constraints:**
> - Always run `wsl` commands with `BypassSandbox: true`.
> - Do **not** launch with detached `nohup ... &` in a short-lived `wsl.exe` call — WSL2 shuts down the distro session when `wsl.exe` exits. Keep the watchdog in the foreground of a long-running background task (or double-click `Start_SpireNet_Training.cmd` on the Desktop).

### Option A — Agent-managed background task
```powershell
wsl -e bash -lc "sed -i 's/\r$//' /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/run_phase2_watchdog.sh && chmod +x /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/run_phase2_watchdog.sh && rm -f /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/STOP && exec bash /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/run_phase2_watchdog.sh"
```

Wait ~90s once after launch, run the monitor check below to confirm `State: RUNNING` and `SpireHost: 44/44`, and check that the 6 new metric keys appear in `metrics.jsonl`.

### Option B — User-managed via Desktop
Double-click `Start_SpireNet_Training.cmd` (removes `STOP`, starts `run_phase2_watchdog.sh` targeting `coop-multichar-v3-moe8`, and opens the dashboard).

## 4. Hourly Monitoring Playbook

```powershell
wsl -e bash -lc "python3 /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/watch_training.py --run coop-multichar-v3-moe8 --once"
```

Reply with a concise **3–5 line status summary**:
- `upd` (+delta/hr), decisions, games, `SpireHost`
- `EV`, `KL`, `SPS`, `VRAM`, `errors.jsonl` count
- `RAM used/avail`, `HOST_P99`, `C:` free space, checkpoint age
- Any watchdog recycle / anomaly, and next check-in time.

## 5. Healthy Ranges & Escalation Triggers

**Normal / Healthy (`coop-multichar-v3-moe8`)**
- `State: RUNNING`, `SpireHost: 44/44`
- `EV`: `0.55–0.85` | `KL`: `0.0005–0.008` | `SPS`: `550–800` | `VRAM`: `~8,200–8,600 MiB` (includes MoE + 3 frozen solo anchors)
- Expected cadence at `epochs=2`: `~27 updates/hr` (`~54` effective gradient passes/hr); check Silent/Defect/co-op WR around `~v1225–v1250` (~150 updates / ~5.6 hrs).
- `HOST_P99`: `< 100 ms`
- `C:` free space: `>= 15 GB`
- **Expected & NOT an error:** Watchdog `RAM guard triggered` recycle resuming cleanly from `latest.pt`.

**Escalate / Stop and Investigate**
- `State: STOPPED` when `STOP` file is absent.
- `SpireHost < 44/44` persisting for > 2 minutes.
- `C:` free space `< 12 GB`.
- More than `3` unexpected exits/restarts in an hour (excluding RAM guard recycles).
- Sustained `KL > 0.02`, `EV < 0.30`, or non-finite loss skips.
- `errors.jsonl` jumping by `> 5` entries in a single hour.

## 6. How to Stop Cleanly

```powershell
wsl -e bash -lc "touch /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/STOP"
```

(Or double-click `Stop_SpireNet_Training.cmd` on the Desktop.) Wait ~20–60s and confirm `State: STOPPED`, `SpireHost: 0/44`.

## 7. Legacy Runs (Frozen — Do Not Resume)

- **`coop-multichar-v2`:** Frozen at `v1073` (`26,503,269` decisions, `21,582` games). `runs/coop-multichar-v2/ckpt/latest.pt` is preserved read-only (old milestones, weights, and archived logs were cleaned up). Baseline A10 WR at `v1073`:
  - `1p A10`: `23.3%` (`IRONCLAD 51.9%`, `DEFECT 28.1%`, `REGENT 23.1%`, `NECROBINDER 14.6%`, `SILENT 12.9%`)
  - `2p A5`: `68.8%` | `2p A10`: `16.3%` | `3p A10`: `32.6%` | `4p A10`: `51.3%`
- **`coop-multichar-v1`:** Superseded v1 run (run directory cleaned up).
