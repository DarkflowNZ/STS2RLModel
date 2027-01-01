---
name: training-ops
description: >-
  Launch, resume, monitor hourly, check healthy ranges/escalation triggers,
  run the adaptive curriculum helper, and gracefully stop the active SpireNet
  RL training run (coop-multichar-v3-moe8) in WSL2.
---

# Training Operations (`coop-multichar-v3-moe8`)

## WSL2 Constraints

- Always run `wsl` or WSL-calling scripts (`scripts/train-ctl.ps1`) with `BypassSandbox: true`.
- Never launch detached `nohup ... &` in a short-lived `wsl.exe` call — WSL2 shuts down the distro session when `wsl.exe` exits. Keep the watchdog in the foreground of a long-running background task (or use the Desktop `.cmd` launchers).

## Launching / Resuming Training

- **Option A — Agent-managed background task:**
  Run in a long-running background task:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action start
  ```
  To run the adaptive curriculum helper alongside training, launch it in its own background task:
  ```powershell
  wsl -e bash -lc "python3 /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/coop_curriculum.py --run coop-multichar-v3-moe8 --interval 1200"
  ```
- **Option B — User-managed via Desktop:**
  Double-click `Start_SpireNet_Training.cmd` (removes `STOP`, starts `run_phase2_watchdog.sh` targeting `coop-multichar-v3-moe8`, and opens the dashboard).
- **Post-launch verification:**
  Wait ~90s once after launch, run `-Action status`, and confirm `State: RUNNING` and `SpireHost: 44/44`.

## Hourly Monitoring Playbook

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action status
```

Reply with a concise **3–5 line status summary**:
- `upd` (+delta/hr), decisions, games, `SpireHost` (`44/44`)
- `EV`, `KL`, `SPS`, `VRAM`, `errors.jsonl` count
- `RAM used/avail`, `HOST_P99`, `C:` free space, checkpoint age
- Any watchdog recycle / anomaly, and next check-in time

## Healthy Ranges vs. Escalation Triggers (`coop-multichar-v3-moe8`)

**Normal / Healthy**
- `State: RUNNING`, `SpireHost: 44/44`
- `EV`: `0.65–0.90` | `KL`: `0.002–0.006` (`kl_lr_target=0.004`, `kl_lr_scale_mean ~0.75–0.85`)
- `SPS`: `900–1,400` | `VRAM`: `~5.5–5.8 GiB` (grouped MoE GEMM + cached 5/5 solo anchors)
- Cadence at `epochs=2`: `~30–35 updates/hr`; auto-eval runs every `500` updates (`EVAL_EVERY=500`).
- `HOST_P99`: `< 100 ms` | `C:` free space: `>= 15 GB`
- **Expected & NOT an error:** Watchdog `RAM guard triggered` (`MemAvailable < 2500 MiB`) recycle resuming cleanly from `latest.pt`; milestone pruning keeps the `6` newest `ckpt/u*.pt` (`latest.pt` is never pruned).

**Escalate / Stop and Investigate**
- `State: STOPPED` when `STOP` file is absent.
- `SpireHost < 44/44` persisting for `> 2 min`.
- `C:` free space `< 12 GB`.
- `> 3` unexpected exits/restarts in an hour (excluding RAM guard recycles).
- Sustained `KL > 0.02`, `EV < 0.30`, or non-finite loss skips.
- `errors.jsonl` jumping by `> 5` entries in a single hour.

## Graceful Stop

```powershell
powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action stop
```

(Or double-click `Stop_SpireNet_Training.cmd` on the Desktop.) Wait ~20–60s and confirm `State: STOPPED`, `SpireHost: 0/44`.

## References

- Run state, architecture, and baselines: [HANDOFF.md](../../../HANDOFF.md)
- Tuning history and eval trajectory: [TRAINING_DIARY.md](../../../docs/local/TRAINING_DIARY.md)
