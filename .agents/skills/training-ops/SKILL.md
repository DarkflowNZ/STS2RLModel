---
name: training-ops
description: >-
  Manage, launch, monitor, and gracefully stop the active SpireNet RL training run
  (coop-multichar-v3-moe8) in WSL2. Use when the user asks to check training status,
  resume or stop training, inspect metrics/health, or troubleshoot watchdog restarts.
---

# Training Operations (`coop-multichar-v3-moe8`)

All WSL commands must run with `BypassSandbox: true`.

## Commands

- **Status check (read-only):**
  `powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action status`
- **Start / resume (keep in foreground of a long-running background task, never `nohup ... &`):**
  `powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action start`
- **Graceful stop:**
  `powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action stop`

## Monitoring Summary Format

Reply with a concise 3–5 line status summary:
- `upd` (+delta/hr), decisions, games, `SpireHost` (`44/44`)
- `EV`, `KL`, `SPS`, `VRAM`, `errors.jsonl` count
- `RAM used/avail`, `HOST_P99`, `C:` free space, checkpoint age
- Any watchdog recycle / anomaly

## Healthy Ranges vs. Escalation

- **Healthy:** `State: RUNNING`, `SpireHost: 44/44`, `EV 0.55–0.85`, `KL 0.0005–0.008`, `SPS 550–800`, `VRAM ~8.2–8.6 GiB`, `HOST_P99 < 100 ms`, `C:` free `>= 15 GB`. Watchdog `RAM guard triggered` recycles resuming from `latest.pt` are expected.
- **Escalate / Stop:** `State: STOPPED` without `STOP` file, `SpireHost < 44/44` for >2 min, `C:` free `< 12 GB`, `>3` unexpected restarts/hr, sustained `KL > 0.02`, `EV < 0.30`, non-finite loss skips, or `errors.jsonl` jumping `>5/hr`.

For detailed run architecture and historical baselines, see [HANDOFF.md](../../../HANDOFF.md).
