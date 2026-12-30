# AGENTS.md

Map and hard boundaries for **STS2RLModel** (SpireNet). Domain rules live in `.agents/rules/` and repeatable workflows in `.agents/skills/`.

## Repository Map

- `py/` — Python RL stack (`spire/` core modules, `configs/runs/`, `scripts/`, `tests/`). Runs in WSL2 ROCm Python.
- `host/` — C# .NET 9 game simulator (`SpireHost.*`) and standalone ONNX mod (`SpireNetMod*`). Single output root: `host/out/`.
- `scripts/` — Black-box PowerShell/Bash entrypoints (`test-py.ps1`, `lint-py.ps1`, `test-mod.ps1`, `train-ctl.ps1`, `build-spirenet-mod.ps1`).
- `docs/local/` — Gitignored working analyses, plans, and archived logs (see `docs/local/README.md`).

## Active Training Run (ONLY run to launch or resume)

- **Run:** `coop-multichar-v3-moe8` | **Config:** `py/configs/runs/coop_multichar_v3_moe8.json` | **Seed:** `checkpoints/coop/coop_multichar_v3_moe8_seed.pt`
- **Legacy / Frozen (DO NOT resume or overwrite):** `coop-multichar-v1`, `coop-multichar-v2` (preserve `runs/coop-multichar-v2/ckpt/latest.pt` and `checkpoints/coop/coop_multichar_v2_seed.pt`), `S44g-fool-19m-exit-stratified`, `S50v2-necro-19m-exit-stratified`.
- For monitoring, healthy ranges, and escalation triggers, use the `training-ops` skill or read [HANDOFF.md](HANDOFF.md).

## Checkpoint Generations (DO NOT mix across game versions)

| Location | Game Version | Notes |
| --- | --- | --- |
| `checkpoints/v01111/` | **v0.111.1** | `vocab_hash=0x3B9BAE78`, `catalog_hash=0xF62F5B3D`. Matches local `SpireHost` and `coop-multichar-v3-moe8`. |
| `checkpoints/*.pt` | **v0.114.0** | `vocab_hash=0x82D83FD5`. Incompatible with local v0.111.1 host. |
| `checkpoints/v22/` | **v2.2** | Incompatible with current `TokenizerConfig`. |
| `checkpoints/coop/` | **v0.111.1** | `coop_multichar_v3_moe8_seed.pt` is active; `coop_multichar_v2_*` are legacy. |

## Verification & Operations Commands

```powershell
# Targeted Python tests & bug-only lint (WSL2; requires BypassSandbox: true)
powershell -ExecutionPolicy Bypass -File scripts/test-py.ps1 py/tests/test_phase6_configs.py
powershell -ExecutionPolicy Bypass -File scripts/lint-py.ps1 py/spire/host.py py/tests/test_phase6_configs.py

# Offline C# mod tests (fast, ~2-8s)
powershell -ExecutionPolicy Bypass -File scripts/test-mod.ps1

# Build & install SpireNetMod (add -SkipInstall while SlayTheSpire2 is running)
powershell -ExecutionPolicy Bypass -File scripts/build-spirenet-mod.ps1 -Configuration Release

# Training status / start / stop (requires BypassSandbox: true)
powershell -ExecutionPolicy Bypass -File scripts/train-ctl.ps1 -Action status
```

## Critical Environment Gotchas

- **WSL2:** Always run `wsl` or WSL-calling scripts (`test-py.ps1`, `train-ctl.ps1`) with `BypassSandbox: true`. Never launch detached `nohup ... &` in a short-lived `wsl.exe` call.
- **Git:** Branch/commit operations on this Windows workspace require `BypassSandbox: true` due to `.git/*.lock` sandbox restrictions.

## Code Style

- Do not write inline comments, block comments, docstrings, or explanatory comments in generated or modified code.
- Only include comments if explicitly asked in the prompt or required by a compiler/linter directive (e.g., `// @ts-ignore`, `# noqa`).
