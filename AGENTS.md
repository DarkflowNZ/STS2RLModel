# AGENTS.md

Engineering & training guide for agents working in **STS2RLModel** (SpireNet).

## Active Training Run (ONLY run to launch or resume)

- **Run name:** `coop-multichar-v3-moe8`
- **Config:** `py/configs/runs/coop_multichar_v3_moe8.json`
- **Run directory:** `runs/coop-multichar-v3-moe8/` (cleanly stopped at `v1074` after 150s smoke test)
- **Seed checkpoint:** `checkpoints/coop/coop_multichar_v3_moe8_seed.pt` (migrated from `v2` `v1073` with `char_experts=8, char_expert_ff=512` + exact-zero `fight_win_head`)
- **Watchdog launcher:** `py/scripts/run_phase2_watchdog.sh` (targets `coop-multichar-v3-moe8`; sets `SPIRE_GPU_LOCK=1 MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25`)
- **Optional curriculum helper:** `py/scripts/coop_curriculum.py --run coop-multichar-v3-moe8 --interval 1200`
- **Operational handoff & healthy ranges:** see [HANDOFF.md](HANDOFF.md).

## Legacy / Frozen Runs (DO NOT resume)

- `coop-multichar-v1` (`py/configs/runs/coop_multichar_v1.json`) — superseded v1 run (run directory cleaned up).
- `coop-multichar-v2` (`py/configs/runs/coop_multichar_v2.json`) — frozen at `v1073`; migrated into `coop-multichar-v3-moe8` (intermediate milestones, weights, and archived logs cleaned up; `latest.pt` kept).
- `py/configs/runs/S44g-fool-19m-exit-stratified.json` — solo research config (references `fool_ban_melody_v01140.json`, requires **v0.114.0** catalog).
- `py/configs/runs/S50v2-necro-19m-exit-stratified.json` — solo research config (not the active co-op run).

## Checkpoint Generations (DO NOT mix across game versions)

| Location | Game / Schema Version | Hashes / Notes |
| --- | --- | --- |
| `checkpoints/v01111/` | **v0.111.1** | `vocab_hash=0x3B9BAE78` (`1000058488`), `catalog_hash=0xF62F5B3D`. Matches local `SpireHost` and `coop-multichar-v3-moe8`. **`IRONCLAD-S49`, `NECROBINDER-S50`, `REGENT-S58`** are exact tokenizer matches. **`DEFECT-S48`** lacks `public_inputs_v2` (auto-adapted via zero-init `PublicInputsV2Module`). **`SILENT-S35v3`** lacks `structured_obs`, `public_inputs_v2`, `known_draw_positions`, `mask_reward_relic_before_card` and uses `mask_dominated_potion_discard=True` (auto-adapted in `SoloAnchorBank` via zero-init modules + draw-pos masking; kept off in `v3-moe8` for the Silent vs. Necrobinder A/B test). |
| `checkpoints/*.pt` (top-level) | **v0.114.0** | `vocab_hash=-2099757099` (`0x82D83FD5`). Incompatible with local v0.111.1 host. |
| `checkpoints/v22/` | **v2.2 (`calc5_inputs`/`calc6_inputs`)** | Incompatible with this checkout's `TokenizerConfig`. |
| `checkpoints/coop/` | Co-op seeds & eval JSONs | **`coop_multichar_v3_moe8_seed.pt`** is the active v3 seed. `coop_multichar_v2_*` are legacy v2 artifacts. |

## WSL2 / ROCm Execution Rules

- **Always** run `wsl` commands with `BypassSandbox: true` (sandboxed `wsl` fails with `Wsl/E_ACCESSDENIED`).
- **ROCm Python:** `/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python`
- **Windows repo:** `c:\Users\ashlin\OneDrive\Documents\STS2RLModel`
- **WSL repo:** `/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel`
- **Never** launch detached `nohup ... &` in a short-lived `wsl.exe` call — WSL2 shuts down the session when `wsl.exe` exits. Keep the watchdog in the foreground of a long-running background task (or use Desktop `Start_SpireNet_Training.cmd`).
- **Never** overwrite `runs/coop-multichar-v2/ckpt/latest.pt` or `checkpoints/coop/coop_multichar_v2_seed.pt`.

## Common Commands

```powershell
# Start / resume active run (coop-multichar-v3-moe8)
wsl -e bash -lc "sed -i 's/\r$//' /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/run_phase2_watchdog.sh && chmod +x /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/run_phase2_watchdog.sh && rm -f /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/STOP && exec bash /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/run_phase2_watchdog.sh"

# Read-only status check (1 tool call)
wsl -e bash -lc "python3 /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/scripts/watch_training.py --run coop-multichar-v3-moe8 --once"

# Graceful stop
wsl -e bash -lc "touch /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/runs/coop-multichar-v3-moe8/STOP"

# Run targeted pytest suite
wsl -e bash -lc "/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python -m pytest /mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel/py/tests/test_phase6_configs.py"
```

## Standalone Mod (SpireNetMod)

- **Projects:** `host/SpireNetMod.Loader/` (thin `SpireNetMod.dll` loader shim for `AssemblyLoadContext.Default` dependency resolution), `host/SpireNetMod/` (`SpireNetMod.Impl.dll` Godot/Harmony runtime, Advisor, Solo/Co-op Auto-Play, Virtual Bots), `host/SpireNetMod.Core/` (pure-C# ONNX inference & tokenizer), `host/SpireNetMod.Tests/` (offline xUnit suite).
- **Build & install:** `powershell -ExecutionPolicy Bypass -File scripts/build-spirenet-mod.ps1 -Configuration Release` (add `-SkipInstall` while `SlayTheSpire2` is running).
- **Offline tests:** `dotnet test host/SpireNetMod.Tests/SpireNetMod.Tests.csproj -c Release --no-restore -m:1 --disable-build-servers`.
- **ONNX export:** `py/scripts/export_onnx.py` (parity dump: `py/scripts/dump_golden_parity.py`).

## Code Style
- Do not write inline comments, block comments, docstrings, or explanatory comments in generated or modified code.
- Only include comments if explicitly asked in the prompt or if required by a compiler/linter directive (such as `// @ts-ignore` or `# noqa`).
