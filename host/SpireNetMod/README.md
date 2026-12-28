# SpireNetMod

Standalone pure-RL Slay the Spire 2 mod powered by in-process ONNX Runtime (`Microsoft.ML.OnnxRuntime`). Zero dependency on `STS2Agent`.

## Build & Install

Stage a Release distribution without touching the game folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-spirenet-mod.ps1 -Configuration Release -SkipInstall
```

Output is staged to `host/out/dist/SpireNetMod/` (DLLs, native `onnxruntime.dll`, `SpireNetMod.pck`, `mod_manifest.json`, `vocab/`, and `models/`).

Build and install directly into Slay the Spire 2's `mods/` folder (auto-detects Steam library paths, or pass `-GameRoot` explicitly):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-spirenet-mod.ps1 -Configuration Release
```

Bundle a specific exported ONNX checkpoint:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build-spirenet-mod.ps1 -Configuration Release -ModelManifestPath runs\coop-multichar-v3-moe8\onnx\coop_v3_moe8_u1750.manifest.json
```

## Modes & Hotkeys

- **Off** — Disables inference and clears advisor highlights.
- **Advisor** — Displays live win probability (`Win`), fight win probability (`Fight`), top-3 candidate probabilities, and non-blocking on-element highlights (toggle with **Highlights**).
- **Auto** — Runs SpireNet directly on the local player seat. Supports optional **Turbo** speed-up and automatic stall pausing.
- **F8** — Pause / Resume Auto-Play (and virtual bot seats).
- **F9** — Hide / Show the HUD panel.

### Co-op Virtual Bot Seats

Open the **Co-op ▸** drawer in the HUD while hosting a Steam lobby:

1. Select `1–3` bots and choose each bot's character (`IRONCLAD`, `SILENT`, `DEFECT`, `NECROBINDER`, `REGENT`).
2. Choose map voting behavior (`Map: Follow Host` or `Map: Independent`).
3. Click **Sync Bots to Lobby** to add/update bot seats in the active Steam lobby.
4. For **Mixed Human + Bot Co-op**, keep your own seat in **Off** or **Advisor**.
5. For **All-Bot Co-op**, set your own seat to **Auto**.

## Hot-Swapping Models

Drop a new `<name>.onnx` + `<name>.manifest.json` pair into `mods/SpireNetMod/models/` and click the **↻** button next to the model dropdown in the HUD to discover and switch models without restarting the game.

## Opt-In Frame Recording

Enable the **Record** checkbox in the HUD to capture live decision frames (disabled by default). Recordings are written asynchronously in the background to:

```text
%AppData%\SpireNetMod\recordings\session-YYYYMMDD-HHMMSS-<id>\
```

Each rotated chunk consists of:

- `frames_000.bin` — Length-prefixed (`uint32` little-endian) raw `ObsFrame` payloads.
- `frames_000.jsonl` — Matching metadata lines (`index`, `utc`, `source`, `seat`, `decision_kind`, `chosen_action`, `chosen_label`, `pwin`, `fight_win_prob`, `latency_ms`, `model`, `top_k`).

## Live Gameplay Validation Checklist

- [ ] **Advisor:** Start a solo run in **Advisor** mode; verify `Win`, `Fight`, top-3 candidates, and pulsing highlights update without blocking clicks.
- [ ] **Solo Auto-Play:** Switch to **Auto**; test **Turbo**, **F8** pause/resume, and **F9** HUD hide/show across combat, rewards, event, rest, treasure, and map screens.
- [ ] **Mixed Co-op:** Host a Steam lobby with a friend, add 1–2 virtual bots via **Sync Bots to Lobby**, start the run, and verify bots act smoothly alongside human players.
- [ ] **All-Bot Co-op:** Add 1–3 bots, set host seat to **Auto**, and verify all seats progress through rooms cleanly.
- [ ] **Model Hot-Swap:** Drop a second `.onnx` + `.manifest.json` into `models/`, click **↻**, and switch models mid-session.
- [ ] **Frame Recording:** Toggle **Record** on for a few turns, toggle off, and verify `.bin` + `.jsonl` files exist in `%AppData%\SpireNetMod\recordings\`.
