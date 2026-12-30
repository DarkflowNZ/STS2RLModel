---
trigger: glob
globs: host/SpireNetMod*/**
description: Architecture, build, and testing rules for the standalone SpireNetMod ONNX mod.
---

# SpireNetMod Rules (`host/SpireNetMod*/`)

## Project Boundaries
- `host/SpireNetMod.Loader/`: Thin `SpireNetMod.dll` loader shim for `AssemblyLoadContext.Default` dependency resolution. Keep Godot/ONNX logic out of the loader.
- `host/SpireNetMod/`: `SpireNetMod.Impl.dll` Godot/Harmony runtime, Advisor UI, Solo/Co-op Auto-Play, and Virtual Bots.
- `host/SpireNetMod.Core/`: Pure-C# ONNX inference & tokenizer. Must remain free of Godot/Harmony dependencies so offline unit tests stay fast.
- `host/SpireNetMod.Tests/`: Offline xUnit suite.

## Build & Verify
- Run offline tests via `powershell -ExecutionPolicy Bypass -File scripts/test-mod.ps1`.
- Build and stage via `powershell -ExecutionPolicy Bypass -File scripts/build-spirenet-mod.ps1 -Configuration Release` (pass `-SkipInstall` while `SlayTheSpire2` is running).
- After tokenizer or model-input changes, verify Python-to-C# ONNX parity using the `onnx-mod-release` skill.
