---
name: onnx-mod-release
description: >-
  Export a trained SpireNet checkpoint to ONNX, verify Python-to-C# parity, and build/test
  the standalone SpireNetMod package. Use when updating the bundled model, changing
  tokenizer/observation features, or releasing a new SpireNetMod build.
---

# ONNX Export & SpireNetMod Release

## Steps

1. **Export ONNX model (WSL2 ROCm Python, `BypassSandbox: true`):**
   Run `py/scripts/export_onnx.py` targeting the desired checkpoint (e.g., `runs/coop-multichar-v3-moe8/ckpt/latest.pt`) to produce `.onnx` + `.manifest.json`.
2. **Verify parity (when tokenizer/obs/model inputs changed):**
   Run `py/scripts/dump_golden_parity.py` to regenerate or verify golden parity vectors against `SpireNetMod.Core`.
3. **Run offline C# mod tests:**
   `powershell -ExecutionPolicy Bypass -File scripts/test-mod.ps1`
4. **Build and stage `SpireNetMod`:**
   `powershell -ExecutionPolicy Bypass -File scripts/build-spirenet-mod.ps1 -Configuration Release`
   (Add `-SkipInstall` if `SlayTheSpire2` is currently running; pass `-ModelManifestPath <path>` to bundle a specific manifest.)
5. **Verify staged output:**
   Confirm `host/out/dist/SpireNetMod/` contains `SpireNetMod.dll`, `SpireNetMod.Impl.dll`, `SpireNetMod.Core.dll`, `SpireNetMod.json`, `vocab/`, and the expected `.onnx` + `.manifest.json` in `models/`.
