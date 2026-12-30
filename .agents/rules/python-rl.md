---
trigger: glob
globs: py/**
description: Python RL stack, WSL2 ROCm execution, and v0.111.1 checkpoint compatibility rules.
---

# Python RL Rules (`py/`)

## Execution & Environment
- Always run WSL commands and `scripts/test-py.ps1` / `scripts/lint-py.ps1` with `BypassSandbox: true` (sandboxed `wsl` fails with `Wsl/E_ACCESSDENIED`).
- ROCm Python path: `/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python` (overridable via `SPIRE_ROCM_PYTHON`).
- Use `scripts/test-py.ps1 <test_path>` for targeted tests and `scripts/lint-py.ps1 <edited_files>` for fast bug-only ruff checks (`E9`/`F`/`B`) after Python edits.

## Checkpoint & Anchor Compatibility (v0.111.1)
- `IRONCLAD-S49`, `NECROBINDER-S50`, and `REGENT-S58` in `checkpoints/v01111/` are exact tokenizer matches.
- `DEFECT-S48` lacks `public_inputs_v2` (auto-adapted via zero-init `PublicInputsV2Module`).
- `SILENT-S35v3` lacks `structured_obs`, `public_inputs_v2`, `known_draw_positions`, `mask_reward_relic_before_card` and uses `mask_dominated_potion_discard=True` (auto-adapted in `SoloAnchorBank`; kept off in `v3-moe8` for the Silent vs. Necrobinder A/B test).
- Never overwrite `runs/coop-multichar-v2/ckpt/latest.pt` or `checkpoints/coop/coop_multichar_v2_seed.pt`.

## Modularity
- When making non-trivial edits to large files (`actor.py`, `learner.py`, `train.py`, `exit_teacher.py`, `tokenize.py`), prefer extracting cohesive helpers into focused modules with fast CPU unit tests rather than growing the monolith.
