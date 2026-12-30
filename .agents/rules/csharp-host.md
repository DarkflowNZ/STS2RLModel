---
trigger: glob
globs: host/SpireHost*/**
description: Build layout and reference conventions for SpireHost simulator projects.
---

# SpireHost Rules (`host/SpireHost*/`)

- All projects under `host/` share `host/Directory.Build.props` and `host/Directory.Build.targets`.
- **Single output root:** `host/out/bin/<Project>/<config>/` and `host/out/obj/<Project>/<config>/`. Never expect build artifacts in project-local `bin/` or `obj/`.
- **Sibling references:** Declare sibling dependencies with `<SpireHostRef Include="..." />` rather than raw `<ProjectReference>` paths.
- **Game assembly reference:** Defaults to `SpireSts2Ref=Publicized` (`host/publicized/sts2.dll` + `IgnoresAccessChecksTo("sts2")`). Keep `host/game/` and `host/publicized/` untracked.
- **Target game version:** Local `SpireHost` targets **v0.111.1** (`vocab_hash=0x3B9BAE78`, `catalog_hash=0xF62F5B3D`).
