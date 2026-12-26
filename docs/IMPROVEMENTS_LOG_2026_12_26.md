# SpireNet Improvements Log & Rationale (2026-12-26)

This document logs the external-project analysis, internal bottleneck audit, six-phase engineering changes, rationale, verification results, and live RX 7900 XT smoke test completed on **2026-12-26**.

---

## 1. Context & External Repo Analysis

We compared **SpireNet (`STS2RLModel` v2.1)** against peer *Slay the Spire 2* RL systems and adjacent card-game/RL frameworks:

- **`HalfVulpes/sts2ai`** (*arXiv:2611.12088*, zero-search 6.6M entity transformer):
  - **Key insight:** **failure-driven mid-run restarts** allocated proportionally to where completed runs actually fail consistently outperformed uniform restarts in their 18-run ablation.
  - **Contrast with SpireNet:** SpireNet's `hard_case.py` previously used uniform FIFO sampling capped at `fork_floor_max = 30`, missing late Act 3 / double-boss failures.
- **`hmty-CHEN/AlphaDefect-Public`** (*arXiv:2611.31076*, entity PPO + PIMC / information-set tree search):
  - **Key insights:** (1) a **per-fight outcome auxiliary head** supplies denser combat-level representation signal than run-level targets alone; (2) test-time search yields its largest gains on **Fool (+5.8 pp)**, **Ironclad (+5.2 pp)**, and **Necrobinder (+4.5 pp)**—mirroring SpireNet's own Fool combat search gain (+2.6 pp) even though v2.0/v2.1 didn't enable ExIt on Fool or Necrobinder.
- **Internal `coop-multichar-v2` audit (`v1073`, 26.5M decisions, 21,582 games):**
  - `1p A10`: **23.3%** (`n=617`) — `IRONCLAD 51.9%`, `DEFECT 28.1%`, `REGENT 23.1%`, `NECROBINDER 14.6%`, `SILENT 12.9%` (severe multi-character interference and unused solo specialist knowledge).
  - `2p A5`: **68.8%** (`n=80`) | `2p A10`: **16.3%** (`n=264`) | `3p A10`: **32.6%** (`n=144`) | `4p A10`: **51.3%** (`n=150`).
  - Deaths on 2p/3p/4p A10 overwhelmingly cluster at **floors 45–46** (Act 3 double boss: `AEONGLASS`, `TEST_SUBJECT`, `QUEEN`).
  - Python RSS drifted up ~`0.4–0.5 GiB/hr`, forcing ~6-hour watchdog recycles.

---

## 2. Phase-by-Phase Change Log & Rationale

### Phase 1 — Multi-Seat `char_experts` Routing Fix & Zero-Step Migration
- **Rationale:** Sharing a single dense 19M trunk across 5 characters × 40 lineups caused heavy interference (especially Silent 12.9% and Necrobinder 14.6%). `model.py` already supported `char_experts`, but auditing it revealed a **co-op routing bug**: it indexed `cond[:, 2]` (always seat 0's character), violating `seat_symmetry` on mixed lineups.
- **Changes:**
  - `py/spire/model.py`: extracted `G.ACTING_SEAT` from `batch["raw"]` via out-of-place `index_add` (graph- and `torch.compile`-safe), routing `cond[b, 2 + acting_seat]` when `n_seats > 1` while preserving solo `cond[:, 2]` behavior.
  - `py/spire/migrate_char_experts.py`: deterministic zero-step-exact migration (`CHAR_EXPERTS_INIT_SEED = 0x43484558`, `exp_w1 ~ N(0, init_std)`, `exp_b1/w2/b2 == 0`), preserving all existing online/EMA weights and AdamW state across all parameter groups.
  - `py/tests/test_char_experts_migration.py`: 6 unit tests covering fp32/bf16 zero-step parity, determinism, multi-seat acting-seat routing & seat-swap symmetry, optimizer state preservation + gradient flow, checkpoint round-trip, and guardrails.
- **Migrated artifact:** `runs/coop-multichar-v2/ckpt/latest.pt` → `latest_moe8.pt` (`v1073`, `+32` tensors, `25,223,168` elements, all 4 optimizer groups preserved).

### Phase 2 — Multi-Teacher Solo KL Anchoring
- **Rationale:** `coop-multichar-v2` spent 48% of episodes on solo runs without leveraging existing 81–90% solo checkpoints. Standard `kickstart.py` supports only one teacher and refuses `confident_keep < 1.0`.
- **Changes:**
  - `py/spire/solo_anchor.py`: added `SoloAnchorConfig` and `SoloAnchorBank` (reusing `kickstart.kick_terms` and `file_sha256`), verifying vocab/catalog hashes, resolving character IDs via `vocab["character"].index[...]`, auto-adapting `coop_features`/`mend_target` differences via `migrate_coop_features_weights`, right-padding teacher logits per micro-batch, and skipping co-op rows when `solo_only=True`.
  - `py/spire/learner.py` & `py/spire/train.py`: wired `PPOConfig.solo_anchor` (default OFF, omitted from `to_dict()`), compatible with `confident_keep < 1.0` (`fast=False`). Added `anchor_kl`, `anchor_v_mse`, `anchor_agree`, `anchor_steps` logging (and added them to `train.py`'s learner-row allowlist after the smoke test).
  - `py/tests/test_solo_anchor.py`: 4 unit tests (default-off omission, routing & co-op skipping, `Learner.update()` decreasing `anchor_kl` with `confident_keep=0.2`, automatic solo→co-op tokenizer adaptation).

### Phase 3 — Failure-Stratified Mid-Run Restarts
- **Rationale:** Adopted from `HalfVulpes/sts2ai` and directly validated by our `v1073` death-floor audit (Act 3 double boss at floors 45–46 dominates co-op losses).
- **Changes:**
  - `py/spire/hard_case.py`: added opt-in `failure_stratified`, `failure_window`, `failure_stratum_width`, `failure_min_samples` to `HardCaseConfig` (preserved on fork actors in `for_actor()`). Added `FailureStratumTracker` returning Laplace-smoothed failure density across stratum `s` and lookahead stratum `s + 1` (uniform `1.0` before warmup). Wired optional `failure_tracker` into `ForkSnapshotBank` for weighted sampling and lowest-failure-first capacity eviction.
  - `py/spire/actor.py`: instantiated `FailureStratumTracker` in `_hc_init` and recorded `env.last_facts.total_floor` on normal-episode losses in `_end_episode`.
  - `py/spire/train.py`: stripped disabled `failure_*` keys from serialized configs.
  - `py/tests/test_hard_case_failure_stratified.py`: 4 unit tests (default-off & `for_actor()`, window decay & warmup, Act-3 skewed sampling >75% & Act-1 eviction priority, uniform fallback exactness).

### Phase 4 — Zero-Init Per-Combat Win Auxiliary Head
- **Rationale:** Adopted from `AlphaDefect`; predicts per-combat survival (`hp_post > 0`, masked by `hp_mask`) directly on the global token with zero host/IPC/rollout wire changes, sharpening representation gradients inside long multi-seat combats.
- **Changes:**
  - `py/spire/model.py`: added `ModelConfig.fight_win_head: bool = False`, zero-init `nn.Linear(d, 1)` created under `fork_rng`, guarded in `reset_parameters()`, emitting `fight_win_logit` in both standard forward and `_rules_policy`.
  - `py/spire/learner.py` & `py/spire/train.py`: added `PPOConfig.aux_fight_win: float = 0.0` (default OFF, omitted from dicts, requires `fight_win_head=True` and `fast=False`), logging `loss_fight_win` and `fight_win_acc` (including `train.py` allowlist).
  - `py/spire/migrate_fight_win_head.py`: exact-zero migration preserving all existing weights and AdamW state bit-for-bit.
  - `py/tests/test_fight_win_head.py`: 3 unit tests (default-off omission, fp32/bf16 exact `0.0` parity & round-trip/guardrails, `Learner.update()` training & out-of-combat masking).
- **Migrated artifact:** `latest_moe8.pt` → `latest_moe8_fw.pt` (`v1073`, `+2` tensors, `385` elements, exact zero).

### Phase 5 — Linux RSS Mitigation & Adaptive Co-op Curriculum
- **Rationale:** Mitigate WSL2 glibc arena fragmentation driving the ~0.4–0.5 GiB/hr RSS drift, and replace manual `sampling.json` tuning with win-rate-adaptive rebalancing inside each seat-count group.
- **Changes:**
  - `py/spire/sysutil.py`: added `trim_process_memory()` (`gc.collect()` + glibc `malloc_trim(0)` on Linux).
  - `py/spire/learner.py`: calls `trim_process_memory()` every `SPIRE_TRIM_EVERY_UPDATES` updates (`0` = off).
  - `py/scripts/run_phase2_watchdog.sh`: sets `MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25` on both launch paths (retaining the RAM guard as safety net).
  - `py/scripts/coop_curriculum.py`: rebalances lineup weights within each seat-count group (1p/2p/3p/4p) via `(1 - wr + smooth) ** power` with water-filling clamping inside `[min_mult, max_mult]` (preserving exact group totals), leaves low-sample lineups (`n < min_games`) neutral, and optionally ramps A5 → A10 splits once A5 WR crosses `--a10-ramp-wr`.
  - `py/tests/test_coop_curriculum.py`: 4 unit tests + read-only dry-run verified on `coop-multichar-v2` `v1073`.

### Phase 6 — Production Run Configs (Non-Destructive)
- **Created:**
  - `py/configs/runs/coop_multichar_v3_moe8.json` — resumes from `latest_moe8_fw.pt`, enables `char_experts=8`, `fight_win_head=true`, `aux_fight_win=0.2`, and 3 exact-match v0.111.1 solo anchors (`checkpoints/v01111/{IRONCLAD-S49,NECROBINDER-S50,REGENT-S58}-ema.pt`).
  - `py/configs/runs/S44g-fool-19m-exit-stratified.json` — Fool 19M + `public_inputs_v2` + `fool_mech`/`crystal_mech`/`class_deck_mech` + ExIt v2 (`exit_coef=0.04`) + failure-stratified `hard_case` (`fork_floor_max=48`).
  - `py/configs/runs/S50v2-necro-19m-exit-stratified.json` — Necrobinder 19M + `public_inputs_v2` + `crystal_mech`/`class_deck_mech` + ExIt v2 (`exit_coef=0.04`) + failure-stratified `hard_case` (`fork_floor_max=48`).
  - `py/tests/test_phase6_configs.py`: 3 config validation tests.

---

## 3. Checkpoint & Catalog Compatibility Notes

- Local host/student runs **game v0.111.1** (`vocab_hash = 0x3B9BAE78 = 1000058488`, `catalog_hash = 0xF62F5B3D`).
- `checkpoints/v01111/` holds the v0.111.1-migrated solo checkpoints:
  - `IRONCLAD-S49-v41954-ema.pt`, `NECROBINDER-S50-v43692-ema.pt`, `REGENT-S58-v8515-ema.pt` match `coop_multichar_v2/v3` tokenizer flags and hashes directly (verified live in smoke test below).
  - `DEFECT-S48`, `FOOL-S44f`, and `SILENT-S35v3` differ on tokenizer flags (`public_inputs_v2`, `mask_dominated_potion_discard`, `known_draw_positions`, `structured_obs`, `mask_reward_relic_before_card`).
- `checkpoints/*.pt` (top-level) are **v0.114.0** (`vocab_hash = -2099757099`).
- `checkpoints/v22/*-ema.pt` use newer `calc5_inputs` / `calc6_inputs` fields not yet present in this checkout's `TokenizerConfig`.
- `S44f`/`S44g` reference `configs/fool_ban_melody_v01140.json`, which requires the v0.114.0 catalog (`'melody'` mechanic group).

---

## 4. Verification Summary (WSL2 ROCm Python)

- `tests/test_char_experts_migration.py`: **6 passed**
- `tests/test_solo_anchor.py`: **4 passed**
- `tests/test_hard_case_failure_stratified.py`: **4 passed** (+ 18/18 existing `test_hard_case.py` passed)
- `tests/test_fight_win_head.py`: **3 passed**
- `tests/test_coop_curriculum.py`: **4 passed**
- `tests/test_phase6_configs.py`: **3 passed** (`S44g` validated via `build(TrainConfig, ...)` due to local v0.111.1 catalog)
- `tests/test_algo_config.py`: **passed**
- **Pre-existing unrelated failures noted:** `tests/test_p12.py` had 3 failures on this ROCm setup (`device="cuda"` vs `"cuda:0"` in 2 CUDA tests, and hardcoded `c2e[2] == 2` in 1 test after `_char_to_expert` remapping).

---

## 5. Live 150s Smoke Test (`coop-multichar-v3-moe8`, RX 7900 XT)

- **First attempt** caught `vocab_hash` mismatch (`../checkpoints/` v0.114.0 vs student v0.111.1) in 1.4s; fixed paths to `../checkpoints/v01111/`.
- **Second attempt (`v1073 → v1074`, exited code `0` in `2m47s`):**
  - `learner_ready`: `10.46s` (`n_params: 44,658,029` + 3 frozen solo teachers loaded cleanly)
  - `errors.jsonl`: `0` | `nonfinite_skipped`: `0` | `illegal_chosen`: `0`
  - `envs_alive`: `44/44` | leftover `SpireHost` on stop: `0`
  - `time_prep`: `0.104s` | `time_train`: `24.336s` | `samples_per_s`: `1,011.5` (24,615 samples, 16,286 kept)
  - `approx_kl`: `0.00043` | `clipfrac`: `0.00234` | `explained_variance`: `0.649` | `entropy`: `0.823` | `grad_norm`: `4.25`
  - `actor_cuda_mem_mb`: `8,229.8 MiB` (~8.0 / 20 GiB VRAM)
  - `host_latency_ms_p50 / p99`: `9.35 / 21.36 ms`
  - `latest.pt`: `682 MiB` saved cleanly at `v1074`
  - **Post-smoke fix:** added `anchor_kl`, `anchor_v_mse`, `anchor_agree`, `anchor_steps`, `loss_fight_win`, `fight_win_acc` to the learner-row allowlist in `py/spire/train.py` so they appear in `metrics.jsonl` on future updates.
  - **Post-smoke cleanup:** moved `runs/coop-multichar-v2/ckpt/latest_moe8_fw.pt` to `checkpoints/coop/coop_multichar_v3_moe8_seed.pt` (updating `coop_multichar_v3_moe8.json` `resume_from`), removed the intermediate `runs/coop-multichar-v2/ckpt/latest_moe8.pt` (~682 MiB), archived legacy `runs/phase2_*.log` files to `runs/archive_v2_logs/`, repointed `py/scripts/run_phase2_watchdog.sh` and the Desktop `.cmd` launchers to `coop-multichar-v3-moe8`, and added canonical `AGENTS.md` and `HANDOFF.md`.
  - **Throughput & `epochs=2` A/B benchmarks (RX 7900 XT, non-destructive in `/tmp`):**
    - `envs=56, micro_batch=1024, micro_tokens=32768` regressed sharply (`130.8s` cycle / `27.5 upd/hr`, `14.8 GiB` VRAM, `HOST_P99 40.9 ms`) vs baseline `envs=44, 512/16384` (`82.3s` cycle / `43.7 upd/hr`, `8.6 GiB` VRAM, `HOST_P99 18.6 ms`) — kept `envs=44, 512/16384`.
    - `ppo.epochs=2` (`envs=44, 512/16384`) delivered **+23% effective gradient passes/hr** (`53.7` vs `43.7`, `134.1s` cycle / `26.9 upd/hr`), `early_stop=false`, `kl_lr_scale_mean=1.0`, `approx_kl≈0.00255`, `EV 0.780` (vs `0.667`), `VRAM 8.2 GiB`, and confirmed all 6 new metric keys log cleanly — switched `ppo.epochs` from `1` to `2` in `coop_multichar_v3_moe8.json`.
  - **5/5 Solo Anchor Readiness & Eval Diagnostics (`2026-12-26` evening):**
    - Extended `SoloAnchorBank` (`py/spire/solo_anchor.py`) to auto-adapt `structured_obs` + `public_inputs_v2` (zero-init) and `known_draw_positions` (masking `Zone.DRAW` `CardCol.POS` to `-1`), plus actor-side CycleBan flag differences (`mask_reward_relic_before_card`, `mask_dominated_potion_discard`). Verified live CPU load of all 5 real v0.111.1 anchors (`DEFECT`, `IRONCLAD`, `NECROBINDER`, `REGENT`, `SILENT`). Kept `SILENT` off in `coop_multichar_v3_moe8.json` to preserve the A/B test.
    - Added `pwin_last`, `fight_win_mean`, `fight_win_last` telemetry to `py/scripts/eval_v01111_baseline.py` and created `py/scripts/analyze_coop_eval.py`.
    - Fixed ROCm `"cuda"` vs `"cuda:0"` `ValueError` in `py/spire/trainstep.py` (`get_per_process_memory_fraction`).
  - **`v1074` Greedy A10 Baseline Snapshot (`checkpoints/coop/v3_moe8_v1074_baseline.json`, seed base `2000`, `176` games):**
    - **By seat count:** `1p` **46.2%** (80g) | `2p` **33.3%** (48g) | `3p` **75.0%** (24g) | `4p` **50.0%** (24g).
    - **Solo A10:** `IRONCLAD 56.2%` | `REGENT 50.0%` | `SILENT 43.8%` | `DEFECT 43.8%` | `NECROBINDER 37.5%`.
    - **Death floor hotspots (93 losses):** Act 1 boss (f16–17): `6` | Act 2 boss (f31–33): `14` | **Act 3 double-boss (f45–46): `40`** (37/50 co-op losses = **74%!**; `2p` 20/32, `3p` 6/6, `4p` 11/12). Top solo loss floor: `f49×14`.
    - **Steps & truncations:** `9` truncated; avg steps win `1741.0` / loss `1425.5`.
    - **`fight_win_head` calibration:** `50.0%` wins vs `50.0%` losses (`+0.0 pp` separation at `v1074`, confirming exact zero-init migration).

---

## 6. Next Steps / Launch Commands

From `py/` in WSL2:
```bash
# Resume coop-multichar-v3-moe8 (remove smoke-test STOP marker first)
rm -f ../runs/coop-multichar-v3-moe8/STOP
SPIRE_GPU_LOCK=1 MALLOC_ARENA_MAX=2 SPIRE_TRIM_EVERY_UPDATES=25 \
  "$PY" -B -u -m spire.train --config configs/runs/coop_multichar_v3_moe8.json --resume

# Optional adaptive co-op curriculum loop
"$PY" -B scripts/coop_curriculum.py --run coop-multichar-v3-moe8 --interval 1200
```
