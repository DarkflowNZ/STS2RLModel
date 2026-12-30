# `py/spire/` Module Index

Grouped map of the Python RL stack so you can jump straight to the right module without grepping.

## Core Training Loop & Architecture
- `train.py` — Entrypoint, supervisor, actor/learner process & thread orchestration, metrics aggregation.
- `train_config.py` — `TrainConfig` / section dataclasses, `load_config()`, startup validators (`check_*`), and `config_dict()`.
- `actor.py` — Actor loop, `TorchPolicy`, episode sampling, and host stepping.
- `learner.py` — PPO learner (`PPOConfig`, `Learner`, `Prepared`), weight publishing, and checkpoint I/O.
- `model.py` — `SpireNet` transformer + MoE character experts + value/policy/aux heads (`ModelConfig`, `PRESETS`).
- `tokenize.py` / `tokenize_ref.py` — Frame-to-tensor tokenization (`Tokenizer`, `TokenizerConfig`) and reference checks.
- `rollout.py` — `RolloutStore`, GAE, `Segment`, `SegmentRing`, `SiblingBarrier`.
- `rewards.py` — Reward shaping (`RewardConfig`, `RoomIds`) and episode target computation.
- `solo_anchor.py` — Frozen v0.111.1 solo specialist KL anchoring (`SoloAnchorBank`).
- `kickstart.py` — Teacher checkpoint loading and kickstart KL fading.
- `critic.py` — Asymmetric privileged critic (`CriticConfig`, hidden-state flags).
- `replica.py` / `trainstep.py` — Multi-GPU replica sync and training step utilities.

## Host IPC, Protocol & Environment
- `host.py` — `Host`, `HostProcess`, `HostConfig`, `real_host_spec()`.
- `proto.py` / `schema.py` — Wire protocol parsing, `Kind`, `ResetFlag`, frame schema.
- `ipc.py` / `pipes.py` / `native_batch.py` — Shared-memory `ShmRing`, pipe muxing, C++ `_native` batching.
- `vocab.py` — `Vocab` and `Catalog` loading + hash verification.
- `synth.py` — Synthetic / fake host generator for offline tests.
- `sysutil.py` / `_gpu_lock.py` — Process placement, `malloc_trim`, GPU lock, CUDA blocking sync.

## Observation & Game Mechanics
- `public_inputs_v2.py` / `pubv2_rms.py` — Public inputs v2 features and running normalization.
- `structured_obs.py` — Structured observation features.
- `class_mech.py` / `class_deck_mech.py` / `crystal_mech.py` / `fool_mech.py` / `relic_mech.py` / `tactical_mech.py` / `mechanics.py` — Character-specific and tactical mechanic encoders.
- `calc_ref.py` / `ahead_ref.py` — Reference damage/lookahead calculations.
- `removal.py` / `random_ban.py` / `boss_doors.py` / `plans.py` / `distributions.py` / `temperature.py` / `seat_switch.py` — Action masking, bans, plans, and seat symmetry.

## Curriculum, Practice, Evaluation & Dashboard
- `hard_case.py` — Failure-stratified mid-run forking (`HardCaseConfig`, `HardCaseAggregator`).
- `gym.py` / `practice_config.py` / `unreleased.py` — Forked fight/game practice & constructed door fights.
- `exit_teacher.py` / `exit_buffer.py` — ExIt search teacher and replay buffer.
- `habit.py` / `habit_eval.py` / `taste.py` / `advice.py` / `rules.py` — Behavioral/habit eval and advisor helpers.
- `h5eval.py` / `h5bench.py` / `evalpanel.py` / `gamelog.py` / `metrics.py` / `history.py` / `cycle.py` — Evaluation, telemetry, and JSONL logging.
- `web_dashboard/` / `dashboard.py` — Live training web dashboard.

## Checkpoint Migrations
- `*_migration.py` and `migrate_*.py` (18 files) — One-shot weight/config migration adapters between model feature generations.
- `verify_zero_step_v2.py` — Zero-step migration parity verification.
