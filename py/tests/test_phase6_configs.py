"""Validation tests for Phase 6 production run configs."""
from __future__ import annotations

import json
from pathlib import Path

from spire.train import TrainConfig, build, load_config

RUNS_DIR = Path(__file__).resolve().parent.parent / "configs" / "runs"


def test_coop_multichar_v3_moe8_config() -> None:
    cfg = load_config(RUNS_DIR / "coop_multichar_v3_moe8.json")
    assert cfg.run_name == "coop-multichar-v3-moe8"
    assert cfg.model.char_experts == 8
    assert cfg.model.char_expert_ff == 512
    assert cfg.model.fight_win_head is True
    assert cfg.ppo.aux_fight_win == 0.2
    assert cfg.ppo.solo_anchor.on is True
    assert len(cfg.ppo.solo_anchor.teachers) == 4
    assert cfg.learner.fast is False
    assert cfg.learner.milestone_every_updates == 250


def test_coop_multichar_v3_moe8_linux_config() -> None:
    cfg = load_config(RUNS_DIR / "coop_multichar_v3_moe8_linux.json")
    assert cfg.run_name == "coop-multichar-v3-moe8-linux"
    assert cfg.topology == "processes"
    assert cfg.hosts.envs_per_actor == 56
    assert cfg.actor.max_batch == 56
    assert cfg.actor.min_group == 56
    assert cfg.ppo.epochs == 2
    assert len(cfg.ppo.solo_anchor.teachers) == 4
    assert cfg.learner.milestone_every_updates == 250


def test_s44g_fool_exit_stratified_config() -> None:
    # S44f/S44g reference fool_ban_melody_v01140.json which needs the v0.114.0 catalog ('melody' group);
    # validate the full TrainConfig schema/invariants directly here.
    raw = json.loads((RUNS_DIR / "S44g-fool-19m-exit-stratified.json").read_text(encoding="utf-8"))
    cfg = build(TrainConfig, raw)
    assert cfg.run_name == "S44g-fool-19m-exit-stratified"
    assert cfg.ppo.exit_coef == 0.04
    assert cfg.hard_case.failure_stratified is True
    assert cfg.hard_case.fork_floor_max == 48
    assert cfg.model.fool_mech is True
    assert cfg.model.crystal_mech is True
    assert cfg.model.class_deck_mech is True
    assert cfg.model.public_inputs_v2 is True


def test_no_run_config_hardcodes_resume_from() -> None:
    for cfg_path in sorted(RUNS_DIR.glob("*.json")):
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert (raw.get("resume_from") or "") == "", f"{cfg_path.name} hardcodes resume_from={raw.get('resume_from')!r}"


def test_s50v2_necro_exit_stratified_config() -> None:
    cfg = load_config(RUNS_DIR / "S50v2-necro-19m-exit-stratified.json")
    assert cfg.run_name == "S50v2-necro-19m-exit-stratified"
    assert cfg.ppo.exit_coef == 0.04
    assert cfg.hard_case.failure_stratified is True
    assert cfg.hard_case.fork_floor_max == 48
    assert cfg.model.crystal_mech is True
    assert cfg.model.class_deck_mech is True
    assert cfg.model.public_inputs_v2 is True


def test_no_run_config_hardcodes_resume_from() -> None:
    for cfg_path in sorted(RUNS_DIR.glob("*.json")):
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert (raw.get("resume_from") or "") == "", f"{cfg_path.name} hardcodes resume_from={raw.get('resume_from')!r}"
