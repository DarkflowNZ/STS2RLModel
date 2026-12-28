"""Unit tests for py/scripts/analyze_coop_eval.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_coop_eval as ace


def _sample_report(*, with_fw: bool = True, wr_bump: bool = False) -> dict:
    ic_seeds = [
        {"seed": 1, "win": True, "truncated": False, "act": 3, "floor": 51, "steps": 600,
         **({"fight_win_last": 0.92, "fight_win_mean": 0.81} if with_fw else {})},
        {"seed": 2, "win": wr_bump, "truncated": False, "act": 3, "floor": 45 if not wr_bump else 51, "steps": 520,
         **({"fight_win_last": 0.25, "fight_win_mean": 0.55} if with_fw else {})},
    ]
    si_seeds = [
        {"seed": 1, "win": False, "truncated": False, "act": 1, "floor": 16, "steps": 210,
         **({"fight_win_last": 0.18, "fight_win_mean": 0.48} if with_fw else {})},
        {"seed": 2, "win": False, "truncated": True, "act": 2, "floor": 32, "steps": 3500,
         **({"fight_win_last": 0.30, "fight_win_mean": 0.50} if with_fw else {})},
    ]
    duo_seeds = [
        {"seed": 10, "win": True, "truncated": False, "act": 4, "floor": 55, "steps": 780,
         **({"fight_win_last": 0.88, "fight_win_mean": 0.79} if with_fw else {})},
        {"seed": 11, "win": False, "truncated": False, "act": 3, "floor": 46, "steps": 610,
         **({"fight_win_last": 0.21, "fight_win_mean": 0.52} if with_fw else {})},
    ]
    return {
        "model": "runs/coop-multichar-v3-moe8/ckpt/latest.pt",
        "version": 1074,
        "ascension": 10,
        "results": [
            {"party": "IRONCLAD", "games": 2, "wins": sum(s["win"] for s in ic_seeds), "per_seed": ic_seeds},
            {"party": "SILENT", "games": 2, "wins": sum(s["win"] for s in si_seeds), "per_seed": si_seeds},
            {"party": "IRONCLAD+SILENT", "games": 2, "wins": sum(s["win"] for s in duo_seeds), "per_seed": duo_seeds},
        ],
    }


def test_analyze_coop_eval_sections_with_fight_win_and_baseline() -> None:
    base = _sample_report(with_fw=True, wr_bump=False)
    cand = _sample_report(with_fw=True, wr_bump=True)

    funnel = ace.act_survival_funnel(cand)
    assert funnel["1p"]["games"] == 4
    assert funnel["1p"]["reach_act2"] == 0.75
    assert funnel["2p"]["reach_act4"] == 0.5

    chars = ace.character_marginals(cand)
    assert chars["IRONCLAD"]["solo_wr"] == 1.0
    assert chars["IRONCLAD"]["coop_wr"] == 0.5
    assert chars["SILENT"]["solo_wr"] == 0.0

    hot = ace.death_hotspots(base)
    assert hot["overall"]["losses"] == 4
    assert hot["overall"]["act1_boss"] == 1
    assert hot["overall"]["act2_boss"] == 1
    assert hot["overall"]["act3_double_boss"] == 2

    st = ace.step_summary(cand)
    assert st["truncated"] == 1
    assert st["avg_steps_win"] == 633.3

    cal = ace.fight_win_calibration(cand)
    assert cal is not None
    assert cal["fight_win_last"]["delta"] > 0.4
    assert cal["fight_win_mean"]["delta"] > 0.2

    md = ace.format_report_markdown(cand, baseline=base)
    assert "### 1. Act Survival Funnel" in md
    assert "### 2. Per-Character Marginal Win Rate" in md
    assert "### 3. Death Floor Hotspots" in md
    assert "### 4. Episode Steps & Truncations" in md
    assert "### 5. `fight_win_head` Calibration" in md
    assert "+25.0 pp" in md


def test_analyze_coop_eval_without_fight_win() -> None:
    rep = _sample_report(with_fw=False)
    assert ace.fight_win_calibration(rep) is None
    assert ace.loss_forensics(rep) is None
    md = ace.format_report_markdown(rep)
    assert "No `fight_win_*` telemetry" in md
    assert "No forensic telemetry" in md


def test_loss_forensics_aggregates_boss_potions_and_coop_state() -> None:
    rep = {
        "model": "runs/coop-multichar-v3-moe8/ckpt/latest.pt",
        "version": 1225,
        "ascension": 10,
        "results": [
            {
                "party": "IRONCLAD",
                "games": 1,
                "wins": 0,
                "per_seed": [
                    {
                        "seed": 1, "win": False, "truncated": True, "act": 2, "floor": 32, "steps": 3500,
                        "terminal_reason": "MAX_STEPS", "boss": "AUTOMATON", "last_kind": "COMBAT",
                        "seat_hp": [[0, 80]], "deck_size": 24, "unused_potions": 2,
                    }
                ],
            },
            {
                "party": "IRONCLAD+SILENT",
                "games": 2,
                "wins": 0,
                "per_seed": [
                    {
                        "seed": 2, "win": False, "truncated": False, "act": 3, "floor": 45, "steps": 900,
                        "terminal_reason": "DEATH", "boss": "TIME_EATER", "second_boss": "DECA_DONU",
                        "last_kind": "COMBAT", "seat_hp": [[12, 80], [0, 70]], "deck_size": 30, "unused_potions": 1,
                    },
                    {
                        "seed": 3, "win": False, "truncated": False, "act": 3, "floor": 46, "steps": 950,
                        "terminal_reason": "DEATH", "boss": "TIME_EATER", "second_boss": "DECA_DONU",
                        "last_kind": "COMBAT", "seat_hp": [[0, 80], [0, 70]], "deck_size": 32, "unused_potions": 0,
                    },
                ],
            },
        ],
    }
    foren = ace.loss_forensics(rep)
    assert foren is not None
    assert foren["losses"] == 3
    assert foren["act3_double_boss_names"] == [["TIME_EATER + DECA_DONU", 2]]
    assert foren["terminal_reasons"] == {"DEATH": 2, "MAX_STEPS": 1}
    assert foren["truncation_kinds"] == {"COMBAT": 1}
    assert foren["avg_unused_potions_loss"] == 1.0
    assert foren["avg_deck_size_loss"] == 28.7
    assert foren["avg_unused_potions_death_per_seat"] == 0.25
    assert foren["avg_deck_size_death_per_seat"] == 15.5
    assert foren["by_group"]["1p"]["truncated"] == 1
    assert foren["by_group"]["1p"]["deaths"] == 0
    assert foren["by_group"]["2p"]["deaths"] == 2
    assert foren["by_group"]["2p"]["avg_deck_size_death_per_seat"] == 15.5
    assert foren["coop_partial_alive_losses"] == 1
    assert foren["coop_full_wipe_losses"] == 1

    md = ace.format_report_markdown(rep)
    assert "### 6. Loss & Truncation Forensics" in md
    assert "TIME_EATER + DECA_DONU" in md
    assert "Death Potions/Seat" in md
    assert "partial-alive `1`" in md
