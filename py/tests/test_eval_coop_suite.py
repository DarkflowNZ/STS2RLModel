"""Offline unit tests for scripts/eval_coop_suite.py."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_coop_suite import death_floor_summary, effective_max_steps, format_diff_markdown, summarize_by_group


def test_effective_max_steps_scales_by_seat_count() -> None:
    assert effective_max_steps(3500, 1) == 3500
    assert effective_max_steps(3500, 2) == 7000
    assert effective_max_steps(3500, 3) == 10500
    assert effective_max_steps(3500, 4) == 14000
    assert effective_max_steps(3500, 4, scale_by_seats=False) == 3500


def test_death_floor_summary_counts_double_boss() -> None:
    per_seed = [
        {"win": True, "floor": 50},
        {"win": False, "floor": 45},
        {"win": False, "floor": 46},
        {"win": False, "floor": 45},
        {"win": False, "floor": 18},
    ]
    d = death_floor_summary(per_seed)
    assert d["losses"] == 4
    assert d["double_boss_losses"] == 3
    assert d["double_boss_share"] == 0.75
    assert d["top_floors"][0] == [45, 2]


def test_summarize_by_group_and_markdown_diff() -> None:
    base = {
        "model": "v2.pt",
        "version": 1073,
        "ascension": 10,
        "results": [
            {"party": "IRONCLAD", "games": 10, "wins": 5, "win_rate": 0.5, "avg_floor": 38.0, "per_seed": [{"win": False, "floor": 45}] * 5},
            {"party": "SILENT", "games": 10, "wins": 1, "win_rate": 0.1, "avg_floor": 26.0, "per_seed": [{"win": False, "floor": 20}] * 9},
            {"party": "IRONCLAD+SILENT", "games": 10, "wins": 2, "win_rate": 0.2, "avg_floor": 35.0, "per_seed": [{"win": False, "floor": 46}] * 8},
        ],
    }
    cand = {
        "model": "v3.pt",
        "version": 1225,
        "ascension": 10,
        "results": [
            {"party": "IRONCLAD", "games": 10, "wins": 6, "win_rate": 0.6, "avg_floor": 41.0, "per_seed": [{"win": False, "floor": 45}] * 4},
            {"party": "SILENT", "games": 10, "wins": 3, "win_rate": 0.3, "avg_floor": 33.0, "per_seed": [{"win": False, "floor": 46}] * 7},
            {"party": "IRONCLAD+SILENT", "games": 10, "wins": 4, "win_rate": 0.4, "avg_floor": 42.0, "per_seed": [{"win": False, "floor": 45}] * 6},
        ],
    }
    grp = summarize_by_group(cand["results"])
    assert grp["1p"]["games"] == 20 and grp["1p"]["wins"] == 9
    assert grp["2p"]["games"] == 10 and grp["2p"]["wins"] == 4

    md = format_diff_markdown(cand, base)
    assert "v3.pt" in md
    assert "+20.0 pp" in md
    assert "`1p` 45.0% (+15.0 pp)" in md
    assert "`2p` 40.0% (+20.0 pp)" in md
    assert "4/4" in md or "7/7" in md
