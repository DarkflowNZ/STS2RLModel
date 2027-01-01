"""Unit tests for adaptive co-op curriculum and ``sysutil.trim_process_memory``."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from spire.sysutil import trim_process_memory

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "coop_curriculum.py"
_SPEC = importlib.util.spec_from_file_location("coop_curriculum", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_rebalance_preserves_group_totals_and_boosts_weak_lineups() -> None:
    sampling = {
        "lineups": [
            ["IRONCLAD", 0.24],
            ["SILENT", 0.24],
            ["IRONCLAD+SILENT", 0.26],
            ["DEFECT+REGENT", 0.26],
        ],
    }
    outcomes = {
        "IRONCLAD|A10": {"n": 100, "win_rate": 0.47},
        "SILENT|A10": {"n": 100, "win_rate": 0.10},
        "IRONCLAD+SILENT|A10": {"n": 60, "win_rate": 0.12},
        "DEFECT+REGENT|A10": {"n": 60, "win_rate": 0.40},
    }
    updated, _ = _MOD.compute_rebalanced_sampling(sampling, outcomes, min_games=30, min_mult=0.5, max_mult=2.0)
    ws = {name: w for name, w in updated["lineups"]}
    assert ws["IRONCLAD"] + ws["SILENT"] == pytest.approx(0.48, abs=1e-5)
    assert ws["IRONCLAD+SILENT"] + ws["DEFECT+REGENT"] == pytest.approx(0.52, abs=1e-5)
    assert ws["SILENT"] > 0.24 > ws["IRONCLAD"]
    assert ws["IRONCLAD+SILENT"] > 0.26 > ws["DEFECT+REGENT"]
    for name, orig_w in sampling["lineups"]:
        ratio = ws[name] / orig_w
        assert 0.5 - 1e-5 <= ratio <= 2.0 + 1e-5


def test_rebalance_ignores_low_sample_lineups() -> None:
    sampling = {
        "lineups": [
            ["IRONCLAD", 0.20],
            ["SILENT", 0.20],
            ["DEFECT", 0.20],
        ],
    }
    outcomes = {
        "IRONCLAD|A10": {"n": 100, "win_rate": 0.50},
        "SILENT|A10": {"n": 100, "win_rate": 0.10},
        "DEFECT|A10": {"n": 5, "win_rate": 0.00},  # below min_games -> neutral median
    }
    updated, _ = _MOD.compute_rebalanced_sampling(sampling, outcomes, min_games=30)
    ws = {name: w for name, w in updated["lineups"]}
    assert sum(ws.values()) == pytest.approx(0.60, abs=1e-5)
    assert ws["SILENT"] > ws["DEFECT"] > ws["IRONCLAD"]


def test_a10_ramp_on_strong_a5_winrate() -> None:
    sampling = {
        "lineups": [["DEFECT+IRONCLAD", 0.10]],
        "lineup_ascensions": [["DEFECT+IRONCLAD", [[5, 0.25], [10, 0.75]]]],
    }
    outcomes = {
        "DEFECT+IRONCLAD|A5": {"n": 50, "win_rate": 0.65},
        "DEFECT+IRONCLAD|A10": {"n": 50, "win_rate": 0.20},
    }
    updated, lines = _MOD.compute_rebalanced_sampling(sampling, outcomes, min_games=30, a10_ramp_wr=0.55)
    assert updated["lineup_ascensions"] == [["DEFECT+IRONCLAD", [[5, 0.1], [10, 0.9]]]]
    assert any("ramp DEFECT+IRONCLAD" in ln for ln in lines)


def test_trim_process_memory_smoke() -> None:
    res = trim_process_memory()
    assert isinstance(res, bool)


def test_rebalance_seat_groups_boosts_lagging_2p_within_bounds() -> None:
    sampling = {
        "lineups": [
            ["IRONCLAD", 0.15],
            ["SILENT", 0.15],
            ["IRONCLAD+SILENT", 0.20],
            ["DEFECT+NECROBINDER", 0.20],
            ["IRONCLAD+SILENT+DEFECT", 0.30],
        ],
        "ascensions": [[10, 1.0]],
    }
    outcomes = {
        "IRONCLAD|A10": {"n": 50, "win_rate": 0.56},
        "SILENT|A10": {"n": 50, "win_rate": 0.44},
        "IRONCLAD+SILENT|A10": {"n": 50, "win_rate": 0.30},
        "DEFECT+NECROBINDER|A10": {"n": 50, "win_rate": 0.36},
        "IRONCLAD+SILENT+DEFECT|A10": {"n": 50, "win_rate": 0.75},
    }

    def _group_sums(s: dict) -> dict[int, float]:
        out: dict[int, float] = {}
        for name, w in s["lineups"]:
            k = str(name).count("+") + 1
            out[k] = out.get(k, 0.0) + float(w)
        return out

    # Default keeps group sums intact
    unchanged, lines_off = _MOD.compute_rebalanced_sampling(sampling, outcomes, min_games=30)
    gs_base = _group_sums(sampling)
    gs_off = _group_sums(unchanged)
    for k in gs_base:
        assert gs_off[k] == pytest.approx(gs_base[k], abs=1e-4)
    assert not any(ln.startswith("seat-group ") for ln in lines_off)

    # Opt-in boosts 2p (33% WR) and trims 3p (75% WR) within [0.7, 1.5]
    updated, lines_on = _MOD.compute_rebalanced_sampling(
        sampling,
        outcomes,
        min_games=30,
        rebalance_seat_groups=True,
        seat_min_mult=0.7,
        seat_max_mult=1.5,
    )
    gs_new = _group_sums(updated)
    assert sum(gs_new.values()) == pytest.approx(sum(gs_base.values()), abs=1e-4)
    assert gs_new[2] > gs_base[2]
    assert gs_new[3] < gs_base[3]
    for k in gs_base:
        ratio = gs_new[k] / gs_base[k]
        assert 0.7 - 1e-4 <= ratio <= 1.5 + 1e-4
    assert any(ln.startswith("seat-group 2p:") for ln in lines_on)
    assert any(ln.startswith("seat-group 3p:") for ln in lines_on)


def test_a10_ramp_uses_pooled_seat_group_when_per_lineup_n_is_low() -> None:
    sampling = {
        "lineups": [
            ["DEFECT+IRONCLAD", 0.05],
            ["IRONCLAD+SILENT", 0.05],
            ["REGENT+SILENT", 0.05],
        ],
        "lineup_ascensions": [
            ["DEFECT+IRONCLAD", [[5, 0.25], [10, 0.75]]],
            ["IRONCLAD+SILENT", [[5, 0.25], [10, 0.75]]],
            ["REGENT+SILENT", [[5, 0.25], [10, 0.75]]],
        ],
    }
    outcomes = {
        "DEFECT+IRONCLAD|A5": {"n": 12, "win_rate": 0.75},
        "IRONCLAD+SILENT|A5": {"n": 10, "win_rate": 0.70},
        "REGENT+SILENT|A5": {"n": 11, "win_rate": 0.80},
    }
    updated, lines = _MOD.compute_rebalanced_sampling(sampling, outcomes, min_games=30, a10_ramp_wr=0.55)
    for _name, pairs in updated["lineup_ascensions"]:
        assert pairs == [[5, 0.1], [10, 0.9]]
    assert sum("[pooled 2p]" in ln for ln in lines) == 3


def test_repeated_steps_anchored_to_base_weights_do_not_compound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    run_dir = tmp_path / "demo-run"
    run_dir.mkdir()
    base_lineups = [
        ["IRONCLAD", 0.10],
        ["SILENT", 0.20],
        ["NECROBINDER", 0.20],
    ]
    (run_dir / "config.json").write_text(
        json.dumps({"episodes": {"lineups": base_lineups}}),
        encoding="utf-8",
    )
    (run_dir / "sampling.json").write_text(
        json.dumps({
            "lineups": [["IRONCLAD", 0.01], ["SILENT", 0.29], ["NECROBINDER", 0.20]],
            "ascensions": [[10, 1.0]],
            "lineup_ascensions": [["IRONCLAD+SILENT", [[10, 1.0]]]],
        }),
        encoding="utf-8",
    )
    metrics_row = {
        "kind": "train",
        "version": 100,
        "outcomes": {
            "IRONCLAD|A10": {"n": 50, "win_rate": 0.60},
            "SILENT|A10": {"n": 50, "win_rate": 0.10},
            "NECROBINDER|A10": {"n": 50, "win_rate": 0.10},
        },
    }
    (run_dir / "metrics.jsonl").write_text(json.dumps(metrics_row) + "\n", encoding="utf-8")
    monkeypatch.setattr(_MOD, "RUNS", tmp_path)

    for _ in range(10):
        _MOD.step("demo-run", min_games=30, min_mult=0.5, max_mult=2.0)

    final = json.loads((run_dir / "sampling.json").read_text(encoding="utf-8"))
    ws = {name: w for name, w in final["lineups"]}
    base = dict(base_lineups)
    assert sum(ws.values()) == pytest.approx(sum(base.values()), abs=1e-4)
    for name, bw in base.items():
        ratio = ws[name] / bw
        assert 0.5 - 1e-4 <= ratio <= 2.0 + 1e-4
    assert final["lineup_ascensions"] == [["IRONCLAD+SILENT", [[10, 1.0]]]]
