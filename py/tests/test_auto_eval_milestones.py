"""Unit tests for py/scripts/auto_eval_milestones.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import auto_eval_milestones as aem


def test_version_and_milestone_selection(tmp_path: Path) -> None:
    run_dir = tmp_path / "coop-multichar-v3-moe8"
    run_dir.mkdir()
    out_dir = tmp_path / "coop"
    out_dir.mkdir()

    assert aem.latest_run_version(run_dir) is None
    (run_dir / "metrics.jsonl").write_text(
        "\n".join([
            json.dumps({"kind": "train", "version": 1074}),
            json.dumps({"kind": "learner", "updates": 1200}),
            json.dumps({"kind": "train", "version": 1380}),
        ]) + "\n",
        encoding="utf-8",
    )
    assert aem.latest_run_version(run_dir) == 1380

    (out_dir / "eval_coop-multichar-v3-moe8_v1225.json").write_text("{}", encoding="utf-8")
    (out_dir / "eval_other_v1375.json").write_text("{}", encoding="utf-8")
    done = aem.completed_milestones(out_dir, "coop-multichar-v3-moe8")
    assert done == {1225}

    # Picks highest due milestone <= current version not in done
    assert aem.next_due_milestone(1380, [1225, 1375, 1525], done) == 1375
    assert aem.next_due_milestone(1500, [1225, 1375, 1525], {1225, 1375}) is None
    assert aem.next_due_milestone(1600, [1225, 1375, 1525], set()) == 1525


def test_dry_run_once_exits_zero(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "coop-multichar-v3-moe8"
    run_dir.mkdir()
    out_dir = tmp_path / "coop"
    out_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(json.dumps({"kind": "train", "version": 1250}) + "\n", encoding="utf-8")

    rc = aem.main([
        "--run", "coop-multichar-v3-moe8",
        "--run-dir", str(run_dir),
        "--out-dir", str(out_dir),
        "--milestones", "1225,1375",
        "--once",
        "--dry-run",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DRY RUN due=v1225" in out
    assert not (run_dir / "milestone_evals.md").exists()


def test_check_only_exit_codes(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "coop-multichar-v3-moe8"
    run_dir.mkdir()
    out_dir = tmp_path / "coop"
    out_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(json.dumps({"kind": "train", "version": 1617}) + "\n", encoding="utf-8")

    rc_none = aem.main([
        "--run", "coop-multichar-v3-moe8",
        "--run-dir", str(run_dir),
        "--out-dir", str(out_dir),
        "--every", "250",
        "--start", "1850",
        "--check-only",
    ])
    assert rc_none == 2

    (run_dir / "metrics.jsonl").write_text(json.dumps({"kind": "train", "version": 1852}) + "\n", encoding="utf-8")
    rc_due = aem.main([
        "--run", "coop-multichar-v3-moe8",
        "--run-dir", str(run_dir),
        "--out-dir", str(out_dir),
        "--every", "250",
        "--start", "1850",
        "--check-only",
    ])
    assert rc_due == 0
    assert capsys.readouterr().out.strip() == "1850"

    (out_dir / "eval_coop-multichar-v3-moe8_v1850.json").write_text("{}", encoding="utf-8")
    rc_done = aem.main([
        "--run", "coop-multichar-v3-moe8",
        "--run-dir", str(run_dir),
        "--out-dir", str(out_dir),
        "--every", "250",
        "--start", "1850",
        "--check-only",
    ])
    assert rc_done == 2
