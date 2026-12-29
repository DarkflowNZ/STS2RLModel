from __future__ import annotations

import http.client
import json
import subprocess
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from spire.web_dashboard import data as D
from spire.web_dashboard import process_mgr as P
from spire.web_dashboard import server as S


def _start_server(repo: Path):
    srv = S.create_server(repo, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


def test_h6_server_rejects_cross_origin_and_non_json_post(tmp_path: Path) -> None:
    (tmp_path / "runs").mkdir()
    srv, port = _start_server(tmp_path)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "POST",
            "/api/settings",
            body='{"poll_interval_ms": 2000}',
            headers={"Content-Type": "text/plain"},
        )
        r1 = conn.getresponse()
        r1.read()
        assert r1.status in (400, 403, 415)

        conn.request(
            "POST",
            "/api/settings",
            body='{"poll_interval_ms": 2000}',
            headers={
                "Content-Type": "application/json",
                "Origin": "https://evil.example",
            },
        )
        r2 = conn.getresponse()
        r2.read()
        assert r2.status == 403

        conn.request(
            "POST",
            "/api/settings",
            body='{"poll_interval_ms": 2000}',
            headers={
                "Content-Type": "application/json",
                "Host": "evil.example",
            },
        )
        r3 = conn.getresponse()
        r3.read()
        assert r3.status == 403

        conn.request(
            "POST",
            "/api/settings",
            body='{"poll_interval_ms": 2000}',
            headers={
                "Content-Type": "application/json",
                "Origin": f"http://127.0.0.1:{port}",
            },
        )
        r4 = conn.getresponse()
        r4.read()
        assert r4.status == 200
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_m13_kill_process_rejects_non_training_and_missing_pid(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = {"execution_mode": "native", "wsl_python": "python3", "wsl_distro": "", "poll_interval_ms": 3000}
    monkeypatch.setattr(P, "_is_windows", lambda: False)

    for fake_cmd in (
        "python3 -m spire.web_dashboard.server spire.train",
        "grep spire.train metrics.log",
        "sh -c ps -eo args | grep spire.train",
    ):
        monkeypatch.setattr(P.subprocess, "check_output", lambda *_a, _c=fake_cmd, **_kw: _c)
        with pytest.raises(PermissionError):
            P.kill_process(settings, 12345)

    def missing_pid(*_a, **_kw):
        raise subprocess.CalledProcessError(1, "ps")

    monkeypatch.setattr(P.subprocess, "check_output", missing_pid)
    with pytest.raises(FileNotFoundError):
        P.kill_process(settings, 99999)


def test_m14_python_atomic_writes_use_unique_temp_files() -> None:
    data_src = Path(D.__file__).read_text(encoding="utf-8")
    pm_src = Path(P.__file__).read_text(encoding="utf-8")
    assert "mkstemp" in data_src or "NamedTemporaryFile" in data_src
    assert "mkstemp" in pm_src or "NamedTemporaryFile" in pm_src


def test_m15_read_jsonl_oserror_does_not_poison_ppo_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "runs" / "r_m15"
    run_dir.mkdir(parents=True)
    metrics = run_dir / "metrics.jsonl"
    metrics.write_text(json.dumps({"kind": "train", "elapsed": 10, "version": 1}) + "\n", encoding="utf-8")

    orig_open = Path.open

    def fail_once(self: Path, *a, **kw):
        if self == metrics:
            raise OSError("transient lock")
        return orig_open(self, *a, **kw)

    monkeypatch.setattr(Path, "open", fail_once)
    with pytest.raises(OSError):
        D.load_ppo_run(tmp_path, "r_m15")

    monkeypatch.setattr(Path, "open", orig_open)
    res = D.load_ppo_run(tmp_path, "r_m15")
    assert res["summary"]["version"] == 1


def test_m16_load_ppo_run_handles_null_outcome_lo(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "r_m16"
    run_dir.mkdir(parents=True)
    row = {
        "kind": "train",
        "elapsed": 10,
        "version": 1,
        "outcomes": {"SILENT|A0": {"n": 1, "win_rate": 0.0, "lo": None, "hi": None}},
    }
    (run_dir / "metrics.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    res = D.load_ppo_run(tmp_path, "r_m16")
    assert res["summary"]["best_train"] is not None


def test_m17_unscoped_log_reads_and_distill_out(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / "r1").mkdir(parents=True)
    (runs / "r1" / "config.json").write_text("{}", encoding="utf-8")
    (runs / ".dashboard_settings.json").write_text("{}", encoding="utf-8")

    with pytest.raises(PermissionError):
        D.tail_log(tmp_path, "r1/config.json")

    srv, port = _start_server(tmp_path)
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/api/distill?file=.dashboard_settings.json")
        r = conn.getresponse()
        r.read()
        assert r.status in (400, 403)
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()

    settings = {"execution_mode": "native", "wsl_python": "python3", "wsl_distro": "", "poll_interval_ms": 3000}
    with pytest.raises(ValueError):
        P.build_distill_args(tmp_path, settings, {"out": "py/spire/web_dashboard/server.py"})
    with pytest.raises(ValueError):
        P.build_distill_args(tmp_path, settings, {"out": "checkpoints/bad.txt"})


def test_l13_wilson_interval_clamps_out_of_range() -> None:
    lo1, hi1 = D._wilson_interval(5, 3)
    lo2, hi2 = D._wilson_interval(-1, 3)
    assert 0.0 <= lo1 <= hi1 <= 1.0
    assert 0.0 <= lo2 <= hi2 <= 1.0


def test_l14_save_sampling_validates_lineup_ascensions(tmp_path: Path) -> None:
    (tmp_path / "runs" / "r_l14").mkdir(parents=True)
    bad_payload = {
        "lineups": [["SILENT", 1.0]],
        "ascensions": [[10, 1.0]],
        "lineup_ascensions": ["not-a-valid-entry"],
    }
    with pytest.raises(ValueError):
        D.save_sampling(tmp_path, "r_l14", bad_payload)


def test_l15_list_and_load_ppo_run_handle_stat_toctou(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "runs" / "r_l15"
    run_dir.mkdir(parents=True)
    metrics = run_dir / "metrics.jsonl"
    metrics.write_text('{"kind": "train"}\n', encoding="utf-8")

    orig_stat = Path.stat
    called = {"n": 0}

    def flaky_stat(self: Path, *a, **kw):
        if self == metrics:
            called["n"] += 1
            if called["n"] >= 2:
                raise FileNotFoundError(str(self))
        return orig_stat(self, *a, **kw)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    rows = D.list_ppo_runs(tmp_path)
    assert len(rows) == 1


def test_l18_parse_distill_log_handles_nan_and_inf(tmp_path: Path) -> None:
    log_p = tmp_path / "distill_nan.log"
    log_p.write_text(
        "iter 5/100 (pT=0.50,lr=1e-4): loss=nan kl=inf hl=1.00 vmse=0.20 ag=50.0% [SI:50.0] ep=1(W=0,fl=5.0) rb=100 | 10.0 samp/s\n",
        encoding="utf-8",
    )
    res = D.parse_distill_log(log_p)
    assert res["summary"]["records"] == 1
    assert res["summary"]["loss"] is None
    assert res["summary"]["kl"] is None
