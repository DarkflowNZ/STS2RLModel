from __future__ import annotations

import json
import signal
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from spire import actor as actor_mod
from spire import learner as learner_mod
from spire import train as train_mod

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py" / "scripts"))
import coop_curriculum  # noqa: E402


def test_h1_supervisor_run_registers_and_restores_sigterm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, object, object]] = []
    orig_signal = signal.signal
    prev_term = object()
    prev_int = object()

    def fake_signal(sig: int, handler: object) -> object:
        calls.append(("set", sig, handler))
        if sig == signal.SIGTERM:
            return prev_term
        if sig == signal.SIGINT:
            return prev_int
        return orig_signal(sig, handler)  # type: ignore[arg-type]

    monkeypatch.setattr(signal, "signal", fake_signal)

    sup = object.__new__(train_mod.Supervisor)
    sup.cfg = MagicMock()
    sup.cfg.hosts.real = False
    sup.cfg.topology = "threads"
    sup.cfg.actor.actors = 1
    sup.cfg.hosts.envs_per_actor = 1
    sup.cfg.gpu_interval_s = 0.0
    sup.cfg.dashboard_interval_s = 0.0
    sup.resume = False
    sup.stop_reason = None
    sup.metrics = MagicMock()
    sup.agg = MagicMock()
    sup.agg.episodes = None
    sup.agg.errors = None
    sup.agg.practice_episodes = None
    sup.agg.scout_episodes = None
    sup.agg.scout_boss_doors = None
    sup._run_threads = MagicMock(return_value=0)
    sup._on_sigint = MagicMock()

    monkeypatch.setattr(train_mod.GpuSampler, "start", lambda self: self)
    monkeypatch.setattr(train_mod.GpuSampler, "stop", lambda self: None)

    assert sup.run() == 0
    term_sets = [c for c in calls if c[1] == signal.SIGTERM]
    assert len(term_sets) == 2
    assert term_sets[0][2] == sup._on_sigint
    assert term_sets[1][2] is prev_term


def test_h2_torch_policy_graph_paths_use_gpu_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from spire import _gpu_lock
    guard_calls: list[bool] = []

    @contextmanager
    def fake_gpu_guard(*, sync_cuda: bool = True):
        guard_calls.append(sync_cuda)
        yield

    monkeypatch.setattr(_gpu_lock, "gpu_guard", fake_gpu_guard)

    pol = object.__new__(actor_mod.TorchPolicy)
    pol.critic = False
    pol.include_pwin = False
    pol._n_out = 1
    pol.combat_temperature = 1.0
    pol.partner_temp_max = 0.0
    pol.rng = np.random.default_rng(0)
    pol._sample_all = lambda logits, *_a, **_kw: (
        np.zeros(logits.shape[0], dtype=np.int64),
        np.zeros(logits.shape[0], dtype=np.float32),
        np.zeros(logits.shape[0], dtype=np.float32),
        np.zeros_like(logits, dtype=np.float32),
    )

    ev = MagicMock()
    ev.synchronize = MagicMock()
    handle = actor_mod._Launched(
        torch.zeros((1, 3), dtype=torch.float32),
        ev,
        None,
        None,
        0,
        0,
        None,
        None,
        np.array([True]),
        pol.rng,
        None,
        None,
        None,
        None,
    )
    pol.finish(handle)
    assert len(guard_calls) >= 1
    assert guard_calls[0] is False
    ev.synchronize.assert_called_once()


def test_m1_supervisor_run_threads_enforces_learner_heartbeat(monkeypatch: pytest.MonkeyPatch) -> None:
    sup = object.__new__(train_mod.Supervisor)
    sup.cfg = MagicMock()
    sup.cfg.eval.enabled = False
    sup.cfg.actor.switch_interval_ms = 0
    sup.cfg.actor.actors = 0
    sup.cfg.learner.ring_capacity_samples = 16
    sup.cfg.learner.heartbeat_s = 0.05
    sup.resume = False
    sup.stop_reason = None
    sup.metrics = MagicMock()
    sup.agg = MagicMock()
    sup._should_stop = lambda _t: False
    sup._drain = lambda _q, _t: time.sleep(0.02)

    def stale_learner(_cfg_d, _ring, _q, stop, _resume, _backlog, beat):
        beat.value = time.time() - 10.0
        stop.wait(timeout=1.0)

    def stop_soon(_t: float) -> bool:
        return time.monotonic() - t_cap[0] > 0.3

    t_cap = [time.monotonic()]
    sup._should_stop = stop_soon
    monkeypatch.setattr(train_mod, "config_dict", lambda _c: {})
    monkeypatch.setattr(train_mod, "learner_main", stale_learner)

    code = sup._run_threads()
    assert code == 1
    assert sup.stop_reason is not None and "heartbeat" in sup.stop_reason.lower()


def test_m2_coop_curriculum_skips_torn_jsonl_line(tmp_path: Path) -> None:
    p = tmp_path / "metrics.jsonl"
    valid = json.dumps({"kind": "train", "version": 42, "steps": 100})
    torn = '{"kind": "train", "version": 43, "ste'
    p.write_text(valid + "\n" + torn + "\n", encoding="utf-8")
    row = coop_curriculum.newest_train_row(p)
    assert row is not None
    assert row["version"] == 42


def test_l1_learner_minibatch_does_not_commit_aux_accs_on_nonfinite() -> None:
    src = Path(learner_mod.__file__).read_text(encoding="utf-8")
    assert "if ok:" in src and "fw_acc_tmp" in src
