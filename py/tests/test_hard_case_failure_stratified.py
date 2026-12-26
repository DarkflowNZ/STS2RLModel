"""Unit tests for failure-stratified mid-run restarts in ``spire.hard_case``."""
from __future__ import annotations

import numpy as np

from spire.hard_case import FailureStratumTracker, ForkSnapshotBank, HardCaseConfig


def test_failure_stratified_default_off() -> None:
    cfg = HardCaseConfig()
    assert cfg.failure_stratified is False

    cfg_on = HardCaseConfig(
        mode="mixed",
        p_hard=0.4,
        p_fork=0.5,
        fork_floor_min=6,
        fork_floor_max=48,
        failure_stratified=True,
        failure_window=200,
        failure_stratum_width=6,
        failure_min_samples=10,
        fork_actors=1,
    )
    fork_cfg = cfg_on.for_actor(0, 2)
    plain_cfg = cfg_on.for_actor(1, 2)
    assert fork_cfg.failure_stratified is True
    assert fork_cfg.failure_window == 200
    assert fork_cfg.failure_stratum_width == 6
    assert fork_cfg.failure_min_samples == 10
    assert plain_cfg.failure_stratified is False


def test_failure_stratum_tracker_window_and_weights() -> None:
    tr = FailureStratumTracker(window=50, stratum_width=6, min_samples=10)
    assert not tr.ready
    for _ in range(9):
        tr.record_loss(42)
    assert not tr.ready
    assert tr.weight_for_floor(40) == 1.0
    assert tr.weight_for_floor(8) == 1.0

    # Record 35 more losses in Act 3 (floor 42, stratum 7) and 4 in Act 1 (floor 8, stratum 1).
    for _ in range(35):
        tr.record_loss(42)
    for _ in range(4):
        tr.record_loss(8)
    assert tr.ready
    assert tr.count == 48
    assert tr.weight_for_floor(42) > 5.0 * tr.weight_for_floor(8)
    assert tr.weight_for_floor(40) > 4.0 * tr.weight_for_floor(8)

    # Overflow window: push 50 losses at floor 10 (stratum 1); old Act 3 losses must be evicted.
    for _ in range(50):
        tr.record_loss(10)
    assert tr.count == 50
    assert tr.distribution() == {1: 1.0}
    assert tr.weight_for_floor(8) > 10.0 * tr.weight_for_floor(40)


def test_fork_bank_stratified_sampling_and_eviction() -> None:
    tr = FailureStratumTracker(window=100, stratum_width=6, min_samples=10)
    for _ in range(40):
        tr.record_loss(42)  # stratum 7 (Act 3 / double boss)
    for _ in range(2):
        tr.record_loss(8)   # stratum 1 (Act 1)

    cfg = HardCaseConfig(mode="midrun_fork", p_hard=0.5, fork_bank_size=4, max_replays=1000, max_age_updates=0)
    bank = ForkSnapshotBank(cfg, failure_tracker=tr)
    for slot, fl in ((0, 6), (1, 8), (2, 38), (3, 42)):
        ok, evicted = bank.commit(slot, fork_floor=fl, added_version=0)
        assert ok and not evicted

    rng = np.random.default_rng(123)
    picks = []
    for _ in range(200):
        entry, is_final, _ = bank.sample(rng, current_version=0)
        assert entry is not None and not is_final
        picks.append(entry.fork_floor)
    act3_frac = sum(1 for fl in picks if fl >= 36) / len(picks)
    assert act3_frac > 0.75, f"expected >75% Act-3 picks, got {act3_frac:.3f}"

    # Committing a 5th snapshot at floor 40 must evict an Act-1 snapshot, keeping both Act-3 slots.
    ok, evicted = bank.commit(4, fork_floor=40, added_version=0)
    assert ok and len(evicted) == 1
    assert evicted[0] in (0, 1), f"expected Act-1 slot evicted, got {evicted}"


def test_fork_bank_off_matches_uniform_exactly() -> None:
    cfg = HardCaseConfig(mode="midrun_fork", p_hard=0.5, fork_bank_size=4, max_replays=1000, max_age_updates=0)
    bank_none = ForkSnapshotBank(cfg, failure_tracker=None)
    unready_tr = FailureStratumTracker(window=100, stratum_width=6, min_samples=20)
    unready_tr.record_loss(42)
    bank_unready = ForkSnapshotBank(cfg, failure_tracker=unready_tr)
    for bank in (bank_none, bank_unready):
        for slot, fl in ((0, 6), (1, 8), (2, 38), (3, 42)):
            bank.commit(slot, fork_floor=fl, added_version=0)

    r1 = np.random.default_rng(999)
    r2 = np.random.default_rng(999)
    seq1 = [bank_none.sample(r1, current_version=0)[0].slot_idx for _ in range(50)]
    seq2 = [bank_unready.sample(r2, current_version=0)[0].slot_idx for _ in range(50)]
    assert seq1 == seq2
