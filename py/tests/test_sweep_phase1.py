from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import auto_eval_milestones as aem
import coop_curriculum as cc
from spire import _gpu_lock
from spire.distributions import choice_uniform_probs_numpy, encoded_choice_keys, sample_choice_keys
from spire.exit_buffer import ExitBuffer, ExitRecord, save_exit_shard
from spire.learner import MemoryWeightChannel, _Accum
from spire.proto import parse_frame
from spire.schema import ActionCol, Kind
from spire.solo_anchor import AnchorCache, SoloAnchorBank, SoloAnchorConfig
from spire.synth import FrameGen, random_frame
from spire.sysutil import cuda_blocking_sync
from spire.tokenize import Ent, SampleBlock, Tokenizer
from spire.vocab import Vocab


def _ref_choice_uniform(legal: np.ndarray, keys: np.ndarray) -> np.ndarray:
    probability = np.zeros(legal.shape, np.float64)
    for i in range(len(legal)):
        keep = legal[i] & (keys[i] != -2)
        eff = keep if keep.any() else legal[i]
        _, inverse, counts = np.unique(keys[i, eff], return_inverse=True, return_counts=True)
        probability[i, eff] = 1.0 / (len(counts) * counts[inverse])
    return probability


def test_choice_uniform_vectorized_parity() -> None:
    rng = np.random.default_rng(7)
    for _ in range(25):
        b = int(rng.integers(1, 16))
        a = int(rng.integers(1, 20))
        legal = rng.random((b, a)) > 0.35
        legal[:, 0] = True
        keys = rng.integers(-2, 6, size=(b, a), dtype=np.int64)
        keys[~legal] = -1
        got = choice_uniform_probs_numpy(legal, keys)
        ref = _ref_choice_uniform(legal, keys)
        assert np.allclose(got, ref, atol=1e-15, rtol=1e-15)
    empty = np.zeros((0, 4), dtype=bool)
    assert choice_uniform_probs_numpy(empty, np.zeros((0, 4), dtype=np.int64)).shape == (0, 4)


def test_encoded_choice_keys_matches_sample_choice_keys(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(11)
    frames = [parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=1)) for _ in range(6)]
    enc = tok.encode_batch(frames)
    na = max(int(enc.counts[i, 3]) for i in range(len(frames)))
    verb_slot = tok.layout.slot(Ent.ACTION, ActionCol.VERB)
    samples = [enc.sample(i) for i in range(len(frames))]
    ref = sample_choice_keys(samples, verb_slot, na, exclude_discard_potion=True)
    got = encoded_choice_keys(enc, 0, len(frames), verb_slot, na, exclude_discard_potion=True)
    assert np.array_equal(got, ref)
    mask = np.array([True, False, True, False, True, False])
    got_masked = encoded_choice_keys(enc, 0, len(frames), verb_slot, na, exclude_discard_potion=True, row_mask=mask)
    for i in range(len(frames)):
        if mask[i]:
            assert np.array_equal(got_masked[i], ref[i])
        else:
            assert (got_masked[i] == -1).all()


def test_collate_block_exact_parity(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(19)
    samples = [tok.encode(parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=1))) for _ in range(8)]
    blk = SampleBlock.from_samples(samples)
    idx = np.array([5, 0, 3, 7, 2], dtype=np.int64)
    got = tok.collate_block(blk, idx)
    ref = tok.collate([samples[int(i)] for i in idx])
    assert set(got.keys()) == set(ref.keys())
    for k in ref:
        assert torch.equal(got[k], ref[k]), f"mismatch on {k}"


def test_memory_weight_channel_round_trip() -> None:
    ch = MemoryWeightChannel()
    assert ch.poll(-1) is None
    assert ch.latest_version() == -1
    sd = {"w": torch.tensor([1.0, 2.0])}
    ch.publish(sd, 3)
    assert ch.latest_version() == 3
    assert ch.poll(3) is None
    got = ch.poll(2)
    assert got is not None
    ver, got_sd = got
    assert ver == 3
    assert torch.equal(got_sd["w"], sd["w"])


def test_gpu_lock_sync_exception_does_not_deadlock() -> None:
    orig_enabled = _gpu_lock.ENABLED
    _gpu_lock.ENABLED = True
    try:
        with patch("torch.cuda.is_available", return_value=True), patch(
            "torch.cuda.synchronize", side_effect=RuntimeError("hip sync fail")
        ):
            with pytest.raises(RuntimeError, match="hip sync fail"):
                with _gpu_lock.gpu_guard(sync_cuda=True):
                    pass
        acquired = threading.Event()

        def worker() -> None:
            with _gpu_lock.gpu_guard(sync_cuda=False):
                acquired.set()

        t = threading.Thread(target=worker)
        t.start()
        assert acquired.wait(timeout=2.0)
        t.join(timeout=2.0)
    finally:
        _gpu_lock.ENABLED = orig_enabled


def test_exit_buffer_reingests_overwritten_shard(vocab: Vocab, gen: FrameGen, tmp_path: Path) -> None:
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(23)
    s1 = tok.encode(parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=1)))
    s2 = tok.encode(parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=1)))
    buf = ExitBuffer(tmp_path, capacity=16, max_age_updates=100, min_gain=0.0)
    rec1 = ExitRecord(
        sample=s1,
        target_action=0,
        legal_mask=None,
        cand_rows=(0,),
        greedy_action=0,
        gain=0.1,
        gain_s2=0.0,
        t_stat=2.0,
        dv_after=0.0,
        p_old=0.5,
        p_group_old=0.5,
        teacher_version=10,
        stage="combat",
        verb="PLAY_CARD",
    )
    save_exit_shard(tmp_path, 0, 1, [rec1], max_shards=10)
    ing1, _, _ = buf.poll_and_evict(10)
    assert ing1 == 1
    assert len(buf) == 1
    time.sleep(0.02)
    rec2 = ExitRecord(
        sample=s2,
        target_action=0,
        legal_mask=None,
        cand_rows=(0,),
        greedy_action=0,
        gain=0.2,
        gain_s2=0.0,
        t_stat=2.5,
        dv_after=0.0,
        p_old=0.4,
        p_group_old=0.4,
        teacher_version=11,
        stage="combat",
        verb="PLAY_CARD",
    )
    save_exit_shard(tmp_path, 0, 1, [rec2], max_shards=10)
    ing2, _, _ = buf.poll_and_evict(11)
    assert ing2 == 1
    assert len(buf) == 2


def test_coop_curriculum_normalized_and_no_deadlock() -> None:
    sampling = {
        "lineups": [["IRONCLAD+SILENT", 1.0]],
        "lineup_ascensions": [["IRONCLAD+SILENT", [[5, 1.0], [10, 1.0]]]],
    }
    outcomes = {
        "IRONCLAD+SILENT|A5": {"n": 50, "win_rate": 0.80},
        "IRONCLAD+SILENT|A10": {"n": 50, "win_rate": 0.50},
    }
    out, _ = cc.compute_rebalanced_sampling(sampling, outcomes, min_games=20, a10_ramp_wr=0.60)
    pairs = dict(out["lineup_ascensions"][0][1])
    assert pairs[10] == pytest.approx(0.90, abs=1e-6)

    sampling2 = {
        "lineups": [["IRONCLAD+SILENT", 1.0]],
        "lineup_ascensions": [["IRONCLAD+SILENT", [[5, 0.1], [10, 0.9]]]],
    }
    outcomes2 = {
        "IRONCLAD+SILENT|A5": {"n": 2, "win_rate": 0.0},
        "IRONCLAD+SILENT|A10": {"n": 50, "win_rate": 0.45},
    }
    out2, _ = cc.compute_rebalanced_sampling(sampling2, outcomes2, min_games=20, a10_ramp_wr=0.60)
    pairs2 = dict(out2["lineup_ascensions"][0][1])
    assert pairs2[10] == pytest.approx(1.0, abs=1e-6)


def test_auto_eval_require_checkpoint_flag(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(
        "\n".join([
            json.dumps({"kind": "checkpoint", "version": 2338}),
            json.dumps({"kind": "learner", "version": 2355}),
        ]) + "\n",
        encoding="utf-8",
    )
    assert aem.latest_run_version(run_dir) == 2355
    assert aem.latest_checkpoint_version(run_dir) == 2338
    rc = aem.main([
        "--run", "run",
        "--run-dir", str(run_dir),
        "--out-dir", str(out_dir),
        "--milestones", "2350",
        "--require-checkpoint",
        "--check-only",
    ])
    assert rc == 2


def test_cuda_blocking_sync_rocm_no_assert() -> None:
    with patch("sys.platform", "linux"), patch("torch.version.cuda", None):
        assert cuda_blocking_sync(0) is False


def test_solo_anchor_cached_explicit_indices_parity() -> None:
    bank = object.__new__(SoloAnchorBank)
    bank.smooth = None
    cache = AnchorCache(
        row_to_slot=torch.tensor([1, -1, 0, -1], dtype=torch.long),
        row_to_slot_np=np.array([1, -1, 0, -1], dtype=np.int64),
        t_logits=torch.tensor([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.0]], dtype=torch.float32),
        t_value=torch.tensor([0.2, -0.3], dtype=torch.float32),
    )
    s_logits = torch.tensor(
        [[0.2, 0.1, -0.1, float("-inf")],
         [0.0, 0.0, 0.0, 0.0],
         [0.3, -0.2, 0.4, float("-inf")],
         [0.0, 0.0, 0.0, 0.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    s_value = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32, requires_grad=True)
    pmf = torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    row_idx = torch.arange(4, dtype=torch.long)
    cfg = SoloAnchorConfig(pi_coef=0.08, v_coef=0.1, solo_only=True)
    acc_ref = torch.zeros(5, dtype=torch.float32)
    acc_opt = torch.zeros(5, dtype=torch.float32)
    loss_ref = bank.compute_loss_cached(cache, row_idx, s_logits, s_value, pmf, 2.0, 4.0, None, cfg, acc_ref)
    anch_pos = torch.tensor([0, 2], dtype=torch.long)
    sub_slots = torch.tensor([1, 0], dtype=torch.long)
    loss_opt = bank.compute_loss_cached(
        cache, row_idx, s_logits, s_value, pmf, 2.0, 4.0, None, cfg, acc_opt,
        has_anchor=True, anch_pos=anch_pos, sub_slots=sub_slots,
    )
    assert torch.equal(loss_ref, loss_opt)
    assert torch.equal(acc_ref, acc_opt)


def test_accum_snapshot_restore() -> None:
    acc = _Accum(torch.device("cpu"))
    acc.kl.fill_(1.5)
    acc.n_pol.fill_(3.0)
    snap = acc.snapshot()
    acc.kl.fill_(float("nan"))
    acc.n_pol.fill_(99.0)
    acc.restore(snap)
    assert float(acc.kl) == 1.5
    assert float(acc.n_pol) == 3.0
