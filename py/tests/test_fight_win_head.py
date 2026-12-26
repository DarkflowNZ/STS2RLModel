"""Unit tests for zero-init per-combat win auxiliary head (``fight_win_head`` / ``aux_fight_win``)."""
from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.learner import Learner, PPOConfig
from spire.migrate_fight_win_head import (
    migrate_checkpoint,
    migrate_fight_win_head_weights,
    verify_zero_step_fight_win_head,
)
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.rollout import EpisodeMeta, Segment, SegmentEnd
from spire.schema import Kind
from spire.synth import FrameGen
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16, seat_symmetry=True)


def _make_tok(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(coop_features=True, mend_target=True), native=False)


def _mixed_frames(gen: FrameGen) -> list[bytes]:
    rng = np.random.default_rng(505)
    return [
        gen.frame(rng, Kind.COMBAT, n_seats=1),
        gen.frame(rng, Kind.COMBAT, n_seats=2),
        gen.frame(rng, Kind.COMBAT, n_seats=4),
        gen.frame(rng, Kind.CARD_REWARD, n_seats=2),
    ]


def test_fight_win_head_default_off_omitted() -> None:
    assert "fight_win_head" not in model_config_dict(TINY)
    assert "aux_fight_win" not in PPOConfig().to_dict()
    assert model_config_dict(replace(TINY, fight_win_head=True))["fight_win_head"] is True
    assert PPOConfig(aux_fight_win=0.2).to_dict()["aux_fight_win"] == 0.2


@pytest.mark.parametrize("bf16", [False, True])
def test_fight_win_head_zero_step_parity_and_migration(
    vocab: Vocab, catalog: Catalog, gen: FrameGen, tmp_path: Path, bf16: bool
) -> None:
    tok = _make_tok(vocab)
    after_cfg = replace(TINY, fight_win_head=True)
    orig = SpireNet(tok.layout, TINY, catalog).eval()
    mig = SpireNet(tok.layout, after_cfg, catalog).eval()
    mig.load_state_dict(migrate_fight_win_head_weights(orig.state_dict(), mig), strict=True)
    report = verify_zero_step_fight_win_head(orig, mig, tok, _mixed_frames(gen), bf16=bf16)
    assert report["passed"], report
    assert report["fight_win_logit_max_abs"] == 0.0

    if not bf16:
        learner = Learner(SpireNet(tok.layout, TINY), tok, PPOConfig(lr=1e-4, weight_decay=1e-4), device="cpu", fast=False)
        for p in learner.model.parameters():
            p.grad = torch.full_like(p, 0.01)
        learner.opt.step()
        src = tmp_path / "src.pt"
        dst = tmp_path / "dst.pt"
        learner.save(
            src,
            extra={
                "model_config": model_config_dict(TINY),
                "tokenizer": asdict(tok.config),
                "vocab": "synthetic",
                "vocab_hash": int(vocab.hash),
                "catalog": "",
                "catalog_hash": 0,
            },
        )
        summary = migrate_checkpoint(src, dst)
        assert summary["fight_win_head"] is True
        assert summary["added_params"] == 2
        with pytest.raises(AssertionError, match="already exists"):
            migrate_checkpoint(src, dst)
        with pytest.raises(AssertionError, match="already has model.fight_win_head"):
            migrate_checkpoint(dst, tmp_path / "dst2.pt")
        ck_dst = torch.load(dst, map_location="cpu", weights_only=True)
        assert ck_dst["extra"]["model_config"]["fight_win_head"] is True


def _combat_segment(tok: Tokenizer, gen: FrameGen, rng: np.random.Generator, uid: int, *, hp_post: float, hp_mask: bool) -> Segment:
    samples = [tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, n_seats=2))) for _ in range(4)]
    n = len(samples)
    return Segment(
        meta=EpisodeMeta(env_id=uid, episode_uid=uid, characters=(2, 3), ascension=10, seed_id=uid),
        start=0,
        samples=samples,
        actions=np.zeros(n, dtype=np.int64),
        logp=np.full(n, -1.0, dtype=np.float32),
        values=np.zeros(n, dtype=np.float32),
        kinds=np.full(n, int(Kind.COMBAT), dtype=np.int8),
        n_legal=np.array([max(1, int(s.n_actions)) for s in samples], dtype=np.int16),
        policy_version=np.zeros(n, dtype=np.int64),
        end=SegmentEnd.TERMINAL,
        bootstrap_value=0.0,
        rewards=np.zeros(n, dtype=np.float32),
        combat_id=np.ones(n, dtype=np.int32) if hp_mask else np.full(n, -1, dtype=np.int32),
        win=np.full(n, 1.0 if hp_post > 0.0 else 0.0, dtype=np.float32),
        win_mask=np.ones(n, dtype=bool),
        floors_left=np.zeros(n, dtype=np.float32),
        hp_post=np.full(n, hp_post, dtype=np.float32),
        hp_mask=np.full(n, hp_mask, dtype=bool),
    )


def test_fight_win_head_learner_update_trains_on_combat_outcomes(vocab: Vocab, gen: FrameGen) -> None:
    tok = _make_tok(vocab)
    cfg = replace(TINY, fight_win_head=True)
    with pytest.raises(AssertionError, match="model.fight_win_head"):
        Learner(SpireNet(tok.layout, TINY), tok, PPOConfig(aux_fight_win=0.2), device="cpu", fast=False)

    torch.manual_seed(7)
    net = SpireNet(tok.layout, cfg)
    ppo = PPOConfig(epochs=1, minibatch=12, micro_batch=12, lr=5e-3, adv_norm=False, aux_fight_win=1.0)
    learner = Learner(net, tok, ppo, device="cpu", fast=False)

    rng = np.random.default_rng(77)
    segs = [
        _combat_segment(tok, gen, rng, 1, hp_post=0.6, hp_mask=True),
        _combat_segment(tok, gen, rng, 2, hp_post=0.0, hp_mask=True),
        _combat_segment(tok, gen, rng, 3, hp_post=0.0, hp_mask=False),  # out of combat -> masked
    ]
    m1 = learner.update(segs)
    assert "loss_fight_win" in m1 and "fight_win_acc" in m1
    assert torch.count_nonzero(learner.model.fight_win_head.weight) > 0
    for _ in range(4):
        m_last = learner.update(segs)
    assert m_last["loss_fight_win"] < m1["loss_fight_win"], (m1["loss_fight_win"], m_last["loss_fight_win"])
