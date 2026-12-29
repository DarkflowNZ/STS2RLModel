"""Unit tests for multi-teacher per-character solo KL anchoring (``spire.solo_anchor``)."""
from __future__ import annotations

import copy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from spire.coop_migration import migrate_coop_features_weights
from spire.learner import Learner, PPOConfig
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.rollout import EpisodeMeta, Segment, SegmentEnd
from spire.schema import Kind
from spire.solo_anchor import N_ANCHOR_ACC, SoloAnchorBank, SoloAnchorConfig
from spire.synth import FrameGen
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Vocab

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16, seat_symmetry=True)
TINY_SOLO = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16, seat_symmetry=False)


def _coop_tok(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(coop_features=True, mend_target=True), native=False)


def _solo_tok(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(coop_features=False, mend_target=False), native=False)


def _make_sample(tok: Tokenizer, gen: FrameGen, rng: np.random.Generator, kind: Kind, n_seats: int, char_ids: tuple[int, ...]):
    s = tok.encode(parse_frame(gen.frame(rng, kind, n_seats=n_seats)))
    cond = s.cond.copy()
    cond[1] = n_seats
    for idx, cid in enumerate(char_ids[:4]):
        cond[2 + idx] = cid
    s.cond[:] = cond
    return s


def _make_segment(samples: list, ep_uid: int, chars: tuple[int, ...], rng: np.random.Generator, reward_win: float = 1.0) -> Segment:
    n = len(samples)
    actions = np.array([0 for _ in samples], dtype=np.int64)
    logp = np.full(n, -1.0, dtype=np.float32)
    rewards = np.zeros(n, dtype=np.float32)
    rewards[-1] = reward_win
    values = np.zeros(n, dtype=np.float32)
    kinds = np.full(n, int(Kind.COMBAT), dtype=np.int8)
    n_legal = np.array([max(1, int(s.n_actions)) for s in samples], dtype=np.int16)
    policy_version = np.zeros(n, dtype=np.int64)
    meta = EpisodeMeta(env_id=ep_uid, episode_uid=ep_uid, characters=chars, ascension=10, seed_id=ep_uid)
    return Segment(
        meta=meta,
        start=0,
        samples=samples,
        actions=actions,
        logp=logp,
        values=values,
        kinds=kinds,
        n_legal=n_legal,
        policy_version=policy_version,
        end=SegmentEnd.TERMINAL,
        bootstrap_value=0.0,
        rewards=rewards,
        combat_id=np.ones(n, dtype=np.int32),
        win=np.ones(n, dtype=np.float32),
        win_mask=np.ones(n, dtype=bool),
        floors_left=np.zeros(n, dtype=np.float32),
        hp_post=np.zeros(n, dtype=np.float32),
        hp_mask=np.zeros(n, dtype=bool),
    )


def _save_teacher(path, net: SpireNet, tok: Tokenizer, mcfg: ModelConfig, vocab: Vocab) -> None:
    ck = {
        "format": 1,
        "ema": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "model": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
        "extra": {
            "model_config": model_config_dict(mcfg),
            "tokenizer": asdict(tok.config),
            "vocab": "synthetic",
            "vocab_hash": int(vocab.hash),
            "catalog": "",
            "catalog_hash": 0,
        },
    }
    torch.save(ck, path)


def test_solo_anchor_default_off_omitted_from_config_dict() -> None:
    cfg = PPOConfig()
    assert not cfg.solo_anchor.on
    assert "solo_anchor" not in cfg.to_dict()


def test_solo_anchor_routes_by_character_and_skips_coop(vocab: Vocab, gen: FrameGen) -> None:
    tok = _coop_tok(vocab)
    rng = np.random.default_rng(11)
    cid_a = vocab["character"].index["IRONCLAD"]
    cid_b = vocab["character"].index["SILENT"]
    cid_c = vocab["character"].index["DEFECT"]

    torch.manual_seed(1)
    t_a = SpireNet(tok.layout, TINY).eval().requires_grad_(False)
    torch.manual_seed(2)
    t_b = SpireNet(tok.layout, TINY).eval().requires_grad_(False)

    bank = SoloAnchorBank(
        teachers={cid_a: t_a, cid_b: t_b},
        names={cid_a: "IRONCLAD", cid_b: "SILENT"},
        sha256s={"IRONCLAD": "a", "SILENT": "b"},
        device=torch.device("cpu"),
        autocast=False,
    )
    samples = [
        _make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_a,)),
        _make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_b,)),
        _make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_c,)),  # unanchored char
        _make_sample(tok, gen, rng, Kind.COMBAT, 2, (cid_a, cid_b)),  # 2p co-op
    ]
    # Student == teacher A.
    student = copy.deepcopy(t_a).eval()
    batch = tok.collate(samples)
    out = student(batch)
    pmf = torch.ones(len(samples))
    acc = torch.zeros(N_ANCHOR_ACC)
    cfg = SoloAnchorConfig(teachers=(("IRONCLAD", "a.pt"), ("SILENT", "b.pt")), pi_coef=0.1, v_coef=0.0, solo_only=True)
    loss = bank.compute_loss(samples, out["logits"], out["value"], pmf, float(len(samples)), float(len(samples)), None, tok, cfg, acc)
    assert float(loss.item()) > 0.0
    assert int(acc[4].item()) == 2, f"expected only solo A & solo B anchored, got {acc.tolist()}"

    # Only solo A should have exact 0.0 KL and 1.0 agree when student == t_a.
    acc_a = torch.zeros(N_ANCHOR_ACC)
    loss_a = bank.compute_loss(samples[:1], out["logits"][:1], out["value"][:1], pmf[:1], 1.0, 1.0, None, tok, cfg, acc_a)
    assert float(loss_a.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(acc_a[0].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(acc_a[2].item()) == 1.0


def test_solo_anchor_learner_update_with_confident_keep(vocab: Vocab, gen: FrameGen, tmp_path) -> None:
    tok = _coop_tok(vocab)
    rng = np.random.default_rng(23)
    cid_a = vocab["character"].index["IRONCLAD"]
    cid_b = vocab["character"].index["SILENT"]

    torch.manual_seed(10)
    t_a = SpireNet(tok.layout, TINY).eval()
    torch.manual_seed(20)
    t_b = SpireNet(tok.layout, TINY).eval()
    with torch.no_grad():
        for net in (t_a, t_b):
            for name, p in net.named_parameters():
                if "act" in name:
                    p.mul_(20.0)
    pa, pb = tmp_path / "ic.pt", tmp_path / "si.pt"
    _save_teacher(pa, t_a, tok, TINY, vocab)
    _save_teacher(pb, t_b, tok, TINY, vocab)

    sa_cfg = SoloAnchorConfig(teachers=(("IRONCLAD", str(pa)), ("SILENT", str(pb))), pi_coef=5.0, v_coef=0.2)
    bank = SoloAnchorBank.load(sa_cfg, tok, None, "cpu", autocast=False)
    ppo_cfg = PPOConfig(epochs=1, minibatch=8, micro_batch=8, lr=3e-3, adv_norm=False, solo_anchor=sa_cfg)
    torch.manual_seed(99)
    learner = Learner(
        SpireNet(tok.layout, TINY),
        tok,
        ppo_cfg,
        device="cpu",
        fast=False,
        confident_keep=0.2,
        confident_tau=0.9,
        solo_anchor=bank,
    )

    segs = [
        _make_segment([_make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_a,)) for _ in range(4)], 1, (cid_a,), rng, reward_win=0.0),
        _make_segment([_make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_b,)) for _ in range(4)], 2, (cid_b,), rng, reward_win=0.0),
        _make_segment([_make_sample(tok, gen, rng, Kind.COMBAT, 2, (cid_a, cid_b)) for _ in range(4)], 3, (cid_a, cid_b), rng, reward_win=0.0),
    ]
    m1 = learner.update(segs)
    assert "anchor_kl" in m1 and "anchor_agree" in m1 and "anchor_steps" in m1
    assert m1["anchor_steps"] > 0
    assert m1["anchor_kl"] > 0.01, m1["anchor_kl"]
    m2 = learner.update(segs)
    m3 = learner.update(segs)
    assert m3["anchor_kl"] < m1["anchor_kl"], (m1["anchor_kl"], m2["anchor_kl"], m3["anchor_kl"])


def test_solo_anchor_auto_migrates_solo_teacher_to_coop_tokenizer(vocab: Vocab, gen: FrameGen, tmp_path) -> None:
    s_tok = _solo_tok(vocab)
    c_tok = _coop_tok(vocab)
    rng = np.random.default_rng(31)
    cid = vocab["character"].index["DEFECT"]

    torch.manual_seed(42)
    solo_net = SpireNet(s_tok.layout, TINY_SOLO).eval()
    ckpt = tmp_path / "solo_defect.pt"
    _save_teacher(ckpt, solo_net, s_tok, TINY_SOLO, vocab)

    sa_cfg = SoloAnchorConfig(teachers=(("DEFECT", str(ckpt)),), pi_coef=0.1)
    bank = SoloAnchorBank.load(sa_cfg, c_tok, None, "cpu", autocast=False)

    # Migrated student copy should match auto-adapted solo teacher with 0.0 KL on solo frames.
    student = SpireNet(c_tok.layout, TINY_SOLO).eval()
    student.load_state_dict(migrate_coop_features_weights(solo_net.state_dict(), student, c_tok.layout), strict=True)
    samples = [_make_sample(c_tok, gen, rng, Kind.COMBAT, 1, (cid,)) for _ in range(3)]
    out = student(c_tok.collate(samples))
    acc = torch.zeros(N_ANCHOR_ACC)
    loss = bank.compute_loss(samples, out["logits"], out["value"], torch.ones(3), 3.0, 3.0, None, c_tok, sa_cfg, acc)
    assert int(acc[4].item()) == 3
    assert float(loss.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(acc[0].item()) == pytest.approx(0.0, abs=1e-6)


def test_solo_anchor_auto_migrates_public_inputs_v2_teacher(vocab: Vocab, gen: FrameGen, tmp_path) -> None:
    pv2_on = TokenizerConfig(
        coop_features=True, mend_target=True, forecast=True, calc=True,
        map_tokens="no_combat", route_summary=True, second_boss_table=True, structured_obs=True, public_inputs_v2=True,
    )
    pv2_off = TokenizerConfig(
        coop_features=True, mend_target=True, forecast=True, calc=True,
        map_tokens="no_combat", route_summary=True, second_boss_table=True, structured_obs=True, public_inputs_v2=False,
    )
    t_tok = Tokenizer(vocab, pv2_off, native=False)
    s_tok = Tokenizer(vocab, pv2_on, native=False)
    m_off = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16,
        seat_symmetry=True, structured_obs=True, public_inputs_v2=False,
    )
    m_on = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16,
        seat_symmetry=True, structured_obs=True, public_inputs_v2=True,
    )
    torch.manual_seed(7)
    t_net = SpireNet(t_tok.layout, m_off).eval()
    ckpt = tmp_path / "defect_no_pv2.pt"
    _save_teacher(ckpt, t_net, t_tok, m_off, vocab)

    sa_cfg = SoloAnchorConfig(teachers=(("DEFECT", str(ckpt)),), pi_coef=0.1)
    bank = SoloAnchorBank.load(sa_cfg, s_tok, None, "cpu", autocast=False)

    # Zero-init student with identical base weights must match adapted teacher with 0.0 KL.
    student = SpireNet(s_tok.layout, m_on).eval()
    sd = dict(t_net.state_dict())
    fresh = student.state_dict()
    for k, v in fresh.items():
        if k.startswith("public_inputs_v2.") and k not in sd:
            sd[k] = v
    student.load_state_dict(sd, strict=True)

    from spire.schema import reset_flags_for
    rng = np.random.default_rng(77)
    cid = vocab["character"].index["DEFECT"]
    samples = []
    for _ in range(3):
        ctx = gen.random_ctx(rng, 1)
        ctx.reset_flags = reset_flags_for(
            True, calc=True, map_in_combat=True, structured_obs=True, public_inputs_v2=True,
        )
        s = s_tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, ctx, hashes=True)))
        s.cond[1] = 1
        s.cond[2] = cid
        samples.append(s)
    out = student(s_tok.collate(samples))
    acc = torch.zeros(N_ANCHOR_ACC)
    loss = bank.compute_loss(samples, out["logits"], out["value"], torch.ones(3), 3.0, 3.0, None, s_tok, sa_cfg, acc)
    assert int(acc[4].item()) == 3
    assert float(loss.item()) == pytest.approx(0.0, abs=1e-6)
    assert float(acc[0].item()) == pytest.approx(0.0, abs=1e-6)


def test_solo_anchor_auto_migrates_silent_s35v3_schema(vocab: Vocab, gen: FrameGen, tmp_path) -> None:
    from spire.schema import CardCol, Zone, reset_flags_for
    from spire.tokenize import Ent

    t_cfg = TokenizerConfig(
        coop_features=True, mend_target=True, forecast=True, calc=True,
        map_tokens="no_combat", route_summary=True, second_boss_table=True,
        cycle_ban=True, structured_obs=False, public_inputs_v2=False,
        known_draw_positions=False, mask_reward_relic_before_card=False,
        mask_dominated_potion_discard=True,
    )
    s_cfg = TokenizerConfig(
        coop_features=True, mend_target=True, forecast=True, calc=True,
        map_tokens="no_combat", route_summary=True, second_boss_table=True,
        cycle_ban=True, structured_obs=True, public_inputs_v2=True,
        known_draw_positions=True, mask_reward_relic_before_card=True,
        mask_dominated_potion_discard=False,
    )
    t_tok = Tokenizer(vocab, t_cfg, native=False)
    s_tok = Tokenizer(vocab, s_cfg, native=False)
    m_off = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16,
        seat_symmetry=True, structured_obs=False, public_inputs_v2=False,
    )
    m_on = ModelConfig(
        d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16,
        seat_symmetry=True, structured_obs=True, public_inputs_v2=True,
    )
    torch.manual_seed(13)
    t_net = SpireNet(t_tok.layout, m_off).eval()
    ckpt = tmp_path / "silent_s35v3.pt"
    _save_teacher(ckpt, t_net, t_tok, m_off, vocab)

    sa_cfg = SoloAnchorConfig(teachers=(("SILENT", str(ckpt)),), pi_coef=0.1, v_coef=0.1)
    bank = SoloAnchorBank.load(sa_cfg, s_tok, None, "cpu", autocast=False)
    cid = vocab["character"].index["SILENT"]
    assert bank.clear_draw_pos.get(cid) is True

    # Build a student copy with identical base weights + zero-init structured_obs / public_inputs_v2.
    student = SpireNet(s_tok.layout, m_on).eval()
    sd = dict(t_net.state_dict())
    fresh = student.state_dict()
    for k, v in fresh.items():
        if (k.startswith("public_inputs_v2.") or k.startswith("structured_obs.")) and k not in sd:
            sd[k] = v
    student.load_state_dict(sd, strict=True)

    rng = np.random.default_rng(91)
    z_slot = s_tok.layout.slot(Ent.CARD, CardCol.ZONE)
    p_slot = s_tok.layout.slot(Ent.CARD, CardCol.POS)
    samples = []
    for _ in range(3):
        ctx = gen.random_ctx(rng, 1)
        ctx.reset_flags = reset_flags_for(
            True, calc=True, map_in_combat=True, structured_obs=True, public_inputs_v2=True,
        )
        s = s_tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, ctx, hashes=True)))
        s.cond[1] = 1
        s.cond[2] = cid
        # Ensure at least one draw-pile card has a known position >= 0 before masking.
        card_rows = np.where((s.types == int(Ent.CARD)) & (s.raw[:, z_slot] == int(Zone.DRAW)))[0]
        if len(card_rows):
            s.raw[card_rows[0], p_slot] = 2
        samples.append(s)

    # Confirm forward spy sees masked DRAW POS == -1 inside SoloAnchorBank.compute_loss.
    seen_pos = []
    orig_fwd = bank.teachers[cid].forward

    def _spy(batch):
        mask = (batch["types"] == int(Ent.CARD)) & (batch["raw"][:, z_slot] == int(Zone.DRAW))
        if mask.any():
            seen_pos.extend(batch["raw"][mask, p_slot].tolist())
        return orig_fwd(batch)

    bank.teachers[cid].forward = _spy
    out = student(s_tok.collate(samples))
    acc = torch.zeros(N_ANCHOR_ACC)
    loss = bank.compute_loss(samples, out["logits"], out["value"], torch.ones(3), 3.0, 3.0, None, s_tok, sa_cfg, acc)
    assert int(acc[4].item()) == 3
    assert torch.isfinite(loss)
    assert seen_pos and all(p == -1 for p in seen_pos), seen_pos


def test_solo_anchor_cached_parity_two_epochs(vocab: Vocab, gen: FrameGen, tmp_path) -> None:
    tok = _coop_tok(vocab)
    rng = np.random.default_rng(123)
    cid_a = vocab["character"].index["IRONCLAD"]
    cid_b = vocab["character"].index["SILENT"]
    cid_c = vocab["character"].index["DEFECT"]

    torch.manual_seed(101)
    t_a = SpireNet(tok.layout, TINY).eval()
    torch.manual_seed(202)
    t_b = SpireNet(tok.layout, TINY).eval()
    pa, pb = tmp_path / "ic_p.pt", tmp_path / "si_p.pt"
    _save_teacher(pa, t_a, tok, TINY, vocab)
    _save_teacher(pb, t_b, tok, TINY, vocab)

    sa_cfg = SoloAnchorConfig(
        teachers=(("IRONCLAD", str(pa)), ("SILENT", str(pb))),
        pi_coef=0.5,
        v_coef=0.25,
        solo_only=True,
        smooth=((int(Kind.COMBAT), 0.05),),
    )
    ppo_cfg = PPOConfig(
        epochs=2,
        minibatch=6,
        micro_batch=3,
        lr=3e-3,
        adv_norm=True,
        seed=7,
        solo_anchor=sa_cfg,
    )

    torch.manual_seed(303)
    base_model = SpireNet(tok.layout, TINY)
    init_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    bank_cached = SoloAnchorBank.load(sa_cfg, tok, None, "cpu", autocast=False)
    model_cached = copy.deepcopy(base_model)
    learner_cached = Learner(model_cached, tok, ppo_cfg, device="cpu", fast=False, solo_anchor=bank_cached)

    bank_uncached = SoloAnchorBank.load(sa_cfg, tok, None, "cpu", autocast=False)
    bank_uncached.precompute = lambda *args, **kwargs: None  # type: ignore[method-assign]
    model_uncached = copy.deepcopy(base_model)
    learner_uncached = Learner(model_uncached, tok, ppo_cfg, device="cpu", fast=False, solo_anchor=bank_uncached)

    segs = [
        _make_segment([_make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_a,)) for _ in range(4)], 1, (cid_a,), rng, reward_win=1.0),
        _make_segment([_make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_b,)) for _ in range(4)], 2, (cid_b,), rng, reward_win=0.0),
        _make_segment([_make_sample(tok, gen, rng, Kind.COMBAT, 1, (cid_c,)) for _ in range(3)], 3, (cid_c,), rng, reward_win=0.5),
        _make_segment([_make_sample(tok, gen, rng, Kind.COMBAT, 2, (cid_a, cid_b)) for _ in range(4)], 4, (cid_a, cid_b), rng, reward_win=1.0),
    ]

    m_cached = learner_cached.update(segs)
    m_uncached = learner_uncached.update(segs)

    assert m_cached["anchor_steps"] == 16
    assert m_cached["anchor_steps"] == m_uncached["anchor_steps"]
    keys = ("loss_pi", "loss_v", "anchor_kl", "anchor_v_mse", "anchor_agree", "grad_norm")
    diffs = {k: abs(float(m_cached[k]) - float(m_uncached[k])) for k in keys}
    for k, d in diffs.items():
        assert d <= 1e-5, f"{k}: cached={m_cached[k]} uncached={m_uncached[k]} diff={d}"

    max_param_diff = 0.0
    for name, p_c in model_cached.named_parameters():
        p_u = dict(model_uncached.named_parameters())[name]
        d_c = p_c.detach() - init_sd[name]
        d_u = p_u.detach() - init_sd[name]
        cur = float((d_c - d_u).abs().max().item())
        if cur > max_param_diff:
            max_param_diff = cur
    assert max_param_diff <= 1e-5, f"max param delta diff={max_param_diff}"


