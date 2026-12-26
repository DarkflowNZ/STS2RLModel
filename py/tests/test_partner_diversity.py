"""Unit tests for opt-in co-op partner temperature jitter (``ppo.partner_temp_max``)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from spire.actor import TorchPolicy
from spire.learner import PPOConfig
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import G, Kind
from spire.synth import FrameGen
from spire.temperature import check_temperature, partner_step_temperatures, tempered_log_probs
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.vocab import Vocab

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16, seat_symmetry=True)


def test_partner_temp_default_off_and_validation() -> None:
    cfg = PPOConfig()
    assert cfg.partner_temp_max == 0.0
    assert "partner_temp_max" not in cfg.to_dict()
    with pytest.raises(AssertionError):
        check_temperature(1.0, (), False, False, partner_temp_max=0.5)
    with pytest.raises(AssertionError):
        check_temperature(1.0, ("x",), False, False, partner_temp_max=1.5)


def test_partner_step_temperatures_targets_only_partners() -> None:
    rng = np.random.default_rng(123)
    combat = np.array([True, True, True, False], dtype=bool)
    partner_mask = np.array([False, False, True, True], dtype=bool)
    temps = partner_step_temperatures(combat, 0.9, partner_mask, 1.6, rng)
    assert temps[0] == pytest.approx(0.9)
    assert temps[1] == pytest.approx(0.9)
    assert 0.9 <= float(temps[2]) <= 0.9 * 1.6 + 1e-6
    assert 1.0 <= float(temps[3]) <= 1.6 + 1e-6


def test_torch_policy_partner_temp_matches_tempered_log_probs(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab, TokenizerConfig(coop_features=True, mend_target=True), native=False)
    net = SpireNet(tok.layout, TINY).eval()
    policy = TorchPolicy(net, tok, mode="sample", temperature=1.0, use_graphs=False, seed=42, partner_temp_max=1.8)
    rng = np.random.default_rng(99)
    seat_slot = tok.layout.slot(Ent.DECISION, G.ACTING_SEAT)

    def _set_seat(s, n_seats: int, seat: int) -> None:
        s.cond[1] = n_seats
        dec_rows = np.flatnonzero(s.types == int(Ent.DECISION))
        assert dec_rows.size > 0
        s.raw[dec_rows[0], seat_slot] = seat

    s_solo = tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, n_seats=1)))
    _set_seat(s_solo, 1, 0)

    s_coop_p0 = tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, n_seats=2)))
    _set_seat(s_coop_p0, 2, 0)

    s_coop_p1 = tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, n_seats=2)))
    _set_seat(s_coop_p1, 2, 1)

    samples = [s_solo, s_coop_p0, s_coop_p1]
    n_act = np.array([s.n_actions for s in samples], dtype=np.int64)
    handle = policy.launch(samples, n_act)
    out = policy.finish(handle)

    assert out.beh_temp is not None
    assert out.beh_temp[0] == pytest.approx(1.0)
    assert out.beh_temp[1] == pytest.approx(1.0)
    assert 1.0 <= float(out.beh_temp[2]) <= 1.8

    assert out.logits is not None
    lp_ref = tempered_log_probs(torch.from_numpy(out.logits), torch.from_numpy(out.beh_temp)).numpy()
    for i, a in enumerate(out.actions):
        assert float(out.logp[i]) == pytest.approx(float(lp_ref[i, a]), abs=1e-5)
