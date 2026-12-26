"""Tests for multi-seat ``char_experts`` acting-seat routing and zero-step checkpoint migration."""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.learner import Learner, PPOConfig, _param_groups
from spire.migrate_char_experts import (
    char_experts_added_keys,
    migrate_char_experts_optimizer,
    migrate_char_experts_weights,
    migrate_checkpoint,
    verify_zero_step_char_experts,
)
from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.schema import G, Kind
from spire.synth import FrameGen
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab

TINY = ModelConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16, seat_symmetry=True)


def _make_tok(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(coop_features=True, mend_target=True), native=False)


def _mixed_frames(gen: FrameGen) -> list[bytes]:
    rng = np.random.default_rng(1234)
    return [
        gen.frame(rng, Kind.COMBAT, n_seats=1),
        gen.frame(rng, Kind.CARD_REWARD, n_seats=1),
        gen.frame(rng, Kind.COMBAT, n_seats=2),
        gen.frame(rng, Kind.REST, n_seats=2),
        gen.frame(rng, Kind.COMBAT, n_seats=4),
        gen.frame(rng, Kind.SHOP, n_seats=4),
    ]


@pytest.mark.parametrize("bf16", [False, True])
def test_zero_step_parity_solo_and_coop(vocab: Vocab, catalog: Catalog, gen: FrameGen, bf16: bool) -> None:
    tok = _make_tok(vocab)
    after_cfg = replace(TINY, char_experts=8, char_expert_ff=32)
    orig = SpireNet(tok.layout, TINY, catalog).eval()
    mig = SpireNet(tok.layout, after_cfg, catalog).eval()
    mig.load_state_dict(migrate_char_experts_weights(orig.state_dict(), mig), strict=True)
    report = verify_zero_step_char_experts(orig, mig, tok, _mixed_frames(gen), bf16=bf16)
    assert report["passed"], report
    assert report["bit_exact"], report
    assert all(v == 0.0 for v in report["max_abs_diff"].values()), report


def test_deterministic_init(vocab: Vocab, catalog: Catalog) -> None:
    tok = _make_tok(vocab)
    after_cfg = replace(TINY, char_experts=8, char_expert_ff=32)
    orig = SpireNet(tok.layout, TINY, catalog)
    mig1 = SpireNet(tok.layout, after_cfg, catalog)
    mig2 = SpireNet(tok.layout, after_cfg, catalog)
    sd1 = migrate_char_experts_weights(orig.state_dict(), mig1)
    sd2 = migrate_char_experts_weights(orig.state_dict(), mig2)
    added = char_experts_added_keys(mig1)
    assert len(added) == TINY.n_layers * 4
    for k in added:
        assert torch.equal(sd1[k], sd2[k]), k
    for k, v in orig.state_dict().items():
        assert torch.equal(sd1[k], v), k


def test_multiseat_acting_seat_routing_and_symmetry(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    tok = _make_tok(vocab)
    cfg = replace(TINY, char_experts=8, char_expert_ff=32)
    net = SpireNet(tok.layout, cfg, catalog).eval()
    rng = np.random.default_rng(77)
    frame = parse_frame(gen.frame(rng, Kind.COMBAT, n_seats=2))
    base_batch = tok.collate([tok.encode(frame)])

    # Resolve two distinct vocab character ids mapping to distinct expert slots.
    char_a, char_b = 2, 3
    ea = int(net._char_to_expert[char_a].item())
    eb = int(net._char_to_expert[char_b].item())
    assert ea != eb, (ea, eb)

    # Locate Ent.DECISION row in base_batch["raw"] and set ACTING_SEAT column.
    acting_col = next(i for i, spec in enumerate(tok.layout.specs[Ent.DECISION].ids) if spec.src == G.ACTING_SEAT)
    dec_pos = (base_batch["types"] == int(Ent.DECISION)).nonzero(as_tuple=False)
    assert dec_pos.numel() == 1
    dec_row = int(dec_pos.item())

    def make_batch(c0: int, c1: int, acting_seat: int) -> dict[str, torch.Tensor]:
        b = copy.deepcopy(base_batch)
        b["cond"] = b["cond"].clone()
        b["raw"] = b["raw"].clone()
        b["cond"][0, 1] = 2
        b["cond"][0, 2] = c0
        b["cond"][0, 3] = c1
        b["raw"][dec_row, acting_col] = acting_seat
        return b

    b_seat0_acts = make_batch(char_a, char_b, 0)  # char_a acts -> expert ea
    b_seat1_acts = make_batch(char_a, char_b, 1)  # char_b acts -> expert eb
    b_swapped_a_acts = make_batch(char_b, char_a, 1)  # char_a acts in seat 1 -> expert ea
    b_swapped_b_acts = make_batch(char_b, char_a, 0)  # char_b acts in seat 0 -> expert eb

    with torch.no_grad():
        before_0 = net(b_seat0_acts)
        before_1 = net(b_seat1_acts)
        before_sw_a = net(b_swapped_a_acts)
        before_sw_b = net(b_swapped_b_acts)
        # Perturb only expert eb.
        for blk in net.blocks:
            blk.exp_w2[eb].normal_(0.0, 0.25)
            blk.exp_b2[eb].normal_(0.0, 0.25)
        after_0 = net(b_seat0_acts)
        after_1 = net(b_seat1_acts)
        after_sw_a = net(b_swapped_a_acts)
        after_sw_b = net(b_swapped_b_acts)

    # 1. When seat 0 (char_a) acts, perturbing char_b's expert leaves outputs bit-identical.
    for k in OUTPUT_KEYS:
        assert torch.equal(before_0[k], after_0[k]), f"seat 0 (char_a) affected by expert eb on {k}"
        assert torch.equal(before_sw_a[k], after_sw_a[k]), f"swapped seat 1 (char_a) affected by expert eb on {k}"

    # 2. When char_b acts (whether in seat 1 or swapped into seat 0), outputs change by the same expert delta.
    assert not torch.allclose(before_1["value"], after_1["value"]), "seat 1 (char_b) did not route to expert eb"
    assert not torch.allclose(before_sw_b["value"], after_sw_b["value"]), "swapped seat 0 (char_b) did not route to eb"
    delta_1 = (after_1["value"] - before_1["value"]).abs().item()
    delta_sw_b = (after_sw_b["value"] - before_sw_b["value"]).abs().item()
    assert delta_1 > 0.0 and delta_sw_b > 0.0


def test_optimizer_preservation_and_gradient_flow(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    tok = _make_tok(vocab)
    after_cfg = replace(TINY, char_experts=8, char_expert_ff=32)
    frames = _mixed_frames(gen)
    batch = tok.collate([tok.encode(parse_frame(f)) for f in frames])

    base_net = SpireNet(tok.layout, TINY, catalog).train()
    base_opt = torch.optim.AdamW(_param_groups(base_net, weight_decay=1e-4), lr=1e-3)
    for _ in range(2):
        base_opt.zero_grad()
        out = base_net(batch)
        loss = out["value"].pow(2).mean() + out["pwin_logit"].pow(2).mean()
        loss.backward()
        base_opt.step()

    saved_sd = copy.deepcopy(base_net.state_dict())
    saved_opt = copy.deepcopy(base_opt.state_dict())
    base_named = {name: p for name, p in base_net.named_parameters()}
    before_state = {
        name: {k: v.clone() for k, v in base_opt.state[p].items()}
        for name, p in base_named.items()
    }

    mig_net = SpireNet(tok.layout, after_cfg, catalog).train()
    mig_net.load_state_dict(migrate_char_experts_weights(saved_sd, mig_net), strict=True)
    mig_opt = torch.optim.AdamW(_param_groups(mig_net, weight_decay=1e-4), lr=1e-3)
    mig_opt.load_state_dict(migrate_char_experts_optimizer(saved_opt, mig_net, mig_opt))

    added = set(char_experts_added_keys(mig_net))
    for name, p in mig_net.named_parameters():
        st = mig_opt.state[p]
        if name in added:
            assert int(st["step"].item()) == 0, name
            assert torch.count_nonzero(st["exp_avg"]) == 0, name
            assert torch.count_nonzero(st["exp_avg_sq"]) == 0, name
        else:
            for k, v in before_state[name].items():
                assert torch.equal(st[k], v), (name, k)

    # Two training steps should update exp_w2/exp_b2 on step 1 and exp_w1/exp_b1 on step 2.
    init_exp = {name: p.detach().clone() for name, p in mig_net.named_parameters() if name in added}
    for _ in range(2):
        mig_opt.zero_grad()
        out = mig_net(batch)
        loss = out["value"].pow(2).mean() + out["pwin_logit"].pow(2).mean()
        loss.backward()
        mig_opt.step()
    changed = {
        name for name, p in mig_net.named_parameters()
        if name in added and not torch.equal(p.detach(), init_exp[name])
    }
    assert any(n.endswith(".exp_w2") for n in changed), changed
    assert any(n.endswith(".exp_b2") for n in changed), changed
    assert any(n.endswith(".exp_w1") for n in changed), changed


def test_checkpoint_roundtrip_and_guardrails(vocab: Vocab, gen: FrameGen, tmp_path: Path) -> None:
    tok = _make_tok(vocab)
    learner = Learner(SpireNet(tok.layout, TINY), tok, PPOConfig(lr=1e-4, weight_decay=1e-4), device="cpu", fast=False)
    for p in learner.model.parameters():
        p.grad = torch.full_like(p, 0.01)
    learner.opt.step()
    learner.version, learner.updates, learner.samples_seen = 7, 8, 900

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

    summary = migrate_checkpoint(src, dst, char_experts=8, char_expert_ff=32)
    assert summary["char_experts"] == 8
    assert summary["char_expert_ff"] == 32
    assert summary["added_params"] == TINY.n_layers * 4

    # Refuses to overwrite without overwrite=True.
    with pytest.raises(AssertionError, match="already exists"):
        migrate_checkpoint(src, dst, char_experts=8, char_expert_ff=32)

    # Refuses to migrate a checkpoint that already has char_experts > 0.
    with pytest.raises(AssertionError, match="already has model.char_experts"):
        migrate_checkpoint(dst, tmp_path / "dst2.pt", char_experts=8, char_expert_ff=32)

    # Reload migrated checkpoint strictly and check zero-step parity.
    ck_dst = torch.load(dst, map_location="cpu", weights_only=True)
    assert ck_dst["extra"]["model_config"]["char_experts"] == 8
    assert ck_dst["extra"]["model_config"]["char_expert_ff"] == 32
    after_cfg = replace(TINY, char_experts=8, char_expert_ff=32)
    assert model_config_dict(after_cfg)["char_experts"] == 8
    orig = SpireNet(tok.layout, TINY).eval()
    mig = SpireNet(tok.layout, after_cfg).eval()
    orig.load_state_dict(torch.load(src, map_location="cpu", weights_only=True)["ema"], strict=True)
    mig.load_state_dict(ck_dst["ema"], strict=True)
    report = verify_zero_step_char_experts(orig, mig, tok, _mixed_frames(gen), bf16=False)
    assert report["passed"], report
