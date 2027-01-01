from __future__ import annotations

import json
from pathlib import Path
import threading
import time

import numpy as np
import torch

import spire._gpu_lock as gpu_lock
from spire.model import ModelConfig, SpireNet, prepare_batch_for_device
from spire.proto import parse_frame
from spire.schema import Kind, ViewMode
from spire.solo_anchor import SoloAnchorBank, SoloAnchorConfig
from spire.synth import FrameGen
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab


def _make_tok_and_model(tmp_path: Path) -> tuple[Tokenizer, SpireNet, Vocab, Catalog]:
    vp = tmp_path / "vocab.json"
    cp = tmp_path / "catalog.json"
    vp.write_text(json.dumps(make_synthetic_vocab()), encoding="utf-8")
    vocab = Vocab.load(vp)
    cp.write_text(json.dumps(make_synthetic_catalog(vocab)), encoding="utf-8")
    catalog = Catalog.load(cp, vocab)
    tcfg = TokenizerConfig(
        pool_children=True,
        coop_features=True,
        mend_target=True,
        cycle_ban=True,
        commit_select=True,
        forecast=True,
        calc=True,
        route_summary=True,
        second_boss_table=True,
        map_tokens="no_combat",
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
    )
    tok = Tokenizer(vocab, tcfg)
    mcfg = ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        d_id=16,
        d_cond=16,
        d_static=32,
        seat_symmetry=True,
        value_bins=51,
        relic_mech=True,
        class_mech=True,
        tactical_mech=True,
        structured_obs=True,
        public_inputs_v2=True,
        char_experts=8,
        char_expert_ff=64,
        fight_win_head=True,
    )
    torch.manual_seed(7)
    net = SpireNet(tok.layout, mcfg, catalog)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "exp_w2" in name or "out.weight" in name or "fight_win_head" in name:
                p.normal_(0.0, 0.05)
    return tok, net, vocab, catalog


def test_prepare_batch_meta_forward_and_backward_parity(tmp_path: Path) -> None:
    tok, net, vocab, catalog = _make_tok_and_model(tmp_path)
    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(1234)
    char_cat = vocab["character"]
    cids = list(range(1, min(6, len(char_cat.entries))))

    samples = []
    for i, kind in enumerate((Kind.COMBAT, Kind.COMBAT, Kind.MAP, Kind.SHOP, Kind.EVENT, Kind.COMBAT)):
        n_seats = 1 if i % 2 == 0 else 2
        ctx = gen.random_ctx(rng, n_seats, view=ViewMode.TEAM, size="typical")
        ctx.reset_flags = 15131
        raw_bytes = gen.frame(rng, kind, ctx, size="typical", hashes=False)
        s = tok.encode(parse_frame(raw_bytes))
        s.cond[1] = n_seats
        for seat_i in range(n_seats):
            s.cond[2 + seat_i] = cids[(i + seat_i) % len(cids)]
        samples.append(s)

    for subset in (samples[:2], samples):
        batch_cpu = tok.collate(subset)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        net = net.to(dev).train()

        ref_batch = batch_to(batch_cpu, dev)
        opt_batch = prepare_batch_for_device(batch_cpu, net, dev)
        assert "_ent_mask" in opt_batch
        assert "_char_group" in opt_batch

        net.zero_grad(set_to_none=True)
        out_ref = net(ref_batch)
        loss_ref = (
            out_ref["logits"].masked_fill(~torch.isfinite(out_ref["logits"]), 0.0).sum()
            + out_ref["value"].sum()
            + out_ref["fight_win_logit"].sum()
        )
        loss_ref.backward()
        grads_ref = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

        net.zero_grad(set_to_none=True)
        out_opt = net(opt_batch)
        loss_opt = (
            out_opt["logits"].masked_fill(~torch.isfinite(out_opt["logits"]), 0.0).sum()
            + out_opt["value"].sum()
            + out_opt["fight_win_logit"].sum()
        )
        loss_opt.backward()
        grads_opt = {n: p.grad.detach().clone() for n, p in net.named_parameters() if p.grad is not None}

        for k in ("logits", "value", "pwin_logit", "floors_pred", "hp_pred", "fight_win_logit"):
            r, o = out_ref[k].detach(), out_opt[k].detach()
            m = torch.isfinite(r)
            assert torch.equal(m, torch.isfinite(o))
            assert torch.allclose(r[m], o[m], atol=1e-5, rtol=1e-5), f"{k} mismatch"

        for n, g_ref in grads_ref.items():
            g_opt = grads_opt.get(n)
            if g_opt is None:
                assert float(g_ref.abs().max()) == 0.0, f"missing non-zero grad for {n}"
            else:
                assert torch.allclose(g_ref, g_opt, atol=1e-4, rtol=1e-4), f"grad mismatch for {n}"


def test_solo_anchor_cached_has_anchor_flag_parity(tmp_path: Path) -> None:
    tok, net, vocab, catalog = _make_tok_and_model(tmp_path)
    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(99)
    char_cat = vocab["character"]
    cid = 1 if len(char_cat.entries) > 1 else 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(dev).eval()
    teacher = SpireNet(tok.layout, net.config, catalog).to(dev).eval().requires_grad_(False)
    sa_cfg = SoloAnchorConfig(teachers=(("IRONCLAD", "dummy.pt"),), pi_coef=0.08, v_coef=0.0, solo_only=True)
    bank = SoloAnchorBank({cid: teacher}, {cid: "IRONCLAD"}, {"IRONCLAD": "0" * 64}, dev, autocast=False)

    samples = []
    for i in range(8):
        n_seats = 1 if i < 4 else 2
        ctx = gen.random_ctx(rng, n_seats, view=ViewMode.TEAM, size="typical")
        ctx.reset_flags = 15131
        raw_bytes = gen.frame(rng, Kind.COMBAT, ctx, size="typical", hashes=False)
        s = tok.encode(parse_frame(raw_bytes))
        s.cond[1] = n_seats
        s.cond[2] = cid
        if n_seats == 2:
            s.cond[3] = cid
        samples.append(s)

    rows = np.arange(len(samples), dtype=np.int64)
    cache = bank.precompute(samples, rows, tok, sa_cfg, n_total=len(samples))
    batch = prepare_batch_for_device(tok.collate(samples), net, dev)
    with torch.no_grad():
        out = net(batch)
    pmf = torch.ones(len(samples), device=dev)
    kinds = torch.full((len(samples),), int(Kind.COMBAT), dtype=torch.long, device=dev)

    for idxs_np in (np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7]), np.array([2, 3, 4, 5])):
        idxs_t = torch.as_tensor(idxs_np, dtype=torch.long, device=dev)
        acc_ref = torch.zeros(5, device=dev)
        acc_opt = torch.zeros(5, device=dev)
        l_ref = bank.compute_loss_cached(
            cache, idxs_t, out["logits"][idxs_t], out["value"][idxs_t],
            pmf[idxs_t], 4.0, 4.0, kinds[idxs_t], sa_cfg, acc_ref,
        )
        has_anch = bool((cache.row_to_slot_np[idxs_np] >= 0).any())
        l_opt = bank.compute_loss_cached(
            cache, idxs_t, out["logits"][idxs_t], out["value"][idxs_t],
            pmf[idxs_t], 4.0, 4.0, kinds[idxs_t], sa_cfg, acc_opt, has_anchor=has_anch,
        )
        assert torch.allclose(l_ref, l_opt, atol=1e-7, rtol=1e-7)
        assert torch.allclose(acc_ref, acc_opt, atol=1e-7, rtol=1e-7)


def test_gpu_lock_yield_grants_actor_priority() -> None:
    old_enabled = gpu_lock.ENABLED
    gpu_lock.ENABLED = True
    events: list[str] = []
    actor_waiting = threading.Event()
    learner_entered = threading.Event()

    def learner_fn() -> None:
        with gpu_lock.gpu_guard(sync_cuda=False):
            events.append("learner_start")
            learner_entered.set()
            assert actor_waiting.wait(timeout=2.0)
            time.sleep(0.02)
            gpu_lock.yield_if_contended(sync_cuda=False)
            events.append("learner_resumed")

    def actor_fn() -> None:
        assert learner_entered.wait(timeout=2.0)
        actor_waiting.set()
        with gpu_lock.gpu_guard(sync_cuda=False, high_priority=True):
            events.append("actor_ran")

    try:
        t_l = threading.Thread(target=learner_fn)
        t_a = threading.Thread(target=actor_fn)
        t_l.start()
        t_a.start()
        t_l.join(timeout=5.0)
        t_a.join(timeout=5.0)
        assert not t_l.is_alive() and not t_a.is_alive()
        assert events == ["learner_start", "actor_ran", "learner_resumed"]
    finally:
        gpu_lock.ENABLED = old_enabled
