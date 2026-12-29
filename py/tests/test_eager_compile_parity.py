from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from bench_perf_v3_moe8 import build_anchor_bank, build_segments, make_model_cfg, make_tok_cfg
from spire.learner import Learner, PPOConfig
from spire.model import SpireNet
from spire.tokenize import Tokenizer
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm required")
def test_eager_learner_compile_parity() -> None:
    import torch._dynamo as dynamo

    dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)
    device = torch.device("cuda")
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    tok = Tokenizer(vocab, make_tok_cfg())
    mcfg = make_model_cfg("6.5m")
    segs = build_segments(tok, vocab, catalog, 256, 64, 20261230)
    bank, anchor_cfg = build_anchor_bank(tok, vocab, catalog, mcfg, device)

    torch.manual_seed(777)
    net_eager = SpireNet(tok.layout, mcfg, catalog).to(device)
    init_sd = copy.deepcopy(net_eager.state_dict())

    net_comp = SpireNet(tok.layout, mcfg, catalog).to(device)
    net_comp.load_state_dict(init_sd)

    ppo_cfg = PPOConfig(
        epochs=2,
        minibatch=128,
        micro_batch=64,
        micro_tokens=4096,
        lr=1.5e-5,
        weight_decay=1e-4,
        adam_eps=1e-5,
        aux_win=0.25,
        aux_floors=0.1,
        aux_hp=0.1,
        aux_fight_win=0.2,
        solo_anchor=anchor_cfg,
        bf16=True,
        seed=777,
    )

    l_eager = Learner(
        net_eager,
        tok,
        ppo_cfg,
        device=device,
        size_fn=lambda s: tok.config.bucket(s.n_tokens),
        fast=False,
        graphs=False,
        compile_model=False,
        solo_anchor=bank,
    )
    l_comp = Learner(
        net_comp,
        tok,
        ppo_cfg,
        device=device,
        size_fn=lambda s: tok.config.bucket(s.n_tokens),
        fast=False,
        graphs=False,
        compile_model=True,
        solo_anchor=bank,
    )

    m_eager = l_eager.update(segs)
    m_comp = l_comp.update(segs)

    sd_e = net_eager.state_dict()
    sd_c = net_comp.state_dict()
    assert set(sd_e.keys()) == set(sd_c.keys())
    max_param_delta = 0.0
    for k in sd_e:
        assert sd_e[k].shape == sd_c[k].shape
        if sd_e[k].is_floating_point():
            d = float((sd_e[k].float() - sd_c[k].float()).abs().max().item())
            if d > max_param_delta:
                max_param_delta = d

    for key in ("loss_pi", "loss_v", "loss_fight_win", "anchor_kl", "approx_kl"):
        ve = float(m_eager[key])
        vc = float(m_comp[key])
        assert abs(ve - vc) <= max(5e-2, 5e-2 * abs(ve)), f"{key}: eager={ve} compiled={vc}"

    assert max_param_delta < 5e-3, f"max_param_delta={max_param_delta}"
