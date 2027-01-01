from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from spire import model as spire_model
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import Kind
from spire.synth import FrameGen, random_frame
from spire.tokenize import FeatureDecoder, Mode, Tokenizer, TokenizerConfig, symlog
from spire.vocab import Vocab
from spire.web_dashboard import data as dash_data
from spire.web_dashboard import process_mgr as dash_pm


def test_compiled_mech_cache_is_not_global() -> None:
    assert not hasattr(spire_model, "_COMPILED_MECH_CACHE")


def test_eval_table_cache_invalidates_on_inplace_update(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16)
    net = SpireNet(tok.layout, cfg).eval()
    rng = np.random.default_rng(3)
    s = tok.encode(parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=1)))
    batch = tok.collate([s])
    with torch.no_grad():
        out1 = net(batch)["logits"].clone()
        net.ids.weight.add_(0.25)
        out2 = net(batch)["logits"].clone()
    assert not torch.equal(out1, out2)


def test_feature_decoder_single_symlog_matches_reference(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    dec = FeatureDecoder(tok.layout)
    rng = np.random.default_rng(5)
    frames = [parse_frame(random_frame(gen, rng, k, n_seats=1)) for k in (Kind.COMBAT, Kind.MAP, Kind.CARD_REWARD)]
    b = tok.collate([tok.encode(f) for f in frames])
    types, raw = b["types"], b["raw"]
    ids, wide = dec(types, raw)

    t = types.long()
    ri = raw.int()
    xi = torch.gather(ri, 1, dec.num_src[t])
    yi = torch.gather(ri, 1, dec.num_src2[t])
    x, y = xi.float(), yi.float()
    mode, scale = dec.num_mode[t], dec.num_scale[t]
    sx = x * scale
    ref = torch.where(mode == int(Mode.LIN), sx, symlog(sx))
    ref = torch.where(mode == int(Mode.BIT), ((xi >> dec.num_arg[t]) & 1).float(), ref)
    ref = torch.where(mode == int(Mode.EQ), (xi == dec.num_arg[t]).float(), ref)
    missing = xi == -1
    ref = torch.where(mode == int(Mode.MISS), missing.float(), ref)
    ref = torch.where(mode == int(Mode.RATIO), (x / y.clamp(min=1.0)).clamp(-2.0, 2.0), ref)
    ref = torch.where(mode == int(Mode.SYMDIFF), symlog((x - y) * scale), ref)
    ref = torch.where(mode == int(Mode.SYMPROD), symlog(sx * y), ref)
    ref = ref.masked_fill(dec.num_null[t] & missing, 0.0)
    ref_wide = ref.new_zeros(ref.shape[0], dec.n_wide + 1).scatter_(1, dec.num_wcol[t], ref)[:, : dec.n_wide]
    assert torch.equal(wide, ref_wide)
    assert ids.shape[0] == types.shape[0]


def test_collate_padded_and_unpadded(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    rng = np.random.default_rng(17)
    samples = [tok.encode(parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=1))) for _ in range(5)]
    b1 = tok.collate(samples)
    nat = tok.shape_of(samples)
    b2 = tok.collate(samples, shape=nat)
    for k in b1:
        assert torch.equal(b1[k], b2[k])


def test_project_entities_four_col_delta_parity(vocab: Vocab, gen: FrameGen) -> None:
    tok = Tokenizer(vocab, TokenizerConfig(coop_features=True))
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16, seat_symmetry=True)
    torch.manual_seed(0)
    net = SpireNet(tok.layout, cfg)
    assert net.multiseat_intent_missing is not None
    with torch.no_grad():
        net.multiseat_intent_missing.normal_(0.0, 0.1)
    rng = np.random.default_rng(9)
    f1 = parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=1))
    f2 = parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=2))
    batch = tok.collate([tok.encode(f1), tok.encode(f2)])
    out = net(batch)
    loss = out["logits"].masked_fill(~torch.isfinite(out["logits"]), 0.0).sum() + out["value"].sum()
    loss.backward()
    assert net.multiseat_intent_missing.grad is not None
    assert torch.isfinite(net.multiseat_intent_missing.grad).all()
    assert torch.isfinite(out["value"]).all()


def test_dashboard_rejects_nan_inf_params(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "py" / "configs" / "runs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "t.json").write_text(json.dumps({"run_name": "t"}), encoding="utf-8")
    settings = {"execution_mode": "native"}
    with pytest.raises(ValueError, match="finite"):
        dash_pm.launch_ppo(tmp_path, settings, {"config": "t.json", "duration": "nan"})
    with pytest.raises(ValueError, match="finite"):
        dash_pm.launch_ppo(tmp_path, settings, {"config": "t.json", "duration": "inf"})
    with pytest.raises(ValueError, match="finite"):
        dash_pm.build_distill_args(tmp_path, settings, {"lr": "nan"})
    with pytest.raises(ValueError, match="finite"):
        dash_pm.build_distill_args(tmp_path, settings, {"ema_decay": "inf"})


def test_dashboard_find_distill_logs_handles_disappearing_file(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    runs.mkdir()
    p1 = runs / "distill_a.log"
    p2 = runs / "distill_b.log"
    p1.write_text("a\n", encoding="utf-8")
    p2.write_text("b\n", encoding="utf-8")
    orig_stat = Path.stat

    def flaky_stat(self: Path, *args, **kwargs):
        if self == p1:
            raise FileNotFoundError("vanished")
        return orig_stat(self, *args, **kwargs)

    with patch.object(Path, "stat", flaky_stat):
        found = dash_data._find_distill_logs(runs)
    assert p2 in found
    assert p1 not in found


def test_dashboard_cache_put_evicts_oldest() -> None:
    c: dict[str, int] = {}
    for i in range(dash_data._MAX_CACHE_ENTRIES + 4):
        dash_data._cache_put(c, f"k{i}", i)
    assert len(c) == dash_data._MAX_CACHE_ENTRIES
    assert "k0" not in c
    assert f"k{dash_data._MAX_CACHE_ENTRIES + 3}" in c
