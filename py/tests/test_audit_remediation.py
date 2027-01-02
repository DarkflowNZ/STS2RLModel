from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from spire.actor import EpisodeJob, _Env
from spire.learner import Learner, MemoryWeightChannel, PPOConfig, _param_groups
from spire.metrics import query_gpu
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.rollout import EpisodeMeta, SegmentEnd, _Open
from spire.schema import Kind, SeatCol, Table
from spire.solo_anchor import _dominated_potion_discard_mask
from spire.synth import FrameGen, random_frame
from spire.sysutil import trim_process_memory
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.train import TrainConfig, acting_policy, build
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

_CURR_PATH = Path(__file__).resolve().parent.parent / "scripts" / "coop_curriculum.py"
_CURR_SPEC = importlib.util.spec_from_file_location("coop_curriculum_audit", _CURR_PATH)
assert _CURR_SPEC is not None and _CURR_SPEC.loader is not None
_CURR = importlib.util.module_from_spec(_CURR_SPEC)
_CURR_SPEC.loader.exec_module(_CURR)

_EVAL_PATH = Path(__file__).resolve().parent.parent / "scripts" / "auto_eval_milestones.py"
_EVAL_SPEC = importlib.util.spec_from_file_location("auto_eval_milestones_audit", _EVAL_PATH)
assert _EVAL_SPEC is not None and _EVAL_SPEC.loader is not None
_EVAL = importlib.util.module_from_spec(_EVAL_SPEC)
_EVAL_SPEC.loader.exec_module(_EVAL)


def _make_setup(tmp_path: Path) -> tuple[Tokenizer, SpireNet, Vocab, Catalog]:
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
        char_experts=8,
        char_expert_ff=32,
        fight_win_head=True,
        structured_obs=True,
        public_inputs_v2=True,
    )
    net = SpireNet(tok.layout, mcfg, catalog)
    return tok, net, vocab, catalog


def test_open_seal_clones_bootstrap_sample(tmp_path: Path) -> None:
    tok, _net, vocab, catalog = _make_setup(tmp_path)
    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(1)
    ctx1 = gen.random_ctx(rng, 1, size="typical")
    ctx1.reset_flags = 15131
    ctx2 = gen.random_ctx(rng, 1, size="typical")
    ctx2.reset_flags = 15131
    f1 = parse_frame(gen.frame(rng, Kind.COMBAT, ctx1, size="typical", hashes=False))
    f2 = parse_frame(gen.frame(rng, Kind.COMBAT, ctx2, size="typical", hashes=False))
    enc = tok.encode_batch([f1, f2])
    views = enc.samples(copy=False)
    assert views[0].raw.base is enc.raw

    op = _Open(0)
    op.samples.append(views[0])
    op.actions.append(0)
    op.logp.append(-0.1)
    op.values.append(0.5)
    op.kinds.append(int(Kind.COMBAT))
    op.n_legal.append(2)
    op.versions.append(0)
    meta = EpisodeMeta(episode_uid=1, env_id=0, characters=(1,), ascension=10)
    seg = op.seal(meta, SegmentEnd.CUT, 0.5, views[1], False, False, False, False)
    assert seg.bootstrap_sample is not None
    assert seg.bootstrap_sample.raw.base is not enc.raw
    assert np.array_equal(seg.bootstrap_sample.raw, views[1].raw)


def test_char_to_expert_matches_without_catalog(tmp_path: Path) -> None:
    tok, net_with, _vocab, _catalog = _make_setup(tmp_path)
    net_without = SpireNet(tok.layout, net_with.config, catalog=None)
    assert torch.equal(net_with._char_to_expert, net_without._char_to_expert)


def test_param_groups_moe_and_mend_target_repartition(tmp_path: Path) -> None:
    tok, net, _vocab, _catalog = _make_setup(tmp_path)
    base_ppo = PPOConfig(bf16=False, lr=1.5e-5, adam_eps=1e-5)
    base_lrn = Learner(copy.deepcopy(net), tok, base_ppo, device="cpu", fast=False)
    for p in base_lrn.model.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p) * 0.01
    base_lrn.opt.step()
    ckpt_path = tmp_path / "base.pt"
    base_lrn.save(ckpt_path)

    new_ppo = PPOConfig(
        bf16=False,
        lr=1.5e-5,
        adam_eps=1e-5,
        char_experts_lr_mult=4.0,
        char_experts_adam_eps=1e-6,
        mend_target_lr_mult=5.0,
    )
    groups = _param_groups(
        net,
        new_ppo.weight_decay,
        char_experts_lr_mult=4.0,
        char_experts_adam_eps=1e-6,
        mend_target_lr_mult=5.0,
    )
    assert any(g.get("char_experts") and g.get("eps") == 1e-6 and g.get("lr_mult") == 4.0 for g in groups)
    assert any(g.get("mend_target") and g.get("lr_mult") == 5.0 for g in groups)

    new_lrn = Learner(copy.deepcopy(net), tok, new_ppo, device="cpu", fast=False)
    new_lrn.load(ckpt_path, allow_config_change=True)
    ce_groups = [g for g in new_lrn.opt.param_groups if g.get("char_experts")]
    mt_groups = [g for g in new_lrn.opt.param_groups if g.get("mend_target")]
    assert len(ce_groups) == 2
    assert len(mt_groups) == 1
    assert all(g["eps"] == pytest.approx(1e-6) and g["lr"] == pytest.approx(6e-5) for g in ce_groups)
    assert mt_groups[0]["lr"] == pytest.approx(7.5e-5)


def test_observe_seats_and_frame_table_lazy_unpack(tmp_path: Path) -> None:
    _tok, _net, vocab, catalog = _make_setup(tmp_path)
    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(7)
    f = parse_frame(random_frame(gen, rng, Kind.COMBAT, n_seats=2))
    assert f._tables is None

    env = _Env(idx=0, env_id=0, host=object())  # type: ignore[arg-type]
    env.job = EpisodeJob(lineup="IRONCLAD+SILENT", characters=("IRONCLAD", "SILENT"), ascension=10, seed="S1")
    env.observe_seats(f)
    assert f._tables is None

    seats = f.table(Table.SEATS)
    assert f._tables is None
    assert env.final_hp == tuple(int(v) for v in seats[:, SeatCol.HP])
    assert env.final_alive == tuple(bool(v) for v in seats[:, SeatCol.ALIVE])


def test_learner_save_also_path_hardlink(tmp_path: Path) -> None:
    tok, net, _vocab, _catalog = _make_setup(tmp_path)
    lrn = Learner(net, tok, PPOConfig(bf16=False), device="cpu", fast=False)
    p1 = tmp_path / "latest.pt"
    p2 = tmp_path / "u000010.pt"
    lrn.save(p1, also_path=p2)
    assert p1.exists() and p2.exists()
    assert p1.stat().st_size == p2.stat().st_size
    assert p1.stat().st_ino == p2.stat().st_ino


def test_memory_weight_channel_same_device(tmp_path: Path) -> None:
    _tok, net, _vocab, _catalog = _make_setup(tmp_path)
    ch = MemoryWeightChannel(device="cpu")
    ch.publish(net.state_dict(), 3)
    got = ch.poll(2)
    assert got is not None and got[0] == 3
    with torch.no_grad():
        next(net.parameters()).add_(1.0)
    ch.publish(net.state_dict(), 4)
    got2 = ch.poll(3)
    assert got2 is not None and got2[0] == 4
    assert torch.allclose(got2[1][next(iter(net.state_dict()))], next(iter(net.state_dict().values())))


def test_coop_curriculum_episodes_jsonl_and_decision_share(tmp_path: Path) -> None:
    ep_path = tmp_path / "episodes.jsonl"
    rows = []
    for _ in range(20):
        rows.append({"lineup": "IRONCLAD", "ascension": 10, "result": "loss", "decisions": 800, "ep_source": "normal"})
        rows.append({"lineup": "SILENT", "ascension": 10, "result": "win", "decisions": 1000, "ep_source": "normal"})
        rows.append({"lineup": "IRONCLAD+SILENT", "ascension": 10, "result": "loss", "decisions": 1400, "ep_source": "normal"})
        rows.append({"lineup": "DEFECT+IRONCLAD+SILENT", "ascension": 10, "result": "win", "decisions": 2800, "ep_source": "normal"})
    rows.append({"lineup": "IRONCLAD", "ascension": 10, "result": "win", "decisions": 500, "ep_source": "hard_fork"})
    ep_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    outcomes = _CURR.rolling_outcomes_from_episodes(ep_path, max_episodes=4000)
    assert outcomes is not None
    assert outcomes["IRONCLAD|A10"]["n"] == 20
    assert outcomes["IRONCLAD|A10"]["win_rate"] == pytest.approx(0.0)

    sampling = {
        "lineups": [
            ["IRONCLAD", 0.25],
            ["SILENT", 0.25],
            ["IRONCLAD+SILENT", 0.25],
            ["DEFECT+IRONCLAD+SILENT", 0.25],
        ],
    }
    updated, lines = _CURR.compute_rebalanced_sampling(
        sampling,
        outcomes,
        min_games=30,
        rebalance_seat_groups=True,
        decision_share_groups=True,
        seat_min_mult=0.7,
        seat_max_mult=1.5,
    )
    ws = {name: w for name, w in updated["lineups"]}
    assert ws["IRONCLAD"] + ws["SILENT"] > ws["DEFECT+IRONCLAD+SILENT"]
    assert any("seat-group 3p:" in ln and "avg_dec=2800" in ln for ln in lines)


def test_auto_eval_best_pinning_and_regression_alert(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True)
    ckpt1 = ckpt_dir / "u000250.pt"
    ckpt1.write_bytes(b"v250")
    _EVAL._update_best_and_alert(run_dir, ckpt1, 250, 250, {"summary": {"wins": 60, "games": 100}})
    assert (ckpt_dir / "best.pt").read_bytes() == b"v250"
    assert json.loads((ckpt_dir / "best.json").read_text(encoding="utf-8"))["win_rate"] == pytest.approx(0.60)
    assert not (run_dir / "REGRESSION_ALERT.json").exists()

    ckpt2 = ckpt_dir / "u000500.pt"
    ckpt2.write_bytes(b"v500")
    _EVAL._update_best_and_alert(run_dir, ckpt2, 500, 500, {"summary": {"wins": 50, "games": 100}})
    assert (ckpt_dir / "best.pt").read_bytes() == b"v250"
    alert = json.loads((run_dir / "REGRESSION_ALERT.json").read_text(encoding="utf-8"))
    assert alert["drop"] == pytest.approx(0.10)


def test_query_gpu_rocm_smi_fallback() -> None:
    rocm_json = json.dumps({
        "card0": {
            "GPU use (%)": "73",
            "VRAM Total Used Memory (B)": str(6 * 1024 * 1024 * 1024),
            "VRAM Total Memory (B)": str(20 * 1024 * 1024 * 1024),
            "Temperature (Sensor edge) (C)": "58.0",
            "Average Graphics Package Power (W)": "210.5",
        }
    })

    class _Res:
        stdout = rocm_json

    def _fake_run(cmd, *args, **kwargs):
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError("no nvidia-smi")
        return _Res()

    with patch("spire.metrics.subprocess.run", side_effect=_fake_run):
        rows = query_gpu()
    assert rows is not None and len(rows) == 1
    assert rows[0]["util"] == pytest.approx(73.0)
    assert rows[0]["mem_used_mb"] == pytest.approx(6144.0)
    assert rows[0]["mem_total_mb"] == pytest.approx(20480.0)
    assert rows[0]["temp_c"] == pytest.approx(58.0)
    assert rows[0]["power_w"] == pytest.approx(210.5)


def test_acting_policy_seed_varies_with_run_start(tmp_path: Path) -> None:
    tok, _net, vocab, catalog = _make_setup(tmp_path)
    cfg1 = build(TrainConfig, {"run_name": "t1", "seed": 42, "run_start": 1, "model": {"preset": "2.5m"}})
    cfg2 = build(TrainConfig, {"run_name": "t2", "seed": 42, "run_start": 2, "model": {"preset": "2.5m"}})
    p1 = acting_policy(cfg1, tok, catalog, torch.device("cpu"), 0, 0)
    p2 = acting_policy(cfg2, tok, catalog, torch.device("cpu"), 0, 0)
    try:
        assert p1.rng.random() != p2.rng.random()
    finally:
        p1.close()
        p2.close()


def test_trim_process_memory_empty_cuda_flag() -> None:
    assert isinstance(trim_process_memory(empty_cuda_cache=True), bool)


def test_dominated_potion_discard_mask_helper(tmp_path: Path) -> None:
    tok, _net, vocab, catalog = _make_setup(tmp_path)
    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(11)
    ctx = gen.random_ctx(rng, 1, size="typical")
    ctx.reset_flags = 15131
    f = parse_frame(gen.frame(rng, Kind.COMBAT, ctx, size="typical", hashes=False))
    s = tok.encode(f)
    batch = tok.collate([s])
    mask = _dominated_potion_discard_mask(batch, tok, int(batch["act_mask"].shape[1]), frozenset(), frozenset(), frozenset(), -1)
    assert mask.shape == batch["act_mask"].shape
    assert mask.dtype == torch.bool


def test_hc_cancel_capture_rolls_back_and_records_refused_key(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from spire.actor import Actor, _HcForkOp
    from spire.schema import G

    _tok, _net, vocab, catalog = _make_setup(tmp_path)
    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(13)
    ctx = gen.random_ctx(rng, 1, size="typical")
    ctx.reset_flags = 15131
    f = parse_frame(gen.frame(rng, Kind.COMBAT, ctx, size="typical", hashes=False))
    floor = int(f.gvals[G.TOTAL_FLOOR])
    seat = int(f.gvals[G.ACTING_SEAT])

    env = _Env(idx=0, env_id=0, host=object())  # type: ignore[arg-type]
    slot_env = _Env(idx=1, env_id=1, host=object())  # type: ignore[arg-type]
    slot_env.hc_slot = SimpleNamespace(tag=99)  # type: ignore[assignment]
    env.hc_capture = _HcForkOp(tag=99, slot_idx=1, frame=f, snap_seed=123, forker=1000)
    env.hc_pending_snaps = [1]
    env.hc_prev_snap_floor = 4
    env.hc_last_snap_floor = floor
    env.hc_snaps_attempted = 2

    reaped: list[int] = []
    stats = SimpleNamespace(fork_failures=0)
    fake_actor = SimpleNamespace(
        _hc=SimpleNamespace(stats=stats),
        _all=[env, slot_env],
        _hc_reap_slot=lambda se: reaped.append(se.idx),
    )
    Actor._hc_cancel_capture(fake_actor, env, count=True)  # type: ignore[arg-type]
    assert env.hc_capture is None
    assert reaped == [1]
    assert env.hc_pending_snaps == []
    assert stats.fork_failures == 1
    assert env.hc_snaps_attempted == 1
    assert env.hc_last_snap_floor == 4
    assert (floor, seat) in env.hc_refused_keys


def test_prune_dead_char_experts_preserves_exact_parity(tmp_path: Path) -> None:
    exp_path = Path(__file__).resolve().parent.parent / "scripts" / "export_onnx.py"
    exp_spec = importlib.util.spec_from_file_location("export_onnx_audit", exp_path)
    assert exp_spec is not None and exp_spec.loader is not None
    exp_mod = importlib.util.module_from_spec(exp_spec)
    exp_spec.loader.exec_module(exp_mod)

    tok, ref_net, vocab, catalog = _make_setup(tmp_path)
    ref_net.eval()
    g = torch.Generator().manual_seed(7)
    active_slots = [0, 2, 3]
    with torch.no_grad():
        for b in ref_net.blocks:
            b.exp_w2.zero_()
            b.exp_b2.zero_()
            for s in active_slots:
                b.exp_w2[s].copy_(torch.randn(b.exp_w2[s].shape, generator=g) * 0.05)
                b.exp_b2[s].copy_(torch.randn(b.exp_b2[s].shape, generator=g) * 0.05)

    pruned_net = copy.deepcopy(ref_net).eval()
    pruned_count, pruned_slots = exp_mod._prune_dead_char_experts(pruned_net)
    assert pruned_count == 5
    assert pruned_slots == [1, 4, 5, 6, 7]

    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(19)
    ctx = gen.random_ctx(rng, 1, size="typical")
    ctx.reset_flags = 15131
    frame = parse_frame(gen.frame(rng, Kind.COMBAT, ctx, size="typical", hashes=False))
    base_sample = tok.encode(frame)
    c2e = ref_net._char_to_expert.detach().cpu().numpy()
    active_cids = [int(i) for i in range(1, len(c2e)) if int(c2e[i]) in active_slots]
    dead_cids = [int(i) for i in range(1, len(c2e)) if int(c2e[i]) not in active_slots]
    assert active_cids and dead_cids

    for cid in (active_cids[0], dead_cids[0]):
        batch = tok.collate([base_sample])
        batch["cond"][0, 1] = 1
        batch["cond"][0, 2] = cid
        with torch.no_grad():
            o_ref = ref_net(batch)
            o_pru = pruned_net(batch)
        for k in ("logits", "value", "pwin_logit", "fight_win_logit"):
            a = o_ref[k]
            b = o_pru[k]
            fin = torch.isfinite(a) | torch.isfinite(b)
            if fin.any():
                assert torch.equal(torch.isfinite(a), torch.isfinite(b))
                diff = (a[fin] - b[fin]).abs().max().item()
                assert diff < 1e-6, f"cid={cid} key={k} diff={diff}"
