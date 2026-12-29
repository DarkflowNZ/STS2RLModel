from __future__ import annotations

import logging
import os
import struct
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from spire import host as host_mod
from spire import ipc as ipc_mod
from spire import pipes as pipes_mod
from spire.model import ModelConfig, SpireNet
from spire.schema import G
from spire.tokenize import Ent, Tokenizer
from spire.vocab import Catalog, Vocab

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py" / "scripts"))
import dump_golden_parity  # noqa: E402
import export_onnx  # noqa: E402


def _make_tok_and_vocab() -> tuple[Tokenizer, Vocab]:
    vocab = Vocab.load(ROOT / "host" / "vocab" / "vocab.json")
    tok = Tokenizer(vocab)
    return tok, vocab


def test_c1_decision_acting_seat_col_uses_slot_8_not_treasure_phase() -> None:
    tok, _vocab = _make_tok_and_vocab()
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=8, d_cond=8, d_static=16, char_experts=4, char_expert_ff=32)
    net = SpireNet(tok.layout, cfg)
    expected_slot = tok.layout.slot(Ent.DECISION, G.ACTING_SEAT)
    assert expected_slot == 8
    assert net._decision_acting_seat_col == expected_slot

    torch.manual_seed(0)
    w = tok.width
    types_t = torch.tensor([int(Ent.GLOBAL), int(Ent.DECISION), int(Ent.SEAT), int(Ent.SEAT), int(Ent.ACTION)], dtype=torch.int64)
    raw = torch.zeros((5, w), dtype=torch.int16)
    raw[0, 0] = 1
    raw[1, 0] = 1
    raw[1, expected_slot] = 1
    raw[1, 9] = 0
    raw[2, 0] = 1
    raw[3, 0] = 1
    raw[4, 0] = 1
    rel = torch.full((5, 3), -1, dtype=torch.int64)
    rel[4, 0] = 1
    dest = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
    edges = torch.zeros((0, 3), dtype=torch.int64)
    batch = {
        "types": types_t,
        "raw": raw,
        "rel": rel,
        "dest": dest,
        "edges": edges,
        "tok_mask": torch.tensor([[True, True, True, True, False]]),
        "act_mask": torch.tensor([[True]]),
        "kid_mask": torch.zeros((0,), dtype=torch.bool),
        "var_mask": torch.zeros((0,), dtype=torch.bool),
        "cond": torch.tensor([[0, 2, 1, 2, 0, 0]], dtype=torch.int64),
        "history": torch.zeros((1, 2 * w), dtype=torch.int16),
    }
    net.eval()
    with torch.no_grad():
        out_seat1 = net(batch)
    raw_seat0 = raw.clone()
    raw_seat0[1, expected_slot] = 0
    batch0 = dict(batch, raw=raw_seat0)
    with torch.no_grad():
        out_seat0 = net(batch0)
    assert not torch.allclose(out_seat1["value"], out_seat0["value"]) or not torch.allclose(out_seat1["logits"], out_seat0["logits"])


def test_h5_posix_pipe_mux_read_handles_blocking_and_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(os, "readv"):
        pytest.skip("POSIX only")
    mux = pipes_mod.PosixPipeMux()
    try:
        r_fd, w_fd = os.pipe()
        in_r, in_w = os.pipe()
        conn = pipes_mod.PosixPipeConn(mux, r_fd, "t0", in_w, lambda _: None, max_bytes=1024)
        conn.child_fds = (in_r, w_fd)
        mux._conns[r_fd] = conn
        mux._ep.register(r_fd, mux._in)

        def raise_blocking(_fd: int, _bufs: object) -> int:
            raise BlockingIOError(11, "EAGAIN")

        monkeypatch.setattr(os, "readv", raise_blocking)
        mux._read(conn)
        assert conn.state != "closed"
        assert r_fd in mux._conns

        def raise_reset(_fd: int, _bufs: object) -> int:
            raise OSError(104, "ECONNRESET")

        monkeypatch.setattr(os, "readv", raise_reset)
        mux._read(conn)
        assert conn.state == "closed"
        assert r_fd not in mux._conns
    finally:
        mux.close()


def test_m3_posix_pipe_mux_open_cleans_up_fds_on_register_error(monkeypatch: pytest.MonkeyPatch) -> None:
    if not hasattr(os, "readv"):
        pytest.skip("POSIX only")
    mux = pipes_mod.PosixPipeMux()
    created_fds: list[int] = []
    real_pipe = os.pipe

    def tracked_pipe() -> tuple[int, int]:
        r, w = real_pipe()
        created_fds.extend([r, w])
        return r, w

    monkeypatch.setattr(os, "pipe", tracked_pipe)

    class FailingEpoll:
        def register(self, _fd: int, _mask: int) -> None:
            raise OSError(28, "ENOSPC")

        def close(self) -> None:
            pass

    real_ep = mux._ep
    monkeypatch.setattr(mux, "_ep", FailingEpoll())
    try:
        with pytest.raises(OSError):
            mux.open("leak-test", lambda _: None)
        assert len(mux._conns) == 0
        assert len(created_fds) == 4
        for fd in created_fds:
            with pytest.raises(OSError):
                os.fstat(fd)
    finally:
        for fd in created_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        monkeypatch.setattr(mux, "_ep", real_ep)
        mux.close()


def test_m4_host_process_init_cleans_up_mux_and_handler_on_spawn_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mux = MagicMock()
    conn = MagicMock()
    conn.name = "fake"
    mux.open.return_value = conn

    def raise_oserror(*_a: object, **_kw: object) -> None:
        raise OSError("no such file")

    monkeypatch.setattr(host_mod.subprocess, "Popen", raise_oserror)
    before_loggers = set(logging.root.manager.loggerDict.keys())
    cfg = host_mod.HostConfig(
        command=("nonexistent-binary",),
        transport="pipe",
        log_path=str(tmp_path / "h.log"),
        name="m4test",
    )
    with pytest.raises(host_mod.HostUnrecoverable):
        host_mod.HostProcess(cfg, mux=mux)
    assert mux.release.call_count == 1
    after_loggers = set(logging.root.manager.loggerDict.keys()) - before_loggers
    for name in after_loggers:
        if name.startswith("spire.host.stderr.m4test."):
            lg = logging.getLogger(name)
            assert len(lg.handlers) == 0


def test_l2_export_onnx_synthetic_batch_sets_acting_seat_slot() -> None:
    tok, _vocab = _make_tok_and_vocab()
    rng = np.random.default_rng(7)
    batch = export_onnx._make_synthetic_batch(tok, 6, 2, 1, 2, 2, 2, [1, 2], False, rng)
    acting_slot = tok.layout.slot(Ent.DECISION, G.ACTING_SEAT)
    raw = batch["raw"]
    assert acting_slot == 8
    found_zero = int(raw[1, acting_slot].item()) == 0
    if not found_zero:
        pytest.fail(f"expected raw[1, {acting_slot}] == 0, got {int(raw[1, acting_slot].item())}")
    src = Path(export_onnx.__file__).read_text(encoding="utf-8")
    assert "hasattr(spire_model.SpireNet, \"_decision_acting_seat_col\")" not in src


def test_l3_dump_golden_parity_includes_ban_card_ids() -> None:
    src = Path(dump_golden_parity.__file__).read_text(encoding="utf-8")
    assert "ban_card_ids_i16_b64" in src
    assert "has_ban_card_ids" in src or '"ban_card_ids" in batch' in src


def test_l4_shm_ring_close_is_idempotent() -> None:
    ring, _spec = ipc_mod.ShmRing.create(4096)
    ring.close()
    ring.close()


def test_l5_default_command_propagates_malformed_toml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "real_host.toml"
    bad.write_text("not valid = [toml", encoding="utf-8")
    monkeypatch.setattr(host_mod, "REAL_HOST_CONFIG", bad)
    with pytest.raises((ValueError, KeyError, OSError)):
        host_mod._default_command()

    missing = tmp_path / "does_not_exist.toml"
    monkeypatch.setattr(host_mod, "REAL_HOST_CONFIG", missing)
    assert host_mod._default_command() == ()


def test_l6_catalog_entry_clamps_negative_level() -> None:
    vocab = Vocab.load(ROOT / "host" / "vocab" / "vocab.json")
    catalog = Catalog.load(ROOT / "host" / "vocab" / "catalog.json", vocab)
    card_ids = sorted(catalog.entries["card"].keys())
    target = None
    for cid in card_ids:
        levels = catalog.entries["card"][cid]
        if len(levels) >= 2 and levels[0] != levels[-1]:
            target = cid
            break
    assert target is not None
    assert catalog.entry("card", target, level=-1) == catalog.entry("card", target, level=0)


def test_l7_binary_frame_loaders_reject_zero_and_truncated(tmp_path: Path) -> None:
    zero_file = tmp_path / "zero.bin"
    zero_file.write_bytes(struct.pack("<I", 0))
    trunc_file = tmp_path / "trunc.bin"
    trunc_file.write_bytes(struct.pack("<I", 10) + b"123")

    for loader in (export_onnx._load_frames_bin, dump_golden_parity._load_frames):
        with pytest.raises(ValueError):
            loader(zero_file)
        with pytest.raises(ValueError):
            loader(trunc_file)
