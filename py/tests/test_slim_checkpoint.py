"""Verify slim_checkpoint.py preserves v3 MoE routing and fight_win_head cleanly."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "scripts"))

import slim_checkpoint
from spire.evalpanel import load_policy_net

SEED_CKPT = ROOT / "checkpoints" / "coop" / "coop_multichar_v3_moe8_seed.pt"
VOCAB = ROOT / "host" / "vocab" / "vocab.json"
CATALOG = ROOT / "host" / "vocab" / "catalog.json"


def test_slim_checkpoint_preserves_v3_moe8_and_fight_win_head(tmp_path: Path) -> None:
    if not SEED_CKPT.exists():
        pytest.skip(f"seed checkpoint not present: {SEED_CKPT}")
    dst = tmp_path / "slim_v3_moe8.pt"
    slim_checkpoint.main(str(SEED_CKPT), str(dst))
    assert dst.exists()
    assert dst.stat().st_size <= SEED_CKPT.stat().st_size

    _net_orig, _tok_orig, ver_orig, extra_orig = load_policy_net(
        SEED_CKPT, device="cpu", weights="ema", vocab_path=VOCAB, catalog_path=CATALOG
    )
    _net_slim, _tok_slim, ver_slim, extra_slim = load_policy_net(
        dst, device="cpu", weights="ema", vocab_path=VOCAB, catalog_path=CATALOG
    )
    assert int(ver_slim) == int(ver_orig)
    assert int(extra_slim["vocab_hash"]) == int(extra_orig["vocab_hash"])
    assert int(extra_slim["catalog_hash"]) == int(extra_orig["catalog_hash"])
    mcfg = extra_slim.get("model_config") or {}
    assert int(mcfg.get("char_experts") or 0) == 8
    assert bool(mcfg.get("fight_win_head", False)) is True
