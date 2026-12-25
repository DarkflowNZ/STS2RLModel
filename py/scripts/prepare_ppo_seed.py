"""Convert a Stage 1 distilled checkpoint into a 100% native spire.train initial checkpoint.

Builds the exact Learner from the target run JSON config, copies the distilled EMA weights into
both online model and EMA networks, keeps fresh AdamW param groups / return moments / RNG state,
and writes via Learner.save() so spire.train --resume --resume-from loads cleanly with zero hacks.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))

import torch

from spire.learner import Learner
from spire.model import ModelConfig, SpireNet
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.train import build, load_config
from spire.vocab import Catalog, Vocab


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="Distilled checkpoint (uses ema weights)")
    ap.add_argument("--config", type=Path, required=True, help="Target spire.train JSON config")
    ap.add_argument("--out", type=Path, required=True, help="Output native spire.train checkpoint")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    vocab = Vocab.load(ROOT / "host" / "vocab" / "vocab.json")
    catalog = Catalog.load(ROOT / "host" / "vocab" / "catalog.json", vocab)
    tok = Tokenizer(vocab, cfg.tokenizer)

    src_ck = torch.load(args.src, map_location="cpu", weights_only=True)
    mcfg = build(ModelConfig, src_ck["extra"]["model_config"])
    model = SpireNet(tok.layout, mcfg, catalog)
    weights = src_ck.get("ema") or src_ck["model"]
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing[:10]} unexpected={unexpected[:10]}")

    learner = Learner(model, tok, cfg.ppo, device=args.device, fast=False, graphs=False, compile_model=False)
    learner.ema.load_state_dict(weights, strict=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    learner.save(args.out, extra=src_ck["extra"])
    print(f"Prepared native spire.train seed checkpoint -> {args.out} (from {args.src.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
