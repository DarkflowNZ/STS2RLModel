"""Strict one-time lossless migration adding zero-init ``fight_win_head`` (``model.fight_win_head = True``).

All existing online weights, EMA weights, AdamW steps/moments across all existing optimizer groups,
counters, ``ret_moments``, and RNG states stay bit-for-bit exact. The new ``fight_win_head.weight``
and ``fight_win_head.bias`` start at exact zero (``0.0`` Step-0 forward diff across ``OUTPUT_KEYS``,
``fight_win_logit == 0.0``).

Usage::

    python -B -m spire.migrate_fight_win_head \\
        --src <in.pt> --dst <out.pt> \\
        --vocab <vocab.json> --catalog <catalog.json>
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .model import OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict

ADDED_KEYS = ("fight_win_head.weight", "fight_win_head.bias")


def fight_win_head_added_keys(net: SpireNet) -> tuple[str, ...]:
    """Ordered ``fight_win_head.*`` state_dict keys of ``net``."""
    assert net.config.fight_win_head and net.fight_win_head is not None, (
        "target net must have model.fight_win_head = True"
    )
    return ADDED_KEYS


def migrate_fight_win_head_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Copy every pre-fight_win_head weight bit-for-bit and append exact-zero ``fight_win_head.*``."""
    assert net.config.fight_win_head and net.fight_win_head is not None, (
        "fight_win_head migration requires model.fight_win_head = True"
    )
    expected = net.state_dict()
    added = set(ADDED_KEYS)
    assert set(state) == set(expected) - added, (
        f"source keys mismatch: missing={sorted((set(expected) - added) - set(state))[:5]}, "
        f"extra={sorted(set(state) - (set(expected) - added))[:5]}"
    )
    out: dict[str, Tensor] = {}
    for k, v in state.items():
        assert v.shape == expected[k].shape and v.dtype == expected[k].dtype, (k, v.shape, expected[k].shape)
        out[k] = v.detach().clone()
    for k in ADDED_KEYS:
        out[k] = torch.zeros(expected[k].shape, dtype=expected[k].dtype)
        assert torch.count_nonzero(out[k]) == 0, f"{k} must be exact zero at migration"
    return {k: out[k] for k in expected}


def migrate_fight_win_head_optimizer(
    saved: dict[str, Any], net: SpireNet, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Preserve every old AdamW step & moment; initialize ``step=0`` and zero moments for ``fight_win_head.*``."""
    assert net.config.fight_win_head and net.fight_win_head is not None, (
        "fight_win_head optimizer migration requires model.fight_win_head = True"
    )
    assert not optimizer.state, "fight_win_head migration must precede optimizer updates"
    added_names = set(ADDED_KEYS)
    names = {id(p): name for name, p in net.named_parameters()}
    current = optimizer.state_dict()
    assert len(saved["param_groups"]) == len(current["param_groups"]), (
        f"migration cannot change optimizer group count: "
        f"saved={len(saved['param_groups'])} current={len(current['param_groups'])}"
    )
    remap: dict[int, tuple[int, str, torch.nn.Parameter, bool]] = {}
    added: list[tuple[int, torch.nn.Parameter, bool]] = []
    groups: list[dict[str, Any]] = []
    for old, new, live in zip(saved["param_groups"], current["param_groups"], optimizer.param_groups):
        existing: list[tuple[int, str, torch.nn.Parameter, bool]] = []
        amsgrad = bool(old["amsgrad"])
        for after_id, param in zip(new["params"], live["params"]):
            nm = names[id(param)]
            if nm in added_names:
                added.append((after_id, param, amsgrad))
            else:
                existing.append((after_id, nm, param, amsgrad))
        assert len(old["params"]) == len(existing), (
            f"existing param count changed: old={len(old['params'])} existing={len(existing)}"
        )
        for before_id, target in zip(old["params"], existing):
            assert before_id not in remap, "duplicate optimizer parameter ID"
            remap[before_id] = target
        groups.append({**copy.deepcopy(old), "params": new["params"]})

    assert len(added) == len(added_names), f"expected {len(added_names)} added params, found {len(added)}"
    assert set(saved["state"]) <= set(remap), "optimizer state references an unknown parameter"

    state: dict[int, dict[str, Tensor]] = {}
    step_ref: Tensor | None = None
    for before_id, entry in saved["state"].items():
        after_id, nm, param, _ = remap[before_id]
        for k, v in entry.items():
            assert k == "step" or v.shape == param.shape, f"{nm}.{k}: Adam state shape mismatch"
        state[after_id] = {k: v.detach().clone() for k, v in entry.items()}
        step_ref = entry["step"]
    if step_ref is not None:
        for new_id, new_param, new_amsgrad in added:
            keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if new_amsgrad else ("exp_avg", "exp_avg_sq")
            state[new_id] = {
                "step": torch.zeros_like(step_ref),
                **{k: torch.zeros(new_param.shape, dtype=new_param.dtype) for k in keys},
            }
    return {"state": state, "param_groups": groups}


@torch.inference_mode()
def verify_zero_step_fight_win_head(
    orig_net: SpireNet,
    mig_net: SpireNet,
    tok: Any,
    frames: Sequence[Any],
    *,
    bf16: bool = False,
) -> dict[str, Any]:
    """Verify exact ``0.0`` Step-0 forward parity across ``OUTPUT_KEYS`` and ``fight_win_logit == 0.0``."""
    from .proto import Frame, parse_frame

    assert not orig_net.config.fight_win_head and mig_net.config.fight_win_head
    orig_net.eval()
    mig_net.eval()
    dev = next(orig_net.parameters()).device
    max_diff: dict[str, float] = {k: 0.0 for k in OUTPUT_KEYS}
    bit_exact = True
    parsed = [f if isinstance(f, Frame) else parse_frame(f) for f in frames]
    samples = [tok.encode(f) for f in parsed]
    batch = {k: v.to(dev) for k, v in tok.collate(samples).items()}
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
        out_a = orig_net(batch)
        out_b = mig_net(batch)
    for k in OUTPUT_KEYS:
        a, b = out_a[k], out_b[k]
        if not torch.equal(a, b):
            bit_exact = False
        fin = torch.isfinite(a) & torch.isfinite(b)
        assert torch.equal(torch.isfinite(a), torch.isfinite(b)), f"{k}: finiteness mismatch"
        d = float((a[fin] - b[fin]).abs().max().item()) if bool(fin.any()) else 0.0
        max_diff[k] = d
    fw_max = float(out_b["fight_win_logit"].abs().max().item())
    passed = bit_exact and all(v == 0.0 for v in max_diff.values()) and fw_max == 0.0
    return {
        "passed": passed,
        "bit_exact": bit_exact,
        "n_frames": len(parsed),
        "device": str(dev),
        "dtype": "bf16" if bf16 else "fp32",
        "max_abs_diff": max_diff,
        "fight_win_logit_max_abs": fw_max,
    }


def migrate_checkpoint(
    src: Path,
    dst: Path,
    *,
    vocab_path: Path | None = None,
    catalog_path: Path | None = None,
    overwrite: bool = False,
    verify_frames: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Migrate a full or slim ``spire.train`` checkpoint on CPU to ``model.fight_win_head = True``."""
    from .evalpanel import load_catalog
    from .learner import _param_groups
    from .tokenize import Tokenizer, TokenizerConfig
    from .train import build
    from .vocab import Vocab, make_synthetic_vocab

    assert overwrite or not dst.exists(), f"{dst} already exists; migration never overwrites without --overwrite"
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert ck["format"] == 1
    extra = dict(ck["extra"])
    before_m = build(ModelConfig, extra["model_config"])
    before_t = build(TokenizerConfig, extra["tokenizer"])
    assert not before_m.fight_win_head, "source checkpoint already has model.fight_win_head = True"
    after_m = replace(before_m, fight_win_head=True)

    vocab_src = str(vocab_path) if vocab_path is not None else str(extra.get("vocab", "synthetic"))
    vocab = Vocab(make_synthetic_vocab()) if vocab_src == "synthetic" else Vocab.load(vocab_src)
    if "vocab_hash" in extra:
        assert int(vocab.hash) == int(extra["vocab_hash"]), (
            f"source vocabulary hash mismatch: {vocab.hash} != {extra['vocab_hash']}"
        )
    catalog_src = str(catalog_path) if catalog_path is not None else str(extra.get("catalog", ""))
    catalog = load_catalog(catalog_src, vocab) if catalog_src else None
    if "catalog_hash" in extra:
        got_ch = 0 if catalog is None else int(catalog.hash)
        assert got_ch == int(extra["catalog_hash"]), (
            f"source catalog hash mismatch: {got_ch} != {extra['catalog_hash']}"
        )

    tok = Tokenizer(vocab, before_t, native=False)
    net = SpireNet(tok.layout, after_m, catalog)
    migrated = {
        k: migrate_fight_win_head_weights(ck[k], net)
        for k in ("model", "ema")
        if k in ck and ck[k] is not None
    }
    assert migrated, "source checkpoint has neither 'model' nor 'ema' weights"

    verify_report: dict[str, Any] | None = None
    if verify_frames:
        orig_net = SpireNet(tok.layout, before_m, catalog)
        wkey = "ema" if "ema" in migrated else "model"
        orig_net.load_state_dict(ck[wkey], strict=True)
        net.load_state_dict(migrated[wkey], strict=True)
        raw_frames = [Path(p).read_bytes() for p in verify_frames]
        verify_report = verify_zero_step_fight_win_head(orig_net, net, tok, raw_frames, bf16=False)
        assert verify_report["passed"], f"zero-step verification failed: {verify_report}"

    out = {**ck, **migrated}
    if ck.get("optimizer") is not None:
        saved_pg = ck["optimizer"]["param_groups"]
        saved_pv2_g = next((g for g in saved_pg if g.get("public_inputs_v2")), None)
        pv2_lr_mult = (
            float(saved_pv2_g.get("lr_mult", ck["config"].get("public_inputs_v2_lr_mult", 1.0)))
            if saved_pv2_g is not None
            else 1.0
        )
        saved_fm_g = next((g for g in saved_pg if g.get("fool_mech")), None)
        fm_lr_mult = (
            float(saved_fm_g.get("lr_mult", ck["config"].get("fool_mech_lr_mult", 1.0)))
            if saved_fm_g is not None
            else 1.0
        )
        saved_cm_g = next((g for g in saved_pg if g.get("crystal_mech")), None)
        cm_lr_mult = (
            float(saved_cm_g.get("lr_mult", ck["config"].get("crystal_mech_lr_mult", 1.0)))
            if saved_cm_g is not None
            else 1.0
        )
        saved_cdm_g = next((g for g in saved_pg if g.get("class_deck_mech")), None)
        cdm_lr_mult = (
            float(saved_cdm_g.get("lr_mult", ck["config"].get("class_deck_mech_lr_mult", 1.0)))
            if saved_cdm_g is not None
            else 1.0
        )
        if after_m.critic is not None:
            from .critic import optimizer_groups

            crit_lr = float(ck["config"].get("critic", {}).get("lr", 3e-4))
            pg = optimizer_groups(
                net,
                float(ck["config"]["weight_decay"]),
                crit_lr,
                public_inputs_v2_lr_mult=pv2_lr_mult,
                fool_mech_lr_mult=fm_lr_mult,
                crystal_mech_lr_mult=cm_lr_mult,
                class_deck_mech_lr_mult=cdm_lr_mult,
            )
        else:
            saved_plan_g = next((g for g in saved_pg if g.get("plan")), None)
            if saved_plan_g is not None:
                plan_lr_mult = float(
                    saved_plan_g.get("lr_mult", ck["config"].get("plans", {}).get("plan_lr_mult", 1.0))
                )
                pg = _param_groups(
                    net,
                    float(ck["config"]["weight_decay"]),
                    plan_lr_mult=plan_lr_mult,
                    public_inputs_v2_lr_mult=pv2_lr_mult,
                    fool_mech_lr_mult=fm_lr_mult,
                    crystal_mech_lr_mult=cm_lr_mult,
                    class_deck_mech_lr_mult=cdm_lr_mult,
                    split_plan=True,
                )
            else:
                pg = _param_groups(
                    net,
                    float(ck["config"]["weight_decay"]),
                    plan_lr_mult=1.0,
                    public_inputs_v2_lr_mult=pv2_lr_mult,
                    fool_mech_lr_mult=fm_lr_mult,
                    crystal_mech_lr_mult=cm_lr_mult,
                    class_deck_mech_lr_mult=cdm_lr_mult,
                    split_plan=False,
                )
        opt = torch.optim.AdamW(pg, lr=float(ck["config"]["lr"]))
        out["optimizer"] = migrate_fight_win_head_optimizer(ck["optimizer"], net, opt)

    extra["model_config"] = model_config_dict(after_m)
    out["extra"] = extra

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, dst)

    counters = ck.get("counters") or {}
    summary: dict[str, Any] = {
        "src": str(src),
        "dst": str(dst),
        "version": int(counters.get("version", 0)),
        "samples_seen": int(counters.get("samples_seen", 0)),
        "d_model": int(after_m.d_model),
        "fight_win_head": True,
        "has_optimizer": out.get("optimizer") is not None,
        "added_params": len(ADDED_KEYS),
        "added_numel": sum(int(net.state_dict()[k].numel()) for k in ADDED_KEYS),
    }
    if verify_report is not None:
        summary["verify_zero_step"] = verify_report
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Migrate a checkpoint to model.fight_win_head = True (exact 0.0 Step-0 diff)."
    )
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--catalog", type=Path, default=None)
    ap.add_argument("--verify-frames", type=Path, nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    print(
        json.dumps(
            migrate_checkpoint(
                args.src,
                args.dst,
                vocab_path=args.vocab,
                catalog_path=args.catalog,
                overwrite=args.overwrite,
                verify_frames=args.verify_frames,
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
