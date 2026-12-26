"""Strict one-time lossless migration adding zero-init character-routed FFN experts
(``model.char_experts > 0, model.char_expert_ff > 0``).

All existing online weights, EMA weights, AdamW steps/moments across all existing optimizer groups
(``base``, ``plan``, ``critic``, ``public_inputs_v2``, ``fool_mech``, ``crystal_mech``,
``class_deck_mech``), counters, ``ret_moments``, and RNG states stay bit-for-bit exact. Each
transformer block's ``exp_w1`` is initialized deterministically from ``CHAR_EXPERTS_INIT_SEED``
with ``normal(0, init_std)``, while ``exp_b1``, ``exp_w2``, and ``exp_b2`` start at exact zero
(``0.0`` Step-0 forward diff in fp32 and bf16).

``learner._param_groups`` routes ``exp_w1`` / ``exp_w2`` into the existing ``decay`` group and
``exp_b1`` / ``exp_b2`` into the existing ``other`` (no-decay) group, preserving the optimizer
group count and tags identically.

Usage::

    python -B -m spire.migrate_char_experts \\
        --src <in.pt> --dst <out.pt> \\
        --char-experts 8 --char-expert-ff 512 \\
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

CHAR_EXPERTS_INIT_SEED = 0x43484558  # "CHEX"
_EXP_SUFFIXES = ("exp_w1", "exp_b1", "exp_w2", "exp_b2")
_ZERO_EXP_SUFFIXES = ("exp_b1", "exp_w2", "exp_b2")


def char_experts_added_keys(net: SpireNet) -> tuple[str, ...]:
    """Ordered ``blocks.<i>.exp_<w1|b1|w2|b2>`` state_dict keys of ``net``."""
    assert net.config.char_experts > 0 and net.config.char_expert_ff > 0, (
        "target net must have model.char_experts > 0 and model.char_expert_ff > 0"
    )
    out: list[str] = []
    for k in net.state_dict():
        parts = k.split(".")
        if len(parts) == 3 and parts[0] == "blocks" and parts[1].isdigit() and parts[2] in _EXP_SUFFIXES:
            out.append(k)
    return tuple(out)


def _init_char_expert_tensors(net: SpireNet) -> dict[str, Tensor]:
    """Deterministic expert tensors: ``exp_w1`` ~ N(0, init_std), ``exp_b1/w2/b2`` == 0."""
    expected = net.state_dict()
    added = char_experts_added_keys(net)
    assert added, "target net has no char_experts parameters"
    g = torch.Generator().manual_seed(CHAR_EXPERTS_INIT_SEED)
    out: dict[str, Tensor] = {}
    for k in added:
        t = expected[k]
        suffix = k.rsplit(".", 1)[-1]
        if suffix == "exp_w1":
            out[k] = torch.empty(t.shape, dtype=t.dtype).normal_(0.0, net.config.init_std, generator=g)
        else:
            out[k] = torch.zeros(t.shape, dtype=t.dtype)
    return out


def migrate_char_experts_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Copy every pre-char_experts weight bit-for-bit and insert deterministic ``exp_*`` tensors."""
    assert net.config.char_experts > 0 and net.config.char_expert_ff > 0, (
        "char_experts migration requires char_experts > 0 and char_expert_ff > 0"
    )
    expected = net.state_dict()
    added = set(char_experts_added_keys(net))
    assert added, "target net has no char_experts parameters"
    assert set(state) == set(expected) - added, (
        f"source keys mismatch: missing={sorted((set(expected) - added) - set(state))[:5]}, "
        f"extra={sorted(set(state) - (set(expected) - added))[:5]}"
    )
    init_exp = _init_char_expert_tensors(net)
    out: dict[str, Tensor] = {}
    for k, v in state.items():
        assert v.shape == expected[k].shape and v.dtype == expected[k].dtype, (k, v.shape, expected[k].shape)
        out[k] = v.detach().clone()
    for k, v in init_exp.items():
        out[k] = v
    for k in added:
        if k.rsplit(".", 1)[-1] in _ZERO_EXP_SUFFIXES:
            assert torch.count_nonzero(out[k]) == 0, f"{k} must be exact zero at migration"
    return {k: out[k] for k in expected}


def migrate_char_experts_optimizer(
    saved: dict[str, Any], net: SpireNet, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Preserve every old AdamW step & moment across all existing parameter groups; initialize
    ``step=0`` and zero moments for the new ``blocks.*.exp_*`` parameters."""
    assert net.config.char_experts > 0 and net.config.char_expert_ff > 0, (
        "char_experts optimizer migration requires char_experts > 0 and char_expert_ff > 0"
    )
    assert not optimizer.state, "char_experts migration must precede optimizer updates"
    added_names = set(char_experts_added_keys(net))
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
def verify_zero_step_char_experts(
    orig_net: SpireNet,
    mig_net: SpireNet,
    tok: Any,
    frames: Sequence[Any],
    *,
    bf16: bool = False,
) -> dict[str, Any]:
    """Verify exact ``0.0`` Step-0 forward parity across all ``OUTPUT_KEYS`` on ``frames``."""
    from .proto import Frame, parse_frame

    assert orig_net.config.char_experts == 0 and mig_net.config.char_experts > 0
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
    passed = bit_exact and all(v == 0.0 for v in max_diff.values())
    return {
        "passed": passed,
        "bit_exact": bit_exact,
        "n_frames": len(parsed),
        "device": str(dev),
        "dtype": "bf16" if bf16 else "fp32",
        "max_abs_diff": max_diff,
    }


def migrate_checkpoint(
    src: Path,
    dst: Path,
    *,
    char_experts: int = 8,
    char_expert_ff: int = 512,
    vocab_path: Path | None = None,
    catalog_path: Path | None = None,
    overwrite: bool = False,
    verify_frames: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Migrate a full or slim ``spire.train`` checkpoint on CPU to ``char_experts > 0`` (exact 0.0 diff)."""
    from .evalpanel import load_catalog
    from .learner import _param_groups
    from .tokenize import Tokenizer, TokenizerConfig
    from .train import build
    from .vocab import Vocab, make_synthetic_vocab

    assert isinstance(char_experts, int) and not isinstance(char_experts, bool) and char_experts > 0, (
        f"char_experts {char_experts}: must be a positive integer"
    )
    assert isinstance(char_expert_ff, int) and not isinstance(char_expert_ff, bool) and char_expert_ff > 0, (
        f"char_expert_ff {char_expert_ff}: must be a positive integer"
    )
    assert overwrite or not dst.exists(), f"{dst} already exists; migration never overwrites without --overwrite"
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert ck["format"] == 1
    extra = dict(ck["extra"])
    before_m = build(ModelConfig, extra["model_config"])
    before_t = build(TokenizerConfig, extra["tokenizer"])
    assert before_m.char_experts == 0, (
        f"source checkpoint already has model.char_experts = {before_m.char_experts}"
    )
    after_m = replace(before_m, char_experts=char_experts, char_expert_ff=char_expert_ff)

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
        k: migrate_char_experts_weights(ck[k], net)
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
        verify_report = verify_zero_step_char_experts(orig_net, net, tok, raw_frames, bf16=False)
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
        out["optimizer"] = migrate_char_experts_optimizer(ck["optimizer"], net, opt)

    extra["model_config"] = model_config_dict(after_m)
    out["extra"] = extra

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, dst)

    added = char_experts_added_keys(net)
    counters = ck.get("counters") or {}
    opt_groups_summary: list[dict[str, Any]] = []
    if out.get("optimizer") is not None:
        for gi, g in enumerate(out["optimizer"]["param_groups"]):
            tag = (
                "critic"
                if g.get("critic")
                else "plan"
                if g.get("plan")
                else "public_inputs_v2"
                if g.get("public_inputs_v2")
                else "fool_mech"
                if g.get("fool_mech")
                else "crystal_mech"
                if g.get("crystal_mech")
                else "class_deck_mech"
                if g.get("class_deck_mech")
                else "base"
            )
            opt_groups_summary.append({
                "idx": gi,
                "tag": tag,
                "n_params": len(g["params"]),
                "lr": float(g["lr"]),
                "lr_mult": float(g.get("lr_mult", 1.0)),
                "weight_decay": float(g.get("weight_decay", 0.0)),
            })
    summary: dict[str, Any] = {
        "src": str(src),
        "dst": str(dst),
        "version": int(counters.get("version", 0)),
        "samples_seen": int(counters.get("samples_seen", 0)),
        "d_model": int(after_m.d_model),
        "n_layers": int(after_m.n_layers),
        "char_experts": int(after_m.char_experts),
        "char_expert_ff": int(after_m.char_expert_ff),
        "has_optimizer": out.get("optimizer") is not None,
        "optimizer_groups": opt_groups_summary,
        "added_params": len(added),
        "added_numel": sum(int(net.state_dict()[k].numel()) for k in added),
    }
    if verify_report is not None:
        summary["verify_zero_step"] = verify_report
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Migrate a checkpoint to model.char_experts > 0 (exact 0.0 Step-0 forward diff)."
    )
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--char-experts", type=int, default=8)
    ap.add_argument("--char-expert-ff", type=int, default=512)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--catalog", type=Path, default=None)
    ap.add_argument(
        "--verify-frames",
        type=Path,
        nargs="*",
        default=None,
        help="Optional .frame files to assert exact 0.0 Step-0 parity before writing --dst.",
    )
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    print(
        json.dumps(
            migrate_checkpoint(
                args.src,
                args.dst,
                char_experts=args.char_experts,
                char_expert_ff=args.char_expert_ff,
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
