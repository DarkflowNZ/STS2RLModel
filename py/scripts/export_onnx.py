from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import spire.model as spire_model
from spire.evalpanel import load_policy_net
from spire.proto import parse_frame
from spire.schema import G
from spire.tokenize import Sample, Tokenizer, history_width

BASE_INPUT_NAMES = (
    "types",
    "raw",
    "rel",
    "dest",
    "edges",
    "tok_mask",
    "act_mask",
    "kid_mask",
    "var_mask",
    "cond",
    "history",
)


def _onnx_bag_sum(ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    idx = ids.long().clamp(0, table.shape[0] - 1)
    emb = table[idx]
    mask = (ids != 0).unsqueeze(-1).to(emb.dtype)
    return (emb * mask).sum(dim=1)


def _onnx_embedding_bag_sum(ids: torch.Tensor, table: torch.Tensor, atomic: bool) -> torch.Tensor:
    return _onnx_bag_sum(ids, table)


class OnnxExportWrapper(nn.Module):
    def __init__(self, net: spire_model.SpireNet, include_ban: bool) -> None:
        super().__init__()
        self.net = net
        self.include_ban = include_ban

    def forward(
        self,
        types: torch.Tensor,
        raw: torch.Tensor,
        rel: torch.Tensor,
        dest: torch.Tensor,
        edges: torch.Tensor,
        tok_mask: torch.Tensor,
        act_mask: torch.Tensor,
        kid_mask: torch.Tensor,
        var_mask: torch.Tensor,
        cond: torch.Tensor,
        history: torch.Tensor,
        *extra: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch: dict[str, torch.Tensor] = {
            "types": types,
            "raw": raw,
            "rel": rel,
            "dest": dest,
            "edges": edges,
            "tok_mask": tok_mask,
            "act_mask": act_mask,
            "kid_mask": kid_mask,
            "var_mask": var_mask,
            "cond": cond,
            "history": history,
        }
        if self.include_ban and extra:
            batch["ban_card_ids"] = extra[0]
        out = self.net(batch)
        logits = out["logits"]
        value = out["value"]
        pwin_logit = out["pwin_logit"]
        if "fight_win_logit" in out:
            fight_win_logit = out["fight_win_logit"]
        else:
            fight_win_logit = torch.zeros_like(pwin_logit)
        return logits, value, pwin_logit, fight_win_logit


def _make_synthetic_batch(
    tok: Tokenizer,
    n_tok: int,
    n_kid: int,
    n_var: int,
    n_act: int,
    n_edge: int,
    n_seats: int,
    char_ids: list[int],
    include_ban: bool,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    w = tok.width
    counts = np.array([n_tok, n_kid, n_var, n_act], dtype=np.int64)
    total = int(counts.sum())
    types = np.zeros(total, dtype=np.int64)
    types[0] = int(spire_model.Ent.GLOBAL)
    types[1] = int(spire_model.Ent.DECISION)
    for s in range(n_seats):
        if 2 + s < n_tok:
            types[2 + s] = int(spire_model.Ent.SEAT)
    for i in range(2 + n_seats, n_tok):
        types[i] = int(rng.choice([3, 4, 5, 6, 7, 8, 9, 10]))
    k_start = n_tok
    kid_pool = [int(spire_model.Ent.POWER), int(spire_model.Ent.INTENT), int(spire_model.Ent.OPTION), int(spire_model.Ent.REF)]
    if getattr(tok.config, "forecast", False):
        kid_pool.append(int(spire_model.Ent.FORECAST))
    if getattr(tok.config, "structured_obs", False):
        kid_pool.append(int(spire_model.Ent.STRUCT_REF))
    if getattr(tok.config, "public_inputs_v2", False):
        kid_pool.extend([
            int(spire_model.Ent.PUB_RUN),
            int(spire_model.Ent.PUB_CARD_META),
            int(spire_model.Ent.PUB_FOE_PASSIVE),
            int(spire_model.Ent.PUB_CARD_ROW_EXTRA),
            int(spire_model.Ent.PUB_MAP_NODE_ODDS),
            int(spire_model.Ent.PUB_PARENT_MENU),
        ])
    for i in range(n_kid):
        types[k_start + i] = int(rng.choice(kid_pool))
    v_start = k_start + n_kid
    for i in range(n_var):
        types[v_start + i] = int(spire_model.Ent.VAR) if hasattr(spire_model.Ent, "VAR") else 14
    a_start = v_start + n_var
    for i in range(n_act):
        types[a_start + i] = int(spire_model.Ent.ACTION) if hasattr(spire_model.Ent, "ACTION") else 15

    raw = rng.integers(0, 6, size=(total, w), dtype=np.int16)
    raw[0, 0] = 1
    if n_tok > 1:
        raw[1, 0] = 1
        raw[1, tok.layout.slot(spire_model.Ent.DECISION, G.ACTING_SEAT)] = 0

    rel = np.full((total, 3), -1, dtype=np.int16)
    for i in range(n_kid):
        rel[k_start + i, 0] = int(rng.integers(0, max(1, n_tok)))
    for i in range(n_var):
        rel[v_start + i, 0] = int(rng.integers(0, max(1, total)))
    for i in range(n_act):
        rel[a_start + i, 0] = int(rng.integers(0, max(1, n_tok)))
        rel[a_start + i, 1] = int(rng.integers(0, max(1, n_tok)))
        rel[a_start + i, 2] = 2 if n_tok > 2 else 0

    edges = np.zeros((n_edge, 3), dtype=np.int32)
    for i in range(n_edge):
        edges[i, 0] = int(rng.integers(0, max(1, n_tok)))
        edges[i, 1] = int(rng.integers(0, max(1, n_tok)))
        edges[i, 2] = int(i % 2)

    cond = np.zeros(6, dtype=np.int64)
    cond[0] = 0
    cond[1] = n_seats
    for s in range(min(4, len(char_ids))):
        cond[2 + s] = char_ids[s]

    history = np.zeros(history_width(w), dtype=np.int16)
    sample = Sample(
        types=types.astype(np.int8),
        raw=raw,
        rel=rel,
        edges=edges,
        cond=cond,
        counts=counts,
        history=history,
        ban_cards=np.zeros(spire_model.MAX_RANDOM_BAN_CARDS, dtype=np.int16) if include_ban else None,
    )
    batch = tok.collate([sample])
    return batch


def _load_frames_bin(path: Path) -> list[bytes]:
    data = path.read_bytes()
    out: list[bytes] = []
    pos = 0
    while pos + 4 <= len(data):
        length = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if length == 0 or pos + length > len(data):
            raise ValueError(f"invalid or truncated frame at offset {pos - 4}: length={length}, remaining={len(data) - pos}")
        out.append(data[pos : pos + length])
        pos += length
    return out


def _batch_to_tuple(batch: dict[str, torch.Tensor], input_names: tuple[str, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(batch[name] for name in input_names)


def _batch_to_numpy(batch: dict[str, torch.Tensor], input_names: tuple[str, ...]) -> dict[str, np.ndarray]:
    return {name: batch[name].detach().cpu().numpy() for name in input_names}


def _build_dynamic_axes(input_names: tuple[str, ...]) -> dict[str, dict[int, str]]:
    axes: dict[str, dict[int, str]] = {
        "types": {0: "M"},
        "raw": {0: "M"},
        "rel": {0: "M"},
        "dest": {0: "M"},
        "edges": {0: "Ne"},
        "tok_mask": {1: "T"},
        "act_mask": {1: "A"},
        "kid_mask": {0: "Nk"},
        "var_mask": {0: "Nv"},
        "logits": {1: "A"},
    }
    return {k: v for k, v in axes.items() if k in input_names or k == "logits"}


def _build_custom_translations() -> dict[Any, Any]:
    from onnxscript import opset18 as op

    def rshift_tensor(self, other):
        x64 = op.Cast(self, to=7)
        s64 = op.Cast(other, to=7)
        xu = op.Cast(x64, to=13)
        su = op.Cast(s64, to=13)
        pos = op.Cast(op.BitShift(xu, su, direction="RIGHT"), to=7)
        neg = op.Sub(
            op.Neg(op.Cast(op.BitShift(op.Cast(op.Sub(op.Neg(x64), op.Constant(value_int=1)), to=13), su, direction="RIGHT"), to=7)),
            op.Constant(value_int=1),
        )
        res = op.Where(op.Less(x64, op.Constant(value_int=0)), neg, pos)
        return op.CastLike(res, self)

    def remainder_scalar(self, other):
        x = op.Cast(self, to=7)
        y = op.Cast(other, to=7)
        m = op.Mod(x, y)
        zero = op.Constant(value_int=0)
        fix = op.And(op.Not(op.Equal(m, zero)), op.Not(op.Equal(op.Less(m, zero), op.Less(y, zero))))
        res = op.Where(fix, op.Add(m, y), m)
        return op.CastLike(res, self)

    return {
        torch.ops.aten.__rshift__.Tensor: rshift_tensor,
        torch.ops.aten.__rshift__.Scalar: rshift_tensor,
        torch.ops.aten.remainder.Scalar: remainder_scalar,
    }


def _rewrite_int16_where(onnx_path: Path) -> int:
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(str(onnx_path))
    model = onnx.shape_inference.infer_shapes(model)
    types = {
        v.name: v.type.tensor_type.elem_type
        for v in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output)
    }
    new_nodes = []
    patched = 0
    for n in model.graph.node:
        if n.op_type == "Where" and any(types.get(o) == TensorProto.INT16 for o in n.output):
            cond, x, y = n.input[0], n.input[1], n.input[2]
            out = n.output[0]
            cx = f"{n.name}_x_i32"
            cy = f"{n.name}_y_i32"
            cw = f"{n.name}_out_i32"
            new_nodes.append(helper.make_node("Cast", [x], [cx], name=f"{n.name}_cast_x", to=TensorProto.INT32))
            new_nodes.append(helper.make_node("Cast", [y], [cy], name=f"{n.name}_cast_y", to=TensorProto.INT32))
            new_nodes.append(helper.make_node("Where", [cond, cx, cy], [cw], name=n.name))
            new_nodes.append(helper.make_node("Cast", [cw], [out], name=f"{n.name}_cast_out", to=TensorProto.INT16))
            patched += 1
        else:
            new_nodes.append(n)
    if patched > 0:
        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
        onnx.save(model, str(onnx_path))
    return patched


def _build_dynamic_shapes(input_names: tuple[str, ...]) -> tuple[Any, ...]:
    dim_M = torch.export.Dim("M", min=2)
    dim_Ne = torch.export.Dim("Ne", min=0)
    dim_T = torch.export.Dim("T", min=2)
    dim_A = torch.export.Dim("A", min=1)
    dim_Nk = torch.export.Dim("Nk", min=0)
    dim_Nv = torch.export.Dim("Nv", min=0)
    spec: dict[str, Any] = {
        "types": {0: dim_M},
        "raw": {0: dim_M},
        "rel": {0: dim_M},
        "dest": {0: dim_M},
        "edges": {0: dim_Ne},
        "tok_mask": {1: dim_T},
        "act_mask": {1: dim_A},
        "kid_mask": {0: dim_Nk},
        "var_mask": {0: dim_Nv},
        "cond": None,
        "history": None,
        "ban_card_ids": None,
    }
    return tuple(spec[name] for name in input_names)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=ROOT / "host" / "vocab" / "vocab.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "host" / "vocab" / "catalog.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--verify-frames", type=Path, default=None)
    ap.add_argument("--max-verify", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(1)
    net, tok, ver, extra = load_policy_net(
        args.checkpoint,
        device="cpu",
        weights="ema",
        vocab_path=args.vocab,
        catalog_path=args.catalog,
    )
    net.eval()

    include_ban = net.ban_cond_proj is not None
    input_names = BASE_INPUT_NAMES + (("ban_card_ids",) if include_ban else ())
    output_names = ("logits", "value", "pwin_logit", "fight_win_logit")

    rng = np.random.default_rng(12345)
    sample_batches: list[dict[str, torch.Tensor]] = []
    if args.verify_frames is not None and args.verify_frames.exists():
        raw_frames = _load_frames_bin(args.verify_frames)[: args.max_verify]
        for payload in raw_frames:
            f = parse_frame(payload)
            s = tok.encode(f)
            sample_batches.append(tok.collate([s]))
    if not sample_batches:
        sample_batches = [
            _make_synthetic_batch(tok, 12, 0, 0, 0, 2, 1, [1, 0, 0, 0], include_ban, rng),
            _make_synthetic_batch(tok, 18, 12, 8, 7, 4, 1, [1, 0, 0, 0], include_ban, rng),
            _make_synthetic_batch(tok, 35, 30, 14, 12, 10, 2, [1, 2, 0, 0], include_ban, rng),
            _make_synthetic_batch(tok, 52, 48, 22, 19, 16, 4, [1, 2, 3, 4], include_ban, rng),
            _make_synthetic_batch(tok, 24, 16, 4, 3, 0, 2, [2, 5, 0, 0], include_ban, rng),
            _make_synthetic_batch(tok, 64, 60, 32, 24, 24, 4, [1, 3, 4, 5], include_ban, rng),
            _make_synthetic_batch(tok, 14, 1, 0, 0, 2, 1, [1, 0, 0, 0], include_ban, rng),
        ]

    orig_bag_sum = spire_model.embedding_bag_sum
    orig_f_bag = F.embedding_bag
    spire_model.embedding_bag_sum = _onnx_embedding_bag_sum

    def _patched_f_bag(input: torch.Tensor, weight: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return _onnx_bag_sum(input, weight)

    F.embedding_bag = _patched_f_bag
    wrapper = OnnxExportWrapper(net, include_ban=include_ban).eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    export_inputs = _batch_to_tuple(sample_batches[1 if len(sample_batches) > 1 else 0], input_names)
    try:
        with torch.no_grad():
            onnx_prog = torch.onnx.export(
                wrapper,
                export_inputs,
                str(args.out),
                input_names=list(input_names),
                output_names=list(output_names),
                dynamic_shapes=_build_dynamic_shapes(input_names),
                custom_translation_table=_build_custom_translations(),
                opset_version=args.opset,
                do_constant_folding=True,
                dynamo=True,
                external_data=False,
            )
            if onnx_prog is not None:
                onnx_prog.save(str(args.out), external_data=False)
    finally:
        spire_model.embedding_bag_sum = orig_bag_sum
        F.embedding_bag = orig_f_bag

    _rewrite_int16_where(args.out)

    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(args.out), sess_options=so, providers=["CPUExecutionProvider"])

    max_diffs = {k: 0.0 for k in output_names}
    argmax_matches = 0
    latencies_ms: list[float] = []

    for batch in sample_batches:
        with torch.no_grad():
            pt_out = wrapper(*_batch_to_tuple(batch, input_names))
        ort_in = _batch_to_numpy(batch, input_names)
        t0 = time.perf_counter()
        ort_out = sess.run(list(output_names), ort_in)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        for idx, name in enumerate(output_names):
            a = pt_out[idx].detach().cpu().numpy()
            b = ort_out[idx]
            finite = np.isfinite(a) | np.isfinite(b)
            if np.any(finite):
                diff = float(np.max(np.abs(a[finite] - b[finite]))) if np.all(np.isfinite(a[finite]) == np.isfinite(b[finite])) else float("inf")
                if diff > max_diffs[name]:
                    max_diffs[name] = diff

        if int(np.argmax(pt_out[0].detach().cpu().numpy()[0])) == int(np.argmax(ort_out[0][0])):
            argmax_matches += 1

    manifest = {
        "checkpoint": str(args.checkpoint.resolve()),
        "onnx_file": args.out.name,
        "version": int(ver),
        "opset": int(args.opset),
        "vocab_hash": int(extra["vocab_hash"]),
        "catalog_hash": int(extra["catalog_hash"]),
        "reset_flags": extra.get("actor_reset_flags"),
        "tokenizer": extra.get("tokenizer", {}),
        "model_config": extra.get("model_config", {}),
        "input_names": list(input_names),
        "output_names": list(output_names),
        "width": int(tok.width),
        "history_width": int(history_width(tok.width)),
        "verify": {
            "frames": len(sample_batches),
            "source": str(args.verify_frames) if (args.verify_frames and args.verify_frames.exists()) else "synthetic_variable_shapes",
            "max_abs_diff": max_diffs,
            "argmax_matches": argmax_matches,
            "p50_ms": float(np.percentile(latencies_ms, 50)),
            "p95_ms": float(np.percentile(latencies_ms, 95)),
        },
    }
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["verify"], indent=2))
    print(f"ONNX: {args.out} ({args.out.stat().st_size} bytes)")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
