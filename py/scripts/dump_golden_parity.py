from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HIP_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))

import numpy as np
import torch

from spire.cycle import state_key
from spire.evalpanel import load_policy_net
from spire.proto import parse_frame
from spire.schema import G, H, Kind, Table
from spire.tokenize import history_width


def _load_frames(path: Path) -> list[bytes]:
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


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")


def _select_frames(sources: list[tuple[str, Path]], max_cases: int) -> list[tuple[str, bytes]]:
    selected: list[tuple[str, bytes]] = []
    seen_buckets: dict[tuple[int, int, int, int], int] = {}
    per_source_cap = max(4, (max_cases + len(sources) - 1) // max(1, len(sources)))
    for label, path in sources:
        if not path.exists():
            continue
        frames = _load_frames(path)
        stride = max(1, len(frames) // 300)
        taken = 0
        for i in range(0, len(frames), stride):
            payload = frames[i]
            f = parse_frame(payload)
            if not (f.is_obs or f.is_terminal):
                continue
            g = f.gvals
            if g[G.N_SEATS] <= 0 or f.rows[Table.ACTIONS] <= 0:
                continue
            kind = int(g[G.KIND])
            sub = int(g[G.KIND_SUB])
            n_seats = int(g[G.N_SEATS])
            in_combat = int(g[G.IN_COMBAT])
            bucket = (n_seats, kind, sub, in_combat)
            if seen_buckets.get(bucket, 0) >= 1:
                continue
            seen_buckets[bucket] = 1
            selected.append((f"{label}_s{n_seats}_k{kind}_sub{sub}_c{in_combat}_{i}", payload))
            taken += 1
            if taken >= per_source_cap or len(selected) >= max_cases:
                break
        if len(selected) >= max_cases:
            break
    return selected


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=ROOT / "host" / "vocab" / "vocab.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "host" / "vocab" / "catalog.json")
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-cases", type=int, default=24)
    args = ap.parse_args()

    sources: list[tuple[str, Path]] = []
    for item in args.source:
        label, raw_path = item.split("=", 1)
        sources.append((label, Path(raw_path)))

    picked = _select_frames(sources, args.max_cases)
    if not picked:
        raise RuntimeError("No frames selected")

    torch.set_num_threads(1)
    net, tok, ver, extra = load_policy_net(
        args.checkpoint,
        device="cpu",
        weights="ema",
        vocab_path=args.vocab,
        catalog_path=args.catalog,
    )
    net.eval()

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("case_*"):
        old.unlink()

    cases_meta = []
    for idx, (tag, payload) in enumerate(picked):
        name = f"case_{idx:02d}"
        f = parse_frame(payload)
        s = tok.encode(f)
        batch = tok.collate([s])
        with torch.no_grad():
            out = net(batch)
        logits = out["logits"][0].detach().cpu().numpy().astype(np.float32)
        value = float(out["value"][0].detach().cpu().item())
        pwin_logit = float(out["pwin_logit"][0].detach().cpu().item())
        fight_win_logit = float(out["fight_win_logit"][0].detach().cpu().item()) if "fight_win_logit" in out else 0.0
        n_act = int(s.counts[3])
        argmax = int(np.argmax(logits[:n_act]))
        assert np.isfinite(logits[:n_act]).all(), f"non-finite logits in {name}"
        assert np.isfinite(value) and np.isfinite(pwin_logit) and np.isfinite(fight_win_logit), f"non-finite scalar in {name}"

        frame_file = args.out / f"{name}.frame.bin"
        frame_file.write_bytes(payload)

        expected = {
            "name": name,
            "tag": tag,
            "kind": int(f.gvals[G.KIND]),
            "kind_name": Kind(int(f.gvals[G.KIND])).name,
            "kind_sub": int(f.gvals[G.KIND_SUB]),
            "n_seats": int(f.gvals[G.N_SEATS]),
            "in_combat": int(f.gvals[G.IN_COMBAT]),
            "n_tables": int(f.words[H.N_TABLES]),
            "width": int(tok.width),
            "history_width": int(history_width(tok.width)),
            "counts": [int(x) for x in s.counts],
            "m": int(batch["types"].shape[0]),
            "ne": int(batch["edges"].shape[0]),
            "t": int(batch["tok_mask"].shape[1]),
            "a": int(batch["act_mask"].shape[1]),
            "nk": int(batch["kid_mask"].shape[0]),
            "nv": int(batch["var_mask"].shape[0]),
            "state_key_hex": state_key(s).hex(),
            "argmax": argmax,
            "value": value,
            "pwin_logit": pwin_logit,
            "fight_win_logit": fight_win_logit,
            "types_i64_b64": _b64(batch["types"].numpy().astype(np.int64)),
            "raw_i16_b64": _b64(batch["raw"].numpy().astype(np.int16)),
            "rel_i64_b64": _b64(batch["rel"].numpy().astype(np.int64)),
            "dest_i64_b64": _b64(batch["dest"].numpy().astype(np.int64)),
            "edges_i64_b64": _b64(batch["edges"].numpy().astype(np.int64)),
            "tok_mask_u8_b64": _b64(batch["tok_mask"].numpy().astype(np.uint8)),
            "act_mask_u8_b64": _b64(batch["act_mask"].numpy().astype(np.uint8)),
            "kid_mask_u8_b64": _b64(batch["kid_mask"].numpy().astype(np.uint8)),
            "var_mask_u8_b64": _b64(batch["var_mask"].numpy().astype(np.uint8)),
            "cond_i64_b64": _b64(batch["cond"].numpy().astype(np.int64)),
            "history_i16_b64": _b64(batch["history"].numpy().astype(np.int16)),
            "logits_f32_b64": _b64(logits),
        }
        if "ban_card_ids" in batch:
            expected["ban_card_ids_i16_b64"] = _b64(batch["ban_card_ids"].numpy().astype(np.int16))
        (args.out / f"{name}.expected.json").write_text(json.dumps(expected), encoding="utf-8")
        cases_meta.append(
            {
                "name": name,
                "tag": tag,
                "kind": expected["kind_name"],
                "n_seats": expected["n_seats"],
                "in_combat": expected["in_combat"],
                "n_tables": expected["n_tables"],
                "counts": expected["counts"],
            }
        )

    index = {
        "checkpoint": str(args.checkpoint),
        "version": int(ver),
        "vocab_hash": int(extra["vocab_hash"]),
        "catalog_hash": int(extra["catalog_hash"]),
        "reset_flags": extra.get("actor_reset_flags"),
        "width": int(tok.width),
        "history_width": int(history_width(tok.width)),
        "tokenizer": extra.get("tokenizer", {}),
        "has_ban_card_ids": bool(getattr(net, "ban_cond_proj", None) is not None),
        "cases": cases_meta,
    }
    (args.out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(json.dumps({"count": len(cases_meta), "out": str(args.out)}, indent=2))
    for c in cases_meta:
        print(f"  {c['name']}: {c['kind']} seats={c['n_seats']} combat={c['in_combat']} ntab={c['n_tables']} counts={c['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
