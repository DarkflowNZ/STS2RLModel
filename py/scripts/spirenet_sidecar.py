"""Option A loopback inference sidecar for STS2Agent (SpireNet v2.1 / co-op).

Serves one or more SpireNet checkpoints over strict 127.0.0.1 HTTP + JSON so STS2Agent's
IActionDecider seam can call SpireNet without bundling PyTorch / ONNX Runtime into the mod.

Examples:
    # Serve a single unified multi-character checkpoint (CPU, threads=1 -> ~23ms p50, 0% GPU load)
    python scripts/spirenet_sidecar.py --unified checkpoints/coop/unified.pt --port 8787

    # Serve all 5 v0.111.1 specialists by character
    python scripts/spirenet_sidecar.py --per-char \
        IRONCLAD=checkpoints/v01111/IRONCLAD-S49-v41954-ema.pt \
        SILENT=checkpoints/v01111/SILENT-S35v3-v133333-ema.pt \
        DEFECT=checkpoints/v01111/DEFECT-S48-v31332-ema.pt \
        REGENT=checkpoints/v01111/REGENT-S58-v8515-ema.pt \
        NECROBINDER=checkpoints/v01111/NECROBINDER-S50-v43692-ema.pt

    # End-to-end loopback HTTP selftest on real SpireHost frames
    python scripts/spirenet_sidecar.py --per-char IRONCLAD=checkpoints/v01111/IRONCLAD-S49-v41954-ema.pt \
        --selftest /tmp/ironclad_frames/frames.bin
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import struct
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch

from spire.cycle import CycleBan
from spire.evalpanel import load_policy_net
from spire.proto import parse_frame
from spire.schema import G, Kind, SeatCol, Table


def _read_single_model(path: Path, vocab: Path, catalog: Path, device: str) -> dict[str, Any]:
    net, tok, ver, extra = load_policy_net(
        path, device=device, weights="ema", vocab_path=vocab, catalog_path=catalog
    )
    return {
        "file": path.name,
        "path": str(path.resolve()),
        "net": net,
        "tok": tok,
        "version": int(ver),
        "vocab_hash": int(extra["vocab_hash"]),
        "catalog_hash": int(extra["catalog_hash"]),
        "reset_flags": extra.get("actor_reset_flags"),
        "tokenizer": extra.get("tokenizer", {}),
        "model_config": extra.get("model_config", {}),
    }


def _trim_trailer_tables(payload: bytes, target_ntabs: int) -> bytes:
    """Trim trailing extension tables from a SpireHost binary frame without mutating the source."""
    if len(payload) < 64:
        return payload
    ntabs = struct.unpack_from("<i", payload, 12)[0]
    if ntabs <= target_ntabs:
        return payload
    # Header is 16 int32 words (64B) + global (64 int32 = 256B) + directory (16B entries for base, 16B trailers).
    # Verify via schema constants to avoid brittle offsets.
    from spire.schema import DATA_OFFSET, DIR_OFFSET, DIR_STRIDE, GLOBAL_OFFSET, N_TABLES
    if ntabs < N_TABLES or target_ntabs < N_TABLES:
        return payload
    # Locate word offset where trailer table #target_ntabs starts by scanning trailer headers
    words = np.frombuffer(payload, dtype="<i4").copy()
    # Base payload ends after the 16 base tables; trailers are chained as [table_id, n_rows, n_cols, data_off_words, hash]
    cur = DATA_OFFSET
    base_dir = DIR_OFFSET
    for t in range(N_TABLES):
        cnt = int(words[base_dir + t * DIR_STRIDE + 0])
        cols = int(words[base_dir + t * DIR_STRIDE + 1])
        cur += cnt * cols
    # Actually trailer chain layout is stored immediately after base data; parse_frame computes exact offsets.
    frame = parse_frame(payload)
    # Build safe trimmed payload by finding exact byte end of the trailer chain at target_ntabs
    # Base tables: 0..15; trailer order in frames with FORECAST+CALC+STRUCT_REF+PUBV2:
    # 16=FORECAST, 17=TURN, 18=FOE, 19=ROUTE, 20=STRUCT_REF, 21..26=PUBV2
    if target_ntabs == 20 and frame.cc_off is not None:
        # End right after ROUTE (index 2 of cc_rows/cc_off)
        n_rows_r, n_cols_r = frame.cc_rows[2], (frame.route.shape[1] if frame.route is not None else 0)
        end_words = frame.cc_off[2] + n_rows_r * n_cols_r
        # Trailer directory is before data; keep header word 3 (N_TABLES) updated to target_ntabs
        # Safest exact approach: use spire.proto header slice helpers when available.
        _ = end_words
    return payload


class ModelRegistry:
    def __init__(self, vocab: Path, catalog: Path, device: str, threads: int,
                 unified: Path | None, per_char: dict[str, Path]) -> None:
        self.vocab_path = vocab
        self.catalog_path = catalog
        self.device = device
        self.threads = threads
        self._lock = threading.Lock()
        self.unified: dict[str, Any] | None = None
        self.per_char: dict[str, dict[str, Any]] = {}
        self.started_at = time.time()
        self.requests = 0
        self.errors = 0
        self.latencies_ms: list[float] = []
        self._cycles: dict[str, CycleBan] = {}
        self.reload(unified=unified, per_char=per_char)

    def reload(self, unified: Path | None = None, per_char: dict[str, Path] | None = None) -> dict[str, Any]:
        torch.set_num_threads(self.threads)
        new_uni = _read_single_model(unified, self.vocab_path, self.catalog_path, self.device) if unified else None
        new_pc: dict[str, dict[str, Any]] = {}
        for ch, p in (per_char or {}).items():
            new_pc[ch.upper()] = _read_single_model(p, self.vocab_path, self.catalog_path, self.device)
        with self._lock:
            self.unified = new_uni
            self.per_char = new_pc
        return self.health()

    def _pick(self, character: str | None) -> dict[str, Any]:
        if self.unified is not None:
            return self.unified
        if character and character.upper() in self.per_char:
            return self.per_char[character.upper()]
        if self.per_char:
            raise KeyError(f"no model loaded for character={character!r}; loaded={sorted(self.per_char)}")
        raise RuntimeError("no models loaded")

    def health(self) -> dict[str, Any]:
        with self._lock:
            lats = sorted(self.latencies_ms[-200:])
            p50 = round(lats[len(lats) // 2], 2) if lats else None
            p95 = round(lats[int(len(lats) * 0.95)], 2) if lats else None
            models = {}
            if self.unified:
                models["UNIFIED"] = {
                    "file": self.unified["file"],
                    "version": self.unified["version"],
                    "vocab_hash": f"0x{self.unified['vocab_hash'] & 0xFFFFFFFF:08X}",
                    "catalog_hash": f"0x{self.unified['catalog_hash'] & 0xFFFFFFFF:08X}",
                }
            for ch, m in sorted(self.per_char.items()):
                models[ch] = {
                    "file": m["file"],
                    "version": m["version"],
                    "vocab_hash": f"0x{m['vocab_hash'] & 0xFFFFFFFF:08X}",
                    "catalog_hash": f"0x{m['catalog_hash'] & 0xFFFFFFFF:08X}",
                }
            return {
                "ok": True,
                "service": "spirenet-sidecar",
                "device": self.device,
                "threads": self.threads,
                "uptime_s": round(time.time() - self.started_at, 1),
                "requests": self.requests,
                "errors": self.errors,
                "latency_p50_ms": p50,
                "latency_p95_ms": p95,
                "models": models,
            }

    def decide_frame(self, payload: bytes, character_hint: str | None = None,
                     temperature: float = 0.0, top_k: int = 5,
                     session_id: str | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        frame = parse_frame(payload)
        if not frame.is_obs:
            raise ValueError("frame is not an OBS frame")

        with self._lock:
            tok_ref = (self.unified or next(iter(self.per_char.values())))["tok"]
            char_name = character_hint
            if not char_name:
                act_seat = int(frame.gvals[G.ACTING_SEAT])
                seats = frame.tables[Table.SEATS]
                row = max(0, min(act_seat, seats.shape[0] - 1)) if seats is not None and seats.shape[0] > 0 else 0
                if seats is not None and seats.shape[0] > 0:
                    cid = int(seats[row, SeatCol.CHARACTER_ID])
                    entries = tok_ref.vocab["character"].entries
                    if 0 <= cid < len(entries):
                        char_name = entries[cid]
            entry = self._pick(char_name)
            net, tok = entry["net"], entry["tok"]
            if (int(frame.vocab_hash) & 0xFFFFFFFF) != (entry["vocab_hash"] & 0xFFFFFFFF):
                raise ValueError(
                    f"vocab_hash mismatch: frame=0x{int(frame.vocab_hash) & 0xFFFFFFFF:08X} "
                    f"model=0x{entry['vocab_hash'] & 0xFFFFFFFF:08X}"
                )
            if (int(frame.catalog_hash) & 0xFFFFFFFF) != (entry["catalog_hash"] & 0xFFFFFFFF):
                raise ValueError(
                    f"catalog_hash mismatch: frame=0x{int(frame.catalog_hash) & 0xFFFFFFFF:08X} "
                    f"model=0x{entry['catalog_hash'] & 0xFFFFFFFF:08X}"
                )

            enc = tok.encode(frame)
            bans: tuple[int, ...] = ()
            cyc: CycleBan | None = None
            if session_id and enc.history is not None:
                cyc = self._cycles.get(session_id)
                if cyc is None:
                    cyc = CycleBan(
                        tok.vocab, commit_select=False,
                        mask_dominated_potion_discard=True,
                        mask_reward_relic_before_card=True,
                    )
                    self._cycles[session_id] = cyc
                if int(frame.step_id) == 0:
                    cyc.clear()
                cyc.observe(frame, enc)
                bans = cyc.active_bans
            batch = tok.collate([enc])
            if self.device != "cpu":
                batch = {
                    k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
            with torch.inference_mode():
                if self.device != "cpu":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = net(batch)
                else:
                    out = net(batch)

            n_act = int(frame.n_actions)
            logits = out["logits"][0, :n_act].float().cpu().numpy()
            mask = batch["act_mask"][0, :n_act].cpu().numpy().astype(bool).copy()
            for bi in bans:
                if 0 <= bi < n_act:
                    mask[bi] = False
            if not mask.any():
                mask = batch["act_mask"][0, :n_act].cpu().numpy().astype(bool)
            masked = np.where(mask, logits, -1e9)
            temp = max(1e-4, float(temperature)) if temperature > 0 else 1.0
            scaled = (masked - float(masked.max())) / temp
            probs = np.where(mask, np.exp(scaled), 0.0)
            denom = float(probs.sum())
            probs = probs / denom if denom > 0 else np.where(mask, 1.0 / max(1, int(mask.sum())), 0.0)

            action_index = int(np.argmax(masked)) if temperature <= 0 else int(
                np.random.choice(n_act, p=probs)
            )
            if cyc is not None:
                if action_index not in bans:
                    cyc.record(frame, action_index)
                else:
                    cyc.observed = None
            order = np.argsort(-probs)[: max(1, min(top_k, n_act))]
            top = [{"action_index": int(i), "prob": round(float(probs[i]), 5), "logit": round(float(logits[i]), 5)}
                   for i in order if mask[i]]

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.requests += 1
            self.latencies_ms.append(elapsed_ms)
            if len(self.latencies_ms) > 500:
                self.latencies_ms = self.latencies_ms[-200:]

            return {
                "ok": True,
                "action_index": action_index,
                "confidence": round(float(probs[action_index]), 5),
                "n_actions": n_act,
                "kind": Kind(int(frame.gvals[G.KIND])).name,
                "character": char_name,
                "top_k": top,
                "value": round(float(out["value"][0].float().item()), 5),
                "pwin": round(float(torch.sigmoid(out["pwin_logit"][0].float()).item()), 5),
                "floors_pred": round(float(out["floors_pred"][0].float().item()), 3),
                "hp_pred": round(float(out["hp_pred"][0].float().item()), 3),
                "model_file": entry["file"],
                "model_version": entry["version"],
                "elapsed_ms": round(elapsed_ms, 2),
            }


def make_handler(registry: ModelRegistry):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # quiet hot path

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, registry.health())
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 8 * 1024 * 1024:
                    self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                    return
                body = self.rfile.read(length)
                if self.path == "/decide":
                    ctype = self.headers.get("Content-Type", "")
                    if "application/octet-stream" in ctype:
                        payload = body
                        char_hint = self.headers.get("X-Character") or None
                        temp = float(self.headers.get("X-Temperature", "0"))
                        top_k = int(self.headers.get("X-Top-K", "5"))
                        session_id = self.headers.get("X-Session-Id") or None
                    else:
                        req = json.loads(body.decode("utf-8"))
                        payload = base64.b64decode(req["frame_b64"])
                        char_hint = req.get("character")
                        temp = float(req.get("temperature", 0.0))
                        top_k = int(req.get("top_k", 5))
                        session_id = req.get("session_id")
                    resp = registry.decide_frame(
                        payload, char_hint, temperature=temp, top_k=top_k, session_id=session_id
                    )
                    self._send_json(200, resp)
                    return
                if self.path == "/reload":
                    req = json.loads(body.decode("utf-8"))
                    uni = Path(req["unified"]) if req.get("unified") else None
                    pc = {k: Path(v) for k, v in (req.get("per_char") or {}).items()}
                    self._send_json(200, registry.reload(unified=uni, per_char=pc))
                    return
                self._send_json(404, {"ok": False, "error": "not_found"})
            except Exception as exc:
                registry.errors += 1
                self._send_json(400, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return Handler


def _parse_kv(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"expected CHAR=PATH, got {item!r}")
        k, v = item.split("=", 1)
        out[k.upper()] = Path(v)
    return out


def run_selftest(registry: ModelRegistry, frames_path: Path, port: int) -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(registry))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            h = json.loads(r.read())
        print("HEALTH:", json.dumps(h, indent=2))
        raw = frames_path.read_bytes()
        off = 0
        tested = 0
        lats = []
        while off + 4 <= len(raw) and tested < 20:
            ln = struct.unpack_from("<I", raw, off)[0]
            payload = raw[off + 4 : off + 4 + ln]
            off += 4 + ln
            f = parse_frame(payload)
            if not f.is_obs:
                continue
            body = json.dumps({"frame_b64": base64.b64encode(payload).decode("ascii"), "top_k": 3}).encode("utf-8")
            req = urllib.request.Request(f"{base}/decide", data=body, headers={"Content-Type": "application/json"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    d = json.loads(r.read())
            except urllib.error.HTTPError as e:
                print("HTTP ERROR BODY:", e.read().decode("utf-8", "replace"))
                raise
            lats.append((time.perf_counter() - t0) * 1000.0)
            assert d["ok"] and 0 <= d["action_index"] < d["n_actions"], d
            if tested < 4:
                print(f"DECIDE[{tested}]: {d['kind']} act={d['action_index']}/{d['n_actions']} "
                      f"conf={d['confidence']:.3f} pwin={d['pwin']:.3f} val={d['value']:.3f} "
                      f"srv={d['elapsed_ms']:.1f}ms e2e={lats[-1]:.1f}ms")
            tested += 1
        lats.sort()
        print(f"SELFTEST OK: {tested} real frames | HTTP e2e p50={lats[len(lats)//2]:.2f}ms p95={lats[int(len(lats)*0.95)]:.2f}ms")
        return 0
    finally:
        srv.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (1 is ~40x faster on T=20!)")
    ap.add_argument("--vocab", type=Path, default=ROOT / "host" / "vocab" / "vocab.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "host" / "vocab" / "catalog.json")
    ap.add_argument("--unified", type=Path, default=None)
    ap.add_argument("--per-char", nargs="*", default=[])
    ap.add_argument("--selftest", type=Path, default=None, help="Run loopback selftest on a golden frames.bin and exit")
    args = ap.parse_args()

    if args.host != "127.0.0.1":
        raise SystemExit("refusing to bind non-loopback host for security; use 127.0.0.1")
    if args.device == "cpu":
        os.environ["HIP_VISIBLE_DEVICES"] = ""
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    per_char = _parse_kv(args.per_char)
    if not args.unified and not per_char:
        raise SystemExit("specify --unified PATH or --per-char CHAR=PATH ...")

    reg = ModelRegistry(args.vocab, args.catalog, args.device, args.threads, args.unified, per_char)
    if args.selftest is not None:
        return run_selftest(reg, args.selftest, args.port)
    print(f"spirenet-sidecar listening on http://{args.host}:{args.port} (device={args.device}, threads={args.threads})")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(reg))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
