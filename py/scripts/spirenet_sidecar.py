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
from collections import OrderedDict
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
from spire.proto import Frame, _H_FRAME_BYTES, fnv1a32, parse_frame
from spire.schema import (
    CALC_N_COLS,
    DIR_OFFSET,
    DIR_STRIDE,
    G,
    H,
    Kind,
    N_COLS,
    STRUCT_REF_N_COLS,
    CardCol,
    RelicCol,
    RelicFlag,
    ResetFlag,
    SeatCol,
    Table,
    Zone,
)

MAX_CYCLE_SESSIONS = 64


def _target_ntabs_for_tok_cfg(tok_cfg: Any) -> int:
    if getattr(tok_cfg, "public_inputs_v2", False):
        return 27
    if getattr(tok_cfg, "structured_obs", False):
        return 21
    if getattr(tok_cfg, "calc", False):
        return 20
    if getattr(tok_cfg, "forecast", False):
        return 17
    return 16


def _read_single_model(path: Path, vocab: Path, catalog: Path, device: str) -> dict[str, Any]:
    net, tok, ver, extra = load_policy_net(
        path, device=device, weights="ema", vocab_path=vocab, catalog_path=catalog
    )
    target_ntabs = _target_ntabs_for_tok_cfg(tok.config)
    return {
        "file": path.name,
        "path": str(path.resolve()),
        "net": net,
        "tok": tok,
        "version": int(ver),
        "vocab_hash": int(extra["vocab_hash"]),
        "catalog_hash": int(extra["catalog_hash"]),
        "reset_flags": extra.get("actor_reset_flags"),
        "target_ntabs": target_ntabs,
        "tokenizer": extra.get("tokenizer", {}),
        "model_config": extra.get("model_config", {}),
    }


def _trim_trailer_tables(payload: bytes, target_ntabs: int, parsed: Frame | None = None) -> bytes:
    """Losslessly trim trailing extension tables from a SpireHost binary frame without mutating the source.

    target_ntabs == 20 -> base(16) + FORECAST(1) + CALC(3)  [Silent v2.1, reset_flags=795]
    target_ntabs == 21 -> above + STRUCT_REF(1)             [Defect v2.1, reset_flags=6939]
    target_ntabs >= 27 -> keep untouched                    [Ironclad/Regent/Necro/Co-op v2.1, 15131]
    """
    if len(payload) < 64:
        return payload
    hdr_off = int(H.N_TABLES) * 4
    cur_ntabs = struct.unpack_from("<i", payload, hdr_off)[0]
    if cur_ntabs <= target_ntabs:
        return payload
    f = parsed if parsed is not None else parse_frame(payload)
    if target_ntabs == 20:
        if f.cc_off is None or f.cc_rows is None:
            raise ValueError("cannot trim to 20 tables: frame lacks CALC trailers")
        end_words = f.cc_off[2] + f.cc_rows[2] * CALC_N_COLS[2]
    elif target_ntabs == 21:
        if f.sr_rows < 0 or f.sr_off < 0:
            raise ValueError("cannot trim to 21 tables: frame lacks STRUCT_REF trailer")
        end_words = f.sr_off + f.sr_rows * STRUCT_REF_N_COLS
    else:
        return payload
    buf = bytearray(payload[: end_words * 4])
    struct.pack_into("<i", buf, hdr_off, target_ntabs)
    struct.pack_into("<I", buf, int(_H_FRAME_BYTES) * 4, len(buf))
    return bytes(buf)


def _prepare_frame_for_model(payload: bytes, frame: Frame, entry: dict[str, Any]) -> tuple[bytes, Frame]:
    """Trim unsupported trailer tables and clear base-table flag fields not enabled by the model."""
    tok_cfg = entry["tok"].config
    target_ntabs = int(entry.get("target_ntabs", 27))
    trimmed = _trim_trailer_tables(payload, target_ntabs, frame)
    need_clear_draw_pos = not bool(getattr(tok_cfg, "known_draw_positions", False))
    need_clear_trig_arm = not bool(getattr(tok_cfg, "public_inputs_v2", False))
    if trimmed is payload and not need_clear_draw_pos and not need_clear_trig_arm:
        return payload, frame

    f = parse_frame(trimmed) if trimmed is not payload else frame
    buf: bytearray | None = None

    if need_clear_draw_pos:
        cards_t = int(Table.CARDS)
        n_cards = f.rows[cards_t]
        if n_cards > 0:
            off_w = f.offsets[cards_t]
            stride = N_COLS[cards_t]
            z_col, p_col = int(CardCol.ZONE), int(CardCol.POS)
            draw_z = int(Zone.DRAW)
            mutated = False
            for r in range(n_cards):
                row_byte = (off_w + r * stride) * 4
                src_buf = trimmed if buf is None else buf
                if struct.unpack_from("<i", src_buf, row_byte + z_col * 4)[0] == draw_z:
                    if struct.unpack_from("<i", src_buf, row_byte + p_col * 4)[0] >= 0:
                        if buf is None:
                            buf = bytearray(trimmed)
                        struct.pack_into("<i", buf, row_byte + p_col * 4, -1)
                        mutated = True
            if mutated and buf is not None:
                t_start = off_w * 4
                t_end = t_start + n_cards * stride * 4
                h = fnv1a32(memoryview(buf)[t_start:t_end])
                struct.pack_into("<I", buf, DIR_OFFSET + (cards_t * DIR_STRIDE + 4) * 4, h)

    if need_clear_trig_arm:
        relics_t = int(Table.RELICS)
        n_relics = f.rows[relics_t]
        if n_relics > 0:
            off_w = f.offsets[relics_t]
            stride = N_COLS[relics_t]
            fl_col = int(RelicCol.FLAGS)
            arm_bit = int(RelicFlag.TRIGGER_ARMED)
            mutated = False
            for r in range(n_relics):
                fl_byte = (off_w + r * stride + fl_col) * 4
                src_buf = trimmed if buf is None else buf
                fl_val = struct.unpack_from("<i", src_buf, fl_byte)[0]
                if fl_val & arm_bit:
                    if buf is None:
                        buf = bytearray(trimmed)
                    struct.pack_into("<i", buf, fl_byte, fl_val & ~arm_bit)
                    mutated = True
            if mutated and buf is not None:
                t_start = off_w * 4
                t_end = t_start + n_relics * stride * 4
                h = fnv1a32(memoryview(buf)[t_start:t_end])
                struct.pack_into("<I", buf, DIR_OFFSET + (relics_t * DIR_STRIDE + 4) * 4, h)

    if buf is not None:
        out_bytes = bytes(buf)
        return out_bytes, parse_frame(out_bytes)
    return trimmed, f


class ModelRegistry:
    def __init__(self, vocab: Path, catalog: Path, device: str, threads: int,
                 unified: Path | None, per_char: dict[str, Path]) -> None:
        self.vocab_path = vocab
        self.catalog_path = catalog
        self.device = device
        self.threads = threads
        self._lock = threading.Lock()
        self._unified_path: Path | None = unified
        self._per_char_paths: dict[str, Path] = {k.upper(): v for k, v in per_char.items()}
        self._file_sigs: dict[str, tuple[int, int]] = {}
        self.unified: dict[str, Any] | None = None
        self.per_char: dict[str, dict[str, Any]] = {}
        self.started_at = time.time()
        self.watch_interval_s = 0.0
        self.last_reload_at: float | None = None
        self.last_reload_error: str | None = None
        self._watch_stop = threading.Event()
        self._watch_thread: threading.Thread | None = None
        self.requests = 0
        self.errors = 0
        self.latencies_ms: list[float] = []
        self._cycles: OrderedDict[str, tuple[str, CycleBan]] = OrderedDict()
        self.reload(unified=unified, per_char=per_char)

    @staticmethod
    def _file_sig(path: Path) -> tuple[int, int] | None:
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _snapshot_sigs(self, unified: Path | None, per_char: dict[str, Path]) -> dict[str, tuple[int, int]]:
        sigs: dict[str, tuple[int, int]] = {}
        if unified is not None:
            sig = self._file_sig(unified)
            if sig is not None:
                sigs[f"UNIFIED:{unified}"] = sig
        for ch, p in sorted(per_char.items()):
            sig = self._file_sig(p)
            if sig is not None:
                sigs[f"{ch.upper()}:{p}"] = sig
        return sigs

    def reload(self, unified: Path | None = None, per_char: dict[str, Path] | None = None,
               *, use_existing: bool = False) -> dict[str, Any]:
        torch.set_num_threads(self.threads)
        if use_existing:
            with self._lock:
                target_uni = self._unified_path
                target_pc = dict(self._per_char_paths)
        else:
            target_uni = unified
            target_pc = {k.upper(): v for k, v in (per_char or {}).items()}
        new_uni = _read_single_model(target_uni, self.vocab_path, self.catalog_path, self.device) if target_uni else None
        new_pc: dict[str, dict[str, Any]] = {}
        for ch, p in target_pc.items():
            new_pc[ch.upper()] = _read_single_model(p, self.vocab_path, self.catalog_path, self.device)
        new_sigs = self._snapshot_sigs(target_uni, target_pc)
        with self._lock:
            self._unified_path = target_uni
            self._per_char_paths = target_pc
            self._file_sigs = new_sigs
            self.unified = new_uni
            self.per_char = new_pc
            self.last_reload_at = round(time.time(), 3)
            self.last_reload_error = None
            self._cycles.clear()
        return self.health()

    def _watch_loop(self, interval_s: float) -> None:
        while not self._watch_stop.wait(interval_s):
            with self._lock:
                target_uni = self._unified_path
                target_pc = dict(self._per_char_paths)
                prev_sigs = dict(self._file_sigs)
            cur_sigs = self._snapshot_sigs(target_uni, target_pc)
            if not cur_sigs or cur_sigs == prev_sigs:
                continue
            time.sleep(0.5)
            stable_sigs = self._snapshot_sigs(target_uni, target_pc)
            if stable_sigs != cur_sigs:
                continue
            try:
                self.reload(unified=target_uni, per_char=target_pc)
            except Exception as exc:
                with self._lock:
                    self.last_reload_error = f"{type(exc).__name__}: {exc}"

    def start_watcher(self, interval_s: float) -> None:
        self.stop_watcher()
        if interval_s <= 0:
            self.watch_interval_s = 0.0
            return
        self.watch_interval_s = float(interval_s)
        self._watch_stop.clear()
        self._watch_thread = threading.Thread(
            target=self._watch_loop, args=(self.watch_interval_s,), daemon=True, name="spirenet-watcher"
        )
        self._watch_thread.start()

    def stop_watcher(self) -> None:
        self._watch_stop.set()
        t = self._watch_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._watch_thread = None

    def _pick(self, character: str | None, n_seats: int = 1) -> tuple[dict[str, Any], str]:
        ch_key = character.upper() if character else None
        if self.unified is not None and self.per_char:
            if n_seats <= 1 and ch_key and ch_key in self.per_char:
                return self.per_char[ch_key], "solo_specialist"
            return self.unified, "unified"
        if self.unified is not None:
            return self.unified, "unified"
        if ch_key and ch_key in self.per_char:
            return self.per_char[ch_key], "solo_specialist"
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
                mcfg = self.unified.get("model_config") or {}
                models["UNIFIED"] = {
                    "file": self.unified["file"],
                    "version": self.unified["version"],
                    "vocab_hash": f"0x{self.unified['vocab_hash'] & 0xFFFFFFFF:08X}",
                    "catalog_hash": f"0x{self.unified['catalog_hash'] & 0xFFFFFFFF:08X}",
                    "char_experts": int(mcfg.get("char_experts") or 0),
                    "has_fight_win_head": bool(mcfg.get("fight_win_head", False)),
                }
            for ch, m in sorted(self.per_char.items()):
                mcfg = m.get("model_config") or {}
                models[ch] = {
                    "file": m["file"],
                    "version": m["version"],
                    "vocab_hash": f"0x{m['vocab_hash'] & 0xFFFFFFFF:08X}",
                    "catalog_hash": f"0x{m['catalog_hash'] & 0xFFFFFFFF:08X}",
                    "char_experts": int(mcfg.get("char_experts") or 0),
                    "has_fight_win_head": bool(mcfg.get("fight_win_head", False)),
                }
            primary_model_file = (
                self.unified["file"]
                if self.unified
                else ", ".join(m["file"] for _, m in sorted(self.per_char.items()))
            )
            routing_mode = (
                "hybrid" if (self.unified is not None and self.per_char)
                else "unified" if self.unified is not None
                else "per_char"
            )
            return {
                "ok": True,
                "status": "ok",
                "service": "spirenet-sidecar",
                "routing_mode": routing_mode,
                "model_file": primary_model_file,
                "device": self.device,
                "threads": self.threads,
                "uptime_s": round(time.time() - self.started_at, 1),
                "watch_interval_s": self.watch_interval_s,
                "last_reload_at": self.last_reload_at,
                "last_reload_error": self.last_reload_error,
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
            seats = frame.tables[Table.SEATS]
            n_seats = int(seats.shape[0]) if seats is not None and seats.shape[0] > 0 else 1
            char_name = character_hint
            if not char_name:
                act_seat = int(frame.gvals[G.ACTING_SEAT])
                row = max(0, min(act_seat, seats.shape[0] - 1)) if seats is not None and seats.shape[0] > 0 else 0
                if seats is not None and seats.shape[0] > 0:
                    cid = int(seats[row, SeatCol.CHARACTER_ID])
                    entries = tok_ref.vocab["character"].entries
                    if 0 <= cid < len(entries):
                        char_name = entries[cid]
            entry, route = self._pick(char_name, n_seats)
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

            _, frame = _prepare_frame_for_model(payload, frame, entry)
            enc = tok.encode(frame)
            bans: tuple[int, ...] = ()
            cyc: CycleBan | None = None
            if session_id and enc.history is not None:
                model_key = entry["file"]
                cached = self._cycles.get(session_id)
                if cached is None or cached[0] != model_key:
                    cyc = CycleBan(
                        tok.vocab,
                        commit_select=tok.config.commit_select,
                        mask_dominated_potion_discard=tok.config.mask_dominated_potion_discard,
                        mask_reward_relic_before_card=tok.config.mask_reward_relic_before_card,
                    )
                    self._cycles[session_id] = (model_key, cyc)
                else:
                    cyc = cached[1]
                self._cycles.move_to_end(session_id)
                while len(self._cycles) > MAX_CYCLE_SESSIONS:
                    self._cycles.popitem(last=False)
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

            resp = {
                "ok": True,
                "action_index": action_index,
                "confidence": round(float(probs[action_index]), 5),
                "n_actions": n_act,
                "kind": Kind(int(frame.gvals[G.KIND])).name,
                "character": char_name,
                "n_seats": n_seats,
                "route": route,
                "top_k": top,
                "value": round(float(out["value"][0].float().item()), 5),
                "pwin": round(float(torch.sigmoid(out["pwin_logit"][0].float()).item()), 5),
                "floors_pred": round(float(out["floors_pred"][0].float().item()), 3),
                "hp_pred": round(float(out["hp_pred"][0].float().item()), 3),
                "model_file": entry["file"],
                "model_version": entry["version"],
                "elapsed_ms": round(elapsed_ms, 2),
            }
            if "fight_win_logit" in out:
                resp["fight_win_prob"] = round(float(torch.sigmoid(out["fight_win_logit"][0].float()).item()), 5)
            return resp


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
                if self.path == "/reload":
                    if length < 0 or length > 8 * 1024 * 1024:
                        self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                        return
                    body = self.rfile.read(length) if length > 0 else b""
                    req = json.loads(body.decode("utf-8")) if body.strip() else {}
                    if not req or ("unified" not in req and "per_char" not in req):
                        self._send_json(200, registry.reload(use_existing=True))
                        return
                    uni = Path(req["unified"]) if req.get("unified") else None
                    pc = {k: Path(v) for k, v in (req.get("per_char") or {}).items()}
                    self._send_json(200, registry.reload(unified=uni, per_char=pc))
                    return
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
    ap.add_argument("--watch-interval", type=float, default=0.0)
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
    if args.watch_interval > 0:
        reg.start_watcher(args.watch_interval)
    print(f"spirenet-sidecar listening on http://{args.host}:{args.port} (device={args.device}, threads={args.threads})")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(reg))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        reg.stop_watcher()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
