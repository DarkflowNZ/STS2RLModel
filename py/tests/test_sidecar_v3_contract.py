"""End-to-end contract test between spirenet_sidecar.py (v3 MoE8) and STS2Agent SpireNetSidecarDecider."""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "scripts"))

import spirenet_sidecar as sidecar
from distill_multichar import DOTNET, HOST_DLL
from spire.host import HostConfig, HostProcess
from spire.vocab import Vocab

SEED_CKPT = ROOT / "checkpoints" / "coop" / "coop_multichar_v3_moe8_seed.pt"
VOCAB = ROOT / "host" / "vocab" / "vocab.json"
CATALOG = ROOT / "host" / "vocab" / "catalog.json"


def test_sidecar_v3_moe8_health_and_binary_decide_contract() -> None:
    if not SEED_CKPT.exists():
        pytest.skip(f"seed checkpoint not present: {SEED_CKPT}")
    if not Path(HOST_DLL).exists():
        pytest.skip(f"SpireHost DLL not present: {HOST_DLL}")

    # Capture one genuine v0.111.1 obs-schema-v1 binary frame from SpireHost.
    vocab = Vocab.load(VOCAB)
    env = os.environ.copy()
    env["DOTNET_ROOT"] = "/home/ashlin/.dotnet"
    host = HostProcess(HostConfig(
        command=(DOTNET, str(HOST_DLL), "--serve"),
        name="sidecar_contract",
        transport="stdio",
        step_timeout=60.0,
        reset_timeout=120.0,
        env=env,
    ))
    try:
        frame = host.reset(2000, [vocab.id("character", "IRONCLAD")], ascension=10, flags=15131)
    finally:
        host.close()
    assert frame.is_obs
    payload = frame.payload
    expected_n_actions = int(frame.n_actions)

    reg = sidecar.ModelRegistry(VOCAB, CATALOG, device="cpu", threads=1, unified=SEED_CKPT, per_char={})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), sidecar.make_handler(reg))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True
        uni = health["models"]["UNIFIED"]
        assert int(uni["char_experts"]) == 8
        assert uni["has_fight_win_head"] is True
        assert uni["vocab_hash"] == "0x3B9BAE78"
        assert uni["catalog_hash"] == "0xF62F5B3D"

        req = urllib.request.Request(
            f"{base}/decide",
            data=payload,
            headers={
                "Content-Type": "application/octet-stream",
                "X-Character": "IRONCLAD",
                "X-Session-Id": "contract-test",
                "X-Temperature": "0",
                "X-Top-K": "5",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            dec = json.loads(r.read().decode("utf-8"))
        assert dec["ok"] is True
        assert int(dec["n_actions"]) == expected_n_actions
        assert 0 <= int(dec["action_index"]) < expected_n_actions
        assert 0.0 <= float(dec["confidence"]) <= 1.0
        assert 0.0 <= float(dec["pwin"]) <= 1.0
        assert 0.0 <= float(dec["fight_win_prob"]) <= 1.0
        assert math.isfinite(float(dec["value"]))
        assert isinstance(dec["top_k"], list) and len(dec["top_k"]) >= 1
        for entry in dec["top_k"]:
            assert 0 <= int(entry["action_index"]) < expected_n_actions
            assert 0.0 <= float(entry["prob"]) <= 1.0
        assert isinstance(dec["model_file"], str) and len(dec["model_file"]) > 0
        assert float(dec["elapsed_ms"]) < 5000.0
    finally:
        srv.shutdown()
        srv.server_close()


def _capture_obs_frames(char_names: list[str]) -> bytes:
    vocab = Vocab.load(VOCAB)
    env = os.environ.copy()
    env["DOTNET_ROOT"] = "/home/ashlin/.dotnet"
    host = HostProcess(HostConfig(
        command=(DOTNET, str(HOST_DLL), "--serve"),
        name="sidecar_hybrid",
        transport="stdio",
        step_timeout=60.0,
        reset_timeout=120.0,
        env=env,
    ))
    try:
        frame = host.reset(2001, [vocab.id("character", c) for c in char_names], ascension=10, flags=15131)
    finally:
        host.close()
    assert frame.is_obs
    return frame.payload


def test_sidecar_hybrid_routing_and_empty_reload() -> None:
    iron_ckpt = ROOT / "checkpoints" / "v01111" / "IRONCLAD-S49-v41954-ema.pt"
    if not SEED_CKPT.exists() or not iron_ckpt.exists():
        pytest.skip("required checkpoints missing")
    if not Path(HOST_DLL).exists():
        pytest.skip(f"SpireHost DLL not present: {HOST_DLL}")

    solo_iron = _capture_obs_frames(["IRONCLAD"])
    solo_silent = _capture_obs_frames(["SILENT"])
    coop_2p = _capture_obs_frames(["IRONCLAD", "SILENT"])

    reg = sidecar.ModelRegistry(
        VOCAB, CATALOG, device="cpu", threads=1,
        unified=SEED_CKPT, per_char={"IRONCLAD": iron_ckpt},
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), sidecar.make_handler(reg))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["routing_mode"] == "hybrid"

        def post_decide(payload: bytes, char: str) -> dict:
            req = urllib.request.Request(
                f"{base}/decide",
                data=payload,
                headers={"Content-Type": "application/octet-stream", "X-Character": char},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                return json.loads(r.read().decode("utf-8"))

        d_iron = post_decide(solo_iron, "IRONCLAD")
        assert d_iron["ok"] is True and d_iron["route"] == "solo_specialist" and d_iron["n_seats"] == 1
        assert d_iron["model_file"] == iron_ckpt.name

        d_silent = post_decide(solo_silent, "SILENT")
        assert d_silent["ok"] is True and d_silent["route"] == "unified" and d_silent["n_seats"] == 1
        assert d_silent["model_file"] == SEED_CKPT.name

        d_coop = post_decide(coop_2p, "IRONCLAD")
        assert d_coop["ok"] is True and d_coop["route"] == "unified" and d_coop["n_seats"] == 2
        assert d_coop["model_file"] == SEED_CKPT.name

        req_reload = urllib.request.Request(
            f"{base}/reload",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_reload, timeout=30) as r:
            rel = json.loads(r.read().decode("utf-8"))
        assert rel["ok"] is True and rel["routing_mode"] == "hybrid"
        assert rel["last_reload_at"] is not None
        assert rel["last_reload_error"] is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_sidecar_watcher_hot_reloads_on_mtime_change(tmp_path: Path) -> None:
    import shutil
    import time

    iron_ckpt = ROOT / "checkpoints" / "v01111" / "IRONCLAD-S49-v41954-ema.pt"
    if not iron_ckpt.exists():
        pytest.skip("IRONCLAD checkpoint missing")

    target = tmp_path / "watched.pt"
    shutil.copy2(iron_ckpt, target)
    reg = sidecar.ModelRegistry(VOCAB, CATALOG, device="cpu", threads=1, unified=None, per_char={"IRONCLAD": target})
    first_reload = reg.last_reload_at
    reg.start_watcher(0.2)
    try:
        time.sleep(0.3)
        st = target.stat()
        os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if reg.last_reload_at != first_reload:
                break
            time.sleep(0.2)
        assert reg.last_reload_at != first_reload
        assert reg.last_reload_error is None
    finally:
        reg.stop_watcher()
