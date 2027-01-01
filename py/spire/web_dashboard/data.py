"""Read/write data & log parsing layer for the SpireNet web dashboard.

Uses Python standard library only so it starts immediately under both Windows
Python and WSL2 Python without importing torch or numpy.
"""
from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

MAX_POINTS = 600
_MAX_CACHE_ENTRIES = 16
_CACHE_LOCK = threading.Lock()
_DISTILL_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
_PPO_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
_CFG_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}


def _cache_put(cache: dict[str, Any], key: str, value: Any) -> None:
    cache.pop(key, None)
    cache[key] = value
    while len(cache) > _MAX_CACHE_ENTRIES:
        oldest = next(iter(cache))
        cache.pop(oldest, None)

# Matches lines printed by py/scripts/distill_multichar.py
_DISTILL_ITER_RE = re.compile(
    r"iter\s+(\d+)/(\d+)\s+\(pT=([\d.]+),lr=([\deE.+-]+)\):\s+"
    r"loss=((?:[\d.]+|nan|inf))\s+kl=((?:[\d.]+|nan|inf))\s+hl=((?:[\d.]+|nan|inf))\s+vmse=((?:[\d.]+|nan|inf))\s+"
    r"ag=((?:[\d.]+|nan|inf))%\s+\[([^\]]*)\]\s+"
    r"ep=(\d+)(?:\(W=(\d+),fl=([\d.]+)\))?\s+"
    r"rb=(\d+)\s*\|\s*([\d.]+)\s+samp/s",
    re.IGNORECASE,
)
_DISTILL_TEACHER_RE = re.compile(
    r"Loaded teacher\s+(\S+)\s*:\s*(\S+)\s+\(ntabs=(\d+),\s*ver=(\d+)\)"
)
_DISTILL_WARM_RE = re.compile(r"Warm-started\s+(.+)")
_DISTILL_RESUME_RE = re.compile(
    r"Resumed\s+(\S+)\s+at iter\s+(\d+)\s*\((\d+)\s+samples seen\)"
)
_DISTILL_DONE_RE = re.compile(
    r"LIVE DISTILL DONE:\s+(\d+)\s+iters,\s+(\d+)\s+samples\s*->\s*(\S+)"
)
_CHAR_AGREE_RE = re.compile(r"([A-Z]{2,}):([\d.]+)")

_SAFE_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_CONTROL_FILES = frozenset({"STOP", "KICK_RELEASE"})


# =========================================================================== path & io helpers


def resolve_under(root: Path, rel: str) -> Path:
    """Resolve ``rel`` inside ``root``; raise ValueError on traversal."""
    if not rel or "\x00" in rel:
        raise ValueError("invalid relative path")
    root_resolved = root.resolve()
    # Normalize slashes carefully while preserving trailing \r if present in filename
    # (runs/ on WSL/OneDrive occasionally contains .log\r files).
    parts = rel.replace("\\", "/").split("/")
    if any(p in ("", "..") for p in parts):
        raise ValueError(f"path escapes root: {rel!r}")
    candidate = root_resolved.joinpath(*parts)
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError) as exc:
        raise ValueError(f"path escapes root: {rel!r}") from exc
    return candidate


def _is_log_file(p: Path) -> bool:
    try:
        if not p.is_file():
            return False
    except OSError:
        return False
    cleaned = p.name.rstrip("\r\n\uf00d")
    return cleaned.endswith(".log") or cleaned.endswith(".out")


def _clean_display_name(name: str) -> str:
    return name.rstrip("\r\n\uf00d")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                continue
    return out


def _tail_text_lines(path: Path, max_lines: int = 250, max_bytes: int = 1_500_000) -> list[str]:
    if not path.exists():
        return []
    max_lines = max(1, min(int(max_lines), 5000))
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > max_bytes:
                f.seek(size - max_bytes)
                f.readline()  # discard partial first line
            raw = f.read()
    except OSError:
        return []
    lines = raw.decode("utf-8", errors="replace").splitlines()
    return lines[-max_lines:]


def _thin(n: int, limit: int = MAX_POINTS) -> list[int]:
    if n <= limit:
        return list(range(n))
    step = n / limit
    return sorted({int(i * step) for i in range(limit)} | {n - 1})


def _wilson_interval(wins: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = max(0.0, min(1.0, wins / n))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


# =========================================================================== distillation logs


def _find_distill_logs(runs_dir: Path) -> list[Path]:
    if not runs_dir.exists():
        return []
    keyed: list[tuple[float, int, Path]] = []
    try:
        for p in runs_dir.iterdir():
            if _is_log_file(p) and "distill" in p.name.lower():
                try:
                    st = p.stat()
                except OSError:
                    continue
                keyed.append((st.st_mtime, st.st_size, p))
    except OSError:
        return []
    keyed.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in keyed]


def list_distill_logs(repo: Path) -> list[dict[str, Any]]:
    runs_dir = repo / "runs"
    out: list[dict[str, Any]] = []
    for p in _find_distill_logs(runs_dir):
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({
            "file": p.name,
            "display_name": _clean_display_name(p.name),
            "size_bytes": st.st_size,
            "mtime": st.st_mtime,
            "age_s": max(0.0, time.time() - st.st_mtime),
        })
    return out


def _finite_float(s: str) -> float | None:
    v = float(s)
    return v if math.isfinite(v) else None


def parse_distill_log(path: Path) -> dict[str, Any]:
    """Parse a distill_multichar.py stdout log with mtime/size caching."""
    try:
        st = path.stat()
    except OSError as exc:
        raise FileNotFoundError(str(path)) from exc

    key = str(path)
    sig = (st.st_mtime_ns, st.st_size)
    with _CACHE_LOCK:
        cached = _DISTILL_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            # Update dynamic age field on a shallow copy
            res = dict(cached[1])
            res["summary"] = dict(res["summary"])
            res["summary"]["age_s"] = max(0.0, time.time() - st.st_mtime)
            return res

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise FileNotFoundError(str(path)) from exc

    lines = text.splitlines()
    teachers: list[dict[str, Any]] = []
    warm_start: str | None = None
    resumed: dict[str, Any] | None = None
    done: dict[str, Any] | None = None

    iters: list[dict[str, Any]] = []
    char_keys_seen: dict[str, None] = {}

    for line in lines:
        s = line.strip()
        if not s:
            continue
        m = _DISTILL_ITER_RE.search(s)
        if m:
            it_cur = int(m.group(1))
            it_tot = int(m.group(2))
            p_t = float(m.group(3))
            lr = float(m.group(4))
            loss = _finite_float(m.group(5))
            kl = _finite_float(m.group(6))
            hl = _finite_float(m.group(7))
            vmse = _finite_float(m.group(8))
            agree_raw = _finite_float(m.group(9))
            agree = agree_raw / 100.0 if agree_raw is not None else None
            char_blob = m.group(10)
            ep_done = int(m.group(11))
            ep_wins = int(m.group(12)) if m.group(12) is not None else 0
            ep_floor = float(m.group(13)) if m.group(13) is not None else None
            rb = int(m.group(14))
            sps = float(m.group(15))
            per_char: dict[str, float] = {}
            for cm in _CHAR_AGREE_RE.finditer(char_blob):
                ck = cm.group(1)
                per_char[ck] = float(cm.group(2)) / 100.0
                char_keys_seen.setdefault(ck, None)
            iters.append({
                "iter": it_cur,
                "total_iters": it_tot,
                "pT": p_t,
                "lr": lr,
                "loss": loss,
                "kl": kl,
                "hl": hl,
                "vmse": vmse,
                "agree": agree,
                "per_char": per_char,
                "ep_done": ep_done,
                "ep_wins": ep_wins,
                "ep_floor": ep_floor,
                "rb": rb,
                "sps": sps,
            })
            continue
        tm = _DISTILL_TEACHER_RE.search(s)
        if tm:
            teachers.append({
                "char": tm.group(1),
                "checkpoint": tm.group(2),
                "ntabs": int(tm.group(3)),
                "version": int(tm.group(4)),
            })
            continue
        wm = _DISTILL_WARM_RE.search(s)
        if wm and warm_start is None:
            warm_start = wm.group(1)
            continue
        rm = _DISTILL_RESUME_RE.search(s)
        if rm:
            resumed = {
                "checkpoint": rm.group(1),
                "iter": int(rm.group(2)),
                "samples_seen": int(rm.group(3)),
            }
            continue
        dm = _DISTILL_DONE_RE.search(s)
        if dm:
            done = {
                "iters": int(dm.group(1)),
                "samples": int(dm.group(2)),
                "output": dm.group(3),
            }

    last = iters[-1] if iters else None
    progress_pct = 0.0
    eta_s: float | None = None
    remaining_iters = 0
    if last and last["total_iters"] > 0:
        progress_pct = min(100.0, 100.0 * last["iter"] / last["total_iters"])
        remaining_iters = max(0, last["total_iters"] - last["iter"])
        # Estimate ETA using recent sample throughput if we know samples/iter or resumed delta
        if remaining_iters > 0 and last["sps"] > 0:
            samples_per_iter = 256.0
            if resumed and last["iter"] > resumed["iter"] and len(iters) >= 2:
                # Approximate using replay delta when buffer is still growing
                d_it = iters[1]["iter"] - iters[0]["iter"]
                d_rb = iters[1]["rb"] - iters[0]["rb"]
                if d_it > 0 and d_rb > 0:
                    est = d_rb / d_it
                    if 32 <= est <= 4096:
                        samples_per_iter = est
            eta_s = (remaining_iters * samples_per_iter) / last["sps"]

    char_keys = sorted(char_keys_seen)
    idx = _thin(len(iters))
    thin_iters = [iters[i] for i in idx]

    result: dict[str, Any] = {
        "file": path.name,
        "display_name": _clean_display_name(path.name),
        "path": str(path),
        "summary": {
            "status": "done" if done else ("active" if iters else "starting"),
            "size_bytes": st.st_size,
            "mtime": st.st_mtime,
            "age_s": max(0.0, time.time() - st.st_mtime),
            "iter": last["iter"] if last else (resumed["iter"] if resumed else 0),
            "total_iters": last["total_iters"] if last else 0,
            "progress_pct": round(progress_pct, 2),
            "remaining_iters": remaining_iters,
            "eta_s": eta_s,
            "loss": last["loss"] if last else None,
            "kl": last["kl"] if last else None,
            "hl": last["hl"] if last else None,
            "vmse": last["vmse"] if last else None,
            "agree": last["agree"] if last else None,
            "per_char_agree": last["per_char"] if last else {},
            "lr": last["lr"] if last else None,
            "pT": last["pT"] if last else None,
            "ep_done": last["ep_done"] if last else 0,
            "ep_wins": last["ep_wins"] if last else 0,
            "ep_floor": last["ep_floor"] if last else None,
            "rb": last["rb"] if last else 0,
            "sps": last["sps"] if last else None,
            "warm_start": warm_start,
            "resumed": resumed,
            "done": done,
            "teachers": teachers,
            "records": len(iters),
        },
        "series": {
            "iters": [r["iter"] for r in thin_iters],
            "loss": [r["loss"] for r in thin_iters],
            "kl": [r["kl"] for r in thin_iters],
            "hl": [r["hl"] for r in thin_iters],
            "vmse": [r["vmse"] for r in thin_iters],
            "agree": [r["agree"] for r in thin_iters],
            "lr": [r["lr"] for r in thin_iters],
            "pT": [r["pT"] for r in thin_iters],
            "sps": [r["sps"] for r in thin_iters],
            "rb": [r["rb"] for r in thin_iters],
            "ep_floor": [r["ep_floor"] for r in thin_iters],
            "per_char": {
                ck: [r["per_char"].get(ck) for r in thin_iters] for ck in char_keys
            },
        },
        "char_keys": char_keys,
        "tail": lines[-100:],
    }

    with _CACHE_LOCK:
        _DISTILL_CACHE[key] = (sig, result)
    return result


# =========================================================================== PPO runs


def list_ppo_runs(repo: Path) -> list[dict[str, Any]]:
    runs_dir = repo / "runs"
    if not runs_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(runs_dir.iterdir()):
        if not p.is_dir() or p.name in ("host-logs",):
            continue
        metrics = p / "metrics.jsonl"
        cfg_file = p / "config.json"
        if not (metrics.exists() or cfg_file.exists()):
            continue
        ckpt = p / "ckpt" / "latest.pt"
        mtime = 0.0
        has_metrics = False
        metrics_bytes = 0
        for candidate in (metrics, ckpt, cfg_file):
            try:
                st = candidate.stat()
                mtime = max(mtime, st.st_mtime)
                if candidate == metrics:
                    has_metrics = True
                    metrics_bytes = st.st_size
            except OSError:
                pass
        out.append({
            "name": p.name,
            "has_metrics": has_metrics,
            "metrics_bytes": metrics_bytes,
            "has_checkpoint": ckpt.exists(),
            "has_sampling": (p / "sampling.json").exists(),
            "stop_file": (p / "STOP").exists(),
            "kick_release_file": (p / "KICK_RELEASE").exists(),
            "failed": (p / "FAILED.json").exists(),
            "mtime": mtime,
            "age_s": max(0.0, time.time() - mtime) if mtime else None,
        })
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def _compute_ppo_alarms(
    train: list[dict[str, Any]],
    learner: list[dict[str, Any]],
    gpu: list[dict[str, Any]],
    events: list[dict[str, Any]],
    evals: list[dict[str, Any]],
    run_dir: Path,
    *,
    cfg: dict[str, Any] | None = None,
    failed_reason: str | None = None,
    median_dps: float | None = None,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    last = train[-1] if train else {}
    last_start_idx = max((i for i, e in enumerate(events) if e.get("what") == "start"), default=-1)
    recent_fatal = next(
        (e for e in reversed(events[last_start_idx + 1:]) if e.get("what") == "fatal"),
        None,
    )
    if failed_reason is not None or recent_fatal is not None:
        reason = failed_reason or ""
        if not reason and recent_fatal is not None:
            reason = str(recent_fatal.get("reason", ""))
        out.append({
            "level": "fatal",
            "title": "Run stopped on fatal error",
            "detail": reason or "FAILED.json or fatal event detected",
        })

    recent = train[-6:]
    thr = [float(r.get("throttled_frac") or 0.0) for r in recent]
    if thr and max(thr) > 0.2:
        out.append({
            "level": "warn",
            "title": "Learner bottleneck (backpressure)",
            "detail": f"Actors throttled up to {max(thr) * 100:.0f}% of the time recently.",
        })

    if learner:
        ring = learner[-1].get("ring") or {}
        dropped = int(ring.get("evicted_samples", 0)) + int(ring.get("stale_dropped_samples", 0))
        if dropped:
            out.append({
                "level": "warn",
                "title": "Samples dropped",
                "detail": f"{dropped:,} cumulative samples evicted or dropped for staleness.",
            })
        lag = learner[-1].get("lag_s") or {}
        lag_p50 = float(lag.get("p50") or 0.0)
        stale_mean = float(learner[-1].get("staleness_mean") or 0.0)
        if lag_p50 > 60.0 or stale_mean > 2.0:
            out.append({
                "level": "warn",
                "title": "Policy lag high",
                "detail": f"Median data age {lag_p50:.0f}s, mean staleness {stale_mean:.2f} versions.",
            })
        c0 = [float(r.get("clipfrac_epoch0") or 0.0) for r in learner[-5:]]
        if len(c0) >= 5 and min(c0) > 0.02:
            out.append({
                "level": "warn",
                "title": "Epoch-0 clip fraction > 2%",
                "detail": f"Minimum over last 5 updates is {min(c0) * 100:.1f}%.",
            })
        nf = sum(int(r.get("nonfinite_skipped") or 0) for r in learner)
        ill = sum(int(r.get("illegal_chosen") or 0) for r in learner)
        if nf or ill:
            out.append({
                "level": "fatal" if ill else "warn",
                "title": "Numerical / legality issue",
                "detail": f"Non-finite skipped minibatches: {nf}, illegal actions chosen: {ill}.",
            })

    counts = last.get("counts") or {}
    if counts.get("error") or counts.get("overflow") or counts.get("errors"):
        out.append({
            "level": "warn",
            "title": "Protocol / ERROR frames recorded",
            "detail": (
                f"ERROR frames: {counts.get('errors', 0)}, "
                f"error games: {counts.get('error', 0)}, "
                f"overflow: {counts.get('overflow', 0)} (see errors.jsonl)."
            ),
        })
    hosty = {k: counts.get(k, 0) for k in ("timeouts", "crashes", "actor_restarts", "lost") if counts.get(k)}
    if hosty:
        out.append({
            "level": "warn",
            "title": "Host / actor instability",
            "detail": ", ".join(f"{k}: {v}" for k, v in hosty.items()),
        })

    if median_dps is not None:
        latest_dps = float(last.get("decisions_per_s") or 0.0)
        if median_dps > 0 and latest_dps < 0.6 * median_dps:
            out.append({
                "level": "warn",
                "title": "Throughput drop",
                "detail": f"Latest {latest_dps:.1f} dec/s is below 60% of run median ({median_dps:.1f} dec/s).",
            })
    else:
        rates = [float(r.get("decisions_per_s") or 0.0) for r in train]
        if len(rates) >= 6:
            med = sorted(rates)[len(rates) // 2]
            if med > 0 and rates[-1] < 0.6 * med:
                out.append({
                    "level": "warn",
                    "title": "Throughput drop",
                    "detail": f"Latest {rates[-1]:.1f} dec/s is below 60% of run median ({med:.1f} dec/s).",
                })

    if evals and last.get("eval_fraction") is not None:
        mf = None
        if cfg is not None:
            mf = (cfg.get("eval") or {}).get("max_fraction")
        else:
            try:
                mf = json.loads((run_dir / "config.json").read_text(encoding="utf-8")).get("eval", {}).get("max_fraction")
            except (OSError, json.JSONDecodeError):
                mf = None
        if mf and float(last["eval_fraction"]) > 1.5 * float(mf):
            out.append({
                "level": "warn",
                "title": "Panel eval over budget",
                "detail": f"Eval decision share {float(last['eval_fraction']) * 100:.1f}% > 1.5x {float(mf) * 100:.1f}%.",
            })

    if last.get("t"):
        interval = 30.0
        if cfg is not None:
            try:
                interval = float(cfg.get("metrics_interval_s", 30.0))
            except (TypeError, ValueError):
                interval = 30.0
        else:
            cfg_path = run_dir / "config.json"
            if cfg_path.exists():
                try:
                    interval = float(json.loads(cfg_path.read_text(encoding="utf-8")).get("metrics_interval_s", 30.0))
                except (OSError, json.JSONDecodeError, ValueError):
                    interval = 30.0
        stopped = any(e.get("what") == "stop" for e in events[-3:])
        age = time.time() - float(last["t"])
        if not stopped and age > 5 * interval:
            out.append({
                "level": "warn",
                "title": "Metrics stale",
                "detail": f"Last train record is {age / 60:.1f} min old (run stopped or stalled?).",
            })

    if gpu:
        gpus = gpu[-1].get("gpus") or []
        if gpus:
            hot = max(float(g.get("temp_c") or 0) for g in gpus)
            if hot > 85:
                out.append({
                    "level": "warn",
                    "title": "High GPU temperature",
                    "detail": f"GPU reached {hot:.0f}°C (> 85°C threshold).",
                })

    return out


def load_ppo_run(repo: Path, run_name: str) -> dict[str, Any]:
    if not _SAFE_RUN_NAME_RE.match(run_name):
        raise ValueError(f"invalid run name: {run_name!r}")
    run_dir = resolve_under(repo / "runs", run_name)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run not found: {run_name}")

    metrics_path = run_dir / "metrics.jsonl"
    sig = (0, 0)
    try:
        st = metrics_path.stat()
        sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        sig = (0, 0)

    cache_key = str(run_dir)
    parsed: dict[str, Any] | None = None
    with _CACHE_LOCK:
        cached = _PPO_CACHE.get(cache_key)
        if cached is not None and cached[0] == sig:
            parsed = cached[1]

    if parsed is None:
        train: list[dict[str, Any]] = []
        learner: list[dict[str, Any]] = []
        gpu: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []
        evals: list[dict[str, Any]] = []
        seen_keys: dict[str, None] = {}

        for r in _read_jsonl(metrics_path):
            k = r.get("kind")
            if k == "train":
                train.append(r)
                for key in (r.get("outcomes") or {}):
                    seen_keys.setdefault(key, None)
            elif k == "learner":
                learner.append(r)
            elif k == "gpu":
                gpu.append(r)
            elif k in ("event", "checkpoint"):
                events.append(r)
            elif k == "eval":
                evals.append(r)

        keys = list(seen_keys)
        last = train[-1] if train else {}
        last_L = learner[-1] if learner else {}

        # Downsample helpers
        t_idx = _thin(len(train))
        tr_t = [train[i] for i in t_idx]
        l_idx = _thin(len(learner))
        lr_t = [learner[i] for i in l_idx]
        g_idx = _thin(len(gpu))
        gp_t = [gpu[i] for i in g_idx]

        # Win rate & floor series per lineup (capped to top 12 by finished games so charts stay legible)
        outs_last = last.get("outcomes") or {}
        top_keys = sorted(
            keys,
            key=lambda k: (int((outs_last.get(k) or {}).get("total_finished", 0)), k),
            reverse=True,
        )[:12]

        def build_outcome_series(x_fn: Any, field: str, with_band: bool) -> list[dict[str, Any]]:
            res = []
            for k in top_keys:
                xs, ys, lo, hi = [], [], [], []
                for r in tr_t:
                    o = (r.get("outcomes") or {}).get(k)
                    if not o or not o.get("n"):
                        continue
                    xs.append(x_fn(r))
                    ys.append(o.get(field))
                    if with_band:
                        lo.append(o.get("lo"))
                        hi.append(o.get("hi"))
                if xs:
                    item: dict[str, Any] = {"name": k, "x": xs, "y": ys}
                    if with_band:
                        item["lo"] = lo
                        item["hi"] = hi
                    res.append(item)
            return res

        stage_last = last.get("stage_us") or {}
        stage_items = [
            {"stage": k, "us": float(v)}
            for k, v in stage_last.items()
            if k != "python" and isinstance(v, (int, float))
        ]
        stage_items.sort(key=lambda item: item["us"], reverse=True)

        # Outcomes table
        outcomes_rows = []
        for k, o in sorted(outs_last.items(), key=lambda kv: (kv[1].get("total_finished", 0), kv[0]), reverse=True):
            outcomes_rows.append({
                "key": k,
                "n": o.get("n", 0),
                "wins": o.get("wins", 0),
                "win_rate": o.get("win_rate"),
                "lo": o.get("lo"),
                "hi": o.get("hi"),
                "mean_floor": o.get("mean_floor"),
                "total_finished": o.get("total_finished", 0),
                "decision_share": o.get("decision_share"),
                "failures": o.get("failures") or {},
            })

        # Sampling vs decision share
        samp = last.get("sampling") or {}
        w_map = {lu: float(wt) for lu, wt in (samp.get("lineups") or []) if isinstance(wt, (int, float))}
        w_sum = sum(w_map.values()) or 1.0
        sampling_rows = []
        for row in outcomes_rows:
            lu = row["key"].rsplit("|", 1)[0]
            sampling_rows.append({
                "key": row["key"],
                "lineup": lu,
                "target_weight": (w_map[lu] / w_sum) if lu in w_map else None,
                "decision_share": row["decision_share"],
                "win_rate": row["win_rate"],
                "lo": row["lo"],
                "hi": row["hi"],
                "total_finished": row["total_finished"],
            })

        # Death floors & killers
        deaths = []
        for k in top_keys:
            o = outs_last.get(k) or {}
            df = o.get("death_floor") or {}
            if not df:
                continue
            floors = sorted((int(f), int(c)) for f, c in df.items())
            deaths.append({
                "key": k,
                "total": sum(c for _, c in floors),
                "floors": [{"floor": f, "count": c} for f, c in floors],
                "top_killers": [
                    {"enemy": a or "(non-combat)", "count": int(b)}
                    for a, b in (o.get("top_killers") or [])
                ],
            })

        # Entropy by kind
        ebk_last = last_L.get("entropy_by_kind") or {}
        entropy_by_kind = [
            {
                "kind": k,
                "entropy": v.get("entropy"),
                "entropy_norm": v.get("entropy_norm"),
                "samples": v.get("samples"),
            }
            for k, v in ebk_last.items()
        ]

        # Best train lineup
        best_train = None
        for k, o in outs_last.items():
            if o.get("n"):
                if best_train is None or float(o.get("lo") or 0.0) > float(best_train["lo"] or 0.0):
                    best_train = {
                        "key": k,
                        "win_rate": o.get("win_rate"),
                        "lo": o.get("lo"),
                        "hi": o.get("hi"),
                        "n": o.get("n"),
                    }

        # GPU series (aggregate primary GPU plus per-GPU latest)
        gpu_series_hours = [float(r.get("elapsed") or 0) / 3600.0 for r in gp_t]
        gpu_util = [
            (r["gpus"][0].get("util") / 100.0) if (r.get("gpus") and r["gpus"][0].get("util") is not None) else None
            for r in gp_t
        ]
        gpu_mem = [
            r["gpus"][0].get("mem_used_mb") if r.get("gpus") else None
            for r in gp_t
        ]
        gpu_temp = [
            r["gpus"][0].get("temp_c") if r.get("gpus") else None
            for r in gp_t
        ]

        # Seat-count group rollout WR series (1p, 2p, 3p, 4p weighted by n)
        seat_groups_seen: set[str] = set()
        seat_buckets_per_t: list[dict[str, tuple[int, float]]] = []
        for r in tr_t:
            sb: dict[str, tuple[int, float]] = {}
            for k, o in (r.get("outcomes") or {}).items():
                n = int(o.get("n") or 0)
                if n <= 0:
                    continue
                lu = str(k).rsplit("|", 1)[0]
                grp = f"{lu.count('+') + 1}p"
                seat_groups_seen.add(grp)
                pn, pw = sb.get(grp, (0, 0.0))
                sb[grp] = (pn + n, pw + float(o.get("win_rate") or 0.0) * n)
            seat_buckets_per_t.append(sb)
        seat_group_series = []
        for grp in sorted(seat_groups_seen):
            xs, ys = [], []
            for r, sb in zip(tr_t, seat_buckets_per_t):
                if grp in sb and sb[grp][0] > 0:
                    xs.append(r.get("decisions", 0))
                    ys.append(round(sb[grp][1] / sb[grp][0], 4))
            if xs:
                seat_group_series.append({"name": grp, "x": xs, "y": ys})

        # Eval series
        eval_keys = sorted({k for e in evals for k in (e.get("summary") or {}) if k != "all"})
        eval_series = [
            {
                "name": k,
                "x": [e.get("version", 0) for e in evals if k in (e.get("summary") or {})],
                "y": [e["summary"][k].get("win_rate") for e in evals if k in (e.get("summary") or {})],
                "lo": [e["summary"][k].get("lo") for e in evals if k in (e.get("summary") or {})],
                "hi": [e["summary"][k].get("hi") for e in evals if k in (e.get("summary") or {})],
            }
            for k in eval_keys
        ]

        parsed = {
            "counts_meta": {
                "train_records": len(train),
                "learner_records": len(learner),
                "gpu_records": len(gpu),
                "event_records": len(events),
                "eval_records": len(evals),
            },
            "last_train": last,
            "last_learner": last_L,
            "best_train": best_train,
            "all_keys": keys,
            "series": {
                "win_rate_by_decisions": build_outcome_series(lambda r: r.get("decisions", 0), "win_rate", True),
                "win_rate_by_hours": build_outcome_series(lambda r: float(r.get("elapsed") or 0) / 3600.0, "win_rate", True),
                "mean_floor_by_decisions": build_outcome_series(lambda r: r.get("decisions", 0), "mean_floor", False),
                "seat_group_win_rate": seat_group_series,
                "eval_win_rate": eval_series,
                "throughput": {
                    "hours": [float(r.get("elapsed") or 0) / 3600.0 for r in tr_t],
                    "decisions_per_s": [r.get("decisions_per_s") for r in tr_t],
                    "games_per_hour": [r.get("games_per_hour") for r in tr_t],
                    "throttled_frac": [r.get("throttled_frac") for r in tr_t],
                    "backlog_ratio": [
                        (float(r.get("backlog_samples") or 0) / max(1.0, float(r.get("decisions_per_s") or 1.0) * 10.0))
                        for r in tr_t
                    ],
                },
                "latency": {
                    "hours": [float(r.get("elapsed") or 0) / 3600.0 for r in tr_t],
                    "infer_ms_p50": [r.get("infer_ms_p50") for r in tr_t],
                    "infer_ms_p99": [r.get("infer_ms_p99") for r in tr_t],
                    "host_latency_ms_p50": [r.get("host_latency_ms_p50") for r in tr_t],
                    "host_latency_ms_p99": [r.get("host_latency_ms_p99") for r in tr_t],
                    "actor_latency_ms_p99": [r.get("actor_latency_ms_p99") for r in tr_t],
                },
                "stage_us": stage_items,
                "stage_python_us": float(stage_last.get("python") or 0.0),
                "learner": {
                    "updates": [r.get("updates", 0) for r in lr_t],
                    "loss_pi": [r.get("loss_pi") for r in lr_t],
                    "loss_v": [r.get("loss_v") for r in lr_t],
                    "loss_win": [r.get("loss_win") for r in lr_t],
                    "entropy": [r.get("entropy") for r in lr_t],
                    "entropy_norm": [r.get("entropy_norm") for r in lr_t],
                    "approx_kl": [r.get("approx_kl") for r in lr_t],
                    "clipfrac": [r.get("clipfrac") for r in lr_t],
                    "clipfrac_epoch0": [r.get("clipfrac_epoch0") for r in lr_t],
                    "explained_variance": [r.get("explained_variance") for r in lr_t],
                    "staleness_mean": [r.get("staleness_mean") for r in lr_t],
                    "staleness_max": [r.get("staleness_max") for r in lr_t],
                    "time_train": [r.get("time_train") for r in lr_t],
                    "wait_s": [r.get("wait_s") for r in lr_t],
                    "samples_per_s": [r.get("samples_per_s") for r in lr_t],
                    "lag_p50": [(r.get("lag_s") or {}).get("p50") for r in lr_t],
                    "lag_p90": [(r.get("lag_s") or {}).get("p90") for r in lr_t],
                    "cuda_mem_mb": [r.get("cuda_mem_mb") for r in lr_t],
                    "anchor_kl": [r.get("anchor_kl") for r in lr_t],
                    "anchor_v_mse": [r.get("anchor_v_mse") for r in lr_t],
                    "anchor_agree": [r.get("anchor_agree") for r in lr_t],
                    "anchor_steps": [r.get("anchor_steps") for r in lr_t],
                    "loss_fight_win": [r.get("loss_fight_win") for r in lr_t],
                    "fight_win_acc": [r.get("fight_win_acc") for r in lr_t],
                },
                "gpu": {
                    "hours": gpu_series_hours,
                    "util": gpu_util,
                    "mem_used_mb": gpu_mem,
                    "temp_c": gpu_temp,
                },
            },
            "tables": {
                "outcomes": outcomes_rows,
                "sampling": sampling_rows,
                "sampling_meta": {
                    "version": samp.get("version"),
                    "source": samp.get("source"),
                },
                "entropy_by_kind": entropy_by_kind,
                "deaths": deaths,
                "events": [
                    {
                        "t": e.get("t"),
                        "elapsed_h": round(float(e.get("elapsed") or 0) / 3600.0, 3),
                        "what": e.get("what") or e.get("kind"),
                        "detail": {
                            k: v for k, v in e.items() if k not in ("kind", "t", "elapsed", "what")
                        },
                    }
                    for e in reversed(events[-40:])
                ],
            },
            "_alarm_inputs": (
                train[-6:],
                learner[-5:],
                gpu[-1:],
                events[-3:],
                bool(evals),
                sorted(float(r.get("decisions_per_s") or 0.0) for r in train)[len(train) // 2] if len(train) >= 6 else None,
            ),
        }
        with _CACHE_LOCK:
            _cache_put(_PPO_CACHE, cache_key, (sig, parsed))

    expected_hosts = 0
    cfg_summary: dict[str, Any] = {}
    cfg_obj: dict[str, Any] | None = None
    cfg_path = run_dir / "config.json"
    if cfg_path.exists():
        try:
            cst_cfg = cfg_path.stat()
            cfg_sig = (cst_cfg.st_mtime_ns, cst_cfg.st_size)
            cfg_key = str(cfg_path)
            with _CACHE_LOCK:
                hit = _CFG_CACHE.get(cfg_key)
            if hit is not None and hit[0] == cfg_sig:
                cfg_obj = hit[1]
            else:
                cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
                with _CACHE_LOCK:
                    _cache_put(_CFG_CACHE, cfg_key, (cfg_sig, cfg_obj))
            actors = int((cfg_obj.get("actor") or {}).get("actors", 1))
            envs = int((cfg_obj.get("hosts") or {}).get("envs_per_actor", 1))
            expected_hosts = max(1, actors * envs)
            cfg_summary = {
                "topology": cfg_obj.get("topology"),
                "model_preset": (cfg_obj.get("model") or {}).get("preset"),
                "lr": (cfg_obj.get("ppo") or {}).get("lr"),
                "actors": actors,
                "envs_per_actor": envs,
                "metrics_interval_s": cfg_obj.get("metrics_interval_s", 30.0),
            }
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    ckpt_path = run_dir / "ckpt" / "latest.pt"
    ckpt_info = None
    if ckpt_path.exists():
        try:
            cst = ckpt_path.stat()
            ckpt_info = {
                "size_mb": round(cst.st_size / (1024 * 1024), 1),
                "mtime": cst.st_mtime,
                "age_s": max(0.0, time.time() - cst.st_mtime),
            }
        except OSError:
            pass

    err_path = run_dir / "errors.jsonl"
    error_lines = _tail_text_lines(err_path, max_lines=50) if err_path.exists() else []
    recent_errors = []
    for ln in reversed(error_lines):
        s = ln.strip()
        if not s:
            continue
        try:
            recent_errors.append(json.loads(s))
        except json.JSONDecodeError:
            recent_errors.append({"raw": s})

    failed_path = run_dir / "FAILED.json"
    failed_reason = None
    if failed_path.exists():
        try:
            failed_reason = json.loads(failed_path.read_text(encoding="utf-8")).get("reason", "unknown")
        except (OSError, json.JSONDecodeError):
            failed_reason = "FAILED.json present"

    last = parsed["last_train"]
    last_L = parsed["last_learner"]
    a_train, a_learner, a_gpu, a_events, a_has_evals, a_med_dps = parsed["_alarm_inputs"]
    alarms = _compute_ppo_alarms(
        a_train, a_learner, a_gpu, a_events, [{}] if a_has_evals else [], run_dir,
        cfg=cfg_obj, failed_reason=failed_reason, median_dps=a_med_dps,
    )

    return {
        "name": run_name,
        "summary": {
            "decisions": last.get("decisions", 0),
            "updates": last.get("updates", last_L.get("updates", 0)),
            "version": last.get("version", 0),
            "decisions_per_s": last.get("decisions_per_s"),
            "games_per_hour": last.get("games_per_hour"),
            "games": last.get("games", 0),
            "elapsed_s": last.get("elapsed", 0.0),
            "last_t": last.get("t"),
            "age_s": (max(0.0, time.time() - float(last["t"])) if last.get("t") else None),
            "envs_alive": last.get("envs_alive"),
            "expected_hosts": expected_hosts,
            "best_train": parsed["best_train"],
            "counts": last.get("counts") or {},
            "checkpoint": ckpt_info,
            "error_count": len(error_lines),
            "stop_file": (run_dir / "STOP").exists(),
            "kick_release_file": (run_dir / "KICK_RELEASE").exists(),
            "failed": failed_path.exists(),
            "failed_reason": failed_reason,
            "config_summary": cfg_summary,
            "last_learner": {
                "loss_pi": last_L.get("loss_pi"),
                "loss_v": last_L.get("loss_v"),
                "loss_win": last_L.get("loss_win"),
                "explained_variance": last_L.get("explained_variance"),
                "approx_kl": last_L.get("approx_kl"),
                "clipfrac_epoch0": last_L.get("clipfrac_epoch0"),
                "samples_per_s": last_L.get("samples_per_s"),
                "cuda_mem_mb": last_L.get("cuda_mem_mb"),
                "anchor_kl": last_L.get("anchor_kl"),
                "anchor_agree": last_L.get("anchor_agree"),
                "loss_fight_win": last_L.get("loss_fight_win"),
                "fight_win_acc": last_L.get("fight_win_acc"),
            },
            **parsed["counts_meta"],
        },
        "alarms": alarms,
        "series": parsed["series"],
        "tables": {
            **parsed["tables"],
            "errors": recent_errors,
        },
    }


# =========================================================================== configs & sampling


def list_configs(repo: Path) -> dict[str, Any]:
    runs_cfg_dir = repo / "py" / "configs" / "runs"
    hosts_cfg_dir = repo / "py" / "configs" / "hosts"
    run_configs = []
    if runs_cfg_dir.exists():
        for p in sorted(runs_cfg_dir.glob("*.json")):
            try:
                st = p.stat()
                data = json.loads(p.read_text(encoding="utf-8"))
                run_configs.append({
                    "name": p.name,
                    "run_name": data.get("run_name", p.stem),
                    "topology": data.get("topology"),
                    "model_preset": (data.get("model") or {}).get("preset"),
                    "lr": (data.get("ppo") or {}).get("lr"),
                    "actors": (data.get("actor") or {}).get("actors"),
                    "envs_per_actor": (data.get("hosts") or {}).get("envs_per_actor"),
                    "size_bytes": st.st_size,
                    "mtime": st.st_mtime,
                })
            except (OSError, json.JSONDecodeError):
                run_configs.append({"name": p.name, "error": "invalid JSON"})
    host_configs = []
    if hosts_cfg_dir.exists():
        for p in sorted(hosts_cfg_dir.glob("*.toml")):
            host_configs.append({
                "name": p.name,
                "rel_path": f"configs/hosts/{p.name}",
            })
    return {"run_configs": run_configs, "host_configs": host_configs}


def read_run_config(repo: Path, name: str) -> dict[str, Any]:
    if not name.endswith(".json"):
        raise ValueError("config name must end with .json")
    path = resolve_under(repo / "py" / "configs" / "runs", name)
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {name}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config JSON must be an object")
    return {"name": name, "data": data}


def save_run_config(repo: Path, name: str, data: Any) -> dict[str, Any]:
    if not name or not _SAFE_RUN_NAME_RE.match(name) or not name.endswith(".json"):
        raise ValueError("config filename must match [A-Za-z0-9._-]+.json")
    if not isinstance(data, dict):
        raise ValueError("config data must be a JSON object")
    required_sections = ("run_name", "model", "ppo", "actor", "hosts", "learner")
    missing = [s for s in required_sections if s not in data]
    if missing:
        raise ValueError(f"missing required config sections: {', '.join(missing)}")
    path = resolve_under(repo / "py" / "configs" / "runs", name)
    _atomic_write_json(path, data)
    return {"name": name, "saved": True, "path": str(path)}


def read_sampling(repo: Path, run_name: str) -> dict[str, Any]:
    if not _SAFE_RUN_NAME_RE.match(run_name):
        raise ValueError(f"invalid run name: {run_name!r}")
    run_dir = resolve_under(repo / "runs", run_name)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run not found: {run_name}")
    path = run_dir / "sampling.json"
    active_path = run_dir / "sampling.active.json"
    if not path.exists():
        # Fall back to run config episodes if sampling.json not yet written
        cfg_path = run_dir / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            ep = cfg.get("episodes") or {}
            return {
                "run": run_name,
                "exists": False,
                "data": {
                    "lineups": ep.get("lineups") or [],
                    "ascensions": ep.get("ascensions") or [[10, 1.0]],
                    "lineup_ascensions": ep.get("lineup_ascensions") or [],
                },
                "active": None,
            }
        return {"run": run_name, "exists": False, "data": {"lineups": [], "ascensions": [[10, 1.0]]}, "active": None}
    data = json.loads(path.read_text(encoding="utf-8"))
    active = None
    if active_path.exists():
        try:
            active = json.loads(active_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            active = None
    return {"run": run_name, "exists": True, "data": data, "active": active}


def save_sampling(repo: Path, run_name: str, payload: Any) -> dict[str, Any]:
    if not _SAFE_RUN_NAME_RE.match(run_name):
        raise ValueError(f"invalid run name: {run_name!r}")
    if not isinstance(payload, dict):
        raise ValueError("sampling payload must be a JSON object")
    lineups = payload.get("lineups")
    ascensions = payload.get("ascensions")
    if not isinstance(lineups, list) or not lineups:
        raise ValueError("lineups must be a non-empty list of [name, weight]")
    clean_lineups: list[list[Any]] = []
    for item in lineups:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"invalid lineup entry: {item!r}")
        name, w = item
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid lineup name: {name!r}")
        wf = float(w)
        if not math.isfinite(wf) or wf <= 0:
            raise ValueError(f"lineup weight must be > 0 for {name!r}")
        clean_lineups.append([name.strip(), wf])

    if not isinstance(ascensions, list) or not ascensions:
        raise ValueError("ascensions must be a non-empty list of [ascension, weight]")
    clean_asc: list[list[Any]] = []
    for item in ascensions:
        if not isinstance(item, list) or len(item) != 2:
            raise ValueError(f"invalid ascension entry: {item!r}")
        asc, w = item
        ai = int(asc)
        wf = float(w)
        if ai < 0 or ai > 20 or not math.isfinite(wf) or wf <= 0:
            raise ValueError(f"invalid ascension entry: {item!r}")
        clean_asc.append([ai, wf])

    out: dict[str, Any] = {
        "comment": payload.get("comment") or "training sampling weights; saved via web dashboard",
        "lineups": clean_lineups,
        "ascensions": clean_asc,
    }
    if "lineup_ascensions" in payload and payload["lineup_ascensions"] is not None:
        la = payload["lineup_ascensions"]
        if not isinstance(la, list):
            raise ValueError("lineup_ascensions must be a list")
        clean_la: list[list[Any]] = []
        for entry in la:
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError(f"invalid lineup_ascensions entry: {entry!r}")
            lu_name, asc_list = entry
            if not isinstance(lu_name, str) or not lu_name.strip() or not isinstance(asc_list, list) or not asc_list:
                raise ValueError(f"invalid lineup_ascensions entry: {entry!r}")
            clean_inner: list[list[Any]] = []
            for pair in asc_list:
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError(f"invalid lineup_ascensions weight entry: {pair!r}")
                ai = int(pair[0])
                wf = float(pair[1])
                if ai < 0 or ai > 20 or not math.isfinite(wf) or wf <= 0:
                    raise ValueError(f"invalid lineup_ascensions weight entry: {pair!r}")
                clean_inner.append([ai, wf])
            clean_la.append([lu_name.strip(), clean_inner])
        out["lineup_ascensions"] = clean_la

    run_dir = resolve_under(repo / "runs", run_name)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run not found: {run_name}")
    path = run_dir / "sampling.json"
    _atomic_write_json(path, out)
    return {"run": run_name, "saved": True, "path": str(path), "data": out}


# =========================================================================== checkpoints & evals


def list_checkpoints(repo: Path) -> list[dict[str, Any]]:
    roots = [repo / "checkpoints", repo / "runs"]
    out: list[dict[str, Any]] = []
    for root in roots:
        if not root.exists():
            continue
        pattern = "**/*.pt" if root.name == "checkpoints" else "*/ckpt/*.pt"
        for p in root.glob(pattern):
            try:
                if not p.is_file():
                    continue
                st = p.stat()
                rel = p.relative_to(repo).as_posix()
            except OSError:
                continue
            out.append({
                "path": rel,
                "name": p.name,
                "group": p.parent.relative_to(repo).as_posix(),
                "size_mb": round(st.st_size / (1024 * 1024), 1),
                "mtime": st.st_mtime,
                "age_s": max(0.0, time.time() - st.st_mtime),
            })
    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


def list_evaluations(repo: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    # 1. checkpoints/coop/*.json (eval_v01111_baseline.py / eval_coop_suite.py format)
    coop_dir = repo / "checkpoints" / "coop"
    if coop_dir.exists():
        for p in sorted(coop_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                st = p.stat()
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or not isinstance(data.get("results"), list):
                continue
            rows = []
            grp_buckets: dict[str, list[int]] = {}
            a3_db_losses = 0
            fw_win_vals: list[float] = []
            fw_loss_vals: list[float] = []
            for r in data["results"]:
                if not isinstance(r, dict):
                    continue
                party = str(r.get("party", "?"))
                games = int(r.get("games") or 0)
                wins = int(r.get("wins") or 0)
                lo, hi = _wilson_interval(wins, games)
                rows.append({
                    "party": party,
                    "games": games,
                    "wins": wins,
                    "win_rate": r.get("win_rate", wins / games if games else 0.0),
                    "lo": lo,
                    "hi": hi,
                    "avg_floor": r.get("avg_floor"),
                    "avg_act": r.get("avg_act"),
                    "dec_per_s": r.get("dec_per_s"),
                    "truncated": r.get("truncated", 0),
                })
                grp = f"{len([m for m in party.split('+') if m])}p"
                gb = grp_buckets.setdefault(grp, [0, 0])
                gb[0] += wins
                gb[1] += games
                for s in (r.get("per_seed") or []):
                    if not isinstance(s, dict):
                        continue
                    won = bool(s.get("win"))
                    if not won and int(s.get("floor") or 0) in (45, 46):
                        a3_db_losses += 1
                    fw = s.get("fight_win_last")
                    if isinstance(fw, (int, float)):
                        (fw_win_vals if won else fw_loss_vals).append(float(fw))
            groups_raw = data.get("groups")
            if isinstance(groups_raw, dict) and groups_raw:
                groups_summary = {
                    str(g): round(float(info.get("win_rate") or 0.0), 4)
                    for g, info in sorted(groups_raw.items())
                    if isinstance(info, dict)
                }
            else:
                groups_summary = {
                    g: round(w / n, 4)
                    for g, (w, n) in sorted(grp_buckets.items())
                    if n > 0
                }
            fw_cal = None
            if fw_win_vals or fw_loss_vals:
                wm = round(sum(fw_win_vals) / len(fw_win_vals), 4) if fw_win_vals else None
                lm = round(sum(fw_loss_vals) / len(fw_loss_vals), 4) if fw_loss_vals else None
                fw_cal = {
                    "win_mean": wm,
                    "loss_mean": lm,
                    "delta": round(wm - lm, 4) if (wm is not None and lm is not None) else None,
                }
            out.append({
                "file": p.relative_to(repo).as_posix(),
                "label": p.stem,
                "format": "coop_baseline",
                "model": data.get("model"),
                "version": data.get("version"),
                "ascension": data.get("ascension"),
                "mode": data.get("mode"),
                "mtime": st.st_mtime,
                "groups": groups_summary,
                "act3_double_boss_losses": a3_db_losses,
                "fight_win_calibration": fw_cal,
                "rows": rows,
            })

    # 2. eval/results/*/*.json (habit_eval.py format)
    res_dir = repo / "eval" / "results"
    if res_dir.exists():
        for p in sorted(res_dir.glob("*/*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                st = p.stat()
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
                continue
            rows = []
            for k, s in data["summary"].items():
                if not isinstance(s, dict):
                    continue
                rows.append({
                    "party": k,
                    "games": s.get("n", 0),
                    "wins": s.get("wins", 0),
                    "win_rate": s.get("win_rate"),
                    "lo": s.get("lo"),
                    "hi": s.get("hi"),
                    "lower_one_sided": s.get("lower_one_sided"),
                    "failures": s.get("failures") or {},
                })
            pol = data.get("policy") or {}
            out.append({
                "file": p.relative_to(repo).as_posix(),
                "label": f"{data.get('panel', p.parent.name)} @ {data.get('tag', p.stem)}",
                "format": "panel",
                "model": pol.get("checkpoint") or pol.get("run") or pol.get("version"),
                "ascension": None,
                "mode": pol.get("mode") or pol.get("kind"),
                "mtime": st.st_mtime,
                "rows": rows,
            })

    out.sort(key=lambda r: r["mtime"], reverse=True)
    return out


# =========================================================================== logs


def list_logs(repo: Path) -> list[dict[str, Any]]:
    runs_dir = repo / "runs"
    if not runs_dir.exists():
        return []
    items: list[Path] = []
    try:
        for p in runs_dir.iterdir():
            if _is_log_file(p):
                items.append(p)
        for p in runs_dir.glob("*/host-logs/*"):
            if _is_log_file(p):
                items.append(p)
    except OSError:
        pass
    out = []
    for p in items:
        try:
            st = p.stat()
            rel = p.relative_to(runs_dir).as_posix()
        except OSError:
            continue
        lower = p.name.lower()
        category = (
            "distill" if "distill" in lower
            else "watchdog" if "watchdog" in lower
            else "ppo" if ("phase2" in lower or lower.startswith("ppo_") or "resume" in lower)
            else "bench" if "bench" in lower
            else "host" if "host-logs" in rel
            else "other"
        )
        out.append({
            "file": rel,
            "display_name": _clean_display_name(rel),
            "category": category,
            "size_bytes": st.st_size,
            "mtime": st.st_mtime,
            "age_s": max(0.0, time.time() - st.st_mtime),
        })
    out.sort(key=lambda r: (r["mtime"], r["size_bytes"]), reverse=True)
    return out


def tail_log(repo: Path, rel_path: str, lines: int = 250) -> dict[str, Any]:
    path = resolve_under(repo / "runs", rel_path)
    if not path.is_file():
        raise FileNotFoundError(f"log not found: {rel_path}")
    if not _is_log_file(path):
        raise PermissionError(f"forbidden: not a log file: {rel_path}")
    st = path.stat()
    content = _tail_text_lines(path, max_lines=lines)
    return {
        "file": rel_path,
        "display_name": _clean_display_name(rel_path),
        "size_bytes": st.st_size,
        "mtime": st.st_mtime,
        "age_s": max(0.0, time.time() - st.st_mtime),
        "lines": content,
    }


def set_control_file(repo: Path, run_name: str, filename: str, present: bool) -> dict[str, Any]:
    if filename not in _ALLOWED_CONTROL_FILES:
        raise ValueError(f"control file not allowed: {filename!r}")
    if not _SAFE_RUN_NAME_RE.match(run_name):
        raise ValueError(f"invalid run name: {run_name!r}")
    run_dir = resolve_under(repo / "runs", run_name)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run not found: {run_name}")
    target = run_dir / filename
    if present:
        target.write_text(f"created by web dashboard at {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n", encoding="utf-8")
    else:
        if target.exists():
            target.unlink()
    return {"run": run_name, "file": filename, "present": target.exists()}
