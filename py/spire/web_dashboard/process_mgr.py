"""Cross-platform process inspection, settings persistence, and training launcher."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import tempfile
from pathlib import Path
from typing import Any

from .data import resolve_under

DEFAULT_WSL_PYTHON = (
    "/home/ashlin/.rocm/runtimes/wheel/release-wheel-multi-arch-10-2-0-9e85cc82c2e62f88/bin/python"
)
_KILLABLE_MARKERS = ("distill_multichar.py", "spire.train", "run_phase2_watchdog.sh")
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CHARS_RE = re.compile(r"^[A-Z,]+$")

_STATUS_LOCK = threading.Lock()
_STATUS_PROBE_LOCK = threading.Lock()
_STATUS_CACHE: tuple[float, dict[str, Any]] | None = None
_STATUS_TTL_S = 3.0


def _is_windows() -> bool:
    return os.name == "nt"


def _win_to_wsl_path(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/mnt/{drive}{rest}"
    return s.replace("\\", "/")


def settings_path(repo: Path) -> Path:
    return repo / "runs" / ".dashboard_settings.json"


def default_settings() -> dict[str, Any]:
    has_wsl = _is_windows() and shutil.which("wsl.exe") is not None
    return {
        "execution_mode": "wsl" if has_wsl else "native",
        "wsl_python": DEFAULT_WSL_PYTHON,
        "wsl_distro": "",
        "poll_interval_ms": 3000,
    }


def load_settings(repo: Path) -> dict[str, Any]:
    base = default_settings()
    p = settings_path(repo)
    if p.exists():
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for k in ("execution_mode", "wsl_python", "wsl_distro", "poll_interval_ms"):
                    if k in saved:
                        base[k] = saved[k]
        except (OSError, json.JSONDecodeError):
            pass
    if not _is_windows():
        base["execution_mode"] = "native"
    elif base["execution_mode"] not in ("wsl", "native"):
        base["execution_mode"] = "wsl"
    try:
        base["poll_interval_ms"] = max(1000, min(60000, int(base["poll_interval_ms"])))
    except (TypeError, ValueError):
        base["poll_interval_ms"] = 3000
    base["wsl_python"] = str(base.get("wsl_python") or DEFAULT_WSL_PYTHON).strip()
    base["wsl_distro"] = str(base.get("wsl_distro") or "").strip()
    return base


def save_settings(repo: Path, payload: dict[str, Any]) -> dict[str, Any]:
    cur = load_settings(repo)
    if "execution_mode" in payload:
        mode = str(payload["execution_mode"]).lower().strip()
        if mode not in ("wsl", "native"):
            raise ValueError("execution_mode must be 'wsl' or 'native'")
        cur["execution_mode"] = mode if _is_windows() else "native"
    if "wsl_python" in payload:
        val = str(payload["wsl_python"]).strip()
        if not val or "\n" in val or "\r" in val:
            raise ValueError("invalid wsl_python path")
        cur["wsl_python"] = val
    if "wsl_distro" in payload:
        val = str(payload["wsl_distro"]).strip()
        if "\n" in val or "\r" in val:
            raise ValueError("invalid wsl_distro")
        cur["wsl_distro"] = val
    if "poll_interval_ms" in payload:
        ms = int(payload["poll_interval_ms"])
        cur["poll_interval_ms"] = max(1000, min(60000, ms))
    p = settings_path(repo)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=p.parent, prefix=p.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(cur, indent=2) + "\n")
        os.replace(tmp, p)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    invalidate_status_cache()
    return cur


def invalidate_status_cache() -> None:
    global _STATUS_CACHE
    with _STATUS_LOCK:
        _STATUS_CACHE = None


def _wsl_cmd(settings: dict[str, Any], sh_command: str) -> list[str]:
    cmd = ["wsl.exe"]
    distro = settings.get("wsl_distro")
    if distro:
        cmd += ["-d", distro]
    cmd += ["--", "sh", "-c", sh_command]
    return cmd


def _parse_ps_and_mem(raw: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
    parts = raw.split("---MEM---", 1)
    ps_text = parts[0]
    mem_text = parts[1] if len(parts) > 1 else ""

    distill: list[dict[str, Any]] = []
    ppo: list[dict[str, Any]] = []
    watchdog: list[dict[str, Any]] = []
    hosts = 0

    for line in ps_text.splitlines()[1:]:
        s = line.strip()
        if not s:
            continue
        cols = s.split(None, 4)
        if len(cols) < 5:
            continue
        pid_s, pcpu, pmem, etime, args = cols
        if "sh -c ps" in args or "grep " in args:
            continue
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        rec = {
            "pid": pid,
            "cpu_pct": float(pcpu) if _is_num(pcpu) else None,
            "mem_pct": float(pmem) if _is_num(pmem) else None,
            "etime": etime,
            "args": args[:240],
        }
        if "run_phase2_watchdog.sh" in args:
            watchdog.append(rec)
        elif "distill_multichar.py" in args:
            distill.append(rec)
        elif "spire.train" in args and "web_dashboard" not in args:
            ppo.append(rec)
        elif "SpireHost.dll" in args or "SpireHost.exe" in args:
            hosts += 1

    mem_info = None
    for line in mem_text.splitlines():
        if line.startswith("Mem:"):
            toks = line.split()
            if len(toks) >= 7:
                try:
                    total_mb = int(toks[1])
                    used_mb = int(toks[2])
                    avail_mb = int(toks[6])
                    mem_info = {
                        "total_mb": total_mb,
                        "used_mb": used_mb,
                        "avail_mb": avail_mb,
                        "used_pct": round(100.0 * used_mb / max(1, total_mb), 1),
                    }
                except ValueError:
                    pass
    return {"distill": distill, "ppo": ppo, "watchdog": watchdog, "hosts": hosts}, mem_info


def _is_num(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def get_system_status(repo: Path, settings: dict[str, Any], force: bool = False) -> dict[str, Any]:
    global _STATUS_CACHE
    now = time.time()
    with _STATUS_LOCK:
        if not force and _STATUS_CACHE is not None and (now - _STATUS_CACHE[0]) < _STATUS_TTL_S:
            return _STATUS_CACHE[1]
    with _STATUS_PROBE_LOCK:
        now = time.time()
        with _STATUS_LOCK:
            if not force and _STATUS_CACHE is not None and (now - _STATUS_CACHE[0]) < _STATUS_TTL_S:
                return _STATUS_CACHE[1]
        disk = None
        try:
            usage = shutil.disk_usage(repo)
            disk = {
                "total_gb": round(usage.total / (1024 ** 3), 1),
                "used_gb": round(usage.used / (1024 ** 3), 1),
                "free_gb": round(usage.free / (1024 ** 3), 1),
                "used_pct": round(100.0 * usage.used / max(1, usage.total), 1),
            }
        except OSError:
            pass

        procs: dict[str, Any] = {"distill": [], "ppo": [], "watchdog": [], "hosts": 0}
        mem_info = None
        probe_error = None
        use_wsl = _is_windows() and settings.get("execution_mode") == "wsl"

        if use_wsl:
            try:
                cmd = _wsl_cmd(settings, "ps -eo pid,pcpu,pmem,etime,args; echo '---MEM---'; free -m")
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=4.0)
                procs, mem_info = _parse_ps_and_mem(out)
            except Exception as exc:
                probe_error = f"WSL probe unavailable: {exc.__class__.__name__}"
        elif not _is_windows():
            try:
                out = subprocess.check_output(
                    ["sh", "-c", "ps -eo pid,pcpu,pmem,etime,args; echo '---MEM---'; free -m"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=4.0,
                )
                procs, mem_info = _parse_ps_and_mem(out)
            except Exception as exc:
                probe_error = f"Process probe failed: {exc.__class__.__name__}"
        else:
            try:
                out = subprocess.check_output(["tasklist", "/FO", "CSV", "/NH"], text=True, timeout=3.0)
                hosts = sum(1 for ln in out.splitlines() if "SpireHost.exe" in ln)
                procs["hosts"] = hosts
            except Exception:
                pass

        if procs["distill"]:
            state = "distilling"
        elif procs["ppo"]:
            state = "training_ppo"
        elif procs["watchdog"]:
            state = "watchdog_waiting"
        else:
            state = "idle"

        finished_at = time.time()
        status = {
            "state": state,
            "execution_mode": settings.get("execution_mode"),
            "platform": "windows" if _is_windows() else "posix",
            "processes": procs,
            "memory": mem_info,
            "disk": disk,
            "probe_error": probe_error,
            "checked_at": finished_at,
        }
        with _STATUS_LOCK:
            _STATUS_CACHE = (finished_at, status)
        return status


# =========================================================================== launch & kill


def _timestamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _spawn_detached(settings: dict[str, Any], cwd: Path, cmd_args: list[str],
                    log_path: Path, env_extra: dict[str, str] | None = None) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    use_wsl = _is_windows() and settings.get("execution_mode") == "wsl"

    if use_wsl:
        wsl_cwd = _win_to_wsl_path(cwd)
        wsl_log = _win_to_wsl_path(log_path)
        env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in (env_extra or {}).items())
        full_cmd = " ".join(shlex.quote(a) for a in cmd_args)
        if env_prefix:
            full_cmd = f"{env_prefix} {full_cmd}"
        inner = (
            f"cd {shlex.quote(wsl_cwd)} && "
            f"exec setsid {full_cmd} </dev/null >>{shlex.quote(wsl_log)} 2>&1"
        )
        cflags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
        proc = subprocess.Popen(
            _wsl_cmd(settings, inner),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=cflags,
            close_fds=True,
        )
        return proc.pid, full_cmd

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    log_fh = log_path.open("ab")
    try:
        kwargs: dict[str, Any] = {
            "cwd": str(cwd),
            "stdin": subprocess.DEVNULL,
            "stdout": log_fh,
            "stderr": subprocess.STDOUT,
            "env": env,
            "close_fds": True,
        }
        if _is_windows():
            kwargs["creationflags"] = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                | getattr(subprocess, "DETACHED_PROCESS", 0)
            )
        else:
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd_args, **kwargs)
    finally:
        log_fh.close()
    if not _is_windows():
        threading.Thread(target=proc.wait, daemon=True, name=f"reap-{proc.pid}").start()
    return proc.pid, " ".join(cmd_args)


def _python_exe(settings: dict[str, Any]) -> str:
    if _is_windows() and settings.get("execution_mode") == "wsl":
        return settings.get("wsl_python") or DEFAULT_WSL_PYTHON
    return sys.executable


def launch_ppo(repo: Path, settings: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    config_name = str(params.get("config") or "").strip()
    if not config_name.endswith(".json") or not _SAFE_NAME_RE.match(config_name):
        raise ValueError("config must be a valid .json filename in py/configs/runs/")
    cfg_path = resolve_under(repo / "py" / "configs" / "runs", config_name)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config not found: {config_name}")

    try:
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        run_name = str(cfg_data.get("run_name") or cfg_path.stem)
    except (OSError, json.JSONDecodeError):
        run_name = cfg_path.stem
    safe_run = re.sub(r"[^A-Za-z0-9._-]", "_", run_name)

    cmd = [_python_exe(settings), "-B", "-u", "-m", "spire.train", "--config", f"configs/runs/{config_name}"]
    if params.get("resume"):
        cmd.append("--resume")
    resume_from = str(params.get("resume_from") or "").strip()
    if resume_from:
        rf_path = resolve_under(repo, resume_from)
        if not rf_path.is_file():
            raise FileNotFoundError(f"resume_from checkpoint not found: {resume_from}")
        if _is_windows() and settings.get("execution_mode") == "wsl":
            cmd += ["--resume-from", _win_to_wsl_path(rf_path)]
        else:
            cmd += ["--resume-from", str(rf_path)]

    if params.get("duration") not in (None, ""):
        dur = float(params["duration"])
        if not math.isfinite(dur) or dur <= 0:
            raise ValueError("duration must be finite and > 0")
        cmd += ["--duration", str(dur)]
    if params.get("max_updates") not in (None, ""):
        mu = int(params["max_updates"])
        if mu <= 0:
            raise ValueError("max_updates must be > 0")
        cmd += ["--max-updates", str(mu)]

    log_name = f"ppo_{safe_run}_{_timestamp()}.log"
    log_path = repo / "runs" / log_name
    env_extra = {"SPIRE_GPU_LOCK": "1"} if params.get("gpu_lock", True) else {}

    pid, cmd_str = _spawn_detached(settings, repo / "py", cmd, log_path, env_extra)
    invalidate_status_cache()
    return {"pid": pid, "log_file": log_name, "command": cmd_str, "run_name": run_name}


def build_distill_args(repo: Path, settings: dict[str, Any], params: dict[str, Any]) -> list[str]:
    cmd = [_python_exe(settings), "-u", "scripts/distill_multichar.py"]
    use_wsl = _is_windows() and settings.get("execution_mode") == "wsl"

    out_rel = str(params.get("out") or "checkpoints/coop/coop_multichar_v2_stage1.pt").strip()
    out_path = resolve_under(repo, out_rel)
    rel_norm = out_rel.replace("\\", "/").lstrip("/")
    if not (rel_norm.startswith("checkpoints/") or rel_norm.startswith("runs/")) or not rel_norm.endswith(".pt"):
        raise ValueError("distill output must be a .pt file under checkpoints/ or runs/")
    cmd += ["--out", _win_to_wsl_path(out_path) if use_wsl else str(out_path)]

    cfg_name = str(params.get("config") or "").strip()
    if cfg_name:
        if not cfg_name.endswith(".json") or not _SAFE_NAME_RE.match(cfg_name):
            raise ValueError("invalid config filename")
        cfg_path = resolve_under(repo / "py" / "configs" / "runs", cfg_name)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"config not found: {cfg_name}")
        cmd += ["--config", f"configs/runs/{cfg_name}"]

    chars = str(params.get("chars") or "IRONCLAD,SILENT,DEFECT,REGENT,NECROBINDER").strip().upper()
    if not _CHARS_RE.match(chars):
        raise ValueError("chars must be comma-separated uppercase character names")
    cmd += ["--chars", chars]

    int_fields = (
        ("ascension", "--ascension", 0, 20),
        ("hosts", "--hosts", 1, 128),
        ("iters", "--iters", 1, 1000000),
        ("batch_size", "--batch-size", 8, 8192),
        ("collect_size", "--collect-size", 0, 8192),
        ("grad_steps", "--grad-steps", 1, 32),
        ("replay_per_char", "--replay-per-char", 100, 1000000),
        ("warmup", "--warmup", 0, 100000),
        ("log_every", "--log-every", 1, 10000),
        ("save_every", "--save-every", 0, 100000),
    )
    for key, flag, lo, hi in int_fields:
        if params.get(key) not in (None, ""):
            val = int(params[key])
            if val < lo or val > hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
            cmd += [flag, str(val)]

    float_fields = (
        ("lr", "--lr", 1e-8, 1.0),
        ("min_lr", "--min-lr", 0.0, 1.0),
        ("ema_decay", "--ema-decay", 0.0, 0.99999),
        ("teacher_prob", "--teacher-prob", 0.0, 1.0),
        ("teacher_prob_end", "--teacher-prob-end", 0.0, 1.0),
    )
    for key, flag, lo, hi in float_fields:
        if params.get(key) not in (None, ""):
            val = float(params[key])
            if not math.isfinite(val) or val < lo or val > hi:
                raise ValueError(f"{key} must be finite and between {lo} and {hi}")
            cmd += [flag, str(val)]

    if params.get("resume"):
        cmd.append("--resume")
    return cmd


def launch_distill(repo: Path, settings: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    cmd = build_distill_args(repo, settings, params)
    log_name = f"distill_{_timestamp()}.log"
    log_path = repo / "runs" / log_name
    env_extra = {"SPIRE_GPU_LOCK": "1"} if params.get("gpu_lock", True) else {}
    pid, cmd_str = _spawn_detached(settings, repo / "py", cmd, log_path, env_extra)
    invalidate_status_cache()
    return {"pid": pid, "log_file": log_name, "command": cmd_str}


def _is_killable_cmdline(cmdline: str) -> bool:
    if not cmdline or "web_dashboard" in cmdline or "sh -c ps" in cmdline or "grep " in cmdline:
        return False
    return any(m in cmdline for m in _KILLABLE_MARKERS)


def kill_process(settings: dict[str, Any], pid: int, force: bool = False) -> dict[str, Any]:
    pid_i = int(pid)
    if pid_i <= 1:
        raise ValueError("refusing to signal invalid PID")
    sig_name = "KILL" if force else "TERM"
    use_wsl = _is_windows() and settings.get("execution_mode") == "wsl"

    if use_wsl:
        try:
            check_out = subprocess.check_output(
                _wsl_cmd(settings, f"ps -p {pid_i} -o args="),
                text=True,
                timeout=4.0,
            ).strip()
        except subprocess.CalledProcessError as exc:
            raise FileNotFoundError(f"PID {pid_i} not found") from exc
        if not _is_killable_cmdline(check_out):
            raise PermissionError(f"PID {pid_i} is not a recognized training process")
        try:
            subprocess.check_call(_wsl_cmd(settings, f"kill -{sig_name} {pid_i}"), timeout=4.0)
        except subprocess.CalledProcessError as exc:
            raise FileNotFoundError(f"PID {pid_i} exited before signal") from exc
        invalidate_status_cache()
        return {"pid": pid_i, "signal": sig_name, "ok": True}

    if not _is_windows():
        try:
            check_out = subprocess.check_output(
                ["ps", "-p", str(pid_i), "-o", "args="],
                text=True,
                timeout=4.0,
            ).strip()
        except subprocess.CalledProcessError as exc:
            raise FileNotFoundError(f"PID {pid_i} not found") from exc
        if not _is_killable_cmdline(check_out):
            raise PermissionError(f"PID {pid_i} is not a recognized training process")
        sig = signal.SIGKILL if force else signal.SIGTERM
        try:
            os.kill(pid_i, sig)
        except ProcessLookupError as exc:
            raise FileNotFoundError(f"PID {pid_i} exited before signal") from exc
        invalidate_status_cache()
        return {"pid": pid_i, "signal": sig_name, "ok": True}

    raise RuntimeError("Stopping native Windows PIDs is not supported; use the STOP file for PPO runs.")
