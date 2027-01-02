#!/usr/bin/env python3
"""Read-only live console monitor for SpireNet Phase 2 PPO training.

Safe to open or close at any time — never touches or interrupts training.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path("/mnt/c/Users/ashlin/OneDrive/Documents/STS2RLModel")
RUNS_DIR = REPO / "runs"
DEFAULT_RUN_NAME = "coop-multichar-v3-moe8"
RUN_NAME = DEFAULT_RUN_NAME
RUN_DIR = RUNS_DIR / RUN_NAME
METRICS = RUN_DIR / "metrics.jsonl"
ERRORS = RUN_DIR / "errors.jsonl"
CKPT = RUN_DIR / "ckpt" / "latest.pt"


def _set_run(run_name: str) -> None:
    global RUN_NAME, RUN_DIR, METRICS, ERRORS, CKPT
    RUN_NAME = run_name
    RUN_DIR = RUNS_DIR / run_name
    METRICS = RUN_DIR / "metrics.jsonl"
    ERRORS = RUN_DIR / "errors.jsonl"
    CKPT = RUN_DIR / "ckpt" / "latest.pt"


def _fmt(v, spec=".1f", fallback="-"):
    if v is None:
        return fallback
    try:
        return format(v, spec)
    except (TypeError, ValueError):
        return fallback


def _ts(epoch_s):
    if not epoch_s:
        return "--:--:--"
    return dt.datetime.fromtimestamp(epoch_s).strftime("%H:%M:%S")


def _tail_jsonl(path: pathlib.Path, max_bytes: int = 2_500_000):
    if not path.exists():
        return []
    size = path.stat().st_size
    with path.open("rb") as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
            f.readline()  # discard partial first line
        raw = f.read()
    out = []
    for line in raw.decode("utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def _proc_status():
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,ppid,args"], text=True, stderr=subprocess.DEVNULL)
    except Exception:
        return [], [], 0, 0, 0
    wd, tr = [], []
    host_rows = []
    for line in out.splitlines():
        if "grep" in line:
            continue
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, ppid, cmd = parts
        if "run_phase2_watchdog.sh" in cmd:
            wd.append(pid)
        elif "spire.train" in cmd:
            tr.append(pid)
        elif "SpireHost.dll" in cmd:
            host_rows.append((pid, ppid))
    tr_set = set(tr)
    host_pids = {pid for pid, _ in host_rows}
    parent_by_pid = dict(host_rows)
    direct = 0
    forks = 0
    orphans = 0
    for pid, ppid in host_rows:
        if ppid in tr_set:
            direct += 1
        elif ppid in host_pids:
            cur = ppid
            seen = {pid}
            is_fork = False
            while cur in parent_by_pid and cur not in seen:
                seen.add(cur)
                nxt = parent_by_pid[cur]
                if nxt in tr_set:
                    is_fork = True
                    break
                cur = nxt
            if is_fork:
                forks += 1
            else:
                orphans += 1
        else:
            orphans += 1
    return wd, tr, direct, forks, orphans


def _mem_disk():
    mem_str = "-"
    try:
        out = subprocess.check_output(["free", "-h"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                mem_str = f"{parts[2]} used / {parts[1]} ({parts[6]} avail)"
    except Exception:
        pass
    disk_str = "-"
    try:
        st = os.statvfs("/mnt/c")
        free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
        disk_str = f"{free_gb:.1f} GB free on C:"
    except Exception:
        pass
    return mem_str, disk_str


def _latest_log_lines(pattern: str, n: int = 3):
    files = sorted(RUNS_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return "(none)", []
    f = files[0]
    try:
        lines = f.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return f.name, []
    return f.name, lines[-n:]


def _expected_hosts() -> int:
    cfg_path = RUN_DIR / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        actors = int((cfg.get("actor") or {}).get("actors", 1))
        envs = int((cfg.get("hosts") or {}).get("envs_per_actor", 44))
        return max(1, actors * envs)
    except Exception:
        return 44


def render(clear: bool = True):
    wd, tr, hosts_direct, hosts_fork, hosts_orphan = _proc_status()
    expected_hosts = _expected_hosts()
    host_extras = []
    if hosts_fork:
        host_extras.append(f"+{hosts_fork} fork")
    if hosts_orphan:
        host_extras.append(f"{hosts_orphan} orphan")
    host_str = f"{hosts_direct}/{expected_hosts}" + (f" ({', '.join(host_extras)})" if host_extras else "")
    mem_str, disk_str = _mem_disk()
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    ckpt_str = "missing"
    if CKPT.exists():
        st = CKPT.stat()
        age_s = max(0, int(time.time() - st.st_mtime))
        ckpt_str = f"{st.st_size / (1024*1024):.0f} MB, saved {age_s}s ago ({_ts(st.st_mtime)})"

    err_n = 0
    if ERRORS.exists():
        try:
            err_n = sum(1 for ln in ERRORS.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
        except Exception:
            pass

    recs = _tail_jsonl(METRICS)
    learners = [r for r in recs if r.get("kind") == "learner"][-8:]
    trains = [r for r in recs if r.get("kind") == "train"][-6:]
    events = [r for r in recs if r.get("kind") == "event" and r.get("what") in (
        "start", "learner_ready", "actor_restart", "learner_error", "fatal", "stop"
    )][-4:]

    wd_name, wd_lines = _latest_log_lines("phase2_watchdog_*.log", 2)
    run_name, run_lines = _latest_log_lines("phase2_resume_*.log", 3)

    lines = []
    lines.append("=" * 88)
    lines.append(f"  SpireNet Co-op PPO Live Monitor ({RUN_NAME}, read-only)   {now}")
    lines.append("=" * 88)
    state = "RUNNING" if tr else ("WATCHDOG WAITING" if wd else "STOPPED")
    lines.append(f"  State:     {state} | watchdog PID: {','.join(wd) or '-'} | train PID: {','.join(tr) or '-'} | SpireHost: {host_str}")
    lines.append(f"  Resources: RAM {mem_str} | {disk_str}")
    lines.append(f"  Checkpoint: {ckpt_str} | errors.jsonl: {err_n} entries")
    lines.append(f"  STOP file:  {'PRESENT' if (RUN_DIR / 'STOP').exists() else 'absent'}")
    lines.append("")
    lines.append("  --- Recent Learner Updates ---")
    lines.append("  TIME      UPD   DECISIONS    SPS   T_TR   WAIT      EV  LOSS_V LOSS_WIN     KL    VRAM")
    if learners:
        for r in learners:
            lines.append(
                f"  {_ts(r.get('t'))}  "
                f"{_fmt(r.get('updates'), 'd'):>4}  "
                f"{_fmt(r.get('decisions'), 'd'):>10}  "
                f"{_fmt(r.get('samples_per_s'), '.1f'):>5}  "
                f"{_fmt(r.get('time_train'), '.1f'):>5}s  "
                f"{_fmt(r.get('wait_s'), '.1f'):>5}s  "
                f"{_fmt(r.get('explained_variance'), '.3f'):>6}  "
                f"{_fmt(r.get('loss_v'), '.3f'):>6}  "
                f"{_fmt(r.get('loss_win'), '.3f'):>7}  "
                f"{_fmt(r.get('approx_kl'), '.4f'):>6}  "
                f"{_fmt(r.get('cuda_mem_mb'), '.0f'):>5}M"
            )
    else:
        lines.append("  (no learner updates in tail yet)")

    lines.append("")
    lines.append("  --- Recent Actor / Latency Ticks (watch HOST_P99 for PC freezes) ---")
    lines.append("  TIME      UPD    DPS  INF_P50  INF_P99  HOST_P99  ALIVE  GAMES")
    if trains:
        for r in trains:
            host_p99 = r.get("host_latency_ms_p99")
            flag = "  [!]" if isinstance(host_p99, (int, float)) and host_p99 >= 500 else ""
            lines.append(
                f"  {_ts(r.get('t'))}  "
                f"{_fmt(r.get('updates'), 'd'):>4}  "
                f"{_fmt(r.get('decisions_per_s'), '.1f'):>5}  "
                f"{_fmt(r.get('infer_ms_p50'), '.1f'):>7}  "
                f"{_fmt(r.get('infer_ms_p99'), '.1f'):>7}  "
                f"{_fmt(host_p99, '.1f'):>8}  "
                f"{_fmt(r.get('envs_alive'), 'd'):>5}  "
                f"{_fmt(r.get('games'), 'd'):>5}{flag}"
            )
    else:
        lines.append("  (no train ticks in tail yet)")

    lines.append("")
    lines.append("  --- Recent Events ---")
    for e in events:
        what = e.get("what", "")
        extra = ""
        if what == "learner_ready":
            extra = f"ver={e.get('version')} pid={e.get('pid')}"
        elif what == "start":
            extra = f"top={e.get('topology')} actors={e.get('actors')} envs={e.get('envs_per_actor')}"
        elif what == "actor_restart":
            extra = f"slot={e.get('slot')} reason={e.get('reason')}"
        elif what in ("learner_error", "fatal", "stop"):
            extra = str(e.get("error") or e.get("reason") or "")[:65].replace("\n", " ")
        lines.append(f"  {_ts(e.get('t'))}  {what:<14} {extra}")

    lines.append("")
    lines.append(f"  --- Watchdog ({wd_name}) ---")
    for ln in wd_lines:
        lines.append("  " + ln[:86])
    lines.append(f"  --- Latest Output ({run_name}) ---")
    for ln in run_lines:
        lines.append("  " + ln[:86])
    lines.append("")
    lines.append("  Close window or press Ctrl+C anytime (read-only viewer, training keeps running).")

    if clear:
        sys.stdout.write("\033[2J\033[H")
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=DEFAULT_RUN_NAME)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    _set_run(args.run)
    if args.once:
        render(clear=False)
        return
    try:
        while True:
            render(clear=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nViewer closed. Training continues running in the background.")


if __name__ == "__main__":
    main()
