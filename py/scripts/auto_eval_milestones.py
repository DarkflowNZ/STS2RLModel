"""Auto-eval milestone watcher for SpireNet co-op training runs.

Polls ``runs/<run>/metrics.jsonl`` (no torch load required until a milestone fires), runs
``eval_coop_suite.py`` when the run crosses a target version, and appends an
``analyze_coop_eval.py`` Markdown report diffed against ``--baseline`` to
``runs/<run>/milestone_evals.md``.

Usage (from ``py/``):
    python scripts/auto_eval_milestones.py --run coop-multichar-v3-moe8 \\
        --milestones 1225,1375,1525 \\
        --baseline ../checkpoints/coop/v3_moe8_v1074_baseline.json \\
        --device cpu --parallel 6
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY_DIR = ROOT / "py"
RUNS_DIR = Path(os.environ.get("SPIRE_RUN_ROOT", str(ROOT / "runs")))


def latest_run_version(run_dir: Path, *, checkpoint_only: bool = False) -> int | None:
    metrics = run_dir / "metrics.jsonl"
    if not metrics.exists():
        return None
    with open(metrics, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 4_000_000))
        lines = f.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines):
        if '"version"' not in line:
            continue
        if checkpoint_only and '"checkpoint"' not in line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if checkpoint_only and row.get("kind") != "checkpoint":
            continue
        ver = row.get("version")
        if isinstance(ver, int):
            return ver
    return None


def latest_checkpoint_version(run_dir: Path) -> int | None:
    return latest_run_version(run_dir, checkpoint_only=True)


def completed_milestones(out_dir: Path, run_name: str) -> set[int]:
    """Return milestone versions already saved as ``eval_<run_name>_v<N>.json`` in ``out_dir``."""
    if not out_dir.exists():
        return set()
    safe_run = re.escape(run_name)
    pat = re.compile(rf"^eval_{safe_run}_v(\d+)\.json$")
    done: set[int] = set()
    for p in out_dir.iterdir():
        m = pat.match(p.name)
        if m:
            done.add(int(m.group(1)))
    return done


def next_due_milestone(version: int, milestones: list[int], completed: set[int]) -> int | None:
    """Return the highest milestone ``<= version`` not yet in ``completed`` (so skipped ones don't pile up)."""
    due = [m for m in milestones if m <= version and m not in completed]
    return max(due) if due else None


def parse_milestones(spec: str) -> list[int]:
    out = sorted({int(x.strip()) for x in spec.split(",") if x.strip()})
    if not out or any(m <= 0 for m in out):
        raise ValueError(f"invalid milestones spec: {spec!r}")
    return out


def build_milestones(*, milestones_spec: str | None, every: int | None, start: int | None, version: int) -> list[int]:
    if milestones_spec:
        return parse_milestones(milestones_spec)
    if every and every > 0:
        base = start if start is not None else every
        if version < base:
            return [base]
        k = (version - base) // every
        return [base + i * every for i in range(k + 2)]
    raise ValueError("specify --milestones or --every")


def _extract_overall_wr(report_data: dict) -> float | None:
    if not isinstance(report_data, dict):
        return None
    summary = report_data.get("summary")
    if isinstance(summary, dict) and summary.get("games"):
        g = int(summary["games"])
        if g > 0 and "wins" in summary:
            return float(summary["wins"]) / g
    results = report_data.get("results")
    if isinstance(results, dict):
        tot_g = 0
        tot_w = 0
        for v in results.values():
            if isinstance(v, dict) and int(v.get("games", 0) or 0) > 0:
                tot_g += int(v["games"])
                tot_w += int(v.get("wins", 0) or 0)
        if tot_g > 0:
            return tot_w / tot_g
    games = report_data.get("games")
    if isinstance(games, list) and games:
        w = sum(1 for g in games if isinstance(g, dict) and g.get("win") is True)
        return w / len(games)
    return None


def _update_best_and_alert(run_dir: Path, ckpt: Path, milestone: int, ckpt_ver: int | str, report_data: dict) -> None:
    import shutil
    wr = _extract_overall_wr(report_data)
    if wr is None:
        return
    ckpt_dir = run_dir / "ckpt"
    best_json = ckpt_dir / "best.json"
    best_pt = ckpt_dir / "best.pt"
    prev_wr = -1.0
    prev_ver: int | str | None = None
    if best_json.exists():
        try:
            prev = json.loads(best_json.read_text(encoding="utf-8"))
            prev_wr = float(prev.get("win_rate", -1.0))
            prev_ver = prev.get("version")
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            prev_wr = -1.0
    if wr > prev_wr:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        tmp_pt = ckpt_dir / "best.pt.tmp"
        shutil.copy2(ckpt, tmp_pt)
        os.replace(tmp_pt, best_pt)
        tmp_j = ckpt_dir / "best.json.tmp"
        tmp_j.write_text(json.dumps({
            "milestone": int(milestone),
            "version": ckpt_ver,
            "win_rate": round(float(wr), 6),
            "ckpt": str(ckpt),
            "t": time.time(),
        }, indent=2), encoding="utf-8")
        os.replace(tmp_j, best_json)
    elif prev_wr >= 0.0 and (prev_wr - wr) > 0.05:
        alert_path = run_dir / "REGRESSION_ALERT.json"
        tmp_a = run_dir / "REGRESSION_ALERT.json.tmp"
        tmp_a.write_text(json.dumps({
            "milestone": int(milestone),
            "version": ckpt_ver,
            "win_rate": round(float(wr), 6),
            "best_win_rate": round(float(prev_wr), 6),
            "best_version": prev_ver,
            "drop": round(float(prev_wr - wr), 6),
            "t": time.time(),
        }, indent=2), encoding="utf-8")
        os.replace(tmp_a, alert_path)


def run_milestone_eval(
    *,
    run_name: str,
    milestone: int,
    run_dir: Path,
    out_dir: Path,
    baseline: Path | None,
    device: str,
    solo_games: int,
    coop_games: int,
    parallel: int,
    seed_base: int,
    ascension: int,
    dry_run: bool = False,
    stream: bool = False,
) -> tuple[bool, str]:
    milestone_ckpt = run_dir / "ckpt" / f"u{milestone:06d}.pt"
    ckpt = milestone_ckpt if milestone_ckpt.exists() else (run_dir / "ckpt" / "latest.pt")
    out_json = out_dir / f"eval_{run_name}_v{milestone}.json"
    eval_cmd = [
        sys.executable,
        str(PY_DIR / "scripts" / "eval_coop_suite.py"),
        "--checkpoint", str(ckpt),
        "--out", str(out_json),
        "--device", device,
        "--solo-games", str(solo_games),
        "--coop-games", str(coop_games),
        "--parallel", str(parallel),
        "--seed-base", str(seed_base),
        "--ascension", str(ascension),
    ]
    if baseline is not None:
        eval_cmd += ["--baseline", str(baseline)]
    analyze_cmd = [sys.executable, str(PY_DIR / "scripts" / "analyze_coop_eval.py"), str(out_json)]
    if baseline is not None:
        analyze_cmd += ["--baseline", str(baseline)]

    if dry_run:
        return True, f"DRY RUN due=v{milestone}\n  eval: {' '.join(eval_cmd)}\n  analyze: {' '.join(analyze_cmd)}"

    if not ckpt.exists():
        return False, f"checkpoint missing: {ckpt}"

    out_dir.mkdir(parents=True, exist_ok=True)
    if stream:
        proc = subprocess.run(eval_cmd, cwd=str(PY_DIR))
        if proc.returncode != 0:
            return False, f"eval_coop_suite failed (rc={proc.returncode})"
    else:
        proc = subprocess.run(eval_cmd, capture_output=True, text=True, cwd=str(PY_DIR))
        if proc.returncode != 0:
            return False, f"eval_coop_suite failed (rc={proc.returncode}): {proc.stderr[-1000:]}"

    ckpt_ver: int | str = "?"
    report_data: dict = {}
    try:
        report_data = json.loads(out_json.read_text(encoding="utf-8"))
        ckpt_ver = report_data.get("version", "?")
    except Exception:
        pass
    if report_data:
        try:
            _update_best_and_alert(run_dir, ckpt, milestone, ckpt_ver, report_data)
        except Exception:
            pass

    aproc = subprocess.run(analyze_cmd, capture_output=True, text=True, cwd=str(PY_DIR))
    report_md = aproc.stdout.strip() if aproc.returncode == 0 else f"(analyze failed rc={aproc.returncode})"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    md_path = run_dir / "milestone_evals.md"
    section = f"\n\n---\n\n<!-- milestone v{milestone} (ckpt v{ckpt_ver}) @ {stamp} -->\n\n{report_md}\n"
    with open(md_path, "a", encoding="utf-8") as f:
        f.write(section)
    return True, f"Saved {out_json} (ckpt v{ckpt_ver}) and appended report to {md_path}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="coop-multichar-v3-moe8")
    ap.add_argument("--run-dir", type=Path, default=None)
    ap.add_argument("--milestones", default="1850,2100,2350")
    ap.add_argument("--every", type=int, default=None)
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--baseline", type=Path, default=ROOT / "checkpoints" / "coop" / "v3_moe8_v1074_baseline.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "coop")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--solo-games", type=int, default=32)
    ap.add_argument("--coop-games", type=int, default=12)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--interval", type=float, default=300.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-checkpoint", action="store_true")
    args = ap.parse_args(argv)

    run_dir = args.run_dir or (RUNS_DIR / args.run)
    baseline = args.baseline if (args.baseline and args.baseline.exists()) else None
    ms_spec = None if args.every else args.milestones

    while True:
        ver = latest_checkpoint_version(run_dir) if args.require_checkpoint else latest_run_version(run_dir)
        if ver is None:
            if args.check_only:
                print(f"[{args.run}] no version found in {run_dir / 'metrics.jsonl'}", file=sys.stderr, flush=True)
                return 2
            print(f"[{args.run}] no version found in {run_dir / 'metrics.jsonl'}", flush=True)
        else:
            milestones = build_milestones(milestones_spec=ms_spec, every=args.every, start=args.start, version=ver)
            done = completed_milestones(args.out_dir, args.run)
            due = next_due_milestone(ver, milestones, done)
            if args.check_only:
                if due is None:
                    print(f"[{args.run}] v{ver}: no milestone due (done={sorted(done)})", file=sys.stderr, flush=True)
                    return 2
                print(due, flush=True)
                return 0
            if due is None:
                print(f"[{args.run}] v{ver}: no milestone due (done={sorted(done)})", flush=True)
            else:
                ok, msg = run_milestone_eval(
                    run_name=args.run,
                    milestone=due,
                    run_dir=run_dir,
                    out_dir=args.out_dir,
                    baseline=baseline,
                    device=args.device,
                    solo_games=args.solo_games,
                    coop_games=args.coop_games,
                    parallel=args.parallel,
                    seed_base=args.seed_base,
                    ascension=args.ascension,
                    dry_run=args.dry_run,
                    stream=args.stream,
                )
                print(msg, flush=True)
                if not ok and args.once:
                    return 1
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
