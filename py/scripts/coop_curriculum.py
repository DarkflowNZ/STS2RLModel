"""Adaptive co-op sampling curriculum for multi-character runs (e.g. ``coop-multichar-v2``).

Reads the newest ``"kind": "train"`` row of ``runs/<run>/metrics.jsonl`` and rebalances lineup
weights *within each seat-count group* (1p, 2p, 3p, 4p) inversely with recent win rate so weaker
characters and pairings receive more training budget without distorting the overall seat-count mix.
Optionally ramps ``lineup_ascensions`` from A5 -> A10 once A5 win rate crosses ``--a10-ramp-wr``.

Usage (from ``py/``)::

    python -B scripts/coop_curriculum.py --run coop-multichar-v2 --once --dry-run
    python -B scripts/coop_curriculum.py --run coop-multichar-v2 --once
    python -B scripts/coop_curriculum.py --run coop-multichar-v2 --interval 1200
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

RUNS = Path(os.environ.get("SPIRE_RUN_ROOT", "../runs"))


def newest_train_row(path: Path) -> dict[str, Any] | None:
    """Read the newest ``"kind": "train"`` JSONL row from the tail of ``path``."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - 8_000_000))
        lines = f.read().decode("utf-8", "replace").splitlines()
    for line in reversed(lines):
        if '"kind": "train"' in line:
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def _lineup_winrate(lineup: str, outcomes: dict[str, Any], *, min_games: int) -> tuple[float | None, int, str]:
    """Return ``(win_rate, n, label)`` preferring A10 when ``n >= min_games``, else pooled across ascensions."""
    a10 = outcomes.get(f"{lineup}|A10")
    if isinstance(a10, dict) and int(a10.get("n", 0)) >= min_games and a10.get("win_rate") is not None:
        return float(a10["win_rate"]), int(a10["n"]), "A10"
    total_n = 0
    total_w = 0.0
    prefix = f"{lineup}|A"
    for k, v in outcomes.items():
        if k.startswith(prefix) and isinstance(v, dict):
            wr_raw = v.get("win_rate")
            if wr_raw is None:
                continue
            n = int(v.get("n", 0))
            total_n += n
            total_w += float(wr_raw) * n
    if total_n >= min_games:
        return total_w / total_n, total_n, "all"
    return None, total_n, "low"


def _clamp_renorm(base_ws: list[float], raw_mults: list[float], *, min_mult: float, max_mult: float) -> list[float]:
    """Normalize ``base_ws * raw_mults`` to preserve ``sum(base_ws)`` while keeping ratios in ``[min_mult, max_mult]``."""
    group_sum = sum(base_ws)
    if group_sum <= 0.0 or not base_ws:
        return list(base_ws)
    # Initial proportional weights
    unclamped = [w * m for w, m in zip(base_ws, raw_mults)]
    u_sum = sum(unclamped)
    if u_sum <= 0.0:
        return list(base_ws)
    # Water-filling clamp so ratios stay inside [min_mult, max_mult] and sum == group_sum exactly.
    lo = [w * min_mult for w in base_ws]
    hi = [w * max_mult for w in base_ws]
    fixed: dict[int, float] = {}
    free = set(range(len(base_ws)))
    for _ in range(len(base_ws) + 1):
        rem_target = group_sum - sum(fixed.values())
        rem_raw = sum(unclamped[i] for i in free)
        if not free or rem_raw <= 0.0:
            break
        s = rem_target / rem_raw
        changed = False
        for i in list(free):
            val = unclamped[i] * s
            if val < lo[i]:
                fixed[i] = lo[i]
                free.remove(i)
                changed = True
            elif val > hi[i]:
                fixed[i] = hi[i]
                free.remove(i)
                changed = True
        if not changed:
            break
    out = [0.0] * len(base_ws)
    rem_target = group_sum - sum(fixed.values())
    rem_raw = sum(unclamped[i] for i in free)
    s = (rem_target / rem_raw) if (free and rem_raw > 0.0) else 0.0
    for i in range(len(base_ws)):
        out[i] = fixed[i] if i in fixed else unclamped[i] * s
    return out


def _base_lineup_weights(run_dir: Path) -> dict[str, float] | None:
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw = (cfg.get("episodes") or {}).get("lineups")
    if not isinstance(raw, list) or not raw:
        return None
    out: dict[str, float] = {}
    for entry in raw:
        if isinstance(entry, list) and len(entry) >= 2:
            out[str(entry[0])] = float(entry[1])
    return out or None


def rolling_outcomes_from_episodes(
    path: Path,
    *,
    max_episodes: int = 4000,
    max_bytes: int = 16_000_000,
) -> dict[str, dict[str, Any]] | None:
    if not path.is_file() or max_episodes <= 0:
        return None
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - max_bytes))
            raw_lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    counts: dict[str, list[int]] = {}
    used = 0
    for line in reversed(raw_lines):
        if used >= max_episodes:
            break
        if '"result"' not in line or '"lineup"' not in line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("ep_source", "normal") not in ("normal", "", None):
            continue
        res = row.get("result")
        if res not in ("win", "loss"):
            continue
        lineup = row.get("lineup")
        asc = row.get("ascension")
        if not lineup or asc is None:
            continue
        key = f"{lineup}|A{int(asc)}"
        entry = counts.get(key)
        if entry is None:
            entry = [0, 0, 0]
            counts[key] = entry
        entry[0] += 1
        if res == "win":
            entry[1] += 1
        entry[2] += int(row.get("decisions", 0) or 0)
        used += 1
    if not counts:
        return None
    return {
        k: {"n": n, "win_rate": w / n, "decisions": dec}
        for k, (n, w, dec) in counts.items()
    }


def compute_rebalanced_sampling(
    sampling: dict[str, Any],
    outcomes: dict[str, Any],
    *,
    base_weights: dict[str, float] | None = None,
    min_games: int = 30,
    power: float = 1.0,
    smooth: float = 0.05,
    min_mult: float = 0.5,
    max_mult: float = 2.0,
    a10_ramp_wr: float = 0.55,
    rebalance_seat_groups: bool = False,
    seat_min_mult: float = 0.7,
    seat_max_mult: float = 1.5,
    decision_share_groups: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    assert 0.0 < min_mult <= 1.0 <= max_mult
    assert 0.0 < seat_min_mult <= 1.0 <= seat_max_mult
    assert min_games >= 1
    out = copy.deepcopy(sampling)
    lineups: list[list[Any]] = out.get("lineups", [])
    groups: dict[int, list[int]] = defaultdict(list)
    for idx, (name, _w) in enumerate(lineups):
        groups[str(name).count("+") + 1].append(idx)

    log_lines: list[str] = []
    group_stats: dict[int, tuple[float, float | None, int, float | None]] = {}
    grp_all_n: dict[int, int] = defaultdict(int)
    grp_all_w: dict[int, float] = defaultdict(float)
    grp_all_dec: dict[int, float] = defaultdict(float)
    grp_all_has_dec: dict[int, bool] = defaultdict(lambda: True)
    for k, v in outcomes.items():
        if not isinstance(v, dict) or "|" not in k:
            continue
        wr_raw = v.get("win_rate")
        n_v = int(v.get("n", 0))
        if wr_raw is None or n_v <= 0:
            continue
        lname = k.rsplit("|", 1)[0]
        ns = lname.count("+") + 1
        grp_all_n[ns] += n_v
        grp_all_w[ns] += float(wr_raw) * n_v
        if "decisions" in v and v["decisions"] is not None:
            grp_all_dec[ns] += float(v["decisions"])
        else:
            grp_all_has_dec[ns] = False

    for n_seats in sorted(groups):
        idxs = groups[n_seats]
        names = [str(lineups[i][0]) for i in idxs]
        cur_ws = [float(lineups[i][1]) for i in idxs]
        base_ws = [
            float(base_weights[nm]) if (base_weights is not None and nm in base_weights) else cw
            for nm, cw in zip(names, cur_ws)
        ]
        stats = [_lineup_winrate(nm, outcomes, min_games=min_games) for nm in names]
        known_raws = [(1.0 - wr + smooth) ** power for wr, _n, _lbl in stats if wr is not None]
        neutral = statistics.median(known_raws) if known_raws else 1.0
        raw_mults = [
            ((1.0 - wr + smooth) ** power) if wr is not None else neutral
            for wr, _n, _lbl in stats
        ]
        new_ws = _clamp_renorm(base_ws, raw_mults, min_mult=min_mult, max_mult=max_mult)
        for i, nm, cw, nw, (wr, n, lbl) in zip(idxs, names, cur_ws, new_ws, stats):
            lineups[i][1] = round(nw, 6)
            wr_s = f"{wr:.3f}" if wr is not None else "n/a"
            log_lines.append(f"{n_seats}p {nm}: {cw:.5f} -> {nw:.5f} (wr={wr_s}, n={n}, src={lbl})")
        pooled_n = grp_all_n.get(n_seats, 0)
        group_wr = (grp_all_w[n_seats] / pooled_n) if pooled_n >= min_games else None
        avg_dec = (
            (grp_all_dec[n_seats] / pooled_n)
            if (pooled_n > 0 and grp_all_has_dec[n_seats] and grp_all_dec[n_seats] > 0.0)
            else None
        )
        group_stats[n_seats] = (sum(base_ws), group_wr, pooled_n, avg_dec)

    if rebalance_seat_groups and len(groups) > 1:
        seat_keys = sorted(groups)
        grp_base_sums = [group_stats[k][0] for k in seat_keys]
        use_dec = decision_share_groups and all(group_stats[k][3] is not None and group_stats[k][3] > 0.0 for k in seat_keys)  # type: ignore[operator]
        known_grp_raws = [
            (((1.0 - group_stats[k][1] + smooth) ** power) / (group_stats[k][3] if use_dec else 1.0))  # type: ignore[operator]
            for k in seat_keys
            if group_stats[k][1] is not None
        ]
        grp_neutral = statistics.median(known_grp_raws) if known_grp_raws else 1.0
        grp_raw_mults = [
            (((1.0 - group_stats[k][1] + smooth) ** power) / (group_stats[k][3] if use_dec else 1.0))  # type: ignore[operator]
            if group_stats[k][1] is not None
            else grp_neutral
            for k in seat_keys
        ]
        grp_new_sums = _clamp_renorm(
            grp_base_sums, grp_raw_mults, min_mult=seat_min_mult, max_mult=seat_max_mult
        )
        for k, old_sum, new_sum in zip(seat_keys, grp_base_sums, grp_new_sums):
            idxs = groups[k]
            cur_sum = sum(float(lineups[i][1]) for i in idxs)
            if cur_sum > 0.0:
                scale = new_sum / cur_sum
                for i in idxs:
                    lineups[i][1] = round(float(lineups[i][1]) * scale, 6)
            _bs, gwr, gn, avg_d = group_stats[k]
            gwr_s = f"{gwr:.3f}" if gwr is not None else "n/a"
            dec_s = f", avg_dec={avg_d:.0f}" if avg_d is not None else ""
            log_lines.append(f"seat-group {k}p: {old_sum:.5f} -> {new_sum:.5f} (wr={gwr_s}, n={gn}{dec_s})")

    la = out.get("lineup_ascensions")
    if isinstance(la, list):
        grp_a5: dict[int, tuple[int, float]] = {}
        grp_a10: dict[int, tuple[int, float]] = {}
        for k, v in outcomes.items():
            if not isinstance(v, dict) or "|" not in k:
                continue
            lname, asc_s = k.rsplit("|", 1)
            n_s = lname.count("+") + 1
            n_v = int(v.get("n", 0))
            wr_raw = v.get("win_rate")
            if n_v <= 0 or wr_raw is None:
                continue
            wr_v = float(wr_raw)
            if asc_s == "A5":
                pn, pw = grp_a5.get(n_s, (0, 0.0))
                grp_a5[n_s] = (pn + n_v, pw + wr_v * n_v)
            elif asc_s == "A10":
                pn, pw = grp_a10.get(n_s, (0, 0.0))
                grp_a10[n_s] = (pn + n_v, pw + wr_v * n_v)

        for entry in la:
            name, pairs = str(entry[0]), entry[1]
            if not isinstance(pairs, list) or len(pairs) < 2:
                continue
            by_asc = {int(a): float(p) for a, p in pairs}
            if 5 not in by_asc or 10 not in by_asc:
                continue
            n_s = name.count("+") + 1
            a5 = outcomes.get(f"{name}|A5")
            a10 = outcomes.get(f"{name}|A10")
            a5_wr_raw = a5.get("win_rate") if isinstance(a5, dict) else None
            a5_n = int(a5.get("n", 0)) if isinstance(a5, dict) and a5_wr_raw is not None else 0
            a5_wr = float(a5_wr_raw) if a5_wr_raw is not None else 0.0
            a10_wr_raw = a10.get("win_rate") if isinstance(a10, dict) else None
            a10_n = int(a10.get("n", 0)) if isinstance(a10, dict) and a10_wr_raw is not None else 0
            a10_wr = float(a10_wr_raw) if a10_wr_raw is not None else 0.0
            src_tag = ""
            if a5_n < min_games:
                gn5, gw5 = grp_a5.get(n_s, (0, 0.0))
                if gn5 >= min_games:
                    a5_n = gn5
                    a5_wr = gw5 / gn5
                    src_tag = f" [pooled {n_s}p]"
            if a10_n < min_games:
                gn10, gw10 = grp_a10.get(n_s, (0, 0.0))
                if gn10 >= min_games:
                    a10_n = gn10
                    a10_wr = gw10 / gn10
            total_w = sum(max(0.0, float(v)) for v in by_asc.values())
            if total_w <= 0.0:
                continue
            cur_a10 = by_asc[10] / total_w
            new_a10 = cur_a10
            if cur_a10 < 0.90:
                if a5_n >= min_games and a5_wr >= a10_ramp_wr:
                    new_a10 = 0.90
            elif cur_a10 < 1.0 and a10_n >= min_games and a10_wr >= 0.30:
                    new_a10 = 1.0
            if new_a10 > cur_a10:
                if new_a10 >= 1.0:
                    entry[1] = [[10, 1.0]]
                else:
                    entry[1] = [[5, round(1.0 - new_a10, 4)], [10, round(new_a10, 4)]]
                log_lines.append(
                    f"ramp {name}{src_tag}: A10 {cur_a10:.2f} -> {new_a10:.2f} (A5 wr={a5_wr:.3f} n={a5_n}, A10 wr={a10_wr:.3f} n={a10_n})"
                )

    return out, log_lines


def step(
    run: str,
    *,
    dry_run: bool = False,
    min_games: int = 30,
    power: float = 1.0,
    smooth: float = 0.05,
    min_mult: float = 0.5,
    max_mult: float = 2.0,
    a10_ramp_wr: float = 0.55,
    rebalance_seat_groups: bool = False,
    seat_min_mult: float = 0.7,
    seat_max_mult: float = 1.5,
    episode_window: int = 4000,
    decision_share_groups: bool = False,
) -> list[str]:
    rd = RUNS / run
    row = newest_train_row(rd / "metrics.jsonl")
    if row is None:
        return ["no train row found"]
    sampling = json.loads((rd / "sampling.json").read_text(encoding="utf-8"))
    if "lineup_ascensions" not in sampling:
        active_path = rd / "sampling.active.json"
        if active_path.exists():
            try:
                active = json.loads(active_path.read_text(encoding="utf-8"))
                if isinstance(active.get("lineup_ascensions"), list) and active["lineup_ascensions"]:
                    sampling["lineup_ascensions"] = active["lineup_ascensions"]
            except (OSError, json.JSONDecodeError):
                pass
    ep_outcomes = rolling_outcomes_from_episodes(rd / "episodes.jsonl", max_episodes=episode_window)
    outcomes = ep_outcomes if ep_outcomes is not None else (row.get("outcomes") or {})
    src_label = f"episodes.jsonl(n<={episode_window})" if ep_outcomes is not None else "metrics.jsonl"
    base_weights = _base_lineup_weights(rd)
    updated, lines = compute_rebalanced_sampling(
        sampling,
        outcomes,
        base_weights=base_weights,
        min_games=min_games,
        power=power,
        smooth=smooth,
        min_mult=min_mult,
        max_mult=max_mult,
        a10_ramp_wr=a10_ramp_wr,
        rebalance_seat_groups=rebalance_seat_groups,
        seat_min_mult=seat_min_mult,
        seat_max_mult=seat_max_mult,
        decision_share_groups=decision_share_groups,
    )
    stamp = time.strftime("%F %T", time.gmtime())
    updated["comment"] = f"coop_curriculum.py {stamp} (train row version {row['version']}, src={src_label})"
    header = f"=== {stamp} v{row['version']} ({'DRY RUN' if dry_run else 'APPLIED'}, src={src_label}) ==="
    if not dry_run:
        tmp = rd / "sampling.json.tmp"
        tmp.write_text(json.dumps(updated, indent=1), encoding="utf-8")
        os.replace(tmp, rd / "sampling.json")
        with open(rd / "curriculum.log", "a", encoding="utf-8") as f:
            f.write(header + "\n")
            for ln in lines:
                f.write(ln + "\n")
    return [header, *lines]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Adaptive co-op sampling curriculum.")
    ap.add_argument("--run", default="coop-multichar-v3-moe8")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--interval", type=float, default=1200.0)
    ap.add_argument("--min-games", type=int, default=30)
    ap.add_argument("--power", type=float, default=1.0)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--min-mult", type=float, default=0.5)
    ap.add_argument("--max-mult", type=float, default=2.0)
    ap.add_argument("--a10-ramp-wr", type=float, default=0.55)
    ap.add_argument("--rebalance-seat-groups", action="store_true")
    ap.add_argument("--seat-min-mult", type=float, default=0.7)
    ap.add_argument("--seat-max-mult", type=float, default=1.5)
    ap.add_argument("--episode-window", type=int, default=4000)
    ap.add_argument("--decision-share", action="store_true")
    args = ap.parse_args(argv)
    while True:
        lines = step(
            args.run,
            dry_run=args.dry_run,
            min_games=args.min_games,
            power=args.power,
            smooth=args.smooth,
            min_mult=args.min_mult,
            max_mult=args.max_mult,
            a10_ramp_wr=args.a10_ramp_wr,
            rebalance_seat_groups=args.rebalance_seat_groups,
            seat_min_mult=args.seat_min_mult,
            seat_max_mult=args.seat_max_mult,
            episode_window=args.episode_window,
            decision_share_groups=args.decision_share,
        )
        print("\n".join(lines))
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
