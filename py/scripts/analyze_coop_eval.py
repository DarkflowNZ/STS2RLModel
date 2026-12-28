"""Failure, survival-funnel, and fight_win_head calibration analyzer for eval_coop_suite reports.

Usage:
    python scripts/analyze_coop_eval.py ../checkpoints/coop/v3_moe8_v1074_baseline.json
    python scripts/analyze_coop_eval.py candidate.json --baseline baseline.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

ALL_CHARS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER")


def _group_label(party_name: str) -> str:
    n = len([p for p in str(party_name).split("+") if p])
    return f"{n}p"


def act_survival_funnel(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compute Act 1/2/3/4 reach rates and win rate by seat count (1p, 2p, 3p, 4p)."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in report.get("results") or []:
        grp = _group_label(str(r.get("party", "")))
        buckets.setdefault(grp, []).extend(r.get("per_seed") or [])
    out: dict[str, dict[str, Any]] = {}
    for grp, seeds in sorted(buckets.items()):
        n = len(seeds)
        if n == 0:
            continue
        wins = sum(1 for s in seeds if s.get("win"))
        out[grp] = {
            "games": n,
            "wins": wins,
            "win_rate": round(wins / n, 4),
            "reach_act1": round(sum(1 for s in seeds if int(s.get("act", 1)) >= 1) / n, 4),
            "reach_act2": round(sum(1 for s in seeds if int(s.get("act", 1)) >= 2) / n, 4),
            "reach_act3": round(sum(1 for s in seeds if int(s.get("act", 1)) >= 3) / n, 4),
            "reach_act4": round(sum(1 for s in seeds if int(s.get("act", 1)) >= 4) / n, 4),
        }
    return out


def character_marginals(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Aggregate win rates for every character across solo and co-op parties."""
    stats: dict[str, dict[str, int]] = {}
    for r in report.get("results") or []:
        members = [p for p in str(r.get("party", "")).split("+") if p]
        is_solo = len(members) == 1
        wins = int(r.get("wins", 0))
        games = int(r.get("games", 0))
        for ch in set(members):
            b = stats.setdefault(ch, {"solo_w": 0, "solo_g": 0, "coop_w": 0, "coop_g": 0})
            if is_solo:
                b["solo_w"] += wins
                b["solo_g"] += games
            else:
                b["coop_w"] += wins
                b["coop_g"] += games
    out: dict[str, dict[str, Any]] = {}
    ordered = [c for c in ALL_CHARS if c in stats] + sorted(c for c in stats if c not in ALL_CHARS)
    for ch in ordered:
        b = stats[ch]
        tg = b["solo_g"] + b["coop_g"]
        tw = b["solo_w"] + b["coop_w"]
        out[ch] = {
            "solo_games": b["solo_g"],
            "solo_wins": b["solo_w"],
            "solo_wr": round(b["solo_w"] / b["solo_g"], 4) if b["solo_g"] else None,
            "coop_games": b["coop_g"],
            "coop_wins": b["coop_w"],
            "coop_wr": round(b["coop_w"] / b["coop_g"], 4) if b["coop_g"] else None,
            "all_games": tg,
            "all_wr": round(tw / tg, 4) if tg else None,
        }
    return out


def death_hotspots(report: dict[str, Any], top_k: int = 5) -> dict[str, Any]:
    """Identify boss-floor death concentrations overall and by seat count."""
    def _bucket(seeds: list[dict[str, Any]]) -> dict[str, Any]:
        losses = [s for s in seeds if not s.get("win")]
        counts = Counter(int(s.get("floor", 0)) for s in losses)
        n = len(losses)
        a1_boss = sum(counts.get(f, 0) for f in (16, 17))
        a2_boss = sum(counts.get(f, 0) for f in (31, 32, 33))
        a3_boss = sum(counts.get(f, 0) for f in (45, 46))
        return {
            "losses": n,
            "act1_boss": a1_boss,
            "act2_boss": a2_boss,
            "act3_double_boss": a3_boss,
            "top_floors": [[fl, c] for fl, c in counts.most_common(top_k)],
        }

    all_seeds: list[dict[str, Any]] = []
    by_grp_raw: dict[str, list[dict[str, Any]]] = {}
    for r in report.get("results") or []:
        grp = _group_label(str(r.get("party", "")))
        seeds = r.get("per_seed") or []
        all_seeds.extend(seeds)
        by_grp_raw.setdefault(grp, []).extend(seeds)
    return {
        "overall": _bucket(all_seeds),
        "by_group": {g: _bucket(s) for g, s in sorted(by_grp_raw.items())},
    }


def step_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Summarize episode steps on wins vs. losses and truncation counts."""
    seeds = [s for r in (report.get("results") or []) for s in (r.get("per_seed") or [])]
    win_steps = [int(s.get("steps", 0)) for s in seeds if s.get("win")]
    loss_steps = [int(s.get("steps", 0)) for s in seeds if not s.get("win")]
    trunc = sum(1 for s in seeds if s.get("truncated"))
    return {
        "games": len(seeds),
        "wins": len(win_steps),
        "losses": len(loss_steps),
        "truncated": trunc,
        "avg_steps_win": round(sum(win_steps) / len(win_steps), 1) if win_steps else None,
        "avg_steps_loss": round(sum(loss_steps) / len(loss_steps), 1) if loss_steps else None,
    }


def fight_win_calibration(report: dict[str, Any]) -> dict[str, Any] | None:
    """Compare predicted fight_win_prob on winning vs. losing runs when recorded."""
    seeds = [s for r in (report.get("results") or []) for s in (r.get("per_seed") or [])]
    has_last = any("fight_win_last" in s for s in seeds)
    has_mean = any("fight_win_mean" in s for s in seeds)
    if not (has_last or has_mean):
        return None
    out: dict[str, Any] = {}
    for key in ("fight_win_last", "fight_win_mean"):
        w = [float(s[key]) for s in seeds if s.get("win") and s.get(key) is not None]
        l = [float(s[key]) for s in seeds if not s.get("win") and s.get(key) is not None]
        if w or l:
            wm = round(sum(w) / len(w), 4) if w else None
            lm = round(sum(l) / len(l), 4) if l else None
            out[key] = {
                "win_n": len(w),
                "loss_n": len(l),
                "win_mean": wm,
                "loss_mean": lm,
                "delta": round(wm - lm, 4) if (wm is not None and lm is not None) else None,
            }
    return out or None


def loss_forensics(report: dict[str, Any], top_k: int = 5) -> dict[str, Any] | None:
    """Aggregate boss deaths, terminal/truncation reasons, potions, and co-op wipe vs partial-alive stats."""
    losses = [
        (r, s)
        for r in (report.get("results") or [])
        for s in (r.get("per_seed") or [])
        if not s.get("win")
    ]
    if not losses:
        return None
    forensic_keys = ("boss", "terminal_reason", "seat_hp", "unused_potions", "last_kind")
    if not any(any(k in s for k in forensic_keys) for _, s in losses):
        return None

    boss_counts: Counter[str] = Counter()
    a3_boss_counts: Counter[str] = Counter()
    term_counts: Counter[str] = Counter()
    trunc_kinds: Counter[str] = Counter()
    potions: list[int] = []
    decks: list[int] = []
    death_potions_ps: list[float] = []
    death_decks_ps: list[float] = []
    grp_data: dict[str, dict[str, Any]] = {}
    coop_partial = 0
    coop_wipe = 0

    for r in report.get("results") or []:
        grp = _group_label(str(r.get("party", "")))
        n_members = max(1, len([p for p in str(r.get("party", "")).split("+") if p]))
        gd = grp_data.setdefault(
            grp,
            {
                "losses": 0,
                "deaths": 0,
                "truncated": 0,
                "death_potions_ps": [],
                "death_decks_ps": [],
                "win_decks_ps": [],
            },
        )
        for s in r.get("per_seed") or []:
            if s.get("win") and isinstance(s.get("deck_size"), (int, float)):
                gd["win_decks_ps"].append(float(s["deck_size"]) / n_members)

    for r, s in losses:
        grp = _group_label(str(r.get("party", "")))
        n_members = max(1, len([p for p in str(r.get("party", "")).split("+") if p]))
        gd = grp_data[grp]
        gd["losses"] += 1
        is_trunc = bool(s.get("truncated")) or str(s.get("terminal_reason")) == "MAX_STEPS"
        if is_trunc:
            gd["truncated"] += 1
        else:
            gd["deaths"] += 1
        tr = s.get("terminal_reason")
        if tr is not None:
            term_counts[str(tr)] += 1
        if s.get("truncated") and s.get("last_kind") is not None:
            trunc_kinds[str(s["last_kind"])] += 1
        boss = s.get("boss")
        if boss:
            bname = str(boss)
            sb = s.get("second_boss")
            label = f"{bname} + {sb}" if (int(s.get("floor", 0)) in (45, 46) and sb) else bname
            boss_counts[label] += 1
            if int(s.get("floor", 0)) in (45, 46):
                a3_boss_counts[label] += 1
        if isinstance(s.get("unused_potions"), (int, float)):
            potions.append(int(s["unused_potions"]))
            if not is_trunc:
                pps = float(s["unused_potions"]) / n_members
                death_potions_ps.append(pps)
                gd["death_potions_ps"].append(pps)
        if isinstance(s.get("deck_size"), (int, float)):
            decks.append(int(s["deck_size"]))
            if not is_trunc:
                dps = float(s["deck_size"]) / n_members
                death_decks_ps.append(dps)
                gd["death_decks_ps"].append(dps)
        seats = s.get("seat_hp")
        if n_members > 1 and isinstance(seats, list) and seats:
            any_alive = any(isinstance(hp, (list, tuple)) and len(hp) >= 1 and int(hp[0]) > 0 for hp in seats)
            if any_alive:
                coop_partial += 1
            else:
                coop_wipe += 1

    by_group: dict[str, dict[str, Any]] = {}
    for grp, gd in sorted(grp_data.items()):
        dp = gd["death_potions_ps"]
        dd = gd["death_decks_ps"]
        wd = gd["win_decks_ps"]
        by_group[grp] = {
            "losses": gd["losses"],
            "deaths": gd["deaths"],
            "truncated": gd["truncated"],
            "avg_unused_potions_death_per_seat": round(sum(dp) / len(dp), 2) if dp else None,
            "avg_deck_size_death_per_seat": round(sum(dd) / len(dd), 1) if dd else None,
            "avg_deck_size_win_per_seat": round(sum(wd) / len(wd), 1) if wd else None,
        }

    return {
        "losses": len(losses),
        "boss_deaths": [[b, c] for b, c in boss_counts.most_common(top_k)],
        "act3_double_boss_names": [[b, c] for b, c in a3_boss_counts.most_common(top_k)],
        "terminal_reasons": dict(term_counts.most_common()),
        "truncation_kinds": dict(trunc_kinds.most_common()),
        "avg_unused_potions_loss": round(sum(potions) / len(potions), 2) if potions else None,
        "avg_deck_size_loss": round(sum(decks) / len(decks), 1) if decks else None,
        "avg_unused_potions_death_per_seat": round(sum(death_potions_ps) / len(death_potions_ps), 2) if death_potions_ps else None,
        "avg_deck_size_death_per_seat": round(sum(death_decks_ps) / len(death_decks_ps), 1) if death_decks_ps else None,
        "by_group": by_group,
        "coop_partial_alive_losses": coop_partial,
        "coop_full_wipe_losses": coop_wipe,
    }


def format_report_markdown(report: dict[str, Any], baseline: dict[str, Any] | None = None) -> str:
    """Render full diagnostic Markdown report for one eval JSON (with optional baseline deltas)."""
    title = f"## Coop Eval Diagnostics — `{Path(str(report.get('model', 'model'))).name}` (v{report.get('version', '?')}, A{report.get('ascension', 10)})"
    lines = [title, ""]

    # 1. Act Survival Funnel
    funnel = act_survival_funnel(report)
    base_funnel = act_survival_funnel(baseline) if baseline else {}
    lines.append("### 1. Act Survival Funnel")
    lines.append("| Seats | Games | Act 1 | Act 2 | Act 3 | Act 4 | Win % |" + (" Δ Win |" if baseline else ""))
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |" + (" ---: |" if baseline else ""))
    for grp, f in funnel.items():
        row = (
            f"| `{grp}` | {f['games']} | {f['reach_act1']*100:.1f}% | {f['reach_act2']*100:.1f}% | "
            f"{f['reach_act3']*100:.1f}% | {f['reach_act4']*100:.1f}% | {f['win_rate']*100:.1f}% |"
        )
        if baseline:
            bf = base_funnel.get(grp)
            row += f" {(f['win_rate'] - bf['win_rate'])*100:+.1f} pp |" if bf else " - |"
        lines.append(row)
    lines.append("")

    # 2. Character Marginals
    chars = character_marginals(report)
    base_chars = character_marginals(baseline) if baseline else {}
    lines.append("### 2. Per-Character Marginal Win Rate")
    lines.append("| Character | Solo WR | Co-op WR | Overall WR |" + (" Δ Overall |" if baseline else ""))
    lines.append("| --- | ---: | ---: | ---: |" + (" ---: |" if baseline else ""))
    for ch, c in chars.items():
        solo_s = f"{c['solo_wr']*100:.1f}% ({c['solo_wins']}/{c['solo_games']})" if c["solo_wr"] is not None else "-"
        coop_s = f"{c['coop_wr']*100:.1f}% ({c['coop_wins']}/{c['coop_games']})" if c["coop_wr"] is not None else "-"
        all_s = f"{c['all_wr']*100:.1f}% ({c['all_games']})" if c["all_wr"] is not None else "-"
        row = f"| `{ch}` | {solo_s} | {coop_s} | {all_s} |"
        if baseline:
            bc = base_chars.get(ch)
            row += f" {(c['all_wr'] - bc['all_wr'])*100:+.1f} pp |" if (bc and c["all_wr"] is not None and bc["all_wr"] is not None) else " - |"
        lines.append(row)
    lines.append("")

    # 3. Death Floor Hotspots
    hot = death_hotspots(report)
    ov = hot["overall"]
    lines.append("### 3. Death Floor Hotspots")
    top_ov = ", ".join(f"f{fl}×{cnt}" for fl, cnt in ov["top_floors"]) or "-"
    lines.append(
        f"- **Overall ({ov['losses']} losses):** Act 1 boss (f16–17): `{ov['act1_boss']}` | "
        f"Act 2 boss (f31–33): `{ov['act2_boss']}` | Act 3 double-boss (f45–46): `{ov['act3_double_boss']}` | "
        f"Top floors: {top_ov}"
    )
    for grp, g in hot["by_group"].items():
        gt = ", ".join(f"f{fl}×{cnt}" for fl, cnt in g["top_floors"]) or "-"
        lines.append(
            f"- **`{grp}` ({g['losses']} losses):** A1 `{g['act1_boss']}` | A2 `{g['act2_boss']}` | "
            f"A3 `{g['act3_double_boss']}` | Top: {gt}"
        )
    lines.append("")

    # 4. Steps & Truncations
    st = step_summary(report)
    ws = f"{st['avg_steps_win']:.1f}" if st["avg_steps_win"] is not None else "-"
    ls = f"{st['avg_steps_loss']:.1f}" if st["avg_steps_loss"] is not None else "-"
    lines.append("### 4. Episode Steps & Truncations")
    lines.append(
        f"- Games: `{st['games']}` (W `{st['wins']}` / L `{st['losses']}`) | "
        f"Truncated: `{st['truncated']}` | Avg steps (win/loss): `{ws}` / `{ls}`"
    )
    lines.append("")

    # 5. fight_win_head Calibration
    cal = fight_win_calibration(report)
    lines.append("### 5. `fight_win_head` Calibration")
    if cal is None:
        lines.append("- No `fight_win_*` telemetry in this eval report (checkpoint predates `fight_win_head` or eval did not record it).")
    else:
        for key, info in cal.items():
            wm = f"{info['win_mean']*100:.1f}%" if info["win_mean"] is not None else "-"
            lm = f"{info['loss_mean']*100:.1f}%" if info["loss_mean"] is not None else "-"
            dl = f"{info['delta']*100:+.1f} pp" if info["delta"] is not None else "-"
            lines.append(
                f"- **`{key}`:** wins `{wm}` (n={info['win_n']}) vs. losses `{lm}` (n={info['loss_n']}) | separation `{dl}`"
            )
    lines.append("")

    # 6. Loss & Truncation Forensics
    foren = loss_forensics(report)
    lines.append("### 6. Loss & Truncation Forensics")
    if foren is None:
        lines.append("- No forensic telemetry in this eval report (checkpoint eval predates forensics).")
    else:
        tr_s = ", ".join(f"`{k}`×{v}" for k, v in foren["terminal_reasons"].items()) or "-"
        lines.append(f"- **Terminal reasons:** {tr_s}")
        if foren["truncation_kinds"]:
            tk_s = ", ".join(f"`{k}`×{v}" for k, v in foren["truncation_kinds"].items())
            lines.append(f"- **Truncation last kinds:** {tk_s}")
        if foren["boss_deaths"]:
            bd_s = ", ".join(f"`{b}`×{c}" for b, c in foren["boss_deaths"])
            lines.append(f"- **Top boss encounters on loss:** {bd_s}")
        if foren["act3_double_boss_names"]:
            a3_s = ", ".join(f"`{b}`×{c}" for b, c in foren["act3_double_boss_names"])
            lines.append(f"- **Act 3 double-boss (f45–46):** {a3_s}")
        pot_s = f"{foren['avg_unused_potions_loss']:.2f}" if foren["avg_unused_potions_loss"] is not None else "-"
        dk_s = f"{foren['avg_deck_size_loss']:.1f}" if foren["avg_deck_size_loss"] is not None else "-"
        pot_ps = f"{foren['avg_unused_potions_death_per_seat']:.2f}" if foren.get("avg_unused_potions_death_per_seat") is not None else "-"
        dk_ps = f"{foren['avg_deck_size_death_per_seat']:.1f}" if foren.get("avg_deck_size_death_per_seat") is not None else "-"
        lines.append(
            f"- **Avg unused potions (loss team / death per-seat):** `{pot_s}` / `{pot_ps}` | "
            f"**Avg deck size (loss team / death per-seat):** `{dk_s}` / `{dk_ps}`"
        )
        if foren.get("by_group"):
            lines.append("")
            lines.append("| Seats | Deaths | Truncated | Death Potions/Seat | Death Deck/Seat | Win Deck/Seat |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for grp, g in sorted(foren["by_group"].items()):
                gp = f"{g['avg_unused_potions_death_per_seat']:.2f}" if g["avg_unused_potions_death_per_seat"] is not None else "-"
                gd = f"{g['avg_deck_size_death_per_seat']:.1f}" if g["avg_deck_size_death_per_seat"] is not None else "-"
                gw = f"{g['avg_deck_size_win_per_seat']:.1f}" if g["avg_deck_size_win_per_seat"] is not None else "-"
                lines.append(f"| `{grp}` | {g['deaths']} | {g['truncated']} | {gp} | {gd} | {gw} |")
        if foren["coop_partial_alive_losses"] or foren["coop_full_wipe_losses"]:
            lines.append(
                f"- **Co-op loss state:** partial-alive `{foren['coop_partial_alive_losses']}` | "
                f"full-wipe `{foren['coop_full_wipe_losses']}`"
            )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("report", type=Path, help="Eval JSON report produced by eval_coop_suite.py")
    ap.add_argument("--baseline", type=Path, default=None, help="Optional baseline eval JSON for win-rate deltas")
    args = ap.parse_args()
    rep = json.loads(args.report.read_text(encoding="utf-8"))
    base = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    print(format_report_markdown(rep, base))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
