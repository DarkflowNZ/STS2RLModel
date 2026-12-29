"""One-command greedy A10 evaluation and Markdown diff suite for SpireNet co-op models.

Reuses ``_run_party_batch`` from ``eval_v01111_baseline.py`` (no duplicated host loop).

Examples:
    # Run full solo + 2p + 3p + 4p greedy eval and diff against a baseline JSON
    python scripts/eval_coop_suite.py --checkpoint ../runs/coop-multichar-v3-moe8/ckpt/latest.pt \\
        --baseline ../checkpoints/coop/baseline_v2_u1073.json \\
        --out ../checkpoints/coop/eval_v3_suite.json

    # Offline Markdown diff between two existing eval JSON reports (no SpireHost needed)
    python scripts/eval_coop_suite.py --diff-only candidate.json baseline.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))
sys.path.insert(0, str(ROOT / "py" / "scripts"))

DEFAULT_SOLO = ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER"]
DEFAULT_2P = [
    ["IRONCLAD", "SILENT"],
    ["DEFECT", "NECROBINDER"],
    ["IRONCLAD", "REGENT"],
    ["REGENT", "SILENT"],
]
DEFAULT_3P = [
    ["IRONCLAD", "SILENT", "DEFECT"],
    ["IRONCLAD", "NECROBINDER", "REGENT"],
]
DEFAULT_4P = [
    ["IRONCLAD", "SILENT", "DEFECT", "REGENT"],
    ["IRONCLAD", "SILENT", "NECROBINDER", "REGENT"],
]


def death_floor_summary(per_seed: list[dict[str, Any]], top_k: int = 5) -> dict[str, Any]:
    """Summarize loss floors and highlight Act 3 double-boss deaths (floors 45-46)."""
    losses = [r for r in per_seed if not r.get("win")]
    counts = Counter(int(r.get("floor", 0)) for r in losses)
    double_boss = sum(counts.get(fl, 0) for fl in (45, 46))
    return {
        "losses": len(losses),
        "double_boss_losses": double_boss,
        "double_boss_share": round(double_boss / max(1, len(losses)), 4) if losses else 0.0,
        "top_floors": [[fl, n] for fl, n in counts.most_common(top_k)],
    }


def _group_label(party_name: str) -> str:
    n = len([p for p in party_name.split("+") if p])
    return f"{n}p"


def summarize_by_group(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate party results by seat count (1p, 2p, 3p, 4p)."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        buckets.setdefault(_group_label(str(r.get("party", ""))), []).append(r)
    out: dict[str, dict[str, Any]] = {}
    for grp, rows in sorted(buckets.items()):
        games = sum(int(r.get("games", 0)) for r in rows)
        wins = sum(int(r.get("wins", 0)) for r in rows)
        floor_num = sum(float(r.get("avg_floor", 0.0)) * int(r.get("games", 0)) for r in rows)
        all_seeds = [s for r in rows for s in (r.get("per_seed") or [])]
        out[grp] = {
            "games": games,
            "wins": wins,
            "win_rate": round(wins / max(1, games), 4),
            "avg_floor": round(floor_num / max(1, games), 2),
            "deaths": death_floor_summary(all_seeds),
        }
    return out


def format_diff_markdown(candidate: dict[str, Any], baseline: dict[str, Any] | None = None) -> str:
    """Render a compact Markdown summary table, optionally diffed against ``baseline``."""
    cand_rows = {str(r["party"]): r for r in (candidate.get("results") or [])}
    base_rows = {str(r["party"]): r for r in ((baseline or {}).get("results") or [])}
    lines = [
        f"### Eval Suite Summary — `{Path(str(candidate.get('model', 'candidate'))).name}` "
        f"(v{candidate.get('version', '?')}, A{candidate.get('ascension', 10)})",
        "",
    ]
    if baseline:
        lines.append("| Party | Games | WR | Base WR | Δ WR | Avg Floor | Base Fl | Fl 45-46 Deaths |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    else:
        lines.append("| Party | Games | WR | Avg Floor | Fl 45-46 Deaths | Top Death Floors |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")

    for party, r in cand_rows.items():
        wr = float(r.get("win_rate", 0.0)) * 100.0
        fl = float(r.get("avg_floor", 0.0))
        d = r.get("deaths") or death_floor_summary(r.get("per_seed") or [])
        db_str = f"{d['double_boss_losses']}/{d['losses']}"
        if baseline:
            b = base_rows.get(party)
            if b:
                bwr = float(b.get("win_rate", 0.0)) * 100.0
                bfl = float(b.get("avg_floor", 0.0))
                lines.append(
                    f"| `{party}` | {r.get('games', 0)} | {wr:.1f}% | {bwr:.1f}% | {wr - bwr:+.1f} pp | "
                    f"{fl:.1f} | {bfl:.1f} | {db_str} |"
                )
            else:
                lines.append(f"| `{party}` | {r.get('games', 0)} | {wr:.1f}% | - | - | {fl:.1f} | - | {db_str} |")
        else:
            top = ", ".join(f"f{f}×{c}" for f, c in (d.get("top_floors") or [])[:3]) or "-"
            lines.append(f"| `{party}` | {r.get('games', 0)} | {wr:.1f}% | {fl:.1f} | {db_str} | {top} |")

    cand_grp = candidate.get("groups") or summarize_by_group(list(cand_rows.values()))
    base_grp = (baseline or {}).get("groups") or summarize_by_group(list(base_rows.values()))
    if cand_grp:
        lines.append("")
        lines.append("**By seat count:** " + " | ".join(
            f"`{g}` {info['win_rate'] * 100:.1f}%"
            + (f" ({(info['win_rate'] - base_grp[g]['win_rate']) * 100:+.1f} pp)" if g in base_grp else "")
            for g, info in sorted(cand_grp.items())
        ))
    return "\n".join(lines)


def effective_max_steps(base_max_steps: int, n_seats: int, *, scale_by_seats: bool = True) -> int:
    return int(base_max_steps) * max(1, int(n_seats)) if scale_by_seats else int(base_max_steps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--diff-only", nargs=2, metavar=("CANDIDATE", "BASELINE"), default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--vocab", type=Path, default=ROOT / "host" / "vocab" / "vocab.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "host" / "vocab" / "catalog.json")
    ap.add_argument("--solo-games", type=int, default=32)
    ap.add_argument("--coop-games", type=int, default=12)
    ap.add_argument("--seed-base", type=int, default=2000)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=3500)
    ap.add_argument("--no-scale-max-steps", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "coop" / "eval_coop_suite.json")
    args = ap.parse_args()

    if args.diff_only:
        cand = json.loads(Path(args.diff_only[0]).read_text(encoding="utf-8"))
        base = json.loads(Path(args.diff_only[1]).read_text(encoding="utf-8"))
        print(format_diff_markdown(cand, base))
        return 0

    if args.checkpoint is None:
        ap.error("--checkpoint is required unless --diff-only is provided")

    import torch
    from eval_v01111_baseline import _run_party_batch
    from spire.evalpanel import load_policy_net
    from spire.vocab import Vocab

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    vocab = Vocab.load(args.vocab)
    net, tok, ver, _extra = load_policy_net(
        args.checkpoint, device=str(device), weights="ema", vocab_path=args.vocab, catalog_path=args.catalog
    )
    net.requires_grad_(False).eval()

    solo_seeds = [args.seed_base + i for i in range(args.solo_games)]
    coop_seeds = [args.seed_base + 1000 + i for i in range(args.coop_games)]
    plan: list[tuple[list[str], list[int]]] = [([c], solo_seeds) for c in DEFAULT_SOLO]
    for p in (*DEFAULT_2P, *DEFAULT_3P, *DEFAULT_4P):
        plan.append((p, coop_seeds))

    results: list[dict[str, Any]] = []
    for party, seeds in plan:
        if not seeds:
            continue
        eff_steps = effective_max_steps(args.max_steps, len(party), scale_by_seats=not args.no_scale_max_steps)
        s = _run_party_batch(
            net, tok, 27, vocab, party, seeds,
            ascension=args.ascension, parallel=args.parallel, device=device,
            max_steps=eff_steps, reset_flags=15131,
        )
        s["deaths"] = death_floor_summary(s.get("per_seed") or [])
        results.append(s)
        print(
            f"{s['party']:32s}: {s['wins']:2d}/{s['games']} ({s['win_rate']*100:5.1f}%) "
            f"fl={s['avg_floor']:.1f} db={s['deaths']['double_boss_losses']}/{s['deaths']['losses']}",
            flush=True,
        )

    report = {
        "mode": "unified-suite",
        "model": str(args.checkpoint),
        "version": int(ver),
        "ascension": args.ascension,
        "solo_games": args.solo_games,
        "coop_games": args.coop_games,
        "seed_base": args.seed_base,
        "max_steps_per_seat": args.max_steps if not args.no_scale_max_steps else None,
        "max_steps_flat": args.max_steps if args.no_scale_max_steps else None,
        "groups": summarize_by_group(results),
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    print("\n" + format_diff_markdown(report, baseline))
    print(f"\nSaved eval suite report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
