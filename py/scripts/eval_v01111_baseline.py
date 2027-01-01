"""Fast batched uncapped A10 evaluation for v0.111.1 SpireNet specialists, unified students, and co-op parties.

Examples:
    # Baseline all 5 v0.111.1 specialists (20 uncapped A10 games each, deterministic seeds)
    python scripts/eval_v01111_baseline.py --games 20 --parallel 10 --out ../checkpoints/coop/baseline_v01111.json

    # Compare distilled unified student on the exact same seeds
    python scripts/eval_v01111_baseline.py --unified ../checkpoints/coop/unified_stage1.pt \
        --games 20 --parallel 10 --out ../checkpoints/coop/eval_unified_stage1.json

    # Zero-shot co-op baseline (e.g. 2p IRONCLAD+SILENT or 4p party)
    python scripts/eval_v01111_baseline.py --unified ../checkpoints/coop/unified_stage1.pt \
        --party IRONCLAD,SILENT --games 12 --parallel 6 --out ../checkpoints/coop/eval_coop2p_stage1.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))

import numpy as np
import torch

from spire.cycle import CycleBan
from spire.evalpanel import load_policy_net
from spire.host import HostConfig, HostError, HostProcess
from spire.model import prepare_batch_for_device
from spire.proto import Frame, parse_frame
from spire.removal import load_rule
from spire.schema import CardCol, G, Kind, PotionCol, Result, SeatCol, Table, TerminalReason, Zone
from spire.vocab import Vocab

from distill_multichar import DEFAULT_TEACHERS_V01111, DOTNET, HOST_DLL, sanitize_frame_payload


def _safe_enum_name(enum_cls: type[Any], value: int) -> str:
    try:
        return str(enum_cls(int(value)).name)
    except ValueError:
        return f"UNKNOWN_{int(value)}"


def _safe_vocab_name(vocab: Vocab, cat: str, idx: int) -> str | None:
    if idx <= 0:
        return None
    try:
        return vocab.name(cat, int(idx))
    except Exception:
        return None


def _extract_forensics(
    final_f: Frame,
    last_obs: Frame | None,
    vocab: Vocab,
    truncated: bool,
    last_actions: list[tuple[str, int]],
    n_seats: int = 1,
) -> dict[str, Any]:
    """Extract non-breaking diagnostic fields from a finished episode."""
    info: dict[str, Any] = {
        "terminal_reason": (
            _safe_enum_name(TerminalReason, int(final_f.gvals[G.TERMINAL_REASON]))
            if final_f.is_terminal
            else "MAX_STEPS"
        ),
    }
    obs = last_obs if last_obs is not None else final_f
    boss = _safe_vocab_name(vocab, "encounter", int(obs.gvals[G.BOSS_ENCOUNTER]))
    if boss is not None:
        info["boss"] = boss
    second_boss = _safe_vocab_name(vocab, "encounter", int(obs.gvals[G.SECOND_BOSS_ENCOUNTER]))
    if second_boss is not None:
        info["second_boss"] = second_boss
    info["last_kind"] = _safe_enum_name(Kind, int(obs.gvals[G.KIND]))
    info["combat_round"] = int(obs.gvals[G.COMBAT_ROUND])

    seats = final_f.tables[Table.SEATS]
    if seats is None or seats.shape[0] == 0:
        seats = obs.tables[Table.SEATS]
    if seats is not None and seats.shape[0] > 0:
        info["seat_hp"] = [
            [int(seats[r, SeatCol.HP]), int(seats[r, SeatCol.MAX_HP])]
            for r in range(seats.shape[0])
        ]

    cards = obs.tables[Table.CARDS]
    if cards is not None and cards.shape[0] > 0:
        # Prefer Zone.DECK if present (out of combat); otherwise sum combat zones to avoid double-counting.
        has_deck_zone = any(int(cards[r, CardCol.ZONE]) == int(Zone.DECK) for r in range(cards.shape[0]))
        if has_deck_zone:
            info["deck_size"] = sum(
                max(1, int(cards[r, CardCol.COUNT]))
                for r in range(cards.shape[0])
                if int(cards[r, CardCol.ZONE]) == int(Zone.DECK)
            )
        else:
            combat_zones = (int(Zone.DRAW), int(Zone.HAND), int(Zone.DISCARD), int(Zone.EXHAUST))
            info["deck_size"] = sum(
                max(1, int(cards[r, CardCol.COUNT]))
                for r in range(cards.shape[0])
                if int(cards[r, CardCol.ZONE]) in combat_zones
            )

    pots = obs.tables[Table.POTIONS]
    if pots is not None and pots.shape[0] > 0:
        info["unused_potions"] = sum(
            1 for r in range(pots.shape[0]) if int(pots[r, PotionCol.POTION_ID]) > 0
        )
    else:
        info["unused_potions"] = 0

    seats_div = max(1, int(n_seats))
    if "deck_size" in info:
        info["deck_size_per_seat"] = round(float(info["deck_size"]) / seats_div, 2)
    if "unused_potions" in info:
        info["unused_potions_per_seat"] = round(float(info["unused_potions"]) / seats_div, 2)

    if truncated and last_actions:
        info["last_actions"] = [[k, a] for k, a in last_actions]
    return info


def _run_party_batch(
    net: torch.nn.Module,
    tok: Any,
    ntabs: int,
    vocab: Vocab,
    party: list[str],
    seeds: list[int],
    *,
    ascension: int,
    parallel: int,
    device: torch.device,
    max_steps: int,
    reset_flags: int,
) -> dict[str, Any]:
    dev_type = device.type
    char_ids = [vocab.id("character", ch) for ch in party]
    n_hosts = min(parallel, len(seeds))

    env = os.environ.copy()
    env["DOTNET_ROOT"] = "/home/ashlin/.dotnet"
    hosts = [
        HostProcess(HostConfig(
            command=(DOTNET, str(HOST_DLL), "--serve"),
            name=f"eval_{i}",
            transport="stdio",
            step_timeout=60.0,
            reset_timeout=120.0,
            env=env,
        ))
        for i in range(n_hosts)
    ]
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_hosts))
    results: list[dict[str, Any]] = []
    pending_seeds = list(seeds)
    slot_seed: list[int | None] = [None] * n_hosts
    slot_steps: list[int] = [0] * n_hosts
    slot_frames: list[Frame | None] = [None] * n_hosts
    slot_last_obs: list[Frame | None] = [None] * n_hosts
    slot_last_actions: list[list[tuple[str, int]]] = [[] for _ in range(n_hosts)]
    slot_pwin_last: list[float | None] = [None] * n_hosts
    slot_fw_sum: list[float] = [0.0] * n_hosts
    slot_fw_n: list[int] = [0] * n_hosts
    slot_fw_last: list[float | None] = [None] * n_hosts
    removal_rule = load_rule(vocab, tok.config.removal_ratings) if tok.config.removal_rule else None
    slot_cycs: list[CycleBan] = [
        CycleBan(
            vocab,
            removal=removal_rule,
            mode=tok.config.rules_mode,
            commit_select=tok.config.commit_select,
            mask_dominated_potion_discard=tok.config.mask_dominated_potion_discard,
            mask_reward_relic_before_card=tok.config.mask_reward_relic_before_card,
        )
        for _ in range(n_hosts)
    ]
    total_decisions = 0
    t0 = time.perf_counter()

    def _reset(i: int, seed: int) -> tuple[int, Frame]:
        slot_cycs[i].clear()
        slot_last_obs[i] = None
        slot_last_actions[i] = []
        slot_pwin_last[i] = None
        slot_fw_sum[i] = 0.0
        slot_fw_n[i] = 0
        slot_fw_last[i] = None
        return i, hosts[i].reset(seed, char_ids, ascension=ascension, flags=reset_flags)

    def _step(item: tuple[int, int]) -> tuple[int, Frame]:
        i, act = item
        return i, hosts[i].step(act)

    try:
        # Prime initial episodes
        init_tasks = []
        for i in range(n_hosts):
            if pending_seeds:
                s = pending_seeds.pop(0)
                slot_seed[i] = s
                slot_steps[i] = 0
                init_tasks.append((i, s))
        for fut in pool.map(lambda p: _reset(p[0], p[1]), init_tasks):
            slot_frames[fut[0]] = fut[1]

        def _record_error_and_queue(i: int, s: int, err: str) -> tuple[int, int] | None:
            results.append({
                "seed": s,
                "win": False,
                "truncated": False,
                "result": -2,
                "act": 0,
                "floor": 0,
                "steps": slot_steps[i],
                "error": err,
                "reason": "host_error",
            })
            slot_frames[i] = None
            if pending_seeds:
                ns = pending_seeds.pop(0)
                slot_seed[i] = ns
                slot_steps[i] = 0
                return (i, ns)
            slot_seed[i] = None
            return None

        use_amp = dev_type == "cuda"
        while any(slot_seed[i] is not None for i in range(n_hosts)):
            resets = []
            active: list[tuple[int, Frame, Any, tuple[int, ...]]] = []
            for i in range(n_hosts):
                s = slot_seed[i]
                f = slot_frames[i]
                if s is None or f is None:
                    continue
                if f.is_error:
                    nxt = _record_error_and_queue(i, s, f"error_frame:{int(f.result)}")
                    if nxt is not None:
                        resets.append(nxt)
                    continue
                if f.is_terminal or slot_steps[i] >= max_steps:
                    won = bool(f.is_terminal and f.result == Result.WIN)
                    truncated = bool(not f.is_terminal)
                    row: dict[str, Any] = {
                        "seed": s,
                        "win": won,
                        "truncated": truncated,
                        "result": int(f.result) if f.is_terminal else -1,
                        "act": int(f.gvals[G.ACT_INDEX]) + 1,
                        "floor": int(f.gvals[G.TOTAL_FLOOR]),
                        "steps": slot_steps[i],
                    }
                    if slot_pwin_last[i] is not None:
                        row["pwin_last"] = round(slot_pwin_last[i], 4)
                    if slot_fw_n[i] > 0:
                        row["fight_win_mean"] = round(slot_fw_sum[i] / slot_fw_n[i], 4)
                    if slot_fw_last[i] is not None:
                        row["fight_win_last"] = round(slot_fw_last[i], 4)
                    row.update(_extract_forensics(f, slot_last_obs[i], vocab, truncated, slot_last_actions[i], n_seats=len(party)))
                    results.append(row)
                    slot_frames[i] = None
                    if pending_seeds:
                        ns = pending_seeds.pop(0)
                        slot_seed[i] = ns
                        slot_steps[i] = 0
                        resets.append((i, ns))
                    else:
                        slot_seed[i] = None
                    continue
                tf = parse_frame(sanitize_frame_payload(f.payload, ntabs, reset_flags, f)) if ntabs < 27 else f
                enc = tok.encode(tf)
                cyc = slot_cycs[i]
                if enc.history is not None:
                    cyc.observe(tf, enc)
                    bans = cyc.active_bans
                else:
                    bans = ()
                active.append((i, tf, enc, bans))

            # 2. Batched policy forward for all active slots
            step_cmds: list[tuple[int, int]] = []
            if active:
                batch = prepare_batch_for_device(tok.collate([a[2] for a in active]), net, device)
                with torch.inference_mode():
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            out = net(batch)
                    else:
                        out = net(batch)
                logits_np = out["logits"].float().cpu().numpy()
                pwin_np = (
                    torch.sigmoid(out["pwin_logit"].float()).cpu().numpy()
                    if "pwin_logit" in out else None
                )
                fw_np = (
                    torch.sigmoid(out["fight_win_logit"].float()).cpu().numpy()
                    if "fight_win_logit" in out else None
                )
                mask_np = batch["act_mask"].cpu().numpy().astype(bool)
                for k, (i, tf, enc, bans) in enumerate(active):
                    if pwin_np is not None:
                        slot_pwin_last[i] = float(pwin_np[k])
                    if fw_np is not None and (int(tf.gvals[G.IN_COMBAT]) != 0 or int(tf.gvals[G.KIND]) == int(Kind.COMBAT)):
                        fw_val = float(fw_np[k])
                        slot_fw_sum[i] += fw_val
                        slot_fw_n[i] += 1
                        slot_fw_last[i] = fw_val
                    n_a = int(tf.n_actions)
                    row_mask = mask_np[k, :n_a].copy()
                    for bi in bans:
                        if 0 <= bi < n_a:
                            row_mask[bi] = False
                    if not row_mask.any():
                        row_mask = mask_np[k, :n_a]
                    act = int(np.argmax(np.where(row_mask, logits_np[k, :n_a], -1e9)))
                    if enc.history is not None and act not in bans:
                        slot_cycs[i].record(tf, act)
                    elif enc.history is not None:
                        slot_cycs[i].observed = None
                    slot_last_obs[i] = tf
                    hist = slot_last_actions[i]
                    hist.append((_safe_enum_name(Kind, int(tf.gvals[G.KIND])), act))
                    if len(hist) > 8:
                        del hist[:-8]
                    step_cmds.append((i, act))
                    slot_steps[i] += 1
                    total_decisions += 1

            # 3. Execute steps + resets concurrently across hosts
            futs: dict[concurrent.futures.Future[tuple[int, Frame]], int] = {}
            for cmd in step_cmds:
                futs[pool.submit(_step, cmd)] = cmd[0]
            for i, ns in resets:
                futs[pool.submit(_reset, i, ns)] = i
            for fut in concurrent.futures.as_completed(futs):
                slot_i = futs[fut]
                try:
                    i, new_f = fut.result()
                    slot_frames[i] = new_f
                except (HostError, Exception) as exc:
                    s_cur = slot_seed[slot_i]
                    if s_cur is not None:
                        nxt = _record_error_and_queue(slot_i, s_cur, repr(exc))
                        if nxt is not None:
                            ri, rns = nxt
                            try:
                                _, rf = _reset(ri, rns)
                                slot_frames[ri] = rf
                            except Exception as rexc:
                                _record_error_and_queue(ri, rns, repr(rexc))
    finally:
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        pool.shutdown(wait=True)

    dt = time.perf_counter() - t0
    wins = sum(1 for r in results if r["win"])
    n = len(results)
    summary = {
        "party": "+".join(party),
        "games": n,
        "wins": wins,
        "win_rate": round(wins / max(1, n), 4),
        "truncated": sum(1 for r in results if r["truncated"]),
        "max_steps": int(max_steps),
        "avg_act": round(sum(r["act"] for r in results) / max(1, n), 2),
        "avg_floor": round(sum(r["floor"] for r in results) / max(1, n), 2),
        "avg_steps": round(sum(r["steps"] for r in results) / max(1, n), 1),
        "wall_s": round(dt, 2),
        "dec_per_s": round(total_decisions / max(1e-6, dt), 1),
        "per_seed": sorted(results, key=lambda r: r["seed"]),
    }
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints" / "v01111")
    ap.add_argument("--unified", type=Path, default=None)
    ap.add_argument("--vocab", type=Path, default=ROOT / "host" / "vocab" / "vocab.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "host" / "vocab" / "catalog.json")
    ap.add_argument("--chars", default="IRONCLAD,SILENT,DEFECT,REGENT,NECROBINDER")
    ap.add_argument("--party", default=None, help="Comma-separated co-op party, e.g. IRONCLAD,SILENT")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=3500)
    ap.add_argument("--no-scale-max-steps", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "coop" / "baseline_v01111.json")
    args = ap.parse_args()

    device = torch.device(args.device)
    vocab = Vocab.load(args.vocab)
    seeds = [args.seed_base + i for i in range(args.games)]
    report: dict[str, Any] = {
        "mode": "unified" if args.unified else "specialists",
        "model": str(args.unified) if args.unified else str(args.ckpt_dir),
        "ascension": args.ascension,
        "games_per_party": args.games,
        "seed_base": args.seed_base,
        "results": [],
    }

    if args.unified:
        net, tok, ver, _extra = load_policy_net(
            args.unified, device=args.device, weights="ema", vocab_path=args.vocab, catalog_path=args.catalog
        )
        net.requires_grad_(False).eval()
        report["version"] = int(ver)
        parties = [[c.upper() for c in args.party.split(",")]] if args.party else [[c.upper()] for c in args.chars.split(",")]
        for party in parties:
            eff_max_steps = args.max_steps if args.no_scale_max_steps else args.max_steps * max(1, len(party))
            s = _run_party_batch(
                net, tok, 27, vocab, party, seeds,
                ascension=args.ascension, parallel=args.parallel, device=device,
                max_steps=eff_max_steps, reset_flags=15131,
            )
            report["results"].append(s)
            print(
                f"{s['party']:24s}: win={s['wins']:2d}/{s['games']} ({s['win_rate']*100:5.1f}%) "
                f"act={s['avg_act']:.2f} fl={s['avg_floor']:.1f} steps={s['avg_steps']:.0f} "
                f"trunc={s['truncated']} | {s['dec_per_s']:.0f} dec/s ({s['wall_s']:.1f}s)",
                flush=True,
            )
    else:
        for ch in [c.upper() for c in args.chars.split(",")]:
            fname, rflags, ntabs = DEFAULT_TEACHERS_V01111[ch]
            net, tok, ver, _extra = load_policy_net(
                args.ckpt_dir / fname, device=args.device, weights="ema",
                vocab_path=args.vocab, catalog_path=args.catalog,
            )
            net.requires_grad_(False).eval()
            s = _run_party_batch(
                net, tok, ntabs, vocab, [ch], seeds,
                ascension=args.ascension, parallel=args.parallel, device=device,
                max_steps=args.max_steps, reset_flags=rflags,
            )
            s["model_file"] = fname
            s["version"] = int(ver)
            report["results"].append(s)
            print(
                f"{s['party']:24s}: win={s['wins']:2d}/{s['games']} ({s['win_rate']*100:5.1f}%) "
                f"act={s['avg_act']:.2f} fl={s['avg_floor']:.1f} steps={s['avg_steps']:.0f} "
                f"trunc={s['truncated']} | {s['dec_per_s']:.0f} dec/s ({s['wall_s']:.1f}s)",
                flush=True,
            )
            del net
            if device.type == "cuda":
                torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved eval report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
