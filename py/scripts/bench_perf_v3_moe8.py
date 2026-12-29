from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spire.learner import Learner, PPOConfig
from spire.model import ModelConfig, PRESETS, SpireNet
from spire.proto import parse_frame
from spire.rollout import EpisodeMeta, Segment, SegmentEnd
from spire.schema import CardSelectSub, Kind, RESET_FLAGS_DEFAULT, ViewMode
from spire.solo_anchor import SoloAnchorBank, SoloAnchorConfig
from spire.synth import COMBAT_SELECT_SUBS, FrameGen
from spire.tokenize import SampleBlock, Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

KIND_MIX = {
    Kind.COMBAT: 0.72,
    Kind.CARD_SELECT: 0.06,
    Kind.MAP: 0.06,
    Kind.CARD_REWARD: 0.04,
    Kind.REWARD: 0.04,
    Kind.EVENT: 0.03,
    Kind.SHOP: 0.02,
    Kind.REST: 0.015,
    Kind.TREASURE: 0.01,
    Kind.CONFIRM: 0.002,
    Kind.BUNDLE: 0.002,
    Kind.CRYSTAL: 0.001,
}

SOLO_CHARS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER")
BUCKETS = (20, 28, 40, 64, 80, 96, 128, 160, 192, 224, 256, 320, 384)


def make_tok_cfg() -> TokenizerConfig:
    return TokenizerConfig(
        pool_children=True,
        token_buckets=BUCKETS,
        action_align=8,
        child_align=64,
        public_history=False,
        cycle_ban=True,
        mend_target=True,
        coop_features=True,
        commit_select=True,
        forecast=False,
        calc=False,
        removal_rule=False,
        map_tokens="no_combat",
        route_summary=False,
        second_boss_table=False,
        rules_mode="mask",
        mask_dominated_potion_discard=False,
        mask_reward_relic_before_card=True,
        known_draw_positions=True,
        structured_obs=False,
        public_inputs_v2=False,
    )


def make_model_cfg(preset: str = "19m") -> ModelConfig:
    base = PRESETS[preset]
    return ModelConfig(
        d_model=base.d_model,
        n_layers=base.n_layers,
        n_heads=base.n_heads,
        d_ff=base.d_ff,
        d_id=base.d_id,
        d_cond=base.d_cond,
        d_static=base.d_static,
        seat_symmetry=True,
        value_bins=51,
        value_vmin=-0.5,
        value_vmax=2.5,
        value_sigma=0.05,
        relic_mech=True,
        class_mech=True,
        tactical_mech=True,
        plan_slots=0,
        structured_obs=False,
        public_inputs_v2=False,
        random_ban_input=False,
        char_experts=8,
        char_expert_ff=512,
        fight_win_head=True,
    )


def build_segments(
    tok: Tokenizer,
    vocab: Vocab,
    catalog: Catalog,
    n_samples: int,
    seg_len: int,
    seed: int,
) -> list[Segment]:
    gen = FrameGen(vocab, catalog.hash)
    rng = np.random.default_rng(seed)
    ks = list(KIND_MIX)
    ps = np.array(list(KIND_MIX.values()), dtype=np.float64)
    ps /= ps.sum()
    char_cat = vocab["character"]
    char_ids = [char_cat.index[c] for c in SOLO_CHARS if c in char_cat.index]
    if len(char_ids) < 2:
        char_ids = list(range(1, min(6, len(char_cat.entries))))
    lineups = (
        [(1, (cid,)) for cid in char_ids]
        + [(2, (char_ids[i % len(char_ids)], char_ids[(i + 1) % len(char_ids)])) for i in range(len(char_ids))]
        + [(4, tuple(char_ids[(i + j) % len(char_ids)] for j in range(4))) for i in range(3)]
    )
    lineup_probs = np.array([0.52 / len(char_ids)] * len(char_ids) + [0.30 / len(char_ids)] * len(char_ids) + [0.18 / 3] * 3)
    lineup_probs /= lineup_probs.sum()

    segs: list[Segment] = []
    uid = 1
    made = 0
    while made < n_samples:
        take = min(seg_len, n_samples - made)
        li = int(rng.choice(len(lineups), p=lineup_probs))
        n_seats, chars = lineups[li]
        samples = []
        kinds = np.empty(take, dtype=np.int8)
        n_legal = np.empty(take, dtype=np.int16)
        actions = np.empty(take, dtype=np.int64)
        logp = np.empty(take, dtype=np.float32)
        in_combat = np.zeros(take, dtype=bool)
        for j in range(take):
            k = ks[int(rng.choice(len(ks), p=ps))]
            ctx = gen.random_ctx(rng, n_seats, view=ViewMode.TEAM, size="typical")
            ctx.reset_flags = int(RESET_FLAGS_DEFAULT)
            sub = None
            if k == Kind.CARD_SELECT:
                subs = sorted(COMBAT_SELECT_SUBS) if rng.random() < 0.7 else [s for s in CardSelectSub]
                sub = int(rng.choice([int(s) for s in subs]))
            raw_bytes = gen.frame(rng, k, ctx, kind_sub=sub, size="typical", hashes=False)
            s = tok.encode(parse_frame(raw_bytes))
            s.cond[1] = n_seats
            for si in range(4):
                s.cond[2 + si] = chars[si] if si < len(chars) else 0
            samples.append(s)
            kinds[j] = int(k)
            na = max(1, int(s.n_actions))
            n_legal[j] = na
            actions[j] = int(rng.integers(0, na))
            if rng.random() < 0.25:
                logp[j] = float(np.log(0.95))
            else:
                logp[j] = float(np.log(0.5 / max(1, na)))
            in_combat[j] = k == Kind.COMBAT
        blk = SampleBlock.from_samples(samples)
        rewards = rng.standard_normal(take).astype(np.float32) * 0.01
        win_flag = 1.0 if rng.random() < 0.35 else 0.0
        hp_post = rng.uniform(0.0, 1.0, size=take).astype(np.float32)
        hp_post[rng.random(take) < 0.3] = 0.0
        meta = EpisodeMeta(env_id=uid, episode_uid=uid, characters=chars, ascension=10, seed_id=uid)
        segs.append(
            Segment(
                meta=meta,
                start=0,
                samples=blk,
                actions=actions,
                logp=logp,
                values=rng.standard_normal(take).astype(np.float32) * 0.2,
                kinds=kinds,
                n_legal=n_legal,
                policy_version=np.zeros(take, dtype=np.int64),
                end=SegmentEnd.TERMINAL,
                bootstrap_value=0.0,
                rewards=rewards,
                combat_id=np.where(in_combat, 1, -1).astype(np.int32),
                win=np.full(take, win_flag, dtype=np.float32),
                win_mask=np.ones(take, dtype=bool),
                floors_left=rng.uniform(0.0, 50.0, size=take).astype(np.float32),
                hp_post=hp_post,
                hp_mask=in_combat,
            )
        )
        uid += 1
        made += take
    return segs


def bench_actor_infer(
    net: SpireNet,
    tok: Tokenizer,
    segs: list[Segment],
    batch_size: int,
    reps: int,
    device: torch.device,
) -> dict[str, Any]:
    net.eval()
    samples = [s for seg in segs for s in seg.samples]
    by_bucket: dict[int, list[Any]] = {}
    for s in samples:
        by_bucket.setdefault(tok.config.bucket(s.n_tokens), []).append(s)
    results: dict[str, Any] = {}
    for bucket in (64, 128, 224):
        pool = by_bucket.get(bucket, [])
        if not pool:
            continue
        batch_samples = [pool[i % len(pool)] for i in range(batch_size)]
        batch = {k: v.to(device) for k, v in tok.collate(batch_samples).items()}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(3):
                net(batch)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(reps):
                net(batch)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / reps
        results[str(bucket)] = {
            "ms": round(dt * 1e3, 3),
            "sps": round(batch_size / dt, 1),
        }
    return results


def build_anchor_bank(
    tok: Tokenizer,
    vocab: Vocab,
    catalog: Catalog,
    mcfg: ModelConfig,
    device: torch.device,
) -> tuple[SoloAnchorBank, SoloAnchorConfig]:
    char_cat = vocab["character"]
    teachers: dict[int, SpireNet] = {}
    names: dict[int, str] = {}
    sha256s: dict[str, str] = {}
    pairs: list[tuple[str, str]] = []
    for idx, cname in enumerate(SOLO_CHARS):
        if cname not in char_cat.index:
            continue
        cid = char_cat.index[cname]
        torch.manual_seed(100 + idx)
        t_net = SpireNet(tok.layout, mcfg, catalog).to(device).eval().requires_grad_(False)
        teachers[cid] = t_net
        names[cid] = cname
        sha256s[cname] = f"bench-{cname.lower()}"
        pairs.append((cname, f"bench_{cname.lower()}.pt"))
    bank = SoloAnchorBank(teachers, names, sha256s, device, autocast=True)
    cfg = SoloAnchorConfig(teachers=tuple(pairs), pi_coef=0.05, v_coef=0.0, solo_only=True)
    return bank, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="19m")
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--seg-len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--micro-batch", type=int, default=512)
    ap.add_argument("--micro-tokens", type=int, default=16384)
    ap.add_argument("--fast", choices=("on", "off"), default="off")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--pipeline-prepare", action="store_true")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--infer-reps", type=int, default=15)
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--skip-anchor", action="store_true")
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    tok = Tokenizer(vocab, make_tok_cfg())
    mcfg = make_model_cfg(args.preset)

    t0 = time.perf_counter()
    segs = build_segments(tok, vocab, catalog, args.samples, args.seg_len, args.seed)
    pool_s = time.perf_counter() - t0

    torch.manual_seed(args.seed)
    net = SpireNet(tok.layout, mcfg, catalog).to(device)

    out: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "preset": args.preset,
        "params": net.n_params,
        "samples": sum(len(s) for s in segs),
        "epochs": args.epochs,
        "minibatch": args.minibatch,
        "micro_batch": args.micro_batch,
        "micro_tokens": args.micro_tokens,
        "fast": args.fast == "on",
        "compile": args.compile,
        "pipeline_prepare": args.pipeline_prepare,
        "pool_build_s": round(pool_s, 3),
    }

    if not args.skip_infer:
        out["actor_infer_b44"] = bench_actor_infer(net, tok, segs, 44, args.infer_reps, device)

    bank = None
    anchor_cfg = SoloAnchorConfig()
    if not args.skip_anchor:
        bank, anchor_cfg = build_anchor_bank(tok, vocab, catalog, mcfg, device)

    ppo_cfg = PPOConfig(
        epochs=args.epochs,
        minibatch=args.minibatch,
        micro_batch=args.micro_batch,
        micro_tokens=args.micro_tokens,
        lr=1.5e-5,
        weight_decay=1e-4,
        adam_eps=1e-5,
        aux_win=0.25,
        aux_floors=0.1,
        aux_hp=0.1,
        aux_fight_win=0.2,
        solo_anchor=anchor_cfg,
        bf16=True,
        seed=args.seed,
    )
    if args.compile:
        import torch._dynamo as dynamo
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)
    learner = Learner(
        net,
        tok,
        ppo_cfg,
        device=device,
        size_fn=lambda s: tok.config.bucket(s.n_tokens),
        fast=args.fast == "on",
        graphs=False,
        compile_model=args.compile,
        confident_keep=0.2,
        confident_tau=0.9,
        confident_exempt_kinds=(1, 5, 6, 7, 8),
        solo_anchor=bank,
    )

    warmup_wall_s: list[float] = []
    runs: list[dict[str, Any]] = []
    if args.pipeline_prepare:
        prep_box: list[Any] = [None]
        err_box: list[BaseException | None] = [None]

        def run_prep(ver: int) -> None:
            try:
                prep_box[0] = learner.prepare(segs, ver)
            except BaseException as exc:
                err_box[0] = exc

        for r in range(args.warmup + args.reps):
            if r == 0:
                prepared = learner.prepare(segs, learner.version)
            if r == args.warmup:
                torch.cuda.reset_peak_memory_stats()
            if r + 1 < args.warmup + args.reps:
                th = threading.Thread(target=run_prep, args=(learner.version + 1,))
                th.start()
            else:
                th = None
            w0 = time.perf_counter()
            m = learner.update_prepared(prepared)
            w1 = time.perf_counter()
            if th is not None:
                th.join()
                if err_box[0] is not None:
                    raise err_box[0]
                prepared = prep_box[0]
            if r >= args.warmup:
                runs.append({
                    "time_prep_s": round(m["time_prep"], 4),
                    "time_train_s": round(m["time_train"], 4),
                    "wall_s": round(w1 - w0, 4),
                    "samples_per_s": round(m["samples_per_s"], 1),
                    "kept": m.get("kept"),
                    "fast_path": m.get("fast_path"),
                    "loss_pi": round(float(m["loss_pi"]), 6),
                    "loss_v": round(float(m["loss_v"]), 6),
                    "loss_fight_win": round(float(m["loss_fight_win"]), 6),
                    "anchor_kl": round(float(m.get("anchor_kl", 0.0)), 6),
                    "anchor_steps": m.get("anchor_steps", 0),
                    "approx_kl": round(float(m["approx_kl"]), 6),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                })
    else:
        for r in range(args.warmup + args.reps):
            if r == args.warmup:
                torch.cuda.reset_peak_memory_stats()
            w0 = time.perf_counter()
            m = learner.update(segs)
            w1 = time.perf_counter()
            if r >= args.warmup:
                runs.append({
                    "time_prep_s": round(m["time_prep"], 4),
                    "time_train_s": round(m["time_train"], 4),
                    "wall_s": round(w1 - w0, 4),
                    "samples_per_s": round(m["samples_per_s"], 1),
                    "kept": m.get("kept"),
                    "fast_path": m.get("fast_path"),
                    "loss_pi": round(float(m["loss_pi"]), 6),
                    "loss_v": round(float(m["loss_v"]), 6),
                    "loss_fight_win": round(float(m["loss_fight_win"]), 6),
                    "anchor_kl": round(float(m.get("anchor_kl", 0.0)), 6),
                    "anchor_steps": m.get("anchor_steps", 0),
                    "approx_kl": round(float(m["approx_kl"]), 6),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                })
            else:
                warmup_wall_s.append(round(w1 - w0, 4))

    out["warmup_wall_s"] = warmup_wall_s
    out["learner_runs"] = runs
    out["learner_mean"] = {
        "time_prep_s": round(float(np.mean([r["time_prep_s"] for r in runs])), 4),
        "time_train_s": round(float(np.mean([r["time_train_s"] for r in runs])), 4),
        "wall_s": round(float(np.mean([r["wall_s"] for r in runs])), 4),
        "samples_per_s": round(float(np.mean([r["samples_per_s"] for r in runs])), 1),
        "peak_vram_mb": round(float(np.max([r["peak_vram_mb"] for r in runs])), 1),
    }

    text = json.dumps(out, indent=2)
    print(text, flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
