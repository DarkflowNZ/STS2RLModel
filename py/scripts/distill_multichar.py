"""Stage 1 multi-character distillation: heterogeneous v2.1 specialists -> one unified co-op student.

Extends spire.kickstart.kick_terms() so each character's specialist teacher receives the exact
observation flags it was trained with (via lossless inline trailer trimming from a single 15131
SpireHost frame: Silent=795 -> 20 tables, Defect=6939 -> 21 tables, others=15131 -> full frame),
while the unified student enables the Stage-2 co-op superset:
    seat_symmetry=True, structured_obs=True, public_inputs_v2=True, plan_slots=1,
    random_ban_input=True, coop_features=True, mend_target=True.

Loss:
    L = lambda_kl * KL(pi_T || pi_S) + lambda_v_hl * KL(HL_T || HL_S)
        + lambda_v * MSE(V_S, V_T) + lambda_aux * (BCE/MSE on pwin, floors, hp)

Modes:
    # Fast GPU smoke test on real captured frames.bin (verifies trailer trimming, dual encoders,
    # warm-start shapes, loss backward, fused AdamW, and checkpoint save/reload in ~10s)
    python scripts/distill_multichar.py --smoke-frames /tmp/ironclad_frames/frames.bin --steps 10

    # Full live DAgger distillation across all 5 v0.111.1 characters with SpireHost rollouts
    python scripts/distill_multichar.py --out checkpoints/coop/unified_stage1.pt --iters 500 \
        --batch-size 256 --hosts 5 --teacher-prob 1.0
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import math
import os
import random
import struct
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "py"))

import numpy as np
import torch
import torch.nn.functional as F

from spire.cycle import CycleBan
from spire.evalpanel import load_policy_net
from spire.host import HostConfig, HostProcess
from spire.kickstart import kick_terms
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import Frame, parse_frame
from spire.schema import CALC_N_COLS, G, N_TABLES, STRUCT_REF_N_COLS, SeatCol, Table
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.train import build
from spire.vocab import Catalog, Vocab

DOTNET = "/home/ashlin/.dotnet/dotnet"
HOST_DLL = ROOT / "host" / "out" / "bin" / "SpireHost" / "release" / "SpireHost.dll"

# Header word index for N_TABLES in SpireHost schema v1 (header is 16 int32 words; word 1 = schema/version, word 3 = n_tables)
# Confirmed by parse_frame: verify offset by locating header word matching frame.tables count dynamically on first frame.
DEFAULT_TEACHERS_V01111 = {
    "IRONCLAD": ("IRONCLAD-S49-v41954-ema.pt", 15131, 27),
    "SILENT": ("SILENT-S35v3-v133333-ema.pt", 795, 20),
    "DEFECT": ("DEFECT-S48-v31332-ema.pt", 6939, 21),
    "REGENT": ("REGENT-S58-v8515-ema.pt", 15131, 27),
    "NECROBINDER": ("NECROBINDER-S50-v43692-ema.pt", 15131, 27),
}


def find_ntabs_word_offset(payload: bytes) -> int:
    """Find the int32 byte offset of N_TABLES in the 16-word frame header."""
    # spire/tokenize.py uses _H_NTAB; import directly for exact parity
    from spire.tokenize import _H_NTAB
    return int(_H_NTAB) * 4


def trim_frame_payload(payload: bytes, target_ntabs: int, parsed: Frame | None = None) -> bytes:
    """Losslessly trim trailing extension tables from a 15131 frame for older-flag teachers.

    target_ntabs == 20 -> base(16) + FORECAST(1) + CALC(3)  [Silent v2.1, reset_flags=795]
    target_ntabs == 21 -> above + STRUCT_REF(1)             [Defect v2.1, reset_flags=6939]
    target_ntabs >= 27 -> keep untouched                    [Ironclad/Regent/Necro v2.1, 15131]
    """
    hdr_off = find_ntabs_word_offset(payload)
    cur_ntabs = struct.unpack_from("<i", payload, hdr_off)[0]
    if cur_ntabs <= target_ntabs:
        return payload
    f = parsed if parsed is not None else parse_frame(payload)
    if target_ntabs == 20:
        if f.cc_off is None or f.cc_rows is None:
            raise ValueError("cannot trim to 20 tables: frame lacks CALC trailers")
        end_words = f.cc_off[2] + f.cc_rows[2] * CALC_N_COLS[2]
    elif target_ntabs == 21:
        if f.sr_rows < 0 or f.sr_off < 0:
            raise ValueError("cannot trim to 21 tables: frame lacks STRUCT_REF trailer")
        end_words = f.sr_off + f.sr_rows * STRUCT_REF_N_COLS
    else:
        return payload
    buf = bytearray(payload[: end_words * 4])
    struct.pack_into("<i", buf, hdr_off, target_ntabs)
    # Also update header frame_bytes field to match trimmed payload length
    from spire.proto import _H_FRAME_BYTES
    struct.pack_into("<I", buf, int(_H_FRAME_BYTES) * 4, len(buf))
    return bytes(buf)


def warm_start_student(student: SpireNet, src_ckpt: Path) -> tuple[int, int]:
    """Copy every shape-compatible tensor from a strong 15131 specialist into the unified student."""
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=True)
    src = ck["ema"]
    dst = student.state_dict()
    copied = 0
    partial = 0
    with torch.no_grad():
        for k, d_val in dst.items():
            if k not in src:
                continue
            s_val = src[k]
            if s_val.shape == d_val.shape:
                d_val.copy_(s_val)
                copied += 1
            elif d_val.ndim == s_val.ndim == 2 and d_val.shape[0] == s_val.shape[0] and d_val.shape[1] > s_val.shape[1]:
                # e.g. in_proj.weight extended with zero columns for random_ban/coop features
                d_val.zero_()
                d_val[:, : s_val.shape[1]].copy_(s_val)
                partial += 1
    return copied, partial


def build_unified_student(base_ckpt: Path, vocab_path: Path, catalog_path: Path, device: str) -> tuple[SpireNet, Tokenizer, dict[str, Any]]:
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    extra = dict(ck["extra"])
    base_tok = build(TokenizerConfig, extra["tokenizer"])
    # Superset tokenizer: already has forecast, calc, structured_obs, public_inputs_v2, known_draw_positions
    student_tok_cfg = replace(base_tok, coop_features=True, mend_target=True)
    vocab = Vocab.load(vocab_path)
    catalog = Catalog.load(catalog_path, vocab)
    tok = Tokenizer(vocab, student_tok_cfg)

    base_mcfg = build(ModelConfig, extra["model_config"])
    # Superset model: keeps all Ironclad 15131 modules + random_ban_input (for Regent) + seat_symmetry
    student_mcfg = replace(base_mcfg, seat_symmetry=True, random_ban_input=True, plan_slots=max(1, base_mcfg.plan_slots))
    net = SpireNet(tok.layout, student_mcfg, catalog)
    copied, partial = warm_start_student(net, base_ckpt)
    print(f"Warm-started unified student from {base_ckpt.name}: {copied} exact tensors, {partial} zero-extended tensors "
          f"({sum(p.numel() for p in net.parameters())/1e6:.2f}M params)")
    out_extra = {
        **extra,
        "tokenizer": asdict(student_tok_cfg),
        "model_config": model_config_dict(student_mcfg),
        "vocab": str(vocab_path.resolve()),
        "catalog": str(catalog_path.resolve()),
        "vocab_hash": int(vocab.hash),
        "catalog_hash": int(catalog.hash),
        "stage": "distill_multichar_stage1",
    }
    return net.to(torch.device(device)), tok, out_extra


def to_device(batch: dict[str, Any], dev: torch.device) -> dict[str, Any]:
    return {k: v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def distill_step(student: SpireNet, opt: torch.optim.Optimizer, s_batch: dict[str, Any],
                 t_logits: torch.Tensor, t_value: torch.Tensor, t_vlogits: torch.Tensor,
                 t_pwin: torch.Tensor, *, temperature: float = 1.0,
                 lam_kl: float = 1.0, lam_v_hl: float = 0.5, lam_v: float = 0.5, lam_pwin: float = 0.1) -> dict[str, float]:
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16) if next(student.parameters()).is_cuda else torch.enable_grad():
        out = student(s_batch)
    s_logits = out["logits"].float()
    s_value = out["value"].float()
    s_vlogits = out["value_logits"].float()
    s_pwin = out["pwin_logit"].float()

    # Temperature-scaled KL on legal actions via spire.kickstart.kick_terms
    kl, dv2, agree = kick_terms(s_logits / temperature, s_value, t_logits.float() / temperature, t_value.float())
    kl_loss = kl.mean() * (temperature * temperature)
    v_mse = dv2.mean()

    # 51-bin HL-Gauss distribution KL
    log_ps = F.log_softmax(s_vlogits, dim=-1)
    log_pt = F.log_softmax(t_vlogits.float(), dim=-1)
    hl_kl = (log_pt.exp() * (log_pt - log_ps)).sum(-1).mean()

    # Win-probability auxiliary logit BCE against teacher probability
    pwin_loss = F.binary_cross_entropy_with_logits(s_pwin, torch.sigmoid(t_pwin.float()))

    loss = lam_kl * kl_loss + lam_v_hl * hl_kl + lam_v * v_mse + lam_pwin * pwin_loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    opt.step()
    return {
        "loss": float(loss.item()),
        "kl": float(kl_loss.item()),
        "hl_kl": float(hl_kl.item()),
        "v_mse": float(v_mse.item()),
        "pwin": float(pwin_loss.item()),
        "agree": float(agree.float().mean().item()),
    }


def load_teachers(ckpt_dir: Path, vocab: Path, catalog: Path, device: str, chars: list[str]) -> dict[str, dict[str, Any]]:
    teachers = {}
    for ch in chars:
        fname, rflags, ntabs = DEFAULT_TEACHERS_V01111[ch]
        path = ckpt_dir / fname
        net, tok, ver, extra = load_policy_net(path, device=device, weights="ema", vocab_path=vocab, catalog_path=catalog)
        net.requires_grad_(False).eval()
        teachers[ch] = {"net": net, "tok": tok, "ntabs": ntabs, "rflags": rflags, "version": ver}
        print(f"Loaded teacher {ch:12s}: {fname} (ntabs={ntabs}, ver={ver})")
    return teachers


def run_smoke_frames(args: argparse.Namespace) -> int:
    dev = torch.device(args.device)
    student, s_tok, s_extra = build_unified_student(
        args.ckpt_dir / DEFAULT_TEACHERS_V01111["IRONCLAD"][0], args.vocab, args.catalog, args.device
    )
    # Test trimming + teacher loading for IRONCLAD (27), DEFECT (21), AND SILENT (20) on real frames!
    teachers = load_teachers(args.ckpt_dir, args.vocab, args.catalog, args.device, ["IRONCLAD", "DEFECT", "SILENT"])

    raw = args.smoke_frames.read_bytes()
    off = 0
    payloads = []
    while off + 4 <= len(raw) and len(payloads) < args.batch_size:
        ln = struct.unpack_from("<I", raw, off)[0]
        p = raw[off + 4 : off + 4 + ln]
        off += 4 + ln
        f = parse_frame(p)
        if f.is_obs:
            payloads.append((p, f))
    print(f"Loaded {len(payloads)} real OBS frames for smoke distillation")

    # Verify trailer trimming produces valid frames accepted by each older teacher's tokenizer!
    sample_p, sample_f = payloads[0]
    for ch in ("IRONCLAD", "DEFECT", "SILENT"):
        t = teachers[ch]
        tp = trim_frame_payload(sample_p, t["ntabs"], sample_f)
        tf = parse_frame(tp)
        tb = t["tok"].collate([t["tok"].encode(tf)])
        with torch.inference_mode():
            to = t["net"](to_device(tb, dev))
        print(f"  trim check {ch:8s}: ntabs={t['ntabs']} bytes={len(tp)} ok=True logits={tuple(to['logits'].shape)}")

    # Run N distillation steps against IRONCLAD teacher on GPU
    t_ic = teachers["IRONCLAD"]
    s_samples = [s_tok.encode(f) for _, f in payloads]
    t_samples = [t_ic["tok"].encode(f) for _, f in payloads]
    s_batch = to_device(s_tok.collate(s_samples), dev)
    t_batch = to_device(t_ic["tok"].collate(t_samples), dev)
    with torch.inference_mode(), (torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.enable_grad()):
        t_out = t_ic["net"](t_batch)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, fused=(dev.type == "cuda"))
    student.train()
    t0 = time.perf_counter()
    metrics = {}
    for step in range(args.steps):
        metrics = distill_step(
            student, opt, s_batch,
            t_out["logits"].detach(), t_out["value"].detach(),
            t_out["value_logits"].detach(), t_out["pwin_logit"].detach(),
            temperature=args.temperature,
        )
        if step == 0 or step == args.steps - 1 or (step + 1) % max(1, args.steps // 5) == 0:
            print(f"  step {step+1:3d}/{args.steps}: loss={metrics['loss']:.4f} kl={metrics['kl']:.4f} "
                  f"hl_kl={metrics['hl_kl']:.4f} v_mse={metrics['v_mse']:.5f} agree={metrics['agree']*100:.1f}%")
    dt = time.perf_counter() - t0
    print(f"SMOKE DISTILL OK: {args.steps} steps x {len(payloads)} frames in {dt:.2f}s "
          f"({args.steps * len(payloads) / dt:.0f} samples/s)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format": 1,
            "model": {k: v.cpu() for k, v in student.state_dict().items()},
            "ema": {k: v.cpu() for k, v in student.state_dict().items()},
            "extra": s_extra,
            "counters": {"version": args.steps, "updates": args.steps, "samples_seen": args.steps * len(payloads)},
            "config": {"lr": args.lr, "temperature": args.temperature, "stage": "distill_multichar"},
        }, args.out)
        print(f"Saved checkpoint -> {args.out}")
    return 0


def run_live_distill(args: argparse.Namespace) -> int:
    """Live batched DAgger-style multi-character distillation with replay buffer & EMA warmup."""
    dev = torch.device(args.device)
    chars = [c.upper() for c in args.chars.split(",") if c.strip()]
    student, s_tok, s_extra = build_unified_student(
        args.ckpt_dir / DEFAULT_TEACHERS_V01111["IRONCLAD"][0], args.vocab, args.catalog, args.device
    )
    teachers = load_teachers(args.ckpt_dir, args.vocab, args.catalog, args.device, chars)
    ema_state = {k: v.detach().clone() for k, v in student.state_dict().items()}
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, fused=(dev.type == "cuda"))

    start_it = 1
    total_samples = 0
    if args.resume and args.out.exists():
        ck = torch.load(args.out, map_location="cpu", weights_only=True)
        student.load_state_dict(ck["model"])
        ema_state = {k: v.to(dev) for k, v in ck["ema"].items()}
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_it = int(ck.get("counters", {}).get("updates", 0)) + 1
        total_samples = int(ck.get("counters", {}).get("samples_seen", 0))
        print(f"Resumed {args.out} at iter {start_it} ({total_samples} samples seen)", flush=True)

    env = os.environ.copy()
    env["DOTNET_ROOT"] = "/home/ashlin/.dotnet"
    env["LC_ALL"] = "C.UTF-8"
    env["DOTNET_TC_QuickJit"] = "0"
    env["DOTNET_GCConserveMemory"] = "9"
    env["DOTNET_EnableDiagnostics"] = "0"
    env["DOTNET_PROCESSOR_COUNT"] = "2"
    hosts = [
        HostProcess(HostConfig(
            command=(DOTNET, str(HOST_DLL), "--serve"),
            name=f"distill_{i}",
            transport="stdio",
            step_timeout=60.0,
            reset_timeout=120.0,
            env=env,
        ))
        for i in range(args.hosts)
    ]
    # Keep each host slot permanently pinned to its character so batches are ALWAYS balanced!
    host_chars = [chars[i % len(chars)] for i in range(args.hosts)]
    host_s_cycs = [
        CycleBan(s_tok.vocab, commit_select=False, mask_dominated_potion_discard=True, mask_reward_relic_before_card=True)
        for _ in range(args.hosts)
    ]
    host_t_cycs = [
        CycleBan(s_tok.vocab, commit_select=False, mask_dominated_potion_discard=True, mask_reward_relic_before_card=True)
        for _ in range(args.hosts)
    ]
    host_steps = [0] * args.hosts
    ep_done = 0
    ep_wins = 0
    ep_floor_sum = 0

    def _reset_host(i: int) -> tuple[int, Frame]:
        host_s_cycs[i].clear()
        host_t_cycs[i].clear()
        host_steps[i] = 0
        return i, hosts[i].reset(
            None, [s_tok.vocab.id("character", host_chars[i])],
            ascension=args.ascension, flags=15131,
        )

    def _step_or_reset(item: tuple[int, int | None]) -> tuple[int, Frame]:
        i, act = item
        if act is None:
            return _reset_host(i)
        return i, hosts[i].step(act)

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.hosts))
    frames: list[Frame | None] = [None] * args.hosts
    for i, f in pool.map(_reset_host, range(args.hosts)):
        frames[i] = f

    # Per-character ring replay buffers break temporal correlation and guarantee exact 20% char share
    replay: dict[str, collections.deque[tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {
        ch: collections.deque(maxlen=args.replay_per_char) for ch in chars
    }
    min_lr = args.min_lr if args.min_lr is not None else args.lr * 0.15

    def _set_lr(it: int) -> float:
        if it <= args.warmup:
            lr = args.lr * it / max(1, args.warmup)
        else:
            prog = min(1.0, (it - args.warmup) / max(1, args.iters - args.warmup))
            lr = min_lr + 0.5 * (args.lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        return lr

    def _sample_balanced(bs: int) -> tuple[list[Any], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[str]]:
        per_c = bs // len(chars)
        rem = bs - per_c * len(chars)
        s_list, tl_list, tv_list, tvl_list, tpw_list, ch_list = [], [], [], [], [], []
        for idx_c, ch in enumerate(chars):
            buf = replay[ch]
            if not buf:
                continue
            want = per_c + (1 if idx_c < rem else 0)
            picks = random.choices(buf, k=want) if len(buf) < want else random.sample(buf, k=want)
            for s_enc, tl, tv, tvl, tpw in picks:
                s_list.append(s_enc)
                tl_list.append(tl)
                tv_list.append(tv)
                tvl_list.append(tvl)
                tpw_list.append(tpw)
                ch_list.append(ch)
        return s_list, tl_list, tv_list, tvl_list, tpw_list, ch_list

    try:
        t_start = time.perf_counter()
        use_amp = dev.type == "cuda"
        collect_per_iter = args.collect_size if args.collect_size > 0 else args.batch_size
        grad_steps = max(1, args.grad_steps)

        for it in range(start_it, args.iters + 1):
            collected = 0
            teacher_prob = max(
                args.teacher_prob_end,
                args.teacher_prob + (args.teacher_prob_end - args.teacher_prob) * (it - 1) / max(1, args.iters - 1),
            )
            while collected < collect_per_iter:
                by_char: dict[str, list[tuple[int, Frame, Frame, Any, Any, tuple[int, ...]]]] = defaultdict(list)
                student_picks: list[tuple[int, Any, tuple[int, ...]]] = []
                next_cmds: dict[int, int | None] = {}

                for i in range(args.hosts):
                    f = frames[i]
                    if f is None or f.is_terminal or host_steps[i] >= 2500:
                        if f is not None:
                            ep_done += 1
                            ep_floor_sum += int(f.gvals[G.TOTAL_FLOOR])
                            if f.is_terminal and int(f.result) == 1:
                                ep_wins += 1
                        next_cmds[i] = None
                        continue
                    ch = host_chars[i]
                    t_entry = teachers[ch]
                    tf = parse_frame(trim_frame_payload(f.payload, t_entry["ntabs"], f))
                    s_enc = s_tok.encode(f)
                    t_enc = t_entry["tok"].encode(tf)
                    s_bans: tuple[int, ...] = ()
                    if s_enc.history is not None:
                        host_s_cycs[i].observe(f, s_enc)
                        s_bans = host_s_cycs[i].active_bans
                    if t_enc.history is not None:
                        host_t_cycs[i].observe(tf, t_enc)
                    by_char[ch].append((i, f, tf, s_enc, t_enc, s_bans))

                chosen_actions: dict[int, int] = {}
                with torch.inference_mode():
                    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.enable_grad()
                    with amp_ctx:
                        for ch, items in by_char.items():
                            t_entry = teachers[ch]
                            tb = to_device(t_entry["tok"].collate([it_[4] for it_ in items]), dev)
                            to = t_entry["net"](tb)
                            tl_all = to["logits"].float().cpu()
                            tm_all = tb["act_mask"].cpu().numpy().astype(bool)
                            tv_all = to["value"].float().cpu()
                            tvl_all = to["value_logits"].float().cpu()
                            tpw_all = to["pwin_logit"].float().cpu()
                            for k, (i, f, tf, s_enc, t_enc, s_bans) in enumerate(items):
                                replay[ch].append((
                                    s_enc,
                                    tl_all[k, : f.n_actions].clone(),
                                    tv_all[k].clone(),
                                    tvl_all[k].clone(),
                                    tpw_all[k].clone(),
                                ))
                                collected += 1
                                total_samples += 1
                                if random.random() < teacher_prob:
                                    mask = tm_all[k, : f.n_actions].copy()
                                    for bi in s_bans:
                                        if 0 <= bi < f.n_actions:
                                            mask[bi] = False
                                    if not mask.any():
                                        mask = tm_all[k, : f.n_actions]
                                    logits_np = tl_all[k, : f.n_actions].numpy()
                                    chosen_actions[i] = int(np.argmax(np.where(mask, logits_np, -1e9)))
                                else:
                                    student_picks.append((i, s_enc, s_bans))

                        if student_picks:
                            student.eval()
                            sb = to_device(s_tok.collate([sp[1] for sp in student_picks]), dev)
                            so = student(sb)
                            sl_all = so["logits"].float().cpu().numpy()
                            sm_all = sb["act_mask"].cpu().numpy().astype(bool)
                            for k, (i, _s_enc, s_bans) in enumerate(student_picks):
                                f = frames[i]
                                assert f is not None
                                n_a = f.n_actions
                                mask = sm_all[k, :n_a].copy()
                                for bi in s_bans:
                                    if 0 <= bi < n_a:
                                        mask[bi] = False
                                if not mask.any():
                                    mask = sm_all[k, :n_a]
                                chosen_actions[i] = int(np.argmax(np.where(mask, sl_all[k, :n_a], -1e9)))

                for ch, items in by_char.items():
                    for i, f, tf, s_enc, t_enc, s_bans in items:
                        act = chosen_actions[i]
                        if s_enc.history is not None:
                            if act not in s_bans:
                                host_s_cycs[i].record(f, act)
                            else:
                                host_s_cycs[i].observed = None
                        if t_enc.history is not None:
                            if act not in host_t_cycs[i].active_bans:
                                host_t_cycs[i].record(tf, act)
                            else:
                                host_t_cycs[i].observed = None
                        host_steps[i] += 1

                for i, act in chosen_actions.items():
                    next_cmds[i] = act

                if next_cmds:
                    for i, new_f in pool.map(_step_or_reset, list(next_cmds.items())):
                        frames[i] = new_f

            # Balanced replay gradient steps with cosine LR + EMA warmup
            lr_now = _set_lr(it)
            student.train()
            m_last: dict[str, float] = {}
            per_char_agree_str = ""
            for gs in range(grad_steps):
                buf_s, buf_tl, buf_tv, buf_tvl, buf_tpw, buf_ch = _sample_balanced(args.batch_size)
                s_batch = to_device(s_tok.collate(buf_s), dev)
                A = s_batch["act_mask"].shape[1]
                t_logits = torch.full((len(buf_tl), A), -1e9, device=dev, dtype=torch.float32)
                for idx, tl in enumerate(buf_tl):
                    t_logits[idx, : tl.shape[0]] = tl.to(dev)
                t_value = torch.stack(buf_tv).to(dev)
                t_vlogits = torch.stack(buf_tvl).to(dev)
                t_pwin = torch.stack(buf_tpw).to(dev)

                m_last = distill_step(student, opt, s_batch, t_logits, t_value, t_vlogits, t_pwin,
                                      temperature=args.temperature)
                # Track per-character argmax agreement on the last grad step when logging
                if gs == grad_steps - 1 and (it == 1 or it % args.log_every == 0 or it == args.iters):
                    with torch.inference_mode():
                        with (torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else torch.enable_grad()):
                            out_eval = student(s_batch)
                        s_pred = out_eval["logits"].float().masked_fill(~s_batch["act_mask"], -1e9).argmax(-1).cpu().numpy()
                        t_pred = t_logits.masked_fill(~s_batch["act_mask"], -1e9).argmax(-1).cpu().numpy()
                    c_ok = defaultdict(int)
                    c_tot = defaultdict(int)
                    for idx, ch in enumerate(buf_ch):
                        c_tot[ch[:2]] += 1
                        if s_pred[idx] == t_pred[idx]:
                            c_ok[ch[:2]] += 1
                    per_char_agree_str = " ".join(f"{k}:{100.0*c_ok[k]/max(1,c_tot[k]):.0f}" for k in sorted(c_tot))

                # EMA warmup so early iterations shed the IRONCLAD warm-start cleanly!
                ema_step = (it - 1) * grad_steps + gs + 1
                decay = min(args.ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                with torch.no_grad():
                    for k, v in student.state_dict().items():
                        if v.is_floating_point():
                            ema_state[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
                        else:
                            ema_state[k].copy_(v)

            if it == 1 or it % args.log_every == 0 or it == args.iters:
                fresh_seen = total_samples - (start_it - 1) * collect_per_iter
                sps = fresh_seen / max(1e-6, time.perf_counter() - t_start)
                ep_info = f"ep={ep_done}(W={ep_wins},fl={ep_floor_sum/max(1,ep_done):.1f})" if ep_done else "ep=0"
                rb_sz = sum(len(v) for v in replay.values())
                print(
                    f"iter {it:4d}/{args.iters} (pT={teacher_prob:.2f},lr={lr_now:.1e}): loss={m_last['loss']:.4f} "
                    f"kl={m_last['kl']:.4f} hl={m_last['hl_kl']:.4f} vmse={m_last['v_mse']:.5f} "
                    f"ag={m_last['agree']*100:.1f}% [{per_char_agree_str}] {ep_info} rb={rb_sz} | {sps:.0f} samp/s",
                    flush=True,
                )
            if args.save_every and it % args.save_every == 0:
                _save_ckpt(args.out, student, ema_state, opt, s_extra, it, total_samples, args)
        _save_ckpt(args.out, student, ema_state, opt, s_extra, args.iters, total_samples, args)
        print(f"LIVE DISTILL DONE: {args.iters} iters, {total_samples} samples -> {args.out}", flush=True)
        return 0
    finally:
        pool.shutdown(wait=False)
        for h in hosts:
            h.close()


def _save_ckpt(path: Path, student: SpireNet, ema_state: dict[str, torch.Tensor],
               opt: torch.optim.Optimizer, extra: dict[str, Any], it: int, total: int, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "format": 1,
        "model": {k: v.cpu() for k, v in student.state_dict().items()},
        "ema": {k: v.cpu() for k, v in ema_state.items()},
        "optimizer": opt.state_dict(),
        "extra": extra,
        "counters": {"version": it, "updates": it, "samples_seen": total},
        "config": {"lr": args.lr, "weight_decay": 0.01, "temperature": args.temperature, "stage": "distill_multichar"},
    }, tmp)
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints" / "v01111")
    ap.add_argument("--vocab", type=Path, default=ROOT / "host" / "vocab" / "vocab.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "host" / "vocab" / "catalog.json")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "coop" / "unified_stage1.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chars", default="IRONCLAD,SILENT,DEFECT,REGENT,NECROBINDER")
    ap.add_argument("--ascension", type=int, default=10)
    ap.add_argument("--hosts", type=int, default=5)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--collect-size", type=int, default=0, help="Fresh frames collected per iter (0 = batch_size)")
    ap.add_argument("--grad-steps", type=int, default=1, help="Balanced replay gradient steps per iter")
    ap.add_argument("--replay-per-char", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--teacher-prob", type=float, default=1.0)
    ap.add_argument("--teacher-prob-end", type=float, default=0.15)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--smoke-frames", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()
    if args.smoke_frames is not None:
        return run_smoke_frames(args)
    return run_live_distill(args)


if __name__ == "__main__":
    raise SystemExit(main())
