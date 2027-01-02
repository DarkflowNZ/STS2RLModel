"""Multi-teacher per-character solo KL anchoring for co-op training.

Allows a multi-character / co-op student (e.g. ``coop-multichar-v2``) to keep a KL (and optional
value MSE) anchor toward frozen per-character solo specialist checkpoints on solo (or matched-char)
decisions without resetting training or restricting ``confident_keep < 1.0``.

Uses :func:`spire.kickstart.kick_terms` and :func:`spire.kickstart.file_sha256` directly.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from ._gpu_lock import yield_if_contended
from .distributions import kind_coefficients
from .kickstart import file_sha256, kick_terms
from .model import ModelConfig, SpireNet, prepare_batch_for_device

if TYPE_CHECKING:
    from .tokenize import Tokenizer
    from .vocab import Catalog

N_ANCHOR_ACC = 5
"""Device sums per update: ``[kl_sum, dv2_sum, agree_sum, pol_steps, valid_steps]``."""


@dataclass(frozen=True)
class SoloAnchorConfig:
    """Configuration for per-character frozen solo teacher anchoring (default OFF)."""

    teachers: tuple[tuple[str, str], ...] = ()  # ((CHAR_NAME, checkpoint_path), ...)
    pi_coef: float = 0.05
    v_coef: float = 0.0
    solo_only: bool = True
    smooth: tuple[tuple[int, float], ...] = ()  # ((decision_kind, eps), ...)

    def __post_init__(self) -> None:
        if isinstance(self.teachers, list):
            object.__setattr__(self, "teachers", tuple(tuple(pair) for pair in self.teachers))
        if isinstance(self.smooth, list):
            object.__setattr__(self, "smooth", tuple(tuple(pair) for pair in self.smooth))
        seen: set[str] = set()
        norm: list[tuple[str, str]] = []
        for pair in self.teachers:
            assert isinstance(pair, (tuple, list)) and len(pair) == 2, (
                f"solo_anchor.teachers entry must be (char, path), got {pair!r}"
            )
            char_name, ckpt_path = str(pair[0]).strip().upper(), str(pair[1]).strip()
            assert char_name, "solo_anchor.teachers character name must be non-empty"
            assert ckpt_path, f"solo_anchor.teachers checkpoint path for {char_name} must be non-empty"
            assert char_name not in seen, f"duplicate solo_anchor teacher for character {char_name}"
            seen.add(char_name)
            norm.append((char_name, ckpt_path))
        object.__setattr__(self, "teachers", tuple(norm))
        assert math.isfinite(self.pi_coef) and self.pi_coef >= 0.0, (
            f"solo_anchor.pi_coef {self.pi_coef}: must be finite >= 0"
        )
        assert math.isfinite(self.v_coef) and self.v_coef >= 0.0, (
            f"solo_anchor.v_coef {self.v_coef}: must be finite >= 0"
        )
        kind_coefficients(self.smooth)
        assert all(eps <= 1.0 for _, eps in self.smooth), "solo_anchor.smooth eps must be <= 1"

    @property
    def on(self) -> bool:
        return bool(self.teachers)


def _norm_tok_dict(cfg: Any) -> dict[str, Any]:
    d = json.loads(json.dumps(asdict(cfg)))
    d.pop("removal_ratings", None)
    return d


@dataclass
class AnchorCache:
    row_to_slot: Tensor
    row_to_slot_np: np.ndarray
    t_logits: Tensor
    t_value: Tensor


def _dominated_potion_discard_mask(
    collated: Mapping[str, Tensor],
    tok: "Tokenizer",
    a_width: int,
    exempt_combat: frozenset[int],
    exempt_non_combat: frozenset[int],
    exempt_non_combat_full: frozenset[int],
    entropic_id: int,
) -> Tensor:
    from .cycle import _POTION_GAIN_ALWAYS_KINDS, _POTION_GAIN_IF_OFFER_KINDS
    from .schema import ActionCol, G, ItemZone, Kind, OptionCol, PotionCol, RelicCol, SeatCol, Table, Verb
    from .tokenize import Ent

    types = collated["types"].detach().cpu().numpy()
    raw = collated["raw"].detach().cpu().numpy()
    act_mask = collated["act_mask"].detach().cpu().numpy()
    B = int(act_mask.shape[0])
    A = min(int(act_mask.shape[1]), int(a_width))
    out = np.zeros((B, a_width), dtype=bool)
    if B == 0 or A == 0:
        return torch.from_numpy(out)

    lay = tok.layout
    g_kind_s = lay.slot(Ent.GLOBAL, G.KIND)
    d_seat_s = lay.slot(Ent.DECISION, G.ACTING_SEAT)
    s_slots_s = lay.slot(Ent.SEAT, SeatCol.POTION_SLOTS)
    r_zone_s = lay.slot(Ent.RELIC, RelicCol.ZONE)
    r_id_s = lay.slot(Ent.RELIC, RelicCol.RELIC_ID)
    p_zone_s = lay.slot(Ent.POTION, PotionCol.ZONE)
    p_id_s = lay.slot(Ent.POTION, PotionCol.POTION_ID)
    o_reft_s = lay.slot(Ent.OPTION, OptionCol.REF_TABLE)
    a_verb_s = lay.slot(Ent.ACTION, ActionCol.VERB)

    g_pos = np.flatnonzero(types == int(Ent.GLOBAL))
    if g_pos.size != B:
        return torch.from_numpy(out)
    ends = np.append(g_pos[1:], len(types))

    z_owned = int(ItemZone.OWNED)
    z_offer = int(ItemZone.OFFER)
    v_discard = int(Verb.DISCARD_POTION)
    t_potions = int(Table.POTIONS)
    k_combat = int(Kind.COMBAT)
    has_exempt = bool(exempt_combat or exempt_non_combat or exempt_non_combat_full)

    for b in range(B):
        lo = int(g_pos[b])
        hi = int(ends[b])
        bt = types[lo:hi]
        br = raw[lo:hi]
        act_local = np.flatnonzero(bt == int(Ent.ACTION))
        n_act = min(A, int(act_local.size))
        if n_act == 0:
            continue
        act_local = act_local[:n_act]
        verbs = br[act_local, a_verb_s]
        disc_idx = np.flatnonzero(verbs == v_discard)
        if disc_idx.size == 0:
            continue
        legal_row = act_mask[b, :n_act]
        legal_cnt = int(legal_row.sum())
        if disc_idx.size >= legal_cnt or legal_cnt <= 1:
            continue

        kind = int(br[0, g_kind_s])
        in_combat = kind == k_combat
        dec_local = np.flatnonzero(bt == int(Ent.DECISION))
        seat_idx = int(br[dec_local[0], d_seat_s]) if dec_local.size else 0

        owned_relics: set[int] = set()
        if has_exempt:
            rel_local = np.flatnonzero(bt == int(Ent.RELIC))
            if rel_local.size:
                rz = br[rel_local, r_zone_s]
                owned_relics = {int(br[i, r_id_s]) for i in rel_local[rz == z_owned]}
            if owned_relics:
                if in_combat and (owned_relics & exempt_combat):
                    continue
                if not in_combat and (owned_relics & exempt_non_combat):
                    continue

        seat_local = np.flatnonzero(bt == int(Ent.SEAT))
        if seat_local.size == 0:
            continue
        slots = int(br[seat_local[min(max(seat_idx, 0), seat_local.size - 1)], s_slots_s])
        pot_local = np.flatnonzero(bt == int(Ent.POTION))
        owned = 0
        has_offer = False
        if pot_local.size:
            pz = br[pot_local, p_zone_s]
            owned = int((pz == z_owned).sum())
            has_offer = bool((pz == z_offer).any())

        if owned >= slots:
            if not in_combat and (owned_relics & exempt_non_combat_full):
                continue
            if kind in _POTION_GAIN_ALWAYS_KINDS:
                continue
            if kind in _POTION_GAIN_IF_OFFER_KINDS:
                if has_offer:
                    continue
                opt_local = np.flatnonzero(bt == int(Ent.OPTION))
                if opt_local.size and bool((br[opt_local, o_reft_s] == t_potions).any()):
                    continue

        if entropic_id > 0 and pot_local.size:
            has_entropic = bool((br[pot_local, p_id_s] == entropic_id).any())
            if has_entropic:
                continue
        disc_dom = [int(a) for a in disc_idx]
        if disc_dom and len(disc_dom) < legal_cnt:
            for a in disc_dom:
                out[b, a] = True
    return torch.from_numpy(out)


class SoloAnchorBank:
    """Collection of frozen per-character solo teacher networks on one device."""

    def __init__(
        self,
        teachers: dict[int, SpireNet],
        names: dict[int, str],
        sha256s: dict[str, str],
        device: torch.device,
        *,
        autocast: bool = True,
        smooth: Tensor | None = None,
        clear_draw_pos: dict[int, bool] | None = None,
        mask_dom_potion: dict[int, bool] | None = None,
        potion_exempt: tuple[frozenset[int], frozenset[int], frozenset[int]] | None = None,
        entropic_brew_id: int = -1,
    ) -> None:
        self.teachers = teachers
        self.names = names
        self.sha256s = sha256s
        self.device = device
        self.autocast = autocast
        self.smooth = smooth
        self.clear_draw_pos: dict[int, bool] = dict(clear_draw_pos or {})
        self.mask_dom_potion: dict[int, bool] = dict(mask_dom_potion or {})
        self.potion_exempt = potion_exempt or (frozenset(), frozenset(), frozenset())
        self.entropic_brew_id = int(entropic_brew_id)

    @classmethod
    def load(
        cls,
        cfg: SoloAnchorConfig,
        tok: "Tokenizer",
        catalog: "Catalog | None",
        device: torch.device | str,
        *,
        autocast: bool = True,
    ) -> "SoloAnchorBank":
        """Load every configured solo teacher checkpoint (auto-adapting ``coop_features``/``mend_target``)."""
        from .coop_migration import migrate_coop_features_weights
        from .tokenize import TokenizerConfig

        assert cfg.on, "SoloAnchorBank.load requires solo_anchor.teachers to be non-empty"
        dev = torch.device(device)
        char_cat = tok.vocab["character"]
        s_tok = _norm_tok_dict(tok.config)
        cat_hash = 0 if catalog is None else int(catalog.hash)

        teachers: dict[int, SpireNet] = {}
        names: dict[int, str] = {}
        sha256s: dict[str, str] = {}
        clear_draw_pos: dict[int, bool] = {}
        mask_dom_potion: dict[int, bool] = {}
        for char_name, raw_path in cfg.teachers:
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(f"solo_anchor teacher for {char_name} not found: {path}")
            if char_name not in char_cat.index:
                raise KeyError(f"solo_anchor teacher character {char_name!r} not in vocab['character']")
            cid = char_cat.index[char_name]
            ck = torch.load(path, map_location="cpu", weights_only=True)
            assert ck.get("format") == 1, f"{path}: not a learner checkpoint (format != 1)"
            extra = ck["extra"]
            assert int(extra["vocab_hash"]) == int(tok.layout.vocab_hash), (
                f"solo_anchor teacher {char_name} ({path}) vocab_hash "
                f"{extra['vocab_hash']} != student {tok.layout.vocab_hash}"
            )
            assert int(extra["catalog_hash"]) == cat_hash, (
                f"solo_anchor teacher {char_name} ({path}) catalog_hash "
                f"{extra['catalog_hash']} != student {cat_hash}"
            )

            t_mcfg = ModelConfig(**extra["model_config"])
            t_tcfg = TokenizerConfig(**extra["tokenizer"])
            t_tok = _norm_tok_dict(t_tcfg)

            diffs = {k for k in set(t_tok) | set(s_tok) if t_tok.get(k) != s_tok.get(k)}
            adaptable = {
                "coop_features",
                "mend_target",
                "public_inputs_v2",
                "structured_obs",
                "known_draw_positions",
                "mask_reward_relic_before_card",
                "mask_dominated_potion_discard",
            }
            if diffs and diffs <= adaptable:
                can_adapt = (
                    ("coop_features" not in diffs or (not t_tcfg.coop_features and tok.config.coop_features))
                    and ("mend_target" not in diffs or (not t_tcfg.mend_target and tok.config.mend_target))
                    and ("public_inputs_v2" not in diffs or (not t_tcfg.public_inputs_v2 and tok.config.public_inputs_v2))
                    and ("structured_obs" not in diffs or (not t_tcfg.structured_obs and tok.config.structured_obs))
                    and ("known_draw_positions" not in diffs or (not t_tcfg.known_draw_positions and tok.config.known_draw_positions))
                )
                assert can_adapt, (
                    f"solo_anchor teacher {char_name} ({path}) cannot be adapted to student tokenizer "
                    f"(teacher={ {k: t_tok.get(k) for k in sorted(diffs)} }, "
                    f"student={ {k: s_tok.get(k) for k in sorted(diffs)} })"
                )
                if "public_inputs_v2" in diffs:
                    t_mcfg = replace(t_mcfg, public_inputs_v2=True)
                if "structured_obs" in diffs:
                    t_mcfg = replace(t_mcfg, structured_obs=True)
                with torch.random.fork_rng(devices=[]):
                    net = SpireNet(tok.layout, t_mcfg, catalog)
                if diffs & {"coop_features", "mend_target"}:
                    sd = migrate_coop_features_weights(ck["ema"], net, tok.layout)
                else:
                    sd = dict(ck["ema"])
                if diffs & {"public_inputs_v2", "structured_obs"}:
                    fresh = net.state_dict()
                    prefixes = tuple(
                        f"{mod}." for mod in ("public_inputs_v2", "structured_obs") if mod in diffs
                    )
                    for key, tensor in fresh.items():
                        if key.startswith(prefixes) and key not in sd:
                            sd[key] = tensor
                net.load_state_dict(sd, strict=True)
                if "known_draw_positions" in diffs:
                    clear_draw_pos[cid] = True
                if (
                    "mask_dominated_potion_discard" in diffs
                    and t_tcfg.mask_dominated_potion_discard
                    and not tok.config.mask_dominated_potion_discard
                ):
                    mask_dom_potion[cid] = True
            else:
                assert not diffs, (
                    f"solo_anchor teacher {char_name} ({path}) tokenizer mismatch on {sorted(diffs)}: "
                    f"teacher={ {k: t_tok.get(k) for k in sorted(diffs)} }, "
                    f"student={ {k: s_tok.get(k) for k in sorted(diffs)} }"
                )
                with torch.random.fork_rng(devices=[]):
                    net = SpireNet(tok.layout, t_mcfg, catalog)
                net.load_state_dict(ck["ema"], strict=True)

            net._compile_mechs = False
            net = net.to(dev).eval().requires_grad_(False)
            teachers[cid] = net
            names[cid] = char_name
            sha256s[char_name] = file_sha256(path)

        smooth = torch.as_tensor(kind_coefficients(cfg.smooth), device=dev) if cfg.smooth else None
        from .cycle import entropic_brew_potion_id, potion_discard_exempt_relic_groups
        pot_exempt = potion_discard_exempt_relic_groups(tok.vocab) if mask_dom_potion else (frozenset(), frozenset(), frozenset())
        entropic_id = entropic_brew_potion_id(tok.vocab) if mask_dom_potion else -1
        return cls(
            teachers, names, sha256s, dev, autocast=autocast, smooth=smooth,
            clear_draw_pos=clear_draw_pos, mask_dom_potion=mask_dom_potion,
            potion_exempt=pot_exempt, entropic_brew_id=entropic_id,
        )

    def precompute(
        self,
        samples: Sequence[Any],
        rows: np.ndarray,
        tok: "Tokenizer",
        cfg: SoloAnchorConfig,
        *,
        n_total: int | None = None,
        micro_tokens: int = 32768,
        max_batch: int = 512,
    ) -> AnchorCache:
        total = len(samples) if n_total is None else int(n_total)
        row_to_slot_np = np.full(total, -1, dtype=np.int64)
        groups: dict[int, list[tuple[int, int]]] = {}
        is_block = hasattr(samples, "cond")
        if is_block:
            rows_arr = np.asarray(rows, dtype=np.int64)
            cond_arr = samples.cond[rows_arr]
            toks_arr = samples.counts[rows_arr, 0]
            if cfg.solo_only:
                keep = cond_arr[:, 1] == 1
                rows_arr = rows_arr[keep]
                cond_arr = cond_arr[keep]
                toks_arr = toks_arr[keep]
            cids_arr = cond_arr[:, 2].astype(np.int64)
            for cid in np.unique(cids_arr).tolist():
                if cid in self.teachers:
                    m = cids_arr == cid
                    groups[cid] = list(zip(toks_arr[m].astype(int).tolist(), rows_arr[m].astype(int).tolist()))
        else:
            for r in rows:
                ri = int(r)
                s = samples[ri]
                cond = s.cond
                ntok = int(s.n_tokens)
                if cfg.solo_only and int(cond[1]) != 1:
                    continue
                cid = int(cond[2])
                if cid in self.teachers:
                    groups.setdefault(cid, []).append((ntok, ri))
        if not groups:
            return AnchorCache(
                row_to_slot=torch.as_tensor(row_to_slot_np, dtype=torch.long, device=self.device),
                row_to_slot_np=row_to_slot_np,
                t_logits=torch.empty((0, 0), dtype=torch.float32, device=self.device),
                t_value=torch.empty((0,), dtype=torch.float32, device=self.device),
            )
        use_amp = self.autocast and self.device.type == "cuda"
        b_cap = max(512, int(max_batch))
        t_cap = max(65536, int(micro_tokens))
        chunks: list[tuple[list[int], Tensor, Tensor]] = []
        max_a = 0
        total_m = 0
        with torch.inference_mode():
            for cid, items in groups.items():
                items.sort(key=lambda x: x[0])
                batches: list[list[int]] = []
                cur_batch: list[int] = []
                for ntok, ri in items:
                    nt = max(1, ntok)
                    if cur_batch and (len(cur_batch) >= b_cap or (len(cur_batch) + 1) * nt > t_cap):
                        batches.append(cur_batch)
                        cur_batch = []
                    cur_batch.append(ri)
                if cur_batch:
                    batches.append(cur_batch)
                clear_pos = self.clear_draw_pos.get(cid, False)
                mask_dom = self.mask_dom_potion.get(cid, False)
                if clear_pos:
                    from .schema import CardCol, Zone
                    from .tokenize import Ent
                    z_slot = tok.layout.slot(Ent.CARD, CardCol.ZONE)
                    p_slot = tok.layout.slot(Ent.CARD, CardCol.POS)
                t_net = self.teachers[cid]
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
                    for b_rows in batches:
                        yield_if_contended()
                        collated = (
                            tok.collate_block(samples, np.asarray(b_rows, dtype=np.int64))
                            if is_block and hasattr(tok, "collate_block")
                            else tok.collate([samples[r] for r in b_rows])
                        )
                        sub_batch = prepare_batch_for_device(collated, t_net, self.device, non_blocking=True)
                        if clear_pos:
                            raw = sub_batch["raw"].clone()
                            is_draw_card = (sub_batch["types"] == int(Ent.CARD)) & (raw[:, z_slot] == int(Zone.DRAW))
                            raw[:, p_slot] = torch.where(is_draw_card, raw.new_full((), -1), raw[:, p_slot])
                            sub_batch["raw"] = raw
                        t_out = t_net(sub_batch)
                        tl = t_out["logits"].float()
                        if mask_dom:
                            dom = _dominated_potion_discard_mask(
                                collated, tok, int(tl.shape[1]),
                                *self.potion_exempt, self.entropic_brew_id,
                            )
                            tl = tl.masked_fill(dom.to(tl.device), float("-inf"))
                        tv = t_out["value"].float()
                        chunks.append((b_rows, tl, tv))
                        max_a = max(max_a, int(tl.shape[1]))
                        total_m += len(b_rows)
        all_logits = torch.full((total_m, max_a), float("-inf"), dtype=torch.float32, device=self.device)
        all_value = torch.empty((total_m,), dtype=torch.float32, device=self.device)
        cur = 0
        with torch.no_grad():
            for b_rows, tl, tv in chunks:
                n_b = len(b_rows)
                a_b = int(tl.shape[1])
                all_logits[cur:cur + n_b, :a_b] = tl
                all_value[cur:cur + n_b] = tv
                row_to_slot_np[np.asarray(b_rows, dtype=np.int64)] = np.arange(cur, cur + n_b, dtype=np.int64)
                cur += n_b
        row_to_slot = torch.as_tensor(row_to_slot_np, dtype=torch.long, device=self.device)
        return AnchorCache(
            row_to_slot=row_to_slot,
            row_to_slot_np=row_to_slot_np,
            t_logits=all_logits,
            t_value=all_value,
        )

    def compute_loss_cached(
        self,
        cache: AnchorCache,
        row_indices: Tensor,
        s_logits: Tensor,
        s_value: Tensor,
        pmf: Tensor,
        den_pol: Tensor | float,
        den_all: Tensor | float,
        kinds: Tensor | None,
        cfg: SoloAnchorConfig,
        acc: Tensor,
        *,
        has_anchor: bool | None = None,
        anch_pos: Tensor | None = None,
        sub_slots: Tensor | None = None,
    ) -> Tensor:
        if has_anchor is False:
            return s_logits.new_zeros(())
        if anch_pos is not None and sub_slots is not None:
            t_logits = cache.t_logits[sub_slots]
            t_value = cache.t_value[sub_slots]
            eps_sub = None if (self.smooth is None or kinds is None) else self.smooth[kinds[anch_pos]]
            s_log_sub = s_logits[anch_pos]
            s_val_sub = s_value[anch_pos]
            pmf_sub = pmf[anch_pos]
        else:
            slots = cache.row_to_slot[row_indices]
            anch = slots >= 0
            if has_anchor is None and not bool(anch.any()):
                return s_logits.new_zeros(())
            pos = torch.nonzero(anch, as_tuple=False).squeeze(1)
            sub_slots = slots[pos]
            t_logits = cache.t_logits[sub_slots]
            t_value = cache.t_value[sub_slots]
            eps_sub = None if (self.smooth is None or kinds is None) else self.smooth[kinds[pos]]
            s_log_sub = s_logits[pos]
            s_val_sub = s_value[pos]
            pmf_sub = pmf[pos]
        a_full = int(s_logits.shape[1])
        if t_logits.shape[1] < a_full:
            pad = torch.full(
                (t_logits.shape[0], a_full - t_logits.shape[1]),
                float("-inf"),
                dtype=t_logits.dtype,
                device=t_logits.device,
            )
            t_logits = torch.cat([t_logits, pad], dim=1)
        elif t_logits.shape[1] > a_full:
            t_logits = t_logits[:, :a_full]
        kl, dv2, agree = kick_terms(s_log_sub, s_val_sub, t_logits, t_value, eps_sub)
        valid_sub = torch.ones_like(pmf_sub)
        loss = s_logits.new_zeros(())
        if cfg.pi_coef > 0.0:
            loss = loss + cfg.pi_coef * (kl * pmf_sub).sum() / den_pol
        if cfg.v_coef > 0.0:
            loss = loss + cfg.v_coef * 0.5 * (dv2 * valid_sub).sum() / den_all
        with torch.no_grad():
            acc.add_(
                torch.stack([
                    (kl * pmf_sub).sum(),
                    (dv2 * valid_sub).sum(),
                    (agree.float() * pmf_sub).sum(),
                    pmf_sub.sum(),
                    valid_sub.sum(),
                ])
            )
        return loss

    def compute_loss(
        self,
        micro_samples: Sequence[Any],
        s_logits: Tensor,
        s_value: Tensor,
        pmf: Tensor,
        den_pol: Tensor | float,
        den_all: Tensor | float,
        kinds: Tensor | None,
        tok: "Tokenizer",
        cfg: SoloAnchorConfig,
        acc: Tensor,
    ) -> Tensor:
        """Compute anchored KL + optional value MSE over matched rows in one micro-batch."""
        groups: dict[int, list[int]] = {}
        for j, s in enumerate(micro_samples):
            if cfg.solo_only and int(s.cond[1]) != 1:
                continue
            cid = int(s.cond[2])
            if cid in self.teachers:
                groups.setdefault(cid, []).append(j)
        if not groups:
            return s_logits.new_zeros(())

        loss = s_logits.new_zeros(())
        a_full = int(s_logits.shape[1])
        use_amp = self.autocast and self.device.type == "cuda"
        for cid, idxs in groups.items():
            collated = tok.collate([micro_samples[j] for j in idxs])
            sub_batch = {k: v.to(self.device) for k, v in collated.items()}
            if self.clear_draw_pos.get(cid, False):
                from .schema import CardCol, Zone
                from .tokenize import Ent
                raw = sub_batch["raw"].clone()
                z_slot = tok.layout.slot(Ent.CARD, CardCol.ZONE)
                p_slot = tok.layout.slot(Ent.CARD, CardCol.POS)
                is_draw_card = (sub_batch["types"] == int(Ent.CARD)) & (raw[:, z_slot] == int(Zone.DRAW))
                raw[:, p_slot] = torch.where(is_draw_card, raw.new_full((), -1), raw[:, p_slot])
                sub_batch["raw"] = raw
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp, cache_enabled=False):
                t_out = self.teachers[cid](sub_batch)
            t_logits = t_out["logits"].float()
            if self.mask_dom_potion.get(cid, False):
                dom = _dominated_potion_discard_mask(
                    collated, tok, int(t_logits.shape[1]),
                    *self.potion_exempt, self.entropic_brew_id,
                )
                t_logits = t_logits.masked_fill(dom.to(t_logits.device), float("-inf"))
            t_value = t_out["value"].float()
            if t_logits.shape[1] < a_full:
                pad = torch.full(
                    (t_logits.shape[0], a_full - t_logits.shape[1]),
                    float("-inf"),
                    dtype=t_logits.dtype,
                    device=t_logits.device,
                )
                t_logits = torch.cat([t_logits, pad], dim=1)
            elif t_logits.shape[1] > a_full:
                t_logits = t_logits[:, :a_full]

            idx_t = torch.as_tensor(idxs, dtype=torch.long, device=self.device)
            eps_sub = None if (self.smooth is None or kinds is None) else self.smooth[kinds[idx_t]]
            s_log_sub = s_logits[idx_t]
            s_val_sub = s_value[idx_t]
            pmf_sub = pmf[idx_t]
            kl, dv2, agree = kick_terms(s_log_sub, s_val_sub, t_logits, t_value, eps_sub)
            valid_sub = torch.ones_like(pmf_sub)
            if cfg.pi_coef > 0.0:
                loss = loss + cfg.pi_coef * (kl * pmf_sub).sum() / den_pol
            if cfg.v_coef > 0.0:
                loss = loss + cfg.v_coef * 0.5 * (dv2 * valid_sub).sum() / den_all
            with torch.no_grad():
                acc.add_(
                    torch.stack([
                        (kl * pmf_sub).sum(),
                        (dv2 * valid_sub).sum(),
                        (agree.float() * pmf_sub).sum(),
                        pmf_sub.sum(),
                        valid_sub.sum(),
                    ])
                )
        return loss
