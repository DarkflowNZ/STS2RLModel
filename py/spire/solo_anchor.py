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
from typing import TYPE_CHECKING, Any, Sequence

import torch
from torch import Tensor

from .distributions import kind_coefficients
from .kickstart import file_sha256, kick_terms
from .model import ModelConfig, SpireNet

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
    ) -> None:
        self.teachers = teachers
        self.names = names
        self.sha256s = sha256s
        self.device = device
        self.autocast = autocast
        self.smooth = smooth
        self.clear_draw_pos: dict[int, bool] = dict(clear_draw_pos or {})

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
            else:
                assert not diffs, (
                    f"solo_anchor teacher {char_name} ({path}) tokenizer mismatch on {sorted(diffs)}: "
                    f"teacher={ {k: t_tok.get(k) for k in sorted(diffs)} }, "
                    f"student={ {k: s_tok.get(k) for k in sorted(diffs)} }"
                )
                with torch.random.fork_rng(devices=[]):
                    net = SpireNet(tok.layout, t_mcfg, catalog)
                net.load_state_dict(ck["ema"], strict=True)

            net = net.to(dev).eval().requires_grad_(False)
            teachers[cid] = net
            names[cid] = char_name
            sha256s[char_name] = file_sha256(path)

        smooth = torch.as_tensor(kind_coefficients(cfg.smooth), device=dev) if cfg.smooth else None
        return cls(teachers, names, sha256s, dev, autocast=autocast, smooth=smooth, clear_draw_pos=clear_draw_pos)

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
            sub_batch = {k: v.to(self.device) for k, v in tok.collate([micro_samples[j] for j in idxs]).items()}
            if self.clear_draw_pos.get(cid, False):
                from .schema import CardCol, Zone
                from .tokenize import Ent
                raw = sub_batch["raw"].clone()
                z_slot = tok.layout.slot(Ent.CARD, CardCol.ZONE)
                p_slot = tok.layout.slot(Ent.CARD, CardCol.POS)
                is_draw_card = (sub_batch["types"] == int(Ent.CARD)) & (raw[:, z_slot] == int(Zone.DRAW))
                raw[:, p_slot] = torch.where(is_draw_card, raw.new_full((), -1), raw[:, p_slot])
                sub_batch["raw"] = raw
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                t_out = self.teachers[cid](sub_batch)
            t_logits = t_out["logits"].float()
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
