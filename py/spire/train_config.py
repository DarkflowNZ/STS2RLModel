from __future__ import annotations

import dataclasses
import json
import tomllib
import types
import typing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

import torch

from .actor import EpisodeDist
from .advice import parse_advice
from .critic import CriticConfig, carries_hidden
from .distributions import DEFAULT_POTION_EXPLORATION_ROOMS, resolve_room_ids
from .gym import PracticeConfig
from .hard_case import HardCaseConfig
from .host import real_host_spec
from .learner import PPOConfig, _EXIT_CONFIG_DEFAULTS
from .metrics import canonical_lineup
from .model import PRESETS, ModelConfig
from .plans import PlanLibrary
from .practice_config import ConstructedConfig
from .random_ban import RandomBanConfig
from .replica import normalize_replica_devices
from .rewards import RewardConfig
from .rollout import RolloutConfig
from .schema import RESET_FLAGS_DEFAULT, Kind, ResetFlag
from .synth import FakeHostConfig
from .tokenize import TokenizerConfig
from .vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

REPO = Path(__file__).resolve().parents[2]
PANEL_DIR = REPO / "eval" / "panels"


@dataclass(frozen=True)
class HostSection:
    """Which hosts to run. ``real = true``: the real SpireHost as described by the launch spec
    ``real_config`` (a TOML path; empty = ``py/configs/real_host.toml`` / ``$SPIRE_REAL_HOST_CONFIG``,
    :func:`spire.host.real_host_spec`) plus ``extra_args`` (e.g. ``["--hp", "99999"]``). Otherwise
    ``command`` = an explicit host command line; empty = ``scripts/fake_spirehost.py`` with ``fake``."""

    command: tuple[str, ...] = ()
    real: bool = False
    real_config: str = ""
    extra_args: tuple[str, ...] = ()
    fake: FakeHostConfig = field(default_factory=lambda: FakeHostConfig(hashes=False))
    fake_latency_ms: float = 0.0
    envs_per_actor: int = 16
    start_timeout: float = 120.0
    reset_timeout: float = 30.0
    step_timeout: float = 10.0
    max_restarts: int = 5
    restart_window: float = 600.0
    transport: str = "stdio"  # "stdio" | "pipe" (named pipes on one completion port, notes/transport-spec.md)
    priority: str = ""  # host process priority class ("" = inherit; spire.sysutil.PRIORITY_CLASSES)
    cpus: str = ""  # host CPU affinity ("" = any, "p" / "e" = performance / efficiency cores, "0,1,10-13")


@dataclass(frozen=True)
class ModelSection:
    preset: str = "2.5m"
    override: ModelConfig | None = None  # full explicit config instead of the preset
    seat_symmetry: bool = False  # explicit Stage A architecture; requires checkpoint migration on warm start
    critic: CriticConfig | None = None  # [model.critic]: the training-only critic tower (notes/critic/contract.md 5)
    value_bins: int = 0  # p12: HL-Gauss distributional value head (0 = scalar value_head)
    value_vmin: float = -0.5
    value_vmax: float = 2.5
    value_sigma: float = 0.05
    char_experts: int = 0  # p12: character-routed FFN experts per block (0 = off)
    char_expert_ff: int = 0
    relic_mech: bool = False  # zero-gated auto-parsed relic mechanism & trigger-state encoder
    class_mech: bool = False  # zero-gated class/card/var/potion mechanism encoder
    tactical_mech: bool = False  # direct zero-init PowerMech + Forecast + Map DAG DP + Shop/Event encoder
    plan_slots: int = 0  # plan-conditioned policy embedding slots (0 = off, omitted from config_dict)
    structured_obs: bool = False  # zero-init AoE var binding + FORECAST candidate grouping + Table 20 STRUCT_REF
    public_inputs_v2: bool = False  # zero-init Public Inputs v2 (TriggerArmed + Tables 21-26)
    random_ban_input: bool = False  # zero-init per-episode random-ban card-set conditioning (False = off)
    fool_mech: bool = False  # zero-init pure-Python Fool mechanism completion module (False = off)
    crystal_mech: bool = False  # zero-init pure-Python Crystal Sphere geometric mechanism module (False = off)
    class_deck_mech: bool = False  # zero-init pure-Python Class & Deck mechanism module (False = off)
    fight_win_head: bool = False  # zero-init per-combat win prediction aux head (False = off)

    def config(self) -> ModelConfig:
        config = self.override if self.override is not None else PRESETS[self.preset]
        config = dataclasses.replace(config, seat_symmetry=True) if self.seat_symmetry else config
        config = dataclasses.replace(config, relic_mech=True) if self.relic_mech else config
        config = dataclasses.replace(config, class_mech=True) if self.class_mech else config
        config = dataclasses.replace(config, tactical_mech=True) if self.tactical_mech else config
        config = dataclasses.replace(config, structured_obs=True) if self.structured_obs else config
        config = dataclasses.replace(config, public_inputs_v2=True) if self.public_inputs_v2 else config
        config = dataclasses.replace(config, random_ban_input=True) if self.random_ban_input else config
        config = dataclasses.replace(config, fool_mech=True) if self.fool_mech else config
        config = dataclasses.replace(config, crystal_mech=True) if self.crystal_mech else config
        config = dataclasses.replace(config, class_deck_mech=True) if self.class_deck_mech else config
        config = dataclasses.replace(config, fight_win_head=True) if self.fight_win_head else config
        assert self.critic is None or config.critic is None, "model.critic and model.override.critic: set one"
        config = dataclasses.replace(config, critic=self.critic) if self.critic is not None else config
        if self.value_bins != 0:
            assert self.override is None or self.override.value_bins == 0, \
                "model.value_bins and model.override.value_bins: set one"
            config = dataclasses.replace(config, value_bins=self.value_bins, value_vmin=self.value_vmin,
                                         value_vmax=self.value_vmax, value_sigma=self.value_sigma)
        else:
            assert (self.value_vmin, self.value_vmax, self.value_sigma) == (-0.5, 2.5, 0.05), \
                "model.value_vmin/vmax/sigma require model.value_bins > 0"
        if self.char_experts != 0 or self.char_expert_ff != 0:
            assert self.override is None or self.override.char_experts == 0, \
                "model.char_experts and model.override.char_experts: set one"
            config = dataclasses.replace(config, char_experts=self.char_experts, char_expert_ff=self.char_expert_ff)
        if self.plan_slots != 0:
            assert self.override is None or getattr(self.override, "plan_slots", 0) == 0, \
                "model.plan_slots and model.override.plan_slots: set one"
            config = dataclasses.replace(config, plan_slots=self.plan_slots)
        return config


@dataclass(frozen=True)
class ActorSection:
    actors: int = 1
    device: str = "cuda"
    devices: tuple[str, ...] = ()  # per-actor devices: actor slot k uses devices[k % len]; () = ``device`` for all
    use_graphs: bool = True
    temperature: float = 1.0
    max_batch: int = 128
    max_wait_ms: float = 1.0
    min_group: int = 16
    max_inflight: int = 2  # inference batches on the device at once (ActorConfig.max_inflight)
    report_interval: float = 5.0
    weight_poll_interval: float = 0.5
    reset_flags: int = int(RESET_FLAGS_DEFAULT)
    max_episode_decisions: int = 0  # per seat; RESET word 14 receives this times n_seats (0 = host default)
    pile_cap: int = 0  # cards in one seat's combat piles that end the episode as "pile_cap" (ActorConfig; 0 = off)
    pile_cap_exclude_exhaust: bool = False  # S53: count hand+draw+discard(+play) only, excluding exhaust pile
    priority: str = ""  # actor process priority class ("" = inherit; spire.sysutil.PRIORITY_CLASSES)
    cpus: str = ""  # actor CPU affinity ("" = any, "p" = performance cores, "0,1", spire.sysutil.parse_cpus)
    gpu_priority: str = ""  # WDDM GPU scheduling priority class of the actor process ("" = default "normal")
    switch_interval_ms: float = 0.0  # threads topology: sys.setswitchinterval (GIL hand-over; 0 = Python default)
    compile: bool = False  # torch.compile the inference forward replayed by the CUDA graphs (alt/speed)


@dataclass(frozen=True)
class LearnerSection:
    device: str = "cuda"
    allow_ppo_config_change: bool = False  # explicit resume-time algorithm change, weights/optimizer stay strict
    iteration_samples: int = 65536
    ring_capacity_samples: int = 1 << 20
    max_staleness: int | None = 4
    checkpoint_interval_s: float = 900.0
    milestone_every_updates: int = 0  # also keep ckpt/u<updates>.pt every N updates (0 = off)
    micro_tokens: int | None = 65536
    priority: str = ""  # learner process priority class ("" = inherit)
    cpus: str = ""  # learner CPU affinity ("" = any, "p" = performance cores, ...)
    gpu_priority: str = ""  # WDDM GPU scheduling priority class of the learner process ("" = default)
    blocking_sync: bool = True  # processes topology: CUDA waits block instead of spinning (frees 1-2 cores)
    fast: bool = True  # CUDA: asynchronous C-collation micro-steps (spire.trainstep)
    cuda_graphs: bool = True  # CUDA + fast: one CUDA graph per padded micro-batch shape
    compile: bool = False  # CUDA + fast: torch.compile the training forward (dynamic shapes; alt/speed: 1.5-1.7x)
    bag_atomic: bool = False  # atomic embedding-bag table gradient (model._BagSum; alt/speed: 1.1x)
    # back-pressure when the learner is the bottleneck (the segment backlog = samples received, not yet trained):
    #   "throttle"    actors stop launching inference while backlog >= backlog_high_iterations x iteration_samples
    #                 and resume at <= backlog_low_iterations x iteration_samples (hosts wait; no data is lost)
    #   "drop_oldest" the backlog is capped at backlog_high_iterations x iteration_samples, the oldest segments
    #                 are dropped (counted: ring.evicted_samples)
    #   "none"        backlog up to ring_capacity_samples; staleness bounded only by max_staleness (counted drops)
    backpressure: Literal["throttle", "drop_oldest", "none"] = "throttle"
    backlog_high_iterations: float = 2.0
    backlog_low_iterations: float = 1.0
    heartbeat_s: float = 900.0  # a learner loop silent this long (hung) stops the run like a dead learner
    # notes/next/pipeline-spec.md: a preparer thread takes and prepares (Learner.prepare: block, GAE, columns) the next
    # iteration while the card trains the current one; off = the sequential loop (config.json without the key)
    pipeline_prepare: bool = False
    # notes/next/dual-spec.md: "cuda:N" or ["cuda:1", "cuda:2", ...] = model replicas on those cards splitting every
    # minibatch's micro-batches across all 1 + N learner cards (spire.replica); "" = one learner card (omitted from
    # config.json)
    replica_device: str | tuple[str, ...] = ""
    # notes/next/round13-1119.md: the weights the actors act with, "online" (the trained model) or "ema" (its EMA,
    # ppo.ema_decay; the learner trains the online weights either way); "online" = config.json without the key
    acting_weights: Literal["online", "ema"] = "online"
    # notes/next/round21-1121.md: a taken sample whose behaviour probability is >= confident_tau goes into the
    # minibatches with probability confident_keep (Learner._kept_rows); iteration_samples still counts the TAKEN
    # samples; keep 1.0 = off (config.json without either key at its default)
    confident_keep: float = 1.0
    confident_tau: float = 0.95
    confident_exempt_kinds: tuple[int, ...] = ()  # p12: Kind ints always kept regardless of confident_keep
    confident_policy_only: bool = False  # keep all rows for value/aux losses; subsample only policy terms
    confident_unbiased_mode: Literal["off", "ipw_value", "state_only"] = "off"  # unbiased confident filter switch

    def __post_init__(self) -> None:
        devs = normalize_replica_devices(self.replica_device)
        norm: str | tuple[str, ...] = "" if not devs else (devs[0] if len(devs) == 1 else devs)
        if norm != self.replica_device:
            object.__setattr__(self, "replica_device", norm)


@dataclass(frozen=True)
class EvalSection:
    """Periodic panel evaluation during training (a separate process with its own hosts; eval games never enter
    training data, panel seeds are excluded from training). Every round plays the panel until complete or its
    wall-clock budget expires, reporting completed episodes and whether the round is partial, with the
    latest checkpoint's ``weights`` (EMA by default) greedily (``temperature = 0``), at most every ``interval_s``
    and only while eval decisions stay below ``max_fraction`` of the training decisions since the run started.
    The panel ``panel`` (``eval/panels/<name>.json``) is created before training if missing, from
    ``panel_seeds`` CSPRNG seeds x ``lineups`` x ``ascensions`` (empty = the training distribution's)."""

    enabled: bool = False
    panel: str = ""
    panel_seeds: int = 128
    lineups: tuple[str, ...] = ()
    ascensions: tuple[int, ...] = ()
    interval_s: float = 1800.0
    first_after_s: float = 600.0
    envs: int = 4  # host processes of the evaluator (count them against the machine's host budget)
    max_fraction: float = 0.03
    weights: Literal["ema", "online"] = "ema"
    temperature: float = 0.0  # 0 = greedy
    device: str = "cpu"  # "cpu" keeps the evaluator off the GPU (no third WDDM context)
    max_episode_decisions: int = 0  # per seat; use the same backstop as actor.max_episode_decisions
    round_budget_s: float = 1200.0  # stop the round cleanly after this wall-clock budget
    priority: str = "below_normal"
    results_dir: str = ""  # default: <repo>/eval/results

    def __post_init__(self) -> None:
        assert self.max_episode_decisions >= 0
        assert self.round_budget_s > 0
        canonical = tuple(canonical_lineup(lineup) for lineup in self.lineups)
        assert len(set(canonical)) == len(canonical), "duplicate canonical evaluation lineups"
        object.__setattr__(self, "lineups", canonical)


@dataclass(frozen=True)
class TrainConfig:
    run_name: str
    run_root: str = str(REPO / "runs")
    topology: Literal["processes", "threads"] = "processes"
    seed: int = 0
    duration_s: float | None = None
    max_updates: int | None = None
    vocab: str = "synthetic"  # "synthetic", "host" (real-host launch spec) or a vocab.json path
    catalog: str = "synthetic"  # "synthetic", "host", "none" or a catalog.json path
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelSection = field(default_factory=ModelSection)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    episodes: EpisodeDist = field(default_factory=EpisodeDist)
    actor: ActorSection = field(default_factory=ActorSection)
    hosts: HostSection = field(default_factory=HostSection)
    learner: LearnerSection = field(default_factory=LearnerSection)
    shm_mb: int = 256  # shared-memory ring per actor
    metrics_interval_s: float = 30.0
    gpu_interval_s: float = 15.0
    outcome_window: int = 2000
    heartbeat_timeout_s: float = 120.0
    max_actor_restarts: int = 20
    eval: EvalSection = field(default_factory=EvalSection)
    # practice fights (spire.gym, notes/gym/practice-spec.md): the last practice.actors actor slots fork RESAMPLE
    # copies of their games at the first decision of every fight (by measured difficulty); off with actors = 0.
    # Practice hosts: practice.host_config (a --search server of the dist of hosts.real_config), stdio transport
    practice: PracticeConfig = field(default_factory=PracticeConfig)
    # constructed door-fight practice (spire.constructed, notes/next/fool-80-1123.md §6.5 / §6.6): the last
    # constructed.actors actor slots run in-process Rust Cut #51 harvesters + CLONE_WITH_DECK sibling fights.
    constructed: ConstructedConfig = field(default_factory=ConstructedConfig)
    # hard-case loss replay & mid-run loss-fork (spire.hard_case, notes/next/review-1125.md §17): default OFF.
    hard_case: HardCaseConfig = field(default_factory=HardCaseConfig)
    # per-episode random card ban (spire.random_ban): default OFF (omitted from config_dict).
    random_ban: RandomBanConfig = field(default_factory=RandomBanConfig)
    # live sampling weights: the supervisor re-reads this JSON file ({"lineups": [[name, w], ...], "ascensions":
    # [[asc, w], ...]}; relative paths are inside the run directory) every sampling_poll_s, validates it, logs the
    # change and publishes it to the actors (sampling.active.json); an invalid file is rejected and logged
    sampling_file: str = "sampling.json"
    sampling_poll_s: float = 30.0
    dashboard_interval_s: float = 0.0  # > 0: the supervisor rewrites <run>/dashboard.html this often (and at the end)
    run_start: int = 0  # set by the supervisor: number of starts of this run (1 = fresh); seeds the episode streams
    resume_from: str = ""  # --resume-from: checkpoint to resume from instead of ckpt/latest.pt (e.g. a crash-*.pt)
    migrate_public_history: bool = False  # one-time CLI migration; never persisted as a resume default
    migrate_seat_symmetry: bool = False  # one-time CLI migration; never persisted as a resume default
    migrate_coop_features: bool = False  # one-time Stage B migration; cleared in persisted resume config
    migrate_forecast: bool = False  # one-time forecast migration (notes/forecast); cleared in persisted resume config
    migrate_calc: bool = False  # one-time calc migration (notes/calc); cleared in persisted resume config
    migrate_inputs2: bool = False  # one-time inputs-v2a migration (notes/inputs2/v2a.md 3); cleared likewise
    # one-time rules-mode changes (spire.rules); cleared in persisted resume config
    migrate_rules: bool = False  # tokenizer.rules_mode "mask" -> "teach" (no kickstart teacher; weights untouched)
    rules_free: bool = False  # "teach" -> "free" (weights untouched; the fade starts)
    reset_seat_symmetry_optimizer: bool = False  # explicit ablation; requires the one-time migration
    # one-time critic migration (notes/critic/contract.md 5): adds the tower to a checkpoint without it; cleared in the
    # persisted resume config, and config.json has no such key (tree p4's)
    migrate_critic: bool = False
    # one-time plan-conditioning migration: adds zero-init plan embedding weights; cleared in persisted resume config
    migrate_plan: bool = False
    # one-time structured_obs migration: adds zero-init AoE/FORECAST/STRUCT_REF weights; cleared in persisted resume config
    migrate_structured_obs: bool = False
    # one-time public_inputs_v2 migration: adds zero-init Public Inputs v2 weights; cleared in persisted resume config
    migrate_public_inputs_v2: bool = False
    # one-time random-ban-input migration: adds zero-init ban_cond_proj weights; cleared in persisted resume config
    migrate_random_ban_input: bool = False
    # one-time fool_mech migration: adds zero-init FoolMechModule weights; cleared in persisted resume config
    migrate_fool_mech: bool = False
    # one-time crystal_mech migration: adds zero-init CrystalMechModule weights; cleared in persisted resume config
    migrate_crystal_mech: bool = False
    # one-time class_deck_mech migration: adds zero-init ClassDeckMechModule weights; cleared in persisted resume config
    migrate_class_deck_mech: bool = False

    @property
    def run_dir(self) -> Path:
        return Path(self.run_root) / self.run_name


def build(cls: Any, data: Any) -> Any:
    """Recursively build dataclass ``cls`` from plain data (TOML / JSON); unknown keys raise."""
    if data is None:
        return None
    if isinstance(cls, type) and dataclasses.is_dataclass(cls):
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise TypeError(f"{cls.__name__}: expected a table, got {data!r}")
        hints = typing.get_type_hints(cls)
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
        return cls(**{k: build(hints[k], v) for k, v in data.items()})
    origin = typing.get_origin(cls)
    args = typing.get_args(cls)
    if origin in (typing.Union, types.UnionType):
        inner = [a for a in args if a is not type(None)]
        return build(inner[0], data) if len(inner) == 1 else data
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(build(args[0], x) for x in data)
        return tuple(build(a, x) for a, x in zip(args, data))
    if cls is float and isinstance(data, int):
        return float(data)
    return data


def load_config(path: str | Path, **overrides: Any) -> TrainConfig:
    p = Path(path)
    raw = tomllib.loads(p.read_text(encoding="utf-8")) if p.suffix == ".toml" else json.loads(p.read_text("utf-8"))
    raw.update({k: v for k, v in overrides.items() if v is not None})
    cfg = build(TrainConfig, raw)
    check_forecast_flags(cfg)
    check_practice(cfg)
    check_constructed(cfg)
    check_critic(cfg)
    check_pipeline(cfg)
    check_dual(cfg)
    check_acting(cfg)
    check_confident(cfg)
    check_plans(cfg)
    check_hard_case(cfg)
    check_random_ban(cfg)
    check_potion_exploration(cfg)
    return cfg


def _card(name: str) -> int | None:
    """The CUDA index of a device name ("cuda" = 0, "cuda:N" = N), None for any other device."""
    d = torch.device(name)
    return (d.index or 0) if d.type == "cuda" else None


def check_dual(cfg: TrainConfig) -> None:
    """``learner.replica_device`` (notes/next/dual-spec.md) is for the plain production configuration of the main line
    (fast path, CUDA graphs, compile, any rules mode, inputs v2a, kickstart, the pipelined prepare): it refuses, one
    message each, what it was not built for and any replica card that duplicates another or collides with another part
    of the run."""
    rds = normalize_replica_devices(cfg.learner.replica_device)
    if not rds:
        return
    p, ls = cfg.ppo, cfg.learner
    assert p.critic is None and cfg.model.config().critic is None, \
        "learner.replica_device refuses the critic (ppo.critic / model.critic)"
    assert not p.taste.on, "learner.replica_device refuses ppo.taste.on"
    assert not p.recompute_values, "learner.replica_device refuses ppo.recompute_values"
    assert not p.decoupled_clip_anchor, "learner.replica_device refuses ppo.decoupled_clip_anchor"
    assert not p.normalize_returns, "learner.replica_device refuses ppo.normalize_returns"
    assert ls.fast, "learner.replica_device refuses the slow path (learner.fast false)"
    assert ls.cuda_graphs, "learner.replica_device refuses learner.cuda_graphs false"
    assert cfg.topology == "processes", f"learner.replica_device refuses topology {cfg.topology!r}"
    parsed: list[tuple[str, torch.device]] = []
    seen_cards: set[int] = set()
    for rd in rds:
        try:
            r = torch.device(rd)
        except RuntimeError as exc:
            raise AssertionError(f"learner.replica_device {rd!r}: a CUDA device cuda:N") from exc
        assert r.type == "cuda" and r.index is not None, f"learner.replica_device {rd!r}: a CUDA device cuda:N"
        assert r.index not in seen_cards, f"learner.replica_device {rd!r}: duplicate CUDA device in {list(rds)}"
        seen_cards.add(r.index)
        parsed.append((rd, r))
    learner_card = _card(ls.device)
    assert learner_card is not None, f"learner.replica_device refuses learner.device {ls.device!r} (not CUDA)"
    actor_devices = cfg.actor.devices or (cfg.actor.device,)
    actor_cards = {_card(d) for d in actor_devices}
    eval_card = _card(cfg.eval.device)
    for rd, r in parsed:
        assert r.index != learner_card, f"learner.replica_device {rd!r} is the learner's device {ls.device!r}"
        assert r.index not in actor_cards, \
            f"learner.replica_device {rd!r} is an actor's device {list(actor_devices)}"
        assert r.index != eval_card, f"learner.replica_device {rd!r} is the evaluator's device {cfg.eval.device!r}"


def check_acting(cfg: TrainConfig) -> None:
    """``learner.acting_weights`` "ema" (notes/next/round13-1119.md) is for the plain production configuration: the
    actors act with the EMA weights and store their log-probabilities and values; it refuses, one message each, what
    acts with other weights (kickstart: the teacher in phase 0) or re-derives the behaviour log-probability / values
    from the online weights, and the critic tower (whose stored values the contract defines as the online tower's)."""
    aw = cfg.learner.acting_weights
    assert aw in ("online", "ema"), f"learner.acting_weights {aw!r}: 'online' or 'ema'"
    if aw == "online":
        return
    p = cfg.ppo
    assert not p.kickstart.on, "learner.acting_weights 'ema' refuses an active kickstart (ppo.kickstart.on)"
    assert not p.recompute_values, "learner.acting_weights 'ema' refuses ppo.recompute_values"
    assert not p.decoupled_clip_anchor, "learner.acting_weights 'ema' refuses ppo.decoupled_clip_anchor"
    assert p.critic is None and cfg.model.config().critic is None, \
        "learner.acting_weights 'ema' refuses the critic (ppo.critic / model.critic)"


def check_confident(cfg: TrainConfig) -> None:
    """``learner.confident_keep`` < 1 (notes/next/round21-1121.md) is for the plain production configuration: it
    refuses, one message each, what trains on other targets than the stored behaviour of every sample (kickstart's
    distillation, values recomputed with the online weights, the critic tower's mixed advantages)."""
    ls = cfg.learner
    assert 0.0 < ls.confident_keep <= 1.0, f"learner.confident_keep {ls.confident_keep}: 0 < keep <= 1"
    assert 0.0 < ls.confident_tau <= 1.0, f"learner.confident_tau {ls.confident_tau}: 0 < tau <= 1"
    assert isinstance(ls.confident_policy_only, bool), \
        f"learner.confident_policy_only {ls.confident_policy_only!r}: bool"
    assert ls.confident_unbiased_mode in ("off", "ipw_value", "state_only"), (
        f"learner.confident_unbiased_mode {ls.confident_unbiased_mode!r}: 'off', 'ipw_value' or 'state_only'"
    )
    assert not (ls.confident_policy_only and ls.confident_unbiased_mode == "ipw_value"), (
        "learner.confident_policy_only keeps all value/aux rows; incompatible with "
        "learner.confident_unbiased_mode='ipw_value'"
    )
    max_kind = max(int(k) for k in Kind)
    for k in ls.confident_exempt_kinds:
        assert isinstance(k, int) and not isinstance(k, bool) and 0 <= k <= max_kind, \
            f"learner.confident_exempt_kinds: invalid Kind {k!r}"
    if ls.confident_keep == 1.0:
        return
    p = cfg.ppo
    assert not p.kickstart.on, "learner.confident_keep < 1 refuses an active kickstart (ppo.kickstart.on)"
    assert not p.recompute_values, "learner.confident_keep < 1 refuses ppo.recompute_values"
    assert p.critic is None and cfg.model.config().critic is None, \
        "learner.confident_keep < 1 refuses the critic (ppo.critic / model.critic)"


def check_potion_exploration(cfg: TrainConfig, vocab: Vocab | None = None) -> tuple[int, ...]:
    """Validate ``ppo.potion_exploration`` and resolve ``ppo.potion_exploration_rooms`` via vocab ``enum:RoomType``."""
    p = cfg.ppo
    if p.potion_exploration == 0.0 and p.potion_exploration_rooms == DEFAULT_POTION_EXPLORATION_ROOMS:
        return ()
    if p.potion_exploration > 0.0:
        assert cfg.actor.temperature == 1.0, "ppo.potion_exploration > 0 requires actor.temperature = 1.0"
    if vocab is None:
        vocab, _ = load_vocab(cfg)
    return resolve_room_ids(vocab, p.potion_exploration_rooms)


def check_pipeline(cfg: TrainConfig) -> None:
    """``learner.pipeline_prepare`` (notes/next/pipeline-spec.md) is for the plain production configuration of the
    main line (fast path, CUDA graphs, compile, any rules mode, inputs v2a, the critic): it refuses, one message each,
    what reads or writes learner state in the prepare part, or what the option was not built for."""
    if not cfg.learner.pipeline_prepare:
        return
    p = cfg.ppo
    assert not p.recompute_values, "learner.pipeline_prepare refuses ppo.recompute_values"
    assert not p.decoupled_clip_anchor, "learner.pipeline_prepare refuses ppo.decoupled_clip_anchor"
    assert not p.normalize_returns, "learner.pipeline_prepare refuses ppo.normalize_returns"
    assert not p.kickstart.on, "learner.pipeline_prepare refuses an active kickstart (ppo.kickstart.on)"
    assert not p.taste.on, "learner.pipeline_prepare refuses ppo.taste.on"
    assert cfg.learner.fast, "learner.pipeline_prepare refuses the slow path (learner.fast false)"
    assert cfg.learner.device != "cpu", "learner.pipeline_prepare refuses the slow path (learner.device cpu)"
    assert cfg.topology == "processes", f"learner.pipeline_prepare refuses topology {cfg.topology!r}"


def check_critic(cfg: TrainConfig) -> None:
    """Start-up asserts of the critic tower (notes/critic/contract.md 1.2, 3, 5): ``ppo.critic`` iff ``model.critic``;
    RESET bit 10 never in ``actor.reset_flags`` (the training actor alone adds it, :func:`spire.critic.
    training_reset_flags`); real hosts of a critic run (and its practice hosts) are launch specs with
    ``--training-hidden``; no value recomputation (asserted by PPOConfig)."""
    assert not carries_hidden(cfg.actor.reset_flags), "actor.reset_flags must not carry bit 10 (HIDDEN, 1024)"
    on = cfg.ppo.critic is not None
    assert on == (cfg.model.config().critic is not None), "ppo.critic and model.critic come together"
    assert not cfg.migrate_critic or on, "--migrate-critic needs ppo.critic and model.critic"
    # kickstart phase 0: the teacher acts and has no tower, so no actor could store the tower's values (not built)
    assert not (on and cfg.ppo.kickstart.on and cfg.ppo.kickstart.phase == 0), \
        "ppo.critic refuses kickstart phase 0 (the teacher acts without a tower)"
    if on and cfg.hosts.real:
        assert "--training-hidden" in real_host_spec(cfg.hosts.real_config or None).command, \
            "a critic run's hosts.real_config must be a launch spec with --training-hidden"
        if cfg.practice.enabled:
            assert "--training-hidden" in real_host_spec(cfg.practice.host_config).command, \
                "a critic run's practice.host_config must be the fork-capable spec with --training-hidden"


def check_practice(cfg: TrainConfig) -> None:
    """Start-up asserts of practice fights (spec 2.2, 2.3 (c), 6.7): the identity of a child's numbers needs the
    per-fight GAE (macro_micro) and the post-fight sample; stdio transport, complete first frames; the practice
    hosts are the fork-capable launch spec sharing the same vocab / catalog hashes as hosts.real_config."""
    pr = cfg.practice
    if not pr.enabled:
        assert pr.rloo_alpha == 0.0 and not pr.rloo_by_pair, \
            "practice.rloo_alpha / rloo_by_pair need practice.actors > 0"
        assert not pr.fork_classes and pr.rloo_min_k == 0 and not pr.rloo_sibling_barrier, \
            "practice.fork_classes / rloo_min_k / rloo_sibling_barrier need practice.actors > 0"
        assert not pr.explorer.on and pr.neighbour_prob == 0.0 and not pr.train_scout_combats, \
            "practice.explorer / neighbour_prob / train_scout_combats need practice.actors > 0"
        return
    assert cfg.ppo.gae.macro_micro, "practice requires ppo.gae.macro_micro"
    assert not (pr.train_scout_combats and cfg.ppo.critic is not None), \
        "practice.train_scout_combats is not supported with ppo.critic"
    # notes/next/p2: the teacher's games are not forked in this version
    assert not (cfg.ppo.kickstart.on and cfg.ppo.kickstart.phase == 0), "practice is refused in kickstart phase 0"
    assert cfg.rollout.keep_bootstrap_sample, "practice requires rollout.keep_bootstrap_sample"
    assert cfg.hosts.transport == "stdio", "practice requires the stdio host transport"
    assert not cfg.actor.reset_flags & int(ResetFlag.ELIDE_UNCHANGED), "practice requires complete frames"
    pr.q_target(cfg.actor.actors)  # asserts 1 <= practice.actors <= actor.actors and 0.2 <= q_a <= 0.6
    if cfg.hosts.real:
        assert pr.host_config, "practice.host_config: the fork-capable launch spec of hosts.real_config's dist"
        a, b = real_host_spec(cfg.hosts.real_config or None), real_host_spec(pr.host_config)
        dist = lambda spec: {str(Path(c).parent) for c in spec.command if c.endswith(".dll")}  # noqa: E731
        assert len(dist(a)) == 1 and len(dist(b)) == 1, f"practice.host_config: invalid dist {dist(a)} {dist(b)}"
        if dist(a) != dist(b) or (a.vocab, a.catalog) != (b.vocab, b.catalog):
            va, vb = Vocab.load(a.vocab), Vocab.load(b.vocab)
            ca, cb = Catalog.load(a.catalog, va), Catalog.load(b.catalog, vb)
            assert (va.hash, ca.hash) == (vb.hash, cb.hash), "practice.host_config: another vocab / catalog"
        assert "--search" in b.command and "--search" not in a.command, "practice hosts fork, plain hosts do not"
        assert "--allow-debug-options" not in b.command, "practice hosts never allow EXACT"
    else:
        assert not pr.host_config, "practice.host_config is a real-host launch spec"


def check_constructed(cfg: TrainConfig) -> None:
    """Start-up asserts for constructed door-fight practice (spire.constructed, §6.5 / §6.6 / §10)."""
    con = cfg.constructed
    if not con.enabled:
        return
    assert bool(con.native_so) != bool(con.host_config), (
        "constructed: set exactly one of constructed.native_so (Cut #51) or constructed.host_config (C# --search)"
    )
    if con.host_config:
        b = real_host_spec(con.host_config)
        assert "--search" in b.command, "constructed.host_config must be a --search host launch spec"
        assert "--allow-debug-options" not in b.command, "constructed.host_config never allows --allow-debug-options"
        if cfg.hosts.real:
            a = real_host_spec(cfg.hosts.real_config or None)
            if (a.vocab, a.catalog) != (b.vocab, b.catalog):
                va, vb = Vocab.load(a.vocab), Vocab.load(b.vocab)
                ca, cb = Catalog.load(a.catalog, va), Catalog.load(b.catalog, vb)
                assert (va.hash, ca.hash) == (vb.hash, cb.hash), "constructed.host_config: another vocab / catalog"
    assert cfg.ppo.gae.macro_micro, "constructed practice requires ppo.gae.macro_micro"
    assert cfg.rollout.keep_bootstrap_sample, "constructed practice requires rollout.keep_bootstrap_sample"
    assert cfg.ppo.critic is None and cfg.model.config().critic is None, \
        "constructed practice is not supported with ppo.critic / model.critic"
    assert not (cfg.ppo.kickstart.on and cfg.ppo.kickstart.phase == 0), \
        "constructed practice is refused in kickstart phase 0"
    assert not cfg.actor.reset_flags & int(ResetFlag.ELIDE_UNCHANGED), \
        "constructed practice requires complete frames (no ELIDE_UNCHANGED)"
    total_special = con.actors + (cfg.practice.actors if cfg.practice.enabled else 0)
    assert total_special <= cfg.actor.actors, \
        f"practice.actors ({cfg.practice.actors}) + constructed.actors ({con.actors}) > actor.actors ({cfg.actor.actors})"


def check_forecast_flags(cfg: TrainConfig) -> None:
    """The FORECAST frames and the forecast tokenizer come together (notes/forecast/contract.md 3.4)."""
    assert bool(cfg.actor.reset_flags & int(ResetFlag.FORECAST)) == cfg.tokenizer.forecast,         "actor.reset_flags must include 256 (FORECAST) iff tokenizer.forecast"
    # the calc trailers and the calc tokenizer come together; CALC needs TARGET_PREVIEWS (notes/calc/contract.md 3.4)
    assert bool(cfg.actor.reset_flags & int(ResetFlag.CALC)) == cfg.tokenizer.calc, \
        "actor.reset_flags must include 512 (CALC) iff tokenizer.calc"
    assert not cfg.tokenizer.calc or cfg.actor.reset_flags & int(ResetFlag.TARGET_PREVIEWS), \
        "tokenizer.calc needs actor.reset_flags bit 16 (TARGET_PREVIEWS)"
    # the map in fights (RESET bit 1) iff a network of the run has the route summary - the run's tokenizer; a kickstart
    # teacher's three inputs2 keys equal the run's (spire.kickstart.load_teacher, notes/inputs2/v2a.md 1) - and then no
    # network reads map tokens in fights (notes/inputs2/contract.md 1)
    map_in_combat = bool(cfg.actor.reset_flags & int(ResetFlag.MAP_IN_COMBAT))
    assert map_in_combat == cfg.tokenizer.route_summary, \
        "actor.reset_flags must include 2 (MAP_IN_COMBAT) iff tokenizer.route_summary"
    assert not map_in_combat or cfg.tokenizer.map_tokens != "frame", \
        "actor.reset_flags bit 2 (MAP_IN_COMBAT) needs tokenizer.map_tokens != 'frame'"
    assert bool(cfg.actor.reset_flags & int(ResetFlag.KNOWN_DRAW_POSITIONS)) == cfg.tokenizer.known_draw_positions, \
        "actor.reset_flags must include 2048 (KNOWN_DRAW_POSITIONS) iff tokenizer.known_draw_positions"
    assert cfg.tokenizer.structured_obs or not (cfg.actor.reset_flags & int(ResetFlag.STRUCTURED_REFS)), \
        "actor.reset_flags bit 12 (STRUCTURED_REFS) requires tokenizer.structured_obs = true"
    assert not cfg.model.config().structured_obs or cfg.tokenizer.structured_obs, \
        "model.structured_obs requires tokenizer.structured_obs = true"
    assert cfg.tokenizer.public_inputs_v2 or not (cfg.actor.reset_flags & int(ResetFlag.PUBLIC_INPUTS_V2)), \
        "actor.reset_flags bit 13 (PUBLIC_INPUTS_V2) requires tokenizer.public_inputs_v2 = true"
    assert not cfg.model.config().public_inputs_v2 or cfg.tokenizer.public_inputs_v2, \
        "model.public_inputs_v2 requires tokenizer.public_inputs_v2 = true"
    assert cfg.ppo.public_inputs_v2_lr_mult == 1.0 or cfg.model.config().public_inputs_v2, \
        "ppo.public_inputs_v2_lr_mult != 1.0 requires model.public_inputs_v2 = true"
    assert cfg.ppo.fool_mech_lr_mult == 1.0 or cfg.model.config().fool_mech, \
        "ppo.fool_mech_lr_mult != 1.0 requires model.fool_mech = true"
    assert cfg.ppo.crystal_mech_lr_mult == 1.0 or cfg.model.config().crystal_mech, \
        "ppo.crystal_mech_lr_mult != 1.0 requires model.crystal_mech = true"
    assert cfg.ppo.class_deck_mech_lr_mult == 1.0 or cfg.model.config().class_deck_mech, \
        "ppo.class_deck_mech_lr_mult != 1.0 requires model.class_deck_mech = true"


def check_plans(cfg: TrainConfig, vocab: Vocab | None = None, catalog: Catalog | None = None) -> PlanLibrary | None:
    """Start-up asserts for plan-conditioned training (spire.plans): plan_slots >= K,
    rollout.keep_bootstrap_sample=True (pivot truncation), external JSON loads cleanly, and
    n_habit_rules + K <= 127 (int8 advice_rule limit)."""
    pl = cfg.ppo.plans
    plan_slots = getattr(cfg.model.config(), "plan_slots", cfg.model.plan_slots)
    if not pl.on:
        assert not cfg.migrate_plan or plan_slots > 0, "--migrate-plan requires model.plan_slots > 0"
        return None
    assert cfg.rollout.keep_bootstrap_sample, "ppo.plans requires rollout.keep_bootstrap_sample = true"
    if vocab is None:
        vocab, catalog = load_vocab(cfg)
    lib = PlanLibrary.load(pl.file, vocab, catalog)
    pure_fixed_ban = (
        lib.has_ban_plans and all(p.mode == "ban" for p in lib.plans)
        and pl.p_free == 0.0 and pl.p_pivot == 0.0 and not pl.teaching_on and not pl.commit_on
    )
    if not pure_fixed_ban:
        assert plan_slots >= lib.k, f"model.plan_slots ({plan_slots}) < plans count K ({lib.k})"
    if lib.has_ban_plans:
        assert cfg.tokenizer.cycle_ban, "ban plans require tokenizer.cycle_ban = true"
    _, habits = parse_advice(cfg.ppo.advice)
    assert len(habits) + lib.k <= 127, \
        f"habit rules ({len(habits)}) + plans ({lib.k}) exceed int8 advice_rule limit (127)"
    return lib


def check_hard_case(cfg: TrainConfig) -> None:
    """Start-up asserts for hard-case loss replay & mid-run loss-fork (:mod:`spire.hard_case`)."""
    hc = cfg.hard_case
    if not hc.on:
        return
    if hc.uses_seeds:
        assert cfg.episodes.seeds != "host", \
            "hard_case seed_replay/mixed requires episodes.seeds != 'host' so seeds are known in Python"
    if hc.uses_forks:
        assert not cfg.practice.enabled, "hard_case midrun_fork/mixed cannot be combined with practice.enabled"
        assert not (cfg.ppo.kickstart.on and cfg.ppo.kickstart.phase == 0), \
            "hard_case midrun_fork/mixed is refused in kickstart phase 0"
        assert cfg.hosts.transport == "stdio", "hard_case midrun_fork/mixed requires the stdio host transport"
        assert not cfg.actor.reset_flags & int(ResetFlag.ELIDE_UNCHANGED), \
            "hard_case midrun_fork/mixed requires complete frames (no ELIDE_UNCHANGED)"
        if cfg.hosts.real:
            assert hc.fork_actors <= cfg.actor.actors, (
                f"hard_case.fork_actors ({hc.fork_actors}) > actor.actors ({cfg.actor.actors})"
            )
            if hc.fork_actors > 0:
                assert not cfg.constructed.enabled, "hard_case.fork_actors > 0 cannot combine with constructed.enabled"
                assert hc.host_config, (
                    "hard_case.fork_actors > 0 requires hard_case.host_config (--search) separate from plain hosts.real_config"
                )
            spec_path = hc.host_config or cfg.hosts.real_config or None
            b = real_host_spec(spec_path)
            assert "--search" in b.command, \
                "hard_case midrun_fork/mixed requires a --search host launch spec (hard_case.host_config or hosts.real_config)"
            assert "--allow-debug-options" not in b.command, \
                "hard_case hosts never allow --allow-debug-options"
            if hc.host_config:
                a = real_host_spec(cfg.hosts.real_config or None)
                if (a.vocab, a.catalog) != (b.vocab, b.catalog):
                    va, vb = Vocab.load(a.vocab), Vocab.load(b.vocab)
                    ca, cb = Catalog.load(a.catalog, va), Catalog.load(b.catalog, vb)
                    assert (va.hash, ca.hash) == (vb.hash, cb.hash), "hard_case.host_config: another vocab / catalog"
            if cfg.ppo.critic is not None:
                assert "--training-hidden" in b.command, \
                    "a critic run's hard_case host spec must include --training-hidden"
        else:
            assert not hc.host_config, "hard_case.host_config is a real-host launch spec"


def check_random_ban(cfg: TrainConfig) -> None:
    """Start-up asserts for per-episode random card ban (:mod:`spire.random_ban`)."""
    assert not cfg.migrate_random_ban_input or cfg.model.config().random_ban_input, (
        "--migrate-random-ban-input requires model.random_ban_input = true"
    )
    if not cfg.random_ban.on:
        return
    assert cfg.tokenizer.cycle_ban, "random_ban requires tokenizer.cycle_ban = true"



def config_dict(cfg: TrainConfig) -> dict[str, Any]:
    d: dict[str, Any] = json.loads(json.dumps(asdict(cfg)))
    if not cfg.practice.enabled:  # a run without practice has the config.json it had before practice existed
        del d["practice"]
    else:
        pr = cfg.practice
        if pr.rloo_alpha == 0.0:
            del d["practice"]["rloo_alpha"]
        if not pr.rloo_by_pair:
            del d["practice"]["rloo_by_pair"]
        if not pr.fork_classes:
            del d["practice"]["fork_classes"]
        if pr.rloo_min_k == 0:
            del d["practice"]["rloo_min_k"]
        if not pr.rloo_sibling_barrier:
            del d["practice"]["rloo_sibling_barrier"]
        if pr.rloo_barrier_timeout_s == 30.0:
            del d["practice"]["rloo_barrier_timeout_s"]
        if not pr.explorer.on and pr.explorer == PracticeConfig().explorer:
            del d["practice"]["explorer"]
        for k, v in (("neighbour_prob", 0.0), ("neighbour_k", 1), ("neighbour_max_floors", 3),
                     ("neighbour_max_steps", 40), ("neighbour_slot_cap", 0.35), ("train_scout_combats", False)):
            if getattr(pr, k) == v:
                del d["practice"][k]
    if not cfg.constructed.enabled:
        del d["constructed"]
    else:
        if not cfg.constructed.host_config:
            del d["constructed"]["host_config"]
        if cfg.constructed.socket_dir == "/tmp/spire-cdeck":
            del d["constructed"]["socket_dir"]
    if not cfg.hard_case.on:
        del d["hard_case"]
    else:
        hc = cfg.hard_case
        if not hc.free_plan_only:
            del d["hard_case"]["free_plan_only"]
        if hc.loss_fork_prob < 0.0:
            del d["hard_case"]["loss_fork_prob"]
        if not hc.uses_rare_forks:
            for k in (
                "rare_fork_prob",
                "rare_fork_top_frac",
                "rare_fork_bank_size",
                "rare_fork_max_replays",
                "rare_window",
                "rare_min_samples",
            ):
                del d["hard_case"][k]
        elif hc.rare_fork_max_replays is None:
            del d["hard_case"]["rare_fork_max_replays"]
        if not hc.failure_stratified:
            for k in (
                "failure_stratified",
                "failure_window",
                "failure_stratum_width",
                "failure_min_samples",
            ):
                del d["hard_case"][k]
        if hc.fork_actors == 0:
            del d["hard_case"]["fork_actors"]
        if hc.fork_actor_p_hard < 0.0:
            del d["hard_case"]["fork_actor_p_hard"]
    if not cfg.random_ban.on:
        del d["random_ban"]
    if cfg.model.critic is None:  # a run without the critic has the config.json of tree p4
        del d["model"]["critic"]
    if cfg.model.value_bins == 0:
        for k in ("value_bins", "value_vmin", "value_vmax", "value_sigma"):
            del d["model"][k]
    if cfg.model.char_experts == 0:
        for k in ("char_experts", "char_expert_ff"):
            del d["model"][k]
    if not cfg.model.relic_mech:
        del d["model"]["relic_mech"]
    if not cfg.model.class_mech:
        del d["model"]["class_mech"]
    if not cfg.model.tactical_mech:
        del d["model"]["tactical_mech"]
    if cfg.model.plan_slots == 0:
        del d["model"]["plan_slots"]
    if not cfg.model.structured_obs:
        del d["model"]["structured_obs"]
    if not cfg.model.public_inputs_v2:
        del d["model"]["public_inputs_v2"]
    if not cfg.model.random_ban_input:
        del d["model"]["random_ban_input"]
    if not cfg.model.fool_mech:
        del d["model"]["fool_mech"]
    if not cfg.model.crystal_mech:
        del d["model"]["crystal_mech"]
    if not cfg.model.class_deck_mech:
        del d["model"]["class_deck_mech"]
    if not cfg.model.fight_win_head:
        del d["model"]["fight_win_head"]
    if cfg.model.override is not None:
        if cfg.model.override.critic is None:
            del d["model"]["override"]["critic"]
        if cfg.model.override.value_bins == 0:
            for k in ("value_bins", "value_vmin", "value_vmax", "value_sigma"):
                del d["model"]["override"][k]
        if cfg.model.override.char_experts == 0:
            for k in ("char_experts", "char_expert_ff"):
                del d["model"]["override"][k]
        if not cfg.model.override.relic_mech:
            del d["model"]["override"]["relic_mech"]
        if not cfg.model.override.class_mech:
            del d["model"]["override"]["class_mech"]
        if not cfg.model.override.tactical_mech:
            del d["model"]["override"]["tactical_mech"]
        if getattr(cfg.model.override, "plan_slots", 0) == 0 and "plan_slots" in d["model"]["override"]:
            del d["model"]["override"]["plan_slots"]
        if not getattr(cfg.model.override, "structured_obs", False) and "structured_obs" in d["model"]["override"]:
            del d["model"]["override"]["structured_obs"]
        if not getattr(cfg.model.override, "public_inputs_v2", False) and "public_inputs_v2" in d["model"]["override"]:
            del d["model"]["override"]["public_inputs_v2"]
        if not getattr(cfg.model.override, "random_ban_input", False) and "random_ban_input" in d["model"]["override"]:
            del d["model"]["override"]["random_ban_input"]
        if not getattr(cfg.model.override, "fool_mech", False) and "fool_mech" in d["model"]["override"]:
            del d["model"]["override"]["fool_mech"]
        if not getattr(cfg.model.override, "crystal_mech", False) and "crystal_mech" in d["model"]["override"]:
            del d["model"]["override"]["crystal_mech"]
        if not getattr(cfg.model.override, "class_deck_mech", False) and "class_deck_mech" in d["model"]["override"]:
            del d["model"]["override"]["class_deck_mech"]
        if not getattr(cfg.model.override, "fight_win_head", False) and "fight_win_head" in d["model"]["override"]:
            del d["model"]["override"]["fight_win_head"]
    if not cfg.tokenizer.mask_dominated_potion_discard:
        del d["tokenizer"]["mask_dominated_potion_discard"]
    if not cfg.tokenizer.mask_reward_relic_before_card:
        del d["tokenizer"]["mask_reward_relic_before_card"]
    if not cfg.tokenizer.known_draw_positions:
        del d["tokenizer"]["known_draw_positions"]
    if not cfg.tokenizer.structured_obs:
        del d["tokenizer"]["structured_obs"]
    if not cfg.tokenizer.public_inputs_v2:
        del d["tokenizer"]["public_inputs_v2"]
    if not cfg.actor.pile_cap_exclude_exhaust:
        del d["actor"]["pile_cap_exclude_exhaust"]
    if not cfg.ppo.exclude_discard_potion_uniform:
        del d["ppo"]["exclude_discard_potion_uniform"]
    if cfg.ppo.critic is None:  # likewise ppo.critic and the critic migration flag
        del d["ppo"]["critic"]
    if not cfg.migrate_critic:
        del d["migrate_critic"]
    if not cfg.migrate_plan:
        del d["migrate_plan"]
    if not cfg.migrate_structured_obs:
        del d["migrate_structured_obs"]
    if not cfg.migrate_public_inputs_v2:
        del d["migrate_public_inputs_v2"]
    if not cfg.migrate_random_ban_input:
        del d["migrate_random_ban_input"]
    if not cfg.migrate_fool_mech:
        del d["migrate_fool_mech"]
    if not cfg.migrate_crystal_mech:
        del d["migrate_crystal_mech"]
    if not cfg.migrate_class_deck_mech:
        del d["migrate_class_deck_mech"]
    if not cfg.ppo.plans.on:
        del d["ppo"]["plans"]
    if not cfg.learner.pipeline_prepare:  # a run without the pipelined prepare has the config.json of tree p5
        del d["learner"]["pipeline_prepare"]
    if not cfg.learner.replica_device:  # a run on one learner card has the config.json of tree p7b
        del d["learner"]["replica_device"]
    if cfg.learner.acting_weights == "online":  # actors acting with the online weights: the config.json of tree p9
        del d["learner"]["acting_weights"]
    if cfg.learner.confident_keep == 1.0:  # every sample trained: the config.json of tree p10
        del d["learner"]["confident_keep"]
    if cfg.learner.confident_tau == 0.95:
        del d["learner"]["confident_tau"]
    if not cfg.learner.confident_exempt_kinds:
        del d["learner"]["confident_exempt_kinds"]
    if not cfg.learner.confident_policy_only:
        del d["learner"]["confident_policy_only"]
    if cfg.learner.confident_unbiased_mode == "off":
        del d["learner"]["confident_unbiased_mode"]
    if cfg.ppo.kickstart.floor == 0.0:  # a kickstart without a floor has the config.json of tree p6
        del d["ppo"]["kickstart"]["floor"]
    if cfg.ppo.shaping_end_scale == 1.0:
        del d["ppo"]["shaping_end_scale"]
    if cfg.ppo.shaping_fade_updates == 0:
        del d["ppo"]["shaping_fade_updates"]
    if cfg.ppo.potion_exploration == 0.0:
        del d["ppo"]["potion_exploration"]
    if cfg.ppo.potion_exploration_rooms == DEFAULT_POTION_EXPLORATION_ROOMS:
        del d["ppo"]["potion_exploration_rooms"]
    if cfg.ppo.public_inputs_v2_lr_mult == 1.0:
        del d["ppo"]["public_inputs_v2_lr_mult"]
    if cfg.ppo.fool_mech_lr_mult == 1.0:
        del d["ppo"]["fool_mech_lr_mult"]
    if cfg.ppo.crystal_mech_lr_mult == 1.0:
        del d["ppo"]["crystal_mech_lr_mult"]
    if cfg.ppo.class_deck_mech_lr_mult == 1.0:
        del d["ppo"]["class_deck_mech_lr_mult"]
    if cfg.ppo.char_experts_lr_mult == 1.0 and "char_experts_lr_mult" in d["ppo"]:
        del d["ppo"]["char_experts_lr_mult"]
    if cfg.ppo.char_experts_adam_eps is None and "char_experts_adam_eps" in d["ppo"]:
        del d["ppo"]["char_experts_adam_eps"]
    if cfg.ppo.mend_target_lr_mult == 1.0 and "mend_target_lr_mult" in d["ppo"]:
        del d["ppo"]["mend_target_lr_mult"]
    if cfg.ppo.aux_fight_win == 0.0 and "aux_fight_win" in d["ppo"]:
        del d["ppo"]["aux_fight_win"]
    if cfg.ppo.partner_temp_max == 0.0 and "partner_temp_max" in d["ppo"]:
        del d["ppo"]["partner_temp_max"]
    if not cfg.ppo.solo_anchor.on and "solo_anchor" in d["ppo"]:
        del d["ppo"]["solo_anchor"]
    for k, v in _EXIT_CONFIG_DEFAULTS:
        if d["ppo"].get(k) == v:
            del d["ppo"][k]
    return d



def load_vocab(cfg: TrainConfig) -> tuple[Vocab, Catalog | None]:
    """``vocab`` / ``catalog``: "synthetic", "host" (the files of the real-host launch spec,
    ``hosts.real_config``), a path; ``catalog`` may also be "none"."""
    spec = real_host_spec(cfg.hosts.real_config or None) if "host" in (cfg.vocab, cfg.catalog) else None
    if cfg.vocab == "synthetic":
        vocab = Vocab(make_synthetic_vocab())
    else:
        vocab = Vocab.load(spec.vocab if spec is not None and cfg.vocab == "host" else cfg.vocab)
    if cfg.catalog == "none":
        return vocab, None
    if cfg.catalog == "synthetic":
        return vocab, Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    return vocab, Catalog.load(spec.catalog if spec is not None and cfg.catalog == "host" else cfg.catalog, vocab)



def eval_panel_seeds(cfg: TrainConfig) -> frozenset[str]:
    """Seeds of the periodic-evaluation panel when it lives outside ``eval/panels`` (a path in ``eval.panel``)."""
    ev = cfg.eval
    if not ev.enabled or not ev.panel.endswith(".json") or not Path(ev.panel).exists():
        return frozenset()
    try:
        return frozenset(json.loads(Path(ev.panel).read_text(encoding="utf-8")).get("seeds", []))
    except (OSError, json.JSONDecodeError):
        return frozenset()


def panel_seeds(directory: Path = PANEL_DIR) -> frozenset[str]:
    """Every seed of every evaluation panel (excluded from training)."""
    out: set[str] = set()
    for p in sorted(directory.glob("*.json")) if directory.exists() else []:
        try:
            out.update(json.loads(p.read_text(encoding="utf-8")).get("seeds", []))
        except (OSError, json.JSONDecodeError):
            continue
    return frozenset(out)


