# Evaluation Leaks & Action Plan — `coop-multichar-v3-moe8` (`v1609`)

Date: `2026-12-28`
Run: `coop-multichar-v3-moe8` (A10, 176 games per eval suite)
Primary comparison: `v1256` -> `v1609` (~353 updates, ~11.5 hrs of training at ~30.3 upd/hr)
Status: **Audited & resolved at `v1632` without interrupting live training** — see [Forensic Rebuttal, Root-Cause Conclusions & Fixes Executed](#forensic-rebuttal-root-cause-conclusions--fixes-executed-v1632).

## Context & Sources Used

All findings below were identified by running `py/scripts/analyze_coop_eval.py` against the saved greedy evaluation reports and cross-checking the extraction logic and live run config:

- Latest eval report: `checkpoints/coop/eval_coop-multichar-v3-moe8_v1609.json`
- Prior milestone eval report: `checkpoints/coop/v3_moe8_v1256_eval.json`
- Prior formatted diagnostics: `runs/coop-multichar-v3-moe8/milestone_evals.md`
- Baseline eval report: `checkpoints/coop/v3_moe8_v1074_baseline.json`
- Diagnostics script: `py/scripts/analyze_coop_eval.py`
- Forensic extraction script: `py/scripts/eval_v01111_baseline.py`
- Run configuration: `py/configs/runs/coop_multichar_v3_moe8.json`
- Training metrics & handoff guide: `runs/coop-multichar-v3-moe8/metrics.jsonl` and `HANDOFF.md`
- Host loss/revive semantics verified in: `host/SpireHost.Driver/RunDriver.cs`, `host/SpireHost.Driver/Tools/MultiSeatSelfTest.cs`, and `host/SpireHost.Obs/Encoding/ObsEncoder.cs`

### Summary Scoreboard (`v1256` -> `v1609`)

| Seats | Games | Act 2 Arrival | Act 3 Arrival | `v1256` Win % | `v1609` Win % | Delta vs `v1256` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1p` | 80 | 93.8% (was 87.5%) | 83.8% (was 75.0%) | 48.8% | 58.8% | +10.0 pp |
| `2p` | 48 | 97.9% (was 97.9%) | 79.2% (was 66.7%) | 33.3% | 29.2% | -4.2 pp |
| `3p` | 24 | 95.8% (was 100.0%) | 87.5% (was 87.5%) | 66.7% | 62.5% | -4.2 pp |
| `4p` | 24 | 100.0% (was 100.0%) | 100.0% (was 91.7%) | 45.8% | 41.7% | -4.2 pp |

Note on `fight_win_head` calibration: `fight_win_last` separation improved from `+26.2 pp` at `v1256` (`79.1%` wins vs `52.9%` losses) to `+72.9 pp` at `v1609` (`95.0%` wins vs `22.1%` losses).

Note on co-op loss rules & `seat_hp`: Training matches real co-op rules (a single death is not a loss; dead teammates revive at 1 HP if survivors win the fight, and `RunState.IsGameOver` only fires on full team wipe). The `partial-alive: 57 | full-wipe: 0` output in `v1256` and `v1609` came from `py/scripts/eval_v01111_baseline.py` reading `last_obs` instead of `final_f` for `seat_hp`. That helper (`_extract_forensics`) has since been fixed to prefer `final_f.tables[Table.SEATS]` with fallback to `obs.tables[Table.SEATS]`.

---

## The Four Concrete Leaks

### 1. Deck Bloat on Losses (`51.9` -> `58.0` avg cards)
- **Description:** Average deck size on lost runs increased by `+6.1` cards between `v1256` and `v1609`. Large ~58-card decks dilute draw consistency and make it harder to draw block, scaling, and boss answers reliably during high-pressure Act 3 fights—particularly impacting `SILENT` (`35.0%` co-op WR) and `DEFECT` (`38.9%` co-op WR).
- **Where & how identified:**
  - Reported by `py/scripts/analyze_coop_eval.py` (`loss_forensics`, field `avg_deck_size_loss`).
  - Baseline comparison: `runs/coop-multichar-v3-moe8/milestone_evals.md` (`v1256`: `51.9`) vs `checkpoints/coop/eval_coop-multichar-v3-moe8_v1609.json` (`v1609`: `58.0`).
  - Underlying per-seed `deck_size` is extracted in `py/scripts/eval_v01111_baseline.py` (summing `Zone.DECK` out of combat, or combat zones `DRAW`/`HAND`/`DISCARD`/`EXHAUST` in combat).
- **Note for follow-up:** Verify whether `58.0` is an aggregate across multi-seat decks (team total) or per-seat, and inspect card-reward skip vs. pick rates and shop removals separately for `1p` vs. `2p/3p/4p`.

### 2. Unused Potions Left on Losses (`1.20` -> `1.63` avg)
- **Description:** On lost runs, the team died while still holding an average of `1.63` unused potions (up from `1.20` at `v1256`). Leaving potions unspent during lethal Act 3 double-boss fights is direct, avoidable win-rate leakage.
- **Where & how identified:**
  - Reported by `py/scripts/analyze_coop_eval.py` (`loss_forensics`, field `avg_unused_potions_loss`).
  - Baseline comparison: `runs/coop-multichar-v3-moe8/milestone_evals.md` (`v1256`: `1.20`) vs `checkpoints/coop/eval_coop-multichar-v3-moe8_v1609.json` (`v1609`: `1.63`).
  - Underlying per-seed `unused_potions` is counted in `py/scripts/eval_v01111_baseline.py` from `obs.tables[Table.POTIONS]` where `POTION_ID > 0`.

### 3. Co-op Act 3 Double-Boss Bottleneck (`f45–46`: `43/57` = `75.4%` of co-op losses)
- **Description:** Co-op teams are reaching Act 3 much more reliably (`2p` `66.7%` -> `79.2%`, `4p` `91.7%` -> `100.0%`), and Act 1/2 boss losses dropped significantly (A1: `8` -> `6`, A2: `21` -> `11`). However, Act 3 double-boss (`f45–46`) losses rose from `32` (`v1256`) to `43` (`v1609`), accounting for 75.4% of all co-op losses (`2p`: `24/34`, `3p`: `6/9`, `4p`: `13/14`).
- **Top losing pairings (`v1609`, `f45–46`):**
  - `TEST_SUBJECT_BOSS + QUEEN_BOSS` (`14`)
  - `QUEEN_BOSS + AEONGLASS_BOSS` (`8`)
  - `QUEEN_BOSS + TEST_SUBJECT_BOSS` (`8`)
  - `TEST_SUBJECT_BOSS + AEONGLASS_BOSS` (`5`)
  - `AEONGLASS_BOSS + TEST_SUBJECT_BOSS` (`4`)
- **Where & how identified:**
  - Reported by `py/scripts/analyze_coop_eval.py` (sections `3. Death Floor Hotspots` and `6. Loss & Truncation Forensics`, fields `act3_double_boss_names` and `boss_deaths`).
  - Raw per-seed floor, `boss`, and `second_boss` data come from `checkpoints/coop/eval_coop-multichar-v3-moe8_v1609.json` and `checkpoints/coop/v3_moe8_v1256_eval.json`.

### 4. `MAX_STEPS` Combat Truncations Creeping Up (`7` -> `11` games)
- **Description:** Eval games hitting the step cap increased from `7/176` (`4.0%` at `v1256`) to `11/176` (`6.3%` at `v1609`), plus `1` `ABORTED` game. Every truncation ended during `COMBAT`. While still a modest share of games, an upward trend can signal stalling loops or indecisive late-game lines in specific boss/deck matchups.
- **Where & how identified:**
  - Reported by `py/scripts/analyze_coop_eval.py` (sections `4. Episode Steps & Truncations` and `6. Loss & Truncation Forensics`, fields `terminal_reasons` and `truncation_kinds`).
  - Baseline comparison: `runs/coop-multichar-v3-moe8/milestone_evals.md` (`v1256`: `7` `MAX_STEPS`, all `COMBAT`) vs `checkpoints/coop/eval_coop-multichar-v3-moe8_v1609.json` (`v1609`: `11` `MAX_STEPS`, all `COMBAT`, plus `1` `ABORTED`).
  - Terminal reason extraction and `last_actions` capture live in `py/scripts/eval_v01111_baseline.py` (`_extract_forensics`).

---

## Recommended Path Forward & Reasoning

### Recommendation: Keep `coop-multichar-v3-moe8` running; diagnose offline first, intervene only if confirmed at `~v1850`

1. **Do not interrupt or churn the live training config right now.**
   - Between `v1256` and `v1609` (~353 updates), training demonstrated strong real-world progress: `1p` WR jumped `+10.0 pp` (`48.8%` -> `58.8%`, `+12.5 pp` vs `v1074`), Act 2 boss losses nearly halved (`21` -> `11`), Act 3 arrival climbed sharply (`4p` reached `100.0%`), and `fight_win_head` separation jumped `+26.2 pp` -> `+72.9 pp`.
   - Internal PPO metrics in `runs/coop-multichar-v3-moe8/metrics.jsonl` remain healthy and stable (`EV ~0.77`, `approx_kl ~0.005`, `nonfinite_skipped = 0`, `~30.3 upd/hr`).
   - Eval variance caveat: `3p` and `4p` only test `24` games each (`4.2 pp` = **1 single game**), and `2p` tests `48` games (`4.2 pp` = **2 games**). The `-4.2 pp` co-op dips are well inside normal sampling noise and do not yet justify an abrupt training change.

2. **Run read-only offline forensics while GPU training continues.**
   - Inspect `checkpoints/coop/eval_coop-multichar-v3-moe8_v1609.json` for:
     - `deck_size` broken down by party size (`1p` vs `2p`/`3p`/`4p`) and win vs. loss.
     - `unused_potions` broken down by party size and death floor (`f45–46` vs earlier).
     - `last_actions` and party/boss identity for the `11` `MAX_STEPS` combat truncations (and the `1` `ABORTED` run).

3. **Run the next greedy eval around `~v1850` (~8 hrs from `v1609`).**
   - This next eval will also benefit from the `_extract_forensics` `final_f` fix in `py/scripts/eval_v01111_baseline.py` so `full-wipe` vs. `partial-alive` counts are accurate.
   - Consider increasing `3p` and `4p` eval game counts slightly so single-game swings are smaller than `4.2 pp`.

4. **Make at most one targeted change if `~v1850` confirms co-op is still stalling.**
   - Candidate levers (only after `~v1850` data confirms a persistent issue):
     - Adjust co-op / potion / skip incentives if deck bloat and unused potions remain elevated.
     - Evaluate enabling the 5/5 `SILENT` solo anchor (`checkpoints/v01111/SILENT-S35v3-v133333-ema.pt`) in `py/configs/runs/coop_multichar-v3-moe8.json` if `SILENT` continues dragging co-op (`35.0%` vs `56.2%` solo).
     - Inspect curriculum party weights (`py/scripts/coop_curriculum.py`) if `2p`/`4p` conversion at `f45–46` remains flat while `1p` keeps climbing.

---

## Forensic Rebuttal, Root-Cause Conclusions & Fixes Executed (`v1632`)

Offline forensic inspection of `checkpoints/coop/eval_coop-multichar-v3-moe8_v1609.json`, `checkpoints/coop/v3_moe8_v1256_eval.json`, `host/SpireHost.Obs/Encoding/ObsEncoder.Cards.cs`, and `runs/coop-multichar-v3-moe8/metrics.jsonl` revealed that **three of the four reported leaks were evaluation/aggregation artifacts**, while identifying **two real curriculum/evaluation bugs** that were fixed without interrupting live training.

### Point-by-Point Rebuttal

| Reported Leak | Verdict | Forensic Evidence |
| --- | --- | --- |
| **4. `MAX_STEPS` truncations (`7` -> `11`)** | **Eval bug (not a model regression)** | Training scales `max_episode_decisions` by seat count (`12k / 24k / 36k / 48k`), whereas `eval_coop_suite.py` and `eval_v01111_baseline.py` enforced a flat `max_steps = 3500` for all party sizes. Normal `4p` runs take `p50 = 3314` steps (`~828 steps/seat`, matching `1p p50 = 897`, `2p p50 = 1650`, `3p p50 = 2293`). All `11/11` truncations at `v1609` were `4p` games cut off alive mid-Act 3 boss (`1p`/`2p`/`3p` had **0** truncations). Only **2 of 24** `4p` games actually died (plus 1 `ABORTED`). |
| **1. Deck bloat on losses (`51.9` -> `58.0`)** | **Aggregation artifact (Simpson's Paradox + team totals + `4p` truncations)** | `deck_size` sums across **all seats** in `Table.CARDS` (`ObsEncoder.Cards.cs:111-116`), and `analyze_coop_eval.py` pooled `1p`–`4p` losses together including mid-combat `4p` `MAX_STEPS` truncations (team totals up to `253` cards with generated/status cards). Per-seat on actual deaths (`v1609`): `1p` `38.5` (win `36.6`), `2p` `22.8` (win `31.3`, down from `24.2` at `v1256`), `3p` `16.1` (win `27.4`, down from `24.6`), `4p` `21.2` (win `24.9`). Co-op losses have *smaller* per-seat decks than wins; pooled death deck/seat is `28.5`. |
| **2. Unused potions on losses (`1.20` -> `1.63`)** | **Eval artifact of `4p` `MAX_STEPS` truncations** | `unused_potions` is a team total across all seats, and the 11 `4p` games cut off alive at `steps=3500` still held `6–17` potions (`7.64` team avg). Excluding truncations and normalizing per seat, potion usage actually **improved**: `1p` `0.27 -> 0.21` (`0.00` before `f45`), `2p` `0.44 -> 0.25/seat`, `3p` `0.59/seat` (n=9), `4p` `1.33/seat` (n=3 non-truncated). Overall death potions/seat is `0.31`. |
| **3. Act 3 double-boss bottleneck (`f45–46`)** | **Real for `2p`; artificial for `4p`** | `11/13` of `4p`'s `f45–46` "losses" were `MAX_STEPS=3500` truncations. For `2p`, the bottleneck is real (`29.2%` greedy A10 WR, `0` truncations, `24/34` losses at `f45–46`), though stochastic `2p|A10` training WR in `metrics.jsonl` is climbing steadily (`7.5%` at `v1100` -> `10.9%` at `v1200` -> `14.9%` at `v1600` -> `19.1%` at `v1630`). |

### Corrected `v1609` Per-Seat Forensics (True Deaths vs. Truncations)

| Seats | Deaths | Truncated (`MAX_STEPS`) | Death Potions/Seat | Death Deck/Seat | Win Deck/Seat |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1p` | 33 | 0 | 0.21 | 38.5 | 36.6 |
| `2p` | 34 | 0 | 0.25 | 22.8 | 31.3 |
| `3p` | 9 | 0 | 0.59 | 16.1 | 27.4 |
| `4p` | 3 | 11 | 1.33 | 21.2 | 24.9 |

*(Note: `4p` `Deaths = 3` consists of 2 `DEATH` runs + 1 `ABORTED` run on floor 43.)*

### Additional Real Bottleneck Found: Dead A5 -> A10 Curriculum Ramp

- Live `runs/coop-multichar-v3-moe8/sampling.json` was still static from launch: all 15 `2p` lineups spent **25%** of their budget on A5 despite `2p|A5` already reaching **72–79%** stochastic WR (`v1600`: `72.0%`, n=182; `v1630`: `78.8%`, n=33).
- `py/scripts/coop_curriculum.py` had two bugs preventing the ramp from firing:
  1. `SamplingWeights.__init__` does not write `lineup_ascensions` into `sampling.json` (only `sampling.active.json`), so `coop_curriculum.py` saw `lineup_ascensions == None`.
  2. Per-lineup `a5_n >= 30` was mathematically unreachable in a 2,000-game rolling window across 15 `2p` lineups (`0.0225 * 0.25 * 2000 = 11.25 < 30`).

### Fixes Executed (Zero Interruption to Training)

1. **Seat-scaled `max_steps` & per-seat forensics (`py/scripts/eval_v01111_baseline.py`, `py/scripts/eval_coop_suite.py`):**
   - `max_steps` now scales by `len(party)` by default (`3500 / 7000 / 10500 / 14000` for `1p`–`4p`; opt-out via `--no-scale-max-steps`).
   - `_extract_forensics` now also records `deck_size_per_seat` and `unused_potions_per_seat`.
2. **Per-seat & death-only diagnostics (`py/scripts/analyze_coop_eval.py`):**
   - Added `avg_unused_potions_death_per_seat`, `avg_deck_size_death_per_seat`, and `by_group` table separating true deaths from `MAX_STEPS` truncations while keeping all legacy fields backward-compatible.
3. **Pooled A5 -> A10 ramp & `sampling.active.json` fallback (`py/scripts/coop_curriculum.py`):**
   - Seeds `lineup_ascensions` from `sampling.active.json` when omitted in `sampling.json`, and falls back to pooled seat-group A5/A10 statistics when per-lineup `n < min_games`.
4. **Live `sampling.json` hot-reload (`runs/coop-multichar-v3-moe8/sampling.json` -> `sampling.active.json` `version: 10`):**
   - Ramped all 15 `2p` lineups from `25% A5 / 75% A10` -> `10% A5 / 90% A10` (+20% more `2p|A10` episodes/hr) and gently rebalanced `1p` weights (`SILENT 0.112 -> 0.122`, `IRONCLAD 0.072 -> 0.068`).
   - Confirmed applied live with `RUNNING`, `44/44` hosts, `v1632`, `HOST_P99 = 19.7 ms`, `VRAM = 8660 MiB`, and zero interruption.
5. **Tests verified:**
   - Added unit coverage in `py/tests/test_eval_coop_suite.py`, `py/tests/test_analyze_coop_eval.py`, and `py/tests/test_coop_curriculum.py` (`17 passed` under ROCm Python).

### Updated Next-Milestone Plan (`~v1850`)

- Run the next greedy eval with seat-scaled `max_steps` to measure true un-truncated `4p` WR and clean per-seat forensics.
- If `SILENT` continues to lag in `1p`/`2p` at `~v1850` (currently lowest solo stochastic WR at `15.3%` and the only character without a `solo_anchor`), enable `checkpoints/v01111/SILENT-S35v3-v133333-ema.pt` in `solo_anchor.teachers` at the next planned checkpoint boundary.
