# Phase B: known gaps, and playing against setup

Simulator commit `e5d26285ab`. 14,000 new paired battles (Phase A's method: each team pair played twice with the teams swapped). The new engine is `heuristic_v3` = `heuristic_v2` plus the settings below, all off by default, so `heuristic` and `heuristic_v2` play exactly as before, apart from the two lookup fixes in section 1, which apply to every agent.

## Diagnosis first

300 recorded battles of `heuristic_v2` against `setup_sweeper`, looking at the opponent's first boost and what followed:

- **The boost turn itself does not decide much.** We switched on 46% of those turns and attacked on 48%. The booster went on to take 2 or more of our Pokémon after 21.5% of switches and 21.6% of attacks: no difference.
- **What follows does.** While a boosted foe stayed in, 13% of our choices were non-damaging moves in the battles where it then swept us, against 3% where it did not. Those were Protect, Wish, our own Calm Mind or Quiver Dance, Rest, recovery and hazards, each of which gives the booster another free turn.
- Found on the way, **not fixed:** a Vivillon used Sleep Powder on a Cresselia over a dozen turns in a row (it kept waking and being slept again) and never attacked. Status is valued without asking whether it leads anywhere.

That shaped the main change below: judge moves against a boosted foe by whether they do anything about the boosts.

## What changed

**1. Lookup fixes (every agent).**
- **Greninja:** a Greninja-Bond is shown as "Greninja", so the engine no longer assumes Protean (it now treats the ability as uncertain).
- **In-battle formes:** these are looked up under the forme they come from (the dex's `battleOnly`) before the base species. Ogerpon-Wellspring-Tera now gets Wellspring Ogerpon's moves instead of Teal Mask's, and the forme's fixed ability, Embody Aspect, instead of the pre-Tera Water Absorb.

**2. Scarf-aware speed (`scarf_aware`).**
- **What:** the chance that we move first now counts an unrevealed Choice Scarf, weighted by how often the species carries one in the measured set statistics. 68 of 509 species can; Gardevoir does 63% of the time.
- **Choice-lock inference:** once the opponent has chosen two different moves since coming in, it cannot hold a Choice item, so the Scarf chance drops to 0.
- **Where it matters:** the chance to act before being knocked out, and the one-turn exchange, now blend the two speed outcomes instead of assuming one.

**3. Boosted foes (`boosted_foe_passive` 0.15, `boosted_foe_reset` 0.25 per boost stage).**
- **Penalised:** against an opponent with positive Attack, Special Attack or Speed boosts, moves that do nothing about them: self-targeted status moves (healing, Protect, setup), hazards, Wish and Substitute.
- **Rewarded:** moves that undo the boosts: Haze, Clear Smog, Topsy-Turvy, Spectral Thief, phazing (only while they have another Pokémon to bring in), and Encore when the foe's last move was a setup move.
- **The weights are first guesses, not tuned.**

## Results

| `heuristic_v3` vs | Pairs | Win rate | Paired 95% interval | `heuristic_v2` on the same teams | Difference, pair by pair |
| --- | --- | --- | --- | --- | --- |
| `setup_sweeper` | 1,000 | **54.9%** | 52.8% to 56.9% | 50.6% | **+4.2 (+1.7 to +6.8)** |
| `switch_predictor` | 1,000 | 48.4% | 46.4% to 50.4% | 50.0% | -1.7 (-4.2 to +0.9) |
| `heuristic_v2` | 2,000 | 50.4% | 49.2% to 51.7% | - | - |

The *same teams* column is exact: the sparring-partner runs reuse Phase A's seed, so v2 and v3 faced identical team pairs, and the last column compares them pair by pair (`--compare`).

**Which change did it** (against `setup_sweeper`, same teams, versus v2):

| Agent | Win rate | Difference from v2 |
| --- | --- | --- |
| v2 + Scarf-aware speed only | 53.5% | +2.9 (+0.4 to +5.5) |
| v2 + boosted-foe terms only | 54.2% | +3.6 (+1.1 to +6.2) |
| Both (`heuristic_v3`) | 54.9% | +4.2 (+1.7 to +6.8) |

Each helps on its own, but the gains do not add up (2.9 + 3.6 is more than 4.2), and the intervals overlap, so how the gain splits is not established. The Scarf result was not expected against a setup bot. Its lower bound is close to zero, and this table makes several comparisons, so treat it as likely rather than established.

**Targeted metrics against `setup_sweeper`:**

| | `heuristic_v2` | `heuristic_v3` |
| --- | --- | --- |
| Win rate once a setup sweeper appeared | 39.4% (36.6% to 42.3%) | 41.9% (39.0% to 44.8%) |
| Swept (one Pokémon took 3+ of ours) | 34.8% | 32.6% |
| Switch-in fainted before acting | 7.7% | 7.5% |
| Moves missed or failed | 3.8% | 3.9% |

The direction is right, but none of these intervals separate at this size. The win-rate difference above, measured pair by pair, is what does separate.

## Against the Phase B gate

The gate was: the win rate against setup and the rate of missed or failed moves both improve, with non-overlapping intervals.

- **Win rate against setup: met.** +4.2 points pair by pair (+1.7 to +6.8). The narrower "win rate once a sweeper appeared" improved by 2.5 points, but its intervals still overlap.
- **Missed or failed moves: not met.** 3.8% vs 3.9%. Nothing in this phase targeted misses (accuracy is already modelled), so that half of the gate was poorly chosen.
- **No cost elsewhere detected:** level against v2 (50.4%). Against `switch_predictor` it is -1.7, an interval that includes zero but leans negative. Worth watching, not acting on.

**Decision:** `heuristic_v3` becomes the new candidate, ahead of `heuristic_v2`, for the same reason v2 was: better where it was aimed, no worse anywhere measured. The default agent stays `heuristic` until human games say otherwise. Predicted switches are untouched (immunity hits 5.7% against `switch_predictor`). That is the Phase C search's job.

## Reproduce

```bash
scripts/start_server.sh   # in another terminal
uv run python scripts/evaluate_paired.py heuristic_v3 setup_sweeper -n 1000 --seed 4 --run-dir logs/eval/phaseB-v3-vs-setup_sweeper --shard 0/2   # and 1/2
uv run python scripts/evaluate_paired.py - - --run-dir logs/eval/phaseB-v3-vs-setup_sweeper --report --compare logs/eval/phaseA-heuristic_v2-vs-setup_sweeper
uv run python scripts/evaluate_paired.py heuristic_v3 heuristic_v2 -n 2000 --seed 5 --run-dir logs/eval/phaseB-v3-vs-v2 --shard 0/4   # and 1/4 .. 3/4
```
