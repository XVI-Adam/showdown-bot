# Phase A: paired evaluation and sparring partners

Simulator commit `e5d26285ab`, local server. 19,600 battles in all, every one in `gen9pairedrandombattle`: the Gen 9 Random Battle ruleset with teams from the simulator's own random-battle generator, supplied by the players so that each team pair can be played twice with the teams swapped. Intervals are 95%. Every pair in every run was verified after the fact as truly swapped; none had to be dropped.

## 1. Does pairing make evaluation cheaper?

Yes, but by much less than hoped.

| Run | Pairs | A's win rate | Paired interval | Same battles as independent | Variance ratio |
| --- | --- | --- | --- | --- | --- |
| `heuristic_v2` vs `heuristic` | 2,000 | 52.6% | 51.3% to 54.0% | 51.1% to 54.2% | 1.24 |
| `heuristic` mirror, seed 2 | 1,000 | 52.8% | 50.9% to 54.6% | 50.6% to 54.9% | 1.36 |
| `heuristic` mirror, seed 3 | 1,000 | 49.7% | 47.9% to 51.5% | 47.5% to 51.9% | 1.52 |
| `heuristic` vs `setup_sweeper` | 1,000 | 48.8% | 46.8% to 50.7% | 46.6% to 50.9% | 1.25 |
| `heuristic` vs `switch_predictor` | 1,000 | 49.5% | 47.6% to 51.5% | 47.4% to 51.7% | 1.30 |
| `heuristic_v2` vs `setup_sweeper` | 1,000 | 50.6% | 48.6% to 52.6% | 48.4% to 52.8% | 1.22 |
| `heuristic_v2` vs `switch_predictor` | 1,000 | 50.0% | 48.1% to 52.0% | 47.9% to 52.2% | 1.26 |

The **variance ratio** is how many independent battles one paired battle is worth: 1.2 to 1.5 here. That shrinks intervals by 10% to 18% for the same number of battles, or saves 20% to 35% of the battles for the same interval. Detecting a one-point effect still takes roughly 7,000 battles, not the 10,000 Phase 5 estimated, but nowhere near the large saving the roadmap expected.

**Why only that much:** 60% to 67% of pairs split one win each. The team clearly matters, but a pair splits just as often when the in-game luck (damage rolls, accuracy, critical hits, speed ties) differs between the two games, and pairing does nothing about that. The team is not the main source of noise; in-battle randomness is.

**Possible next lever (not done):** make both games of a pair use the same battle random seed as well (common random numbers). The local server chooses battle seeds itself, so this needs either a server change or driving the simulator directly.

## 2. Reproducing the earlier result

`heuristic_v2` vs `heuristic`, 4,000 paired battles: **52.6% (51.3% to 54.0%)**. Earlier unpaired runs pooled to 52.7% (51.2% to 54.2%). They agree, so the paired format does not change the game in any way this can detect. That fits: the battles look the same as random battles as far as the metrics can tell (similar immunity, miss and switching rates to Phase 7).

### A scare that was not a bug

The first mirror (seed 2) gave player A, the player who sends the challenges, 52.8% with an interval that excludes 50%. If that were a seat advantage or a bug that only shows when the bot plays as p2, every earlier evaluation would be biased toward the first-listed agent. Two checks:

- A diagnostic that changed which player sends the challenges every 50 pairs (1,600 mirror battles): A won 49.5% when it challenged and 49.6% when it did not; 49.5% as p1 and 49.6% as p2. No seat effect.
- The same mirror again on a fresh seed: 49.7% (47.9% to 51.5%).

All three mirrors pooled: about 50.8% of 5,600 battles, consistent with 50%. The 52.8% run was about three standard errors out, roughly a 1-in-250 draw. It is reported here rather than rerun away.

### A real bug, found and fixed

Shards running in parallel wrote the shared team cache at the same moment and could corrupt it, which crashed one run after 100 pairs. The cache is now written atomically and merged, and an unreadable cache is simply rebuilt. A test covers it. Earlier runs were unaffected: they read the cache successfully, and the pair check would have caught any wrong team.

## 3. Sparring partners

Both are the baseline `heuristic` with one habit added (`psbot/players/scenario.py`). They are as strong as the baseline (the baseline wins 48.8% and 49.5% against them), so they test style, not strength.

**They do what they were built to do:**

| | Against `setup_sweeper` | Against `switch_predictor` | Against `heuristic` (mirror) |
| --- | --- | --- | --- |
| `heuristic` faced a setup sweeper | **57.1%** of battles | 1.2% | 1.3% |
| `heuristic` moves into an immunity | 1.9% | **5.7%** | 2.6% |

Setup now happens in most battles instead of almost none. Against the switch predictor, our moves into an immunity double. Phase 5 traced most immune hits to the opponent switching after we chose, and this bot makes that happen on purpose.

**What they show about the agents:**

| | `heuristic` | `heuristic_v2` |
| --- | --- | --- |
| vs `heuristic` (paired) | 50% (mirror) | 52.6% (51.3% to 54.0%) |
| vs `setup_sweeper` | 48.8% (46.8% to 50.7%) | 50.6% (48.6% to 52.6%) |
| Win rate after facing a setup sweeper | 37.9% (35.1% to 40.7%) | 39.4% (36.6% to 42.3%) |
| Swept against `setup_sweeper` | 36.6% | 34.8% |
| vs `switch_predictor` (paired) | 49.5% (47.6% to 51.5%) | 50.0% (48.1% to 52.0%) |
| Moves into an immunity vs `switch_predictor` | 5.7% | 5.6% |

- **Setup is the weakness people exploit, and it is now measurable.** Facing an actual setup sweeper, both agents win under 40%. `heuristic_v2`'s sweep check helps at most a little: every difference is inside the noise.
- **Neither agent plays around predicted switches.** The immunity rate is the same for both (5.7% vs 5.6%). Nothing in either engine models the opponent's switch, which is what the Phase C search is for.
- **`heuristic_v2`'s edge over `heuristic` does not carry over to these styles.** It beats the plain baseline by 2.6 points, but against the two styled versions of that baseline it is level. The improvements it has are against the baseline's habits, not against setup or prediction.

## What this means for the roadmap

- **Phase A gate:** both parts met, the first only partly. Paired intervals are narrower (10% to 18%), and the 52.6% reproduced. The saving is modest, so later phases should still plan on several thousand battles per comparison.
- **Phase B and C targets are now concrete numbers.** Win rate after facing a setup sweeper (about 38% today) and moves into an immunity against `switch_predictor` (about 5.6% today) are the two metrics they need to move.

## Reproduce

```bash
scripts/setup_showdown.sh        # once: installs the paired format
scripts/start_server.sh          # in another terminal
uv run python scripts/evaluate_paired.py heuristic_v2 heuristic -n 2000 --seed 1 --run-dir logs/eval/phaseA-v2-vs-h --shard 0/4   # and 1/4, 2/4, 3/4
uv run python scripts/evaluate_paired.py heuristic_v2 heuristic --run-dir logs/eval/phaseA-v2-vs-h --report
uv run python scripts/evaluate_paired.py heuristic setup_sweeper -n 1000 --seed 4 --run-dir logs/eval/phaseA-heuristic-vs-setup_sweeper
```
