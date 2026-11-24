# Phase D: a value network that predicts well and plays worse

Simulator commit `e5d26285ab`. 8,000 battles collected for training, 8,000 played for evaluation. Intervals are 95%. All battles use the paired design (`--compare` gives pair-by-pair differences on the same teams).

## What was built

**The problem the design had to solve.** The roadmap planned to train on the 165-feature hybrid observation. That observation is read from poke-env's battle object, which only describes the present. The search needs values for *hypothetical* positions: after one simulated turn, these two Pokémon in front with this much HP, or one of them fainted. A network trained on the hybrid observation cannot be evaluated there.

**`psbot/value/features.py`: 56 position features** computed from a `Leaf` (who is in front on each side, with what HP) plus what the one-turn model leaves unchanged:
- material: HP totals, Pokémon remaining and healthy, unrevealed opponents (counted as healthy);
- the matchup in front: our best hit and their likely hit as shares of the remaining HP, KO chances both ways, turn order, the expected exchange, and each side's best switch-in against the other's Pokémon in front;
- boosts (cleared for a Pokémon that switched in), status, hazards, screens, Tera and turn number.

The same function encodes the present (for training) and a leaf (for search). The network therefore sees the same kind of input in play as in training.

**`psbot/value/collect.py`:** `--record-states` on `evaluate_paired.py` stores, at every decision of both players, the position features, the hybrid observation, and what the Phase B engine and Phase C search think the best action is worth. When the battle ends, each row is labelled with whether that player won. Recording runs after the player has chosen, so it never changes a decision. There were 0 snapshot failures in 8,000 battles.

**`psbot/value/train.py`, `scripts/train_value.py`:**
- **Model:** one hidden layer of 32 units, trained with torch.
- **Split:** by team pair, never by position: `pair % 5 == 0` is the test set and `== 1` the validation set.
- **Play time:** the network is evaluated in numpy, so playing does not import torch.

**`psbot/value/search.py`, agent `search_value`:** the Phase C search (attack-only) with each (action, reply) entry rescored by the network.
- **Three outcomes per turn:** the turn model's outcome is split into neither fainting, ours fainting, or theirs fainting.
- **HP in the no-faint outcome:** the expected HP *given survival*, with the knockout share of the expected damage removed.
- **The entry:** `scale × (E[V(leaf)] − V(now))`, plus the engine components the turn model does not cover (status, setup, hazards, recovery), exactly as in Phase C.
- **`scale`:** converts win probability to the engine's HP-bar unit. It is chosen so that, averaged over held-out positions, one HP bar of damage to their active Pokémon is worth the engine's `damage` weight of 1. Measured value: 4.74.

**Supporting change:** `TurnModel.outcome` was split into `turn` (play the pairing forward) and the scoring, and the next-turn duel now caches the matchup independent of HP. Phase C's numbers are unchanged; its 13 tests pass as before.

## Data

Training seeds 100 to 103. None of them is used for evaluation.

| Run | Pairs | Battles |
| --- | --- | --- |
| `search` vs `heuristic_v3` | 2,000 | 4,000 |
| `search` mirror | 1,000 | 2,000 |
| `search` vs `setup_sweeper` | 500 | 1,000 |
| `search` vs `switch_predictor` | 500 | 1,000 |

Both sides of every battle were recorded: **484,295 positions**, split 289,821 train, 97,738 validation, 96,736 test (800 team pairs).

**Model size was chosen on validation only.** The first configuration (two layers, 128 and 64 units) overfitted within one to four epochs. That is the effective data size showing: positions within a battle are highly correlated. I swept sizes from 16 to 128-64 and weight decay from 1e-4 to 0.1 *on the validation pairs*; one layer of 32 with decay 0.1 did best. For transparency: I saw the first configuration's test score (Brier 0.1691) before the sweep. The test pairs played no part in choosing the final configuration.

## Gate 1: calibration (met)

Held-out test pairs. The heuristics output scores, not probabilities, so each is turned into a prediction by a logistic regression fitted on the training positions:
- **material:** HP difference and Pokémon-count difference;
- **heuristic:** those two plus the Phase C search's value of its best action (or the engine's best score where the search does not run).

| Model | Brier | Log loss | Calibration error |
| --- | --- | --- | --- |
| constant 50% | 0.2500 | 0.6931 | - |
| material | 0.1752 | 0.5184 | 0.0052 |
| heuristic | 0.1713 | 0.5086 | 0.0068 |
| **value net** | **0.1679** | **0.4998** | **0.0047** |
| value net + 165-feature hybrid observation | 0.1689 | 0.5016 | 0.0058 |

- **Value net minus heuristic: −0.0034 Brier (−0.0055 to −0.0013)**, bootstrapping over team pairs. It is better at every stage of the battle: turns 1 to 5, 0.2329 vs 0.2362; turns 6 to 15, 0.1841 vs 0.1874; turn 16 on, 0.1298 vs 0.1334.
- **The gain is real but small.** Most of what predicts the winner is material, which a two-number logistic regression already captures.
- **The hybrid observation adds nothing.** Adding it to the position features made held-out predictions slightly worse. So the 56 leaf-computable features lose nothing by not reading the battle object, and the design constraint above cost no accuracy.

## Gate 2: play (not met)

| `search_value` vs | Pairs | Win rate | Compared with `search` on the same teams |
| --- | --- | --- | --- |
| **`search`** (seed 8, fresh) | 2,000 | **45.2%** (43.9% to 46.6%) | - |
| `setup_sweeper` (seed 4) | 1,000 | 48.9% (46.8% to 50.9%) | −1.7 (−4.2 to +0.9) |
| `switch_predictor` (seed 4) | 1,000 | 47.5% (45.5% to 49.5%) | **−4.0 (−6.8 to −1.3)** |

A better-calibrated evaluation produced a clearly weaker player.

**What changed in its play.** Its opponent "faced a setup sweeper" in 3.9% of battles, against 0.7% when `search` plays `heuristic_v3`: `search_value` sets up far more often. Its switch-ins also fainted less (6.4% vs 8.5%), which means it switched less.

**Why (measured, offline).** I checked how much one HP bar of damage to their active Pokémon is worth through the network, converted to engine units, on the test positions. The engine values it at 1.0 everywhere:

| Positions | Value of 1 HP bar of damage |
| --- | --- |
| close (predicted 30% to 70%) | 1.41 |
| lopsided (below 15% or above 85%) | **0.36** |

That is what a win probability *should* do: in a decided game, damage changes little. But the engine components the search keeps (setup, status, hazards, recovery) are still added at full HP-bar value in every position. In a lopsided game they outweigh attacking by about three to one. So a winning `search_value` stops pressing its advantage, and a losing one plays for setup instead of damage. The network is not wrong. The bug is in combining two currencies with one fixed exchange rate.

## Follow-up: one exchange rate per position (tried; not enough)

**`search_value_local`:** the kept engine components are multiplied by the network's *local* value of one HP bar of damage to their Pokémon in front, in engine units: `scale × (V(their HP − 0.1) − V(their HP + 0.1)) / 0.2` at the current position, clipped to 0.1 to 3.0 (`ValueTurnModel.exchange_rate`). `scale` was set so that this averages about 1 (its measurement held the matchup features fixed, while this one re-encodes them, so not exactly 1): the change is mainly in *where* setup, status and hazards are worth more or less. Same network, no new data.

| `search_value_local` vs | Pairs | Win rate | vs `search_value`, same teams | vs `search`, same teams |
| --- | --- | --- | --- | --- |
| **`search`** (seed 8) | 2,000 | **46.0%** (44.6% to 47.3%) | +0.7 (−1.1 to +2.5) | - |
| `setup_sweeper` (seed 4) | 1,000 | 49.5% (47.5% to 51.5%) | +0.7 (−1.9 to +3.2) | −1.0 (−3.6 to +1.6) |
| `switch_predictor` (seed 4) | 1,000 | 48.1% (46.1% to 50.1%) | +0.6 (−2.0 to +3.2) | **−3.5 (−6.2 to −0.7)** |

- **The behaviour moved the way the diagnosis predicted:** against `search`, its opponent faced a setup sweeper in 2.7% of battles (3.9% for `search_value`, 0.7% for `search`).
- **The result barely moved:** every difference from `search_value` is under 1 point and inside the noise, and it still loses to `search` and to `search` on the same `switch_predictor` teams.
- **So the exchange rate was a real effect but not the main cause of the gap.** The remaining candidates, none measured yet: the network's leaf values are noisier per pairing than the engine's hand terms (a 0.003 Brier gain on the *present* position says little about ranking similar hypothetical leaves), and the leaves miss what moves do besides damage (next step 2 below).

## Decision

- **`search_value` is not promoted.** It stays registered for comparison and for the follow-up below. The default agent stays `heuristic`; the human-test candidate stays `heuristic_v3`, and `search` is still the strongest bot-vs-bot candidate.
- **The network and its training pipeline are kept.** Gate 1 shows the network evaluates positions better than the heuristics do. What failed is how its values are combined with the engine's other terms.

## Not done in this phase

- **Policy network (move ordering and pruning):** the roadmap marked it "later". With a one-turn search there is nothing to prune: every action is already evaluated.
- **Self-play with frozen snapshots:** not needed yet. The training data came from fixed bots, and the network did not learn to play, so there was nothing to snapshot.

## Next steps worth considering

1. ~~One exchange rate per position~~: tried above, +0.7 points, within noise.
2. **Let the network see what the static terms price:** apply the move's own effects to the leaf (boosts from setup, the status it inflicts, hazards it sets). Then drop those static components, so everything is in one currency. This is more work, and it needs the effect data for each move to be right.
3. **More battles before a bigger network.** The model-size sweep says the limit is the number of independent battles, not capacity.

## Reproduce

```bash
scripts/start_server.sh   # in another terminal
uv run python scripts/evaluate_paired.py search heuristic_v3 -n 2000 --seed 100 --run-dir logs/value/search-vs-v3 --record-states --shard 0/4   # and 1/4 .. 3/4
uv run python scripts/evaluate_paired.py search search -n 1000 --seed 101 --run-dir logs/value/search-mirror --record-states --shard 0/2
uv run python scripts/evaluate_paired.py search setup_sweeper -n 500 --seed 102 --run-dir logs/value/search-vs-setup --record-states
uv run python scripts/evaluate_paired.py search switch_predictor -n 500 --seed 103 --run-dir logs/value/search-vs-switch --record-states
uv run python scripts/train_value.py logs/value/search-vs-v3 logs/value/search-mirror logs/value/search-vs-setup logs/value/search-vs-switch --out checkpoints/value/value_net.npz
uv run python scripts/evaluate_paired.py search_value search -n 2000 --seed 8 --run-dir logs/eval/phaseD-value-vs-search --shard 0/4
uv run python scripts/evaluate_paired.py - - --run-dir logs/eval/phaseD-value-vs-setup_sweeper --report --compare logs/eval/phaseC-attack-vs-setup_sweeper
uv run python scripts/evaluate_paired.py search_value_local search -n 2000 --seed 8 --run-dir logs/eval/phaseD-local-vs-search --shard 0/4   # and 1/4 .. 3/4
uv run python scripts/evaluate_paired.py - - --run-dir logs/eval/phaseD-local-vs-search --report --compare logs/eval/phaseD-value-vs-search
```
