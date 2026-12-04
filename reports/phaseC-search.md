# Phase C: a one-turn payoff matrix, and what the game theory cost

Simulator commit `e5d26285ab`. 26,000 new paired battles. All agents are built on the Phase B engine (`heuristic_v3`). Intervals are 95%. The last column of each table is a pair-by-pair difference on the same team pairs (`--compare`).

## What was built

**`psbot/search/payoff.py`: one turn, both choices.**
- **Our options:** the engine's legal actions.
- **Theirs:** "attack" (their likely strongest move, from the move model) or "switch to X" for each revealed bench Pokémon with at least 25% HP.
- **Each entry plays one turn out:** turn order, knockouts preventing the slower hit, entry hazards, and the incoming Pokémon taking the attack that was aimed at the one leaving. Then it adds the next turn's exchange between whichever two Pokémon now face each other.
- **Kept from the engine:** every component this model does not cover (status, setup, recovery, hazards, self-damage, the boosted-foe terms, the sweep and endgame projection, switching tempo) is added to our row unchanged.

**`psbot/search/matrix.py`: the matrix solved as a zero-sum game** (regret matching+, numpy only, about 20 ms per turn). It reproduces the closed-form answers: rock-paper-scissors 1/3 each, dominated strategies dropped, a 2×2 attack-or-switch dilemma at exactly 10/90.

**`psbot/players/search.py`: four ways to turn the matrix into an action** (`mode`). The search runs on about 85% of decisions; free switches and turns with a single legal action go to the engine.

## Results

### The planned agent loses

Sampling from the equilibrium (`search_nash`), the design the roadmap proposed:

| `search_nash` vs | Win rate | Compared with `heuristic_v3` on the same teams |
| --- | --- | --- |
| `heuristic_v3` (2,000 pairs) | **47.3%** (46.0% to 48.6%) | - |
| `setup_sweeper` | 50.0% | -4.9 (-7.6 to -2.1) |
| `switch_predictor` | 47.9% | -0.5 (-3.3 to +2.2) |

It did what it was meant to: moves into an immunity against `switch_predictor` fell from 5.7% to 4.8%. But it lost more games than that saved.

### Ablation: which part costs

Each variant against `heuristic_v3`, 1,000 pairs on the same teams as the `search_nash` run:

| Mode | How it chooses | Win rate vs v3 | vs `search_nash`, same teams |
| --- | --- | --- | --- |
| `nash` | sample the equilibrium | 47.3% | - |
| `prior` | best response to "attacks 85%, otherwise switches" | 48.9% (47.1% to 50.7%) | +1.2 (-1.3 to +3.8) |
| `nash_argmax` | the equilibrium's most likely action | 50.7% (48.8% to 52.6%) | +3.0 (+0.5 to +5.6) |
| `attack_only` | best response to "attacks" | **52.9%** (51.0% to 54.9%) | **+5.3 (+2.7 to +7.9)** |

Two separate costs:
- **Sampling** loses about 3 points. Mixing is only worth it against an opponent that exploits predictability, and these bots barely do.
- **Expecting switches** loses the rest. The equilibrium assumes the opponent switches perfectly into our weak spots, and so does the 15% prior. Bot opponents do not, so hedging against it gives up damage for nothing.

What is left when the opponent is assumed to attack, as the engine always assumed, is the payoff model alone. **It beats the engine's own components.** The likely reason is how it values a switch. The engine charges an incoming Pokémon the opponent's best move *against that Pokémon*. The model charges it the move that was actually aimed at the Pokémon leaving, which is what happens in a real battle.

### Confirmation on fresh teams

`attack_only` was the best of four variants, so its 52.9% was likely flattered by the choice. It was rerun on new teams (seed 7) and against both sparring partners:

| `search` (attack-only) vs | Pairs | Win rate | Compared with `heuristic_v3` on the same teams |
| --- | --- | --- | --- |
| `heuristic_v3`, fresh teams | 2,000 | **53.8%** (52.4% to 55.1%) | - |
| `switch_predictor` | 1,000 | 51.5% (49.5% to 53.6%) | **+3.1 (+0.5 to +5.8)** |
| `setup_sweeper` | 1,000 | 50.5% (48.5% to 52.5%) | **-4.3 (-7.0 to -1.7)** |

- **Head to head, it holds:** 53.8% on fresh teams, consistent with 52.9%.
- **Against the switch predictor, it is better**, without mixing at all. It hits immunities just as often (5.6%), so the gain comes from what it does around them (taking hits on the right Pokémon), not from avoiding them.
- **Against the setup sweeper, it gives back Phase B's gain.** The 4.3-point loss matches the 4.2 points v3 gained over v2 there. The likely cause, not yet confirmed: the turn model treats every reply as an attack, so a setup turn looks like a weak attack instead of the start of a sweep. The boosted-foe terms only apply once a boost has happened.

## Against the Phase C gate

The gate was: at least 55% against `heuristic_v2` on the paired design, and fewer moves into an immunity against `switch_predictor`.

- **Win rate: not met.** 53.8% against `heuristic_v3` (v3 is level with v2). It clearly beats the previous best, but falls short of the 55% set in advance.
- **Immunities: not met** by the agent that wins. Only `search_nash` cut them (5.7% to 4.8%), and it loses games.

## Decision

- **`search` (attack-only) is a candidate, not a promotion.** It beats v3 head to head and against predicted switches, but it is clearly worse against setup, and the rule since Phase 7 has been "no worse anywhere measured".
- **The default agent stays `heuristic`.** The candidate to test against people stays `heuristic_v3` until the setup regression is fixed.
- **`search_nash` stays registered** for comparison. It is the right tool against an opponent that really exploits predictability, and these bots are not that. Whether people are is a human-games question.

## Next steps worth considering

1. **Setup as a reply:** add "sets up" as an opponent column, using its likely boosting moves from the move model, with the boost carried into the continuation. This targets the regression directly.
2. **Calibrate the switch prior instead of guessing it:** measure how often each opponent type switches out of a bad matchup (the Phase 6 opponent-adaptation code already predicts attack, switch or support), then use that as the column weights.
3. **Two turns instead of one**, now that one turn has shown the payoff model is sound.

## Reproduce

```bash
scripts/start_server.sh   # in another terminal
uv run python scripts/evaluate_paired.py search heuristic_v3 -n 2000 --seed 7 --run-dir logs/eval/phaseC-search-vs-v3 --shard 0/4   # and 1/4 .. 3/4
uv run python scripts/evaluate_paired.py search_nash heuristic_v3 -n 2000 --seed 6 --run-dir logs/eval/phaseC-nash-vs-v3 --shard 0/4
uv run python scripts/evaluate_paired.py search setup_sweeper -n 1000 --seed 4 --run-dir logs/eval/phaseC-search-vs-setup --shard 0/2
uv run python scripts/evaluate_paired.py - - --run-dir logs/eval/phaseC-search-vs-setup --report --compare logs/eval/phaseB-v3-vs-setup_sweeper
```

The `prior` and `nash_argmax` ablations ran through a wrapper that registered them as agents. Neither is registered by default; pass `mode=` to `SearchPlayer` to reproduce them.
