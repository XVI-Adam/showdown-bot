# Tera timing: Terastallize only when it changes the turn

Simulator commit `e5d26285ab`. Intervals are 95%.

## The problem

The engine's Tera rule (`terastallize_reason`) Terastallized with the chosen attack whenever the attack was of the Tera type, would not already KO, and the Tera type was not weak to the opponent's types. It never weighed spending a once-per-battle resource. In 14 human games, 4 of the 11 Teras came on turn 1, and one was on a Cinccino at 5% HP.

## The rule (`decisive_tera_reason`, agent `heuristic_v3_tera`)

Terastallize with the chosen move only if, recomputed by the same damage calculator with our Pokémon's types and STAB as Terastallized:

- **offence:** our KO chance goes from below 50% to at least 80%; or
- **defence:** their KO chance on us (the engine's model of their best hit) goes from at least 50% to at most 20%.

Otherwise keep Tera. Stellar Tera is not modelled (kept). The thresholds are first guesses, not tuned. The change is a single flag on the v3 weights (`tera_decisive`), so it is measured alone.

## Result

| | Pairs | Win rate |
| --- | --- | --- |
| `heuristic_v3_tera` vs `heuristic_v3` (seed 9) | 2,000 | **51.9%** (50.7% to 53.2%) |

When each Terastallizes, from 200 further battles of the same matchup (`scripts/tera_timing.py`):

| | Battles with a Tera | Tera on turn 1 | Turns 1 to 3 | Median turn |
| --- | --- | --- | --- | --- |
| `heuristic_v3` (old rule) | 155 / 200 | 26 | 48 | 6 |
| `heuristic_v3_tera` | 141 / 200 | 6 | 14 | 10 |

- **A small, real gain.** The interval excludes 50%.
- **Behaviour changed as intended.** Turn-1 Teras fell from 26 to 6; it still uses Tera in most battles, just later.
- **Not tested against people.** 2,000 bot-vs-bot pairs say nothing about how humans punish or bait an early Tera.

## Reproduce

```bash
scripts/start_server.sh   # in another terminal
uv run python scripts/evaluate_paired.py heuristic_v3_tera heuristic_v3 -n 2000 --seed 9 --run-dir logs/eval/tera-decisive-vs-v3 --shard 0/4   # and 1/4 .. 3/4
uv run python scripts/evaluate_paired.py - - --run-dir logs/eval/tera-decisive-vs-v3 --report
uv run python scripts/tera_timing.py
```
