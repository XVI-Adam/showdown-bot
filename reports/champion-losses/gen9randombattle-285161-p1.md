# heuristic_v3_tera: gen9randombattle-285161 (p1)

- Result: **lost** in 26 turns (normal); KOs dealt 2, suffered 6
- Decisions analysed: 30; failures found: 4
- Impact is estimated win probability lost; confidence falls with estimator disagreement and with what the player could not know. Estimates come from our engine, search and value network, so they share their blind spots (unseen moves, multi-turn plans).

| # | Turn | Category | What happened | Impact | Confidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 21 | incorrect_prediction (read_failed) | chose move foulplay; they switch volcanion; best vs that was switch cramorant (+1.39 HP bars) | 0.293 | 0.67 |
| 2 | 19 | incorrect_prediction (unexpected_switch) | chose switch basculegionf; they switch pawmot; best vs that was move foulplay (+0.62 HP bars) | 0.130 | 0.61 |
| 3 | 4 | incorrect_prediction (read_failed) | chose switch basculegionf; they move closecombat; best vs that was switch cramorant (+0.46 HP bars) | 0.097 | 0.45 |
| 4 | 2 | preventable_sweep | Pawmot took 3 KOs; 2 avoidable decision(s) during its run | 0.097 | 0.38 |

## Details

### 1. Turn 21: incorrect_prediction
- Turn 21: umbreon (67%) vs pawmot (28%); chose **move foulplay**
  - Engine top 3: move foulplay -1.89, move toxic -2.59, move wish -2.73
  - engine: best move foulplay, regret 0.00, rank 1 (best)
  - search_attack: best switch cramorant, regret 0.56, rank 2 (mistake)
  - search_worst: best switch cramorant, regret 0.93, rank 2 (mistake)
  - search_nash: best switch cramorant, regret 0.56, rank 2 (mistake)
  - Their threat: doubleshock (revealed), 51% expected, 0% to KO
  - They actually chose: switch volcanion (known only afterwards)

### 2. Turn 19: incorrect_prediction
- Turn 19: umbreon (67%) vs volcanion (100%); chose **switch basculegionf**
  - Engine top 3: switch basculegionf -0.22, move foulplay -0.48, move toxic -0.57
  - engine: best switch basculegionf, regret 0.00, rank 1 (best)
  - search_attack: best switch basculegionf, regret 0.00, rank 1 (best)
  - search_worst: best move foulplay, regret 0.62, rank 6 (mistake)
  - search_nash: best move foulplay, regret 0.62, rank 6 (mistake)
  - Their threat: steameruption (revealed), 31% expected, 0% to KO
  - They actually chose: switch pawmot (known only afterwards)

### 3. Turn 4: incorrect_prediction
- Turn 4: flapple (100%) vs medicham (100%); chose **switch basculegionf**
  - Engine top 3: switch basculegionf -0.26, switch cramorant -0.28, move outrage -0.63
  - engine: best switch basculegionf, regret 0.00, rank 1 (best)
  - search_attack: best switch cramorant, regret 0.46, rank 2 (mistake)
  - search_worst: best move outrage, regret 0.12, rank 2 (worse)
  - search_nash: best switch cramorant, regret 0.24, rank 3 (worse)
  - Their threat: icepunch (likely), 96% expected, 50% to KO
  - They actually chose: move closecombat (known only afterwards)

### 4. Turn 2: preventable_sweep
- Turn 4: flapple (100%) vs medicham (100%); chose **switch basculegionf**
  - Engine top 3: switch basculegionf -0.26, switch cramorant -0.28, move outrage -0.63
  - engine: best switch basculegionf, regret 0.00, rank 1 (best)
  - search_attack: best switch cramorant, regret 0.46, rank 2 (mistake)
  - search_worst: best move outrage, regret 0.12, rank 2 (worse)
  - search_nash: best switch cramorant, regret 0.24, rank 3 (worse)
  - Their threat: icepunch (likely), 96% expected, 50% to KO
  - They actually chose: move closecombat (known only afterwards)
- Turn 19: umbreon (67%) vs volcanion (100%); chose **switch basculegionf**
  - Engine top 3: switch basculegionf -0.22, move foulplay -0.48, move toxic -0.57
  - engine: best switch basculegionf, regret 0.00, rank 1 (best)
  - search_attack: best switch basculegionf, regret 0.00, rank 1 (best)
  - search_worst: best move foulplay, regret 0.62, rank 6 (mistake)
  - search_nash: best move foulplay, regret 0.62, rank 6 (mistake)
  - Their threat: steameruption (revealed), 31% expected, 0% to KO
  - They actually chose: switch pawmot (known only afterwards)

