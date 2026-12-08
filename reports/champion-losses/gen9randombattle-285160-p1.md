# heuristic_v3_tera: gen9randombattle-285160 (p1)

- Result: **lost** in 33 turns (normal); KOs dealt 4, suffered 6
- Decisions analysed: 37; failures found: 10
- Impact is estimated win probability lost; confidence falls with estimator disagreement and with what the player could not know. Estimates come from our engine, search and value network, so they share their blind spots (unseen moves, multi-turn plans).

| # | Turn | Category | What happened | Impact | Confidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 26 | incorrect_prediction (unexpected_switch) | chose move psyblade; they switch darkrai; best vs that was move closecombat (+1.49 HP bars) | 0.313 | 0.67 |
| 2 | 10 | incorrect_prediction (unexpected_switch) | chose move megahorn; they switch hawlucha; best vs that was move psyblade (+1.36 HP bars) | 0.286 | 0.64 |
| 3 | 23 | incorrect_prediction (unexpected_switch) | chose switch arboliva; they switch dedenne; best vs that was move psyblade (+0.83 HP bars) | 0.174 | 0.61 |
| 4 | 22 | incorrect_prediction (unexpected_switch) | chose move psyblade; they switch darkrai; best vs that was move closecombat (+0.82 HP bars) | 0.174 | 0.61 |
| 5 | 30 | incorrect_prediction (read_failed) | chose move protect; they move sludgewave; best vs that was switch volcanion (+0.44 HP bars) | 0.093 | 0.67 |
| 6 | 31 | incorrect_prediction (read_failed) | chose move protect; they move sludgewave; best vs that was switch volcanion (+0.44 HP bars) | 0.093 | 0.67 |
| 7 | 30 | endgame_mistake | 2 v 2: chose move protect, estimators prefer switch volcanion | 0.093 | 0.63 |
| 8 | 31 | endgame_mistake | 2 v 2: chose move protect, estimators prefer switch volcanion | 0.093 | 0.63 |
| 9 | 32 | incorrect_prediction (read_failed) | chose move hypervoice; they move sludgewave; best vs that was switch volcanion (+0.39 HP bars) | 0.082 | 0.67 |
| 10 | 32 | endgame_mistake | 2 v 2: chose move hypervoice, estimators prefer switch volcanion | 0.082 | 0.63 |

## Details

### 1. Turn 26: incorrect_prediction
- Turn 26: ironleaves (9%) vs glimmora (69%); chose **move psyblade**
  - Engine top 3: move psyblade +1.39, move closecombat +1.39, move leafblade +1.38
  - engine: best move psyblade, regret 0.00, rank 1 (best)
  - search_attack: best move psyblade, regret 0.00, rank 1 (best)
  - search_worst: best move closecombat, regret 0.86, rank 3 (mistake)
  - search_nash: best move closecombat, regret 0.14, rank 3 (worse)
  - Their threat: sludgewave (revealed), 34% expected, 100% to KO
  - They actually chose: switch darkrai (known only afterwards)

### 2. Turn 10: incorrect_prediction
- Turn 10: ironleaves (73%) vs ironleaves (47%); chose **move megahorn**
  - Engine top 3: move megahorn +0.48, move leafblade +0.48, move psyblade -0.01
  - engine: best move megahorn, regret 0.00, rank 1 (best)
  - search_attack: best move megahorn, regret 0.00, rank 1 (best)
  - search_worst: best move leafblade, regret 0.24, rank 3 (worse)
  - search_nash: best move leafblade, regret 0.07, rank 3 (near_best)
  - Their threat: leafblade (revealed), 28% expected, 0% to KO
  - They actually chose: switch hawlucha (known only afterwards)

### 3. Turn 23: incorrect_prediction
- Turn 23: ironleaves (44%) vs darkrai (100%); chose **switch arboliva**
  - Engine top 3: switch arboliva -0.33, move psyblade -0.45, switch volcanion -0.75
  - engine: best switch arboliva, regret 0.00, rank 1 (best)
  - search_attack: best switch arboliva, regret 0.00, rank 1 (best)
  - search_worst: best move psyblade, regret 0.09, rank 2 (near_best)
  - search_nash: best switch arboliva, regret 0.00, rank 1 (best)
  - Their threat: sludgebomb (revealed), 23% expected, 0% to KO
  - They actually chose: switch dedenne (known only afterwards)

### 4. Turn 22: incorrect_prediction
- Turn 22: ironleaves (44%) vs glimmora (69%); chose **move psyblade +tera**
  - Engine top 3: move psyblade +tera +1.39, move leafblade +1.34, move closecombat -0.05
  - engine: best move psyblade, regret 0.00, rank 1 (best)
  - search_attack: best move psyblade, regret 0.00, rank 1 (best)
  - search_worst: best move leafblade, regret 0.76, rank 2 (mistake)
  - search_nash: best move leafblade, regret 0.73, rank 3 (mistake)
  - Their threat: sludgewave (likely), 68% expected, 100% to KO
  - They actually chose: switch darkrai (known only afterwards)

### 5. Turn 30: incorrect_prediction
- Turn 30: arboliva (3%) vs glimmora (69%); chose **move protect**
  - Engine top 3: move protect -0.75, move leechseed -0.75, move substitute -0.75
  - engine: best move protect, regret 0.00, rank 1 (best)
  - search_attack: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_worst: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_nash: best switch volcanion, regret 0.44, rank 3 (mistake)
  - Their threat: sludgewave (revealed), 58% expected, 100% to KO
  - They actually chose: move sludgewave (known only afterwards)

### 6. Turn 31: incorrect_prediction
- Turn 31: arboliva (28%) vs glimmora (69%); chose **move protect**
  - Engine top 3: move protect -1.00, move leechseed -1.00, move substitute -1.00
  - engine: best move protect, regret 0.00, rank 1 (best)
  - search_attack: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_worst: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_nash: best switch volcanion, regret 0.44, rank 3 (mistake)
  - Their threat: sludgewave (revealed), 58% expected, 100% to KO
  - They actually chose: move sludgewave (known only afterwards)

### 7. Turn 30: endgame_mistake
- Turn 30: arboliva (3%) vs glimmora (69%); chose **move protect**
  - Engine top 3: move protect -0.75, move leechseed -0.75, move substitute -0.75
  - engine: best move protect, regret 0.00, rank 1 (best)
  - search_attack: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_worst: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_nash: best switch volcanion, regret 0.44, rank 3 (mistake)
  - Their threat: sludgewave (revealed), 58% expected, 100% to KO
  - They actually chose: move sludgewave (known only afterwards)

### 8. Turn 31: endgame_mistake
- Turn 31: arboliva (28%) vs glimmora (69%); chose **move protect**
  - Engine top 3: move protect -1.00, move leechseed -1.00, move substitute -1.00
  - engine: best move protect, regret 0.00, rank 1 (best)
  - search_attack: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_worst: best switch volcanion, regret 0.44, rank 2 (mistake)
  - search_nash: best switch volcanion, regret 0.44, rank 3 (mistake)
  - Their threat: sludgewave (revealed), 58% expected, 100% to KO
  - They actually chose: move sludgewave (known only afterwards)

