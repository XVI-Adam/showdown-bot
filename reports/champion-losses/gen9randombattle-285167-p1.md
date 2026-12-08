# heuristic_v3_tera: gen9randombattle-285167 (p1)

- Result: **lost** in 32 turns (normal); KOs dealt 5, suffered 6
- Decisions analysed: 36; failures found: 5
- Impact is estimated win probability lost; confidence falls with estimator disagreement and with what the player could not know. Estimates come from our engine, search and value network, so they share their blind spots (unseen moves, multi-turn plans).

| # | Turn | Category | What happened | Impact | Confidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 7 | incorrect_prediction (unexpected_switch) | chose switch pawmot; they switch charizard; best vs that was move rockblast (+1.51 HP bars) | 0.319 | 0.51 |
| 2 | 30 | incorrect_prediction (read_failed) | chose move dragondarts; they move flamethrower; best vs that was switch torterra (+0.94 HP bars) | 0.199 | 0.54 |
| 3 | 8 | incorrect_prediction (unexpected_switch) | chose move doubleshock; they switch whiscash; best vs that was move closecombat (+0.70 HP bars) | 0.147 | 0.51 |
| 4 | 6 | bad_switch (outcome) | switched to torterra: lost 68% coming in | 0.144 | 0.34 |
| 5 | 15 | bad_switch (outcome) | switched to pawmot: lost 54% coming in | 0.113 | 0.38 |

## Details

### 1. Turn 7: incorrect_prediction
- Turn 7: torterra (32%) vs tinkaton (100%); chose **switch pawmot**
  - Engine top 3: switch pawmot -0.56, move headlongrush -0.60, move bulletseed -0.63
  - engine: best switch pawmot, regret 0.00, rank 1 (best)
  - search_attack: best switch pawmot, regret 0.00, rank 1 (best)
  - search_worst: best move bulletseed, regret 0.53, rank 5 (mistake)
  - search_nash: best move bulletseed, regret 0.00, rank 2 (near_best)
  - Their threat: gigatonhammer (revealed), 60% expected, 100% to KO
  - They actually chose: switch charizard (known only afterwards)

### 2. Turn 30: incorrect_prediction
- Turn 30: dragapult (7%) vs coalossal (100%); chose **move dragondarts**
  - Engine top 3: move dragondarts +0.18, move hex +0.11, move uturn +0.00
  - engine: best move dragondarts, regret 0.00, rank 1 (best)
  - search_attack: best switch torterra, regret 0.94, rank 2 (mistake)
  - search_worst: best move dragondarts, regret 0.00, rank 1 (best)
  - search_nash: best move dragondarts, regret 0.00, rank 1 (best)
  - Their threat: stoneedge (likely), 38% expected, 80% to KO
  - They actually chose: move flamethrower (known only afterwards)

### 3. Turn 8: incorrect_prediction
- Turn 8: pawmot (94%) vs charizard (94%); chose **move doubleshock**
  - Engine top 3: move doubleshock +0.67, switch miniororange -0.33, move knockoff -0.55
  - engine: best move doubleshock, regret 0.00, rank 1 (best)
  - search_attack: best move doubleshock, regret 0.00, rank 1 (best)
  - search_worst: best move doubleshock, regret 0.00, rank 1 (best)
  - search_nash: best move closecombat, regret 0.00, rank 2 (near_best)
  - Their threat: earthquake (likely), 67% expected, 0% to KO
  - They actually chose: switch whiscash (known only afterwards)

### 4. Turn 6: bad_switch
- Turn 6: screamtail (100%) vs tinkaton (96%); chose **switch torterra**
  - Engine top 3: switch torterra -0.19, switch pawmot -0.59, switch dachsbun -0.93
  - engine: best switch torterra, regret 0.00, rank 1 (best)
  - search_attack: best switch torterra, regret 0.00, rank 1 (best)
  - search_worst: best switch torterra, regret 0.00, rank 1 (best)
  - search_nash: best switch dachsbun, regret 0.00, rank 2 (near_best)
  - Their threat: gigatonhammer (likely), 74% expected, 0% to KO
  - They actually chose: move gigatonhammer +tera (known only afterwards)

### 5. Turn 15: bad_switch
- Turn 15: miniororange (52%) vs tinkaton (98%); chose **switch pawmot**
  - Engine top 3: switch pawmot -0.08, move shellsmash -1.04, move powergem -1.04
  - engine: best switch pawmot, regret 0.00, rank 1 (best)
  - search_attack: best switch pawmot, regret 0.00, rank 1 (best)
  - search_worst: best switch pawmot, regret 0.00, rank 1 (best)
  - search_nash: best switch pawmot, regret 0.00, rank 1 (best)
  - Their threat: gigatonhammer (revealed), 152% expected, 100% to KO
  - They actually chose: move gigatonhammer (known only afterwards)

