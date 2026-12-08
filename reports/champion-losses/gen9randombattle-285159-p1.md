# heuristic_v3_tera: gen9randombattle-285159 (p1)

- Result: **lost** in 22 turns (normal); KOs dealt 3, suffered 6
- Decisions analysed: 26; failures found: 6
- Impact is estimated win probability lost; confidence falls with estimator disagreement and with what the player could not know. Estimates come from our engine, search and value network, so they share their blind spots (unseen moves, multi-turn plans).

| # | Turn | Category | What happened | Impact | Confidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 11 | incorrect_prediction (unexpected_switch) | chose move earthquake; they switch zapdosgalar; best vs that was move icehammer (+1.02 HP bars) | 0.215 | 0.64 |
| 2 | 9 | preventable_sweep | Ceruledge took 3 KOs; 3 avoidable decision(s) during its run | 0.122 | 0.88 |
| 3 | 17 | incorrect_prediction (unexpected_switch) | chose move earthquake; they switch zapdosgalar; best vs that was move icehammer (+0.70 HP bars) | 0.147 | 0.70 |
| 4 | 18 | incorrect_prediction (read_failed) | chose move earthquake; they move closecombat; best vs that was switch mesprit (+0.58 HP bars) | 0.122 | 0.58 |
| 5 | 2 | bad_switch (outcome) | switched to ampharos: lost 57% coming in | 0.120 | 0.31 |
| 6 | 12 | incorrect_immunity | move earthquake into a visible immunity | 0.000 | 0.65 |

## Details

### 1. Turn 11: incorrect_prediction
- Turn 11: crabominable (100%) vs ceruledge (100%); chose **move earthquake**
  - Engine top 3: move earthquake +0.74, move icehammer -0.77, move gunkshot -1.01
  - engine: best move earthquake, regret 0.00, rank 1 (best)
  - search_attack: best move earthquake, regret 0.00, rank 1 (best)
  - search_worst: best move earthquake, regret 0.00, rank 1 (best)
  - search_nash: best move earthquake, regret 0.00, rank 1 (best)
  - Their threat: bitterblade (revealed), 66% expected, 0% to KO
  - They actually chose: switch zapdosgalar (known only afterwards)

### 2. Turn 9: preventable_sweep
- Turn 11: crabominable (100%) vs ceruledge (100%); chose **move earthquake**
  - Engine top 3: move earthquake +0.74, move icehammer -0.77, move gunkshot -1.01
  - engine: best move earthquake, regret 0.00, rank 1 (best)
  - search_attack: best move earthquake, regret 0.00, rank 1 (best)
  - search_worst: best move earthquake, regret 0.00, rank 1 (best)
  - search_nash: best move earthquake, regret 0.00, rank 1 (best)
  - Their threat: bitterblade (revealed), 66% expected, 0% to KO
  - They actually chose: switch zapdosgalar (known only afterwards)
- Turn 17: crabominable (46%) vs ceruledge (100%); chose **move earthquake**
  - Engine top 3: move earthquake +1.04, move icehammer +0.06, move gunkshot -0.18
  - engine: best move earthquake, regret 0.00, rank 1 (best)
  - search_attack: best move earthquake, regret 0.00, rank 1 (best)
  - search_worst: best move earthquake, regret 0.00, rank 1 (best)
  - search_nash: best move earthquake, regret 0.00, rank 1 (best)
  - Their threat: poltergeist (revealed), 36% expected, 0% to KO
  - They actually chose: switch zapdosgalar (known only afterwards)
- Turn 18: crabominable (46%) vs zapdosgalar (81%); chose **move earthquake**
  - Engine top 3: move earthquake -0.93, switch mesprit -1.15, switch lurantis -3.15
  - engine: best move earthquake, regret 0.00, rank 1 (best)
  - search_attack: best switch mesprit, regret 0.58, rank 2 (mistake)
  - search_worst: best switch mesprit, regret 0.36, rank 2 (mistake)
  - search_nash: best switch mesprit, regret 0.03, rank 2 (near_best)
  - Their threat: closecombat (revealed), 54% expected, 100% to KO
  - They actually chose: move closecombat (known only afterwards)

### 3. Turn 17: incorrect_prediction
- Turn 17: crabominable (46%) vs ceruledge (100%); chose **move earthquake**
  - Engine top 3: move earthquake +1.04, move icehammer +0.06, move gunkshot -0.18
  - engine: best move earthquake, regret 0.00, rank 1 (best)
  - search_attack: best move earthquake, regret 0.00, rank 1 (best)
  - search_worst: best move earthquake, regret 0.00, rank 1 (best)
  - search_nash: best move earthquake, regret 0.00, rank 1 (best)
  - Their threat: poltergeist (revealed), 36% expected, 0% to KO
  - They actually chose: switch zapdosgalar (known only afterwards)

### 4. Turn 18: incorrect_prediction
- Turn 18: crabominable (46%) vs zapdosgalar (81%); chose **move earthquake**
  - Engine top 3: move earthquake -0.93, switch mesprit -1.15, switch lurantis -3.15
  - engine: best move earthquake, regret 0.00, rank 1 (best)
  - search_attack: best switch mesprit, regret 0.58, rank 2 (mistake)
  - search_worst: best switch mesprit, regret 0.36, rank 2 (mistake)
  - search_nash: best switch mesprit, regret 0.03, rank 2 (near_best)
  - Their threat: closecombat (revealed), 54% expected, 100% to KO
  - They actually chose: move closecombat (known only afterwards)

### 5. Turn 2: bad_switch
- Turn 2: lurantis (100%) vs zapdosgalar (100%); chose **switch ampharos**
  - Engine top 3: switch ampharos -0.00, switch houndstone -0.26, switch chimecho -0.70
  - engine: best switch ampharos, regret 0.00, rank 1 (best)
  - search_attack: best switch ampharos, regret 0.00, rank 1 (best)
  - search_worst: best switch ampharos, regret 0.00, rank 1 (best)
  - search_nash: best switch ampharos, regret 0.00, rank 1 (best)
  - Their threat: bravebird (likely), 94% expected, 14% to KO
  - They actually chose: move closecombat (known only afterwards)

### 6. Turn 12: incorrect_immunity
- Turn 12: crabominable (100%) vs zapdosgalar (91%); chose **move earthquake +tera**
  - Engine top 3: move earthquake +tera -2.00, switch houndstone -2.96, switch mesprit -3.40
  - engine: best move earthquake, regret 0.00, rank 1 (best)
  - search_attack: best move earthquake, regret 0.00, rank 1 (best)
  - search_worst: best move earthquake, regret 0.00, rank 1 (best)
  - search_nash: best move earthquake, regret 0.00, rank 1 (best)
  - Their threat: closecombat (revealed), 109% expected, 98% to KO
  - They actually chose: move closecombat (known only afterwards)

