# heuristic_v3_tera: gen9randombattle-285116 (p1)

- Result: **lost** in 18 turns (normal); KOs dealt 1, suffered 6
- Decisions analysed: 22; failures found: 4
- Impact is estimated win probability lost; confidence falls with estimator disagreement and with what the player could not know. Estimates come from our engine, search and value network, so they share their blind spots (unseen moves, multi-turn plans).

| # | Turn | Category | What happened | Impact | Confidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 10 | incorrect_prediction (read_failed) | chose switch miraidon; they move aeroblast; best vs that was move heavyslam (+0.85 HP bars) | 0.179 | 0.61 |
| 2 | 10 | bad_switch (estimate) | switched to miraidon: lost 52% coming in | 0.179 | 0.57 |
| 3 | 16 | incorrect_prediction (read_failed) | chose move psychicnoise; they move bulletseed; best vs that was switch heatran (+0.65 HP bars) | 0.136 | 0.58 |
| 4 | 13 | preventable_sweep | Torterra took 4 KOs; 1 avoidable decision(s) during its run | 0.136 | 0.54 |

## Details

### 1. Turn 10: incorrect_prediction
- Turn 10: heatran (60%) vs lugia (84%); chose **switch miraidon**
  - Engine top 3: switch miraidon -0.93, move heavyslam -1.10, move lavaplume -1.11
  - engine: best switch miraidon, regret 0.00, rank 1 (best)
  - search_attack: best move heavyslam, regret 0.85, rank 7 (mistake)
  - search_worst: best move heavyslam, regret 0.85, rank 7 (mistake)
  - search_nash: best move heavyslam, regret 0.85, rank 7 (mistake)
  - Their threat: earthpower (likely), 111% expected, 50% to KO
  - They actually chose: move aeroblast (known only afterwards)

### 2. Turn 10: bad_switch
- Turn 10: heatran (60%) vs lugia (84%); chose **switch miraidon**
  - Engine top 3: switch miraidon -0.93, move heavyslam -1.10, move lavaplume -1.11
  - engine: best switch miraidon, regret 0.00, rank 1 (best)
  - search_attack: best move heavyslam, regret 0.85, rank 7 (mistake)
  - search_worst: best move heavyslam, regret 0.85, rank 7 (mistake)
  - search_nash: best move heavyslam, regret 0.85, rank 7 (mistake)
  - Their threat: earthpower (likely), 111% expected, 50% to KO
  - They actually chose: move aeroblast (known only afterwards)

### 3. Turn 16: incorrect_prediction
- Turn 16: meowstic (100%) vs torterra (30%); chose **move psychicnoise**
  - Engine top 3: move psychicnoise -1.00, move lightscreen -2.00, move reflect -2.00
  - engine: best move psychicnoise, regret 0.00, rank 1 (best)
  - search_attack: best switch heatran, regret 0.65, rank 3 (mistake)
  - search_worst: best switch heatran, regret 0.65, rank 3 (mistake)
  - search_nash: best switch heatran, regret 0.65, rank 3 (mistake)
  - Their threat: bulletseed (likely), 151% expected, 100% to KO
  - They actually chose: move bulletseed (known only afterwards)

### 4. Turn 13: preventable_sweep
- Turn 16: meowstic (100%) vs torterra (30%); chose **move psychicnoise**
  - Engine top 3: move psychicnoise -1.00, move lightscreen -2.00, move reflect -2.00
  - engine: best move psychicnoise, regret 0.00, rank 1 (best)
  - search_attack: best switch heatran, regret 0.65, rank 3 (mistake)
  - search_worst: best switch heatran, regret 0.65, rank 3 (mistake)
  - search_nash: best switch heatran, regret 0.65, rank 3 (mistake)
  - Their threat: bulletseed (likely), 151% expected, 100% to KO
  - They actually chose: move bulletseed (known only afterwards)

