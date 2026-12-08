# Benchmark: search_tera vs champion heuristic_v3_tera

Paired battles on held-out teams (seed 20261208); intervals are 95%.

## Win rate by opponent type

| Opponent | Type | Pairs | Candidate | Champion | Difference (paired) |
| --- | --- | --- | --- | --- | --- |
| heuristic | frozen baseline engine | 2000 | 57.2% (55.8% to 58.5%) | 53.7% (52.3% to 55.1%) | +3.5% (+1.6% to +5.3%), n=2000 |
| setup_sweeper | sets up and sweeps when it can | 2000 | 56.5% (55.1% to 57.8%) | 53.9% (52.5% to 55.3%) | +2.5% (+0.7% to +4.4%), n=2000 |
| switch_predictor | predicts and punishes switches | 2000 | 54.5% (53.2% to 55.9%) | 50.9% (49.5% to 52.2%) | +3.6% (+1.8% to +5.5%), n=2000 |
| max_base_power | weak: always the strongest-looking move | 2000 | 97.3% (96.8% to 97.8%) | 97.0% (96.5% to 97.6%) | +0.2% (-0.4% to +0.9%), n=2000 |

## Head to head

search_tera vs heuristic_v3_tera: 54.8% over 2000 pairs (95% CI 53.5% to 56.1%; worth 5,299 independent battles).

## By battle stage, sweeps, switching and missed KOs

Candidate and champion against the same opponent on the same teams. Rates are per battle (swept), per battle facing a setup sweeper, per voluntary switch, per sure-KO chance and per move. `better`/`worse` only when the interval excludes zero (independent-sample intervals, so conservative).

### Against heuristic

| Metric | Candidate | Champion | Difference | |
| --- | --- | --- | --- | --- |
| net KOs, turns 1-10 | +0.29 (+0.25 to +0.33) | +0.02 (-0.02 to +0.06) | +0.27 (+0.22 to +0.33) | better |
| net KOs, turns 11-20 | +0.26 (+0.20 to +0.31) | +0.17 (+0.12 to +0.23) | +0.08 (+0.00 to +0.16) | better |
| net KOs, turns 21+ | +0.07 (+0.02 to +0.12) | +0.07 (+0.03 to +0.12) | -0.00 (-0.07 to +0.07) | - |
| swept (3+ KOs by one foe) | 29.4% (28.0% to 30.9%) | 27.8% (26.4% to 29.2%) | 1.7% (-0.3% to 3.6%) | - |
| win rate vs a setup sweeper | 25.5% (15.3% to 39.5%) | 36.8% (26.3% to 48.6%) | -11.2% (-26.9% to 6.2%) | - |
| switch-in fainted before acting | 8.0% (7.6% to 8.3%) | 7.2% (6.8% to 7.5%) | 0.8% (0.3% to 1.3%) | worse |
| switch-in lost half HP on entry | 11.8% (11.4% to 12.3%) | 13.8% (13.3% to 14.3%) | -2.0% (-2.6% to -1.3%) | better |
| sure KOs missed | 0.2% (0.2% to 0.3%) | 0.2% (0.1% to 0.3%) | 0.0% (-0.1% to 0.1%) | - |
| moves into an immunity | 2.2% (2.1% to 2.3%) | 2.4% (2.3% to 2.5%) | -0.2% (-0.3% to -0.0%) | better |

### Against setup_sweeper

| Metric | Candidate | Champion | Difference | |
| --- | --- | --- | --- | --- |
| net KOs, turns 1-10 | +0.37 (+0.32 to +0.42) | +0.18 (+0.14 to +0.23) | +0.18 (+0.12 to +0.25) | better |
| net KOs, turns 11-20 | +0.11 (+0.05 to +0.17) | -0.01 (-0.07 to +0.05) | +0.12 (+0.03 to +0.20) | better |
| net KOs, turns 21+ | +0.06 (+0.02 to +0.11) | +0.05 (+0.00 to +0.09) | +0.02 (-0.05 to +0.08) | - |
| swept (3+ KOs by one foe) | 32.3% (30.8% to 33.7%) | 31.9% (30.4% to 33.3%) | 0.4% (-1.6% to 2.5%) | - |
| win rate vs a setup sweeper | 43.8% (41.7% to 45.8%) | 42.2% (40.2% to 44.3%) | 1.5% (-1.4% to 4.4%) | - |
| switch-in fainted before acting | 8.3% (7.9% to 8.8%) | 7.6% (7.2% to 8.0%) | 0.8% (0.2% to 1.3%) | worse |
| switch-in lost half HP on entry | 10.5% (10.0% to 10.9%) | 12.3% (11.8% to 12.8%) | -1.8% (-2.5% to -1.2%) | better |
| sure KOs missed | 0.2% (0.1% to 0.2%) | 0.2% (0.1% to 0.3%) | -0.0% (-0.2% to 0.1%) | - |
| moves into an immunity | 1.9% (1.8% to 2.0%) | 2.0% (1.9% to 2.1%) | -0.1% (-0.3% to 0.0%) | - |

### Against switch_predictor

| Metric | Candidate | Champion | Difference | |
| --- | --- | --- | --- | --- |
| net KOs, turns 1-10 | +0.10 (+0.06 to +0.14) | -0.18 (-0.22 to -0.14) | +0.28 (+0.22 to +0.33) | better |
| net KOs, turns 11-20 | +0.19 (+0.14 to +0.25) | +0.01 (-0.04 to +0.07) | +0.18 (+0.10 to +0.26) | better |
| net KOs, turns 21+ | +0.01 (-0.05 to +0.07) | +0.07 (+0.02 to +0.13) | -0.06 (-0.15 to +0.02) | - |
| swept (3+ KOs by one foe) | 30.6% (29.2% to 32.1%) | 28.3% (27.0% to 29.8%) | 2.3% (0.3% to 4.3%) | worse |
| win rate vs a setup sweeper | 32.8% (22.6% to 45.0%) | 37.5% (26.7% to 49.7%) | -4.7% (-20.7% to 11.6%) | - |
| switch-in fainted before acting | 7.5% (7.2% to 7.9%) | 6.5% (6.2% to 6.8%) | 1.0% (0.6% to 1.5%) | worse |
| switch-in lost half HP on entry | 11.2% (10.8% to 11.6%) | 13.3% (12.9% to 13.8%) | -2.1% (-2.7% to -1.5%) | better |
| sure KOs missed | 0.2% (0.1% to 0.3%) | 0.2% (0.1% to 0.3%) | -0.0% (-0.1% to 0.1%) | - |
| moves into an immunity | 5.3% (5.1% to 5.4%) | 5.8% (5.7% to 6.0%) | -0.6% (-0.8% to -0.3%) | better |

### Against max_base_power

| Metric | Candidate | Champion | Difference | |
| --- | --- | --- | --- | --- |
| net KOs, turns 1-10 | +2.53 (+2.49 to +2.58) | +2.36 (+2.32 to +2.40) | +0.18 (+0.12 to +0.23) | better |
| net KOs, turns 11-20 | +1.30 (+1.26 to +1.33) | +1.25 (+1.22 to +1.29) | +0.05 (-0.00 to +0.10) | - |
| net KOs, turns 21+ | +0.09 (+0.08 to +0.10) | +0.08 (+0.07 to +0.10) | +0.01 (-0.01 to +0.03) | - |
| swept (3+ KOs by one foe) | 3.2% (2.7% to 3.8%) | 2.9% (2.4% to 3.4%) | 0.3% (-0.4% to 1.1%) | - |
| win rate vs a setup sweeper | - | - | - | - |
| switch-in fainted before acting | 6.1% (5.7% to 6.6%) | 5.8% (5.4% to 6.3%) | 0.3% (-0.4% to 0.9%) | - |
| switch-in lost half HP on entry | 16.0% (15.3% to 16.7%) | 16.5% (15.8% to 17.3%) | -0.5% (-1.5% to 0.5%) | - |
| sure KOs missed | 0.2% (0.1% to 0.3%) | 0.3% (0.2% to 0.4%) | -0.0% (-0.2% to 0.1%) | - |
| moves into an immunity | 0.4% (0.4% to 0.5%) | 0.4% (0.3% to 0.5%) | 0.0% (-0.0% to 0.1%) | - |

## Opponent-prediction accuracy (held-out replays)

| Predictor | Rows | Move vs switch | Exact move (when a move) | Switch recall |
| --- | --- | --- | --- | --- |
| engine | 1782 | 73.6% (71.5% to 75.6%) | 41.2% (38.7% to 43.7%) | 53.7% (48.4% to 59.0%) |
| always_attack | 1782 | 81.2% (79.3% to 82.9%) | 31.3% (29.0% to 33.7%) | 0.0% (0.0% to 1.1%) |

## Promotion

**PROMOTE.**

- head to head 54.8%, 95% CI 53.5% to 56.1%
