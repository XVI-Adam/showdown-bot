# heuristic_v3_tera

120 sides (69 lost), 3664 analysed decisions.

Impact is estimated win probability lost (value network, or estimator regret divided by its exchange scale); confidence falls with estimator disagreement and hidden information. Every estimate comes from our own engine, search and value network, so it shares their blind spots. Compare the losing and winning tables: a category as frequent in wins as in losses is more likely a habit of the models than a cause of defeat. preventable_sweep is defined by the sweep that followed, which itself predicts losing, so its win-rate effect overstates its validity. Definitions: psbot/replays/failures.py.

## All sides, ranked by priority (count x mean impact x mean confidence)

| Category | Count | Per 100 decisions | Per battle | Mean impact (win prob.) | Mean confidence | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| incorrect_prediction (read_failed 69, unexpected_switch 30) | 99 | 2.70 | 0.825 | 0.133 | 0.57 | 7.561 |
| bad_switch (outcome 63, estimate 5) | 68 | 1.86 | 0.567 | 0.139 | 0.38 | 3.621 |
| preventable_sweep | 15 | 0.41 | 0.125 | 0.060 | 0.52 | 0.463 |
| endgame_mistake | 5 | 0.14 | 0.042 | 0.094 | 0.61 | 0.285 |
| incorrect_immunity | 20 | 0.55 | 0.167 | 0.008 | 0.79 | 0.131 |
| wasted_turn | 32 | 0.87 | 0.267 | 0.004 | 0.68 | 0.076 |
| poor_setup | 25 | 0.68 | 0.208 | 0.003 | 0.66 | 0.046 |
| missed_ko | 0 | 0.00 | 0.000 | 0.000 | 0.00 | 0.000 |

## Do these failures cost wins?

Win rate after decisions with the failure minus after decisions with none, among decisions that started from the same value-network win probability (ten bins); 95% bootstrap interval over battles. Validated means the whole interval is below zero. A category that is not validated may still matter; these battles just cannot show it.

| Category | Decisions | Win-rate effect at equal footing | 95% interval | Validated |
| --- | --- | --- | --- | --- |
| preventable_sweep | 22 | -0.212 | -0.392 to -0.070 | yes |
| bad_switch | 68 | -0.127 | -0.235 to -0.004 | yes |
| endgame_mistake | 5 | -0.069 | -0.182 to -0.005 | yes |
| incorrect_prediction | 99 | -0.007 | -0.116 to +0.067 | no |
| wasted_turn | 32 | +0.058 | -0.332 to +0.199 | no |
| incorrect_immunity | 20 | +0.218 | -0.287 to +0.350 | no |
| poor_setup | 25 | +0.218 | -0.180 to +0.491 | no |

## Losing sides

| Category | Count | Per 100 decisions | Per battle | Mean impact (win prob.) | Mean confidence | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| incorrect_prediction (read_failed 31, unexpected_switch 21) | 52 | 2.70 | 0.754 | 0.145 | 0.57 | 4.300 |
| bad_switch (outcome 39, estimate 4) | 43 | 2.23 | 0.623 | 0.144 | 0.39 | 2.379 |
| preventable_sweep | 13 | 0.68 | 0.188 | 0.063 | 0.54 | 0.441 |
| endgame_mistake | 5 | 0.26 | 0.072 | 0.094 | 0.61 | 0.285 |
| incorrect_immunity | 3 | 0.16 | 0.043 | 0.049 | 0.58 | 0.085 |
| wasted_turn | 11 | 0.57 | 0.159 | 0.006 | 0.62 | 0.039 |
| missed_ko | 0 | 0.00 | 0.000 | 0.000 | 0.00 | 0.000 |
| poor_setup | 1 | 0.05 | 0.014 | 0.000 | 0.59 | 0.000 |

## Winning sides

| Category | Count | Per 100 decisions | Per battle | Mean impact (win prob.) | Mean confidence | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| incorrect_prediction (read_failed 38, unexpected_switch 9) | 47 | 2.70 | 0.922 | 0.119 | 0.58 | 3.254 |
| bad_switch (outcome 24, estimate 1) | 25 | 1.44 | 0.490 | 0.132 | 0.38 | 1.243 |
| poor_setup | 24 | 1.38 | 0.471 | 0.003 | 0.66 | 0.047 |
| wasted_turn | 21 | 1.21 | 0.412 | 0.002 | 0.72 | 0.035 |
| preventable_sweep | 2 | 0.11 | 0.039 | 0.039 | 0.37 | 0.029 |
| incorrect_immunity | 17 | 0.98 | 0.333 | 0.001 | 0.83 | 0.014 |
| missed_ko | 0 | 0.00 | 0.000 | 0.000 | 0.00 | 0.000 |
| endgame_mistake | 0 | 0.00 | 0.000 | 0.000 | 0.00 | 0.000 |
