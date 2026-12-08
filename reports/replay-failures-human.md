# Human replays (pilot, 248 battles)

496 sides (248 lost), 15051 analysed decisions.

Impact is estimated win probability lost (value network, or estimator regret divided by its exchange scale); confidence falls with estimator disagreement and hidden information. Every estimate comes from our own engine, search and value network, so it shares their blind spots. Compare the losing and winning tables: a category as frequent in wins as in losses is more likely a habit of the models than a cause of defeat. Definitions: psbot/replays/failures.py.

## All sides, ranked by priority (count x mean impact x mean confidence)

| Category | Count | Per 100 decisions | Per battle | Mean impact (win prob.) | Mean confidence | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| incorrect_prediction (read_failed 4201, unexpected_switch 84) | 4285 | 28.47 | 8.639 | 0.281 | 0.57 | 688.937 |
| bad_switch (estimate 1179, outcome 85) | 1264 | 8.40 | 2.548 | 0.427 | 0.68 | 366.308 |
| poor_setup | 645 | 4.29 | 1.300 | 0.248 | 0.73 | 116.163 |
| endgame_mistake | 293 | 1.95 | 0.591 | 0.406 | 0.84 | 100.124 |
| preventable_sweep | 138 | 0.92 | 0.278 | 0.671 | 0.82 | 75.864 |
| missed_ko (they_switched 142) | 405 | 2.69 | 0.817 | 0.247 | 0.66 | 66.433 |
| wasted_turn | 186 | 1.24 | 0.375 | 0.093 | 0.74 | 12.759 |
| incorrect_immunity | 61 | 0.41 | 0.123 | 0.033 | 0.84 | 1.663 |

## Do these failures cost wins?

Win rate after decisions with the failure minus after decisions with none, among decisions that started from the same value-network win probability (ten bins); 95% bootstrap interval over battles. Validated means the whole interval is below zero. A category that is not validated may still matter; these battles just cannot show it.

| Category | Decisions | Win-rate effect at equal footing | 95% interval | Validated |
| --- | --- | --- | --- | --- |
| preventable_sweep | 784 | -0.311 | -0.387 to -0.235 | yes |
| wasted_turn | 182 | -0.112 | -0.182 to -0.015 | yes |
| incorrect_immunity | 61 | -0.082 | -0.270 to +0.375 | no |
| bad_switch | 1264 | -0.027 | -0.056 to +0.000 | no |
| missed_ko | 405 | -0.004 | -0.074 to +0.055 | no |
| incorrect_prediction | 4285 | +0.006 | -0.017 to +0.027 | no |
| endgame_mistake | 267 | +0.026 | -0.069 to +0.111 | no |
| poor_setup | 645 | +0.059 | +0.010 to +0.102 | no |

## Losing sides

| Category | Count | Per 100 decisions | Per battle | Mean impact (win prob.) | Mean confidence | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| incorrect_prediction (read_failed 2074, unexpected_switch 45) | 2119 | 27.91 | 8.544 | 0.282 | 0.57 | 341.185 |
| bad_switch (estimate 589, outcome 49) | 638 | 8.40 | 2.573 | 0.408 | 0.67 | 174.733 |
| preventable_sweep | 115 | 1.51 | 0.464 | 0.650 | 0.82 | 61.321 |
| poor_setup | 310 | 4.08 | 1.250 | 0.258 | 0.72 | 57.383 |
| endgame_mistake | 137 | 1.80 | 0.552 | 0.460 | 0.85 | 53.346 |
| missed_ko (they_switched 68) | 182 | 2.40 | 0.734 | 0.264 | 0.67 | 32.079 |
| wasted_turn | 123 | 1.62 | 0.496 | 0.066 | 0.76 | 6.171 |
| incorrect_immunity | 39 | 0.51 | 0.157 | 0.029 | 0.84 | 0.942 |

## Winning sides

| Category | Count | Per 100 decisions | Per battle | Mean impact (win prob.) | Mean confidence | Priority |
| --- | --- | --- | --- | --- | --- | --- |
| incorrect_prediction (read_failed 2127, unexpected_switch 39) | 2166 | 29.03 | 8.734 | 0.280 | 0.57 | 347.742 |
| bad_switch (estimate 590, outcome 36) | 626 | 8.39 | 2.524 | 0.446 | 0.69 | 191.766 |
| poor_setup | 335 | 4.49 | 1.351 | 0.238 | 0.74 | 58.715 |
| endgame_mistake | 156 | 2.09 | 0.629 | 0.359 | 0.84 | 46.855 |
| missed_ko (they_switched 74) | 223 | 2.99 | 0.899 | 0.233 | 0.66 | 34.371 |
| preventable_sweep | 23 | 0.31 | 0.093 | 0.776 | 0.81 | 14.526 |
| wasted_turn | 63 | 0.84 | 0.254 | 0.144 | 0.71 | 6.424 |
| incorrect_immunity | 22 | 0.29 | 0.089 | 0.039 | 0.84 | 0.722 |
