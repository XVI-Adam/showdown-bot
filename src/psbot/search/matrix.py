"""Solve a two-player zero-sum matrix game.

Both players choose at the same time, so there is no "best move" in the
ordinary sense: attacking is best if they stay in, worst if they switch to
something immune, and they face the same dilemma. Game theory's answer is a
mixed strategy: probabilities over actions such that the opponent cannot do
better by knowing them. Its value (the expected payoff when both play it) is
the most we can guarantee against any opponent.

We find it with regret matching+ (Tammelin, 2014): each player repeatedly
plays in proportion to how much it regrets not having played each action so
far, with negative regrets reset to zero. The *average* strategies converge
to an equilibrium. It needs only numpy, and on the small matrices of one
battle turn (at most about 10 x 6) a few thousand iterations take a few
milliseconds.

Rows are our actions, columns theirs, entries our payoff (they get minus it).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Solution:
    row: np.ndarray  # our mixed strategy, sums to 1
    col: np.ndarray  # theirs
    value: float  # our expected payoff when both play these strategies
    exploitability: float  # how far from an equilibrium (0 = exact), in payoff units


def solve(payoff: np.ndarray, iterations: int = 3000) -> Solution:
    """Approximate equilibrium of the zero-sum game with this payoff matrix."""
    m = np.asarray(payoff, dtype=float)
    if m.ndim != 2 or 0 in m.shape:
        raise ValueError(f"payoff must be a non-empty matrix, got shape {m.shape}")
    n_rows, n_cols = m.shape
    regret_r, regret_c = np.zeros(n_rows), np.zeros(n_cols)
    sum_r, sum_c = np.zeros(n_rows), np.zeros(n_cols)
    for t in range(1, iterations + 1):
        x = _normalise(regret_r)
        y = _normalise(regret_c)
        row_values = m @ y  # payoff of each of our actions against their current mix
        col_values = x @ m  # our payoff against each of theirs (they want it low)
        regret_r = np.maximum(regret_r + row_values - x @ row_values, 0.0)
        regret_c = np.maximum(regret_c + (x @ m @ y) - col_values, 0.0)
        sum_r += t * x  # linear averaging: later, better iterates count more
        sum_c += t * y
    x, y = sum_r / sum_r.sum(), sum_c / sum_c.sum()
    exploitability = float(np.max(m @ y) - np.min(x @ m))
    return Solution(x, y, float(x @ m @ y), exploitability)


def _normalise(regrets: np.ndarray) -> np.ndarray:
    total = regrets.sum()
    if total <= 0:
        return np.full(len(regrets), 1.0 / len(regrets))
    return regrets / total
