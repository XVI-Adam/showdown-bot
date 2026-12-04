"""Train the value network and compare its calibration with the heuristics'.

**Data.** Positions recorded by ``scripts/evaluate_paired.py --record-states``
(both players, every decision), each labelled with whether that player won.

**Split by team pair, not by position.** Positions from one battle are
strongly correlated, and the two battles of a pair share their teams, so a
random split of positions would leak. Every run directory's pairs are split
by pair number: ``pair % 5 == 0`` is the test set, ``== 1`` validation (early
stopping, the baselines' fits being made on train), the rest training.

**What it is compared with.** The heuristics give action scores, not win
probabilities, so they are turned into predictions the fairest way available:
a logistic regression fitted on the training positions.

* ``material``: HP-total difference and Pokémon-count difference.
* ``heuristic``: those plus the Phase C search's value of its best action
  (the Phase B engine's best score where the search does not run).

The network has to beat the better of the two on held-out pairs, by Brier
score (mean squared error of the predicted probability).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from psbot.value.features import FEATURE_NAMES
from psbot.value.net import ValueNet

TEST_MOD, VAL_MOD, N_FOLDS = 0, 1, 5


@dataclass
class Dataset:
    position: npt.NDArray[np.float32]
    hybrid: npt.NDArray[np.float32]
    heuristic: npt.NDArray[np.float32]  # search value, else the engine's best score
    won: npt.NDArray[np.float32]
    group: npt.NDArray[np.int64]  # one id per (run, team pair): the unit of resampling
    split: npt.NDArray[np.int8]  # 0 train, 1 validation, 2 test
    run: npt.NDArray[np.str_]

    def take(self, mask: npt.NDArray[np.bool_]) -> "Dataset":
        return Dataset(*(getattr(self, f)[mask] for f in self.__dataclass_fields__))


def load(run_dirs: list[Path]) -> Dataset:
    parts: dict[str, list[np.ndarray]] = {k: [] for k in Dataset.__dataclass_fields__}
    group_base = 0
    for run_dir in run_dirs:
        pair_of: dict[str, int] = {}
        for path in sorted(run_dir.glob("pairs-*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                for battle_id in row["battles"]:
                    pair_of[battle_id] = row["pair"]
        for path in sorted((run_dir / "states").glob("*.npz")):
            with np.load(path) as f:
                pairs = np.array([pair_of.get(str(b), -1) for b in f["battle_id"]])
                keep = pairs >= 0  # battles that did not verify as a pair are dropped
                heuristic = np.where(np.isfinite(f["search_value"]), f["search_value"], f["engine_best"])
                parts["position"].append(f["position"][keep])
                parts["hybrid"].append(f["hybrid"][keep])
                parts["heuristic"].append(np.nan_to_num(heuristic[keep]).astype(np.float32))
                parts["won"].append(f["won"][keep].astype(np.float32))
                parts["group"].append(group_base + pairs[keep])
                fold = pairs[keep] % N_FOLDS
                parts["split"].append(np.where(fold == TEST_MOD, 2, np.where(fold == VAL_MOD, 1, 0)).astype(np.int8))
                parts["run"].append(np.full(keep.sum(), run_dir.name))
        group_base += 1_000_000
    return Dataset(*(np.concatenate(parts[k]) for k in Dataset.__dataclass_fields__))


# ------------------------------------------------------------ baselines


def _col(name: str) -> int:
    return FEATURE_NAMES.index(name)


def baseline_inputs(d: Dataset, kind: str) -> npt.NDArray[np.float32]:
    p = d.position
    material = [p[:, _col("our_hp_total")] - p[:, _col("their_hp_total")], p[:, _col("our_alive")] - p[:, _col("their_alive")]]
    cols = material if kind == "material" else [*material, d.heuristic]
    return np.stack(cols, axis=1).astype(np.float32)


def fit_logistic(x: npt.NDArray[np.float32], y: npt.NDArray[np.float32], iterations: int = 50) -> np.ndarray:
    """Plain logistic regression by Newton's method (tiny ridge for stability)."""
    a = np.column_stack([x, np.ones(len(x))]).astype(np.float64)
    w = np.zeros(a.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-a @ w))
        grad = a.T @ (p - y) + 1e-6 * w
        hess = (a * (p * (1 - p))[:, None]).T @ a + 1e-6 * np.eye(len(w))
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict_logistic(w: np.ndarray, x: npt.NDArray[np.float32]) -> np.ndarray:
    return 1 / (1 + np.exp(-(np.column_stack([x, np.ones(len(x))]) @ w)))


# ------------------------------------------------------------ network


def make_mlp(n_in: int, hidden: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(n_in, h), nn.ReLU()]
        n_in = h
    layers.append(nn.Linear(n_in, 1))
    return nn.Sequential(*layers)


def train_mlp(
    x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
    hidden: tuple[int, ...] = (32,), epochs: int = 40, batch: int = 4096, lr: float = 3e-4,
    weight_decay: float = 0.1, patience: int = 4, seed: int = 0, log=print,
) -> tuple[nn.Sequential, np.ndarray, np.ndarray]:  # fmt: skip
    """Returns the network (best validation loss) and the standardisation.

    The defaults were chosen on the validation pairs only (sizes 16 to
    128-64, weight decay 1e-4 to 0.1): positions within a battle are so
    correlated that larger networks overfit within a few epochs, and one
    hidden layer of 32 did best. The test pairs played no part in the choice.
    """
    torch.manual_seed(seed)
    mean = x_train.mean(axis=0).astype(np.float32)
    std = (x_train.std(axis=0) + 1e-3).astype(np.float32)
    xt = torch.from_numpy((x_train - mean) / std)
    yt = torch.from_numpy(y_train.astype(np.float32))
    xv = torch.from_numpy((x_val - mean) / std)
    yv = torch.from_numpy(y_val.astype(np.float32))
    net = make_mlp(x_train.shape[1], hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, stale = float("inf"), None, 0
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(xt), generator=generator)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            opt.zero_grad()
            loss_fn(net(xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(loss_fn(net(xv).squeeze(1), yv))
        log(f"  epoch {epoch + 1:2d}: validation log loss {val:.4f}")
        if val < best - 1e-4:
            best, best_state, stale = val, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    net.load_state_dict(best_state)
    return net, mean, std


def to_value_net(net: nn.Sequential, mean: np.ndarray, std: np.ndarray, scale: float, meta: dict) -> ValueNet:
    linears = [m for m in net if isinstance(m, nn.Linear)]
    return ValueNet(
        mean, std,
        tuple(m.weight.detach().numpy().T.astype(np.float32).copy() for m in linears),
        tuple(m.bias.detach().numpy().astype(np.float32).copy() for m in linears),
        scale, meta,
    )  # fmt: skip


def mlp_predict(net: nn.Sequential, mean: np.ndarray, std: np.ndarray, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy((x - mean) / std)).squeeze(1)).numpy().astype(np.float64)


# ------------------------------------------------------------ metrics


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: |mean prediction - win rate| per decile of p, weighted."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[which == b].mean() - y[which == b].mean()) * (which == b).mean() for b in range(bins) if (which == b).any()))


def brier_difference_ci(
    p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Brier(a) - Brier(b), with a 95% bootstrap interval resampling team pairs."""
    diff = (p_a - y) ** 2 - (p_b - y) ** 2
    uniq, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(diff.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def measure_scale(net: ValueNet, x: np.ndarray, delta: float = 0.1) -> float:
    """HP-bar units per unit of win probability, so the network's values can
    be added to the engine components the search keeps.

    The engine values one HP bar of damage to their active Pokémon at
    ``damage`` = 1. Here: the average rise in our predicted win probability
    when their active Pokémon loses ``delta`` of its HP (its HP and their
    team's HP total, holding the matchup features fixed), per HP bar. The
    scale is its inverse. Measured on positions where their active Pokémon
    has more than ``2 * delta`` HP left.
    """
    hp, total = _col("their_active_hp"), _col("their_hp_total")
    rows = x[(x[:, hp] > 2 * delta) & (x[:, _col("their_active_present")] > 0)]
    lowered = rows.copy()
    lowered[:, hp] -= delta
    lowered[:, total] -= delta / 6
    gain = (net.predict(lowered) - net.predict(rows)).mean() / delta
    if not gain > 0:
        raise ValueError(f"the network does not value damage to their Pokémon (gain {gain:.4f}): not usable for search")
    return float(1.0 / gain)
