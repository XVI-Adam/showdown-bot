"""The value network at play time: a small MLP evaluated in numpy.

Training (``psbot.value.train``) uses torch; playing does not need it. The
saved file holds the input standardisation, the layer weights and ``scale``:
how many of the engine's HP-bar units one unit of win probability is worth,
measured on held-out positions (see ``train.measure_scale``), so the
network's values can be added to the engine components the search keeps.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from psbot.value.features import FEATURE_NAMES

DEFAULT_PATH = Path("checkpoints/value/value_net.npz")


@dataclass(frozen=True)
class ValueNet:
    mean: npt.NDArray[np.float32]
    std: npt.NDArray[np.float32]
    weights: tuple[npt.NDArray[np.float32], ...]
    biases: tuple[npt.NDArray[np.float32], ...]
    scale: float  # engine HP-bar units per unit of win probability
    meta: dict

    def predict(self, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        """Our win probability for each row of position features."""
        h = (np.atleast_2d(x) - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(h, 0.0)
        return 1.0 / (1.0 + np.exp(-h[:, 0].astype(np.float64)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"mean": self.mean, "std": self.std, "scale": np.asarray(self.scale)}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"w{i}"], arrays[f"b{i}"] = w, b
        np.savez(path, meta=np.asarray(json.dumps(self.meta)), **arrays)

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "ValueNet":
        with np.load(path) as f:
            n = sum(1 for k in f.files if k.startswith("w"))
            meta = json.loads(str(f["meta"]))
            if tuple(meta.get("features", ())) != FEATURE_NAMES:
                raise ValueError(f"{path} was trained on different position features")
            return cls(
                f["mean"], f["std"],
                tuple(f[f"w{i}"] for i in range(n)), tuple(f[f"b{i}"] for i in range(n)),
                float(f["scale"]), meta,
            )  # fmt: skip
