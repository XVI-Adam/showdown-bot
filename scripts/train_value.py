"""Phase D: train the value network and check its calibration against the heuristics.

Usage:
    uv run python scripts/train_value.py logs/value/search-vs-v3 logs/value/search-mirror ... \\
        --out checkpoints/value/value_net.npz

Prints held-out (test pairs) Brier score, log loss and calibration error for
the network, the hybrid-observation ablation and the two logistic baselines,
then saves the network with its measured scale. See psbot/value/train.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from psbot.value.features import FEATURE_NAMES
from psbot.value.train import (
    baseline_inputs,
    brier,
    brier_difference_ci,
    calibration_error,
    fit_logistic,
    load,
    log_loss,
    measure_scale,
    mlp_predict,
    predict_logistic,
    to_value_net,
    train_mlp,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("checkpoints/value/value_net.npz"))
    parser.add_argument("--report", type=Path, help="also write the numbers as JSON here")
    parser.add_argument("--no-ablation", action="store_true", help="skip the hybrid-observation network")
    args = parser.parse_args()

    d = load(args.run_dirs)
    train, val, test = (d.take(d.split == s) for s in (0, 1, 2))
    n_groups = {name: len(np.unique(part.group)) for name, part in (("train", train), ("val", val), ("test", test))}
    print(f"positions: train {len(train.won):,}, validation {len(val.won):,}, test {len(test.won):,}; team pairs {n_groups}")

    predictions: dict[str, np.ndarray] = {}
    for kind in ("material", "heuristic"):
        w = fit_logistic(baseline_inputs(train, kind), train.won)
        predictions[kind] = predict_logistic(w, baseline_inputs(test, kind))
        print(f"{kind} baseline coefficients: {np.round(w, 3).tolist()}")

    print("value network (position features):")
    net, mean, std = train_mlp(train.position, train.won, val.position, val.won)
    predictions["value_net"] = mlp_predict(net, mean, std, test.position)

    if not args.no_ablation:
        print("ablation network (position features + 165-feature hybrid observation):")
        both = lambda part: np.concatenate([part.position, part.hybrid], axis=1)  # noqa: E731
        abl, a_mean, a_std = train_mlp(both(train), train.won, both(val), val.won)
        predictions["value_net+hybrid"] = mlp_predict(abl, a_mean, a_std, both(test))

    y = test.won
    results: dict = {"n_test": int(len(y)), "test_pairs": n_groups["test"], "models": {}}
    print(f"\nheld-out test pairs ({n_groups['test']} pairs, {len(y):,} positions); constant 50% has Brier 0.25")
    print(f"{'model':<18} {'Brier':>7} {'log loss':>9} {'calib. err.':>11}")
    for name, p in predictions.items():
        row = {"brier": brier(p, y), "log_loss": log_loss(p, y), "calibration_error": calibration_error(p, y)}
        results["models"][name] = row
        print(f"{name:<18} {row['brier']:7.4f} {row['log_loss']:9.4f} {row['calibration_error']:11.4f}")

    best_baseline = min(("material", "heuristic"), key=lambda k: results["models"][k]["brier"])
    diff, low, high = brier_difference_ci(predictions["value_net"], predictions[best_baseline], y, test.group)
    results["vs_best_baseline"] = {"baseline": best_baseline, "difference": diff, "ci": [low, high]}
    print(f"\nvalue_net minus {best_baseline}: Brier {diff:+.4f} (95% CI {low:+.4f} to {high:+.4f}, resampling pairs)")

    # By stage of the battle: early positions are the hardest and the most numerous.
    turn = test.position[:, FEATURE_NAMES.index("turn")] * 50
    for label, mask in (("turns 1-5", turn <= 5), ("turns 6-15", (turn > 5) & (turn <= 15)), ("turns 16+", turn > 15)):
        cells = "  ".join(f"{k} {brier(p[mask], y[mask]):.4f}" for k, p in predictions.items())
        print(f"  {label:<11} n={mask.sum():>6,}  {cells}")

    value_net = to_value_net(net, mean, std, 1.0, {"features": list(FEATURE_NAMES)})
    scale = measure_scale(value_net, test.position)
    value_net = to_value_net(
        net, mean, std, scale,
        {"features": list(FEATURE_NAMES), "runs": [str(r) for r in args.run_dirs], "test_brier": results["models"]["value_net"]["brier"]},
    )  # fmt: skip
    value_net.save(args.out)
    results["scale"] = scale
    print(f"\nscale: {scale:.2f} HP bars per unit of win probability; saved {args.out}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
