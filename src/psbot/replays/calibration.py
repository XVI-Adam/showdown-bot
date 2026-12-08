"""Do the decision-quality estimates mean anything?

The analyzer's verdicts come from our own models, so they are checked
against what happened, with three tests that need no ground truth:

1. **Outcome.** Decisions are bucketed by the decider's win probability
   before deciding (value network, ten bins). Within each bin, the decider's
   actual win rate after decisions flagged "mistake" is compared with the
   rate after decisions flagged "best". A real mistake should cost wins at
   equal footing; the report gives the bin-weighted difference with a
   bootstrap interval over battles.
2. **Next position.** The same comparison on the change in the decider's
   value-network win probability from this decision to their next one: a
   noisier, more local signal (and one that shares the network's biases).
3. **Rating.** The mistake rate per decision by the decider's own ladder
   rating. If the estimates track skill, it should fall as rating rises.

A test that fails says the estimates are not yet usable as training labels;
it does not say the players were right.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Any

from psbot.replays.analyze import AnalysisStore
from psbot.replays.parse import ParsedStore
from psbot.replays.perspective import SIDES
from psbot.replays.store import ReplayStore

BINS = 10
_PLAYER = re.compile(r"^\|player\|(p[12])\|[^|]*\|[^|]*\|(\d+)", re.M)


def player_ratings(replay: dict[str, Any]) -> dict[str, int]:
    """Each player's own ladder rating before the battle, from the log."""
    return {side: int(rating) for side, rating in _PLAYER.findall(replay.get("log", ""))}


def rating_band(rating: int | None) -> str:
    if rating is None:
        return "unrated"
    if rating < 1300:
        return "<1300"
    if rating < 1600:
        return "1300-1599"
    if rating < 1900:
        return "1600-1899"
    return "1900+"


def iter_decisions(store: ReplayStore, min_confidence: float = 0.0):
    """Yield one row per analysed, non-trivial decision."""
    parsed, analyses = ParsedStore(store), AnalysisStore(store)
    for row in store.rows():
        if not row.get("valid") or not parsed.path(row["id"]).exists() or not analyses.path(row["id"]).exists():
            continue
        record, analysis = parsed.load(row["id"]), analyses.load(row["id"])
        ratings = player_ratings(store.load(row["id"]))
        for side in SIDES:
            won = record["sides"][side]["won"]
            items = analysis["sides"][side]
            values = [a.get("value", {}).get("now") for a in items]
            for k, a in enumerate(items):
                estimate = a.get("estimate") or {}
                if a.get("trivial") or "error" in a or estimate.get("quality") is None:
                    continue
                nxt = next((v for v in values[k + 1 :] if v is not None), None)
                yield {
                    "battle": row["id"],
                    "side": side,
                    "won": won,
                    "rating": ratings.get(side),
                    "turn": a["turn"],
                    "quality": estimate["quality"],
                    "confident": estimate.get("confidence", 0) >= min_confidence,
                    "max_regret": estimate.get("max_regret"),
                    "value_now": values[k],
                    "value_next": nxt,
                }


def _binned_difference(rows: list[dict[str, Any]], outcome: str) -> float | None:
    bins: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"mistake": [], "best": []})
    for r in rows:
        if r["value_now"] is None or r[outcome] is None or r["quality"] not in ("mistake", "best"):
            continue
        b = min(int(r["value_now"] * BINS), BINS - 1)
        bins[b][r["quality"]].append(float(r[outcome]))
    total, weight = 0.0, 0
    for groups in bins.values():
        if groups["mistake"] and groups["best"]:
            n = len(groups["mistake"])
            diff = sum(groups["mistake"]) / n - sum(groups["best"]) / len(groups["best"])
            total += n * diff
            weight += n
    return total / weight if weight else None


def _bootstrap(rows: list[dict[str, Any]], outcome: str, n_boot: int = 400, seed: int = 0) -> tuple[float, float] | None:
    by_battle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_battle[r["battle"]].append(r)
    battles = list(by_battle)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        sample = [r for b in rng.choices(battles, k=len(battles)) for r in by_battle[b]]
        value = _binned_difference(sample, outcome)
        if value is not None:
            stats.append(value)
    if len(stats) < n_boot // 2:
        return None
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[int(0.975 * len(stats)) - 1]


def calibration_report(store: ReplayStore, min_confidence: float = 0.5) -> dict[str, Any]:
    rows = list(iter_decisions(store, min_confidence))
    for r in rows:
        r["won_f"] = None if r["won"] is None else float(r["won"])
        r["delta"] = None if r["value_now"] is None or r["value_next"] is None else r["value_next"] - r["value_now"]
    confident = [r for r in rows if r["confident"] or r["quality"] == "best"]
    by_band: dict[str, dict[str, int]] = defaultdict(lambda: {"decisions": 0, "mistakes": 0})
    for r in confident:
        band = by_band[rating_band(r["rating"])]
        band["decisions"] += 1
        band["mistakes"] += int(r["quality"] == "mistake")
    quality: dict[str, int] = defaultdict(int)
    for r in rows:
        quality[r["quality"]] += 1

    def test(outcome: str) -> dict[str, Any]:
        diff = _binned_difference(confident, outcome)
        interval = _bootstrap(confident, outcome)
        return {
            "mistake_minus_best": None if diff is None else round(diff, 4),
            "interval_95": None if interval is None else [round(interval[0], 4), round(interval[1], 4)],
        }

    return {
        "decisions": len(rows),
        "battles": len({r["battle"] for r in rows}),
        "quality": dict(quality),
        "min_confidence_for_mistake": min_confidence,
        "outcome_win_rate": test("won_f"),
        "next_value_change": test("delta"),
        "mistake_rate_by_rating": {
            band: {**v, "rate": round(v["mistakes"] / v["decisions"], 3) if v["decisions"] else None}
            for band, v in sorted(by_band.items())
        },
    }


# ----------------------------------------------- per failure category

def category_outcome_effects(results, n_boot: int = 400, seed: int = 0) -> dict[str, dict[str, Any]]:
    """For each failure category: the decider's win rate after decisions with
    that failure minus after decisions without any, within the same bin of
    value-network win probability before deciding; 95% bootstrap interval
    over battles. ``results`` are ``psbot.replays.report.SideResult``.

    Negative means the category really costs wins (as far as these battles
    can show); an interval spanning 0 means it is not validated."""
    rows: list[dict[str, Any]] = []
    for r in results:
        if r.won is None:
            continue
        flags: dict[int, set[str]] = defaultdict(set)
        for f in r.failures:
            for k in ([f.decision] if f.decision is not None else f.evidence):
                flags[k].add(f.category)
        for k, a in enumerate(r.analyses):
            v = (a.get("value") or {}).get("now")
            if v is None or a.get("trivial"):
                continue
            rows.append({"battle": r.battle, "value_now": v, "won": float(r.won), "flags": flags.get(k, set())})
    out: dict[str, dict[str, Any]] = {}
    categories = sorted({c for row in rows for c in row["flags"]})
    for category in categories:
        def effect(sample: list[dict[str, Any]]) -> float | None:
            bins: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"hit": [], "clean": []})
            for row in sample:
                b = min(int(row["value_now"] * BINS), BINS - 1)
                if category in row["flags"]:
                    bins[b]["hit"].append(row["won"])
                elif not row["flags"]:
                    bins[b]["clean"].append(row["won"])
            total, weight = 0.0, 0
            for g in bins.values():
                if g["hit"] and g["clean"]:
                    total += len(g["hit"]) * (sum(g["hit"]) / len(g["hit"]) - sum(g["clean"]) / len(g["clean"]))
                    weight += len(g["hit"])
            return total / weight if weight else None

        point = effect(rows)
        by_battle: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_battle[row["battle"]].append(row)
        battles, rng, stats = list(by_battle), random.Random(seed), []
        for _ in range(n_boot):
            value = effect([row for b in rng.choices(battles, k=len(battles)) for row in by_battle[b]])
            if value is not None:
                stats.append(value)
        stats.sort()
        interval = [round(stats[int(0.025 * len(stats))], 3), round(stats[int(0.975 * len(stats)) - 1], 3)] if len(stats) > 20 else None
        n_hit = sum(category in row["flags"] for row in rows)
        out[category] = {
            "decisions": n_hit,
            "win_rate_effect": None if point is None else round(point, 3),
            "interval_95": interval,
            "validated": bool(interval and interval[1] < 0),
        }
    return out
