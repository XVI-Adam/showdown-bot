"""Opponent-prediction accuracy on held-out replays.

For each decision in a dataset's test split, a predictor sees the decider's
record (what the decider knew, ``psbot.replays.perspective``) and, if it
wants, the analysis of that decision; it predicts whether the opponent will
move or switch, and which move. The truth is the opponent's same-round
choice, which the decider never saw (``labels.opponent_choice``).

Predictors here:

``engine``          the champion's own opponent model, as recorded by the
                    analysis: the payoff-matrix search's most likely reply
                    (attack or a named switch) and the engine's threat move
``always_attack``   never predicts a switch; its move is the most recently
                    revealed one (a naive baseline)

Any new predictor is a function ``(decision, analysis) -> {"kind":
"move"|"switch", "move": str | None}`` and is scored the same way.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from psbot.evaluation.summary import rate
from psbot.replays.analyze import AnalysisStore
from psbot.replays.datasets import opponent_label
from psbot.replays.parse import ParsedStore
from psbot.replays.perspective import SIDES
from psbot.replays.store import ReplayStore

Predictor = Callable[[dict[str, Any], dict[str, Any] | None], dict[str, Any]]


def engine_predictor(decision: dict[str, Any], analysis: dict[str, Any] | None) -> dict[str, Any]:
    analysis = analysis or {}
    search = analysis.get("search") or {}
    replies, probs = search.get("replies") or [], search.get("their_strategy") or []
    kind = "move"
    if replies and probs and len(replies) == len(probs):
        best = replies[max(range(len(probs)), key=probs.__getitem__)]
        kind = "switch" if best.startswith("switch") else "move"
    return {"kind": kind, "move": (analysis.get("threat") or {}).get("move")}


def always_attack(decision: dict[str, Any], analysis: dict[str, Any] | None) -> dict[str, Any]:
    revealed = (decision.get("opponent_active") or {}).get("revealed_moves") or []
    return {"kind": "move", "move": revealed[-1] if revealed else None}


PREDICTORS: dict[str, Predictor] = {"engine": engine_predictor, "always_attack": always_attack}


def held_out_rows(dataset: Path, split: str = "test") -> Iterator[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]]:
    """(decision, analysis or None, label) for every labelled decision of the
    split's replays, read from the stores the dataset was built from."""
    manifest = json.loads((dataset / "manifest.json").read_text())
    wanted = set(manifest["replay_ids"][split])
    for source in manifest["sources"]:
        store = ReplayStore(Path(source["root"]))
        parsed, analyses = ParsedStore(store), AnalysisStore(store)
        for row in store.rows():
            if row["id"] not in wanted or not parsed.has(row["id"]):
                continue
            record = parsed.load(row["id"])
            analysis = analyses.load(row["id"]) if analyses.has(row["id"]) else None
            for side in SIDES:
                items = (analysis or {}).get("sides", {}).get(side) or []
                for k, decision in enumerate(record["sides"][side]["decisions"]):
                    label = opponent_label(decision)
                    if label is not None:
                        yield decision, (items[k] if k < len(items) else None), label


def score(rows: Iterable[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]],
          predictors: dict[str, Predictor] = PREDICTORS) -> dict[str, Any]:  # fmt: skip
    tallies = {name: {"rows": 0, "kind": 0, "moves": 0, "move_hit": 0, "switches": 0, "switch_hit": 0} for name in predictors}
    for decision, analysis, label in rows:
        actual_kind = "move" if label["kind"] == 0 else "switch"
        actual_move = label["action"].split()[1] if actual_kind == "move" else None
        for name, predict in predictors.items():
            p, t = predict(decision, analysis), tallies[name]
            t["rows"] += 1
            t["kind"] += p["kind"] == actual_kind
            if actual_kind == "move":
                t["moves"] += 1
                t["move_hit"] += p["kind"] == "move" and p.get("move") == actual_move
            else:
                t["switches"] += 1
                t["switch_hit"] += p["kind"] == "switch"
    return {"predictors": {
        name: {
            "rows": t["rows"],
            "kind_accuracy": rate(t["kind"], t["rows"]),
            "move_accuracy": rate(t["move_hit"], t["moves"]),
            "switch_recall": rate(t["switch_hit"], t["switches"]),
        }
        for name, t in tallies.items()
    }}  # fmt: skip
