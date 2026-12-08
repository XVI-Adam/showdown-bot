"""Phase 3: estimate the quality of every replay decision, from the decider's view.

Each decision is re-created exactly as the player saw it (``build_side`` with
a hook) and examined by tools the repo already trusts:

``engine``        the champion's heuristic engine (``v3_tera`` weights): a
                  score for every legal action, split into named components
``damage``        every available move against their active Pokémon: damage
                  range, KO chance, whether we move first, immunity
``threat``        their most damaging likely move against our active Pokémon
``search``        the Phase C payoff matrix: each of our actions against each
                  reply of theirs (attack, or switch to a revealed bench
                  Pokémon), played one turn forward
``value``         the Phase D value network's win probability now, and after
                  each pairing of choices (damage-only leaves)
``sweep``         can their active Pokémon run through our team? For each of
                  our healthy Pokémon: does it out-speed and KO it, or survive
                  and KO it back
``setup``         their boost stages, and our available setup moves

From those, each decision gets **estimated** regret under several estimators
(the best action's value minus the chosen action's), not one verdict:

``engine``        engine total
``search_attack`` payoff if they attack (the engine's own assumption)
``search_worst``  payoff against their best reply (robust)
``search_nash``   payoff against their equilibrium mix

and an ``estimate`` block: ``quality`` ("best" / "near_best" / "worse" /
"mistake"), the estimators that agree, and a ``confidence`` in [0, 1] that
falls with disagreement and with what the decider could not know
(unrevealed moves of their active Pokémon, unseen Pokémon).

**What this is not.** Every estimator shares our engine's blind spots
(unseen moves, long plans, predicted switches beyond one turn), so a
"mistake" here means "worse by our models", not "wrong". The analysis lives
in its own file per replay (``data/replays/analysis/``) keyed by side and
decision number; the record's ``selected`` action is never changed, and
nothing here assumes the winner or the higher-rated player chose well.

Units: engine and search values are in HP bars (the engine's unit); value
network numbers are win probabilities.
"""

from __future__ import annotations

import gzip
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from poke_env.battle import AbstractBattle, Move, MoveCategory

from psbot.analysis import move_kind
from psbot.heuristics.context import BattleContext, v3_tera_weights
from psbot.heuristics.engine import HeuristicEngine
from psbot.replays.perspective import SIDES, build_side
from psbot.replays.resim import ResimCache
from psbot.replays.store import ReplayStore, _atomic_write
from psbot.search.matrix import solve
from psbot.search.payoff import TurnModel

logger = logging.getLogger(__name__)

ANALYSIS_SCHEMA = "psbot.replay_analysis/1"
ANALYZER_VERSION = 1
NEAR_BEST = 0.10  # HP bars: within this of the best is "near best"
MISTAKE = 0.35  # HP bars: at least this far below the best is a "mistake"
ENGINE = "v3_tera"


def base_label(label: str) -> str:
    return label.removesuffix(" +tera")


def verdict(regret: float) -> str:
    if regret <= 1e-9:
        return "best"
    if regret <= NEAR_BEST:
        return "near_best"
    if regret < MISTAKE:
        return "worse"
    return "mistake"


def _r(x: float) -> float:
    return round(float(x), 4)


@dataclass
class Analyzer:
    """Holds the engine and the value network; ``__call__`` is the hook."""

    value_net_path: Path | None = Path("checkpoints/value/value_net.npz")
    engine: HeuristicEngine = field(default_factory=lambda: HeuristicEngine(v3_tera_weights()))
    results: list[dict[str, Any]] = field(default_factory=list)
    _net: Any = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.value_net_path is not None and self.value_net_path.exists():
            from psbot.value.net import ValueNet

            try:
                self._net = ValueNet.load(self.value_net_path)
            except (OSError, ValueError) as exc:
                logger.warning("value network unavailable: %s", exc)

    def __call__(self, battle: AbstractBattle, entry: dict[str, Any]) -> None:
        try:
            self.results.append(self.analyze(battle, entry))
        except Exception as exc:  # analysis must never stop the parse
            logger.debug("analysis failed", exc_info=True)
            self.results.append({"turn": entry["turn"], "error": f"{type(exc).__name__}: {exc}"[:200]})

    # ----------------------------------------------------------- one decision

    def analyze(self, battle: AbstractBattle, entry: dict[str, Any]) -> dict[str, Any]:
        selected = entry["selected"]["action"]
        out: dict[str, Any] = {
            "turn": entry["turn"],
            "request_kind": entry["request_kind"],
            "selected": selected,
            "n_legal": len(entry["legal_actions"]),
        }
        if len(entry["legal_actions"]) < 2:
            out["trivial"] = True
            return out
        ctx = BattleContext(battle, self.engine.weights)
        evaluations = self.engine.evaluate(battle, ctx)
        labels = [base_label(e.label) for e in evaluations]
        engine_scores = {label: e.total for label, e in zip(labels, evaluations)}
        out["engine"] = {
            "weights": ENGINE,
            "actions": [
                {"action": e.label, "total": _r(e.total), "components": {c.name: _r(c.value) for c in e.components}}
                for e in evaluations
            ],
        }
        sel = base_label(selected)
        estimators: dict[str, dict[str, Any]] = {}
        if sel in engine_scores:
            estimators["engine"] = _regret(engine_scores, sel)

        me, opp = ctx.me, ctx.opp
        if me is not None and opp is not None and not me.fainted and not opp.fainted:
            out["damage"] = [_move_damage(ctx, me, move) for move in battle.available_moves]
            threat = ctx.threat(me)
            out["threat"] = {
                "move": threat.move_id,
                "revealed": threat.revealed,
                "probability": _r(threat.probability),
                "expected": _r(threat.damage.expected),
                "ko": _r(threat.damage.ko_probability(ctx.my_hp)),
            }
            out["setup"] = {
                "their_boosts": sum(v for v in opp.boosts.values() if v > 0),
                "our_boosts": sum(v for v in me.boosts.values() if v > 0),
                "our_setup_moves": [m.id for m in battle.available_moves if move_kind(m.id) == "setup"],
            }
        if opp is not None and not opp.fainted:
            out["sweep"] = _sweep(ctx, battle)

        searchable = me is not None and opp is not None and not ctx.free_switch and not me.fainted and not opp.fainted
        if searchable and len(evaluations) > 1:
            try:
                model = TurnModel(ctx)
                game = model.game(evaluations)
                payoff = game.payoff
                solution = solve(payoff)
                vs_attack = {label: float(payoff[i, 0]) for i, label in enumerate(labels)}
                worst = {label: float(payoff[i].min()) for i, label in enumerate(labels)}
                vs_nash = {label: float(payoff[i] @ solution.col) for i, label in enumerate(labels)}
                out["search"] = {
                    "replies": [r.label for r in game.replies],
                    "payoff": [[_r(v) for v in row] for row in payoff],
                    "our_strategy": [_r(p) for p in solution.row],
                    "their_strategy": [_r(p) for p in solution.col],
                    "value": _r(solution.value),
                }
                if sel in vs_attack:
                    estimators["search_attack"] = _regret(vs_attack, sel)
                    if len(game.replies) > 1:
                        estimators["search_worst"] = _regret(worst, sel)
                        estimators["search_nash"] = _regret(vs_nash, sel)
                if self._net is not None:
                    out["value"] = self._value(ctx, evaluations, labels)
            except Exception as exc:
                out["search_error"] = f"{type(exc).__name__}: {exc}"[:200]
        out["estimators"] = estimators
        out["estimate"] = _estimate(estimators, entry, sel)
        return out

    def _value(self, ctx: BattleContext, evaluations: list, labels: list[str]) -> dict[str, Any]:
        from psbot.value.search import ValueTurnModel

        model = ValueTurnModel(ctx, self._net)
        now = float(self._net.predict(model.encoder.now()[None, :])[0])
        game = model.game(evaluations)
        expected = (game.payoff - game.static[:, None]) / self._net.scale + now
        return {
            "now": _r(now),
            "after_attack": {label: _r(expected[i, 0]) for i, label in enumerate(labels)},
        }


def _regret(values: dict[str, float], selected: str) -> dict[str, Any]:
    best_label = max(values, key=values.get)
    regret = values[best_label] - values[selected]
    ranked = sorted(values.values(), reverse=True)
    return {
        "best": best_label,
        "regret": _r(regret),
        "rank": 1 + sum(v > values[selected] + 1e-9 for v in ranked),
        "verdict": verdict(regret),
    }


def _move_damage(ctx: BattleContext, me, move: Move) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    estimate = ctx.damage(me, move)
    return {
        "move": move.id,
        "min": _r(estimate.min_fraction),
        "max": _r(estimate.max_fraction),
        "expected": _r(estimate.expected),
        "ko": _r(estimate.ko_probability(ctx.opp_hp)),
        "first": bool(ctx.outspeeds(me, move.priority)),
        "immune": move.category != MoveCategory.STATUS and estimate.max_fraction <= 0,
    }


def _sweep(ctx: BattleContext, battle: AbstractBattle) -> dict[str, Any]:
    """Their active Pokémon against each of our healthy ones, one exchange."""
    model = TurnModel(ctx)
    opp = ctx.opp
    threatened, answers = [], []
    for mon in battle.team.values():
        if mon.fainted:
            continue
        try:
            ours, theirs, we_first = model.matchup(mon, opp)
        except Exception:
            continue
        hp = mon.current_hp_fraction
        their_ko = theirs.ko_probability(hp) >= 0.5
        our_ko = ours.ko_probability(opp.current_hp_fraction) >= 0.5
        if (we_first and our_ko) or (not their_ko and ours.expected >= opp.current_hp_fraction):
            answers.append(mon.species)
        if their_ko and not (we_first and our_ko):
            threatened.append(mon.species)
    healthy = sum(1 for m in battle.team.values() if not m.fainted)
    return {
        "attacker": opp.species,
        "their_boosts": sum(v for v in opp.boosts.values() if v > 0),
        "threatened": threatened,
        "answers": answers,
        "sweep_risk": len(threatened) >= 2 and not answers and healthy >= 2,
    }


def _estimate(estimators: dict[str, dict[str, Any]], entry: dict[str, Any], selected: str) -> dict[str, Any]:
    if not estimators:
        return {"quality": None, "confidence": 0.0, "reason": "no estimator applies"}
    order = ["best", "near_best", "worse", "mistake"]
    verdicts = [e["verdict"] for e in estimators.values()]
    # The quality the majority supports, rounding towards the kinder verdict on a tie.
    ranked = sorted(order.index(v) for v in verdicts)
    quality = order[ranked[(len(ranked) - 1) // 2]]
    agree = sum(v == quality for v in verdicts) / len(verdicts)
    opp = entry.get("opponent_active") or {}
    unrevealed = max(0, 4 - len(opp.get("revealed_moves", [])))
    info = max(0.3, 1.0 - 0.08 * unrevealed - 0.04 * entry.get("opponent_unseen", 0))
    return {
        "quality": quality,
        "agreeing": sorted(k for k, e in estimators.items() if e["verdict"] == quality),
        "confidence": _r(agree * info),
        "max_regret": _r(max(e["regret"] for e in estimators.values())),
        "selected_is_engine_choice": estimators.get("engine", {}).get("rank") == 1,
    }


# --------------------------------------------------------------- per replay


def analyze_replay(resim: dict[str, Any], players: dict[str, str], analyzer: Analyzer) -> dict[str, Any]:
    sides: dict[str, list[dict[str, Any]]] = {}
    for side in SIDES:
        analyzer.results = []
        decisions, _, _ = build_side(
            resim["log"], resim["requests"], resim["choices"], side, players[side] or side, on_decision=analyzer
        )
        if len(analyzer.results) != len(decisions):
            raise RuntimeError("analysis and decisions out of step")
        sides[side] = analyzer.results
    return {
        "schema": ANALYSIS_SCHEMA,
        "analyzer_version": ANALYZER_VERSION,
        "replay_id": resim["id"],
        "engine": ENGINE,
        "thresholds": {"near_best": NEAR_BEST, "mistake": MISTAKE},
        "sides": sides,
    }


class AnalysisStore:
    def __init__(self, store: ReplayStore) -> None:
        self.store = store
        self.dir = store.root / "analysis"

    def path(self, replay_id: str) -> Path:
        raw = self.store.raw_path(replay_id)
        return self.dir / raw.parent.name / raw.name

    def has(self, replay_id: str) -> bool:
        return self.path(replay_id).exists() and self.load(replay_id).get("analyzer_version") == ANALYZER_VERSION

    def load(self, replay_id: str) -> dict[str, Any]:
        with gzip.open(self.path(replay_id), "rb") as fh:
            return json.loads(fh.read().decode("utf-8"))

    def save(self, analysis: dict[str, Any]) -> None:
        body = json.dumps(analysis).encode("utf-8")
        _atomic_write(self.path(analysis["replay_id"]), gzip.compress(body, mtime=0))


def analyze_store(store: ReplayStore, limit: int | None = None, force: bool = False) -> dict[str, int]:
    """Analyse every verified replay not analysed yet. Resumable."""
    cache, out, analyzer = ResimCache(store), AnalysisStore(store), Analyzer()
    counts = {"analysed": 0, "already": 0, "skipped": 0, "decisions": 0, "errors": 0}
    for row in store.rows():
        if limit is not None and counts["analysed"] >= limit:
            break
        if not row.get("valid") or not cache.has(row["id"]):
            counts["skipped"] += 1
            continue
        if not force and out.has(row["id"]):
            counts["already"] += 1
            continue
        resim = cache.load(row["id"])
        if not resim.get("verified"):
            counts["skipped"] += 1
            continue
        analysis = analyze_replay(resim, dict(zip(SIDES, row["players"])), analyzer)
        out.save(analysis)
        counts["analysed"] += 1
        for decisions in analysis["sides"].values():
            counts["decisions"] += len(decisions)
            counts["errors"] += sum("error" in d for d in decisions)
    return counts
