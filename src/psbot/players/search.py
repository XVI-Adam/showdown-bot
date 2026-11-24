"""The search agent: the Phase B engine, deciding by a one-turn payoff matrix.

Each turn with both Pokémon in play, ``psbot.search.payoff`` builds the
payoff of every action of ours against every reply of theirs (attack, or
switch to a revealed bench Pokémon). How that becomes an action is the
``mode`` (see ``SearchPlayer``). Phase C measured them all against
``heuristic_v3`` (reports/phaseC-search.md):

* ``attack_only`` (the default, agent ``search``): best response to the
  opponent attacking, i.e. the engine's own assumption, with the turn played
  out by the payoff model. 53.8% against v3 over 4,000 battles.
* ``nash`` (agent ``search_nash``): sample from the equilibrium strategy.
  Unpredictable by design, but 47.3% against v3: against these bots,
  hedging against switches they rarely make costs more than it saves.

Free switches (after a knockout), single legal actions and turns without an
opposing Pokémon are left to the engine, as is any turn where the search
fails: a search error costs that turn's search, never a decision.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
from poke_env.battle import AbstractBattle
from poke_env.player import BattleOrder

from psbot.heuristics.context import BattleContext, v3_weights
from psbot.heuristics.engine import HeuristicEngine
from psbot.players.heuristic import HeuristicPlayer, predictions
from psbot.search.matrix import solve
from psbot.search.payoff import TurnModel

logger = logging.getLogger(__name__)

MIN_PROBABILITY = 0.05


MODES = ("nash", "nash_argmax", "prior", "attack_only")


class SearchPlayer(HeuristicPlayer):
    """``mode`` chooses how the matrix becomes an action:

    * ``nash``: sample from our equilibrium strategy;
    * ``nash_argmax``: play the equilibrium's most likely action;
    * ``prior``: best response to an opponent who attacks with probability
      ``attack_prior`` and otherwise switches, uniformly over its options;
    * ``attack_only``: best response to the opponent always attacking (the
      engine's own assumption, so this isolates the payoff model). Default.
    """

    def __init__(
        self, *args: Any, seed: int | None = None, mode: str = "attack_only", attack_prior: float = 0.85, **kwargs: Any
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        kwargs.setdefault("engine", HeuristicEngine(v3_weights()))
        super().__init__(*args, **kwargs)
        self.mode = mode
        self.attack_prior = attack_prior
        self.rng = random.Random(seed)
        self.n_searched = 0
        self.n_mixed = 0  # searched turns where more than one action had weight
        self.n_differs = 0  # searched turns where the chosen action was not the engine's first

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        try:
            ctx = BattleContext(battle, self.engine.weights)
            evaluations = self.engine.evaluate(battle, ctx)
        except Exception:
            self.n_decisions += 1
            logger.exception("engine failed on turn %s of %s", battle.turn, battle.battle_tag)
            return self._fallback(battle, "engine error")
        if len(evaluations) < 2 or ctx.free_switch or ctx.me is None or ctx.opp is None:
            return super().choose_move(battle)
        try:
            game = self.turn_model(ctx).game(evaluations)
            solution = solve(game.payoff)
        except Exception:
            logger.exception("search failed on turn %s of %s", battle.turn, battle.battle_tag)
            return super().choose_move(battle)

        self.n_decisions += 1
        self.n_searched += 1
        index = self._pick(game.payoff, solution.row)
        self.n_differs += index != 0
        chosen = evaluations[index]
        if self.recorder is not None:
            extra = predictions(ctx, chosen)
            extra["search"] = {
                "actions": [e.label for e in evaluations],
                "replies": [r.label for r in game.replies],
                "strategy": [round(float(p), 3) for p in solution.row],
                "their_strategy": [round(float(p), 3) for p in solution.col],
                "value": round(solution.value, 3),
            }
            self.recorder.record_decision(battle, [chosen, *[e for e in evaluations if e is not chosen]], extra=extra)
        return self.create_order(chosen.target, terastallize=chosen.terastallize)

    def turn_model(self, ctx: BattleContext) -> TurnModel:
        return TurnModel(ctx)

    def _pick(self, payoff: np.ndarray, equilibrium: np.ndarray) -> int:
        if self.mode in ("prior", "attack_only"):
            n_replies = payoff.shape[1]
            prior = np.zeros(n_replies)
            if self.mode == "attack_only" or n_replies == 1:
                prior[0] = 1.0
            else:
                prior[0] = self.attack_prior
                prior[1:] = (1 - self.attack_prior) / (n_replies - 1)
            return int(np.argmax(payoff @ prior))
        if self.mode == "nash_argmax":
            return int(np.argmax(equilibrium))
        weights = [p if p >= MIN_PROBABILITY else 0.0 for p in equilibrium]
        if sum(weights) <= 0:
            weights = list(equilibrium)
        self.n_mixed += sum(w > 0 for w in weights) > 1
        return self.rng.choices(range(len(weights)), weights=weights)[0]


class NashSearchPlayer(SearchPlayer):
    """The search agent sampling from the equilibrium (``mode="nash"``)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("mode", "nash")
        super().__init__(*args, **kwargs)


class ValueSearchPlayer(SearchPlayer):
    """Phase D: the same search (attack-only), with the value network scoring
    where each pairing leaves the battle (``psbot.value.search``).

    ``value_net`` is a path to a saved network (default
    ``checkpoints/value/value_net.npz``).
    """

    local_rate = False

    def __init__(self, *args: Any, value_net: str | Path | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        from psbot.value.net import DEFAULT_PATH, ValueNet

        self.net = ValueNet.load(Path(value_net) if value_net else DEFAULT_PATH)

    def turn_model(self, ctx: BattleContext) -> TurnModel:
        from psbot.value.search import ValueTurnModel

        return ValueTurnModel(ctx, self.net, local_rate=self.local_rate)


class LocalRateValueSearchPlayer(ValueSearchPlayer):
    """``search_value`` with the kept engine components priced at the
    network's local value of damage (``ValueTurnModel.exchange_rate``)."""

    local_rate = True
