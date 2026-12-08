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

``search_tera`` adds the champion's decisive Tera rule *inside* the search:
each move whose Tera passes that rule gets a second row, played out with our
Pokémon Terastallized (types, STAB, and the damage it takes). ``search`` only
ever Terastallized the engine's own top move, by the old rule.
``search_tera_safe`` also assumes a share of opponents hit an incoming
Pokémon with their best move against it (``ANTICIPATE_SWITCH``), aimed at
switch-ins that lose half their HP on entry, the champion's one failure
category that credibly costs wins (reports/replay-failures-champion.md).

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

from dataclasses import replace

from psbot.heuristics.context import BattleContext, v3_tera_weights, v3_weights
from psbot.heuristics.engine import HeuristicEngine, _as_terastallized, decisive_tera_reason
from psbot.heuristics.mechanics import own_tera_type
from psbot.players.heuristic import HeuristicPlayer, predictions
from psbot.search.matrix import solve
from psbot.search.payoff import Game, TurnModel, static_value

logger = logging.getLogger(__name__)

MIN_PROBABILITY = 0.05
ANTICIPATE_SWITCH = 0.3  # first guess, not tuned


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
            game = self.build_game(ctx, evaluations)
            solution = solve(game.payoff)
        except Exception:
            logger.exception("search failed on turn %s of %s", battle.turn, battle.battle_tag)
            return super().choose_move(battle)

        self.n_decisions += 1
        self.n_searched += 1
        index = self._pick(game.payoff, solution.row)
        self.n_differs += index != 0
        chosen = game.actions[index]
        if self.recorder is not None:
            extra = predictions(ctx, chosen)
            extra["search"] = {
                "actions": [e.label for e in game.actions],
                "replies": [r.label for r in game.replies],
                "strategy": [round(float(p), 3) for p in solution.row],
                "their_strategy": [round(float(p), 3) for p in solution.col],
                "value": round(solution.value, 3),
            }
            self.recorder.record_decision(battle, [chosen, *[e for e in game.actions if e is not chosen]], extra=extra)
        return self.create_order(chosen.target, terastallize=chosen.terastallize)

    def build_game(self, ctx: BattleContext, evaluations: list) -> Game:
        return self.turn_model(ctx).game(evaluations)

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


class TeraSearchPlayer(SearchPlayer):
    """``search`` (attack-only) with decisive Tera rows in the matrix."""

    anticipate_switch = 0.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("engine", HeuristicEngine(v3_tera_weights()))
        super().__init__(*args, **kwargs)

    def turn_model(self, ctx: BattleContext) -> TurnModel:
        return TurnModel(ctx, anticipate_switch=self.anticipate_switch)

    def build_game(self, ctx: BattleContext, evaluations: list) -> Game:
        # Rows without Tera first, so a tie never spends it.
        base = [replace(e, terastallize=False, tera_reason=None) if e.terastallize else e for e in evaluations]
        game = self.turn_model(ctx).game(base)
        me = ctx.me
        tera_type = own_tera_type(ctx.battle, me) if me is not None and ctx.battle.can_tera else None
        if tera_type is None:
            return game
        candidates = []
        for e in base:
            if e.kind == "move" and (reason := decisive_tera_reason(ctx, e.target)) is not None:
                candidates.append(replace(e, terastallize=True, tera_reason=reason))
        if not candidates:
            return game
        with _as_terastallized(me, tera_type):
            model = self.turn_model(BattleContext(ctx.battle, ctx.weights))  # fresh caches, Tera types
            rows = np.array([[model.outcome(e, r) for r in game.replies] for e in candidates])
        static = np.array([static_value(e) for e in candidates])
        return Game(
            [*game.actions, *candidates],
            game.replies,
            np.vstack([game.payoff, rows + static[:, None]]),
            np.concatenate([game.static, static]),
        )


class SafeTeraSearchPlayer(TeraSearchPlayer):
    """``search_tera`` that also prices switch-ins against opponents who see
    the switch coming (``ANTICIPATE_SWITCH``)."""

    anticipate_switch = ANTICIPATE_SWITCH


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
