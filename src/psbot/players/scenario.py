"""Sparring partners that play the way people beat the bot.

The Phase 7 evaluation found that bot opponents almost never set up (a setup
sweeper in under 3% of battles, against 5 of 11 human battles) and never
switch in anticipation of our attack, which is where most of our moves into an
immunity come from. These two players exaggerate exactly those habits, so the
evaluation can measure how the agents cope with them.

Both are the baseline heuristic agent with one habit added on top. They are
reasonable players with a style, not traps: everything they do not override
is the baseline engine's choice.

* ``SetupSweeperPlayer`` boosts whenever it is not in real danger, and on a
  free switch sends in a Pokémon that can boost safely.
* ``SwitchPredictorPlayer`` guesses our attack (the most damaging move our
  active Pokémon has against theirs) and, when that hit would hurt, switches
  to a Pokémon that is immune to it or barely scratched by it.
"""

from __future__ import annotations

import logging
from typing import Any

from poke_env.battle import AbstractBattle, Move, MoveCategory, Pokemon, Target
from poke_env.player import BattleOrder

from psbot.heuristics.context import BattleContext
from psbot.heuristics.damage import estimate_damage
from psbot.heuristics.randbats import _move
from psbot.players.heuristic import HeuristicPlayer

logger = logging.getLogger(__name__)

OFFENSIVE_STATS = ("atk", "spa", "spe")
MAX_STAGE = {"atk": 4, "spa": 4, "spe": 2}  # stop boosting a stat at this stage
SETUP_SAFE_FRACTION = 0.5  # boost if the expected hit is under this share of our HP...
SETUP_MAX_KO_CHANCE = 0.2  # ...and the chance it knocks us out is under this
PREDICT_DANGER = 0.5  # predict a switch only if their hit would cost this share of our HP
PREDICT_MAX_TAKEN = 0.15  # a switch-in must take at most this share of its HP from it
PREDICT_MIN_HP = 0.5  # and have at least this much HP


def setup_moves(mon: Pokemon, moves: list[Move] | None = None) -> list[Move]:
    """Moves that raise one of ``mon``'s own offensive stats."""
    candidates = moves if moves is not None else list(mon.moves.values())
    return [
        m
        for m in candidates
        if m.category == MoveCategory.STATUS
        and m.target == Target.SELF
        and m.boosts
        and any(m.boosts.get(stat, 0) > 0 for stat in OFFENSIVE_STATS)
    ]


def useful_stages(mon: Pokemon, move: Move) -> int:
    """Offensive boost stages ``move`` would still add before the caps."""
    return sum(
        max(0, min(move.boosts.get(stat, 0), MAX_STAGE[stat] - mon.boosts.get(stat, 0)))
        for stat in OFFENSIVE_STATS
    )


def safe_to_setup(ctx: BattleContext, mon: Pokemon, hp: float) -> bool:
    threat = ctx.threat(mon).damage
    return threat.expected < SETUP_SAFE_FRACTION * hp and threat.ko_probability(hp) < SETUP_MAX_KO_CHANCE


def setup_choice(ctx: BattleContext) -> Move | Pokemon | None:
    """The setup sweeper's action, or None to play the baseline's."""
    battle = ctx.battle
    if ctx.opp is None:
        return None
    if ctx.free_switch:
        options = [
            (ctx.threat(mon).damage.expected / mon.current_hp_fraction, mon.species, mon)
            for mon in battle.available_switches
            if mon.current_hp_fraction > 0
            and any(useful_stages(mon, m) for m in setup_moves(mon))
            and safe_to_setup(ctx, mon, mon.current_hp_fraction)
        ]
        return min(options)[2] if options else None
    me = ctx.me
    if me is None or not safe_to_setup(ctx, me, ctx.my_hp):
        return None
    options = [(useful_stages(me, m), m.id, m) for m in setup_moves(me, list(battle.available_moves))]
    options = [o for o in options if o[0] > 0]
    return max(options)[2] if options else None


def predicted_switch(ctx: BattleContext) -> Pokemon | None:
    """The switch-predictor's switch, or None to play the baseline's.

    From this player's side, ``ctx.threat(me)`` is the most damaging move the
    opponent is likely to have against our active Pokémon: that is the attack
    it predicts, and the one it switches to absorb.
    """
    battle, me, opp = ctx.battle, ctx.me, ctx.opp
    if ctx.free_switch or me is None or opp is None or me.first_turn:
        return None  # first_turn: no switching straight back out (no ping-pong)
    threat = ctx.threat(me)
    if threat.move_id is None or threat.damage.expected < PREDICT_DANGER * ctx.my_hp:
        return None
    move = _move(threat.move_id)
    best: tuple[float, str, Pokemon] | None = None
    for mon in battle.available_switches:
        if mon.current_hp_fraction < PREDICT_MIN_HP:
            continue
        taken = estimate_damage(battle, opp, mon, move).expected
        if taken > PREDICT_MAX_TAKEN:
            continue
        option = (ctx.exchange(mon) - taken, mon.species, mon)
        if best is None or option > best:
            best = option
    return best[2] if best else None


class _StylePlayer(HeuristicPlayer):
    """Baseline heuristic agent with one overriding habit."""

    style = "style"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.n_style_decisions = 0  # how often the habit, not the engine, decided

    def habit(self, ctx: BattleContext) -> Move | Pokemon | None:
        raise NotImplementedError

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        try:
            choice = self.habit(BattleContext(battle, self.engine.weights))
        except Exception:  # the habit is optional; the engine always has an answer
            logger.exception("%s habit failed on turn %s", self.style, battle.turn)
            choice = None
        if choice is None:
            return super().choose_move(battle)
        self.n_decisions += 1
        self.n_style_decisions += 1
        return self.create_order(choice)


class SetupSweeperPlayer(_StylePlayer):
    style = "setup"

    def habit(self, ctx: BattleContext) -> Move | Pokemon | None:
        return setup_choice(ctx)


class SwitchPredictorPlayer(_StylePlayer):
    style = "switch-predict"

    def habit(self, ctx: BattleContext) -> Move | Pokemon | None:
        return predicted_switch(ctx)
