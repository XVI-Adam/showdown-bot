"""The heuristic decision engine: score every legal action, rank them."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Literal, Sequence

from poke_env.battle import AbstractBattle, Move, MoveCategory, Pokemon, PokemonType
from poke_env.data import GenData

from psbot.heuristics.context import BattleContext, HeuristicWeights
from psbot.heuristics.mechanics import own_tera_type
from psbot.heuristics.randbats import GEN
from psbot.heuristics.scorers import (
    DEFAULT_MOVE_SCORERS,
    DEFAULT_SWITCH_SCORERS,
    MoveScorer,
    ScoreComponent,
    SwitchScorer,
)


@dataclass(frozen=True)
class ActionEvaluation:
    """A legal action, its score, and the components that produced it."""

    kind: Literal["move", "switch"]
    target: Move | Pokemon
    components: tuple[ScoreComponent, ...]
    terastallize: bool = False
    tera_reason: str | None = None

    @property
    def total(self) -> float:
        return sum(c.value for c in self.components)

    @property
    def label(self) -> str:
        name = self.target.id if isinstance(self.target, Move) else self.target.species
        return f"{self.kind} {name}" + (" +tera" if self.terastallize else "")

    def reasons(self) -> list[str]:
        """Human-readable justification, largest contributions first."""
        ordered = sorted(self.components, key=lambda c: abs(c.value), reverse=True)
        lines = [str(c) for c in ordered]
        if self.tera_reason:
            lines.append(f"tera ({self.tera_reason})")
        return lines


def terastallize_reason(ctx: BattleContext, move: Move) -> str | None:
    """Why to Terastallize with ``move`` now, or None to keep it in reserve.

    Deliberately simple and offensive-only: use Tera when it powers up the
    attack we already chose, the attack would not KO anyway, and the new type
    is not weak to the opponent's own types.
    """
    me, opp = ctx.me, ctx.opp
    if not ctx.battle.can_tera or me is None or opp is None:
        return None
    tera_type = own_tera_type(ctx.battle, me)
    if tera_type is None:
        return None
    if move.category == MoveCategory.STATUS:
        return None
    estimate = ctx.damage(me, move)
    if estimate.max_fraction <= 0 or estimate.ko_probability(ctx.opp_hp) >= 0.9:
        return None
    if move.type != tera_type and move.id != "terablast":
        return None
    chart = GenData.from_gen(GEN).type_chart
    for opp_type in opp.types:
        if opp_type is not None and opp_type.damage_multiplier(tera_type, type_chart=chart) > 1:
            return None
    return f"Tera {tera_type.name.title()} powers up {move.id}"


# Decisive Tera: the thresholds are first guesses, not tuned.
TERA_KO_BEFORE = 0.5  # offensive: our KO chance without Tera is below this...
TERA_KO_AFTER = 0.8  # ...and at least this with it
TERA_THREAT_BEFORE = 0.5  # defensive: their KO chance on us is at least this...
TERA_THREAT_AFTER = 0.2  # ...and at most this after Terastallizing


@contextmanager
def _as_terastallized(mon: Pokemon, tera_type: PokemonType) -> Iterator[None]:
    """Treat ``mon`` as Terastallized for the duration (types, STAB), then
    restore it exactly. The damage calculator reads these two fields."""
    saved = (mon._terastallized, mon._terastallized_type)
    mon._terastallized, mon._terastallized_type = True, tera_type
    try:
        yield
    finally:
        mon._terastallized, mon._terastallized_type = saved


def decisive_tera_reason(ctx: BattleContext, move: Move) -> str | None:
    """Terastallize only when it changes the outcome of this turn.

    Tera is once per battle, so using it on the first attack it powers up
    (``terastallize_reason``) spends it on turn 1 for a little extra damage.
    Here it is used when, with ``move``:

    * **offence:** our KO chance on their Pokémon goes from below
      ``TERA_KO_BEFORE`` to at least ``TERA_KO_AFTER``; or
    * **defence:** their KO chance on us (their likely best hit, as the
      engine already models it) goes from at least ``TERA_THREAT_BEFORE`` to
      at most ``TERA_THREAT_AFTER``.

    Otherwise Tera is kept for later. Both sides are recomputed by the same
    damage calculator with our Pokémon's types and STAB as Terastallized.
    """
    me, opp = ctx.me, ctx.opp
    if not ctx.battle.can_tera or me is None or opp is None:
        return None
    tera_type = own_tera_type(ctx.battle, me)
    if tera_type is None or tera_type == PokemonType.STELLAR:
        return None  # Stellar keeps the original types; not modelled here
    ko_before = ctx.damage(me, move).ko_probability(ctx.opp_hp)
    threat_before = ctx.threat(me).damage.ko_probability(ctx.my_hp)
    with _as_terastallized(me, tera_type):
        after = BattleContext(ctx.battle, ctx.weights)  # fresh caches
        ko_after = after.damage(me, move).ko_probability(ctx.opp_hp)
        threat_after = after.threat(me).damage.ko_probability(ctx.my_hp)
    name = tera_type.name.title()
    if ko_before < TERA_KO_BEFORE and ko_after >= TERA_KO_AFTER:
        return f"Tera {name}: {move.id} KO chance {ko_before:.0%} -> {ko_after:.0%}"
    if threat_before >= TERA_THREAT_BEFORE and threat_after <= TERA_THREAT_AFTER:
        return f"Tera {name}: their KO chance on us {threat_before:.0%} -> {threat_after:.0%}"
    return None


class HeuristicEngine:
    """Scores legal actions with a configurable list of scoring components."""

    def __init__(
        self,
        weights: HeuristicWeights | None = None,
        move_scorers: Sequence[MoveScorer] = DEFAULT_MOVE_SCORERS,
        switch_scorers: Sequence[SwitchScorer] = DEFAULT_SWITCH_SCORERS,
    ) -> None:
        self.weights = weights or HeuristicWeights()
        self.move_scorers = tuple(move_scorers)
        self.switch_scorers = tuple(switch_scorers)

    def evaluate(
        self, battle: AbstractBattle, ctx: BattleContext | None = None
    ) -> list[ActionEvaluation]:
        """Return every legal action, best first. Empty if there is none.

        Pass ``ctx`` to reuse an existing analysis of this turn (and its caches).
        """
        legal: list[Move | Pokemon] = [*battle.available_moves, *battle.available_switches]
        if len(legal) == 1:
            # Nothing to decide (e.g. the "recharge" turn after Hyper Beam, whose
            # pseudo-move carries no move data to score).
            only = legal[0]
            kind = "move" if isinstance(only, Move) else "switch"
            forced = ScoreComponent("forced", 0.0, "only legal action")
            return [ActionEvaluation(kind, only, (forced,))]

        ctx = ctx or BattleContext(battle, self.weights)
        evaluations: list[ActionEvaluation] = []

        for move in battle.available_moves:
            components = tuple(c for s in self.move_scorers if (c := s(ctx, move)) is not None)
            evaluations.append(ActionEvaluation("move", move, components))

        for mon in battle.available_switches:
            components = tuple(c for s in self.switch_scorers if (c := s(ctx, mon)) is not None)
            evaluations.append(ActionEvaluation("switch", mon, components))

        evaluations.sort(key=lambda e: e.total, reverse=True)

        if evaluations and evaluations[0].kind == "move":
            best = evaluations[0]
            assert isinstance(best.target, Move)
            rule = decisive_tera_reason if self.weights.tera_decisive else terastallize_reason
            reason = rule(ctx, best.target)
            if reason is not None:
                evaluations[0] = ActionEvaluation(
                    best.kind, best.target, best.components, terastallize=True, tera_reason=reason
                )
        return evaluations
