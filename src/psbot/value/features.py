"""Position features: a battle state as the value network sees it.

The search does not reach real battle states. After one simulated turn it has
a *hypothetical* position: these two Pokémon in front, with this much HP, or
one of them fainted. So the value network cannot read poke-env's battle
object (that only describes the present). Instead, every feature here is
computed from a ``Leaf`` (who is in front on each side, with what HP) plus
the parts of the battle the one-turn model does not change (benches, hazards,
screens, boosts, status, Tera).

The same function encodes the present (``PositionEncoder.now``) for training
and a hypothetical leaf for search, so the network is applied to exactly the
kind of input it was trained on. What a leaf leaves unchanged is a stated
approximation, not a hidden one: boosts, status and hazards stay as they are
now (the engine's own components still price moves that change them, see
``psbot.search.payoff.static_value``), and a Pokémon that switches in has no
boosts.

All features are from our side's point of view and lie roughly in [-1, 1].
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from poke_env.battle import Pokemon, SideCondition, Status

from psbot.search.payoff import TurnModel

_BOOSTS = ("atk", "def", "spa", "spd", "spe")
_SIDE = (
    (SideCondition.STEALTH_ROCK, 1),
    (SideCondition.SPIKES, 3),
    (SideCondition.TOXIC_SPIKES, 2),
    (SideCondition.STICKY_WEB, 1),
    (SideCondition.REFLECT, 1),
    (SideCondition.LIGHT_SCREEN, 1),
    (SideCondition.AURORA_VEIL, 1),
)
TEAM_SIZE = 6


def _side_names(prefix: str) -> list[str]:
    return [f"{prefix}.{c.name.lower()}" for c, _ in _SIDE]


FEATURE_NAMES: tuple[str, ...] = (
    # material
    "our_hp_total", "their_hp_total", "our_alive", "their_alive", "our_healthy", "their_healthy",
    "their_unrevealed",
    # the two Pokémon in front
    "our_active_present", "their_active_present", "our_active_hp", "their_active_hp",
    "dealt_share", "ko_chance", "taken_share", "kod_chance", "we_move_first", "duel",
    "our_best_answer", "their_best_answer",
    *[f"our_boost_{b}" for b in _BOOSTS], *[f"their_boost_{b}" for b in _BOOSTS],
    "our_active_asleep", "our_active_par", "our_active_brn", "our_active_psn",
    "their_active_asleep", "their_active_par", "their_active_brn", "their_active_psn",
    "our_bench_statused", "their_bench_statused",
    # field and resources
    *_side_names("our_side"), *_side_names("their_side"),
    "we_can_tera", "they_used_tera", "turn",
)  # fmt: skip
N_FEATURES = len(FEATURE_NAMES)


@dataclass(frozen=True)
class Leaf:
    """Who is in front after a turn, and with how much HP (0: it fainted)."""

    ours: Pokemon | None
    theirs: Pokemon | None
    our_hp: float
    their_hp: float


def _status_flags(mon: Pokemon | None) -> list[float]:
    status = mon.status if mon is not None else None
    return [
        float(status in (Status.SLP, Status.FRZ)),
        float(status == Status.PAR),
        float(status == Status.BRN),
        float(status in (Status.PSN, Status.TOX)),
    ]


def _side(conditions: dict[SideCondition, int]) -> list[float]:
    return [min(conditions.get(c, 0), cap) / cap for c, cap in _SIDE]


class PositionEncoder:
    """Encodes the present or a hypothetical leaf of one turn's search."""

    def __init__(self, model: TurnModel) -> None:
        self.model = model
        self.battle = model.battle
        self.ctx = model.ctx
        battle = self.battle
        self._fixed = np.asarray(
            [
                *_side(battle.side_conditions),
                *_side(battle.opponent_side_conditions),
                float(battle.can_tera),
                float(any(m.is_terastallized for m in battle.opponent_team.values())),
                min(battle.turn, 50) / 50,
            ],
            dtype=np.float32,
        )

    def now(self) -> npt.NDArray[np.float32]:
        me, opp = self.battle.active_pokemon, self.battle.opponent_active_pokemon
        return self.encode(Leaf(me, opp, me.current_hp_fraction if me else 0.0, opp.current_hp_fraction if opp else 0.0))

    @staticmethod
    def _hp(mon: Pokemon, leaf: Leaf, ours: bool) -> float:
        if mon is (leaf.ours if ours else leaf.theirs):
            return max(leaf.our_hp if ours else leaf.their_hp, 0.0)
        return 0.0 if mon.fainted else mon.current_hp_fraction

    def encode(self, leaf: Leaf) -> npt.NDArray[np.float32]:
        battle, model = self.battle, self.model
        ours_alive = leaf.ours is not None and leaf.our_hp > 0
        theirs_alive = leaf.theirs is not None and leaf.their_hp > 0
        mine = leaf.ours if ours_alive else None
        theirs = leaf.theirs if theirs_alive else None

        our_hps = [self._hp(m, leaf, True) for m in battle.team.values()]
        their_hps = [self._hp(m, leaf, False) for m in battle.opponent_team.values()]
        unrevealed = max(TEAM_SIZE - len(their_hps), 0)
        their_all = their_hps + [1.0] * unrevealed

        features: list[float] = [
            sum(our_hps) / TEAM_SIZE,
            sum(their_all) / TEAM_SIZE,
            sum(h > 0 for h in our_hps) / TEAM_SIZE,
            sum(h > 0 for h in their_all) / TEAM_SIZE,
            sum(h > 0.5 for h in our_hps) / TEAM_SIZE,
            sum(h > 0.5 for h in their_all) / TEAM_SIZE,
            unrevealed / TEAM_SIZE,
            float(mine is not None),
            float(theirs is not None),
            leaf.our_hp if mine is not None else 0.0,
            leaf.their_hp if theirs is not None else 0.0,
        ]

        if mine is not None and theirs is not None:
            attack, threat, first = model.matchup(mine, theirs)
            dealt = min(attack.mean_fraction, leaf.their_hp) * attack.accuracy
            taken = min(threat.expected, leaf.our_hp)
            features += [
                dealt / leaf.their_hp,
                attack.ko_probability(leaf.their_hp),
                taken / leaf.our_hp,
                threat.ko_probability(leaf.our_hp),
                float(first),
                model.duel(mine, theirs, leaf.our_hp, leaf.their_hp),
            ]
        else:
            features += [0.0] * 6

        # The best switch-in each side has against the other's Pokémon in front.
        our_bench = [m for m in battle.team.values() if m is not mine and self._hp(m, leaf, True) > 0]
        their_bench = [
            m for m in battle.opponent_team.values() if m is not theirs and self._hp(m, leaf, False) > 0
        ]
        features.append(
            max((model.duel(m, theirs, m.current_hp_fraction, leaf.their_hp) for m in our_bench), default=0.0)
            if theirs is not None
            else 0.0
        )
        features.append(
            max((-model.duel(mine, m, leaf.our_hp, m.current_hp_fraction) for m in their_bench), default=0.0)
            if mine is not None
            else 0.0
        )

        # Boosts only belong to a Pokémon that stayed in (switching clears them).
        for mon, current in ((mine, self.ctx.me), (theirs, self.ctx.opp)):
            kept = mon is not None and mon is current
            features += [(mon.boosts.get(b, 0) / 6 if kept else 0.0) for b in _BOOSTS]  # type: ignore[union-attr]
        features += _status_flags(mine) + _status_flags(theirs)
        features.append(sum(m.status is not None for m in our_bench) / TEAM_SIZE)
        features.append(sum(m.status is not None for m in their_bench) / TEAM_SIZE)

        return np.concatenate([np.asarray(features, dtype=np.float32), self._fixed])
