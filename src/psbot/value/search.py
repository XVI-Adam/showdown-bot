"""The one-turn search with the value network at its leaves.

Phase C scored each (our action, their reply) pairing with hand-made terms:
damage dealt minus taken, a knockout bonus and next turn's exchange. Here the
same turn is played forward by the same model (``TurnModel.turn``), and the
position it ends in is scored by the value network instead.

A turn ends in one of three positions: neither Pokémon in front fainted, ours
did, or theirs did (the turn model never has both faint: whoever moves first
and knocks out is not hit back). Each is encoded and evaluated; the entry is

    scale * (sum over the three of P(position) * V(position) - V(now))

``V(now)`` is the same for every entry, so it changes no decision; it keeps
the numbers readable as "change in win probability, in HP-bar units".
``scale`` converts win probability to the engine's unit so the components the
turn model does not cover (status, setup, hazards, recovery...) are added
exactly as in Phase C.

**Local exchange rate** (``local_rate=True``, agent ``search_value_local``).
With one global ``scale``, the kept engine components cost the same in every
position, while the network's value of damage shrinks as a game becomes
decided: setup then outweighs attacking. Here the static components are
multiplied by the network's local value of one HP bar of damage to their
Pokémon in front, in engine units (``local_rate``): a setup move counts for
what the damage it replaces is worth *in this position*.

HP in the no-faint position is the expected HP *given survival*: the turn
model's ``taken`` averages over the knockout case too (where the damage is
all the remaining HP), so that part is removed first.
"""

from __future__ import annotations

import numpy as np

from psbot.heuristics.engine import ActionEvaluation
from psbot.search.payoff import Game, Turn, TurnModel, static_value
from psbot.value.features import Leaf, PositionEncoder
from psbot.value.net import ValueNet


def survived_hp(entry_hp: float, hit: float, p_faint: float) -> float:
    """Expected HP after the hit, given the Pokémon did not faint.

    ``hit`` is the expected damage including knockouts, where the damage is
    ``entry_hp``: E[hit] = p * entry_hp + (1 - p) * E[hit | survived].
    """
    if entry_hp <= 0:
        return 0.0
    if p_faint >= 1:
        return min(0.01, entry_hp)
    conditional = (hit - p_faint * entry_hp) / (1 - p_faint)
    conditional = min(max(conditional, 0.0), entry_hp * 0.99)
    return entry_hp - conditional


def leaves(turn: Turn) -> list[tuple[float, Leaf]]:
    """(probability, position) for the three ways the turn can end."""
    hazards_ours = turn.ours.current_hp_fraction - turn.my_entry_hp
    hazards_theirs = turn.theirs.current_hp_fraction - turn.their_entry_hp
    hit_ours, hit_theirs = turn.taken - hazards_ours, turn.dealt - hazards_theirs
    p_we, p_they = turn.p_we_faint, turn.p_they_faint
    if turn.my_entry_hp <= 0:
        p_we = 1.0
    if turn.their_entry_hp <= 0:
        p_they = 1.0
    total = p_we + p_they
    if total > 1:  # only reachable through a hazard knockout; keep it a distribution
        p_we, p_they = p_we / total, p_they / total
    our_hp = survived_hp(turn.my_entry_hp, hit_ours, turn.p_we_faint)
    their_hp = survived_hp(turn.their_entry_hp, hit_theirs, turn.p_they_faint)
    out = [
        (1 - p_we - p_they, Leaf(turn.ours, turn.theirs, our_hp, their_hp)),
        (p_we, Leaf(turn.ours, turn.theirs, 0.0, their_hp)),
        (p_they, Leaf(turn.ours, turn.theirs, our_hp, 0.0)),
    ]
    return [(p, leaf) for p, leaf in out if p > 1e-9]


RATE_BOUNDS = (0.1, 3.0)  # engine units per HP bar; the global rate is 1 by construction
RATE_DELTA = 0.1


class ValueTurnModel(TurnModel):
    """``TurnModel`` whose ``game`` scores leaves with the value network."""

    def __init__(self, ctx, net: ValueNet, local_rate: bool = False) -> None:  # type: ignore[no-untyped-def]
        super().__init__(ctx)
        self.net = net
        self.encoder = PositionEncoder(self)
        self.local_rate = local_rate
        self.last_rate = 1.0

    def exchange_rate(self) -> float:
        """Engine units of one HP bar of damage to their Pokémon in front,
        here: ``scale`` times the slope of V in their active HP (a central
        difference of ``RATE_DELTA`` within [0.01, 1]), clipped to
        ``RATE_BOUNDS``. ``scale`` was measured so that this averages about 1
        (that measurement held the matchup features fixed; this one
        re-encodes the leaf, so not exactly)."""
        me, opp = self.ctx.me, self.ctx.opp
        hp = opp.current_hp_fraction
        lo, hi = max(hp - RATE_DELTA, 0.01), min(hp + RATE_DELTA, 1.0)
        if hi - lo < 1e-6:
            return 1.0
        our_hp = me.current_hp_fraction
        v_lo, v_hi = self.net.predict(
            np.stack([self.encoder.encode(Leaf(me, opp, our_hp, lo)), self.encoder.encode(Leaf(me, opp, our_hp, hi))])
        )
        rate = self.net.scale * float(v_lo - v_hi) / (hi - lo)
        return float(np.clip(rate, *RATE_BOUNDS))

    def game(self, actions: list[ActionEvaluation]) -> Game:
        if self.ctx.me is None or self.ctx.opp is None:
            raise ValueError("needs an active Pokémon on both sides")
        replies = self.replies()
        static = np.array([static_value(a) for a in actions])
        rows, probs, cells = [self.encoder.now()], [], []
        for i, action in enumerate(actions):
            for j, reply in enumerate(replies):
                for p, leaf in leaves(self.turn(action, reply)):
                    rows.append(self.encoder.encode(leaf))
                    probs.append(p)
                    cells.append((i, j))
        values = self.net.predict(np.stack(rows))
        now, leaf_values = values[0], values[1:]
        expected = np.zeros((len(actions), len(replies)))
        for (i, j), p, v in zip(cells, probs, leaf_values):
            expected[i, j] += p * v
        rate = self.exchange_rate() if self.local_rate else 1.0
        self.last_rate = rate
        static = rate * static
        payoff = self.net.scale * (expected - now) + static[:, None]
        return Game(actions, replies, payoff, static)
