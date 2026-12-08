"""One turn of simultaneous choice, as a payoff matrix.

The heuristic engine scores each of our actions against one assumed reply:
the opponent stays in and hits us with its likely strongest move. People do
not oblige. They switch to a Pokémon that is immune to our obvious attack,
and the engine never sees it coming (Phase A: our moves into an immunity
double against ``switch_predictor``). Here the opponent's reply is a choice
too, and every pairing of the two choices is played out:

**Our actions:** the engine's legal actions (moves and switches).

**Their actions:** "attack" (their likely strongest move, weighted by the
move model, exactly the threat the engine uses) and "switch to X" for each
revealed, healthy Pokémon on their bench. Unrevealed Pokémon cannot be
modelled and are left out; status and setup replies are folded into
"attack" (the engine already prices our risk of them).

**One turn, in HP bars** (the engine's unit):

* both attack: who moves first decides whether the slower side's hit lands
  (it does not if the faster one knocks it out);
* one side switches: the incoming Pokémon takes the other side's attack
  (the one aimed at the Pokémon that left), plus entry hazards;
* knockouts are worth the engine's ``ko`` weight on top of the damage;
* then the next turn's exchange between whichever two Pokémon now face each
  other, weighted by ``continuation`` and by the chance both are still up.

**What the engine adds unchanged:** every score component this turn model
does not cover (status, setup, recovery, hazards, self-damage, the boosted-
foe terms, the sweep and endgame projection, the switching tempo cost) is
added to our row. The components the model replaces (damage, KO, damage
taken, matchup, entry, switch-in risk) are dropped, so nothing counts twice.

The result is a matrix with one row per action of ours and one column per
reply of theirs, solved by ``psbot.search.matrix``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from poke_env.battle import Move, MoveCategory, Pokemon, Status

from psbot.heuristics.context import BattleContext
from psbot.heuristics.damage import DamageEstimate, estimate_damage
from psbot.heuristics.engine import ActionEvaluation
from psbot.heuristics.mechanics import hazard_entry_fraction, moves_first
from psbot.heuristics.randbats import _move

# Engine components the turn model replaces; the rest are added to our row.
REPLACED_COMPONENTS = frozenset({"damage", "ko", "damage_taken", "matchup", "switch_in_risk", "entry"})
MIN_SWITCH_HP = 0.25  # an opposing bench Pokémon below this is not a switch-in candidate
MAX_OPP_SWITCHES = 4


@dataclass(frozen=True)
class Reply:
    """One of the opponent's options."""

    kind: str  # "attack" or "switch"
    mon: Pokemon  # the Pokémon on their side after it

    @property
    def label(self) -> str:
        return "attack" if self.kind == "attack" else f"switch {self.mon.species}"


@dataclass(frozen=True)
class Turn:
    """One pairing played forward. HP is in fractions of max HP; ``dealt`` and
    ``taken`` include entry hazards, which ``*_entry_hp`` has already removed."""

    ours: Pokemon  # in front of them after the turn
    theirs: Pokemon
    my_entry_hp: float
    their_entry_hp: float
    dealt: float
    taken: float
    p_we_faint: float
    p_they_faint: float


@dataclass(frozen=True)
class Game:
    actions: list[ActionEvaluation]
    replies: list[Reply]
    payoff: np.ndarray  # rows: actions, columns: replies
    static: np.ndarray  # the engine components added to each row


def status_act_probability(mon: Pokemon, move: Move) -> float:
    """Chance ``mon`` gets ``move`` off when nothing attacks it first: only
    its own status can stop it (the rules ``BattleContext.act_probability``
    uses, without the knockout)."""
    if mon.status == Status.PAR:
        return 0.75
    if mon.status == Status.FRZ:
        return 0.2
    if mon.status == Status.SLP and not move.sleep_usable:
        return 1 / 3
    return 1.0


def static_value(evaluation: ActionEvaluation) -> float:
    return sum(c.value for c in evaluation.components if c.name not in REPLACED_COMPONENTS)


class TurnModel:
    """Plays one turn forward for any (our action, their reply) pair."""

    def __init__(self, ctx: BattleContext, anticipate_switch: float = 0.0) -> None:
        self.ctx = ctx
        # Share of opponents assumed to see our switch coming and hit the
        # incoming Pokémon with their best move against it, instead of the
        # move aimed at the one leaving (0: the Phase C model, unchanged).
        self.anticipate_switch = anticipate_switch
        self.battle = ctx.battle
        # Either may be None (a fainted Pokémon not yet replaced): the matchup
        # and duel helpers still work for other pairs, but ``game`` needs both.
        self.me: Pokemon = ctx.me  # type: ignore[assignment]
        self.opp: Pokemon = ctx.opp  # type: ignore[assignment]
        self._matchup_cache: dict[tuple[int, int], tuple[DamageEstimate, DamageEstimate, bool]] = {}

    # ------------------------------------------------------------ pieces

    def replies(self) -> list[Reply]:
        bench = [
            m
            for m in self.battle.opponent_team.values()
            if not m.active and not m.fainted and m.current_hp_fraction >= MIN_SWITCH_HP
        ]
        if self.opp.must_recharge or self.battle.opponent_active_pokemon is None:
            bench = []  # a recharging (or trapped-by-recharge) Pokémon cannot switch
        bench.sort(key=lambda m: -m.current_hp_fraction)
        return [Reply("attack", self.opp)] + [Reply("switch", m) for m in bench[:MAX_OPP_SWITCHES]]

    def our_hit(self, attacker: Pokemon, defender: Pokemon, move: Move) -> DamageEstimate:
        if move.category == MoveCategory.STATUS:
            return DamageEstimate()
        if attacker is self.me and defender is self.opp:
            return self.ctx.damage(attacker, move)  # includes the engine's refinements
        return estimate_damage(self.battle, attacker, defender, move)

    def their_hit(self, target: Pokemon) -> DamageEstimate:
        """Their attack, chosen against our active Pokémon, landing on ``target``."""
        aimed = self.ctx.threat(self.me)
        if target is self.me:
            return aimed.damage
        own_best = self.ctx.threat(target).damage
        if aimed.move_id is None:
            return own_best.scaled(0.0)
        hit = estimate_damage(self.battle, self.opp, target, _move(aimed.move_id))
        # They may not have the move they would aim at us; then their best against the newcomer.
        p = aimed.probability
        landed = DamageEstimate(
            p * hit.min_fraction + (1 - p) * own_best.min_fraction,
            p * hit.max_fraction + (1 - p) * own_best.max_fraction,
            p * hit.accuracy + (1 - p) * own_best.accuracy,
        ) if p < 1 else hit
        q = self.anticipate_switch
        if q <= 0 or own_best.expected <= landed.expected:
            return landed
        return DamageEstimate(
            (1 - q) * landed.min_fraction + q * own_best.min_fraction,
            (1 - q) * landed.max_fraction + q * own_best.max_fraction,
            (1 - q) * landed.accuracy + q * own_best.accuracy,
        )

    def matchup(self, mine: Pokemon, theirs: Pokemon) -> tuple[DamageEstimate, DamageEstimate, bool]:
        """(our best hit on them, their likely hit on us, we move first), independent of HP."""
        key = (id(mine), id(theirs))
        if key not in self._matchup_cache:
            moves = list(self.battle.available_moves) if mine is self.me else list(mine.moves.values())
            best_move, attack = None, DamageEstimate()
            for move in moves:
                estimate = self.our_hit(mine, theirs, move)
                if estimate.expected > attack.expected:
                    best_move, attack = move, estimate
            # The engine's cached threat for their active Pokémon; the move model for their bench.
            threat = self.ctx.threat(mine) if theirs is self.opp else self.ctx._modelled_threat(theirs, mine)
            first = moves_first(self.battle, mine, theirs, priority=best_move.priority if best_move else 0)
            self._matchup_cache[key] = (attack, threat.damage, first)
        return self._matchup_cache[key]

    def duel(self, mine: Pokemon, theirs: Pokemon, my_hp: float, their_hp: float) -> float:
        """Next turn's expected exchange (dealt minus taken) between two Pokémon."""
        if my_hp <= 0 or their_hp <= 0:
            return 0.0
        attack, threat, first = self.matchup(mine, theirs)
        dealt = min(attack.mean_fraction, their_hp) * attack.accuracy
        taken = min(threat.expected, my_hp)
        if first:
            return dealt - taken * (1 - attack.ko_probability(their_hp))
        return dealt * (1 - threat.ko_probability(my_hp)) - taken

    # ------------------------------------------------------------ one turn

    def turn(self, action: ActionEvaluation, reply: Reply) -> Turn:
        """Play one pairing forward (excluding static components)."""
        ours = self.me if action.kind == "move" else action.target
        assert isinstance(ours, Pokemon)
        theirs = reply.mon
        my_hp, their_hp = ours.current_hp_fraction, theirs.current_hp_fraction
        dealt = taken = 0.0
        p_we_faint = p_they_faint = 0.0

        if action.kind == "switch":
            hazards = min(hazard_entry_fraction(self.battle, ours), my_hp)
            taken += hazards
            my_hp -= hazards
        if reply.kind == "switch":
            hazards = min(hazard_entry_fraction(self.battle, theirs), their_hp)
            dealt += hazards
            their_hp -= hazards
        my_entry_hp, their_entry_hp = my_hp, their_hp

        our_move = action.target if action.kind == "move" else None
        hit = self.our_hit(self.me, theirs, our_move) if isinstance(our_move, Move) else DamageEstimate()
        if not isinstance(our_move, Move):
            act = 0.0
        elif reply.kind == "attack":
            act = self.ctx.act_probability(our_move)  # includes being knocked out first
        else:
            act = status_act_probability(self.me, our_move)  # nobody attacks us this turn
        their = self.their_hit(ours) if reply.kind == "attack" else DamageEstimate()

        if reply.kind == "attack" and isinstance(our_move, Move):
            # Both act: the order decides whose hit can be prevented by a knockout.
            first = self.ctx.outspeeds(self.me, our_move.priority)
            p_ko = hit.ko_probability(their_hp)
            p_kod = their.ko_probability(my_hp)
            if first:
                dealt += min(hit.mean_fraction, their_hp) * hit.accuracy
                taken += min(their.expected, my_hp) * (1 - p_ko)
                p_they_faint, p_we_faint = p_ko, p_kod * (1 - p_ko)
            else:
                # act_probability already discounts our move for being knocked out first.
                dealt += min(hit.mean_fraction, their_hp) * hit.accuracy * act
                taken += min(their.expected, my_hp)
                p_we_faint, p_they_faint = p_kod, p_ko * act
        else:
            # At most one side attacks: it hits whoever is now in front of it.
            if isinstance(our_move, Move):
                dealt += min(hit.mean_fraction, their_hp) * hit.accuracy * act
                p_they_faint = hit.ko_probability(their_hp) * act
            if reply.kind == "attack":
                taken += min(their.expected, my_hp)
                p_we_faint = their.ko_probability(my_hp)
        return Turn(ours, theirs, my_entry_hp, their_entry_hp, dealt, taken, p_we_faint, p_they_faint)

    def outcome(self, action: ActionEvaluation, reply: Reply) -> float:
        """Our payoff, in HP bars, for this pairing (excluding static components)."""
        w = self.ctx.weights
        t = self.turn(action, reply)
        value = w.damage * t.dealt - w.damage_taken * t.taken + w.ko * (t.p_they_faint - t.p_we_faint)
        # ``taken`` and ``dealt`` already include entry hazards.
        after_mine = max(t.ours.current_hp_fraction - t.taken, 0.0)
        after_theirs = max(t.theirs.current_hp_fraction - t.dealt, 0.0)
        alive = (1 - t.p_we_faint) * (1 - t.p_they_faint)
        value += w.continuation * alive * self.duel(t.ours, t.theirs, after_mine, after_theirs)
        return value

    def game(self, actions: list[ActionEvaluation]) -> Game:
        if self.ctx.me is None or self.ctx.opp is None:
            raise ValueError("needs an active Pokémon on both sides")
        replies = self.replies()
        static = np.array([static_value(a) for a in actions])
        payoff = np.array([[self.outcome(a, r) for r in replies] for a in actions]) + static[:, None]
        return Game(actions, replies, payoff, static)
