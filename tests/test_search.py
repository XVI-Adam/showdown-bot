"""Phase C: the matrix-game solver and the one-turn payoff model."""

import numpy as np
import pytest
from factories import make_battle, make_mon
from poke_env.battle import SideCondition

from psbot.heuristics.context import BattleContext, v3_weights
from psbot.heuristics.engine import ActionEvaluation, HeuristicEngine
from psbot.heuristics.mechanics import hazard_entry_fraction
from psbot.heuristics.scorers import ScoreComponent
from psbot.search.matrix import solve
from psbot.search.payoff import Reply, TurnModel, static_value

V3 = v3_weights()

# ------------------------------------------------------------ solver


def test_rock_paper_scissors_is_uniform_with_value_zero() -> None:
    s = solve(np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]))
    assert s.row == pytest.approx([1 / 3] * 3, abs=0.01)
    assert s.value == pytest.approx(0.0, abs=0.01)
    assert s.exploitability < 0.01


def test_dominant_action_is_played_purely() -> None:
    s = solve(np.array([[3, 2], [1, 0]]))
    assert s.row == pytest.approx([1, 0], abs=0.01)
    assert s.col == pytest.approx([0, 1], abs=0.01)
    assert s.value == pytest.approx(2.0, abs=0.01)


def test_attack_or_switch_dilemma_matches_the_closed_form() -> None:
    # Attack pays 0.6 if they stay, -0.3 if they switch; the safe play 0.1 / 0.2.
    # Indifference: 0.6x + 0.1(1-x) = -0.3x + 0.2(1-x)  ->  x = 0.1, value 0.15.
    s = solve(np.array([[0.6, -0.3], [0.1, 0.2]]))
    assert s.row == pytest.approx([0.1, 0.9], abs=0.01)
    assert s.value == pytest.approx(0.15, abs=0.005)


def test_solver_rejects_an_empty_matrix() -> None:
    with pytest.raises(ValueError):
        solve(np.zeros((0, 2)))


# ------------------------------------------------------------ payoff model


def _game_setup(our_bench=(), opp_bench=(), hazards_on_us=False):
    me = make_mon("garchomp", ["earthquake", "dragonclaw", "stoneedge", "swordsdance"])
    opp = make_mon("heatran", ["magmastorm", "earthpower"], own=False)
    battle = make_battle(me, opp, bench=list(our_bench), opp_bench=list(opp_bench))
    if hazards_on_us:
        battle._side_conditions[SideCondition.STEALTH_ROCK] = 1
    ctx = BattleContext(battle, V3)
    return battle, ctx, TurnModel(ctx), HeuristicEngine(V3).evaluate(battle, ctx)


def _action(evaluations, label):
    return next(e for e in evaluations if e.label == label)


def test_replies_are_attack_plus_revealed_healthy_bench() -> None:
    corviknight = make_mon("corviknight", ["bravebird"], own=False)
    weak = make_mon("skarmory", ["bravebird"], own=False, hp=0.1)
    _, _, model, _ = _game_setup(opp_bench=[corviknight, weak])
    assert [r.label for r in model.replies()] == ["attack", "switch corviknight"]


def test_switching_to_an_immunity_punishes_our_earthquake() -> None:
    corviknight = make_mon("corviknight", ["bravebird", "roost"], own=False)
    _, _, model, evaluations = _game_setup(opp_bench=[corviknight])
    earthquake = _action(evaluations, "move earthquake")
    stay, switch = model.replies()
    # Earthquake crushes Heatran but does nothing to the immune Corviknight.
    assert model.outcome(earthquake, stay) > model.outcome(earthquake, switch) + 0.5


def test_hazards_on_our_switch_in_count_once() -> None:
    skarmory = make_mon("skarmory", ["bravebird"])
    corviknight = make_mon("corviknight", ["bravebird"], own=False)
    battle, ctx, model, evaluations = _game_setup(our_bench=[skarmory], opp_bench=[corviknight], hazards_on_us=True)
    action = _action(evaluations, "switch skarmory")
    reply = Reply("switch", corviknight)
    rocks = hazard_entry_fraction(battle, skarmory)
    assert rocks > 0
    expected = -rocks + V3.continuation * model.duel(skarmory, corviknight, 1.0 - rocks, 1.0)
    assert model.outcome(action, reply) == pytest.approx(expected)


def test_static_value_keeps_only_what_the_turn_model_does_not_cover() -> None:
    evaluation = ActionEvaluation("move", None, (  # type: ignore[arg-type]
        ScoreComponent("damage", 0.5, ""), ScoreComponent("ko", 0.3, ""),
        ScoreComponent("status", 0.2, ""), ScoreComponent("boosted_foe", -0.1, ""),
    ))  # fmt: skip
    assert static_value(evaluation) == pytest.approx(0.1)


def test_game_shapes_and_adds_static_values() -> None:
    corviknight = make_mon("corviknight", ["bravebird"], own=False)
    _, _, model, evaluations = _game_setup(opp_bench=[corviknight])
    game = model.game(evaluations)
    assert game.payoff.shape == (len(evaluations), 2)
    row = 0
    raw = [model.outcome(evaluations[row], r) for r in game.replies]
    assert game.payoff[row] == pytest.approx(np.array(raw) + game.static[row])


# ------------------------------------------------------------ choosing from the matrix


def _player(mode: str):
    from psbot.players.search import SearchPlayer

    player = SearchPlayer.__new__(SearchPlayer)  # no server connection needed for _pick
    player.mode, player.attack_prior, player.n_mixed = mode, 0.85, 0
    import random

    player.rng = random.Random(0)
    return player


def test_attack_only_is_the_best_response_to_the_first_column() -> None:
    payoff = np.array([[0.6, -0.3], [0.1, 0.2]])
    assert _player("attack_only")._pick(payoff, np.array([0.1, 0.9])) == 0


def test_prior_weighs_switches_and_argmax_follows_the_equilibrium() -> None:
    payoff = np.array([[0.6, -0.3], [0.1, 0.2]])
    assert _player("prior")._pick(payoff, np.array([0.5, 0.5])) == 0  # 0.465 vs 0.115
    assert _player("nash_argmax")._pick(payoff, np.array([0.1, 0.9])) == 1


def test_nash_drops_tiny_weights_before_sampling() -> None:
    picks = {_player("nash")._pick(np.zeros((3, 2)), np.array([0.97, 0.02, 0.01])) for _ in range(20)}
    assert picks == {0}


def test_unknown_mode_is_rejected() -> None:
    from psbot.players.search import SearchPlayer

    with pytest.raises(ValueError):
        SearchPlayer(mode="greedy", start_listening=False)


# ------------------------------------------------------------ search_tera


def _tera_game(battle, safe: bool = False):
    from psbot.heuristics.context import v3_tera_weights
    from psbot.players.search import SafeTeraSearchPlayer, TeraSearchPlayer

    cls = SafeTeraSearchPlayer if safe else TeraSearchPlayer
    player = cls.__new__(cls)  # build_game needs no server connection
    ctx = BattleContext(battle, v3_tera_weights())
    evaluations = HeuristicEngine(v3_tera_weights()).evaluate(battle, ctx)
    return player.build_game(ctx, evaluations)


def test_search_tera_adds_a_row_only_for_a_decisive_tera() -> None:
    from poke_env.battle import PokemonType

    me = make_mon("charizard", ["flamethrower", "roost"], tera_type=PokemonType.FIRE)
    snorlax = make_mon("snorlax", ["bodyslam", "curse", "rest", "sleeptalk"], own=False, hp=0.13)
    game = _tera_game(make_battle(me, snorlax, can_tera=True))
    labels = [a.label for a in game.actions]
    assert "move flamethrower +tera" in labels and "move flamethrower" in labels
    assert game.payoff.shape == (len(labels), len(game.replies))
    tera, plain = labels.index("move flamethrower +tera"), labels.index("move flamethrower")
    assert game.payoff[tera, 0] > game.payoff[plain, 0]  # the KO is worth it
    assert not me.is_terastallized  # restored after the Tera rows

    blissey = make_mon("blissey", ["seismictoss", "softboiled", "toxic", "stealthrock"], own=False)
    me2 = make_mon("charizard", ["flamethrower", "airslash"], tera_type=PokemonType.FIRE)
    game = _tera_game(make_battle(me2, blissey, can_tera=True))
    assert not any(a.terastallize for a in game.actions)  # extra damage only: Tera kept


def test_search_tera_defensive_row_takes_less() -> None:
    from poke_env.battle import PokemonType

    me = make_mon("charizard", ["flamethrower", "airslash", "earthquake"], tera_type=PokemonType.GROUND, hp=0.8)
    ttar = make_mon("tyranitar", ["stoneedge", "crunch", "earthquake", "stealthrock"], own=False)
    game = _tera_game(make_battle(me, ttar, can_tera=True))
    rows = {a.label: k for k, a in enumerate(game.actions)}
    tera = [label for label in rows if label.endswith("+tera")]
    assert tera
    plain = tera[0].removesuffix(" +tera")
    assert game.payoff[rows[tera[0]], 0] > game.payoff[rows[plain], 0]


def test_no_tera_rows_once_tera_is_used() -> None:
    from poke_env.battle import PokemonType

    me = make_mon("charizard", ["flamethrower", "roost"], tera_type=PokemonType.FIRE)
    snorlax = make_mon("snorlax", ["bodyslam", "curse"], own=False, hp=0.13)
    game = _tera_game(make_battle(me, snorlax, can_tera=False))
    assert not any(a.terastallize for a in game.actions)


def test_anticipated_switch_makes_a_bad_switch_in_costlier() -> None:
    # Heatran's move aimed at Garchomp barely scratches Corviknight; its best
    # move against Corviknight (a Fire move) does far more. With a share of
    # opponents anticipating the switch, the switch-in is charged for it.
    corviknight = make_mon("corviknight", ["bravebird", "roost"])
    _, ctx, plain, evaluations = _game_setup(our_bench=[corviknight])
    switch = _action(evaluations, "switch corviknight")
    attack = plain.replies()[0]
    wary = TurnModel(ctx, anticipate_switch=0.3)
    assert wary.their_hit(corviknight).expected > plain.their_hit(corviknight).expected + 0.1
    assert wary.outcome(switch, attack) < plain.outcome(switch, attack) - 0.1
    # Staying in, and every attack of ours, are unchanged.
    assert wary.their_hit(ctx.me).expected == plain.their_hit(ctx.me).expected
    move = _action(evaluations, "move earthquake")
    assert wary.outcome(move, attack) == pytest.approx(plain.outcome(move, attack))
