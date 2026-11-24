"""Phase D: position features, turn leaves and the value-scored search."""

import numpy as np
import pytest
from factories import make_battle, make_mon
from poke_env.battle import SideCondition

from psbot.heuristics.context import BattleContext, v3_weights
from psbot.heuristics.engine import HeuristicEngine
from psbot.search.payoff import Turn, TurnModel
from psbot.value.features import FEATURE_NAMES, N_FEATURES, Leaf, PositionEncoder
from psbot.value.net import ValueNet
from psbot.value.search import ValueTurnModel, leaves, survived_hp

V3 = v3_weights()


def _setup(our_bench=(), opp_bench=()):
    me = make_mon("garchomp", ["earthquake", "dragonclaw", "stoneedge", "swordsdance"], boosts={"atk": 2})
    opp = make_mon("heatran", ["magmastorm", "earthpower"], own=False, hp=0.6)
    battle = make_battle(me, opp, bench=list(our_bench), opp_bench=list(opp_bench))
    battle._opponent_side_conditions[SideCondition.STEALTH_ROCK] = 1
    ctx = BattleContext(battle, V3)
    model = TurnModel(ctx)
    return battle, ctx, model, PositionEncoder(model)


def _f(vector, name):
    return float(vector[FEATURE_NAMES.index(name)])


def test_now_describes_the_present() -> None:
    skarmory = make_mon("skarmory", ["bravebird"], hp=0.5)
    battle, ctx, _, encoder = _setup(our_bench=[skarmory])
    x = encoder.now()
    assert x.shape == (N_FEATURES,)
    assert _f(x, "our_hp_total") == pytest.approx(1.5 / 6, abs=0.01)
    # Five unseen opposing Pokémon count as healthy.
    assert _f(x, "their_hp_total") == pytest.approx(5.6 / 6, abs=0.01)
    assert _f(x, "their_unrevealed") == pytest.approx(5 / 6)
    assert _f(x, "our_boost_atk") == pytest.approx(2 / 6)
    assert _f(x, "their_side.stealth_rock") == 1.0
    assert _f(x, "ko_chance") > 0.9  # +2 Earthquake on a 60% Heatran


def test_a_fainted_leaf_removes_the_pokemon_and_its_matchup() -> None:
    battle, ctx, _, encoder = _setup()
    x = encoder.encode(Leaf(ctx.me, ctx.opp, 1.0, 0.0))
    assert _f(x, "their_active_present") == 0.0
    assert _f(x, "their_alive") == pytest.approx(5 / 6)
    assert _f(x, "ko_chance") == 0.0 and _f(x, "duel") == 0.0


def test_a_switch_in_has_no_boosts_and_the_leaver_keeps_its_hp() -> None:
    skarmory = make_mon("skarmory", ["bravebird"], hp=0.5)
    battle, ctx, _, encoder = _setup(our_bench=[skarmory])
    x = encoder.encode(Leaf(skarmory, ctx.opp, 0.3, 0.6))
    assert _f(x, "our_boost_atk") == 0.0
    assert _f(x, "our_active_hp") == pytest.approx(0.3)
    assert _f(x, "our_hp_total") == pytest.approx(1.3 / 6, abs=0.01)  # Garchomp still at full
    # The switch-in fainting must not take the Pokémon that left with it.
    x = encoder.encode(Leaf(skarmory, ctx.opp, 0.0, 0.6))
    assert _f(x, "our_alive") == pytest.approx(1 / 6)


def test_survived_hp_removes_the_knockout_share_of_the_damage() -> None:
    # Half the time the hit knocks out (damage = 0.8), otherwise it does 0.4: E = 0.6.
    assert survived_hp(0.8, 0.6, 0.5) == pytest.approx(0.4)
    assert survived_hp(0.8, 0.0, 0.0) == pytest.approx(0.8)
    assert 0 < survived_hp(0.5, 0.5, 1.0) <= 0.01


def test_leaves_form_a_distribution() -> None:
    battle, ctx, model, _ = _setup()
    evaluations = HeuristicEngine(V3).evaluate(battle, ctx)
    for action in evaluations:
        for reply in model.replies():
            out = leaves(model.turn(action, reply))
            assert sum(p for p, _ in out) == pytest.approx(1.0)


def test_hazard_knockout_on_entry_is_certain() -> None:
    mon = make_mon("heatran", own=False, hp=0.1)
    turn = Turn(mon, mon, 0.5, 0.0, 0.1, 0.0, 0.0, 0.0)
    out = leaves(turn)
    assert [p for p, leaf in out if leaf.their_hp == 0] == [pytest.approx(1.0)]


def _fake_net(weight_on: str, scale: float = 2.0) -> ValueNet:
    """A linear 'network' that only cares about one feature."""
    w = np.zeros((N_FEATURES, 1), dtype=np.float32)
    w[FEATURE_NAMES.index(weight_on), 0] = 5.0
    return ValueNet(
        np.zeros(N_FEATURES, np.float32), np.ones(N_FEATURES, np.float32), (w,), (np.zeros(1, np.float32),),
        scale, {"features": list(FEATURE_NAMES)},
    )  # fmt: skip


def test_value_game_prefers_the_move_that_lowers_their_hp() -> None:
    corviknight = make_mon("corviknight", ["bravebird"], own=False)
    battle, ctx, _, _ = _setup(opp_bench=[corviknight])
    evaluations = HeuristicEngine(V3).evaluate(battle, ctx)
    net = _fake_net("their_hp_total")
    net = ValueNet(net.mean, net.std, (-net.weights[0],), net.biases, net.scale, net.meta)
    game = ValueTurnModel(ctx, net).game(evaluations)
    assert game.payoff.shape == (len(evaluations), 2)
    row = {e.label: i for i, e in enumerate(evaluations)}
    attack = game.payoff[:, 0] - game.static
    assert attack[row["move earthquake"]] > attack[row["move swordsdance"]]
    # Against the immune switch-in, Earthquake does nothing beyond the rocks.
    switch = game.payoff[:, 1] - game.static
    assert switch[row["move earthquake"]] == pytest.approx(switch[row["move swordsdance"]], abs=1e-6)


def test_saved_net_round_trips(tmp_path) -> None:
    net = _fake_net("duel")
    net.save(tmp_path / "v.npz")
    loaded = ValueNet.load(tmp_path / "v.npz")
    x = np.random.default_rng(0).normal(size=(3, N_FEATURES)).astype(np.float32)
    assert loaded.predict(x) == pytest.approx(net.predict(x))
    assert loaded.scale == 2.0



# ------------------------------------------------------------ training and metrics


def test_logistic_fit_recovers_known_coefficients() -> None:
    from psbot.value.train import fit_logistic

    rng = np.random.default_rng(0)
    x = rng.normal(size=(20000, 2)).astype(np.float32)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(1.5 * x[:, 0] - 0.5 * x[:, 1] + 0.2)))).astype(np.float32)
    assert fit_logistic(x, y) == pytest.approx([1.5, -0.5, 0.2], abs=0.08)


def test_metrics_on_known_cases() -> None:
    from psbot.value.train import brier, brier_difference_ci, calibration_error

    y = np.array([1, 0, 1, 0], dtype=float)
    assert brier(np.full(4, 0.5), y) == pytest.approx(0.25)
    assert calibration_error(np.full(4, 0.5), y) == pytest.approx(0.0)
    assert calibration_error(np.full(4, 0.9), y) == pytest.approx(0.4)
    diff, low, high = brier_difference_ci(np.array([1, 0, 1, 0.0]), np.full(4, 0.5), y, np.array([0, 0, 1, 1]))
    assert diff == pytest.approx(-0.25) and low == pytest.approx(-0.25) and high == pytest.approx(-0.25)


def test_scale_inverts_the_value_of_damage() -> None:
    from psbot.value.train import measure_scale

    # A network that is linear in their active HP near the middle: logit = -2 * hp.
    net = _fake_net("their_active_hp")
    net = ValueNet(net.mean, net.std, (net.weights[0] * -0.4,), net.biases, 1.0, net.meta)
    x = np.zeros((1, N_FEATURES), dtype=np.float32)
    x[0, FEATURE_NAMES.index("their_active_hp")] = 0.3
    x[0, FEATURE_NAMES.index("their_active_present")] = 1.0
    # p(0.2) - p(0.3) with logit -2 hp, per 0.1 of HP.
    expected = 0.1 / (1 / (1 + np.exp(0.4)) - 1 / (1 + np.exp(0.6)))
    assert measure_scale(net, x) == pytest.approx(expected, rel=1e-4)
    with pytest.raises(ValueError):
        measure_scale(_fake_net("their_active_hp"), x)  # values their HP: unusable


def test_local_rate_prices_static_terms_at_the_local_value_of_damage() -> None:
    from psbot.search.payoff import static_value
    from psbot.value.search import RATE_BOUNDS

    battle, ctx, _, _ = _setup()
    evaluations = HeuristicEngine(V3).evaluate(battle, ctx)
    static = np.array([static_value(e) for e in evaluations])
    rates = []
    for strength in (0.5, 2.0):
        net = _fake_net("their_active_hp")
        net = ValueNet(net.mean, net.std, (-strength / 5 * net.weights[0],), net.biases, net.scale, net.meta)
        model = ValueTurnModel(ctx, net, local_rate=True)
        game = model.game(evaluations)
        hp = ctx.opp.current_hp_fraction
        lo, hi = max(hp - 0.1, 0.01), min(hp + 0.1, 1.0)
        sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
        expected = np.clip(net.scale * (sig(-strength * lo) - sig(-strength * hi)) / (hi - lo), *RATE_BOUNDS)
        assert model.last_rate == pytest.approx(expected, rel=1e-4)
        assert game.static == pytest.approx(model.last_rate * static)
        rates.append(model.last_rate)
    assert rates[1] > rates[0]  # damage matters more to the steeper network
    # Without the flag the static terms are added as they are.
    assert ValueTurnModel(ctx, net).game(evaluations).static == pytest.approx(static)
