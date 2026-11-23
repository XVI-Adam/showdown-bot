"""Phase A: paired evaluation bookkeeping and the two sparring partners."""

import math

import pytest
from factories import make_battle, make_mon

from psbot.evaluation.paired import (
    GeneratedTeam,
    SequenceTeambuilder,
    TeamPair,
    identify_team,
    score_pairs,
    summarise_pairs,
    team_orders,
    team_seed,
)
from psbot.heuristics.context import BattleContext
from psbot.players.scenario import predicted_switch, setup_choice


def _team(name: str, species: list[str]) -> GeneratedTeam:
    return GeneratedTeam(seed=name, packed=f"packed-{name}", species=tuple(species))


PAIRS = [
    TeamPair(0, _team("x0", ["a", "b", "c", "d", "e", "f"]), _team("y0", ["g", "h", "i", "j", "k", "l"])),
    TeamPair(1, _team("x1", ["m", "n", "o", "p", "q", "r"]), _team("y1", ["s", "t", "u", "v", "w", "x"])),
]


def _game(tag: str, won, a: GeneratedTeam, b: GeneratedTeam) -> dict:
    return {"battle_id": tag, "won": won, "a_species": list(a.species), "b_species": list(b.species)}


# ------------------------------------------------------------ team handling


def test_seeds_are_stable_and_distinct() -> None:
    assert team_seed(1, 7, "x") == team_seed(1, 7, "x")
    assert len({team_seed(1, i, s) for i in range(100) for s in "xy"}) == 200
    assert team_seed(1, 7, "x") != team_seed(2, 7, "x")
    assert team_seed(1, 7, "x").startswith("sodium,")


def test_team_orders_swap_within_each_pair() -> None:
    a, b = team_orders(PAIRS)
    assert a == ["packed-x0", "packed-y0", "packed-x1", "packed-y1"]
    assert b == ["packed-y0", "packed-x0", "packed-y1", "packed-x1"]


def test_sequence_teambuilder_yields_in_order_and_refuses_extra() -> None:
    builder = SequenceTeambuilder(["t1", "t2"])
    assert [builder.yield_team(), builder.yield_team()] == ["t1", "t2"]
    with pytest.raises(RuntimeError):
        builder.yield_team()


def test_identify_team_tolerates_a_forme_change_but_not_ambiguity() -> None:
    # One species reported differently (a forme change) still identifies the team.
    assert identify_team(["a", "b", "c", "d", "e", "zz"], PAIRS) == (0, "x")
    assert identify_team(["a", "b", "c", "zz", "yy", "ww"], PAIRS) is None  # 3 shared: too few


# ------------------------------------------------------------ scoring


def test_score_pairs_keeps_only_verified_swapped_pairs() -> None:
    p0, p1 = PAIRS
    games = [
        _game("1", True, p0.x, p0.y),
        _game("2", False, p0.y, p0.x),  # pair 0 split: score 0.5
        _game("3", True, p1.x, p1.y),
        _game("4", True, p1.x, p1.y),  # pair 1 played the same way twice: not a pair
        _game("5", True, p0.x, p1.y),  # teams from different pairs
    ]
    scored, dropped = score_pairs(games, PAIRS)
    assert [(p["pair"], p["score"]) for p in scored] == [(0, 0.5)]
    assert dropped == {"unidentified": 0, "not_swapped": 1, "incomplete": 2}


def test_tie_counts_half() -> None:
    p0 = PAIRS[0]
    scored, _ = score_pairs([_game("1", None, p0.x, p0.y), _game("2", True, p0.y, p0.x)], PAIRS)
    assert scored[0]["score"] == 0.75


def test_summary_rewards_pairs_that_cancel_team_luck() -> None:
    # Every pair split: the agents are equal and the teams decided each game.
    # Paired, that is no uncertainty at all about who is better.
    split = [{"score": 0.5, "a_on_x": 1.0, "a_on_y": 0.0}] * 50 + [{"score": 1.0, "a_on_x": 1.0, "a_on_y": 1.0}] * 2 + [{"score": 0.0, "a_on_x": 0.0, "a_on_y": 0.0}] * 2
    s = summarise_pairs(split)
    assert s.win_rate == pytest.approx(0.5)
    assert s.ci[1] - s.ci[0] < s.unpaired_ci[1] - s.unpaired_ci[0]
    assert s.variance_ratio > 5
    assert s.effective_battles == pytest.approx(2 * 54 * s.variance_ratio)


def test_summary_without_pairing_benefit_matches_independent_games() -> None:
    # Pair scores 0, 0.5, 1 in binomial proportions 1:2:1 are what independent
    # games at 50% give: the variance ratio is then about 1.
    rows = [{"score": v, "a_on_x": 0.0, "a_on_y": 0.0} for v in [0.0] * 250 + [0.5] * 500 + [1.0] * 250]
    assert summarise_pairs(rows).variance_ratio == pytest.approx(1.0, abs=0.01)


def test_summary_needs_two_pairs() -> None:
    with pytest.raises(ValueError):
        summarise_pairs([{"score": 1.0, "a_on_x": 1.0, "a_on_y": 1.0}])


# ------------------------------------------------------------ sparring partners


def test_setup_sweeper_boosts_when_safe() -> None:
    me = make_mon("dragonite", ["dragondance", "outrage", "earthquake", "extremespeed"])
    battle = make_battle(me, make_mon("blissey", ["seismictoss", "softboiled"], own=False))
    assert setup_choice(BattleContext(battle)).id == "dragondance"


def test_setup_sweeper_does_not_boost_into_a_ko() -> None:
    me = make_mon("dragonite", ["dragondance", "outrage"], hp=0.3)
    battle = make_battle(me, make_mon("weavile", ["iciclecrash", "knockoff"], own=False))
    assert setup_choice(BattleContext(battle)) is None


def test_setup_sweeper_stops_at_the_cap() -> None:
    me = make_mon("dragonite", ["dragondance", "outrage"], boosts={"atk": 4, "spe": 2})
    battle = make_battle(me, make_mon("blissey", ["seismictoss"], own=False))
    assert setup_choice(BattleContext(battle)) is None


def test_setup_sweeper_sends_in_a_setup_mon_on_a_free_switch() -> None:
    bench = [make_mon("blastoise", ["surf", "icebeam"]), make_mon("dragonite", ["dragondance", "outrage"])]
    battle = make_battle(None, make_mon("blissey", ["seismictoss"], own=False), bench=bench, force_switch=True)
    assert setup_choice(BattleContext(battle)).species == "dragonite"


def test_switch_predictor_switches_into_an_immunity() -> None:
    # Their Garchomp threatens our Heatran with Earthquake; Corviknight is immune.
    me = make_mon("heatran", ["magmastorm", "earthpower"])
    garchomp = make_mon("garchomp", ["earthquake"], own=False)
    battle = make_battle(me, garchomp, bench=[make_mon("corviknight", ["bravebird", "roost"])])
    assert predicted_switch(BattleContext(battle)).species == "corviknight"


def test_switch_predictor_stays_when_the_hit_is_small() -> None:
    # Hippowdon expects about a third of its HP from Garchomp: not worth predicting.
    me = make_mon("hippowdon", ["earthquake", "slackoff"])
    garchomp = make_mon("garchomp", ["earthquake", "dragonclaw", "stoneedge", "swordsdance"], own=False)
    battle = make_battle(me, garchomp, bench=[make_mon("corviknight", ["bravebird"])])
    assert predicted_switch(BattleContext(battle)) is None


def test_switch_predictor_needs_a_switch_in_that_takes_little() -> None:
    me = make_mon("heatran", ["magmastorm"])
    battle = make_battle(me, make_mon("garchomp", ["earthquake"], own=False), bench=[make_mon("blastoise", ["surf"])])
    assert predicted_switch(BattleContext(battle)) is None


def test_variance_ratio_is_infinite_when_every_pair_splits() -> None:
    rows = [{"score": 0.5, "a_on_x": 1.0, "a_on_y": 0.0}] * 10
    assert math.isinf(summarise_pairs(rows).variance_ratio)


def test_team_cache_survives_a_corrupt_file_and_merges(tmp_path) -> None:
    from psbot.evaluation.paired import _read_cache, _write_cache

    path = tmp_path / "teams.json"
    path.write_text('{"a": {}}{"b"')  # what two interleaved writers left behind
    assert _read_cache(path) == {}
    _write_cache(path, {"a": {"packed": "1"}})
    _write_cache(path, {"b": {"packed": "2"}})  # another shard's teams
    assert set(_read_cache(path)) == {"a", "b"}
    assert not list(tmp_path.glob("*.tmp"))


def test_compare_runs_differences_pair_by_pair() -> None:
    from psbot.evaluation.paired import compare_runs

    a = [{"pair": i, "score": s} for i, s in enumerate([1.0, 0.5, 0.5, 1.0])]
    b = [{"pair": i, "score": s} for i, s in enumerate([0.5, 0.5, 0.0, 1.0])] + [{"pair": 9, "score": 0.0}]
    result = compare_runs(a, b)
    assert result["n_pairs"] == 4
    assert result["difference"] == pytest.approx(0.25)
    assert result["ci"][0] < 0.25 < result["ci"][1]
