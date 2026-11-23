"""Phase B: forme lookups, Choice Scarf speed, Choice-lock inference, boosted foes."""

from dataclasses import replace

import pytest
from factories import make_battle, make_mon
from poke_env.battle import Pokemon

from psbot.heuristics.context import BattleContext, HeuristicWeights, v3_weights
from psbot.heuristics.mechanics import choice_ruled_out, moves_first_probability, moves_since_entry
from psbot.heuristics.randbats import certain_ability, forme_ability, lookup_keys
from psbot.heuristics.scorers import opp_boost_stages, score_boosted_foe
from psbot.opponent_model.sets import candidates_for

V3 = v3_weights()


# ------------------------------------------------------------ formes


def test_tera_ogerpon_is_looked_up_under_its_mask_not_teal() -> None:
    mon = Pokemon(gen=9, species="ogerponwellspringtera")
    assert lookup_keys(mon) == ["ogerponwellspringtera", "ogerponwellspring", "ogerpon"]


def test_battle_only_formes_have_their_own_ability() -> None:
    tera = Pokemon(gen=9, species="ogerponwellspringtera")
    assert forme_ability(tera) == "embodyaspectwellspring"
    assert certain_ability(tera) == "embodyaspectwellspring"  # not Water Absorb
    assert forme_ability(Pokemon(gen=9, species="ogerponwellspring")) is None


def test_displayed_greninja_has_no_certain_ability() -> None:
    # A Greninja-Bond is shown as Greninja, so Protean is not certain.
    assert certain_ability(Pokemon(gen=9, species="greninja")) is None
    assert certain_ability(Pokemon(gen=9, species="greninjabond")) == "battlebond"


def test_set_candidates_use_the_forme_ability() -> None:
    candidates, _ = candidates_for(Pokemon(gen=9, species="ogerponwellspringtera"))
    assert candidates and {c[1] for c in candidates} == {"embodyaspectwellspring"}


# ------------------------------------------------------------ Choice items and speed


def _with_log(battle, lines: list[str]):
    battle._replay_data = [line.split("|") for line in lines]
    battle._opponent_role = "p2"
    return battle


def test_moves_since_entry_resets_on_switch_and_skips_called_moves() -> None:
    battle = _with_log(make_battle(make_mon("garchomp", ["earthquake"]), make_mon("dragonite", ["outrage"], own=False)), [
        "|switch|p2a: Weavile|Weavile, L80|100/100",
        "|move|p2a: Weavile|Knock Off|p1a: Garchomp",
        "|switch|p2a: Dragonite|Dragonite, L74|100/100",
        "|move|p2a: Dragonite|Outrage|p1a: Garchomp",
        "|move|p2a: Dragonite|Outrage|p1a: Garchomp|[from]lockedmove",
        "|move|p1a: Garchomp|Earthquake|p2a: Dragonite",
    ])  # fmt: skip
    assert moves_since_entry(battle) == ["outrage"]
    assert not choice_ruled_out(battle)


def test_two_different_moves_rule_out_a_choice_item() -> None:
    battle = _with_log(make_battle(make_mon("garchomp", ["earthquake"]), make_mon("dragonite", ["outrage"], own=False)), [
        "|switch|p2a: Dragonite|Dragonite, L74|100/100",
        "|move|p2a: Dragonite|Dragon Dance|p2a: Dragonite",
        "|move|p2a: Dragonite|Outrage|p1a: Garchomp",
    ])  # fmt: skip
    assert choice_ruled_out(battle)


def test_scarf_probability_changes_who_moves_first() -> None:
    # Garchomp (base 102 Speed) outspeeds Dragonite (80), but not a Scarfed one.
    me = make_mon("garchomp", ["earthquake"], level=80)
    opp = make_mon("dragonite", ["outrage"], own=False, level=80)
    battle = make_battle(me, opp)
    assert moves_first_probability(battle, me, opp) == 1.0
    assert moves_first_probability(battle, me, opp, other_scarf=0.3) == pytest.approx(0.7)
    assert moves_first_probability(battle, me, opp, priority=1, other_scarf=1.0) == 1.0


def test_no_scarf_once_a_choice_item_is_ruled_out() -> None:
    battle = _with_log(make_battle(make_mon("garchomp", ["earthquake"]), make_mon("dragonite", ["outrage"], own=False)), [
        "|switch|p2a: Dragonite|Dragonite, L74|100/100",
        "|move|p2a: Dragonite|Dragon Dance|p2a: Dragonite",
        "|move|p2a: Dragonite|Outrage|p1a: Garchomp",
    ])  # fmt: skip
    assert BattleContext(battle, V3).opp_scarf_probability == 0.0


def test_scarf_awareness_is_off_in_the_baseline() -> None:
    battle = make_battle(make_mon("garchomp", ["earthquake"]), make_mon("dragonite", ["outrage"], own=False))
    assert BattleContext(battle, HeuristicWeights()).opp_scarf_probability == 0.0


# ------------------------------------------------------------ boosted foes


def _boosted(our_moves: list[str], boosts: dict[str, int], opp_bench: int = 1):
    me = make_mon("toxapex", our_moves)
    opp = make_mon("dragonite", ["outrage", "dragondance"], own=False, boosts=boosts)
    bench = [make_mon("weavile", ["knockoff"], own=False) for _ in range(opp_bench)]
    return BattleContext(make_battle(me, opp, opp_bench=bench), V3)


def _score(ctx, move_id: str):
    return score_boosted_foe(ctx, next(m for m in ctx.battle.available_moves if m.id == move_id))


def test_boost_stages_weigh_speed_by_half() -> None:
    assert opp_boost_stages(_boosted(["haze"], {"atk": 2, "spe": 2})) == 3.0


def test_haze_is_rewarded_and_recovery_penalised_against_a_boosted_foe() -> None:
    ctx = _boosted(["haze", "recover", "toxic", "surf"], {"atk": 2})
    assert _score(ctx, "haze").value > 0
    assert _score(ctx, "recover").value == pytest.approx(-0.15 * 2)
    assert _score(ctx, "toxic") is None  # status on the foe is judged elsewhere
    assert _score(ctx, "surf") is None


def test_phazing_their_last_pokemon_is_not_a_reset() -> None:
    assert _score(_boosted(["whirlwind"], {"atk": 2}, opp_bench=0), "whirlwind") is None
    assert _score(_boosted(["whirlwind"], {"atk": 2}), "whirlwind").value > 0


def test_nothing_happens_without_boosts_or_with_the_terms_off() -> None:
    assert _score(_boosted(["recover"], {}), "recover") is None
    ctx = _boosted(["recover"], {"atk": 2})
    ctx.weights = replace(V3, boosted_foe_passive=0.0, boosted_foe_reset=0.0)
    assert _score(ctx, "recover") is None
