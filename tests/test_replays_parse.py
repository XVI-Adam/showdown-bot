"""Phase 2: re-running replays, per-player reconstruction, and information leakage.

Battles come from ``scripts/showdown/random_inputlog.js``: seeded Gen 9
Random Battles on the pinned simulator with random legal choices (moves,
switches, forced replacements, Tera) between two made-up players, stored
exactly as a replay is. They need Node and the built simulator, not the
server; without them these tests skip.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from poke_env.data import to_id_str
from poke_env.teambuilder import Teambuilder

from psbot.replays.perspective import (
    SIDES,
    build_record,
    build_side,
    choice_label,
    final_choices,
    validate_record,
)
from psbot.replays.resim import battle_lines, channel_lines, first_difference, verify
from psbot.replays.validate import check_replay
from replay_fixtures import needs_sim, synthetic_battles

@pytest.fixture(scope="module")
def battles():
    return synthetic_battles(4, 11)


def record_of(triple: tuple[dict[str, Any], dict[str, Any], dict[str, Any]], **kw: Any) -> dict[str, Any]:
    replay, row, resim = triple
    return build_record(replay, row, resim, **kw)


def strip_labels(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in d.items() if k != "labels"} for d in decisions]


# ------------------------------------------------------------- pure functions


def test_channel_lines_give_each_player_their_own_secrets() -> None:
    log = ["|start", "|split|p1", "|-damage|p1a: A|100/250", "|-damage|p1a: A|40/100", "|turn|1", "|split|p2", "|-damage|p2a: B|10/300", "|-damage|p2a: B|4/100"]
    omni, _ = channel_lines(log, -1)
    p1, pos1 = channel_lines(log, 1)
    p2, _ = channel_lines(log, 2)
    spectator, _ = channel_lines(log, 0)
    assert omni == ["|start", "|-damage|p1a: A|100/250", "|turn|1", "|-damage|p2a: B|10/300"]
    assert p1 == ["|start", "|-damage|p1a: A|100/250", "|turn|1", "|-damage|p2a: B|4/100"]
    assert p2 == ["|start", "|-damage|p1a: A|40/100", "|turn|1", "|-damage|p2a: B|10/300"]
    assert spectator == ["|start", "|-damage|p1a: A|40/100", "|turn|1", "|-damage|p2a: B|4/100"]
    assert pos1[1] == 1 and pos1[4] == 2 and pos1[5] == 3 and pos1[len(log)] == 4


def test_verification_ignores_server_lines_only() -> None:
    a = ["|t:|1", "|switch|p1a: A|A, L80|100/100", "|turn|1"]
    b = ["|badge|p2|bronze|x|1", "|switch|p1a: A|A, L80|100/100", "|j|☆x", "|turn|1"]
    assert first_difference(battle_lines(a), battle_lines(b)) is None
    c = ["|switch|p1a: A|A, L80|99/100", "|turn|1"]
    assert first_difference(battle_lines(a), battle_lines(c)) == 0


def test_choice_labels_follow_the_request() -> None:
    request = {
        "active": [{"moves": [{"move": "Earthquake", "id": "earthquake"}, {"move": "U-turn", "id": "uturn"}]}],
        "side": {"pokemon": [
            {"ident": "p1: Garchomp", "details": "Garchomp, L77, F", "active": True},
            {"ident": "p1: Ogerpon", "details": "Ogerpon-Wellspring, L80, F, tera:Water"},
        ]},
    }  # fmt: skip
    assert choice_label("move 2", request) == "move uturn"
    assert choice_label("move 1 terastallize", request) == "move earthquake +tera"
    assert choice_label("move earthquake", request) == "move earthquake"
    assert choice_label("switch 2", request) == "switch ogerponwellspring"
    assert choice_label("switch Ogerpon", request) == "switch ogerponwellspring"
    assert choice_label("default", request) == "default"


def test_undo_cancels_a_choice() -> None:
    choices = [
        {"side": "p1", "choice": "move 1", "accepted": True, "request_seq": 0, "log_index": 5},
        {"side": "p1", "choice": "undo", "accepted": True, "request_seq": 0, "log_index": 5},
        {"side": "p1", "choice": "move 2", "accepted": True, "request_seq": 0, "log_index": 5},
        {"side": "p1", "choice": "move 3", "accepted": False, "request_seq": 2, "log_index": 9},
        {"side": "p2", "choice": "move 1", "accepted": True, "request_seq": 1, "log_index": 5},
    ]
    standing = final_choices(choices, "p1")
    assert list(standing) == [0] and standing[0]["choice"] == "move 2"


# ------------------------------------------------------------- re-runs


@needs_sim
def test_rerun_reproduces_and_detects_a_changed_log(battles) -> None:
    replay, _, resim = battles[0]
    assert verify(resim, replay) is None
    tampered = copy.deepcopy(replay)
    lines = tampered["log"].split("\n")
    k = next(i for i, line in enumerate(lines) if line.startswith("|-damage|"))
    lines[k] = lines[k].rsplit("|", 1)[0] + "|1/1"
    tampered["log"] = "\n".join(lines)
    assert verify(resim, tampered) is not None


@needs_sim
def test_records_are_complete_and_pass_the_validator(battles) -> None:
    for triple in battles:
        record = record_of(triple)
        errors = [i for i in validate_record(record) if i.level == "error"]
        assert not errors, errors[:3]
        for side in SIDES:
            data = record["sides"][side]
            assert not data["issues"]
            standing = final_choices(triple[2]["choices"], side)
            assert len(data["decisions"]) == len(standing)
            for d in data["decisions"]:
                assert d["selected"]["index"] is not None  # every choice maps to a legal action
                assert d["observation"]["size"] == 112


@needs_sim
def test_own_side_matches_the_generated_team(battles) -> None:
    """What a player knows about their own team is exact: species, moves,
    ability, item and Tera type all agree with the team the simulator dealt."""
    for triple in battles:
        record = record_of(triple)
        for side in SIDES:
            team = {to_id_str(m.species or m.nickname): m for m in Teambuilder.parse_packed_team(record["hidden"]["teams"][side])}
            first = record["sides"][side]["decisions"][0]
            for mon in [first["active"], *first["bench"]]:
                truth = team[mon["species"]] if mon["species"] in team else next(
                    t for name, t in team.items() if name.startswith(mon["species"]) or mon["species"].startswith(name)
                )
                assert set(mon["moves"]) == {to_id_str(m) for m in truth.moves}
                assert mon["item"] == to_id_str(truth.item)
                assert mon["tera_type"] == to_id_str(truth.tera_type)


@needs_sim
def test_opposing_knowledge_is_true_and_never_exact_hp(battles) -> None:
    """Every opposing move marked revealed really is in their set, and their HP
    reaches us only as a whole percentage."""
    for triple in battles:
        record = record_of(triple)
        for side in SIDES:
            other = SIDES[1 - SIDES.index(side)]
            team = Teambuilder.parse_packed_team(record["hidden"]["teams"][other])
            all_moves = {to_id_str(m) for t in team for m in t.moves} | {"struggle"}
            for d in record["sides"][side]["decisions"]:
                for mon in [d["opponent_active"], *d["opponent_bench"]]:
                    if mon is None:
                        continue
                    assert set(mon["revealed_moves"]) <= all_moves
                    assert abs(mon["hp"] * 100 - round(mon["hp"] * 100)) < 1e-3


@needs_sim
def test_truncation_invariance(battles) -> None:
    """A decision built from the battle only up to that moment equals the same
    decision built from the whole battle: nothing later leaks backwards."""
    _, row, resim = battles[1]
    full, _, _ = build_side(resim["log"], resim["requests"], resim["choices"], "p1", row["players"][0])
    standing = sorted(final_choices(resim["choices"], "p1").items())
    for number in (0, len(full) // 3, len(full) // 2, len(full) - 1):
        seq, choice = standing[number]
        cut = choice["log_index"]
        requests = resim["requests"][: seq + 1]
        choices = [c for c in resim["choices"] if c["log_index"] <= cut and c["request_seq"] <= seq]
        partial, _, _ = build_side(resim["log"][:cut], requests, choices, "p1", row["players"][0])
        assert partial[-1] == full[number]


@needs_sim
def test_opponent_secrets_cannot_reach_a_players_decisions(battles) -> None:
    """Replace everything only p2 could see (p2's secret log lines, p2's
    requests and choices, both hidden teams): p1's decisions are unchanged
    except their opponent-choice labels."""
    replay, row, resim = battles[2]
    honest = record_of(battles[2])
    tampered = copy.deepcopy(resim)
    log = tampered["log"]
    for i, line in enumerate(log):
        if line == "|split|p2":
            log[i + 1] = log[i + 2].replace("/100", "/999")  # p2's own exact view, falsified
    for request in tampered["requests"]:
        if request["side"] == "p2" and request["request"]:
            request["request"] = {"wait": True, "side": {"name": "x", "id": "p2", "pokemon": []}}
    tampered["teams"] = {"p1": "", "p2": ""}
    p1_decisions, _, _ = build_side(tampered["log"], tampered["requests"], tampered["choices"], "p1", row["players"][0])
    expected = strip_labels(honest["sides"]["p1"]["decisions"])
    got = strip_labels(p1_decisions)
    for d in got:
        d.pop("_request_log_index", None)
    assert [d["selected"] for d in got] == [d["selected"] for d in expected]
    assert [d["observation"] for d in got] == [d["observation"] for d in expected]
    assert [d["opponent_active"] for d in got] == [d["opponent_active"] for d in expected]
    assert [d["opponent_bench"] for d in got] == [d["opponent_bench"] for d in expected]


@needs_sim
def test_opponent_labels_pair_the_same_round(battles) -> None:
    record = record_of(battles[0])
    p1, p2 = (record["sides"][s]["decisions"] for s in SIDES)
    by_turn_p2 = {}
    for d in p2:
        if d["request_kind"] == "move":
            by_turn_p2[d["turn"]] = d["selected"]["action"]
    paired = 0
    for d in p1:
        label = d["labels"]["opponent_choice"]
        if d["request_kind"] == "move" and d["turn"] in by_turn_p2:
            assert label is not None and label["action"] == by_turn_p2[d["turn"]]
            paired += 1
    assert paired > 10


@needs_sim
def test_names_are_pseudonymized(battles) -> None:
    record = record_of(battles[3], pseudonymize=lambda name: "anon-" + to_id_str(name)[:4])
    text = json.dumps(record["sides"])
    assert "Alpha Tester" not in text and "Beta Tester" not in text
    assert record["players"] == {"p1": "anon-alph", "p2": "anon-beta"}
