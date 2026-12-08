"""Phase 3: decision analysis. Estimates are separate from the demonstrated
action, are computed only from the decider's view, and their verdicts follow
the documented thresholds."""

from __future__ import annotations

import copy

import pytest
from replay_fixtures import needs_sim, synthetic_battles

from psbot.replays.analyze import MISTAKE, NEAR_BEST, Analyzer, _estimate, _regret, analyze_replay, verdict
from psbot.replays.perspective import SIDES, build_side


@pytest.fixture(scope="module")
def battles():
    return synthetic_battles(4, 11)


@pytest.fixture(scope="module")
def analyzer() -> Analyzer:
    return Analyzer()


def players(row) -> dict[str, str]:
    return dict(zip(SIDES, row["players"]))


def test_verdict_thresholds() -> None:
    assert verdict(0.0) == "best"
    assert verdict(NEAR_BEST) == "near_best"
    assert verdict(NEAR_BEST + 0.01) == "worse"
    assert verdict(MISTAKE) == "mistake"


def test_regret_ranks_the_selected_action() -> None:
    values = {"move a": 1.0, "move b": 0.7, "switch c": 0.2}
    assert _regret(values, "move a") == {"best": "move a", "regret": 0.0, "rank": 1, "verdict": "best"}
    worse = _regret(values, "switch c")
    assert worse["rank"] == 3 and worse["verdict"] == "mistake" and worse["regret"] == pytest.approx(0.8)


def test_estimate_takes_the_median_verdict_and_discounts_hidden_information() -> None:
    estimators = {
        "engine": {"verdict": "mistake", "regret": 0.6},
        "search_attack": {"verdict": "mistake", "regret": 0.5},
        "search_worst": {"verdict": "best", "regret": 0.0},
    }
    known = {"opponent_active": {"revealed_moves": ["a", "b", "c", "d"]}, "opponent_unseen": 0}
    hidden = {"opponent_active": {"revealed_moves": []}, "opponent_unseen": 5}
    a, b = _estimate(estimators, known, "x"), _estimate(estimators, hidden, "x")
    assert a["quality"] == b["quality"] == "mistake"
    assert a["agreeing"] == ["engine", "search_attack"]
    assert a["confidence"] == pytest.approx(2 / 3, abs=1e-3)
    assert b["confidence"] < a["confidence"]
    split = {"engine": {"verdict": "mistake", "regret": 0.6}, "search_attack": {"verdict": "best", "regret": 0.0}}
    assert _estimate(split, known, "x")["quality"] == "best"  # a tie rounds to the kinder verdict


@needs_sim
def test_every_decision_is_analysed_without_changing_it(battles, analyzer) -> None:
    for replay, row, resim in battles:
        analysis = analyze_replay(resim, players(row), analyzer)
        for side in SIDES:
            plain, _, _ = build_side(resim["log"], resim["requests"], resim["choices"], side, players(row)[side])
            items = analysis["sides"][side]
            assert len(items) == len(plain)
            assert not [a["error"] for a in items if "error" in a]
            for decision, item in zip(plain, items):
                assert item["selected"] == decision["selected"]["action"]
                assert item["turn"] == decision["turn"]
                if len(decision["legal_actions"]) < 2:
                    assert item["trivial"]
                else:
                    assert {a["action"].removesuffix(" +tera") for a in item["engine"]["actions"]} == {
                        a["action"].removesuffix(" +tera") for a in decision["legal_actions"]
                    }


@needs_sim
def test_most_decisions_get_several_estimators(battles, analyzer) -> None:
    replay, row, resim = battles[0]
    items = [a for side in analyze_replay(resim, players(row), analyzer)["sides"].values() for a in side]
    move_turns = [a for a in items if a["request_kind"] == "move" and not a.get("trivial")]
    with_search = [a for a in move_turns if "search_attack" in a["estimators"]]
    assert len(with_search) >= 0.8 * len(move_turns)
    for a in with_search:
        assert a["estimate"]["quality"] in ("best", "near_best", "worse", "mistake")
        assert 0.0 <= a["estimate"]["confidence"] <= 1.0
        assert all(0.0 <= d["ko"] <= 1.0 and d["min"] <= d["max"] + 1e-9 for d in a.get("damage", []))


@needs_sim
def test_analysis_sees_only_the_deciders_information(battles, analyzer) -> None:
    """Falsify everything only p2 could see; p1's analysis does not change."""
    replay, row, resim = battles[2]
    honest = analyze_replay(resim, players(row), analyzer)["sides"]["p1"]
    tampered = copy.deepcopy(resim)
    for i, line in enumerate(tampered["log"]):
        if line == "|split|p2":
            tampered["log"][i + 1] = tampered["log"][i + 2].replace("/100", "/999")
    for request in tampered["requests"]:
        if request["side"] == "p2" and request["request"]:
            request["request"] = {"wait": True, "side": {"name": "x", "id": "p2", "pokemon": []}}
    tampered["teams"] = {"p1": "", "p2": ""}
    assert analyze_replay(tampered, players(row), analyzer)["sides"]["p1"] == honest
