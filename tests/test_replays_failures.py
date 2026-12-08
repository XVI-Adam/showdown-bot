"""Phase 4: each failure detector on a handcrafted situation, the ranking
arithmetic, and a run over synthetic battles end to end."""

from __future__ import annotations

from typing import Any

import pytest
from replay_fixtures import needs_sim, synthetic_battles

from psbot.replays.analyze import Analyzer, analyze_replay
from psbot.replays.failures import Failure, detect_side, rank
from psbot.replays.perspective import SIDES, build_record


def mon(ident: str, species: str, hp: float = 1.0, fainted: bool = False, moves: list[str] | None = None) -> dict[str, Any]:
    return {"ident": ident, "species": species, "hp": hp, "fainted": fainted, "revealed_moves": moves or ["a", "b", "c", "d"]}


def decision(turn: int, event_index: int, selected: str, *, kind: str = "move", ours: int = 6, theirs: int = 6,
             opp_choice: str | None = None, bench: list[dict[str, Any]] | None = None) -> dict[str, Any]:  # fmt: skip
    own = [mon(f"p1: Mon{i}", f"mon{i}") for i in range(ours)]
    opp = [mon(f"p2: Foe{i}", f"foe{i}") for i in range(theirs)]
    return {
        "turn": turn, "event_index": event_index, "request_kind": kind,
        "active": own[0] if own else None, "bench": bench if bench is not None else own[1:],
        "opponent_active": opp[0] if opp else None, "opponent_bench": opp[1:], "opponent_unseen": 0,
        "selected": {"action": selected, "index": 0, "choice": "x"},
        "labels": {"opponent_choice": {"action": opp_choice, "choice": "x"} if opp_choice else None},
    }  # fmt: skip


def analysis(selected: str, *, damage: list[dict[str, Any]] | None = None, estimators: dict[str, Any] | None = None,
             quality: str = "best", confidence: float = 0.9, threat: dict[str, Any] | None = None,
             search: dict[str, Any] | None = None, engine: list[str] | None = None) -> dict[str, Any]:  # fmt: skip
    return {
        "turn": 1, "selected": selected, "request_kind": "move", "n_legal": 5,
        "damage": damage or [], "estimators": estimators or {}, "threat": threat or {},
        "estimate": {"quality": quality, "confidence": confidence, "max_regret": 0.0},
        "search": search, "engine": {"actions": [{"action": a, "total": 0.0, "components": {}} for a in (engine or [selected])]},
    }  # fmt: skip


def dmg(move: str, ko: float, first: bool = True, immune: bool = False) -> dict[str, Any]:
    return {"move": move, "ko": ko, "first": first, "immune": immune, "min": 0.1, "max": 1.0, "expected": 0.5}


def run(decisions, analyses, events) -> list[Failure]:
    return detect_side("b", "p1", {"decisions": decisions, "events": events}, analyses)


def categories(found: list[Failure]) -> list[str]:
    return [f.category for f in found]


def test_missed_ko() -> None:
    d = [decision(3, 0, "move tackle")]
    a = [analysis("move tackle", damage=[dmg("tackle", 0.1), dmg("earthquake", 1.0)])]
    assert categories(run(d, a, [])) == ["missed_ko"]
    a = [analysis("move earthquake", damage=[dmg("tackle", 0.1), dmg("earthquake", 1.0)])]
    assert run([decision(3, 0, "move earthquake")], a, []) == []
    a = [analysis("move tackle", damage=[dmg("tackle", 0.1), dmg("earthquake", 1.0, first=False)])]
    assert run(d, a, []) == []  # not a sure KO if they move first


def test_immunity_is_a_failure_only_when_it_was_visible() -> None:
    events = [["move", "p1a: Mon0", "Earthquake", "p2a: Foe0"], ["-immune", "p2a: Foe0"], ["turn", "4"]]
    d = [decision(3, 0, "move earthquake")]
    visible = [analysis("move earthquake", damage=[dmg("earthquake", 0.0, immune=True)])]
    hidden = [analysis("move earthquake", damage=[dmg("earthquake", 0.6)])]
    assert categories(run(d, visible, events)) == ["incorrect_immunity"]
    assert run(d, hidden, events) == []


def test_failed_move_is_a_wasted_turn() -> None:
    events = [["move", "p1a: Mon0", "Thunder Wave", "p2a: Foe0"], ["-fail", "p2a: Foe0", "par"], ["turn", "4"]]
    assert categories(run([decision(3, 0, "move thunderwave")], [analysis("move thunderwave")], events)) == ["wasted_turn"]
    # Their failed move is not ours.
    events = [["move", "p2a: Foe0", "Thunder Wave", "p1a: Mon0"], ["-fail", "p1a: Mon0", "par"], ["turn", "4"]]
    assert run([decision(3, 0, "move tackle")], [analysis("move tackle")], events) == []


def test_bad_switch_by_outcome() -> None:
    bench = [mon("p1: Mon1", "mon1", hp=0.9)]
    first = decision(3, 0, "switch mon1", bench=bench)
    after = decision(4, 5, "switch mon2", kind="switch", bench=[mon("p1: Mon1", "mon1", hp=0.0, fainted=True)])
    found = run([first, after], [analysis("switch mon1"), analysis("switch mon2")], [])
    assert categories(found) == ["bad_switch"] and "fainted before acting" in found[0].detail


def test_poor_setup() -> None:
    a = [analysis("move swordsdance", threat={"move": "closecombat", "ko": 0.9})]
    assert categories(run([decision(3, 0, "move swordsdance")], a, [])) == ["poor_setup"]
    safe = [analysis("move swordsdance", threat={"move": "tackle", "ko": 0.0})]
    assert run([decision(3, 0, "move swordsdance")], safe, []) == []


def test_endgame_mistake_needs_two_or_fewer_each_and_a_confident_mistake() -> None:
    est = {"engine": {"best": "move a", "regret": 0.6, "rank": 2, "verdict": "mistake"}}
    a = [analysis("move b", estimators=est, quality="mistake", confidence=0.8)]
    assert categories(run([decision(30, 0, "move b", ours=2, theirs=1)], a, [])) == ["endgame_mistake"]
    assert run([decision(30, 0, "move b", ours=4, theirs=1)], a, []) == []
    unsure = [analysis("move b", estimators=est, quality="mistake", confidence=0.3)]
    assert run([decision(30, 0, "move b", ours=2, theirs=1)], unsure, []) == []


def test_incorrect_predictions_are_judged_against_the_actual_reply() -> None:
    search = {"replies": ["attack", "switch foe1"], "payoff": [[0.5, -0.4], [0.1, 0.3]]}
    est = {"search_attack": {"regret": 0.0}}
    # Played the "they attack" best; they switched and it cost 0.7.
    a = [analysis("move a", search=search, estimators=est, engine=["move a", "move b"])]
    found = run([decision(5, 0, "move a", opp_choice="switch foe1")], a, [])
    assert categories(found) == ["incorrect_prediction"] and found[0].kind == "unexpected_switch"
    # A read (not the attack-best) that they punished by attacking.
    est = {"search_attack": {"regret": 0.4}}
    a = [analysis("move b", search=search, estimators=est, engine=["move a", "move b"])]
    found = run([decision(5, 0, "move b", opp_choice="move tackle")], a, [])
    assert categories(found) == ["incorrect_prediction"] and found[0].kind == "read_failed"
    # The read paid off: nothing to report.
    assert run([decision(5, 0, "move b", opp_choice="switch foe1")], a, []) == []


def test_preventable_sweep_links_its_evidence() -> None:
    events = [["switch", "p2a: Foe0", "Foe0, L80", "100/100"]]
    decisions, analyses = [], []
    for i in range(3):
        decisions.append(decision(i + 1, len(events), "move tackle"))
        analyses.append(analysis("move tackle", damage=[dmg("tackle", 0.1), dmg("earthquake", 1.0)] if i == 0 else []))
        events += [["move", "p2a: Foe0", "Close Combat", f"p1a: Mon{i}"], ["faint", f"p1a: Mon{i}"], ["switch", f"p1a: Mon{i + 1}", "X", "100/100"]]
    found = run(decisions, analyses, events)
    sweep = [f for f in found if f.category == "preventable_sweep"]
    assert len(sweep) == 1 and sweep[0].evidence == [0] and "took 3 KOs" in sweep[0].detail


def test_rank_orders_by_priority() -> None:
    fs = [Failure("missed_ko", "b", "p1", 1, 0, 0.2, 0.9, "")] * 3 + [Failure("wasted_turn", "b", "p1", 1, 0, 0.01, 0.9, "")] * 10
    rows = rank(fs, n_decisions=100, n_battles=2)
    assert rows[0]["category"] == "missed_ko" and rows[0]["priority"] == pytest.approx(3 * 0.2 * 0.9, abs=1e-3)
    assert rows[1]["category"] == "wasted_turn" and rows[1]["per_100_decisions"] == 10.0
    assert {r["category"] for r in rows if r["count"] == 0} >= {"preventable_sweep"}


@needs_sim
def test_detectors_run_on_real_battles() -> None:
    analyzer = Analyzer()
    for replay, row, resim in synthetic_battles(4, 11):
        record = build_record(replay, row, resim)
        analysis = analyze_replay(resim, dict(zip(SIDES, row["players"])), analyzer)
        for side in SIDES:
            found = detect_side(row["id"], side, record["sides"][side], analysis["sides"][side])
            assert all(0.0 <= f.confidence <= 1.0 and f.impact >= 0.0 for f in found)
            assert all(f.decision is None or 0 <= f.decision < len(record["sides"][side]["decisions"]) for f in found)
