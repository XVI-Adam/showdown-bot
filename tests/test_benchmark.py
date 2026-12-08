"""Phase 6: the benchmark report and the promotion rule, on fabricated runs."""

from __future__ import annotations

import json
import random
from pathlib import Path

from psbot.evaluation.benchmark import (
    BENCHMARK_SEED,
    CHAMPION,
    Run,
    benchmark_report,
    metric_table,
    promotion_decision,
    run_dir,
)
from psbot.replays.prediction import always_attack, engine_predictor, score


def battle(agent: str, opponent: str, won: bool, swept: bool = False, fainted_switches: int = 0) -> dict:
    return {
        "agent": agent, "opponent": opponent, "won": won, "remaining": 2 if won else 0, "turns": 25,
        "stages": {s: {"dealt": 2, "suffered": 1 if won else 2} for s in ("early", "mid", "late")},
        "faced_setup_sweeper": swept, "kos_by_setup_sweepers": 3 if swept else 0, "swept": swept,
        "kos_suffered_first_use": 0, "kos_suffered_by_attack": 3, "endgame": None, "max_lead": 1,
        "sure_ko_missed": 0, "sure_ko_chances": 2, "immune": 0, "our_moves": 20, "missed": 1, "failed": 0,
        "voluntary_switches": 4, "switch_fainted_before_acting": fainted_switches, "switch_big_hit": 1,
    }  # fmt: skip


def pairs(n: int, p: float, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        x, y = float(rng.random() < p), float(rng.random() < p)
        out.append({"pair": i, "a_on_x": x, "a_on_y": y, "score": (x + y) / 2})
    return out


def write_run(root: Path, agent: str, opponent: str, p: float, n: int = 200, seed: int = BENCHMARK_SEED,
              commit: str = "abc", **kw) -> None:  # fmt: skip
    d = run_dir(agent, opponent, root)
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"agent_a": agent, "agent_b": opponent, "seed": seed, "simulator_commit": commit}))
    rows = pairs(n, p, hash((agent, opponent)) % 1000)
    (d / "pairs-0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    games = [battle(agent, opponent, bool(r["a_on_x"]), **kw) for r in rows] + [battle(opponent, agent, True)]
    (d / "battles-0.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))


def run(p: float, n: int, seed: int = BENCHMARK_SEED, commit: str = "abc") -> Run:
    return Run({"agent_a": "c", "agent_b": CHAMPION, "seed": seed, "simulator_commit": commit}, pairs(n, p), [])


def test_promotes_only_a_credible_head_to_head_win() -> None:
    panel = {"heuristic": {"difference": 0.01, "ci": (-0.02, 0.04), "n_pairs": 2000}}
    assert promotion_decision(run(0.56, 2500), panel, "abc").promote
    assert not promotion_decision(run(0.51, 2500), panel, "abc").promote  # interval reaches 50%
    small = promotion_decision(run(0.60, 300), panel, "abc")
    assert not small.promote and any("at least 2000" in r for r in small.reasons)
    assert not promotion_decision(run(0.56, 2500, seed=0), panel, "abc").promote
    assert not promotion_decision(run(0.56, 2500), panel, "other-commit").promote
    worse = promotion_decision(run(0.56, 2500), {"heuristic": {"difference": -0.05, "ci": (-0.08, -0.02), "n_pairs": 2000}}, "abc")
    assert not worse.promote and any("credibly worse" in r for r in worse.reasons)
    assert not promotion_decision(run(0.56, 2500), {"heuristic": None}, "abc").promote
    assert not promotion_decision(None, panel, "abc").promote


def test_metric_table_marks_direction() -> None:
    cand = [battle("c", "o", True, fainted_switches=0) for _ in range(300)]
    champ = [battle("h", "o", False, swept=True, fainted_switches=2) for _ in range(300)]
    rows = {r["metric"]: r for r in metric_table(cand, champ)}
    assert rows["swept (3+ KOs by one foe)"]["verdict"] == "better"
    assert rows["switch-in fainted before acting"]["verdict"] == "better"
    assert rows["net KOs, turns 1-10"]["verdict"] == "better"
    assert rows["sure KOs missed"]["verdict"] == "-"
    assert {r["verdict"] for r in metric_table(champ, cand)} >= {"worse"}


def test_report_end_to_end(tmp_path: Path) -> None:
    for opponent in ("heuristic", "setup_sweeper"):
        write_run(tmp_path, "cand", opponent, 0.6)
        write_run(tmp_path, CHAMPION, opponent, 0.5)
    write_run(tmp_path, "cand", CHAMPION, 0.55, n=300)
    text, decision = benchmark_report("cand", tmp_path, panel=("heuristic", "setup_sweeper", "max_base_power"))
    assert "## Win rate by opponent type" in text and "max_base_power | weak" in text and "not run" in text
    assert "### Against heuristic" in text and "## Promotion" in text
    assert not decision.promote  # 300 pairs, and one panel opponent not run
    assert any("no paired comparison against max_base_power" in r for r in decision.reasons)


def test_prediction_scoring() -> None:
    decision = {"opponent_active": {"revealed_moves": ["earthquake", "stoneedge"]}}
    analysis = {"search": {"replies": ["attack", "switch toxapex"], "their_strategy": [0.2, 0.8]},
                "threat": {"move": "earthquake"}}  # fmt: skip
    assert engine_predictor(decision, analysis) == {"kind": "switch", "move": "earthquake"}
    assert always_attack(decision, None) == {"kind": "move", "move": "stoneedge"}
    rows = [
        (decision, analysis, {"kind": 1, "action": "switch toxapex"}),
        (decision, analysis, {"kind": 0, "action": "move stoneedge"}),
    ]
    r = score(rows)["predictors"]
    assert r["engine"]["kind_accuracy"]["value"] == 0.5 and r["engine"]["switch_recall"]["value"] == 1.0
    assert r["always_attack"]["kind_accuracy"]["value"] == 0.5 and r["always_attack"]["move_accuracy"]["value"] == 1.0
