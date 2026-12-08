"""Phase 4: find and rank failures in parsed, analysed battles.

Every detector reads one side of one battle: that side's decisions (Phase 2),
their analysis (Phase 3) and the side's own log. Nothing here uses the
hidden teams.

Categories (``CATEGORIES``):

missed_ko                a move with >=95% KO chance while moving first was
                         available, and the choice was not a move with >=50%
                         (the evaluation probe's definition)
incorrect_immunity       a move used into an immunity our calculator could
                         already see from what was revealed
bad_switch               a voluntary switch the estimators call a mistake, or
                         whose Pokémon fainted before acting / lost half its
                         HP on the turn it came in
wasted_turn              our move failed (``-fail``), excluding immunities
poor_setup               a setup move chosen while their likely attack had a
                         >=50% chance to KO the setter
endgame_mistake          an estimated mistake with both sides down to two
                         Pokémon or fewer
incorrect_prediction     the opponent's actual reply (known afterwards)
                         made the choice cost >= ``MISTAKE`` against the best
                         response to that reply; split by whether the choice
                         was the engine-style "they will attack" play
                         (``unexpected_switch``) or a read that failed
                         (``read_failed``)
preventable_sweep        one opposing Pokémon knocked out three or more, and
                         during its run the side missed a KO on it or made an
                         estimated mistake

Each failure carries:

* ``impact``      estimated win probability lost, from the value network
                  where it applies, else the estimators' regret in HP bars
                  divided by the network's exchange scale (HP bars per unit
                  of win probability). For a sweep, the largest impact among
                  its evidence decisions.
* ``confidence``  in [0, 1]: the analysis estimate's confidence, or for
                  definitional categories (missed KO, immunity, failed
                  move) a fixed 0.9 times the information discount.

Ranking (``rank``) per category: count, rate per 100 decisions, mean
impact, mean confidence, and ``priority`` = count x mean impact x mean
confidence (expected win probability lost, confidence-weighted).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

from psbot.analysis import move_kind
from psbot.replays.analyze import MISTAKE, NEAR_BEST, base_label

CATEGORIES = (
    "preventable_sweep", "missed_ko", "bad_switch", "wasted_turn", "incorrect_immunity",
    "poor_setup", "endgame_mistake", "incorrect_prediction",
)  # fmt: skip
DEFAULT_SCALE = 4.745  # HP bars per unit of win probability (Phase D value network)
SURE_KO, CHOSE_KO = 0.95, 0.5
DEFINITE = 0.9


@dataclass
class Failure:
    category: str
    battle: str
    side: str
    turn: int
    decision: int | None
    impact: float
    confidence: float
    detail: str
    kind: str | None = None
    evidence: list[int] = field(default_factory=list)  # decision numbers


def _info(decision: dict[str, Any]) -> float:
    opp = decision.get("opponent_active") or {}
    unrevealed = max(0, 4 - len(opp.get("revealed_moves", [])))
    return max(0.3, 1.0 - 0.08 * unrevealed - 0.04 * decision.get("opponent_unseen", 0))


def _impact(analysis: dict[str, Any], scale: float, best: str | None = None) -> float:
    """Win probability lost by the selected action, by the best available
    estimate: value network (if both actions have values), else regret."""
    selected = base_label(analysis["selected"])
    value = (analysis.get("value") or {}).get("after_attack") or {}
    if best is not None and best in value and selected in value:
        return max(0.0, value[best] - value[selected])
    estimators = analysis.get("estimators") or {}
    regret = estimators.get("search_attack", estimators.get("engine", {})).get("regret")
    return max(0.0, float(regret or 0.0)) / scale


def _our_move_outcome(events: Sequence[Sequence[str]], side: str) -> dict[str, bool]:
    """What happened to our first move in a stretch of our log."""
    out = {"moved": False, "immune": False, "failed": False, "missed": False}
    ours = False
    for event in events:
        if not event:
            continue
        kind = event[0]
        if kind == "move" and len(event) > 1:
            if out["moved"] and ours:
                break
            ours = event[1].startswith(side)
            if ours and not any(a.startswith("[from]") for a in event[3:]):
                out["moved"] = True
            continue
        if kind in ("turn", "upkeep") and out["moved"]:
            break
        if ours and out["moved"]:
            target = event[1] if len(event) > 1 else ""
            if kind == "-immune" and not target.startswith(side):
                out["immune"] = True
            elif kind == "-fail":
                out["failed"] = True
            elif kind == "-miss":
                out["missed"] = True
    return out


def _remaining(decision: dict[str, Any]) -> tuple[int, int]:
    ours = sum(1 for m in [decision["active"], *decision["bench"]] if m and not m["fainted"])
    theirs_seen = [m for m in [decision["opponent_active"], *decision["opponent_bench"]] if m]
    theirs = sum(1 for m in theirs_seen if not m["fainted"]) + decision["opponent_unseen"]
    return ours, theirs


def _kos_by(events: Sequence[Sequence[str]], side: str) -> dict[str, list[int]]:
    """Opposing Pokémon -> the event positions where ours fainted while it was in."""
    active: str | None = None
    kos: dict[str, list[int]] = defaultdict(list)
    for i, event in enumerate(events):
        if not event or len(event) < 2:
            continue
        who = event[1][:2]
        if event[0] in ("switch", "drag", "replace") and who != side:
            active = event[1][:2] + event[1][3:]
        elif event[0] == "faint" and who == side and active is not None:
            kos[active].append(i)
    return kos


def detect_side(
    battle: str,
    side: str,
    record_side: dict[str, Any],
    analyses: Sequence[dict[str, Any]],
    scale: float = DEFAULT_SCALE,
) -> list[Failure]:
    decisions, events = record_side["decisions"], record_side["events"]
    found: list[Failure] = []
    flagged: dict[int, list[Failure]] = defaultdict(list)

    def add(f: Failure) -> None:
        found.append(f)
        if f.decision is not None:
            flagged[f.decision].append(f)

    for k, (d, a) in enumerate(zip(decisions, analyses)):
        if a.get("trivial") or "error" in a:
            continue
        selected = base_label(d["selected"]["action"])
        estimate = a.get("estimate") or {}
        confident_mistake = estimate.get("quality") == "mistake" and estimate.get("confidence", 0) >= 0.5
        nxt = decisions[k + 1]["event_index"] if k + 1 < len(decisions) else len(events)
        outcome = _our_move_outcome(events[d["event_index"] : nxt], side)
        damage = {f"move {m['move']}": m for m in a.get("damage", [])}
        opp_choice = (d.get("labels") or {}).get("opponent_choice") or {}
        opp_switched = str(opp_choice.get("action", "")).startswith("switch")

        # missed KO
        sure = [label for label, m in damage.items() if m["ko"] >= SURE_KO and m["first"]]
        if sure and d["request_kind"] == "move":
            took = selected in damage and damage[selected]["ko"] >= CHOSE_KO
            if not took:
                best = max(sure, key=lambda label: damage[label]["ko"])
                add(Failure("missed_ko", battle, side, d["turn"], k, _impact(a, scale, best), DEFINITE * _info(d),
                            f"chose {selected}; {best} had {damage[best]['ko']:.0%} to KO first"
                            + (" (they switched out)" if opp_switched else ""),
                            kind="they_switched" if opp_switched else None))  # fmt: skip

        # immunity
        if selected.startswith("move") and outcome["immune"]:
            predicted = damage.get(selected, {}).get("immune", False)
            if predicted:
                add(Failure("incorrect_immunity", battle, side, d["turn"], k, _impact(a, scale), DEFINITE * _info(d),
                            f"{selected} into a visible immunity"))  # fmt: skip
            # Not visible beforehand: a switch-in or hidden ability; counted under predictions.

        # wasted turn
        if selected.startswith("move") and outcome["failed"] and not outcome["immune"]:
            add(Failure("wasted_turn", battle, side, d["turn"], k, _impact(a, scale), DEFINITE * _info(d),
                        f"{selected} failed"))  # fmt: skip

        # bad switch
        if d["request_kind"] == "move" and selected.startswith("switch"):
            species = selected.split(" ", 1)[1]
            before = next((m["hp"] for m in d["bench"] if m["species"] == species), None)
            after_d = decisions[k + 1] if k + 1 < len(decisions) else None
            after = None
            fainted_before_acting = False
            if after_d is not None:
                mon = next((m for m in [after_d["active"], *after_d["bench"]] if m and m["species"] == species), None)
                after = mon["hp"] if mon else None
                fainted_before_acting = bool(mon and mon["fainted"] and after_d["request_kind"] == "switch")
            big_hit = before is not None and after is not None and before - after >= 0.5
            if confident_mistake or fainted_before_acting or big_hit:
                why = ("fainted before acting" if fainted_before_acting else
                       f"lost {before - after:.0%} coming in" if big_hit else "estimated mistake")  # fmt: skip
                conf = estimate.get("confidence", 0.5) if confident_mistake else 0.6 * _info(d)
                impact = _impact(a, scale) if confident_mistake else (before - (after or 0.0)) / scale if before else 0.0
                add(Failure("bad_switch", battle, side, d["turn"], k, impact, conf, f"switched to {species}: {why}",
                            kind="outcome" if not confident_mistake else "estimate"))  # fmt: skip

        # poor setup
        if selected.startswith("move") and move_kind(selected.split(" ", 1)[1]) == "setup":
            threat = a.get("threat") or {}
            if threat.get("ko", 0) >= 0.5 or confident_mistake:
                add(Failure("poor_setup", battle, side, d["turn"], k, _impact(a, scale),
                            estimate.get("confidence", 0.5) if confident_mistake else 0.7 * _info(d),
                            f"{selected} while their {threat.get('move')} had {threat.get('ko', 0):.0%} to KO"))  # fmt: skip

        # endgame
        ours, theirs = _remaining(d)
        if ours <= 2 and theirs <= 2 and confident_mistake:
            add(Failure("endgame_mistake", battle, side, d["turn"], k, _impact(a, scale), estimate["confidence"],
                        f"{ours} v {theirs}: chose {selected}, estimators prefer "
                        f"{(a.get('estimators') or {}).get('search_attack', a.get('estimators', {}).get('engine', {})).get('best')}"))  # fmt: skip

        # predictions, judged after the fact against the reply they actually made
        search = a.get("search")
        if search and opp_choice and d["request_kind"] == "move":
            reply = opp_choice["action"]
            column = search["replies"].index(reply) if reply in search["replies"] else (0 if not opp_switched else None)
            labels = [base_label(x["action"]) for x in a["engine"]["actions"]]
            if column is not None and selected in labels:
                payoff = search["payoff"]
                col = [row[column] for row in payoff]
                ex_post = max(col) - col[labels.index(selected)]
                ante = (a.get("estimators") or {}).get("search_attack", {}).get("regret", 0.0)
                if ex_post >= MISTAKE:
                    kind = "unexpected_switch" if ante <= NEAR_BEST and opp_switched else "read_failed" if ante > NEAR_BEST else "other"
                    if kind != "other":
                        add(Failure("incorrect_prediction", battle, side, d["turn"], k, ex_post / scale,
                                    0.8 * _info(d), f"chose {selected}; they {reply}; best vs that was "
                                    f"{labels[col.index(max(col))]} (+{ex_post:.2f} HP bars)", kind=kind))  # fmt: skip

    # preventable sweeps
    for sweeper, positions in _kos_by(events, side).items():
        if len(positions) < 3:
            continue
        start = next((i for i, e in enumerate(events) if len(e) > 1 and e[0] in ("switch", "drag") and e[1][:2] + e[1][3:] == sweeper), 0)
        window = [k for k, d in enumerate(decisions) if start <= d["event_index"] <= positions[2]]
        evidence = [k for k in window if any(f.category in ("missed_ko", "endgame_mistake", "poor_setup", "bad_switch") or
                                               (f.category == "incorrect_prediction") for f in flagged.get(k, []))]  # fmt: skip
        evidence += [k for k in window if k not in evidence and (analyses[k].get("estimate") or {}).get("quality") == "mistake"
                     and (analyses[k].get("estimate") or {}).get("confidence", 0) >= 0.5]  # fmt: skip
        if evidence:
            impacts = [_impact(analyses[k], scale) for k in evidence]
            confs = [(analyses[k].get("estimate") or {}).get("confidence", 0.5) for k in evidence]
            add(Failure("preventable_sweep", battle, side, decisions[window[0]]["turn"] if window else 0, None,
                        max(impacts), max(confs), f"{sweeper.split(': ', 1)[1]} took {len(positions)} KOs; "
                        f"{len(evidence)} avoidable decision(s) during its run", evidence=sorted(evidence)))  # fmt: skip
    return found


def rank(failures: Iterable[Failure], n_decisions: int, n_battles: int) -> list[dict[str, Any]]:
    groups: dict[str, list[Failure]] = defaultdict(list)
    for f in failures:
        groups[f.category].append(f)
    rows = []
    for category in CATEGORIES:
        items = groups.get(category, [])
        if not items:
            rows.append({"category": category, "count": 0, "per_100_decisions": 0.0, "per_battle": 0.0,
                         "mean_impact": 0.0, "mean_confidence": 0.0, "priority": 0.0, "kinds": {}})  # fmt: skip
            continue
        mean_impact = sum(f.impact for f in items) / len(items)
        mean_conf = sum(f.confidence for f in items) / len(items)
        kinds: dict[str, int] = defaultdict(int)
        for f in items:
            if f.kind:
                kinds[f.kind] += 1
        rows.append({
            "category": category,
            "count": len(items),
            "per_100_decisions": round(100 * len(items) / max(n_decisions, 1), 2),
            "per_battle": round(len(items) / max(n_battles, 1), 3),
            "mean_impact": round(mean_impact, 4),
            "mean_confidence": round(mean_conf, 3),
            "priority": round(len(items) * mean_impact * mean_conf, 3),
            "kinds": dict(kinds),
        })  # fmt: skip
    return sorted(rows, key=lambda r: -r["priority"])


def failure_dict(f: Failure) -> dict[str, Any]:
    out = asdict(f)
    out["impact"] = round(f.impact, 4)
    out["confidence"] = round(f.confidence, 3)
    return out
