"""Turn a verified re-run into each player's decisions, as that player saw them.

For player N the input is **only**:

* channel N of the re-run log: exactly what N's client was sent (their own
  Pokémon's exact HP and private details, the opponent's HP in percent and
  nothing the opponent has not shown);
* the requests the server sent N (their own team, legal moves and switches);
* N's own accepted choices.

Those are fed, in the order a live client receives them, into poke-env's
``Battle``, the same object our agents play with, and every decision is
snapshotted by ``psbot.dataset.human.battle_snapshot``, the same code that
records our live battles. So a replay decision and a live decision have the
same fields, the same knowledge labels (revealed / inferred / unknown) and
the same observation vector.

The opponent's data enters a decision in one place only: ``labels``, which
holds what the opponent actually chose in the same round (the target for
opponent-action prediction). Labels are never inputs; the dataset builders
read them separately. ``build_side`` has no parameter through which the
opponent's channel, requests or team could reach an observation, and the
tests tamper with all three to check that.

Record layout (schema ``psbot.replay_battle/1``), one per replay::

    schema, replay_id, tier ("resim"), sim_version, rating, uploadtime,
    end, turns, winner_side, players {p1, p2} (pseudonyms)
    sides.pN:
        won          true / false / null (tie)
        events       channel N, as lists, minus chat/joins (names pseudonymized)
        decisions    one per answered request, in order (below)
        issues       anything the parser could not reconcile (empty if clean)
    hidden          {teams: {p1, p2}} the generated teams; ground truth for
                    validation and evaluation only, never an observation

    decision: every field of a live decision (psbot.dataset.schema) except
    heuristic/policy, plus
        request_kind    "move" | "switch" (a forced replacement)
        selected        {action, index, choice} the player's actual choice;
                        choice is the raw command, index is in the 26-action
                        space or null when it has no slot there
        labels          {opponent_choice: {action, choice} | null}
"""

from __future__ import annotations

import copy
import logging
from typing import Any, Callable, Sequence

from poke_env.battle import Battle
from poke_env.data import to_id_str

from psbot.dataset.human import battle_snapshot, scrub_events
from psbot.dataset.revealed import Revealed, RevealTracker
from psbot.dataset.schema import DROPPED_EVENTS, OBSERVATION_SIZES, Issue, _check_opponent
from psbot.replays.resim import channel_lines
from psbot.rl.observation import embed_battle

logger = logging.getLogger(__name__)

REPLAY_SCHEMA = "psbot.replay_battle/1"
SIDES = ("p1", "p2")
_IGNORED = frozenset({"t:", "expire", "uhtmlchange", "tempnotify", "tempnotifyoff", "badge"})
_quiet = logging.getLogger("psbot.replays.poke_env")
_quiet.setLevel(logging.ERROR)


def _species(details: str) -> str:
    return to_id_str(details.split(",")[0])


def choice_label(choice: str, request: dict[str, Any] | None) -> str:
    """The raw command ("move 2 terastallize", "switch 4") as the label our
    agents use ("move earthquake +tera", "switch garchomp")."""
    parts = choice.split()
    if not parts:
        return "?"
    kind = parts[0]
    request = request or {}
    if kind == "move" and len(parts) > 1:
        arg, tera = parts[1], "terastallize" in parts[2:]
        moves = (request.get("active") or [{}])[0].get("moves", [])
        if arg.isdigit() and 0 < int(arg) <= len(moves):
            move = moves[int(arg) - 1].get("id") or to_id_str(moves[int(arg) - 1].get("move", ""))
        else:
            move = to_id_str(arg)
        return f"move {move}" + (" +tera" if tera else "")
    if kind == "switch" and len(parts) > 1:
        team = (request.get("side") or {}).get("pokemon", [])
        arg = " ".join(parts[1:])
        if arg.isdigit() and 0 < int(arg) <= len(team):
            return f"switch {_species(team[int(arg) - 1]['details'])}"
        for mon in team:
            if to_id_str(mon.get("ident", "").split(": ", 1)[-1]) == to_id_str(arg):
                return f"switch {_species(mon['details'])}"
        return f"switch {to_id_str(arg)}"
    return kind  # "default", "pass", "team ..."


def final_choices(choices: Sequence[dict[str, Any]], side: str) -> dict[int, dict[str, Any]]:
    """request_seq -> the choice that stood for it (undo cancels the last one)."""
    standing: dict[int, dict[str, Any]] = {}
    for choice in choices:
        if choice["side"] != side:
            continue
        seq = choice["request_seq"]
        if choice["choice"] == "undo":
            standing.pop(seq, None)
        elif choice["accepted"]:
            standing[seq] = choice
    return standing


def _observation(battle: Battle, issues: list[str]) -> dict[str, Any] | None:
    """The 112-feature encoding the learned agents use (psbot.rl.observation)."""
    try:
        values = [round(float(x), 4) for x in embed_battle(battle)]
    except Exception as exc:
        issues.append(f"observation turn {battle.turn}: {type(exc).__name__}: {exc}"[:200])
        return None
    return {"size": len(values), "values": values}


def _feed(battle: Battle, line: str, issues: list[str]) -> None:
    split = line.split("|")
    if len(split) < 2 or split[1] in _IGNORED:
        return
    try:
        if split[1] == "win" and len(split) > 2:
            battle.won_by(split[2])
        elif split[1] == "tie":
            battle.tied()
        else:
            battle.parse_message(split)
    except Exception as exc:  # poke-env cannot follow this line
        issues.append(f"parse {line[:80]!r}: {type(exc).__name__}: {exc}"[:200])


def build_side(
    log: Sequence[str],
    requests: Sequence[dict[str, Any]],
    choices: Sequence[dict[str, Any]],
    side: str,
    username: str,
    battle_tag: str = "battle-gen9randombattle-0",
    on_decision: Callable[[Battle, dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[list[str]], list[str]]:
    """Decisions of ``side``, from that side's channel and requests only.

    ``log`` is the re-run's raw log (with split markers); only channel
    ``side`` of it is read. ``requests`` and ``choices`` are filtered to
    ``side`` here, so passing both sides' is safe.

    ``on_decision(battle, entry)`` is called at every decision with the live
    battle object, for analysis that needs more than the snapshot
    (``psbot.replays.analyze``); it sees exactly what the player saw.

    Returns (decisions, channel events as lists, issues).
    """
    channel = SIDES.index(side) + 1
    lines, positions = channel_lines(log, channel)
    own_requests = [(seq, r) for seq, r in enumerate(requests) if r["side"] == side]
    standing = final_choices(choices, side)

    battle = Battle(battle_tag, username, _quiet, gen=9)
    tracker = RevealTracker()
    events: list[list[str]] = []
    issues: list[str] = []
    fed = 0
    decisions: list[dict[str, Any]] = []

    def feed_until(count: int) -> None:
        nonlocal fed
        while fed < count and fed < len(lines):
            line = lines[fed]
            _feed(battle, line, issues)
            event = line.split("|")[1:]
            events.append(event)
            tracker.update([event])
            fed += 1

    for seq, sent in own_requests:
        feed_until(positions[min(sent["log_index"], len(log))])
        if not sent["request"]:
            continue  # "|request|null": nothing to decide (a live client skips it too)
        request = copy.deepcopy(sent["request"])
        try:
            battle.parse_request(request)
        except Exception as exc:
            issues.append(f"request {seq}: {type(exc).__name__}: {exc}"[:200])
            continue
        choice = standing.get(seq)
        if choice is None:
            continue  # a wait request, or one the player never answered
        feed_until(positions[min(choice["log_index"], len(log))])
        entry = battle_snapshot(battle, tracker)
        entry["request_kind"] = "switch" if request.get("forceSwitch") else "move"
        label = choice_label(choice["choice"], request)
        index = next((a["index"] for a in entry["legal_actions"] if a["action"] == label), None)
        if index is None and label not in {a["action"] for a in entry["legal_actions"]}:
            issues.append(f"turn {entry['turn']}: choice {choice['choice']!r} -> {label!r} not among legal actions")
        entry["selected"] = {"action": label, "index": index, "choice": choice["choice"]}
        entry["observation"] = _observation(battle, issues)
        if on_decision is not None:
            on_decision(battle, entry)
        entry["_request_log_index"] = sent["log_index"]  # pairs rounds; removed below
        decisions.append(entry)
    feed_until(len(lines))
    return decisions, events, issues


def _pair_rounds(sides: dict[str, list[dict[str, Any]]], labels_from: dict[str, dict[int, str]]) -> None:
    """Attach to each decision what the opponent chose in the same round:
    requests sent together (same log position) belong to one round."""
    for side, decisions in sides.items():
        other = SIDES[1 - SIDES.index(side)]
        for decision in decisions:
            key = decision.pop("_request_log_index")
            chosen = labels_from[other].get(key)
            decision["labels"] = {"opponent_choice": chosen}


def build_record(
    replay: dict[str, Any],
    row: dict[str, Any],
    resim: dict[str, Any],
    pseudonymize: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """The full record for one verified replay (see the module docstring)."""
    if not resim.get("verified"):
        raise ValueError(f"{resim.get('id')}: re-run not verified ({resim.get('reason')})")
    names = dict(zip(SIDES, row["players"]))
    alias = {side: (pseudonymize(name) if pseudonymize and name else name) for side, name in names.items()}
    tag = f"battle-{replay['id']}"

    sides: dict[str, dict[str, Any]] = {}
    decisions_by_side: dict[str, list[dict[str, Any]]] = {}
    opponent_labels: dict[str, dict[int, dict[str, str]]] = {}
    for side in SIDES:
        decisions, events, issues = build_side(
            resim["log"], resim["requests"], resim["choices"], side, names[side] or side, tag
        )
        decisions_by_side[side] = decisions
        opponent_labels[side] = {
            d["_request_log_index"]: {"action": d["selected"]["action"], "choice": d["selected"]["choice"]}
            for d in decisions
        }
        keep = [bool(e) and e[0] not in DROPPED_EVENTS for e in events]
        kept = [e for e, k in zip(events, keep) if k]
        saved_index = [0]
        for k in keep:
            saved_index.append(saved_index[-1] + int(k))
        for decision in decisions:  # positions in the saved (filtered) events
            decision["event_index"] = saved_index[min(decision["event_index"], len(events))]
        if pseudonymize:
            for s in SIDES:
                if names[s]:
                    kept = scrub_events(kept, names[s], s, alias[s])
        won = None if row.get("winner_side") is None else row["winner_side"] == side
        sides[side] = {"won": won, "events": kept, "decisions": decisions, "issues": issues}
    _pair_rounds(decisions_by_side, opponent_labels)

    return {
        "schema": REPLAY_SCHEMA,
        "replay_id": replay["id"],
        "tier": "resim",
        "sim_version": resim["sim_version"],
        "rating": row.get("rating"),
        "uploadtime": row.get("uploadtime"),
        "end": row.get("end"),
        "turns": row.get("turns"),
        "winner_side": row.get("winner_side"),
        "players": alias,
        "sides": sides,
        "hidden": {"teams": resim["teams"]},
    }


# ---------------------------------------------------------------- validation

_DECISION_KEYS = (
    "turn", "event_index", "forced_switch", "active", "bench", "opponent_active", "opponent_bench",
    "opponent_unseen", "field", "action_mask", "legal_actions", "selected", "observation",
    "request_kind", "labels",
)  # fmt: skip


def _percent_hp(hp: float) -> bool:
    """Opposing HP reaches a player as a whole percentage (HP Percentage Mod)."""
    return abs(hp * 100 - round(hp * 100)) < 1e-3


def validate_record(record: dict[str, Any]) -> list[Issue]:
    """Check one replay record. The leakage checks, per side and decision:

    * every opponent fact marked "revealed" is in that side's log at that
      point, and every fact the log revealed is marked so (the live-record
      validator's rule, ``psbot.dataset.schema``);
    * opposing HP is a whole percentage, never exact;
    * nothing beyond the known Pokémon: seen + unseen opposing Pokémon is 6;
    * the selected action is legal, the mask matches the legal actions, and
      the observation has the agents' size and range.
    """
    issues: list[Issue] = []
    rid = str(record.get("replay_id", "?"))
    if record.get("schema") != REPLAY_SCHEMA:
        return [Issue("error", rid, f"schema is {record.get('schema')!r}")]
    for side in SIDES:
        data = record["sides"][side]
        events = data["events"]
        for problem in data["issues"]:
            issues.append(Issue("warning", f"{rid} {side}", problem))
        tracker, text_upto, log_text, last = RevealTracker(), 0, "", 0
        for number, d in enumerate(data["decisions"]):
            where = f"{rid} {side} decision {number} (turn {d.get('turn')})"
            missing = [k for k in _DECISION_KEYS if k not in d]
            if missing:
                issues.append(Issue("error", where, f"missing fields: {', '.join(missing)}"))
                continue
            index = d["event_index"]
            if not last <= index <= len(events):
                issues.append(Issue("error", where, "event_index out of order or range"))
                index = max(last, min(index, len(events)))
            last = index
            mask, legal, selected = d["action_mask"], d["legal_actions"], d["selected"]
            if mask is not None:
                if [i for i, bit in enumerate(mask) if bit] != [a["index"] for a in legal]:
                    issues.append(Issue("error", where, "legal_actions do not match action_mask"))
                if selected["index"] is not None and not mask[selected["index"]]:
                    issues.append(Issue("error", where, f"selected {selected['action']!r} is not legal"))
            if selected["index"] is None and selected["action"] not in ("default", "pass"):
                issues.append(Issue("warning", where, f"selected {selected['action']!r} has no action index"))
            obs = d["observation"]
            if obs is None or obs["size"] != len(obs["values"]) or obs["size"] not in OBSERVATION_SIZES:
                issues.append(Issue("error", where, "missing or malformed observation"))
            elif any(not -1.0001 <= v <= 1.0001 for v in obs["values"]):
                issues.append(Issue("error", where, "observation value outside [-1, 1]"))

            tracker.update(events[tracker.n_events : index])
            log_text += " ".join(to_id_str(" ".join(e)) for e in events[text_upto:index]) + " "
            text_upto = index
            opponents = [d["opponent_active"], *d["opponent_bench"]]
            for mon in opponents:
                if mon is None:
                    continue
                _check_opponent(issues, where, mon, tracker.mons.get(mon["ident"], Revealed()), log_text)
                if not _percent_hp(mon["hp"]):
                    issues.append(Issue("error", where, f"{mon['ident']}: opposing HP {mon['hp']} is not a whole percentage"))
            if sum(m is not None for m in opponents) + d["opponent_unseen"] != 6:
                issues.append(Issue("error", where, "seen + unseen opposing Pokémon is not 6"))
            if any(m.get("ident", "")[:2] != side for m in [d["active"], *d["bench"]] if m):
                issues.append(Issue("error", where, "a Pokémon of the other side is listed as ours"))
    return issues
