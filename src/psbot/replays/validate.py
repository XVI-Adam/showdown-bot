"""Is a downloaded replay a usable, complete Gen 9 Random Battle?

``check_replay`` reads the replay JSON and returns its metadata plus the
reasons it is unusable, if any. A replay is **valid** when:

* its id has the expected shape and its format is the one we collect;
* it is public (not private, no password);
* the log is a singles battle between two players with six Pokémon each,
  that started and has a result (``|win|`` or ``|tie|``);
* it did not end by forfeit or timeout before ``min_turns`` turns (a battle
  abandoned on turn 1 says nothing about play).

A battle that ends by forfeit later is valid and marked ``end: "forfeit"``:
people forfeit lost positions, and those positions are real.

Separately, ``resimulable`` says whether the ``inputlog`` holds everything a
re-run needs (simulator version, battle seed, both players' seeds). It does
not affect validity: Phase 2 parses replays without it from the public log
alone, in a separately labelled tier.

Nothing here judges the players or the battle's quality.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from psbot.replays.api import valid_replay_id

DEFAULT_FORMAT = "gen9randombattle"
MIN_TURNS = 3

_FORFEIT = re.compile(r"^(.+) forfeited\.$")
_TIMEOUT = re.compile(r"^(.+) (?:lost due to inactivity|has been inactive for too long)")


@dataclass
class ReplayCheck:
    valid: bool
    reasons: list[str] = field(default_factory=list)  # why it is invalid
    notes: list[str] = field(default_factory=list)  # usable, but worth knowing
    meta: dict[str, Any] = field(default_factory=dict)


def log_lines(log: str) -> list[list[str]]:
    """``"|move|p1a: X|Tackle"`` -> ``["move", "p1a: X", "Tackle"]``; lines
    that are not protocol messages are dropped."""
    return [line.split("|")[1:] for line in log.split("\n") if line.startswith("|")]


def log_sha256(log: str) -> str:
    """Hash of the battle itself: protocol lines minus timestamps, joins and
    leaves, so the same battle uploaded twice hashes the same."""
    kept = [
        line for line in log.split("\n")
        if line.startswith("|") and line.split("|")[1] not in ("t:", "j", "J", "l", "L", "n", "N", "c", "c:", "raw", "inactive")
    ]  # fmt: skip
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def parse_inputlog(inputlog: str | None) -> dict[str, Any]:
    """What a re-run needs from the inputlog, and whether it is all there."""
    info: dict[str, Any] = {"version": None, "format": None, "seed": None, "player_seeds": {}, "choices": 0}
    for line in (inputlog or "").split("\n"):
        command, _, rest = line.partition(" ")
        if command == ">version":
            info["version"] = rest.strip() or None
        elif command == ">start":
            options = _json(rest)
            info["format"] = options.get("formatid")
            info["seed"] = options.get("seed")
        elif command == ">player":
            side, _, options = rest.partition(" ")
            seed = _json(options).get("seed")
            if seed:
                info["player_seeds"][side] = seed
        elif command in (">p1", ">p2"):
            info["choices"] += 1
    info["complete"] = bool(
        info["version"] and info["seed"] and set(info["player_seeds"]) >= {"p1", "p2"} and info["choices"]
    )
    return info


def _json(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def check_replay(
    data: dict[str, Any], format_id: str = DEFAULT_FORMAT, min_turns: int = MIN_TURNS
) -> ReplayCheck:
    reasons: list[str] = []
    notes: list[str] = []
    replay_id = str(data.get("id", ""))
    log = data.get("log") if isinstance(data.get("log"), str) else ""
    lines = log_lines(log)

    if not valid_replay_id(replay_id):
        reasons.append("bad_id")
    if data.get("formatid") != format_id:
        reasons.append("wrong_format")
    if data.get("private") or data.get("password"):
        reasons.append("private")
    if not lines:
        reasons.append("empty_log")

    players: dict[str, str] = {}
    teamsize: dict[str, int] = {}
    gametype = None
    started = False
    turns = 0
    winner: str | None = None
    tie = False
    end = None
    for event in lines:
        kind, args = (event[0], event[1:]) if event else ("", [])
        if kind == "player" and len(args) >= 2 and args[1]:
            players.setdefault(args[0], args[1])  # a later "|player|p2|" marks them leaving
        elif kind == "teamsize" and len(args) >= 2 and args[1].isdigit():
            teamsize[args[0]] = int(args[1])
        elif kind == "gametype" and args:
            gametype = args[0]
        elif kind == "start":
            started = True
        elif kind == "turn" and args and args[0].isdigit():
            turns = int(args[0])
        elif kind == "win" and args:
            winner = args[0]
        elif kind == "tie":
            tie = True
        elif kind == "-message" and args:
            if _FORFEIT.match(args[0]):
                end = "forfeit"
            elif _TIMEOUT.match(args[0]):
                end = "timeout"

    if gametype != "singles":
        reasons.append("not_singles")
    if set(players) != {"p1", "p2"}:
        reasons.append("missing_player")
    if teamsize.get("p1") != 6 or teamsize.get("p2") != 6:
        reasons.append("teamsize_not_6")
    if not started:
        reasons.append("never_started")
    if winner is None and not tie:
        reasons.append("no_result")
    end = end or ("tie" if tie else "normal" if winner else None)
    if end in ("forfeit", "timeout") and turns < min_turns:
        reasons.append("ended_early")

    inputlog = parse_inputlog(data.get("inputlog") if isinstance(data.get("inputlog"), str) else None)
    if not inputlog["complete"]:
        notes.append("no_inputlog" if not data.get("inputlog") else "incomplete_inputlog")
    elif inputlog["format"] != format_id:
        notes.append("inputlog_format_mismatch")

    winner_side = next((side for side, name in players.items() if name == winner), None)
    meta = {
        "id": replay_id,
        "formatid": data.get("formatid"),
        "uploadtime": data.get("uploadtime"),
        "rating": data.get("rating"),
        "players": [players.get("p1"), players.get("p2")],
        "winner_side": winner_side,
        "end": end,
        "turns": turns,
        "sim_version": inputlog["version"],
        "resimulable": inputlog["complete"] and inputlog["format"] == format_id,
        "log_sha256": log_sha256(log),
    }
    return ReplayCheck(valid=not reasons, reasons=reasons, notes=notes, meta=meta)
