"""Our own local battles as replays, so they go through the same pipeline.

With ``PSBOT_LOG_BATTLES=1 scripts/start_server.sh`` the local server writes
every finished battle to
``vendor/pokemon-showdown/logs/<YYYY-MM>/<format>/<date>/<id>.log.json``:
the omniscient log and the inputlog, the same two things a public replay
carries. ``import_logs`` converts each into the replay JSON shape and adds it
to a ``ReplayStore`` (by default a separate root, ``data/replays-local/``,
so bot battles never mix with human replays). From there ``resim``,
``parse`` and ``analyze`` work unchanged, which is how the champion's own
losses get the same failure analysis as anyone's.

The server's inputlog has no ``>version`` line; the pinned simulator commit
is added, and the re-run's line-for-line verification still decides whether
the battle is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from psbot.config import PROJECT_ROOT
from psbot.replays import sims
from psbot.replays.store import ReplayStore
from psbot.replays.validate import check_replay

SERVER_LOGS: Path = PROJECT_ROOT / "vendor" / "pokemon-showdown" / "logs"
LOCAL_ROOT: Path = PROJECT_ROOT / "data" / "replays-local"


def to_replay(data: dict[str, Any], path: Path, commit: str | None) -> dict[str, Any]:
    replay_id = path.name.removesuffix(".log.json")
    inputlog = list(data.get("inputLog") or [])
    if inputlog and not inputlog[0].startswith(">version") and commit:
        inputlog.insert(0, f">version {commit}")
    return {
        "id": replay_id,
        "format": data.get("format"),
        "formatid": replay_id.rsplit("-", 1)[0],
        "players": [data.get("p1"), data.get("p2")],
        "log": "\n".join(data.get("log") or []),
        "inputlog": "\n".join(inputlog),
        "uploadtime": int(path.stat().st_mtime),
        "rating": None,
        "private": 0,
        "password": None,
    }


def import_logs(
    store: ReplayStore, source: str, logs: Path = SERVER_LOGS, since: float | None = None
) -> dict[str, int]:
    """Add every server battle log (modified after ``since``, a Unix time)."""
    commit = sims.pinned_commit()
    counts = {"added": 0, "duplicate": 0, "invalid": 0}
    for path in sorted(logs.glob("*/*/*/*.log.json")):
        if since is not None and path.stat().st_mtime < since:
            continue
        replay = to_replay(json.loads(path.read_text(encoding="utf-8")), path, commit)
        check = check_replay(replay, replay["formatid"], min_turns=1)
        outcome = store.add(replay, source, check)
        if outcome == "added":
            counts["added"] += 1
            counts["invalid"] += int(not check.valid)
        else:
            counts["duplicate"] += 1
    return counts
