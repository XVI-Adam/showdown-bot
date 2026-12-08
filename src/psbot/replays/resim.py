"""Re-run replays through the simulator and check they reproduce exactly.

``scripts/showdown/resim.js`` re-runs an inputlog with the simulator's own
``Battle`` class and returns:

* the full battle log, secrets included, with ``|split|pN`` markers;
* every request the server sent each player, with its position in the log;
* every choice from the inputlog, whether it was accepted, its position,
  and which request it answered;
* both teams as generated (ground truth; never part of an observation).

**Verification.** A replay's ``log`` is the simulator's omniscient channel
(exact HP for both sides). The re-run counts only if its omniscient channel
equals the replay's log line for line, ignoring lines the server adds
around the battle (timestamps, joins, chat, rating and ladder messages,
badges). One differing line and the re-run is rejected and the replay is
left to the public-log parser, never patched.

Results are cached in ``data/replays/resim/<NN>/<id>.json.gz`` so each replay
is re-run once.

**Channels.** ``channel_lines(log, c)`` is the simulator's
``extractChannelMessages`` in Python: ``|split|pN`` is followed by a secret
line (for player N and the omniscient channel -1) and a public one (for
everyone else, including spectators, channel 0). Player N's channel is
exactly what that player's client received: their own Pokémon's exact HP,
the opponent's in percent.
"""

from __future__ import annotations

import gzip
import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from psbot.config import PROJECT_ROOT
from psbot.replays import sims
from psbot.replays.store import ReplayStore, _atomic_write

logger = logging.getLogger(__name__)

RESIM_JS: Path = PROJECT_ROOT / "scripts" / "showdown" / "resim.js"
RESIM_SCHEMA = "psbot.resim/1"
_SPLIT = re.compile(r"^\|split\|p([1-4])$")

# Server-side additions around the battle, absent from a bare simulator run.
IGNORED_FOR_VERIFY = frozenset(
    {
        "", "t:", "j", "J", "l", "L", "n", "N", "c", "c:", "chat", "raw", "html", "uhtml",
        "uhtmlchange", "inactive", "inactiveoff", "badge", "player", "-message", "bigerror",
        "debug", "seed", "error",
    }
)  # fmt: skip


def channel_lines(log: Sequence[str], channel: int) -> tuple[list[str], list[int]]:
    """The lines ``channel`` sees (-1 omniscient, 0 spectators, 1/2 players),
    and for each raw position i the number of channel lines from ``log[:i]``."""
    out: list[str] = []
    positions = [0] * (len(log) + 1)
    i = 0
    while i < len(log):
        match = _SPLIT.match(log[i])
        if match and i + 2 < len(log):
            secret, shared = log[i + 1], log[i + 2]
            line = secret if channel == -1 or int(match.group(1)) == channel else shared
            if line:
                out.append(line)
            for j in range(i + 1, i + 4):
                positions[j] = len(out)
            i += 3
            continue
        if log[i]:
            out.append(log[i])
        i += 1
        positions[i] = len(out)
    return out, positions


def battle_lines(lines: Iterable[str]) -> list[str]:
    return [line for line in lines if line.startswith("|") and line.split("|")[1] not in IGNORED_FOR_VERIFY]


def first_difference(a: Sequence[str], b: Sequence[str]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def verify(result: dict[str, Any], replay: dict[str, Any]) -> int | None:
    """None if the re-run reproduces the replay, else the first differing
    battle line."""
    if not result.get("ok"):
        return 0
    ours = battle_lines(channel_lines(result["log"], -1)[0])
    theirs = battle_lines(replay["log"].split("\n"))
    return first_difference(ours, theirs)


def run_resim(sim_dir: Path, jobs: Sequence[dict[str, str]], timeout: float = 1800) -> list[dict[str, Any]]:
    """Re-run ``jobs`` ({id, inputlog}) on the simulator in ``sim_dir``."""
    if not jobs:
        return []
    payload = "".join(json.dumps({"id": j["id"], "inputlog": j["inputlog"]}) + "\n" for j in jobs)
    done = subprocess.run(
        ["node", str(RESIM_JS), str(sim_dir)], input=payload, capture_output=True, text=True, timeout=timeout
    )
    if done.returncode != 0:
        raise RuntimeError(f"resim.js failed: {done.stderr.strip()[-500:]}")
    results = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    if len(results) != len(jobs):
        raise RuntimeError(f"resim.js returned {len(results)} results for {len(jobs)} jobs")
    return results


# ------------------------------------------------------------------- cache


class ResimCache:
    def __init__(self, store: ReplayStore) -> None:
        self.dir = store.root / "resim"
        self.store = store

    def path(self, replay_id: str) -> Path:
        raw = self.store.raw_path(replay_id)
        return self.dir / raw.parent.name / raw.name

    def has(self, replay_id: str) -> bool:
        return self.path(replay_id).exists()

    def load(self, replay_id: str) -> dict[str, Any]:
        with gzip.open(self.path(replay_id), "rb") as fh:
            return json.loads(fh.read().decode("utf-8"))

    def save(self, entry: dict[str, Any]) -> None:
        body = json.dumps(entry, ensure_ascii=False).encode("utf-8")
        _atomic_write(self.path(entry["id"]), gzip.compress(body, mtime=0))


@dataclass
class ResimReport:
    versions: int = 0
    built: int = 0
    build_failed: int = 0
    replays: int = 0
    verified: int = 0
    mismatched: int = 0
    errored: int = 0


def resimulate(
    store: ReplayStore,
    *,
    keep_builds: bool = False,
    min_per_version: int = 1,
    limit: int | None = None,
    allow_build: bool = True,
) -> ResimReport:
    """Re-run every valid, resimulable replay that has no cached result yet,
    one simulator version at a time. Each cache entry records the version
    used and whether it verified; unverified entries keep only the reason."""
    cache = ResimCache(store)
    by_version: dict[str, list[str]] = {}
    for row in store.rows():
        if row.get("valid") and row.get("resimulable") and not cache.has(row["id"]):
            by_version.setdefault(row["sim_version"], []).append(row["id"])
    report = ResimReport()
    order = sorted(by_version.items(), key=lambda kv: -len(kv[1]))
    for version, ids in order:
        if len(ids) < min_per_version:
            continue
        if limit is not None and report.replays >= limit:
            break
        report.versions += 1
        was_built = sims.is_built(version)
        if not was_built and not allow_build:
            continue
        try:
            sim_dir = sims.ensure_build(version)
        except (sims.BuildError, ValueError, OSError, subprocess.SubprocessError) as exc:
            logger.warning("version %s: %s", version[:10], exc)
            report.build_failed += 1
            for replay_id in ids:
                cache.save({"schema": RESIM_SCHEMA, "id": replay_id, "sim_version": version,
                            "verified": False, "reason": "build_failed", "detail": str(exc)[:300]})  # fmt: skip
            continue
        report.built += int(not was_built)
        try:
            replays = {replay_id: store.load(replay_id) for replay_id in ids}
            results = run_resim(sim_dir, [{"id": i, "inputlog": d["inputlog"]} for i, d in replays.items()])
            for result in results:
                report.replays += 1
                replay = replays[result["id"]]
                mismatch = verify(result, replay)
                entry = {"schema": RESIM_SCHEMA, "id": result["id"], "sim_version": version}
                if not result.get("ok"):
                    report.errored += 1
                    entry.update(verified=False, reason="error", detail=result.get("error"))
                elif mismatch is not None:
                    report.mismatched += 1
                    entry.update(verified=False, reason="mismatch", mismatch_at=mismatch)
                else:
                    report.verified += 1
                    entry.update(
                        verified=True,
                        log=result["log"],
                        requests=result["requests"],
                        choices=result["choices"],
                        teams=result["teams"],
                    )
                cache.save(entry)
        finally:
            if not was_built and not keep_builds:
                sims.remove_build(version)
    return report
