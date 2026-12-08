"""On-disk replay store: raw JSON exactly as downloaded, plus an index.

Layout under ``root`` (``data/replays/`` by default, git-ignored)::

    raw/<NN>/<replay id>.json.gz   the API's JSON, byte for byte, gzipped;
                                   NN = last two digits of the id's number
    index.jsonl                    one line per stored replay (below)
    state/<query>.json             collection cursors (psbot.replays.collect)

Index line::

    id, uploadtime, rating, formatid, players [p1, p2], winner_side,
    end ("normal" | "forfeit" | "timeout" | "tie"), turns, sim_version,
    resimulable, log_sha256, valid, reasons, notes, source, fetched_at,
    validator (version of the rules that produced valid/reasons)

Every fetched replay is kept, valid or not, so a change to the rules can be
re-applied (``revalidate``) without downloading again. Writes are atomic
(temporary file, then rename), and the raw file is written before its index
line, so a crash can leave a raw file without an index line but never the
reverse; ``reconcile`` indexes such files on the next start.

Duplicates are refused twice over: by id, and by ``log_sha256`` (the same
battle uploaded under two ids).
"""

from __future__ import annotations

import gzip
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from psbot.config import PROJECT_ROOT
from psbot.replays.api import valid_replay_id
from psbot.replays.validate import DEFAULT_FORMAT, MIN_TURNS, ReplayCheck, check_replay

DEFAULT_ROOT: Path = PROJECT_ROOT / "data" / "replays"
VALIDATOR_VERSION = 1


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


class ReplayStore:
    def __init__(self, root: Path = DEFAULT_ROOT) -> None:
        self.root = root
        self.raw_dir = root / "raw"
        self.index_path = root / "index.jsonl"
        self.state_dir = root / "state"
        self.root.mkdir(parents=True, exist_ok=True)
        self._ids: set[str] = set()
        self._hashes: set[str] = set()
        for row in self.rows():
            self._ids.add(row["id"])
            self._hashes.add(row["log_sha256"])

    # ------------------------------------------------------------- reading

    def raw_path(self, replay_id: str) -> Path:
        if not valid_replay_id(replay_id):
            raise ValueError(f"not a replay id: {replay_id!r}")
        number = replay_id.split("-")[1]
        return self.raw_dir / number[-2:].rjust(2, "0") / f"{replay_id}.json.gz"

    def has(self, replay_id: str) -> bool:
        return replay_id in self._ids

    def __len__(self) -> int:
        return len(self._ids)

    def load(self, replay_id: str) -> dict[str, Any]:
        with gzip.open(self.raw_path(replay_id), "rb") as fh:
            return json.loads(fh.read().decode("utf-8"))

    def rows(self) -> Iterator[dict[str, Any]]:
        """Index lines; a torn last line (crash mid-write) is skipped."""
        if not self.index_path.exists():
            return
        with self.index_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue

    # ------------------------------------------------------------- writing

    def add(self, data: dict[str, Any], source: str, check: ReplayCheck | None = None) -> str:
        """Store one replay. Returns "added", "duplicate_id" or "duplicate_log"."""
        check = check or check_replay(data)
        replay_id = check.meta["id"]
        if replay_id in self._ids:
            return "duplicate_id"
        if check.meta["log_sha256"] in self._hashes:
            return "duplicate_log"
        if not valid_replay_id(replay_id):
            raise ValueError(f"refusing to store replay with id {replay_id!r}")
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        _atomic_write(self.raw_path(replay_id), gzip.compress(raw, mtime=0))
        self._append_index(self._row(check, source))
        self._ids.add(replay_id)
        self._hashes.add(check.meta["log_sha256"])
        return "added"

    @staticmethod
    def _row(check: ReplayCheck, source: str, fetched_at: str | None = None) -> dict[str, Any]:
        return {
            **check.meta,
            "valid": check.valid,
            "reasons": check.reasons,
            "notes": check.notes,
            "source": source,
            "fetched_at": fetched_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "validator": VALIDATOR_VERSION,
        }

    def _append_index(self, row: dict[str, Any]) -> None:
        with self.index_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def reconcile(self, source: str = "reconciled") -> int:
        """Index raw files that have no index line (left by a crash)."""
        added = 0
        for path in sorted(self.raw_dir.glob("*/*.json.gz")):
            replay_id = path.name.removesuffix(".json.gz")
            if replay_id in self._ids or not valid_replay_id(replay_id):
                continue
            data = self.load(replay_id)
            check = check_replay(data)
            if check.meta["log_sha256"] in self._hashes:
                path.unlink()  # a duplicate battle that never got indexed
                continue
            self._append_index(self._row(check, source))
            self._ids.add(replay_id)
            self._hashes.add(check.meta["log_sha256"])
            added += 1
        return added

    def revalidate(self, format_id: str = DEFAULT_FORMAT, min_turns: int = MIN_TURNS) -> dict[str, int]:
        """Re-apply the current rules to every stored replay and rewrite the
        index atomically. Source and fetch time are kept."""
        rows, changed = [], 0
        for old in self.rows():
            check = check_replay(self.load(old["id"]), format_id, min_turns)
            row = self._row(check, old.get("source", "?"), old.get("fetched_at"))
            changed += int((row["valid"], row["reasons"]) != (old.get("valid"), old.get("reasons")))
            rows.append(row)
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        _atomic_write(self.index_path, body.encode("utf-8"))
        return {"replays": len(rows), "changed": changed}
