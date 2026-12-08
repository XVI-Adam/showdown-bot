"""Resumable replay collection: walk search pages, fetch, validate, store.

A **query** is a format plus an optional user and a sort order. Each query
has its own cursor in ``state/<query key>.json``, saved after every page, so
an interrupted run (Ctrl-C, budget spent, network down) continues where it
stopped. Replays already in the store are never fetched again.

Walks:

``time`` (default)
    Backfill: newest to oldest via ``before``. The cursor is the oldest
    ``uploadtime`` seen plus one (``before`` is strict, so replays sharing
    that second are fetched again and dropped by id rather than skipped).
    If a whole page shares one second the cursor cannot advance that way;
    it then steps past the second and counts a possible gap.
    ``--refresh`` walks from the newest instead, until it reaches replays
    uploaded before the previous refresh, so new uploads are picked up
    without restarting the backfill.
``rating``
    Highest rated first, by ``page``. Ratings and uploads change while we
    walk, so this order is a snapshot at best; duplicates are dropped by id.

Filters applied to search results before fetching (to save requests):
``min_rating`` (unrated replays are skipped when it is set) and private
replays. Everything fetched is stored, valid or not (see ``store``).
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from psbot.replays.api import PAGE_SIZE, ApiError, BudgetExhausted, ReplayApi, valid_replay_id
from psbot.replays.store import ReplayStore, _atomic_write
from psbot.replays.validate import DEFAULT_FORMAT, check_replay

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Query:
    format_id: str = DEFAULT_FORMAT
    user: str | None = None
    sort: str = "time"  # "time" | "rating"
    label: str | None = None  # stored as each replay's source; defaults to the key

    def __post_init__(self) -> None:
        if self.sort not in ("time", "rating"):
            raise ValueError(f"sort must be 'time' or 'rating', not {self.sort!r}")

    @property
    def key(self) -> str:
        """File-safe and stable. A username is hashed, not written out."""
        parts = [self.format_id, self.sort]
        if self.user:
            parts.append("user-" + hashlib.sha256(self.user.lower().encode()).hexdigest()[:10])
        return "_".join(parts)

    @property
    def source(self) -> str:
        return self.label or self.key


@dataclass
class Cursor:
    before: int | None = None  # time walk: next page's bound
    page: int = 1  # rating walk: next page
    exhausted: bool = False
    newest_seen: int | None = None  # newest uploadtime ever seen (for refresh)
    pages: int = 0
    possible_gaps: int = 0


@dataclass
class RunStats:
    pages: int = 0
    listed: int = 0
    already_stored: int = 0
    filtered: int = 0
    fetched: int = 0
    added: int = 0
    valid: int = 0
    duplicate_log: int = 0
    not_found: int = 0
    stopped: str = "done"  # "done" | "exhausted" | "budget" | "limit" | "api_error"
    reasons: dict[str, int] = field(default_factory=dict)


class Collector:
    def __init__(self, api: ReplayApi, store: ReplayStore, min_rating: int | None = None) -> None:
        self.api = api
        self.store = store
        self.min_rating = min_rating

    # -------------------------------------------------------------- cursors

    def _cursor_path(self, query: Query) -> Path:
        return self.store.state_dir / f"{query.key}.json"

    def load_cursor(self, query: Query) -> Cursor:
        path = self._cursor_path(query)
        if not path.exists():
            return Cursor()
        raw = json.loads(path.read_text(encoding="utf-8"))
        return Cursor(**{k: v for k, v in raw.items() if k in Cursor.__dataclass_fields__})

    def save_cursor(self, query: Query, cursor: Cursor) -> None:
        _atomic_write(self._cursor_path(query), json.dumps(asdict(cursor), indent=1).encode("utf-8"))

    # ------------------------------------------------------------------ run

    def run(
        self,
        query: Query,
        *,
        max_pages: int | None = None,
        max_replays: int | None = None,
        refresh: bool = False,
    ) -> RunStats:
        """Collect until the query is exhausted, a limit is reached or the
        request budget runs out. Safe to call again: it resumes."""
        stats = RunStats()
        cursor = self.load_cursor(query)
        if refresh and query.sort != "time":
            raise ValueError("refresh applies to the time walk only")
        if refresh and cursor.newest_seen is None:
            raise ValueError("nothing to refresh yet: run the backfill first")
        stop_below = cursor.newest_seen if refresh else None
        newest = cursor.newest_seen
        before = None if refresh else cursor.before
        if cursor.exhausted and not refresh:
            stats.stopped = "exhausted"
            return stats
        try:
            while True:
                if max_pages is not None and stats.pages >= max_pages:
                    stats.stopped = "limit"
                    break
                if query.sort == "rating":
                    results = self.api.search(query.format_id, user=query.user, sort="rating", page=cursor.page)
                else:
                    results = self.api.search(query.format_id, user=query.user, before=before)
                shown, more = results[:PAGE_SIZE], len(results) > PAGE_SIZE
                stats.pages += 1
                stats.listed += len(shown)

                handled: list[dict[str, Any]] = []
                for entry in shown:
                    self._take(entry, query, stats)
                    handled.append(entry)
                    if max_replays is not None and stats.added >= max_replays:
                        break
                full_page = len(handled) == len(shown)
                times = [r["uploadtime"] for r in handled if isinstance(r.get("uploadtime"), int)]
                if times:
                    newest = max(newest or 0, max(times))
                if not refresh:
                    cursor.newest_seen = newest  # the backfill starts at the top

                # Advance the cursor only past replays that have been handled.
                if query.sort == "rating":
                    cursor.page += int(full_page)  # a partly handled page is listed again
                elif times:
                    nxt = min(times) + 1
                    if before is not None and nxt >= before:
                        nxt = min(times)  # a full page within one second
                        cursor.possible_gaps += 1
                    before = nxt
                    if not refresh:
                        cursor.before = before
                cursor.pages += 1
                reached_known = stop_below is not None and bool(times) and min(times) < stop_below
                if full_page and (not shown or not more):
                    if not refresh:
                        cursor.exhausted = True
                    stats.stopped = "exhausted"
                elif reached_known:
                    stats.stopped = "done"
                elif not full_page:
                    stats.stopped = "limit"
                else:
                    self.save_cursor(query, cursor)
                    continue
                if refresh and stats.stopped in ("exhausted", "done"):
                    cursor.newest_seen = newest  # the gap since last time is closed
                self.save_cursor(query, cursor)
                break
        except BudgetExhausted:
            stats.stopped = "budget"
        except ApiError as exc:
            logger.error("stopping: %s", exc)
            stats.stopped = "api_error"
        return stats

    def _take(self, entry: dict[str, Any], query: Query, stats: RunStats) -> None:
        replay_id = entry["id"]
        if not valid_replay_id(replay_id) or entry.get("private") or entry.get("password"):
            stats.filtered += 1
            return
        if self.store.has(replay_id):
            stats.already_stored += 1
            return
        rating = entry.get("rating")
        if self.min_rating is not None and (not isinstance(rating, int) or rating < self.min_rating):
            stats.filtered += 1
            return
        data = self.api.replay(replay_id)
        stats.fetched += 1
        if data is None:
            stats.not_found += 1
            return
        check = check_replay(data, query.format_id)
        outcome = self.store.add(data, query.source, check)
        if outcome == "added":
            stats.added += 1
            stats.valid += int(check.valid)
            for reason in check.reasons:
                stats.reasons[reason] = stats.reasons.get(reason, 0) + 1
        elif outcome == "duplicate_log":
            stats.duplicate_log += 1


def summarise(store: ReplayStore) -> dict[str, Any]:
    """Counts over the index: validity, reasons, endings, resimulability,
    simulator versions and rating bands (valid replays only for the last three)."""
    out: dict[str, Any] = {"replays": 0, "valid": 0, "reasons": {}, "notes": {}, "end": {},
                           "resimulable": 0, "sim_versions": {}, "rating_bands": {}, "sources": {}}  # fmt: skip

    def bump(table: dict[str, int], key: Any) -> None:
        table[str(key)] = table.get(str(key), 0) + 1

    for row in store.rows():
        out["replays"] += 1
        bump(out["sources"], row.get("source"))
        for reason in row.get("reasons", []):
            bump(out["reasons"], reason)
        if not row.get("valid"):
            continue
        out["valid"] += 1
        for note in row.get("notes", []):
            bump(out["notes"], note)
        bump(out["end"], row.get("end"))
        out["resimulable"] += int(bool(row.get("resimulable")))
        bump(out["sim_versions"], (row.get("sim_version") or "none")[:10])
        rating = row.get("rating")
        band = "unrated" if not isinstance(rating, int) else f"{min(rating // 100 * 100, 2400)}+"
        bump(out["rating_bands"], band)
    return out
