"""A polite client for the public Pokémon Showdown replay API.

Two endpoints, both read-only and public (measured 2026-12-08):

``search.json?format=F[&user=U][&before=T]``
    Newest first. Up to 51 results: 50 for this page, plus one more if
    another page exists. ``before`` is a strict bound on ``uploadtime`` (a
    replay uploaded exactly at T is *not* returned), so the next page starts
    at ``before = oldest uploadtime shown + 1`` and the overlap is removed by
    id. Each result: ``id, format, players, uploadtime, rating, private,
    password``.
``search.json?format=F&sort=rating&page=N``
    Highest rated first, 50 per page; the 51st result is the next page's first.
``<id>.json``
    One replay: ``id, format, formatid, players, log, inputlog, uploadtime,
    views, rating, private, password``. ``inputlog`` holds the simulator
    version, the battle's and each player's PRNG seed, and every choice.

The site has no robots.txt and publishes no rate limit, so this client sets
its own: at least ``min_interval`` seconds between requests (1.5 by default),
exponential backoff with ``Retry-After`` honoured on 429 and 5xx, and a hard
request budget per run. It sends a generic User-Agent and no personal data.
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

BASE_URL = "https://replay.pokemonshowdown.com"
USER_AGENT = "psbot-replay-research/1 (low-rate, cached)"
PAGE_SIZE = 50  # results per page; a 51st means another page exists

# A replay id as the site issues it: "gen9randombattle-2725970325", with an
# optional "-<password>" suffix on private uploads. Ids become file names, so
# nothing else is accepted.
REPLAY_ID = re.compile(r"^[a-z0-9]+-[0-9]+(?:-[a-z0-9]+)?$")

# (status, headers, body); status 0 means the request never got an answer.
Transport = Callable[[str, float], tuple[int, dict[str, str], bytes]]


class BudgetExhausted(RuntimeError):
    """The run's request budget is spent; stop cleanly and resume later."""


class ApiError(RuntimeError):
    """The API kept failing after every retry."""


def urllib_transport(url: str, timeout: float) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, dict(response.headers.items()), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()) if exc.headers else {}, exc.read() or b""
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("request failed: %s (%s)", url, exc)
        return 0, {}, b""


def valid_replay_id(replay_id: str) -> bool:
    return bool(REPLAY_ID.match(replay_id))


@dataclass
class ReplayApi:
    """Rate-limited access to the two endpoints. Every network call goes
    through ``_get``, which enforces the interval, retries and budget."""

    min_interval: float = 1.5
    max_requests: int = 500
    max_retries: int = 4
    backoff: float = 5.0  # first retry wait in seconds, doubled each time
    timeout: float = 30.0
    base_url: str = BASE_URL
    transport: Transport = urllib_transport
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic
    requests: int = field(default=0, init=False)
    _last: float | None = field(default=None, init=False)

    def _wait_turn(self) -> None:
        if self._last is not None:
            wait = self.min_interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
        self._last = self.clock()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any | None:
        """GET and decode JSON. None on 404. Raises ``BudgetExhausted`` before
        a request the budget does not allow, ``ApiError`` after the last retry."""
        query = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})
        url = f"{self.base_url}/{path}" + (f"?{query}" if query else "")
        delay = self.backoff
        for attempt in range(self.max_retries + 1):
            if self.requests >= self.max_requests:
                raise BudgetExhausted(f"request budget of {self.max_requests} spent")
            self._wait_turn()
            self.requests += 1
            status, headers, body = self.transport(url, self.timeout)
            if status == 200:
                try:
                    return json.loads(body.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    logger.warning("undecodable response from %s", url)
                    status = -1  # retry: a truncated body is usually transient
            elif status == 404:
                return None
            elif 400 <= status < 500 and status != 429:
                raise ApiError(f"{url}: HTTP {status}")
            if attempt == self.max_retries:
                break
            retry_after = _retry_after(headers)
            wait = max(delay, retry_after or 0.0)
            logger.info("HTTP %s from %s; retrying in %.0f s", status, url, wait)
            self.sleep(wait)
            delay *= 2
        raise ApiError(f"{url}: gave up after {self.max_retries + 1} attempts")

    def search(
        self,
        format_id: str,
        *,
        user: str | None = None,
        before: int | None = None,
        sort: str | None = None,
        page: int | None = None,
    ) -> list[dict[str, Any]]:
        params = {"format": format_id, "user": user, "before": before, "sort": sort, "page": page}
        results = self._get("search.json", params)
        if results is None:
            return []
        if not isinstance(results, list):
            raise ApiError(f"search returned {type(results).__name__}, expected a list")
        return [r for r in results if isinstance(r, dict) and isinstance(r.get("id"), str)]

    def replay(self, replay_id: str) -> dict[str, Any] | None:
        if not valid_replay_id(replay_id):
            raise ValueError(f"not a replay id: {replay_id!r}")
        data = self._get(f"{replay_id}.json")
        return data if isinstance(data, dict) else None


def _retry_after(headers: dict[str, str]) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                return min(float(value), 600.0)
            except ValueError:
                return None
    return None
