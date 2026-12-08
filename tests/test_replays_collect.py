"""Phase 1 replay collection: validation, the API client's manners, the store's
deduplication and crash safety, and resumable collection.

Everything runs offline against ``FakeServer``, which reproduces the paging
behaviour measured on replay.pokemonshowdown.com: newest first, 50 per page
plus one extra when there is more, ``before`` strictly below, ``sort=rating``
paged by ``page``.
"""

from __future__ import annotations

import gzip
import json
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from psbot.replays.api import ApiError, BudgetExhausted, ReplayApi
from psbot.replays.collect import Collector, Query, summarise
from psbot.replays.store import ReplayStore
from psbot.replays.validate import check_replay, log_sha256, parse_inputlog

FORMAT = "gen9randombattle"


def make_log(
    turns: int = 5,
    end: str = "win",
    p1: str = "Alpha",
    p2: str = "Beta",
    teamsize: int = 6,
    gametype: str = "singles",
    salt: str = "",
) -> str:
    lines = [
        f"|j|☆{p1}", "|t:|1700000000", f"|gametype|{gametype}",
        f"|player|p1|{p1}|1|1500", f"|player|p2|{p2}|2|1500", "|gen|9",
        "|tier|[Gen 9] Random Battle", f"|teamsize|p1|{teamsize}", f"|teamsize|p2|{teamsize}",
        "|start", "|switch|p1a: Morpeko|Morpeko, L88, M|245/245",
        f"|switch|p2a: Ludicolo|Ludicolo, L90, F|290/290{salt}", "|turn|1",
    ]  # fmt: skip
    for turn in range(2, turns + 1):
        lines += ["|move|p1a: Morpeko|Aura Wheel|p2a: Ludicolo", "|-damage|p2a: Ludicolo|200/290", f"|turn|{turn}"]
    if end == "forfeit":
        lines += [f"|-message|{p2} forfeited.", f"|win|{p1}"]
    elif end == "timeout":
        lines += [f"|-message|{p2} lost due to inactivity.", f"|win|{p1}"]
    elif end == "win":
        lines += ["|faint|p2a: Ludicolo", f"|win|{p1}"]
    elif end == "tie":
        lines += ["|tie"]
    lines += [f"|raw|{p1}'s rating: 1500", f"|l|☆{p2}"]
    return "\n".join(lines)


INPUTLOG = "\n".join([
    ">version 7aa073fb2e466ad984fa24619312f87e42543a46",
    '>start {"formatid":"gen9randombattle","seed":"sodium,00","rated":"Rated battle"}',
    '>player p1 {"name":"Alpha","seed":"sodium,11"}',
    '>player p2 {"name":"Beta","seed":"sodium,22"}',
    ">p1 move aurawheel", ">p2 move raindance",
])  # fmt: skip


def make_replay(number: int, uploadtime: int = 1_000_000, rating: int | None = 1500, **kw: Any) -> dict[str, Any]:
    inputlog = kw.pop("inputlog", INPUTLOG)
    return {
        "id": f"{FORMAT}-{number}",
        "format": "[Gen 9] Random Battle",
        "formatid": kw.pop("formatid", FORMAT),
        "players": [kw.get("p1", "Alpha"), kw.get("p2", "Beta")],
        "log": make_log(salt=f"|{number}", **kw),
        "inputlog": inputlog,
        "uploadtime": uploadtime,
        "views": "0",
        "rating": rating,
        "private": 0,
        "password": None,
    }


class FakeServer:
    """The two endpoints, as a transport for ``ReplayApi``."""

    def __init__(self, replays: list[dict[str, Any]]) -> None:
        self.replays = {r["id"]: r for r in replays}
        self.calls: list[str] = []
        self.fail_next: list[tuple[int, dict[str, str]]] = []

    def __call__(self, url: str, timeout: float) -> tuple[int, dict[str, str], bytes]:
        self.calls.append(url)
        if self.fail_next:
            status, headers = self.fail_next.pop(0)
            return status, headers, b""
        parsed = urllib.parse.urlparse(url)
        path = parsed.path.lstrip("/")
        params = dict(urllib.parse.parse_qsl(parsed.query))
        if path == "search.json":
            rows = [r for r in self.replays.values() if r["formatid"] == params.get("format")]
            if params.get("user"):
                rows = [r for r in rows if params["user"] in r["players"]]
            if params.get("sort") == "rating":
                rows.sort(key=lambda r: (r["rating"] or 0, r["id"]), reverse=True)
                start = (int(params.get("page", 1)) - 1) * 50
                rows = rows[start : start + 51]
            else:
                if "before" in params:
                    rows = [r for r in rows if r["uploadtime"] < int(params["before"])]
                rows.sort(key=lambda r: (r["uploadtime"], r["id"]), reverse=True)
                rows = rows[:51]
            meta = [{k: r[k] for k in ("id", "format", "players", "uploadtime", "rating", "private", "password")} for r in rows]
            return 200, {}, json.dumps(meta).encode()
        replay_id = path.removesuffix(".json")
        if replay_id in self.replays:
            return 200, {}, json.dumps(self.replays[replay_id]).encode()
        return 404, {}, b""

    def replay_fetches(self) -> list[str]:
        return [c for c in self.calls if "search.json" not in c]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.slept: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    def __call__(self) -> float:
        return self.now


def make_api(server: FakeServer, max_requests: int = 10_000, clock: FakeClock | None = None) -> ReplayApi:
    clock = clock or FakeClock()
    return ReplayApi(min_interval=1.5, max_requests=max_requests, transport=server, sleep=clock.sleep, clock=clock)


# ------------------------------------------------------------------ validation


def test_complete_battle_is_valid_and_resimulable() -> None:
    check = check_replay(make_replay(1))
    assert check.valid, check.reasons
    assert check.meta["resimulable"] and check.meta["sim_version"].startswith("7aa073fb")
    assert check.meta["end"] == "normal" and check.meta["turns"] == 5
    assert check.meta["winner_side"] == "p1"
    assert check.meta["players"] == ["Alpha", "Beta"]  # "|player|p2|" on leaving is ignored


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"end": "none"}, "no_result"),
        ({"end": "forfeit", "turns": 2}, "ended_early"),
        ({"end": "timeout", "turns": 1}, "ended_early"),
        ({"teamsize": 3}, "teamsize_not_6"),
        ({"gametype": "doubles"}, "not_singles"),
        ({"formatid": "gen9ou"}, "wrong_format"),
    ],
)
def test_invalid_battles_are_flagged(kwargs: dict[str, Any], reason: str) -> None:
    check = check_replay(make_replay(1, **kwargs))
    assert not check.valid and reason in check.reasons


def test_late_forfeit_and_tie_are_valid() -> None:
    forfeit = check_replay(make_replay(1, end="forfeit", turns=17))
    assert forfeit.valid and forfeit.meta["end"] == "forfeit"
    tie = check_replay(make_replay(2, end="tie"))
    assert tie.valid and tie.meta["end"] == "tie" and tie.meta["winner_side"] is None


def test_private_and_bad_ids_are_invalid() -> None:
    data = make_replay(1)
    data["password"] = "abc"
    assert "private" in check_replay(data).reasons
    data = make_replay(1)
    data["id"] = "../../etc/passwd"
    assert "bad_id" in check_replay(data).reasons


def test_missing_inputlog_is_valid_but_not_resimulable() -> None:
    check = check_replay(make_replay(1, inputlog=None))
    assert check.valid and not check.meta["resimulable"] and "no_inputlog" in check.notes
    partial = INPUTLOG.replace('>player p2 {"name":"Beta","seed":"sodium,22"}', "")
    check = check_replay(make_replay(2, inputlog=partial))
    assert check.valid and not check.meta["resimulable"] and "incomplete_inputlog" in check.notes


def test_inputlog_parsing() -> None:
    info = parse_inputlog(INPUTLOG)
    assert info["format"] == FORMAT and info["seed"] == "sodium,00"
    assert info["player_seeds"] == {"p1": "sodium,11", "p2": "sodium,22"}
    assert info["choices"] == 2 and info["complete"]


def test_log_hash_ignores_timestamps_joins_and_chat() -> None:
    log = make_log()
    noisy = log.replace("|t:|1700000000", "|t:|1800000000").replace("|j|☆Alpha", "|j|☆Alpha\n|c|☆Alpha|gl hf")
    assert log_sha256(log) == log_sha256(noisy)
    assert log_sha256(log) != log_sha256(make_log(turns=6))


# ------------------------------------------------------------------ API client


def test_requests_are_spaced_by_the_minimum_interval() -> None:
    server, clock = FakeServer([make_replay(1)]), FakeClock()
    api = make_api(server, clock=clock)
    for _ in range(3):
        api.replay(f"{FORMAT}-1")
    assert clock.slept == [1.5, 1.5] and api.requests == 3


def test_retries_honour_retry_after_then_succeed() -> None:
    server, clock = FakeServer([make_replay(1)]), FakeClock()
    server.fail_next = [(429, {"Retry-After": "30"}), (503, {})]
    api = make_api(server, clock=clock)
    assert api.replay(f"{FORMAT}-1")["id"] == f"{FORMAT}-1"
    assert 30.0 in clock.slept and api.requests == 3


def test_api_gives_up_and_refuses_bad_requests() -> None:
    server = FakeServer([])
    server.fail_next = [(500, {})] * 10
    with pytest.raises(ApiError):
        make_api(server).replay(f"{FORMAT}-1")
    server.fail_next = [(403, {})]
    with pytest.raises(ApiError):
        make_api(server).search(FORMAT)
    assert make_api(FakeServer([])).replay(f"{FORMAT}-9") is None  # 404
    with pytest.raises(ValueError):
        make_api(FakeServer([])).replay("../secret")


def test_request_budget_is_a_hard_limit() -> None:
    api = make_api(FakeServer([make_replay(1)]), max_requests=2)
    api.replay(f"{FORMAT}-1")
    api.replay(f"{FORMAT}-1")
    with pytest.raises(BudgetExhausted):
        api.replay(f"{FORMAT}-1")


# ----------------------------------------------------------------------- store


def test_store_deduplicates_and_survives_reopening(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    assert store.add(make_replay(1), "test") == "added"
    assert store.add(make_replay(1), "test") == "duplicate_id"
    same_battle = make_replay(1)
    same_battle["id"] = f"{FORMAT}-2"
    assert store.add(same_battle, "test") == "duplicate_log"
    reopened = ReplayStore(tmp_path)
    assert len(reopened) == 1 and reopened.has(f"{FORMAT}-1")
    assert reopened.load(f"{FORMAT}-1") == make_replay(1)  # raw JSON round-trips exactly
    assert reopened.add(same_battle, "test") == "duplicate_log"


def test_invalid_replays_are_kept_and_marked(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    store.add(make_replay(1, end="none"), "test")
    (row,) = list(store.rows())
    assert row["valid"] is False and row["reasons"] == ["no_result"]
    assert store.raw_path(f"{FORMAT}-1").exists()


def test_crash_between_raw_file_and_index_is_repaired(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    store.add(make_replay(1), "test")
    orphan = make_replay(2)
    path = store.raw_path(orphan["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(orphan).encode()))
    with store.index_path.open("a") as fh:
        fh.write('{"id": "gen9randombattle-3", "torn')  # half-written line
    reopened = ReplayStore(tmp_path)
    assert len(reopened) == 1
    assert reopened.reconcile() == 1 and reopened.has(orphan["id"])


def test_revalidate_reapplies_rules(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    store.add(make_replay(1, end="forfeit", turns=4), "test")
    assert next(store.rows())["valid"]
    assert store.revalidate(min_turns=10) == {"replays": 1, "changed": 1}
    row = next(ReplayStore(tmp_path).rows())
    assert not row["valid"] and row["reasons"] == ["ended_early"] and row["source"] == "test"


# ------------------------------------------------------------------ collection


def corpus(n: int, start: int = 1, time0: int = 1_000_000, per_second: int = 1) -> list[dict[str, Any]]:
    return [make_replay(start + i, uploadtime=time0 + i // per_second, rating=1000 + 10 * i) for i in range(n)]


def test_backfill_collects_every_replay_exactly_once(tmp_path: Path) -> None:
    server = FakeServer(corpus(130))
    stats = Collector(make_api(server), ReplayStore(tmp_path)).run(Query())
    assert stats.stopped == "exhausted" and stats.added == 130 and stats.valid == 130
    fetched = server.replay_fetches()
    assert len(fetched) == len(set(fetched)) == 130


def test_replays_sharing_a_second_across_a_page_boundary_are_not_lost(tmp_path: Path) -> None:
    server = FakeServer(corpus(120, per_second=7))  # many uploads per second
    store = ReplayStore(tmp_path)
    Collector(make_api(server), store).run(Query())
    assert len(store) == 120 and len(server.replay_fetches()) == 120


def test_full_page_within_one_second_still_terminates(tmp_path: Path) -> None:
    server = FakeServer(corpus(60, per_second=100))  # all in the same second
    store = ReplayStore(tmp_path)
    stats = Collector(make_api(server), store).run(Query())
    assert stats.stopped == "exhausted" and len(store) >= 50
    assert Collector(make_api(server), store).load_cursor(Query()).possible_gaps == 1


def test_collection_resumes_after_the_budget_runs_out(tmp_path: Path) -> None:
    server = FakeServer(corpus(130))
    store = ReplayStore(tmp_path)
    first = Collector(make_api(server, max_requests=40), store).run(Query())
    assert first.stopped == "budget" and 0 < len(store) < 130
    while Collector(make_api(server, max_requests=40), store).run(Query()).stopped == "budget":
        pass
    assert len(store) == 130
    fetched = server.replay_fetches()
    assert len(fetched) == len(set(fetched)) == 130  # nothing downloaded twice


def test_stopping_mid_page_does_not_skip_the_rest_of_it(tmp_path: Path) -> None:
    server = FakeServer(corpus(130))
    store = ReplayStore(tmp_path)
    for _ in range(20):
        stats = Collector(make_api(server), store).run(Query(), max_replays=7)
        if stats.stopped == "exhausted":
            break
    assert len(store) == 130


def test_refresh_picks_up_new_uploads_only(tmp_path: Path) -> None:
    server = FakeServer(corpus(80))
    store = ReplayStore(tmp_path)
    Collector(make_api(server), store).run(Query())
    for replay in corpus(70, start=1000, time0=2_000_000):
        server.replays[replay["id"]] = replay
    before = len(server.replay_fetches())
    stats = Collector(make_api(server), store).run(Query(), refresh=True)
    assert stats.stopped in ("done", "exhausted") and stats.added == 70
    assert len(store) == 150 and len(server.replay_fetches()) - before == 70
    again = Collector(make_api(server), store).run(Query(), refresh=True)
    assert again.added == 0 and again.pages == 1


def test_refresh_needs_a_backfill_first(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Collector(make_api(FakeServer([])), ReplayStore(tmp_path)).run(Query(), refresh=True)


def test_rating_walk_and_min_rating_filter(tmp_path: Path) -> None:
    replays = corpus(120)
    replays.append(make_replay(999, rating=None))
    server = FakeServer(replays)
    store = ReplayStore(tmp_path)
    stats = Collector(make_api(server), store, min_rating=1900).run(Query(sort="rating"))
    assert stats.stopped == "exhausted"
    ratings = [row["rating"] for row in store.rows()]
    assert ratings and min(ratings) >= 1900 and len(ratings) == 30  # 1900..2190


def test_user_query_filters_and_keeps_the_name_out_of_file_names(tmp_path: Path) -> None:
    mine = [make_replay(i, p2="OurBot") for i in range(1, 6)]
    server = FakeServer(mine + corpus(20, start=100))
    store = ReplayStore(tmp_path)
    query = Query(user="OurBot", label="our_bot")
    stats = Collector(make_api(server), store).run(query)
    assert stats.added == 5 and {row["source"] for row in store.rows()} == {"our_bot"}
    assert "ourbot" not in query.key.lower()
    assert all("ourbot" not in p.name.lower() for p in (tmp_path / "state").iterdir())


def test_private_search_results_are_not_fetched(tmp_path: Path) -> None:
    hidden = make_replay(5)
    hidden["password"] = "secret"
    server = FakeServer([hidden, make_replay(6)])
    stats = Collector(make_api(server), ReplayStore(tmp_path)).run(Query())
    assert stats.filtered == 1 and stats.added == 1 and len(server.replay_fetches()) == 1


def test_summary_counts(tmp_path: Path) -> None:
    store = ReplayStore(tmp_path)
    store.add(make_replay(1), "a")
    store.add(make_replay(2, inputlog=None, rating=None), "a")
    store.add(make_replay(3, end="none"), "b")
    out = summarise(store)
    assert out["replays"] == 3 and out["valid"] == 2 and out["resimulable"] == 1
    assert out["reasons"] == {"no_result": 1} and out["rating_bands"] == {"1500+": 1, "unrated": 1}
