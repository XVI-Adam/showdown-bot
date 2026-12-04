"""Public mode: anyone may challenge, within limits, with a waiting line.

Three layers, as in ``test_official_session``: the policy and the dataset
pseudonyms on their own, challenge handling against a scripted fake server,
and a real two-challenger line against the local simulator.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path

import pytest
from test_official_session import (
    challenge_pm,
    local_bot,
    needs_simulator,
    scripted_session,
    settle,
    to_id,
    visitor,
)

from psbot.battle_adapters.public import (
    STATUS,
    PublicLimits,
    PublicPolicy,
    PublicState,
    Pseudonymizer,
    block,
    read_blocked,
    unblock,
)
from psbot.dataset.human import scrub_events

TODAY = date.today().isoformat()


def policy(blocked: set[str] = frozenset(), games: dict[str, int] | None = None, **limits) -> PublicPolicy:
    limits.setdefault("next_gap", 0.0)
    return PublicPolicy(PublicLimits(**limits), PublicState(TODAY, dict(games or {})), frozenset(blocked))


# ------------------------------------------------------------- the policy


def test_limits_per_player_and_per_day() -> None:
    p = policy(per_player=2, daily_games=3)
    assert p.refusal("Alice") is None
    p.state.record_game("Alice")
    p.state.record_game("alice!")  # same id
    assert "your 2 games" in p.refusal("Alice")
    assert p.refusal("Bob") is None
    p.state.record_game("Bob")
    assert "my 3 games" in p.refusal("Bob")


def test_blocked_players_are_refused() -> None:
    assert policy(blocked={"mallory"}).refusal("Mallory") is not None


def test_state_resets_on_a_new_day(tmp_path: Path) -> None:
    path = tmp_path / "public.json"
    path.write_text(json.dumps({"day": "2000-01-01", "games": {"alice": 3}}))
    assert PublicState.load(path).games == {}
    state = PublicState.load(path, today=TODAY)
    state.record_game("Alice")
    assert PublicState.load(path, today=TODAY).games == {"alice": 1}  # saved at once


def test_block_list_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "blocked.txt"
    assert block("Mallory", "spam", path) and not block("mallory", path=path)
    assert read_blocked(path) == {"mallory"}
    assert unblock("MALLORY", path) and read_blocked(path) == frozenset()


def test_pseudonyms_are_stable_and_keyed(tmp_path: Path) -> None:
    key = tmp_path / "pseudonym.key"
    first = Pseudonymizer.from_disk(key)
    again = Pseudonymizer.from_disk(key)  # reads the same secret back
    assert first("Alice") == again("alice") and first("Alice").startswith("anon-")
    assert first("Alice") != first("Bob")
    assert Pseudonymizer(b"x" * 32)("Alice") != first("Alice")
    assert oct(key.stat().st_mode & 0o777) == "0o600"


def test_scrub_replaces_the_name_only_where_it_is_a_name() -> None:
    events = [
        ["player", "p2", "Rock", "1", ""],
        ["title", "PSBot vs. Rock"],
        ["-sidestart", "p2: Rock", "move: Stealth Rock"],
        ["move", "p1a: Garchomp", "Stealth Rock", "p2a: Rock"],
        ["win", "Rock"],
    ]
    assert scrub_events(events, "Rock", "p2", "anon-1") == [
        ["player", "p2", "anon-1", "1", ""],
        ["title", "PSBot vs. anon-1"],
        ["-sidestart", "p2: anon-1", "move: Stealth Rock"],
        ["move", "p1a: Garchomp", "Stealth Rock", "p2a: Rock"],  # a Pokémon nicknamed Rock stays
        ["win", "anon-1"],
    ]


# ------------------------------------------------- challenges, fake server

LINE = "Keep your challenge open"


def test_stranger_is_accepted_when_the_bot_is_free() -> None:
    async def run() -> list[str]:
        async with scripted_session([], max_battles=10, public=policy()) as (fake, _):
            await fake.send(challenge_pm("Stranger"))
            await settle()
            return fake.sent_by_bot()

    assert asyncio.run(run()) == ["|/utm null", "|/accept stranger"]


def test_challengers_wait_in_line_and_are_accepted_in_turn() -> None:
    async def run() -> tuple[list[str], list[str]]:
        async with scripted_session([], max_battles=10, public=policy(), accept_timeout=0.4) as (fake, session):
            await fake.send(challenge_pm("Alice"))  # accepted; her battle never starts
            await settle()
            await fake.send(challenge_pm("Bob"))
            await fake.send(challenge_pm("Carol"))
            await fake.send(challenge_pm("Carol"))  # announced again: no second message
            await settle()
            queued = list(session.queue)
            await fake.send("|pm| Bob| TestBot|/challenge")  # Bob withdraws
            await settle()
            assert session.queue == ["carol"]
            await session.run(timeout=1.0)  # Alice's accept expires, Carol is next
            return fake.sent_by_bot(), queued

    sent, queued = asyncio.run(run())
    assert queued == ["bob", "carol"]
    assert sent[:2] == ["|/utm null", "|/accept alice"]
    assert sent[2].startswith("|/msg bob, ") and "#1 in line" in sent[2] and LINE in sent[2]
    assert sent[3].startswith("|/msg carol, ") and "#2 in line" in sent[3]
    assert f"|/status {STATUS}" in sent
    assert sent[-2:] == ["|/utm null", "|/accept carol"]
    assert not any("bob" in m for m in sent[4:])


def test_refusals_explain_why_except_to_blocked_players() -> None:
    async def run() -> list[str]:
        p = policy(blocked={"mallory"}, games={"dave": 1}, per_player=1)
        async with scripted_session([], max_battles=10, public=p) as (fake, _):
            await fake.send(challenge_pm("Mallory"))
            await fake.send(challenge_pm("Dave"))
            await fake.send(challenge_pm("Erin", "gen9ou"))
            await settle()
            return fake.sent_by_bot()

    sent = asyncio.run(run())
    assert sent[0] == "|/reject mallory"
    assert sent[1].startswith("|/msg dave, Sorry, you've played your 1 games") and sent[2] == "|/reject dave"
    assert sent[3].startswith("|/msg erin, I only play [Gen 9] Random Battle") and sent[4] == "|/reject erin"
    assert len(sent) == 5


def test_a_full_line_turns_people_away() -> None:
    async def run() -> list[str]:
        async with scripted_session([], max_battles=10, public=policy(queue_size=1)) as (fake, _):
            for name in ("Alice", "Bob", "Carol"):
                await fake.send(challenge_pm(name))
                await settle()
            return fake.sent_by_bot()

    sent = asyncio.run(run())
    assert sent[-2].startswith("|/msg carol, Sorry, my line is full") and sent[-1] == "|/reject carol"


def test_the_line_is_released_on_shutdown() -> None:
    async def run() -> list[str]:
        async with scripted_session([], max_battles=10, public=policy()) as (fake, session):
            await fake.send(challenge_pm("Alice"))
            await settle()
            await fake.send(challenge_pm("Bob"))
            await settle()
            await session.close()
            await settle()
            return fake.sent_by_bot()

    sent = asyncio.run(run())
    assert "|/reject bob" in sent
    bob = [m for m in sent if m.startswith("|/msg bob, ")]
    assert len(bob) == 2 and "going offline" in bob[1]  # the goodbye always goes out


# ------------------------------------------- whole battles, local simulator


def test_two_strangers_play_one_after_the_other() -> None:
    async def run():
        first, second = visitor(), visitor()
        p = policy()
        session = local_bot([], public=p, max_battles=2)
        bot_name = session.player.username
        try:
            await session.client.wait_until_logged_in(10)
            games = asyncio.gather(first.send_challenges(bot_name, 1), second.send_challenges(bot_name, 1))
            await asyncio.wait_for(asyncio.gather(session.run(timeout=120), games), 180)
        finally:
            await session.close()
            await first.ps_client.stop_listening()
            await second.ps_client.stop_listening()
        return session, p, (first, second)

    session, p, people = asyncio.run(run())
    assert [o.won is not None for o in session.outcomes] == [True, True]
    assert {to_id(o.opponent) for o in session.outcomes} == {to_id(h.username) for h in people}
    assert all(h.n_finished_battles == 1 for h in people)
    assert p.state.total == 2 and session.queue == []


for _mark in needs_simulator:
    test_two_strangers_play_one_after_the_other = _mark(test_two_strangers_play_one_after_the_other)


# ------------------------------------------------------------- open hours

from datetime import datetime, time, timezone  # noqa: E402

from psbot.battle_adapters.public import OpenHours  # noqa: E402

ONE_TO_TWO = OpenHours(time(13), time(14))


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def test_window_follows_eastern_time_through_daylight_saving() -> None:
    # 13:00 ET is 18:00 UTC in winter (EST) and 17:00 UTC in summer (EDT).
    assert ONE_TO_TWO.plan(utc(2026, 12, 4, 17, 59))[0] == "wait"
    assert ONE_TO_TWO.plan(utc(2026, 12, 4, 18, 0))[0] == "open"
    assert ONE_TO_TWO.plan(utc(2026, 12, 4, 19, 0))[0] == "over"
    state, start, end = ONE_TO_TWO.plan(utc(2026, 7, 1, 17, 30))
    assert state == "open" and start == utc(2026, 7, 1, 17) and end == utc(2026, 7, 1, 18)


def test_after_closing_the_next_window_is_tomorrow() -> None:
    state, start, _ = ONE_TO_TWO.plan(utc(2026, 12, 4, 23, 0))
    assert state == "over" and start == utc(2026, 12, 5, 18)


def test_hours_are_described_for_players() -> None:
    assert ONE_TO_TWO.describe() == "1-2pm ET"
    assert OpenHours(time(11, 30), time(13)).describe() == "11:30am-1pm ET"
    assert OpenHours(time(9), time(10), "Europe/London").describe() == "9-10am Europe/London"


def test_window_must_be_forward_and_zone_real() -> None:
    with pytest.raises(ValueError):
        OpenHours(time(14), time(13))
    with pytest.raises(Exception):
        OpenHours(time(13), time(14), "Mars/Olympus")


def test_closing_time_turns_away_the_line_and_new_challengers() -> None:
    async def run() -> list[str]:
        async with scripted_session([], max_battles=10, public=policy()) as (fake, session):
            await fake.send(challenge_pm("Alice"))  # accepted
            await fake.send(challenge_pm("Bob"))  # waits
            await settle()
            await session.stop_accepting("Come back tomorrow!")
            await fake.send(challenge_pm("Carol"))
            await settle()
            assert session.queue == []
            return fake.sent_by_bot()

    sent = asyncio.run(run())
    assert sent[-4:] == [
        "|/msg bob, Come back tomorrow!",
        "|/reject bob",
        "|/msg carol, Come back tomorrow!",
        "|/reject carol",
    ]
