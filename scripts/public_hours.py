"""Open the bot to public challenges for a set window each day (default 1-2pm ET).

Usage:
    uv run python scripts/public_hours.py                      # today's 1-2pm ET window
    uv run python scripts/public_hours.py --start 18:00 --end 19:30
    uv run python scripts/public_hours.py --per-player 5 --daily-games 40

What one run does:

1. Before the window: waits, logged out, until it opens. After it: says so
   and exits. Inside it: starts at once (e.g. the Mac woke up late).
2. Logs in, sets the status "Challenge me 1-2pm ET! [Gen 9] Random Battle"
   and accepts public challenges exactly like ``play_official.py --public``
   (waiting line, per-player and daily limits, block list, pseudonyms).
3. At closing time: declines new challenges and everyone in line with
   "I'm online 1-2pm ET every day. Come back tomorrow!", lets a battle in
   progress finish (forfeiting only if it runs ``--grace`` minutes past
   closing), then logs out.

Only one run at a time: a second one exits at once (lock in
data/challenges/). scripts/install_public_hours.sh starts this every day
from launchd; see README, "Daily public hours".
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import logging
import sys
from datetime import datetime, time as clock_time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from psbot.battle_adapters.challenges import CHALLENGE_DIR
from psbot.battle_adapters.credentials import CredentialsError, load_credentials
from psbot.battle_adapters.official import LoginError, create_official_player
from psbot.battle_adapters.public import OpenHours, PublicLimits, PublicPolicy, Pseudonymizer
from psbot.battle_adapters.session import OfficialSession
from psbot.config import BATTLE_FORMAT
from psbot.dataset import HumanBattleRecorder, agent_info
from psbot.logging_setup import setup_logging

LOCK_FILE: Path = CHALLENGE_DIR / "public-hours.lock"

logger = logging.getLogger("psbot.public_hours")


def parse_clock(text: str) -> clock_time:
    try:
        return datetime.strptime(text, "%H:%M").time()
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a 24-hour time like 13:00") from None


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


async def sleep_until(moment: datetime) -> None:
    # Short naps rather than one long sleep, so a Mac that slept through part
    # of the wait still wakes up on time.
    while (left := (moment - now_utc()).total_seconds()) > 0:
        await asyncio.sleep(min(left, 30))


async def open_window(args: argparse.Namespace, hours: OpenHours, end: datetime) -> None:
    credentials = load_credentials()
    when = hours.describe()
    status = f"Challenge me {when}! [Gen 9] Random Battle"
    limits = PublicLimits(per_player=args.per_player, daily_games=args.daily_games, queue_size=args.queue_size)
    public = PublicPolicy.from_disk(limits, status=status[:69])
    player = create_official_player(args.bot, credentials)
    session = OfficialSession(player, max_battles=args.daily_games, public=public)
    if hasattr(player, "recorder"):
        player.recorder = HumanBattleRecorder(
            agent_info(args.bot, player), source="official", pseudonymize=Pseudonymizer.from_disk()
        )
        player.opponent_kind = "human"

    housekeeping = None
    try:
        name = await player.ps_client.wait_until_logged_in()
        if name != credentials.username:
            raise LoginError(f"the server spells the username {name!r}; set PSBOT_USERNAME to exactly that")
        logger.info("open as %s until %s: %s, '%s'", name, f"{end.astimezone(ZoneInfo(hours.tz)):%H:%M %Z}", BATTLE_FORMAT, args.bot)
        housekeeping = asyncio.ensure_future(session.run(timeout=None))
        closing = asyncio.ensure_future(sleep_until(end))
        await asyncio.wait({housekeeping, closing}, return_when=asyncio.FIRST_COMPLETED)
        if housekeeping.done():
            closing.cancel()
            why = "the connection was lost" if player.ps_client.closed else "the day's games are used up"
            logger.warning("closing early: %s", why)
        else:
            await session.stop_accepting(f"Thanks for the challenge! I'm online {when} every day. Come back tomorrow!")
            deadline = end.timestamp() + args.grace * 60
            while (session.active is not None or session._expected is not None) and now_utc().timestamp() < deadline:
                await asyncio.sleep(1)
            if session.active is not None:
                logger.warning("battle still going %d minutes after closing; forfeiting", args.grace)
    finally:
        await session.close()
        if housekeeping is not None:
            housekeeping.cancel()

    won = sum(o.won is True for o in session.outcomes)
    logger.info("closed: %d game(s), %d won, %d declined", len(session.outcomes), won, session.n_rejected)


async def main(args: argparse.Namespace) -> int:
    hours = OpenHours(args.start, args.end, args.tz)
    state, start, end = hours.plan(now_utc())
    local = ZoneInfo(hours.tz)
    if state == "over":
        logger.info("today's window (%s) is over; next opens %s", hours.describe(), f"{start.astimezone(local):%a %H:%M %Z}")
        return 0
    if state == "wait":
        logger.info("waiting until %s to open (%s)", f"{start.astimezone(local):%H:%M %Z}", hours.describe())
        await sleep_until(start)
    await open_window(args, hours, end)
    return 0


def single_instance() -> object | None:
    """Hold an exclusive lock for this run, or None if another run has it."""
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_FILE.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle  # the lock lasts as long as this object


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", type=parse_clock, default=parse_clock("13:00"), help="opening time, 24-hour (default 13:00)")
    parser.add_argument("--end", type=parse_clock, default=parse_clock("14:00"), help="closing time, 24-hour (default 14:00)")
    parser.add_argument("--tz", default="America/New_York", help="time zone of --start/--end (default America/New_York: EST/EDT)")
    parser.add_argument("--grace", type=float, default=20, help="minutes a battle may run past closing before forfeiting")
    parser.add_argument("--bot", default="heuristic_v3_tera", help="scripted bot or checkpoint .zip")
    parser.add_argument("--per-player", type=int, default=PublicLimits().per_player, help="games per player per day")
    parser.add_argument("--daily-games", type=int, default=PublicLimits().daily_games, help="games per day in total")
    parser.add_argument("--queue-size", type=int, default=PublicLimits().queue_size, help="people waiting at most")
    cli_args = parser.parse_args()

    setup_logging(verbose=True)
    lock = single_instance()
    if lock is None:
        logger.info("another public_hours run is already going; exiting")
        sys.exit(0)
    try:
        sys.exit(asyncio.run(main(cli_args)))
    except KeyboardInterrupt:
        print("\nstopped")
    except (CredentialsError, LoginError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)
