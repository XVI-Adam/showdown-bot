"""Open challenges: anyone may challenge the bot, within limits.

Public mode is for posting the bot's name and letting strangers try it.
Sending the challenge is the other person's own choice, which is what
Showdown's bot policy asks for ("playing against a bot should be optional").
The bot itself still never challenges anyone outside the consent list and
never searches the ladder.

What this module decides, and what it keeps on disk (git-ignored
``data/challenges/``):

* **who may play:** anyone not on the block list (``blocked.txt``);
* **how often:** at most ``per_player`` games per person per day and
  ``daily_games`` in total (``public.json``: today's date and a game count
  per player id; it resets every day);
* **how long the line is:** ``queue_size`` people waiting at most;
* **what a record keeps of a stranger:** a pseudonym instead of the
  username (:class:`Pseudonymizer`), keyed by a random local secret
  (``pseudonym.key``), so ratings still group one person's games but the
  dataset does not name them.

The battle session (:mod:`psbot.battle_adapters.session`) does the waiting
and the talking; everything here is plain data and can be tested on its own.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from poke_env.data import to_id_str

from psbot.battle_adapters.challenges import CHALLENGE_DIR

BLOCK_FILE: Path = CHALLENGE_DIR / "blocked.txt"
PUBLIC_STATE_FILE: Path = CHALLENGE_DIR / "public.json"
PSEUDONYM_KEY_FILE: Path = CHALLENGE_DIR / "pseudonym.key"

# What the bot shows next to its name. The server allows under 70 characters.
STATUS = "Challenge me! [Gen 9] Random Battle"


@dataclass(frozen=True)
class PublicLimits:
    per_player: int = 3  # games per person per day
    daily_games: int = 60  # games per day, everyone together
    queue_size: int = 10  # people waiting while a battle is on
    next_gap: float = 5.0  # seconds between one battle ending and the next accept


# -------------------------------------------------------------- block list


def read_blocked(path: Path = BLOCK_FILE) -> frozenset[str]:
    """Blocked user ids. One name per line; ``#`` starts a comment."""
    if not path.exists():
        return frozenset()
    ids = (to_id_str(line.split("#", 1)[0].strip()) for line in path.read_text(encoding="utf-8").splitlines())
    return frozenset(i for i in ids if i)


def block(name: str, note: str = "", path: Path = BLOCK_FILE) -> bool:
    """Add a player to the block list. Returns False if already there."""
    if to_id_str(name) in read_blocked(path):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = f"  # blocked {date.today():%Y-%m-%d}" + (f": {note}" if note else "")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(f"{name}{stamp}\n")
    return True


def unblock(name: str, path: Path = BLOCK_FILE) -> bool:
    if not path.exists():
        return False
    target = to_id_str(name)
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [l for l in lines if to_id_str(l.split("#", 1)[0].strip()) != target]
    path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return len(kept) != len(lines)


# ------------------------------------------------------------ daily counts


@dataclass
class PublicState:
    """Games started today, per player id. Saved after every change, so a
    restart in the middle of the day keeps the limits."""

    day: str
    games: dict[str, int] = field(default_factory=dict)
    path: Path | None = None

    @classmethod
    def load(cls, path: Path | None = PUBLIC_STATE_FILE, today: str | None = None) -> "PublicState":
        today = today or date.today().isoformat()
        raw: Any = {}
        if path is not None:
            try:
                raw = json.loads(path.read_text())
            except (OSError, ValueError):
                raw = {}
        if not isinstance(raw, dict) or raw.get("day") != today:
            return cls(today, path=path)  # a new day: everything resets
        games = {str(k): int(v) for k, v in (raw.get("games") or {}).items()}
        return cls(today, games, path)

    @property
    def total(self) -> int:
        return sum(self.games.values())

    def played(self, player: str) -> int:
        return self.games.get(to_id_str(player), 0)

    def record_game(self, player: str) -> None:
        self._roll_over()
        pid = to_id_str(player)
        self.games[pid] = self.games.get(pid, 0) + 1
        self.save()

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"day": self.day, "games": self.games}, indent=1))

    def _roll_over(self) -> None:
        today = date.today().isoformat()
        if today != self.day:
            self.day, self.games = today, {}


@dataclass
class PublicPolicy:
    """Everything public mode needs to decide whether someone may play."""

    limits: PublicLimits = field(default_factory=PublicLimits)
    state: PublicState = field(default_factory=lambda: PublicState.load(None))
    blocked: frozenset[str] = frozenset()
    status: str = STATUS  # shown next to the bot's name; under 70 characters

    @classmethod
    def from_disk(cls, limits: PublicLimits | None = None, status: str = STATUS) -> "PublicPolicy":
        return cls(limits or PublicLimits(), PublicState.load(), read_blocked(), status)

    def refusal(self, player: str) -> str | None:
        """Why ``player`` may not play now, worded for them, or None.
        Checked when they challenge and again when their turn comes."""
        self.state._roll_over()
        pid = to_id_str(player)
        if pid in self.blocked:
            return "you can't challenge this bot"
        if self.state.total >= self.limits.daily_games:
            return f"I've played my {self.limits.daily_games} games for today. Try again tomorrow!"
        if self.state.played(pid) >= self.limits.per_player:
            return f"you've played your {self.limits.per_player} games for today. Try again tomorrow!"
        return None


# --------------------------------------------------------------- pseudonyms


class Pseudonymizer:
    """Stable, non-reversible names for strangers in the battle records.

    ``anon-`` plus the first 10 hex digits of HMAC-SHA256(secret, user id):
    the same person always gets the same pseudonym, so per-player ratings
    still work, but without the secret nobody can check a guess. Deleting
    ``pseudonym.key`` severs every old pseudonym from every new one.
    """

    def __init__(self, secret: bytes) -> None:
        if len(secret) < 16:
            raise ValueError("the pseudonym secret must be at least 16 bytes")
        self._secret = secret

    @classmethod
    def from_disk(cls, path: Path = PSEUDONYM_KEY_FILE) -> "Pseudonymizer":
        try:
            secret = bytes.fromhex(path.read_text().strip())
        except (OSError, ValueError):
            secret = secrets.token_bytes(32)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(secret.hex())
            path.chmod(0o600)
        return cls(secret)

    def __call__(self, username: str) -> str:
        digest = hmac.new(self._secret, to_id_str(username).encode(), hashlib.sha256).hexdigest()
        return f"anon-{digest[:10]}"


# ------------------------------------------------------------- open hours


@dataclass(frozen=True)
class OpenHours:
    """A daily window, in a named time zone so daylight saving is handled
    (``America/New_York`` is EST in winter and EDT in summer)."""

    start: time
    end: time
    tz: str = "America/New_York"

    def __post_init__(self) -> None:
        ZoneInfo(self.tz)  # fail early on a misspelt zone
        if self.end <= self.start:
            raise ValueError("the window must end after it starts, on the same day")

    def window(self, now: datetime) -> tuple[datetime, datetime]:
        """Today's window in the zone, for an aware ``now``."""
        day = now.astimezone(ZoneInfo(self.tz)).date()
        zone = ZoneInfo(self.tz)
        return datetime.combine(day, self.start, zone), datetime.combine(day, self.end, zone)

    def plan(self, now: datetime) -> tuple[str, datetime, datetime]:
        """``("wait" | "open" | "over", start, end)`` for today's window."""
        start, end = self.window(now)
        if now < start:
            return "wait", start, end
        if now < end:
            return "open", start, end
        return "over", start + timedelta(days=1), end + timedelta(days=1)

    def describe(self) -> str:
        """``1-2pm ET``-style wording for messages to players."""

        def clock(t: time) -> str:
            hour = t.hour % 12 or 12
            return f"{hour}:{t.minute:02d}" if t.minute else str(hour)

        meridiem = "am" if self.start.hour < 12 else "pm"
        same = (self.start.hour < 12) == (self.end.hour < 12)
        first = clock(self.start) + ("" if same else meridiem)
        zone = "ET" if self.tz == "America/New_York" else self.tz
        return f"{first}-{clock(self.end)}{'am' if self.end.hour < 12 else 'pm'} {zone}"
