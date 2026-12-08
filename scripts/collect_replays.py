"""Phase 1: collect public Gen 9 Random Battle replays.

Usage:
    uv run python scripts/collect_replays.py collect --max-replays 200        # newest first, resumable
    uv run python scripts/collect_replays.py collect --sort rating --max-pages 5
    uv run python scripts/collect_replays.py collect --refresh                # pick up new uploads
    uv run python scripts/collect_replays.py collect --our-bot                # battles of our bot account
    uv run python scripts/collect_replays.py collect --user SomeName --label someone
    uv run python scripts/collect_replays.py status                           # what is stored
    uv run python scripts/collect_replays.py revalidate                       # re-apply the rules

Ctrl-C at any time is safe: the cursor is saved after every page and stored
replays are never fetched again. Each run stops after --max-requests requests
(default 500) with at least --interval seconds (default 1.5) between them.
Stored under data/replays/ (git-ignored); see psbot/replays/store.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from psbot.battle_adapters.credentials import ENV_FILE, USERNAME_VAR, read_env_file
from psbot.replays import Collector, Query, ReplayApi, ReplayStore, summarise
from psbot.replays.store import DEFAULT_ROOT
from psbot.replays.validate import DEFAULT_FORMAT, MIN_TURNS


def our_bot_username() -> str | None:
    """The bot account's username only; the password is never read here."""
    return (os.environ.get(USERNAME_VAR) or read_env_file(ENV_FILE).get(USERNAME_VAR) or "").strip() or None


def collect(args: argparse.Namespace, store: ReplayStore) -> int:
    user, label = args.user, args.label
    if args.our_bot:
        user = our_bot_username()
        if not user:
            print(f"--our-bot needs {USERNAME_VAR} in the environment or .env")
            return 2
        label = label or "our_bot"
    elif user:
        label = label or "user"
    query = Query(format_id=args.format, user=user, sort=args.sort, label=label)
    api = ReplayApi(min_interval=args.interval, max_requests=args.max_requests)
    repaired = store.reconcile()
    if repaired:
        print(f"indexed {repaired} replay(s) left unindexed by an earlier interrupted run")
    collector = Collector(api, store, min_rating=args.min_rating)
    try:
        stats = collector.run(query, max_pages=args.max_pages, max_replays=args.max_replays, refresh=args.refresh)
    except ValueError as exc:
        print(exc)
        return 2
    except KeyboardInterrupt:
        print("\ninterrupted; progress up to the last finished page is saved")
        return 130
    print(f"query {query.source}: stopped ({stats.stopped}) after {api.requests} requests")
    print(
        f"  pages {stats.pages}, listed {stats.listed}, already stored {stats.already_stored}, "
        f"filtered {stats.filtered}, fetched {stats.fetched}, added {stats.added} "
        f"({stats.valid} valid), same battle under another id {stats.duplicate_log}, gone {stats.not_found}"
    )
    if stats.reasons:
        print(f"  invalid: {stats.reasons}")
    print(f"  store now holds {len(store)} replays")
    return 1 if stats.stopped == "api_error" else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="store directory")
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--format", default=DEFAULT_FORMAT)
    c.add_argument("--sort", choices=("time", "rating"), default="time")
    who = c.add_mutually_exclusive_group()
    who.add_argument("--user", help="only replays this user played in")
    who.add_argument("--our-bot", action="store_true", help="only replays of our bot account (PSBOT_USERNAME)")
    c.add_argument("--label", help="source label stored with each replay (default: derived from the query)")
    c.add_argument("--refresh", action="store_true", help="walk from the newest to the last refresh")
    c.add_argument("--min-rating", type=int, help="skip replays rated below this, and unrated ones")
    c.add_argument("--max-replays", type=int, help="stop after adding this many")
    c.add_argument("--max-pages", type=int)
    c.add_argument("--max-requests", type=int, default=500)
    c.add_argument("--interval", type=float, default=1.5, help="minimum seconds between requests")
    sub.add_parser("status")
    r = sub.add_parser("revalidate")
    r.add_argument("--format", default=DEFAULT_FORMAT)
    r.add_argument("--min-turns", type=int, default=MIN_TURNS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if getattr(args, "interval", 1.5) < 1.0:
        parser.error("--interval below 1 second is not allowed")

    store = ReplayStore(args.root)
    if args.command == "collect":
        return collect(args, store)
    if args.command == "status":
        print(json.dumps(summarise(store), indent=1))
        return 0
    print(store.revalidate(args.format, args.min_turns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
