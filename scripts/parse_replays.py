"""Phase 2: re-run collected replays and parse each player's decisions.

Usage:
    uv run python scripts/parse_replays.py resim                 # re-run every new replay on its own simulator version
    uv run python scripts/parse_replays.py resim --no-build      # only versions already built
    uv run python scripts/parse_replays.py parse                 # build per-player records from verified re-runs
    uv run python scripts/parse_replays.py status

`resim` builds each simulator version a replay names (vendor/sims/<commit>,
a few seconds each, from GitHub) and deletes it afterwards unless
--keep-builds. A re-run counts only if it reproduces the replay's log line
for line. Both steps are resumable: finished replays are skipped.
See psbot/replays/resim.py and psbot/replays/perspective.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from psbot.battle_adapters.public import Pseudonymizer
from psbot.replays import ReplayStore
from psbot.replays.parse import ParsedStore, parse_store
from psbot.replays.resim import ResimCache, resimulate
from psbot.replays.store import DEFAULT_ROOT


def status(store: ReplayStore) -> dict:
    cache, parsed = ResimCache(store), ParsedStore(store)
    out: Counter[str] = Counter()
    for row in store.rows():
        if not row.get("valid"):
            continue
        out["valid"] += 1
        if not row.get("resimulable"):
            out["not resimulable"] += 1
        elif not cache.has(row["id"]):
            out["awaiting resim"] += 1
        else:
            entry = cache.load(row["id"])
            out["verified" if entry.get("verified") else f"unverified ({entry.get('reason')})"] += 1
            out["parsed"] += int(parsed.has(row["id"]))
    return dict(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("resim")
    r.add_argument("--keep-builds", action="store_true")
    r.add_argument("--no-build", action="store_true", help="only use simulator versions already built")
    r.add_argument("--min-per-version", type=int, default=1, help="skip versions with fewer replays")
    p = sub.add_parser("parse")
    p.add_argument("--force", action="store_true", help="re-parse everything")
    sub.add_parser("status")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    store = ReplayStore(args.root)
    if args.command == "resim":
        report = resimulate(
            store, keep_builds=args.keep_builds, allow_build=not args.no_build, min_per_version=args.min_per_version
        )
        print(report)
    elif args.command == "parse":
        report = parse_store(store, Pseudonymizer.from_disk(), force=args.force)
        print(report)
        return 1 if report.errors else 0
    else:
        print(json.dumps(status(store), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
