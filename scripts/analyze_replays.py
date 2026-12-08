"""Phase 3: estimate the quality of every parsed replay decision.

Usage:
    uv run python scripts/analyze_replays.py run              # resumable; skips analysed replays
    uv run python scripts/analyze_replays.py run --limit 20
    uv run python scripts/analyze_replays.py calibrate        # do the estimates predict anything?

Writes data/replays/analysis/<NN>/<id>.json.gz. The parsed records and their
selected actions are not modified. See psbot/replays/analyze.py for what is
estimated and what it cannot see.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from psbot.replays import ReplayStore
from psbot.replays.analyze import analyze_store
from psbot.replays.calibration import calibration_report
from psbot.replays.store import DEFAULT_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--limit", type=int)
    r.add_argument("--force", action="store_true")
    sub.add_parser("calibrate")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    store = ReplayStore(args.root)
    if args.command == "run":
        print(analyze_store(store, limit=args.limit, force=args.force))
    else:
        print(json.dumps(calibration_report(store), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
