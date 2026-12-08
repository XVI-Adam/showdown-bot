"""Phase 5: build a versioned dataset from parsed replays.

Usage:
    uv run python scripts/build_datasets.py                                   # public replays
    uv run python scripts/build_datasets.py --name all \
        --source public=data/replays --source champion=data/replays-local/champion-losses

Writes data/replays/datasets/<name>-v<N>/ (never overwrites) and prints the
manifest's counts, leakage and player overlap. Formats: psbot/replays/datasets.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from psbot.replays import ReplayStore
from psbot.replays.datasets import DATASETS_DIR, Source, build_dataset
from psbot.replays.store import DEFAULT_ROOT


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="replays")
    parser.add_argument("--source", action="append", metavar="NAME=ROOT",
                        help=f"replay store to include (repeatable; default public={DEFAULT_ROOT})")  # fmt: skip
    parser.add_argument("--out", type=Path, default=DATASETS_DIR)
    parser.add_argument("--salt", default="psbot-replays")
    parser.add_argument("--validation", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()
    sources = []
    for spec in args.source or [f"public={DEFAULT_ROOT}"]:
        name, _, root = spec.partition("=")
        if not root:
            parser.error(f"--source needs NAME=ROOT, got {spec!r}")
        sources.append(Source(name, ReplayStore(Path(root))))
    target = build_dataset(sources, args.name, out=args.out, salt=args.salt,
                           validation=args.validation, test=args.test)  # fmt: skip
    manifest = json.loads((target / "manifest.json").read_text())
    print(f"wrote {target}")
    print(json.dumps({k: manifest[k] for k in ("sources", "counts", "leakage", "player_overlap")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
