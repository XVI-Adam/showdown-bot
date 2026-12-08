"""Phase 4: rank failure categories and write a report for each lost battle.

Usage:
    # human replays: aggregates to reports/, per-loss pages to git-ignored data/
    uv run python scripts/failure_report.py --root data/replays --title "Human replays" \
        --summary reports/replay-failures-human.md --losses data/replays/losses
    # our champion's local battles (sides whose account starts with "Agent")
    uv run python scripts/failure_report.py --root data/replays-local/champion-losses --select prefix:Agent \
        --title "heuristic_v3_tera" --summary reports/replay-failures-champion.md --losses reports/champion-losses --max-losses 5

Needs analysed replays (scripts/analyze_replays.py). All failures are also
written as JSON lines next to the store (<root>/failures.jsonl).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from psbot.replays import ReplayStore
from psbot.replays.report import collect, everyone, failures_json, loss_report, player_prefix, summary_markdown

NOTE = (
    "Impact is estimated win probability lost (value network, or estimator regret divided by its exchange "
    "scale); confidence falls with estimator disagreement and hidden information. Every estimate comes from "
    "our own engine, search and value network, so it shares their blind spots. Compare the losing and winning "
    "tables: a category as frequent in wins as in losses is more likely a habit of the models than a cause of "
    "defeat. preventable_sweep is defined by the sweep that followed, which itself predicts losing, so its "
    "win-rate effect overstates its validity. Definitions: psbot/replays/failures.py."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--select", default="all", help="all, or prefix:<account name prefix>")
    parser.add_argument("--title", default="Replay failure analysis")
    parser.add_argument("--summary", type=Path, help="Markdown file for the ranked tables")
    parser.add_argument("--losses", type=Path, help="directory for one page per lost battle")
    parser.add_argument("--max-losses", type=int, help="only the N losses with the most failure impact")
    args = parser.parse_args()

    select = everyone if args.select == "all" else player_prefix(args.select.split(":", 1)[1])
    store = ReplayStore(args.root)
    results = collect(store, select)
    if not results:
        print("nothing analysed matches; run scripts/analyze_replays.py first")
        return 1
    text = summary_markdown(args.title, results, NOTE)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(text, encoding="utf-8")
        print(f"wrote {args.summary}")
    else:
        print(text)
    with (args.root / "failures.jsonl").open("w", encoding="utf-8") as fh:
        for row in failures_json(results):
            fh.write(json.dumps(row) + "\n")
    if args.losses:
        losses = [r for r in results if r.won is False]
        losses.sort(key=lambda r: -sum(f.impact * f.confidence for f in r.failures))
        args.losses.mkdir(parents=True, exist_ok=True)
        for r in losses[: args.max_losses] if args.max_losses else losses:
            (args.losses / f"{r.battle}-{r.side}.md").write_text(loss_report(r, args.title), encoding="utf-8")
        print(f"wrote {min(len(losses), args.max_losses or len(losses))} loss report(s) to {args.losses}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
