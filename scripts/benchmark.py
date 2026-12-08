"""Phase 6: the controlled benchmark and the promotion rule.

Usage:
    uv run python scripts/benchmark.py run search_tera -n 2000 --shards 4         # champion panel (once)
    uv run python scripts/benchmark.py run CANDIDATE -n 2000 --shards 4           # panel + head to head
    uv run python scripts/benchmark.py report CANDIDATE [--dataset data/replays/datasets/all-v1]

CANDIDATE is any agent name make_opponent knows (heuristic, search_value, ...)
or a PPO checkpoint path. Every run uses the reserved benchmark seed and is
resumable (re-run the same command). Runs live in logs/benchmark/<agent>/vs-<opponent>/;
the report goes to reports/benchmark-<candidate>.md. Method and promotion
rule: psbot/evaluation/benchmark.py. Needs the local server (scripts/start_server.sh).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from psbot.config import PROJECT_ROOT
from psbot.evaluation.benchmark import BENCHMARK_SEED, CHAMPION, MIN_PAIRS, PANEL, RUNS_DIR, benchmark_report, run_dir, safe_name


def play(agent: str, opponent: str, n_pairs: int, shards: int, concurrency: int, root: Path) -> int:
    directory = run_dir(agent, opponent, root)
    directory.mkdir(parents=True, exist_ok=True)
    procs = []
    for i in range(shards):
        cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "evaluate_paired.py"), agent, opponent,
               "-n", str(n_pairs), "--seed", str(BENCHMARK_SEED), "--run-dir", str(directory),
               "--shard", f"{i}/{shards}", "--concurrency", str(concurrency)]  # fmt: skip
        log = (directory / f"shard{i}.log").open("a")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    print(f"{agent} vs {opponent}: shards exited {codes}", flush=True)
    return max(codes)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("candidate")
    r.add_argument("-n", "--n-pairs", type=int, default=MIN_PAIRS)
    r.add_argument("--shards", type=int, default=4)
    r.add_argument("--concurrency", type=int, default=10)
    r.add_argument("--opponents", nargs="*", default=list(PANEL))
    rep = sub.add_parser("report")
    rep.add_argument("candidate")
    rep.add_argument("--dataset", type=Path, help="score opponent prediction on this dataset's test split")
    rep.add_argument("--min-pairs", type=int, default=MIN_PAIRS)
    for p in (r, rep):
        p.add_argument("--root", type=Path, default=RUNS_DIR, help="runs directory (a scratch root for smoke tests)")
    args = parser.parse_args()

    if args.command == "run":
        status = 0
        for opponent in args.opponents:
            status |= play(args.candidate, opponent, args.n_pairs, args.shards, args.concurrency, args.root)
        if args.candidate != CHAMPION:
            status |= play(args.candidate, CHAMPION, args.n_pairs, args.shards, args.concurrency, args.root)
        return status

    prediction = None
    if args.dataset:
        from psbot.replays.prediction import held_out_rows, score

        prediction = score(held_out_rows(args.dataset))
    text, decision = benchmark_report(args.candidate, args.root, prediction=prediction, min_pairs=args.min_pairs)
    out = (PROJECT_ROOT / "reports" if args.root == RUNS_DIR else args.root) / f"benchmark-{safe_name(args.candidate)}.md"
    out.write_text(text)
    print(text)
    print(f"wrote {out}")
    return 0 if decision.promote or args.candidate == CHAMPION else 2


if __name__ == "__main__":
    sys.exit(main())
