"""Phase A: paired evaluation of two agents (each team pair played both ways).

Usage:
    uv run python scripts/evaluate_paired.py heuristic_v2 heuristic -n 500 --run-dir logs/eval/paired-x --shard 0/4
    uv run python scripts/evaluate_paired.py heuristic_v2 heuristic --run-dir logs/eval/paired-x --report
    uv run python scripts/evaluate_paired.py - - --run-dir RUN_A --report --compare RUN_B   # same seed and opponent

Pairs are numbered from 0 and generated from --seed, so two runs with the
same seed play the same teams. --shard i/k plays every k-th block of pairs, so
several processes can share a run; each appends to its own files and --report
combines whatever is there. --record-states also saves every position both
players decided in, labelled with the result (psbot/value/collect.py). See psbot/evaluation/paired.py for the method.

Requires the local server with the paired format: re-run
scripts/setup_showdown.sh once, then scripts/start_server.sh.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

from poke_env import AccountConfiguration

from psbot.config import local_server_configuration
from psbot.evaluation.paired import (
    PAIRED_FORMAT,
    SequenceTeambuilder,
    compare_runs,
    generate_team_pairs,
    score_pairs,
    simulator_commit,
    summarise_pairs,
    team_orders,
    write_jsonl,
)
from psbot.evaluation.probe import MetricsSink, attach
from psbot.evaluation.summary import summarise as metric_summary
from psbot.logging_setup import setup_logging
from psbot.opponents import make_opponent
from psbot.runner import BattleRunError, run_battles
from psbot.server import ServerUnavailableError, require_server
from psbot.value.collect import StateSink, attach_states

BLOCK = 50  # pairs per batch of battles (fresh players each batch)


def species_of(battle) -> list[str]:
    return [mon.base_species for mon in battle.team.values()]


async def play_block(args: argparse.Namespace, start: int, run_dir: Path, shard: int) -> dict:
    pairs = generate_team_pairs(min(BLOCK, args.n_pairs - start), args.seed, start=start)
    teams_a, teams_b = team_orders(pairs)
    sink = MetricsSink(run_dir / f"battles-{shard}.jsonl")
    states = StateSink() if args.record_states else None
    players = {}
    for side, name, other, teams in (("a", args.agent_a, args.agent_b, teams_a), ("b", args.agent_b, args.agent_a, teams_b)):
        player = make_opponent(
            name,
            account_configuration=AccountConfiguration.generate(f"{side}{name}"[:8], rand=True),
            battle_format=PAIRED_FORMAT,
            server_configuration=local_server_configuration(),
            max_concurrent_battles=args.concurrency,
            team=SequenceTeambuilder(teams),
        )
        players[side] = attach(player, sink, name, other)
        if states is not None:
            attach_states(player, states, name)
    started = time.monotonic()
    await run_battles(players["a"], players["b"], n_battles=len(teams_a), timeout_per_battle=300)
    games = []
    for tag, battle in players["a"].battles.items():
        other = players["b"].battles.get(tag)
        games.append({
            "battle_id": tag,
            "won": battle.won,
            "turns": battle.turn,
            "a_species": species_of(battle),
            "b_species": species_of(other) if other is not None else [],
        })  # fmt: skip
    scored, dropped = score_pairs(games, pairs)
    write_jsonl(run_dir / f"games-{shard}.jsonl", games)
    write_jsonl(run_dir / f"pairs-{shard}.jsonl", scored)
    extra = {}
    if states is not None:
        extra = {"states": states.save(run_dir / "states" / f"{start:05d}.npz"), "state_failures": states.n_failed}
    return {**extra, "start": start, "pairs": len(scored), "dropped": dropped, "seconds": round(time.monotonic() - started, 1)}


async def run_shard(args: argparse.Namespace) -> int:
    index, count = (int(x) for x in args.shard.split("/"))
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    meta = run_dir / "meta.json"
    if not meta.exists():
        meta.write_text(json.dumps({"agent_a": args.agent_a, "agent_b": args.agent_b, "n_pairs": args.n_pairs,
                                    "seed": args.seed, "simulator_commit": simulator_commit()}, indent=1))  # fmt: skip
    done_path = run_dir / f"blocks-{index}.jsonl"
    done = {json.loads(line)["start"] for line in done_path.read_text().splitlines()} if done_path.exists() else set()
    for start in list(range(0, args.n_pairs, BLOCK))[index::count]:
        if start in done:  # resume an interrupted shard
            continue
        result = await play_block(args, start, run_dir, index)
        write_jsonl(done_path, [result])
        print(f"[shard {index}] pairs {start}-{start + BLOCK - 1}: {result['pairs']} verified, "
              f"dropped {result['dropped']}, {result['seconds']:.0f}s", flush=True)  # fmt: skip
    return 0


def load_pairs(run_dir: Path) -> list[dict]:
    return [json.loads(line) for path in sorted(run_dir.glob("pairs-*.jsonl")) for line in path.read_text().splitlines()]


def compare(run_dir: Path, other: Path) -> int:
    meta, other_meta = (json.loads((d / "meta.json").read_text()) for d in (run_dir, other))
    if (meta["seed"], meta["agent_b"]) != (other_meta["seed"], other_meta["agent_b"]):
        print("error: the runs must share the seed and the opponent", file=sys.stderr)
        return 1
    result = compare_runs(load_pairs(run_dir), load_pairs(other))
    low, high = result["ci"]
    print(f"{meta['agent_a']} minus {other_meta['agent_a']}, both vs {meta['agent_b']} on the same "
          f"{result['n_pairs']} team pairs (seed {meta['seed']}): {result['difference']:+.1%} ({low:+.1%} to {high:+.1%})")  # fmt: skip
    return 0


def report(run_dir: Path) -> int:
    meta = json.loads((run_dir / "meta.json").read_text())
    rows = load_pairs(run_dir)
    blocks = [json.loads(line) for path in sorted(run_dir.glob("blocks-*.jsonl")) for line in path.read_text().splitlines()]
    dropped: dict[str, int] = {}
    for block in blocks:
        for key, value in block["dropped"].items():
            dropped[key] = dropped.get(key, 0) + value
    s = summarise_pairs(rows)
    print(f"{meta['agent_a']} vs {meta['agent_b']}, seed {meta['seed']}, simulator {meta['simulator_commit'][:10]}")
    print(f"verified pairs: {s.n_pairs} ({2 * s.n_pairs} battles); dropped games: {dropped}")
    print(f"win rate {s.win_rate:.1%}  paired 95% CI {s.ci[0]:.1%} to {s.ci[1]:.1%}")
    print(f"           same battles treated as independent: {s.unpaired_ci[0]:.1%} to {s.unpaired_ci[1]:.1%}")
    print(f"split pairs (one win each): {s.split_pairs:.1%}")
    print(f"variance ratio {s.variance_ratio:.2f}: worth {s.effective_battles:,.0f} independent battles")
    battles = [json.loads(line) for path in sorted(run_dir.glob("battles-*.jsonl")) for line in path.read_text().splitlines()]
    for agent, opponent in ((meta["agent_a"], meta["agent_b"]), (meta["agent_b"], meta["agent_a"])):
        rows = [r for r in battles if r["agent"] == agent and r["opponent"] == opponent]
        if not rows:
            continue
        m = metric_summary(rows)
        print(f"\n{agent} (vs {opponent}), {m['battles']} battles:")
        for label, value in (
            ("faced a setup sweeper", m["setup"]["faced"]),
            ("  win rate when facing one", m["setup"]["win_rate_when_faced"]),
            ("swept (3+ KOs by one Pokémon)", m["swept"]),
            ("moves into an immunity", m["immune_moves"]),
            ("moves missed or failed", m["missed_or_failed_moves"]),
            ("switch-in fainted before acting", m["switches"]["fainted_before_acting"]),
        ):
            low, high = value["ci"]
            shown = "-" if value["value"] is None else f"{value['value']:.1%} ({low:.1%} to {high:.1%}), n={value['n']}"
            print(f"  {label:<34} {shown}")
        if agent == meta["agent_b"] and meta["agent_a"] == meta["agent_b"]:
            break  # a mirror labels both sides the same: one summary covers both
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("agent_a")
    parser.add_argument("agent_b")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("-n", "--n-pairs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard", default="0/1", help="i/k: play every k-th block of pairs starting at i")
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--record-states", action="store_true", help="save positions for the value network (Phase D)")
    parser.add_argument("--report", action="store_true", help="summarise the run directory")
    parser.add_argument("--compare", metavar="RUN_DIR", help="with --report: pair-by-pair difference from another run")
    args = parser.parse_args()
    setup_logging(verbose=False)
    if args.report:
        if args.compare:
            return compare(Path(args.run_dir), Path(args.compare))
        return report(Path(args.run_dir))
    try:
        require_server()
        return asyncio.run(run_shard(args))
    except (ServerUnavailableError, BattleRunError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
