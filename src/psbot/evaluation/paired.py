"""Paired battles: every team pair is played twice, with the teams swapped.

Why: in random battles the team you are dealt decides a large share of the
result. Two agents playing independent random battles therefore measure the
agents *and* the luck of the draw, and the luck needs thousands of battles to
average out. If each pair of teams is played twice, once with agent A on team
X and once with A on team Y, the draw affects both agents equally and largely
cancels within the pair. What is left is mostly the difference in play.

How:

* ``generate_team_pairs`` asks the pinned simulator's own random-battle
  generator for teams, from a seed, so the sets are exactly what Gen 9 Random
  Battle would deal and a run can be repeated.
* The battles are played in ``gen9pairedrandombattle``, a custom format added
  by ``scripts/showdown/custom-formats.ts``: the Random Battle ruleset, but the
  players bring the teams.
* ``SequenceTeambuilder`` hands each player its teams in order. Agent A gets
  X0, Y0, X1, Y1, ... and agent B gets Y0, X0, Y1, X1, ...
* poke-env does not report which team a battle used, so ``identify_team``
  recognises it afterwards from the species on our side, and ``score_pairs``
  checks that both games of each pair really used the swapped teams. A pair
  that cannot be verified is dropped and counted, never guessed.

The statistic is the pair score: (A's result in game 1 + in game 2) / 2, with
a tie worth half. Its mean is A's win rate; its interval comes from the
spread of pair scores, which is what pairing shrinks.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from poke_env.teambuilder import Teambuilder

from psbot.config import PROJECT_ROOT
from psbot.runner import wilson_interval

PAIRED_FORMAT = "gen9pairedrandombattle"
GENERATOR_FORMAT = "gen9randombattle"
PS_DIR = PROJECT_ROOT / "vendor" / "pokemon-showdown"
CACHE_DIR = PROJECT_ROOT / "data" / "paired"
MIN_OVERLAP = 4  # species a battle's team must share with a generated team to count as it
Z = 1.96

_GENERATOR_JS = r"""
const {Dex, Teams, toID} = require('./dist/sim');
const [format, ...seeds] = process.argv.slice(1);
const out = seeds.map(seed => {
  const team = Teams.generate(format, {seed});
  return {seed, packed: Teams.pack(team), species: team.map(s => toID(Dex.species.get(s.species).baseSpecies))};
});
process.stdout.write(JSON.stringify(out));
"""


@dataclass(frozen=True)
class GeneratedTeam:
    seed: str
    packed: str
    species: tuple[str, ...]  # base species ids, for recognising the team in a battle


@dataclass(frozen=True)
class TeamPair:
    index: int
    x: GeneratedTeam
    y: GeneratedTeam


def team_seed(base_seed: int, pair: int, side: str) -> str:
    """Simulator PRNG seed for one team. Derived by hashing, so pair 7 of
    seed 1 is the same team however many pairs a run asks for."""
    digest = hashlib.sha256(f"psbot-paired:{base_seed}:{pair}:{side}".encode()).hexdigest()
    return f"sodium,{digest[:32]}"


def generate_team_pairs(n_pairs: int, base_seed: int = 0, *, start: int = 0) -> list[TeamPair]:
    """Teams for pairs ``start`` to ``start + n_pairs - 1`` from the simulator's
    random-battle generator. Cached under data/paired, since the teams depend
    only on the seed and the simulator commit."""
    if not (PS_DIR / "dist" / "sim").is_dir():
        raise RuntimeError("simulator not built; run scripts/setup_showdown.sh and start it once")
    indices = range(start, start + n_pairs)
    seeds = [team_seed(base_seed, i, side) for i in indices for side in ("x", "y")]
    cache = CACHE_DIR / f"{simulator_commit()[:10]}-seed{base_seed}.json"
    known = _read_cache(cache)
    missing = [s for s in seeds if s not in known]
    for chunk in range(0, len(missing), 500):  # keep the command line short
        batch = missing[chunk : chunk + 500]
        result = subprocess.run(
            ["node", "-e", _GENERATOR_JS, GENERATOR_FORMAT, *batch],
            cwd=PS_DIR, capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        if result.returncode != 0:
            raise RuntimeError(f"team generation failed: {result.stderr[-500:]}")
        for row in json.loads(result.stdout):
            known[row["seed"]] = row
    if missing:
        _write_cache(cache, known)

    def team(seed: str) -> GeneratedTeam:
        row = known[seed]
        return GeneratedTeam(seed, row["packed"], tuple(row["species"]))

    return [
        TeamPair(i, team(team_seed(base_seed, i, "x")), team(team_seed(base_seed, i, "y")))
        for i in indices
    ]


def _read_cache(path: Path) -> dict[str, dict[str, Any]]:
    """The cached teams, or nothing if the file is missing or unreadable (the
    teams are then simply generated again)."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _write_cache(path: Path, known: dict[str, dict[str, Any]]) -> None:
    """Write atomically: shards running in parallel share this file, and a
    plain write lets one process read another's half-written file. Merges
    with what is there now, so one shard does not drop another's teams."""
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = {**_read_cache(path), **known}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(merged))
    os.replace(tmp, path)


def simulator_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(PS_DIR), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class SequenceTeambuilder(Teambuilder):
    """Yields the given packed teams in order, one per battle."""

    def __init__(self, teams: Sequence[str]) -> None:
        self.teams = list(teams)
        self.position = 0

    def yield_team(self) -> str:
        if self.position >= len(self.teams):
            raise RuntimeError(f"asked for team {self.position + 1} of {len(self.teams)}")
        team = self.teams[self.position]
        self.position += 1
        return team


def team_orders(pairs: Sequence[TeamPair]) -> tuple[list[str], list[str]]:
    """Packed teams for agent A and agent B, battle by battle."""
    a: list[str] = []
    b: list[str] = []
    for pair in pairs:
        a += [pair.x.packed, pair.y.packed]
        b += [pair.y.packed, pair.x.packed]
    return a, b


def identify_team(species: Iterable[str], pairs: Sequence[TeamPair]) -> tuple[int, str] | None:
    """(pair index, "x" or "y") of the generated team with these base species,
    or None unless exactly one team shares at least ``MIN_OVERLAP`` of them."""
    seen = set(species)
    matches = [
        (pair.index, side)
        for pair in pairs
        for side, team in (("x", pair.x), ("y", pair.y))
        if len(seen & set(team.species)) >= MIN_OVERLAP
    ]
    return matches[0] if len(matches) == 1 else None


def _score(won: bool | None) -> float:
    return 1.0 if won is True else 0.0 if won is False else 0.5


def score_pairs(
    games: Iterable[dict[str, Any]], pairs: Sequence[TeamPair]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Group finished games into verified pairs.

    Each game is ``{"battle_id", "won" (from A's side), "a_species",
    "b_species"}``. A pair is kept only when it has exactly two games, A had X
    in one and Y in the other, and B had the other team each time.

    Returns the pairs (``{"pair", "a_on_x", "a_on_y", "score"}``) and counts
    of what was dropped and why.
    """
    by_pair: dict[int, dict[str, list[dict[str, Any]]]] = {}
    dropped = {"unidentified": 0, "not_swapped": 0, "incomplete": 0}
    for game in games:
        a, b = identify_team(game["a_species"], pairs), identify_team(game["b_species"], pairs)
        if a is None or b is None:
            dropped["unidentified"] += 1
            continue
        if a[0] != b[0] or a[1] == b[1]:
            dropped["not_swapped"] += 1
            continue
        by_pair.setdefault(a[0], {"x": [], "y": []})[a[1]].append(game)
    scored = []
    for index in sorted(by_pair):
        sides = by_pair[index]
        if len(sides["x"]) != 1 or len(sides["y"]) != 1:
            dropped["incomplete"] += len(sides["x"]) + len(sides["y"])
            continue
        on_x, on_y = _score(sides["x"][0]["won"]), _score(sides["y"][0]["won"])
        scored.append({
            "pair": index,
            "a_on_x": on_x,
            "a_on_y": on_y,
            "score": (on_x + on_y) / 2,
            "battles": [sides["x"][0]["battle_id"], sides["y"][0]["battle_id"]],
        })  # fmt: skip
    return scored, dropped


@dataclass(frozen=True)
class PairedSummary:
    """A's win rate from paired games, with the interval pairing gives and the
    one the same number of independent battles would have given."""

    n_pairs: int
    win_rate: float
    ci: tuple[float, float]
    unpaired_ci: tuple[float, float]  # Wilson interval treating the 2n games as independent
    pair_variance: float  # variance of a pair score
    variance_ratio: float  # independent-battle variance / paired variance, per pair
    split_pairs: float  # share of pairs each agent won once (score 0.5)

    @property
    def effective_battles(self) -> float:
        """Independent battles that would give the same precision."""
        return 2 * self.n_pairs * self.variance_ratio


def summarise_pairs(scored: Sequence[dict[str, Any]]) -> PairedSummary:
    n = len(scored)
    if n < 2:
        raise ValueError("need at least two verified pairs")
    scores = [p["score"] for p in scored]
    mu = sum(scores) / n
    var = sum((s - mu) ** 2 for s in scores) / (n - 1)
    half = Z * math.sqrt(var / n)
    games = [p["a_on_x"] for p in scored] + [p["a_on_y"] for p in scored]
    wins = sum(games)
    # Variance of the mean of two independent games with the same win rate.
    independent = mu * (1 - mu) / 2
    return PairedSummary(
        n_pairs=n,
        win_rate=mu,
        ci=(max(0.0, mu - half), min(1.0, mu + half)),
        unpaired_ci=wilson_interval(round(wins), 2 * n),
        pair_variance=var,
        variance_ratio=independent / var if var > 0 else math.inf,
        split_pairs=sum(s == 0.5 for s in scores) / n,
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def compare_runs(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Two agents' pair scores on the *same* team pairs (two runs with the same
    seed against the same opponent): the mean difference and its 95%
    interval, over the pairs both runs verified. Comparing pair by pair
    removes the team draw a second time, on top of the swap."""
    scores_b = {p["pair"]: p["score"] for p in b}
    diffs = [p["score"] - scores_b[p["pair"]] for p in a if p["pair"] in scores_b]
    n = len(diffs)
    if n < 2:
        raise ValueError("need at least two pairs played in both runs")
    mu = sum(diffs) / n
    var = sum((d - mu) ** 2 for d in diffs) / (n - 1)
    half = Z * math.sqrt(var / n)
    return {"n_pairs": n, "difference": mu, "ci": (mu - half, mu + half)}
