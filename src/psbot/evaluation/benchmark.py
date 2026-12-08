"""The controlled benchmark every new agent is compared on, and the rule for
promoting one over the champion.

The benchmark
-------------
* **Held-out teams.** Paired battles (``psbot.evaluation.paired``) on team
  pairs generated from ``BENCHMARK_SEED``. That seed is reserved: no state
  recording, tuning or training run may use it, so a candidate cannot have
  seen these teams. (Seeds used so far: 0, 1, 7, 100.)
* **A fixed panel of opponent types** (``PANEL``), each played by the
  candidate *and* by the champion on the same team pairs, so each opponent
  gives a pair-by-pair difference (``compare_runs``), not two independent
  win rates.
* **Head to head**: candidate against champion, paired.

What is reported, candidate beside champion, per opponent:
win rate (paired 95% interval), net knockouts by battle stage, sweep
prevention (swept rate, win rate against a setup sweeper), switching quality
(voluntary switch-ins that fainted before acting or lost half their HP on
entry), missed-KO frequency, moves into immunities. Opponent-prediction
accuracy is measured offline on the held-out replay split
(``psbot.replays.prediction``) and added when given.

Promotion
---------
``promotion_decision`` promotes a candidate only if all hold:

1. head to head, at least ``MIN_PAIRS`` verified pairs, and the lower end of
   the paired 95% interval above 50%;
2. against no panel opponent is it credibly worse than the champion (the
   upper end of the paired difference interval below zero);
3. it was run on the benchmark seed with the champion's simulator commit.

A candidate that fails stays a candidate; the champion stays the champion.
The frozen ``heuristic`` stays in the panel as the fixed reference point.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from psbot.config import PROJECT_ROOT
from psbot.evaluation.paired import compare_runs, summarise_pairs
from psbot.evaluation.summary import Z, difference, summarise

CHAMPION = "search_tera"  # promoted 2026-12-08: reports/benchmark-search_tera.md (was heuristic_v3_tera)
BASELINE = "heuristic"
BENCHMARK_SEED = 20261208
PANEL: dict[str, str] = {
    "heuristic": "frozen baseline engine",
    "setup_sweeper": "sets up and sweeps when it can",
    "switch_predictor": "predicts and punishes switches",
    "max_base_power": "weak: always the strongest-looking move",
}
MIN_PAIRS = 2000
RUNS_DIR = PROJECT_ROOT / "logs" / "benchmark"


def safe_name(agent: str) -> str:
    """A directory name for an agent (a PPO checkpoint is a path)."""
    return Path(agent).stem if agent.endswith(".zip") else agent


def run_dir(agent: str, opponent: str, root: Path = RUNS_DIR) -> Path:
    return root / safe_name(agent) / f"vs-{safe_name(opponent)}"


@dataclass
class Run:
    meta: dict[str, Any]
    pairs: list[dict[str, Any]]
    battles: list[dict[str, Any]]  # the agent's own per-battle metrics

    @property
    def agent(self) -> str:
        return self.meta["agent_a"]


def load_run(directory: Path) -> Run | None:
    if not (directory / "meta.json").exists():
        return None
    meta = json.loads((directory / "meta.json").read_text())

    def lines(pattern: str) -> list[dict[str, Any]]:
        return [json.loads(x) for p in sorted(directory.glob(pattern)) for x in p.read_text().splitlines() if x]

    battles = [b for b in lines("battles-*.jsonl") if b["agent"] == meta["agent_a"] and b["opponent"] == meta["agent_b"]]
    return Run(meta, lines("pairs-*.jsonl"), battles)


def mean_difference(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Difference of two ``summary.mean`` results, normal interval."""
    if a["value"] is None or b["value"] is None:
        return {"value": None, "ci": [None, None]}
    se_a = (a["ci"][1] - a["value"]) / Z
    se_b = (b["ci"][1] - b["value"]) / Z
    d, half = a["value"] - b["value"], Z * math.sqrt(se_a**2 + se_b**2)
    return {"value": d, "ci": [d - half, d + half]}


# (label, path into summary(), kind, "lower is better")
METRICS: tuple[tuple[str, tuple[str, ...], str, bool], ...] = (
    ("net KOs, turns 1-10", ("stages", "early", "net_kos"), "mean", False),
    ("net KOs, turns 11-20", ("stages", "mid", "net_kos"), "mean", False),
    ("net KOs, turns 21+", ("stages", "late", "net_kos"), "mean", False),
    ("swept (3+ KOs by one foe)", ("swept",), "rate", True),
    ("win rate vs a setup sweeper", ("setup", "win_rate_when_faced"), "rate", False),
    ("switch-in fainted before acting", ("switches", "fainted_before_acting"), "rate", True),
    ("switch-in lost half HP on entry", ("switches", "lost_half_hp_on_entry"), "rate", True),
    ("sure KOs missed", ("missed_kos",), "rate", True),
    ("moves into an immunity", ("immune_moves",), "rate", True),
)


def _get(summary: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    out: Any = summary
    for key in path:
        out = out[key]
    return out


def metric_table(candidate: Sequence[dict[str, Any]], champion: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each metric for both agents and the difference (candidate - champion).
    ``better`` / ``worse`` only when the interval excludes zero."""
    if not candidate or not champion:
        return []
    sc, sh = summarise(candidate), summarise(champion)
    rows = []
    for label, path, kind, lower_better in METRICS:
        a, b = _get(sc, path), _get(sh, path)
        diff = difference(a, b) if kind == "rate" else mean_difference(a, b)
        verdict = "-"
        if diff["value"] is not None and diff["ci"][0] is not None:
            low, high = diff["ci"]
            if low > 0 or high < 0:
                verdict = "better" if (high < 0) == lower_better else "worse"
        rows.append({"metric": label, "candidate": a, "champion": b, "difference": diff, "verdict": verdict})
    return rows


@dataclass
class Decision:
    promote: bool
    reasons: list[str] = field(default_factory=list)


def promotion_decision(
    head_to_head: Run | None,
    panel: dict[str, dict[str, Any] | None],
    champion_commit: str | None,
    *,
    min_pairs: int = MIN_PAIRS,
    seed: int = BENCHMARK_SEED,
) -> Decision:
    """Apply the promotion rule. ``panel`` maps opponent -> ``compare_runs``
    result (candidate minus champion) or None if not run."""
    reasons: list[str] = []
    ok = True
    if head_to_head is None or len(head_to_head.pairs) < 2:
        return Decision(False, ["no head-to-head run against the champion"])
    s = summarise_pairs(head_to_head.pairs)
    if head_to_head.meta.get("seed") != seed:
        ok = False
        reasons.append(f"head to head ran on seed {head_to_head.meta.get('seed')}, not the benchmark seed {seed}")
    if champion_commit and head_to_head.meta.get("simulator_commit") != champion_commit:
        ok = False
        reasons.append("head to head ran on a different simulator commit from the champion's panel runs")
    if s.n_pairs < min_pairs:
        ok = False
        reasons.append(f"only {s.n_pairs} verified pairs head to head; at least {min_pairs} required")
    if s.ci[0] <= 0.5:
        ok = False
        reasons.append(f"head to head {s.win_rate:.1%}, 95% CI {s.ci[0]:.1%} to {s.ci[1]:.1%}: lower bound not above 50%")
    else:
        reasons.append(f"head to head {s.win_rate:.1%}, 95% CI {s.ci[0]:.1%} to {s.ci[1]:.1%}")
    for opponent, result in panel.items():
        if result is None:
            ok = False
            reasons.append(f"no paired comparison against {opponent}")
        elif result["ci"][1] < 0:
            ok = False
            reasons.append(f"credibly worse than the champion against {opponent} "
                           f"({result['difference']:+.1%}, {result['ci'][0]:+.1%} to {result['ci'][1]:+.1%})")  # fmt: skip
    return Decision(ok, reasons)


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.1%}"


def _cell(r: dict[str, Any], kind_rate: bool) -> str:
    if r["value"] is None:
        return "-"
    fmt = _pct if kind_rate else (lambda v: f"{v:+.2f}")
    return f"{fmt(r['value'])} ({fmt(r['ci'][0])} to {fmt(r['ci'][1])})"


def benchmark_report(
    candidate: str,
    root: Path = RUNS_DIR,
    *,
    champion: str = CHAMPION,
    panel: Sequence[str] = tuple(PANEL),
    prediction: dict[str, Any] | None = None,
    min_pairs: int = MIN_PAIRS,
) -> tuple[str, Decision]:
    """Markdown report for ``candidate`` and the promotion decision."""
    out = [f"# Benchmark: {candidate} vs champion {champion}", ""]
    out.append(f"Paired battles on held-out teams (seed {BENCHMARK_SEED}); intervals are 95%.")
    out.append("")
    comparisons: dict[str, dict[str, Any] | None] = {}
    champion_commit = None
    rows = ["| Opponent | Type | Pairs | Candidate | Champion | Difference (paired) |", "| --- | --- | --- | --- | --- | --- |"]
    details = []
    for opponent in panel:
        cand, champ = load_run(run_dir(candidate, opponent, root)), load_run(run_dir(champion, opponent, root))
        champion_commit = champion_commit or (champ.meta.get("simulator_commit") if champ else None)
        if not cand or not champ or len(cand.pairs) < 2 or len(champ.pairs) < 2:
            comparisons[opponent] = None
            rows.append(f"| {opponent} | {PANEL.get(opponent, '')} | - | not run | not run | - |")
            continue
        sc, sh = summarise_pairs(cand.pairs), summarise_pairs(champ.pairs)
        cmp_ = compare_runs(cand.pairs, champ.pairs) if candidate != champion else None
        comparisons[opponent] = cmp_
        diff = "-" if cmp_ is None else f"{cmp_['difference']:+.1%} ({cmp_['ci'][0]:+.1%} to {cmp_['ci'][1]:+.1%}), n={cmp_['n_pairs']}"
        rows.append(f"| {opponent} | {PANEL.get(opponent, '')} | {sc.n_pairs} | {sc.win_rate:.1%} ({sc.ci[0]:.1%} to {sc.ci[1]:.1%}) | "
                    f"{sh.win_rate:.1%} ({sh.ci[0]:.1%} to {sh.ci[1]:.1%}) | {diff} |")  # fmt: skip
        table = metric_table(cand.battles, champ.battles)
        if table:
            details.append(f"### Against {opponent}\n")
            details.append("| Metric | Candidate | Champion | Difference | |")
            details.append("| --- | --- | --- | --- | --- |")
            for r in table:
                is_rate = not r["metric"].startswith("net KOs")
                details.append(f"| {r['metric']} | {_cell(r['candidate'], is_rate)} | {_cell(r['champion'], is_rate)} | "
                               f"{_cell(r['difference'], is_rate)} | {r['verdict']} |")  # fmt: skip
            details.append("")
    out += ["## Win rate by opponent type", "", *rows, ""]

    h2h = load_run(run_dir(candidate, champion, root)) if candidate != champion else None
    out.append("## Head to head")
    out.append("")
    if h2h and len(h2h.pairs) >= 2:
        s = summarise_pairs(h2h.pairs)
        out.append(f"{candidate} vs {champion}: {s.win_rate:.1%} over {s.n_pairs} pairs "
                   f"(95% CI {s.ci[0]:.1%} to {s.ci[1]:.1%}; worth {s.effective_battles:,.0f} independent battles).")  # fmt: skip
    else:
        out.append("not run")
    out.append("")
    if details:
        out += ["## By battle stage, sweeps, switching and missed KOs", "",
                "Candidate and champion against the same opponent on the same teams. Rates are per battle "
                "(swept), per battle facing a setup sweeper, per voluntary switch, per sure-KO chance and per "
                "move. `better`/`worse` only when the interval excludes zero (independent-sample intervals, "
                "so conservative).", "", *details]  # fmt: skip
    if prediction:
        out += ["## Opponent-prediction accuracy (held-out replays)", "", prediction_markdown(prediction), ""]
    decision = (
        promotion_decision(h2h, comparisons, champion_commit, min_pairs=min_pairs)
        if candidate != champion
        else Decision(False, ["this is the champion"])
    )
    out += ["## Promotion", "", f"**{'PROMOTE' if decision.promote else 'Do not promote'}.**", ""]
    out += [f"- {r}" for r in decision.reasons]
    out.append("")
    return "\n".join(out), decision


def prediction_markdown(result: dict[str, Any]) -> str:
    lines = ["| Predictor | Rows | Move vs switch | Exact move (when a move) | Switch recall |", "| --- | --- | --- | --- | --- |"]
    for name, r in result["predictors"].items():
        lines.append(f"| {name} | {r['rows']} | {_cell(r['kind_accuracy'], True)} | "
                     f"{_cell(r['move_accuracy'], True)} | {_cell(r['switch_recall'], True)} |")  # fmt: skip
    return "\n".join(lines)
