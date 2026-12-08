"""Phase 4 reports: ranked failure categories, and a report per lost battle.

``collect`` runs the detectors over every analysed side a selector accepts.
``category_table`` ranks categories (``failures.rank``). ``loss_report``
writes one Markdown page per lost battle: the result, the knockouts, then
every failure on that side ranked by impact x confidence, with the numbers
behind each and the alternatives the estimators preferred.

Privacy: a public replay's id leads to its players' names, so loss pages
for human replays belong in git-ignored ``data/``; only aggregates (and our
own bot's battles) go to ``reports/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from psbot.replays.analyze import AnalysisStore, base_label
from psbot.replays.failures import DEFAULT_SCALE, Failure, detect_side, failure_dict, rank
from psbot.replays.parse import ParsedStore
from psbot.replays.perspective import SIDES
from psbot.replays.store import ReplayStore

# (record, side, index row) -> include this side?
Selector = Callable[[dict[str, Any], str, dict[str, Any]], bool]


def everyone(record: dict[str, Any], side: str, row: dict[str, Any]) -> bool:
    return True


def player_prefix(prefix: str) -> Selector:
    """Sides whose (stored) player name starts with ``prefix``: our agents'
    accounts in local battles are named after the agent."""

    def select(record: dict[str, Any], side: str, row: dict[str, Any]) -> bool:
        name = (row.get("players") or [None, None])[SIDES.index(side)] or ""
        return name.startswith(prefix)

    return select


@dataclass
class SideResult:
    battle: str
    side: str
    won: bool | None
    decisions: int
    failures: list[Failure]
    record: dict[str, Any] = field(repr=False)
    analyses: list[dict[str, Any]] = field(repr=False)


def collect(store: ReplayStore, select: Selector = everyone, scale: float = DEFAULT_SCALE) -> list[SideResult]:
    parsed, analyses = ParsedStore(store), AnalysisStore(store)
    out = []
    for row in store.rows():
        if not row.get("valid") or not parsed.path(row["id"]).exists() or not analyses.path(row["id"]).exists():
            continue
        record, analysis = parsed.load(row["id"]), analyses.load(row["id"])
        for side in SIDES:
            if not select(record, side, row):
                continue
            data, items = record["sides"][side], analysis["sides"][side]
            failures = detect_side(row["id"], side, data, items, scale)
            n = sum(1 for a in items if not a.get("trivial"))
            out.append(SideResult(row["id"], side, data["won"], n, failures, record, items))
    return out


def category_table(results: list[SideResult]) -> list[dict[str, Any]]:
    failures = [f for r in results for f in r.failures]
    return rank(failures, sum(r.decisions for r in results), len(results))


def split_table(results: list[SideResult]) -> dict[str, list[dict[str, Any]]]:
    """The ranking separately for won and lost sides: a failure that is as
    common in wins as in losses is a habit of the models, not a cause."""
    return {
        "lost": category_table([r for r in results if r.won is False]),
        "won": category_table([r for r in results if r.won is True]),
    }


def _fmt_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Category | Count | Per 100 decisions | Per battle | Mean impact (win prob.) | Mean confidence | Priority |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        kinds = ", ".join(f"{k} {v}" for k, v in r["kinds"].items())
        name = r["category"] + (f" ({kinds})" if kinds else "")
        lines.append(
            f"| {name} | {r['count']} | {r['per_100_decisions']:.2f} | {r['per_battle']:.3f} | "
            f"{r['mean_impact']:.3f} | {r['mean_confidence']:.2f} | {r['priority']:.3f} |"
        )
    return "\n".join(lines)


def loss_report(result: SideResult, title: str | None = None) -> str:
    """One lost battle, from the losing side's point of view."""
    record, side = result.record, result.side
    data = record["sides"][side]
    other = SIDES[1 - SIDES.index(side)]
    events = data["events"]
    our_faints = sum(1 for e in events if len(e) > 1 and e[0] == "faint" and e[1].startswith(side))
    their_faints = sum(1 for e in events if len(e) > 1 and e[0] == "faint" and e[1].startswith(other))
    lines = [
        f"# {title or 'Loss report'}: {result.battle} ({side})",
        "",
        f"- Result: **{'won' if result.won else 'lost' if result.won is False else 'tie'}** "
        f"in {record.get('turns')} turns ({record.get('end')}); KOs dealt {their_faints}, suffered {our_faints}",
        f"- Decisions analysed: {result.decisions}; failures found: {len(result.failures)}",
        "- Impact is estimated win probability lost; confidence falls with estimator disagreement and with what "
        "the player could not know. Estimates come from our engine, search and value network, so they share their "
        "blind spots (unseen moves, multi-turn plans).",
        "",
    ]
    if not result.failures:
        lines.append("No failure detected: by our models this loss was not decided by a visible mistake.")
        return "\n".join(lines) + "\n"
    ranked = sorted(result.failures, key=lambda f: -(f.impact * f.confidence))
    lines += ["| # | Turn | Category | What happened | Impact | Confidence |", "| --- | --- | --- | --- | --- | --- |"]
    for i, f in enumerate(ranked, 1):
        lines.append(
            f"| {i} | {f.turn} | {f.category}{f' ({f.kind})' if f.kind else ''} | {f.detail} | "
            f"{f.impact:.3f} | {f.confidence:.2f} |"
        )
    lines += ["", "## Details", ""]
    for i, f in enumerate(ranked[:8], 1):
        lines.append(f"### {i}. Turn {f.turn}: {f.category}")
        for k in ([f.decision] if f.decision is not None else f.evidence[:3]):
            d, a = data["decisions"][k], result.analyses[k]
            me, opp = d["active"], d["opponent_active"]
            lines.append(
                f"- Turn {d['turn']}: {me['species'] if me else '-'} ({me['hp']:.0%}) vs "
                f"{opp['species'] if opp else '-'} ({opp['hp']:.0%}); chose **{d['selected']['action']}**"
            )
            engine = (a.get("engine") or {}).get("actions", [])[:3]
            if engine:
                lines.append("  - Engine top 3: " + ", ".join(f"{x['action']} {x['total']:+.2f}" for x in engine))
            for name, e in (a.get("estimators") or {}).items():
                lines.append(f"  - {name}: best {e['best']}, regret {e['regret']:.2f}, rank {e['rank']} ({e['verdict']})")
            if a.get("threat"):
                t = a["threat"]
                lines.append(
                    f"  - Their threat: {t['move']} ({'revealed' if t['revealed'] else 'likely'}), "
                    f"{t['expected']:.0%} expected, {t['ko']:.0%} to KO"
                )
            label = (d.get("labels") or {}).get("opponent_choice")
            if label:
                lines.append(f"  - They actually chose: {label['action']} (known only afterwards)")
        lines.append("")
    return "\n".join(lines) + "\n"


def _validity_table(effects: dict[str, dict[str, Any]]) -> str:
    lines = [
        "| Category | Decisions | Win-rate effect at equal footing | 95% interval | Validated |",
        "| --- | --- | --- | --- | --- |",
    ]
    for category, e in sorted(effects.items(), key=lambda kv: (kv[1]["win_rate_effect"] or 0)):
        interval = f"{e['interval_95'][0]:+.3f} to {e['interval_95'][1]:+.3f}" if e["interval_95"] else "-"
        effect = f"{e['win_rate_effect']:+.3f}" if e["win_rate_effect"] is not None else "-"
        lines.append(f"| {category} | {e['decisions']} | {effect} | {interval} | {'yes' if e['validated'] else 'no'} |")
    return "\n".join(lines)


def summary_markdown(title: str, results: list[SideResult], note: str = "") -> str:
    from psbot.replays.calibration import category_outcome_effects

    n_dec = sum(r.decisions for r in results)
    lost = [r for r in results if r.won is False]
    tables = split_table(results)
    effects = category_outcome_effects(results)
    parts = [
        f"# {title}",
        "",
        f"{len(results)} sides ({len(lost)} lost), {n_dec} analysed decisions.",
        "",
        note,
        "",
        "## All sides, ranked by priority (count x mean impact x mean confidence)",
        "",
        _fmt_table(category_table(results)),
        "",
        "## Do these failures cost wins?",
        "",
        "Win rate after decisions with the failure minus after decisions with none, among decisions that "
        "started from the same value-network win probability (ten bins); 95% bootstrap interval over battles. "
        "Validated means the whole interval is below zero. A category that is not validated may still matter; "
        "these battles just cannot show it.",
        "",
        _validity_table(effects),
        "",
        "## Losing sides",
        "",
        _fmt_table(tables["lost"]),
        "",
        "## Winning sides",
        "",
        _fmt_table(tables["won"]),
        "",
    ]
    return "\n".join(parts)


def failures_json(results: list[SideResult]) -> list[dict[str, Any]]:
    return [failure_dict(f) for r in results for f in r.failures]


__all__ = [
    "SideResult", "base_label", "category_table", "collect", "everyone", "failures_json", "loss_report",
    "player_prefix", "split_table", "summary_markdown",
]  # fmt: skip
