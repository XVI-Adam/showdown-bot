"""Parse stored replays into per-player records, resumably.

``parse_store`` writes one gzipped record per verified replay to
``data/replays/parsed/<NN>/<id>.json.gz`` (layout: ``psbot.replays.perspective``)
and skips replays already parsed with the current parser version. Player
names are replaced by the same HMAC pseudonyms the human-battle dataset uses
(``psbot.battle_adapters.public.Pseudonymizer``), so the parsed data names
nobody.

Replays that could not be re-run and verified are not parsed here; they are
counted by reason. (A public-log-only parser for them is deliberately not
built yet: on the pilot every valid replay had a complete inputlog, so it
would serve almost nothing while being the one place leakage could creep in.)
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from psbot.replays.perspective import build_record, validate_record
from psbot.replays.resim import ResimCache
from psbot.replays.store import ReplayStore, _atomic_write

PARSER_VERSION = 1


@dataclass
class ParseReport:
    parsed: int = 0
    already: int = 0
    not_resimulated: int = 0
    unverified: dict[str, int] = field(default_factory=dict)
    errors: int = 0
    warnings: int = 0
    decisions: int = 0


class ParsedStore:
    def __init__(self, store: ReplayStore) -> None:
        self.store = store
        self.dir = store.root / "parsed"

    def path(self, replay_id: str) -> Path:
        raw = self.store.raw_path(replay_id)
        return self.dir / raw.parent.name / raw.name

    def has(self, replay_id: str) -> bool:
        path = self.path(replay_id)
        if not path.exists():
            return False
        return self.load(replay_id).get("parser_version") == PARSER_VERSION

    def load(self, replay_id: str) -> dict[str, Any]:
        with gzip.open(self.path(replay_id), "rb") as fh:
            return json.loads(fh.read().decode("utf-8"))

    def save(self, record: dict[str, Any]) -> None:
        body = json.dumps(record, ensure_ascii=False).encode("utf-8")
        _atomic_write(self.path(record["replay_id"]), gzip.compress(body, mtime=0))

    def records(self) -> Iterator[dict[str, Any]]:
        for path in sorted(self.dir.glob("*/*.json.gz")):
            with gzip.open(path, "rb") as fh:
                yield json.loads(fh.read().decode("utf-8"))


def parse_store(
    store: ReplayStore, pseudonymize: Callable[[str], str] | None, *, force: bool = False
) -> ParseReport:
    cache, parsed, report = ResimCache(store), ParsedStore(store), ParseReport()
    for row in store.rows():
        if not row.get("valid"):
            continue
        if not cache.has(row["id"]):
            report.not_resimulated += 1
            continue
        if not force and parsed.has(row["id"]):
            report.already += 1
            continue
        resim = cache.load(row["id"])
        if not resim.get("verified"):
            reason = resim.get("reason", "?")
            report.unverified[reason] = report.unverified.get(reason, 0) + 1
            continue
        record = build_record(store.load(row["id"]), row, resim, pseudonymize)
        issues = validate_record(record)
        record["parser_version"] = PARSER_VERSION
        record["validation"] = {
            "errors": [str(i) for i in issues if i.level == "error"],
            "warnings": [str(i) for i in issues if i.level == "warning"],
        }
        report.errors += len(record["validation"]["errors"])
        report.warnings += len(record["validation"]["warnings"])
        report.decisions += sum(len(s["decisions"]) for s in record["sides"].values())
        parsed.save(record)
        report.parsed += 1
    return report
