"""Versioned training datasets built from parsed replays.

A dataset is a directory ``<out>/<name>-v<N>/`` that is never overwritten;
building again makes ``v<N+1>``. It holds, for each split (``train``,
``validation``, ``test``):

``decisions-<split>.npz`` (+ ``.json``)
    A ``psbot.training.dataset.DecisionDataset``: one row per decision of
    *either* player, from that player's own view. ``obs`` (112 features),
    ``mask`` (26 legal actions), ``action`` (what the player did),
    ``outcome`` (+1 that player won, -1 lost), ``to_end``, ``turn``,
    ``forced``, ``battle``. Battle ids are ``<replay id>:<side>``.
    Serves two tasks:

    * behaviour cloning: ``obs, mask -> action``. The action is a
      *demonstration*, not a correct answer: winners blunder and losers play
      well. Filter or weight with ``quality-<split>.jsonl`` and the per-battle
      ratings in the ``.json`` (``battle_ratings``) if you want, knowing what
      those estimates are worth (below).
    * value estimation: ``obs -> outcome`` (or ``value_targets(gamma)``).

``opponent-<split>.npz`` (+ ``opponent-<split>.jsonl``)
    Opponent-action prediction: the decider's observation and what the
    opponent chose in the same round, which the decider could not see.
    ``kind`` (0 move, 1 switch), ``tera``, ``move_slot`` (the move's position
    among the opponent's moves *already revealed* at decision time, -1 for a
    move not yet seen or a switch), ``switch_seen`` (1 if the switch target
    was already seen, 0 if not, -1 for a move), ``battle``, ``turn``,
    ``forced``. The ``.jsonl`` carries the label as text, line for line.

``quality-<split>.jsonl``
    The analysis estimate for each decision row (``psbot.replays.analyze``),
    keyed by battle and decision index. Kept apart from the actions and
    marked ``validated: false``: on the pilot the estimates did not predict
    outcomes (see the README's R3 section).

``manifest.json``
    Everything needed to reproduce or audit the build: git commit, parser
    and analyzer versions, sources, the replay ids of every split, simulator
    versions, the split salt and fractions, counts, rows skipped and why,
    file hashes, a leakage report and player overlap between splits.

Splits are by replay, so both sides of a battle land in the same split, and
a replay's split depends only on its id and the salt.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from psbot.config import PROJECT_ROOT
from psbot.replays.analyze import ANALYZER_VERSION, AnalysisStore
from psbot.replays.calibration import player_ratings
from psbot.replays.parse import PARSER_VERSION, ParsedStore
from psbot.replays.perspective import SIDES
from psbot.replays.store import ReplayStore
from psbot.rl.observation import OBSERVATION_SIZE
from psbot.training.dataset import DecisionDataset, _Builder, _check_row, leakage_report

DATASET_SCHEMA = "psbot.replay_dataset/1"
SPLITS = ("train", "validation", "test")
DATASETS_DIR = PROJECT_ROOT / "data" / "replays" / "datasets"
_OPP_ARRAYS = ("obs", "kind", "tera", "move_slot", "switch_seen", "battle", "turn", "forced")


@dataclass(frozen=True)
class Source:
    """A replay store to draw from, and the name it carries in the manifest."""

    name: str
    store: ReplayStore


def split_of(replay_id: str, salt: str, validation: float, test: float) -> str:
    digest = hashlib.sha256(f"{salt}:{replay_id}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    return "test" if u < test else "validation" if u < test + validation else "train"


def next_version(out: Path, name: str) -> int:
    versions = [
        int(p.name.rsplit("-v", 1)[1])
        for p in out.glob(f"{name}-v*")
        if p.is_dir() and p.name.rsplit("-v", 1)[1].isdigit()
    ]
    return max(versions, default=0) + 1


def opponent_label(decision: dict[str, Any]) -> dict[str, Any] | None:
    """The opponent's same-round choice, encoded against what the decider
    knew *before* it: whether the move was already revealed and in which
    slot, whether the switch target had already been seen."""
    chosen = (decision.get("labels") or {}).get("opponent_choice")
    if not chosen:
        return None
    action = chosen.get("action") or ""
    parts = action.split()
    if len(parts) < 2 or parts[0] not in ("move", "switch"):
        return None  # "default", "pass", ...
    if parts[0] == "move":
        move = parts[1]
        revealed = (decision.get("opponent_active") or {}).get("revealed_moves") or []
        return {"action": action, "kind": 0, "tera": "+tera" in parts[2:],
                "move_slot": revealed.index(move) if move in revealed else -1, "switch_seen": -1}  # fmt: skip
    species = parts[1]
    seen = {m.get("species") for m in [decision.get("opponent_active") or {}, *(decision.get("opponent_bench") or [])]}
    return {"action": action, "kind": 1, "tera": False, "move_slot": -1, "switch_seen": int(species in seen)}


class _OpponentBuilder:
    def __init__(self) -> None:
        self.rows: dict[str, list[Any]] = {k: [] for k in _OPP_ARRAYS}
        self.labels: list[dict[str, Any]] = []
        self.battle_ids: list[str] = []

    def add(self, battle_id: str, items: list[tuple[list[float], dict[str, Any], int, bool]]) -> None:
        if not items:
            return
        index = len(self.battle_ids)
        self.battle_ids.append(battle_id)
        for obs, label, turn, forced in items:
            for key, value in (("obs", obs), ("kind", label["kind"]), ("tera", label["tera"]),
                               ("move_slot", label["move_slot"]), ("switch_seen", label["switch_seen"]),
                               ("battle", index), ("turn", turn), ("forced", forced)):  # fmt: skip
                self.rows[key].append(value)
            self.labels.append({"battle": battle_id, "turn": turn, "action": label["action"]})

    def arrays(self) -> dict[str, np.ndarray]:
        dtypes = {"obs": np.float32, "kind": np.int8, "tera": np.bool_, "move_slot": np.int8,
                  "switch_seen": np.int8, "battle": np.int32, "turn": np.int16, "forced": np.bool_}  # fmt: skip
        out = {}
        for key in _OPP_ARRAYS:
            if self.rows[key]:
                out[key] = np.asarray(self.rows[key], dtype=dtypes[key])
            else:
                out[key] = np.zeros((0, OBSERVATION_SIZE) if key == "obs" else (0,), dtype=dtypes[key])
        return out


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()  # fmt: skip
        except (OSError, subprocess.CalledProcessError):
            return ""

    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")


def build_dataset(
    sources: list[Source],
    name: str,
    *,
    out: Path = DATASETS_DIR,
    salt: str = "psbot-replays",
    validation: float = 0.1,
    test: float = 0.1,
) -> Path:
    """Build ``<out>/<name>-v<N>`` from every parsed replay in ``sources``."""
    if not 0 <= validation < 1 or not 0 <= test < 1 or validation + test >= 1:
        raise ValueError("validation and test must be fractions that leave room for train")
    builders = {s: _Builder() for s in SPLITS}
    opponents = {s: _OpponentBuilder() for s in SPLITS}
    quality: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLITS}
    ratings: dict[str, list[int | None]] = {s: [] for s in SPLITS}
    split_ids: dict[str, list[str]] = {s: [] for s in SPLITS}
    players: dict[str, set[str]] = {s: set() for s in SPLITS}
    player_rows: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    sim_versions: Counter[str] = Counter()
    per_source: dict[str, Counter[str]] = defaultdict(Counter)
    seen_ids: set[str] = set()

    for source in sources:
        parsed, analyses = ParsedStore(source.store), AnalysisStore(source.store)
        for row in source.store.rows():
            counts = per_source[source.name]
            if not row.get("valid"):
                counts["invalid"] += 1
                continue
            replay_id = row["id"]
            if replay_id in seen_ids:
                counts["duplicate"] += 1
                continue
            if not parsed.has(replay_id):
                counts["not_parsed"] += 1
                continue
            record = parsed.load(replay_id)
            if record.get("validation", {}).get("errors"):
                counts["validation_errors"] += 1
                continue
            seen_ids.add(replay_id)
            counts["used"] += 1
            split = split_of(replay_id, salt, validation, test)
            split_ids[split].append(replay_id)
            sim_versions[record.get("sim_version") or "?"] += 1
            analysis = analyses.load(replay_id) if analyses.has(replay_id) else None
            side_ratings = player_ratings(source.store.load(replay_id))
            builder = builders[split]
            for side in SIDES:
                battle_id = f"{replay_id}:{side}"
                data = record["sides"][side]
                player = (record.get("players") or {}).get(side)
                items = (analysis or {}).get("sides", {}).get(side) or []
                rows, opp_rows = [], []
                for k, decision in enumerate(data["decisions"]):
                    obs = (decision.get("observation") or {}).get("values")
                    mask, action = decision.get("action_mask"), (decision.get("selected") or {}).get("index")
                    forced = bool(decision.get("forced_switch"))
                    if _check_row(builder, obs, mask, action):
                        rows.append((obs, mask, action, decision["turn"], forced))
                        estimate = (items[k].get("estimate") if k < len(items) else None) or {}
                        quality[split].append({
                            "battle": battle_id, "row": len(rows) - 1, "turn": decision["turn"],
                            "quality": estimate.get("quality"), "confidence": estimate.get("confidence"),
                            "max_regret": estimate.get("max_regret"),
                            "engine_choice": estimate.get("selected_is_engine_choice"), "validated": False,
                        })  # fmt: skip
                    label = opponent_label(decision)
                    if label is not None and obs is not None and len(obs) == OBSERVATION_SIZE:
                        opp_rows.append((obs, label, decision["turn"], forced))
                if rows:
                    ratings[split].append(side_ratings.get(side))
                    if player:
                        players[split].add(player)
                        player_rows[split][player] += len(rows)
                builder.add_battle(battle_id, rows, data.get("won"))
                opponents[split].add(battle_id, opp_rows)

    version = next_version(out, name)
    target = out / f"{name}-v{version}"
    tmp = out / f".{name}-v{version}.tmp"
    tmp.mkdir(parents=True, exist_ok=False)

    meta = {"schema": DATASET_SCHEMA, "dataset": f"{name}-v{version}"}
    decisions: dict[str, DecisionDataset] = {}
    counts: dict[str, Any] = {}
    for split in SPLITS:
        ds = builders[split].build({**meta, "split": split, "battle_ratings": ratings[split]})
        ds.save(tmp / f"decisions-{split}.npz")
        decisions[split] = ds
        opp = opponents[split]
        np.savez_compressed(tmp / f"opponent-{split}.npz", **opp.arrays())
        _write_jsonl(tmp / f"opponent-{split}.jsonl", opp.labels)
        _write_jsonl(tmp / f"quality-{split}.jsonl", quality[split])
        kinds = Counter(lbl["action"].split()[0] for lbl in opp.labels)
        counts[split] = {
            "replays": len(split_ids[split]),
            "player_sides": ds.n_battles,
            "decisions": len(ds),
            "skipped": builders[split].skipped,
            "opponent_rows": len(opp.labels),
            "opponent_kinds": dict(kinds),
            "opponent_move_unrevealed": int(sum(1 for r in opp.rows["move_slot"] if r == -1) - kinds["switch"]),
            "outcome_balance": round(float((ds.outcome > 0).mean()), 4) if len(ds) else None,
        }

    leakage = {s: leakage_report(decisions["train"], decisions[s]) for s in ("validation", "test")}
    for s in ("validation", "test"):
        leakage[s]["shared_replays"] = len(set(split_ids["train"]) & set(split_ids[s]))
    overlap = {}
    for s in ("validation", "test"):
        shared = players["train"] & players[s]
        total = sum(player_rows[s].values())
        overlap[s] = {
            "players": len(players[s]),
            "also_in_train": len(shared),
            "row_share_by_train_players": round(sum(player_rows[s][p] for p in shared) / total, 4) if total else 0.0,
        }

    files = {p.name: _sha256(p) for p in sorted(tmp.iterdir())}
    manifest = {
        **meta,
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git": _git_state(),
        "parser_version": PARSER_VERSION,
        "analyzer_version": ANALYZER_VERSION,
        "observation_size": OBSERVATION_SIZE,
        "split": {"by": "replay id", "salt": salt, "validation": validation, "test": test},
        "sources": [{"name": s.name, "root": str(s.store.root), **per_source[s.name]} for s in sources],
        "replay_ids": split_ids,
        "sim_versions": dict(sim_versions.most_common()),
        "counts": counts,
        "leakage": leakage,
        "player_overlap": overlap,
        "files": files,
        "notes": [
            "action is what the player did, not a correct answer; outcome is the player's result",
            "quality estimates are unvalidated; do not use them as labels without new evidence",
            "opponent labels are the opponent's same-round choice, unseen by the decider",
        ],
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
    tmp.rename(target)
    return target


def load_opponent(path: Path) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    arrays = dict(np.load(path))
    labels = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines() if line]
    return arrays, labels
