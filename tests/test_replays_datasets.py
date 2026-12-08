"""Phase 5 datasets: label encoding against what the decider knew, splits by
replay, immutable versions, and a build over synthetic battles end to end."""

from __future__ import annotations

import json

import numpy as np
from replay_fixtures import needs_sim, synthetic_battles

from psbot.replays.datasets import SPLITS, Source, build_dataset, load_opponent, next_version, opponent_label, split_of
from psbot.replays.parse import parse_store
from psbot.replays.resim import ResimCache
from psbot.replays.store import ReplayStore
from psbot.training.dataset import DecisionDataset


def decision(action: str | None, revealed: list[str], seen: list[str]) -> dict:
    return {
        "labels": {"opponent_choice": None if action is None else {"action": action, "choice": "?"}},
        "opponent_active": {"species": seen[0], "revealed_moves": revealed},
        "opponent_bench": [{"species": s} for s in seen[1:]],
    }


def test_opponent_label_uses_only_what_was_revealed_before() -> None:
    known = opponent_label(decision("move earthquake", ["swordsdance", "earthquake"], ["garchomp"]))
    assert (known["kind"], known["move_slot"], known["tera"], known["switch_seen"]) == (0, 1, False, -1)
    new = opponent_label(decision("move stoneedge +tera", ["earthquake"], ["garchomp"]))
    assert (new["move_slot"], new["tera"]) == (-1, True)
    back = opponent_label(decision("switch toxapex", [], ["garchomp", "toxapex"]))
    fresh = opponent_label(decision("switch dragonite", [], ["garchomp", "toxapex"]))
    assert (back["kind"], back["switch_seen"], fresh["switch_seen"]) == (1, 1, 0)
    assert opponent_label(decision(None, [], ["garchomp"])) is None
    assert opponent_label(decision("default", [], ["garchomp"])) is None


def test_split_depends_only_on_id_and_salt() -> None:
    ids = [f"gen9randombattle-{i}" for i in range(2000)]
    a = [split_of(i, "s", 0.1, 0.1) for i in ids]
    assert a == [split_of(i, "s", 0.1, 0.1) for i in ids]
    share = {s: a.count(s) / len(a) for s in SPLITS}
    assert 0.07 < share["test"] < 0.13 and 0.07 < share["validation"] < 0.13
    assert a != [split_of(i, "t", 0.1, 0.1) for i in ids]


def test_next_version(tmp_path) -> None:
    assert next_version(tmp_path, "x") == 1
    (tmp_path / "x-v1").mkdir()
    (tmp_path / "x-v3").mkdir()
    (tmp_path / "xy-v9").mkdir()
    assert next_version(tmp_path, "x") == 4


@needs_sim
def test_build_over_synthetic_battles(tmp_path) -> None:
    store = ReplayStore(tmp_path / "replays")
    cache = ResimCache(store)
    for replay, _, resim in synthetic_battles(4, 11):
        assert store.add(replay, "test") == "added"
        cache.save({**resim, "schema": "psbot.resim/1", "id": replay["id"]})
    report = parse_store(store, None)
    assert report.parsed == 4 and report.errors == 0

    out = tmp_path / "datasets"
    target = build_dataset([Source("synthetic", store)], "t", out=out, validation=0.25, test=0.25)
    assert target.name == "t-v1"
    manifest = json.loads((target / "manifest.json").read_text())
    ids = [i for s in SPLITS for i in manifest["replay_ids"][s]]
    assert sorted(ids) == sorted(r["id"] for r, _, _ in synthetic_battles(4, 11))

    total = 0
    for split in SPLITS:
        ds = DecisionDataset.load(target / f"decisions-{split}.npz")
        total += len(ds)
        assert {b.rsplit(":", 1)[0] for b in ds.battle_ids} <= set(manifest["replay_ids"][split])
        if len(ds):
            assert ds.mask[np.arange(len(ds)), ds.action].all()  # every action legal
            # each side's outcome is that side's result: the two sides of a replay disagree
            outcomes = {b: ds.outcome[ds.battle == k][0] for k, b in enumerate(ds.battle_ids)}
            for b, o in outcomes.items():
                other = b[:-2] + ("p2" if b.endswith("p1") else "p1")
                assert outcomes[other] == -o
        arrays, labels = load_opponent(target / f"opponent-{split}.npz")
        assert len(labels) == len(arrays["kind"])
        assert all((k == 0) == lbl["action"].startswith("move") for k, lbl in zip(arrays["kind"], labels))
        quality = [json.loads(line) for line in (target / f"quality-{split}.jsonl").read_text().splitlines()]
        assert len(quality) == len(ds) and all(q["validated"] is False for q in quality)
        assert manifest["files"][f"decisions-{split}.npz"]
    assert total == report.decisions
    assert manifest["leakage"]["test"]["shared_replays"] == 0

    again = build_dataset([Source("synthetic", store)], "t", out=out, validation=0.25, test=0.25)
    assert again.name == "t-v2" and (target / "manifest.json").exists()
    m2 = json.loads((again / "manifest.json").read_text())
    assert m2["replay_ids"] == manifest["replay_ids"]
    assert {k: v for k, v in m2["files"].items() if k.endswith(".npz")} == {
        k: v for k, v in manifest["files"].items() if k.endswith(".npz")
    }  # same inputs, byte-identical arrays
