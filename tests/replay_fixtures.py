"""Synthetic replays for the replay-pipeline tests.

``scripts/showdown/random_inputlog.js`` plays seeded Gen 9 Random Battles on
the pinned simulator with random legal choices between two made-up players
and prints each as a stored replay would be. They are re-run and verified
here exactly as collected replays are. Needs Node and the built simulator,
not the server.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from functools import lru_cache
from typing import Any

import pytest

from psbot.config import PROJECT_ROOT
from psbot.replays.resim import run_resim, verify
from psbot.replays.validate import check_replay

SIM = PROJECT_ROOT / "vendor" / "pokemon-showdown"
GENERATOR = PROJECT_ROOT / "scripts" / "showdown" / "random_inputlog.js"
needs_sim = pytest.mark.skipif(
    shutil.which("node") is None or not (SIM / "dist" / "sim" / "index.js").exists(),
    reason="needs node and the built simulator (scripts/setup_showdown.sh)",
)


@lru_cache(maxsize=8)
def synthetic_battles(n: int = 4, seed: int = 11) -> tuple[tuple[dict[str, Any], dict[str, Any], dict[str, Any]], ...]:
    """(replay, index metadata, verified re-run) per battle."""
    out = subprocess.run(["node", str(GENERATOR), str(SIM), str(n), str(seed)], capture_output=True, text=True, check=True)
    replays = [json.loads(line) for line in out.stdout.splitlines()]
    triples = []
    for replay, result in zip(replays, run_resim(SIM, replays)):
        assert verify(result, replay) is None
        triples.append((replay, check_replay(replay).meta, {**result, "verified": True, "sim_version": "local"}))
    return tuple(triples)
