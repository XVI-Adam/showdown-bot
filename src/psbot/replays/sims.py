"""Simulator builds for re-running replays at the version that played them.

A replay's inputlog starts with ``>version <commit>``: the server's simulator
when the battle was played. Random teams are generated from the players'
seeds by that version's set data, so a different version usually deals
different teams and the re-run diverges (measured on 248 ladder replays: 52%
reproduce on our pinned build, 100% of same-version replays on the matching
build). So each replay is re-run on its own version.

Builds live in ``vendor/sims/<commit>/``: a detached git worktree of the
vendored simulator repository (fetched shallowly from GitHub), with
``node_modules`` linked to the pinned checkout's and compiled by the
simulator's own ``node build``. A build is about 100 MB, so the driver deletes
each one after its replays are re-run unless asked to keep it. Our pinned
checkout (``vendor/pokemon-showdown``) serves its own commit directly.

Old commits whose dependencies differ from the pinned checkout's may fail to
build; that is recorded per version and those replays fall back to the
public-log parser.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

from psbot.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

PINNED_DIR: Path = PROJECT_ROOT / "vendor" / "pokemon-showdown"
SIMS_DIR: Path = PROJECT_ROOT / "vendor" / "sims"
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


class BuildError(RuntimeError):
    pass


def _git(*args: str, cwd: Path = PINNED_DIR, timeout: float = 300) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise BuildError(f"git {' '.join(args)}: {done.stderr.strip()[:300]}")
    return done.stdout.strip()


def pinned_commit() -> str | None:
    try:
        return _git("rev-parse", "HEAD")
    except (BuildError, OSError):
        return None


def build_dir(commit: str) -> Path:
    if not _COMMIT.match(commit):
        raise ValueError(f"not a full commit hash: {commit!r}")
    if commit == pinned_commit():
        return PINNED_DIR
    return SIMS_DIR / commit


def is_built(commit: str) -> bool:
    return (build_dir(commit) / "dist" / "sim" / "index.js").exists()


def ensure_build(commit: str) -> Path:
    """Return a directory whose ``dist/sim`` is this commit's simulator."""
    path = build_dir(commit)
    if is_built(commit):
        return path
    if path == PINNED_DIR:
        raise BuildError("the pinned simulator is not built: run scripts/setup_showdown.sh")
    if not (PINNED_DIR / "node_modules").is_dir():
        raise BuildError("vendor/pokemon-showdown has no node_modules: run scripts/setup_showdown.sh")
    if path.exists():
        remove_build(commit)  # a half-made build from an interrupted run
    SIMS_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("building simulator %s", commit[:10])
    _git("fetch", "--quiet", "--depth", "1", "origin", commit)
    _git("worktree", "add", "--quiet", "--detach", str(path), "FETCH_HEAD")
    (path / "node_modules").symlink_to(PINNED_DIR / "node_modules")
    done = subprocess.run(["node", "build"], cwd=path, capture_output=True, text=True, timeout=600)
    if done.returncode != 0 or not is_built(commit):
        message = (done.stderr or done.stdout).strip()[-300:]
        remove_build(commit)
        raise BuildError(f"node build failed for {commit[:10]}: {message}")
    return path


def remove_build(commit: str) -> None:
    path = build_dir(commit)
    if path == PINNED_DIR or not path.exists():
        return
    try:
        _git("worktree", "remove", "--force", str(path))
    except BuildError:
        shutil.rmtree(path, ignore_errors=True)
        _git("worktree", "prune")
