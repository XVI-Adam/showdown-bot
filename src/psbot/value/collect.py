"""Record positions and how the battle ended, for training the value network.

``attach_states`` wraps a player's ``choose_move`` the way the evaluation
probe does: after the player has chosen, so its decision is never affected.
At every decision it stores

* ``position``: the value network's input (``psbot.value.features``);
* ``hybrid``: the 165-feature hybrid observation, for the ablation that asks
  whether the network loses anything by not seeing it;
* ``engine_best`` and ``search_value``: what the Phase B engine and the
  Phase C search think the best action is worth, the baselines the network's
  calibration is compared against;

and, when the battle ends, labels every row with whether that player won.
Ties are dropped. One player's rows come from its own battle object, so each
battle gives two sets of positions, one from each side.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from poke_env.battle import AbstractBattle
from poke_env.player import Player

from psbot.heuristics.context import BattleContext, v3_weights
from psbot.heuristics.engine import HeuristicEngine
from psbot.rl.hybrid import HYBRID_OBSERVATION_SIZE, embed_battle_hybrid
from psbot.search.payoff import TurnModel
from psbot.value.features import N_FEATURES, PositionEncoder

logger = logging.getLogger(__name__)

_ENGINE = HeuristicEngine(v3_weights())


def snapshot(battle: AbstractBattle) -> dict[str, Any]:
    ctx = BattleContext(battle, _ENGINE.weights)
    model = TurnModel(ctx)
    position = PositionEncoder(model).now()
    evaluations = _ENGINE.evaluate(battle, ctx)
    engine_best = evaluations[0].total if evaluations else np.nan
    search_value = np.nan
    if len(evaluations) >= 2 and not ctx.free_switch and ctx.me is not None and ctx.opp is not None:
        search_value = float(model.game(evaluations).payoff[:, 0].max())
    return {
        "position": position,
        "hybrid": embed_battle_hybrid(battle),
        "engine_best": engine_best,
        "search_value": search_value,
        "turn": battle.turn,
    }


class StateSink:
    """Collects finished battles' positions; ``save`` writes them as one .npz."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.n_failed = 0  # snapshots that raised (counted, so they cannot go unnoticed)

    def add(self, battle_id: str, agent: str, rows: list[dict[str, Any]], won: bool) -> None:
        for row in rows:
            self.rows.append({**row, "battle_id": battle_id, "agent": agent, "won": won})

    def save(self, path: Path) -> int:
        if not self.rows:
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        r = self.rows
        np.savez_compressed(
            path,
            position=np.stack([x["position"] for x in r]).astype(np.float32),
            hybrid=np.stack([x["hybrid"] for x in r]).astype(np.float32),
            engine_best=np.array([x["engine_best"] for x in r], dtype=np.float32),
            search_value=np.array([x["search_value"] for x in r], dtype=np.float32),
            turn=np.array([x["turn"] for x in r], dtype=np.int16),
            won=np.array([x["won"] for x in r], dtype=np.int8),
            battle_id=np.array([x["battle_id"] for x in r]),
            agent=np.array([x["agent"] for x in r]),
        )
        return len(r)


def attach_states(player: Player, sink: StateSink, agent: str) -> Player:
    choose, finished = player.choose_move, player._battle_finished_callback
    buffers: dict[str, list[dict[str, Any]]] = {}

    def recording_choose(battle: AbstractBattle):
        order = choose(battle)
        try:
            row = snapshot(battle)
            assert row["position"].shape == (N_FEATURES,) and row["hybrid"].shape == (HYBRID_OBSERVATION_SIZE,)
            buffers.setdefault(battle.battle_tag, []).append(row)
        except Exception:  # recording must never cost a decision
            sink.n_failed += 1
            logger.debug("state snapshot failed", exc_info=True)
        return order

    def recording_finished(battle: AbstractBattle) -> None:
        finished(battle)
        rows = buffers.pop(battle.battle_tag, [])
        if battle.won is not None:
            sink.add(battle.battle_tag, agent, rows, bool(battle.won))

    player.choose_move = recording_choose  # type: ignore[method-assign]
    player._battle_finished_callback = recording_finished  # type: ignore[method-assign]
    return player
