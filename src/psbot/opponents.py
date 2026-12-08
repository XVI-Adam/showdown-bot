"""Registry of opponents, shared by training and evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from poke_env.player import MaxBasePowerPlayer, Player, RandomPlayer, SimpleHeuristicsPlayer

from psbot.players.heuristic import HeuristicPlayer, HeuristicV2Player, HeuristicV3Player, HeuristicV3TeraPlayer
from psbot.players.ppo import PPOPlayer
from psbot.players.search import (
    LocalRateValueSearchPlayer,
    NashSearchPlayer,
    SafeTeraSearchPlayer,
    SearchPlayer,
    TeraSearchPlayer,
    ValueSearchPlayer,
)
from psbot.players.scenario import SetupSweeperPlayer, SwitchPredictorPlayer

SCRIPTED_OPPONENTS: dict[str, type[Player]] = {
    "random": RandomPlayer,
    "max_base_power": MaxBasePowerPlayer,
    "simple_heuristics": SimpleHeuristicsPlayer,
    "heuristic": HeuristicPlayer,
    "heuristic_v2": HeuristicV2Player,
    "heuristic_v3": HeuristicV3Player,
    # v3 with Tera used only when it changes the turn's outcome.
    "heuristic_v3_tera": HeuristicV3TeraPlayer,
    # Phase C: v3 deciding by a one-turn payoff matrix (best response to an
    # attack), and the same matrix solved as a game and sampled.
    "search": SearchPlayer,
    "search_nash": NashSearchPlayer,
    # search with the decisive Tera rule inside the matrix; and with switch-ins
    # priced against opponents who anticipate the switch.
    "search_tera": TeraSearchPlayer,
    "search_tera_safe": SafeTeraSearchPlayer,
    # Phase D: the search with a learned value network at its leaves.
    "search_value": ValueSearchPlayer,
    # ...with setup/status/hazard terms priced at the network's local value of damage.
    "search_value_local": LocalRateValueSearchPlayer,
    # Phase A sparring partners: the baseline with a human-like habit added.
    "setup_sweeper": SetupSweeperPlayer,
    "switch_predictor": SwitchPredictorPlayer,
}


def make_opponent(kind: str, **player_kwargs: Any) -> Player:
    """Create an opponent by name, or a PPO agent from a checkpoint path.

    ``kind`` is a key of ``SCRIPTED_OPPONENTS`` or a path to a ``.zip``
    checkpoint, which lets a new agent play against previously trained ones.
    """
    if kind in SCRIPTED_OPPONENTS:
        return SCRIPTED_OPPONENTS[kind](**player_kwargs)
    path = Path(kind)
    if path.suffix == ".zip" and path.is_file():
        return PPOPlayer.from_checkpoint(path, **player_kwargs)
    raise ValueError(
        f"unknown opponent {kind!r}: expected one of {sorted(SCRIPTED_OPPONENTS)} "
        "or a path to a .zip checkpoint"
    )
