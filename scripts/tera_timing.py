"""When does each agent Terastallize? 200 battles (100 pairs, seed 9) of heuristic_v3_tera vs heuristic_v3.

Needs the local server (scripts/start_server.sh). Usage: uv run python scripts/tera_timing.py
"""
import asyncio, collections, sys
sys.path.insert(0, "scripts")
from evaluate_paired import generate_team_pairs, team_orders, PAIRED_FORMAT, SequenceTeambuilder, run_battles
from poke_env import AccountConfiguration
from psbot.config import local_server_configuration
from psbot.opponents import make_opponent

log = collections.defaultdict(list)
def wrap(p, name):
    orig = p.choose_move
    def choose(battle):
        order = orig(battle)
        if getattr(order, "terastallize", False):
            log[name].append((battle.battle_tag, battle.turn))
        return order
    p.choose_move = choose
    return p

async def main():
    pairs = generate_team_pairs(100, 9, start=0)
    ta, tb = team_orders(pairs)
    ps = {}
    for side, name, teams in (("a", "heuristic_v3_tera", ta), ("b", "heuristic_v3", tb)):
        ps[side] = wrap(make_opponent(name, account_configuration=AccountConfiguration.generate(f"t{side}", rand=True),
            battle_format=PAIRED_FORMAT, server_configuration=local_server_configuration(), max_concurrent_battles=8,
            team=SequenceTeambuilder(teams)), name)
    await run_battles(ps["a"], ps["b"], n_battles=len(ta), timeout_per_battle=300)
    for name, rows in log.items():
        turns = [t for _, t in rows]
        n = len(ps["a"].battles)
        print(name, f"Tera in {len(set(b for b,_ in rows))}/{n} battles; turn 1: {sum(t==1 for t in turns)}; turns 1-3: {sum(t<=3 for t in turns)}; median turn {sorted(turns)[len(turns)//2]}")
asyncio.run(main())
