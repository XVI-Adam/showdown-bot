// Play seeded Gen 9 Random Battles with random legal choices and print each
// as a replay would be stored: {id, formatid, log, inputlog}.
//
//   node scripts/showdown/random_inputlog.js <simulator dir> <n battles> [seed]
//
// For tests and validation: the battles are synthetic (no real players), the
// choices cover moves, voluntary switches, forced replacements and Tera, and
// everything is reproducible from the seed.
'use strict';

const path = require('path');
const simDir = path.resolve(process.argv[2] || '.');
const n = parseInt(process.argv[3] || '3', 10);
const base = parseInt(process.argv[4] || '1', 10);
const {Battle, PRNG} = require(path.join(simDir, 'dist', 'sim'));

const hex = (k, salt) => `sodium,${(k * 7919 + salt).toString(16).padStart(32, '0')}`;

function choose(rng, request) {
  if (request.forceSwitch) {
    const bench = request.side.pokemon
      .map((p, i) => ({p, i}))
      .filter(({p}) => !p.active && !p.condition.endsWith(' fnt'));
    return bench.length ? `switch ${bench[rng.random(bench.length)].i + 1}` : 'pass';
  }
  const active = request.active[0];
  const moves = active.moves.map((m, i) => ({m, i})).filter(({m}) => !m.disabled && (m.pp === undefined || m.pp > 0));
  const bench = request.side.pokemon
    .map((p, i) => ({p, i}))
    .filter(({p}) => !p.active && !p.condition.endsWith(' fnt'));
  const trapped = active.trapped || active.maybeTrapped;
  if (bench.length && !trapped && rng.random(5) === 0) return `switch ${bench[rng.random(bench.length)].i + 1}`;
  if (!moves.length) return 'move 1';
  const pick = moves[rng.random(moves.length)].i + 1;
  const tera = active.canTerastallize && rng.random(6) === 0 ? ' terastallize' : '';
  return `move ${pick}${tera}`;
}

for (let k = 0; k < n; k++) {
  const seed = base + k;
  const rng = new PRNG(hex(seed, 3));
  const pending = {p1: null, p2: null};
  const battle = new Battle({
    formatid: 'gen9randombattle',
    seed: hex(seed, 0),
    send: (type, data) => {
      if (type !== 'sideupdate') return;
      const text = Array.isArray(data) ? data.join('\n') : data;
      const [side, body] = [text.slice(0, 2), text.slice(3)];
      if (body.startsWith('|request|')) pending[side] = JSON.parse(body.slice(9));
    },
  });
  battle.setPlayer('p1', {name: 'Alpha Tester', seed: hex(seed, 1)});
  battle.setPlayer('p2', {name: 'Beta Tester', seed: hex(seed, 2)});
  let guard = 0;
  while (!battle.ended && guard++ < 2000) {
    battle.sendUpdates();
    let moved = false;
    for (const side of ['p1', 'p2']) {
      const request = pending[side];
      if (!request || request.wait) continue;
      pending[side] = null;
      let choice = choose(rng, request);
      if (!battle.choose(side, choice)) battle.choose(side, choice = 'default');
      moved = true;
    }
    if (!moved) break;
  }
  battle.sendUpdates();
  const log = [];
  for (let i = 0; i < battle.log.length; i++) {
    const m = /^\|split\|p[1-4]$/.exec(battle.log[i]);
    if (m) { log.push(battle.log[i + 1]); i += 2; } else log.push(battle.log[i]);
  }
  process.stdout.write(JSON.stringify({
    id: `gen9randombattle-${9000000 + seed}`, format: '[Gen 9] Random Battle', formatid: 'gen9randombattle',
    players: ['Alpha Tester', 'Beta Tester'], uploadtime: 1700000000 + seed, rating: 1500, private: 0, password: null,
    log: log.join('\n'), inputlog: '>version local\n' + battle.inputLog.join('\n'),
  }) + '\n');
}
