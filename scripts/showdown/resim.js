// Re-run replays through the simulator from their inputlogs.
//
//   node scripts/showdown/resim.js <simulator dir>   < jobs.jsonl   > results.jsonl
//
// Each input line: {"id": "...", "inputlog": "..."}.
// Each output line:
//   id, ok, error
//   log         the full battle log, with |split|pN markers (secrets included)
//   requests    every request the server sent, in order:
//               {side, log_index, request}  (log_index = log lines produced before it)
//   choices     every choice from the inputlog, in order:
//               {side, choice, accepted, log_index, request_seq}
//               request_seq = index into `requests` of the side's latest request
//   teams       {p1, p2}: packed teams as generated (ground truth, never an observation)
//
// Only the simulator is used; nothing here reaches the network.
'use strict';

const path = require('path');
const readline = require('readline');

const simDir = path.resolve(process.argv[2] || '.');
const {Battle, Teams} = require(path.join(simDir, 'dist', 'sim'));

function splitFirst(text, sep) {
  const i = text.indexOf(sep);
  return i < 0 ? [text, ''] : [text.slice(0, i), text.slice(i + sep.length)];
}

function resim(job) {
  const out = {id: job.id, ok: false, error: null, log: [], requests: [], choices: [], teams: {}};
  let battle = null;
  const latest = {p1: -1, p2: -1};
  const send = (type, data) => {
    if (type !== 'sideupdate') return;
    const text = Array.isArray(data) ? data.join('\n') : data;
    const [side, body] = splitFirst(text, '\n');
    if (!body.startsWith('|request|')) return;
    const request = JSON.parse(body.slice('|request|'.length));
    latest[side] = out.requests.length;
    out.requests.push({side, log_index: battle ? battle.log.length : 0, request});
  };
  try {
    for (const line of job.inputlog.split('\n')) {
      if (!line.startsWith('>')) continue;
      const [command, rest] = splitFirst(line.slice(1), ' ');
      if (command === 'version' || command === 'version-origin' || command === 'chat') continue;
      if (command === 'start') {
        const options = JSON.parse(rest);
        options.send = send;
        battle = new Battle(options);
      } else if (command === 'player') {
        const [slot, options] = splitFirst(rest, ' ');
        battle.setPlayer(slot, JSON.parse(options));
      } else if (command === 'p1' || command === 'p2') {
        // Requests go out when the log is flushed; flush first so the choice
        // is matched to the request its player actually saw.
        battle.sendUpdates();
        const entry = {side: command, choice: rest, accepted: false,
          log_index: battle.log.length, request_seq: latest[command]};
        entry.accepted = rest === 'undo' ? (battle.undoChoice(command), true) : battle.choose(command, rest);
        out.choices.push(entry);
      } else if (command === 'forcelose') {
        battle.lose(rest);
      } else if (command === 'forcewin') {
        battle.win(rest);
      } else if (command === 'forcetie') {
        battle.win(null);
      } else if (command === 'reseed') {
        battle.resetRNG(rest);
      } else {
        throw new Error(`unsupported inputlog command >${command}`);
      }
    }
    if (!battle) throw new Error('no >start in inputlog');
    battle.sendUpdates();
    out.log = battle.log.slice();
    out.teams = {p1: Teams.pack(battle.sides[0].team), p2: Teams.pack(battle.sides[1].team)};
    out.ok = true;
  } catch (err) {
    out.error = String(err && err.stack ? err.stack.split('\n').slice(0, 3).join(' | ') : err);
    if (battle) out.log = battle.log.slice();
  }
  return out;
}

const rl = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
rl.on('line', line => {
  if (!line.trim()) return;
  let job;
  try {
    job = JSON.parse(line);
  } catch (err) {
    process.stdout.write(JSON.stringify({id: null, ok: false, error: 'bad job line'}) + '\n');
    return;
  }
  process.stdout.write(JSON.stringify(resim(job)) + '\n');
});
