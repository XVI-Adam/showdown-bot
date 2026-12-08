# PS-Bot

A hybrid heuristic + PPO agent for Pokémon Showdown **Gen 9 Random Battles**,
built on [poke-env](https://poke-env.readthedocs.io/) and trained entirely
against a local simulator.

**Status:** all five phases complete. Full results: [reports/final-evaluation.md](reports/final-evaluation.md).

## Requirements

- macOS on Apple Silicon (developed on an M4 MacBook Air)
- [uv](https://docs.astral.sh/uv/) — manages Python 3.12 and the virtualenv
- Node.js ≥ 22.18 — runs the Pokémon Showdown server

## Setup

```bash
uv sync                      # Python 3.12 venv + pinned dependencies
scripts/setup_showdown.sh    # local Showdown server into vendor/
uv run python scripts/build_randbats_stats.py   # set statistics for the opponent move model (about 2 minutes)
```

## Run

Terminal 1 — the simulator (leave it running):

```bash
scripts/start_server.sh
```

Terminal 2 — battles and tests:

```bash
uv run python scripts/run_random_battle.py           # 1 battle, per-turn log
uv run python scripts/run_random_battle.py -n 20 -q  # 20 battles, summary only
uv run python scripts/run_heuristic_battles.py -n 100        # heuristic vs 3 baselines, saves logs + stats
uv run python scripts/run_heuristic_battles.py -n 1 --show   # print one battle's reasoning
uv run python scripts/train_ppo.py --run-name ppo-v1          # train PPO, saves checkpoints
uv run python scripts/train_ppo.py --run-name hybrid-v3 --agent hybrid --prior-scale 15 \
    --critic-warmup 50000 --ent-coef 0.001 --learning-rate 1e-4 --reward sparse   # hybrid, fine-tuning settings
uv run python scripts/evaluate.py checkpoints/hybrid-v2-sparse/final.zip      # measure any agent in fresh battles
uv run python scripts/evaluate.py heuristic --opponents checkpoints/ppo-v1/final.zip   # any agent vs any agent
uv run python scripts/final_evaluation.py            # round-robin of all agents + performance report
uv run python scripts/play_against_bot.py            # play against the bot yourself (see below)
uv run pytest                                        # integration tests skip if the server is down
```

## Play against the bot

Start the server (`scripts/start_server.sh`), then in another terminal:

```bash
uv run python scripts/play_against_bot.py                                        # search_tera (the champion)
uv run python scripts/play_against_bot.py --bot checkpoints/hybrid-v2-sparse/final.zip   # the hybrid
```

1. Open <http://localhost:8000> in your browser. It loads the official
   Showdown client, which connects to your local server.
2. Pick any username (no password is needed on this server).
3. Click **Find a user**, type `ShowdownBot`, then Challenge it in the format
   **[Gen 9] Random Battle**. Challenges in other formats are ignored.

The bot answers instantly and accepts 10 battles by default (`-n` changes
that). Each finished battle is saved to `logs/human/` with the bot's reasoning
per turn, which `psbot.analysis` can study.

Things to know:

- **The bot does not learn from your games.** Training is `scripts/train_ppo.py`
  against scripted bots and earlier checkpoints; playing it is practice for you
  and a way to see its weaknesses first-hand (it is most beatable by setup
  sweepers and by Pokémon whose moves it has not seen yet; see the report).
- **Browser caveat.** The page is the public Showdown client talking to a
  server on your own machine. Recent Chrome versions may ask permission to
  connect to local devices; allow it. In the pane of the Claude desktop app I
  tested in, that connection was blocked, so this path is verified only up to
  the server (a WebSocket handshake with the client's origin succeeds, and a
  stand-in challenger plays the bot in the test suite).
- **Keep the server local.** It runs without login checks; do not port-forward
  it. To play friends' bots or friends themselves, use the official site, not
  this server.

## Official server

`psbot.battle_adapters.official` connects our agents, unchanged, to the
official Pokémon Showdown server and plays battles there against people you
name. It never searches the ladder.

**Before any login:** Showdown's bot policy of 2026-10-09
([announcement](https://www.smogon.com/forums/threads/3789528/)) makes bot
registration mandatory. In the Showdown client type `/ht`, then choose
*Something else* > *I want to register my bot*. The adapter refuses to log in
until you set `PSBOT_BOT_REGISTERED=1`.

Create a `.env` file in the project root (git-ignored; `chmod 600 .env`):

```
PSBOT_USERNAME=YourBotAccount
PSBOT_PASSWORD=...
PSBOT_BOT_REGISTERED=1
```

```bash
uv run python scripts/check_official_login.py --handshake-only   # connect only, no account needed
uv run python scripts/check_official_login.py                    # log in, confirm the name, log out
```

Play (the other person must have agreed to battle a bot):

```bash
uv run python scripts/play_official.py --accept-from FriendName      # wait for their challenge
uv run python scripts/play_official.py --challenge FriendName        # or challenge them once
uv run python scripts/play_official.py --bot heuristic --accept-from FriendName   # the original agent
uv run python scripts/play_official.py --bot checkpoints/hybrid-v2-sparse/final.zip \
    --accept-from FriendOne,FriendTwo -n 3                           # hybrid, up to 3 battles
```

It plays one battle (`-n` for more) and exits. Rules the session enforces:

- only **[Gen 9] Random Battle** challenges from the named users are accepted;
  anything else is declined, once per challenger per minute;
- one battle at a time; a challenge is accepted once even if announced twice;
- a battle room that is not in our format or not against the agreed opponent
  is forfeited and left;
- every request from the server is answered exactly once: choices carry the
  server's request number and repeats are dropped;
- a dropped connection is retried five times (2 to 30 s apart); the server
  puts the bot back in its battle and the state is rebuilt from the log;
- if nothing happens in a battle for 3 minutes the bot starts the timer;
- Ctrl-C withdraws any challenge, forfeits a battle in progress and logs out.

Battles are saved to `data/human/official-<time>.jsonl` (see the next section).

### Challenging players

The bot only challenges people on a consent list. Add someone after they
have said yes:

```bash
uv run python scripts/challenge_list.py add FriendName "said yes on Discord"
uv run python scripts/challenge_list.py              # the list and today's limits
```

```bash
uv run python scripts/play_official.py --challenge FriendName          # one game
uv run python scripts/play_official.py --series FriendName -n 5        # rematch after each game, up to 5
uv run python scripts/play_official.py --rotate -n 6                   # everyone on the list in turn
```

How each answer is handled:

| Answer | What the bot does |
| --- | --- |
| Accepted | Plays the game, then waits at least 15 s before the next challenge |
| Declined, or no answer within 2 minutes | Leaves that player alone for 10 minutes |
| Declined twice in a day | Doesn't challenge them again that day |
| Offline, or blocking challenges | Skips them for this run, with no strike |

Other limits:

- one challenge pending at a time;
- at most 20 challenges a day in total (`--daily-cap`);
- the bot never challenges anyone off the list and never searches the ladder;
- players on the list may challenge the bot too.

Only what these limits need is stored: today's date, the challenge count and
each player's declines today, in git-ignored `data/challenges/`. It resets
daily. Showdown's bot policy says playing a bot must be the person's choice;
it does not say whether a registered bot may send challenges, so check with
staff (`/ht`) before rotating through anyone beyond friends who agreed.

### Public mode: let anyone challenge the bot

For posting the bot's name and letting people try it. Sending the challenge
is their own choice, which is what Showdown's bot policy asks for; the bot
still never challenges anyone off the consent list and never searches the
ladder.

```bash
uv run python scripts/play_official.py --public --timeout 0          # up to 50 games, then exits
uv run python scripts/play_official.py --public --per-player 5 --daily-games 100 --queue-size 15 -n 100
uv run python scripts/challenge_list.py block SomeName "spammed"     # never accept them
```

How to challenge it (for your post): find the bot's username in Showdown
(**Find a user**), click **Challenge**, pick **[Gen 9] Random Battle**. Its
status reads "Challenge me! [Gen 9] Random Battle".

| Situation | What the bot does |
| --- | --- |
| Free, challenge in our format | Accepts |
| Already in a battle | Leaves the challenge open, messages "you're #N in line", accepts it in turn (5 s after the last battle ends) |
| They withdraw while waiting | Takes them off the line |
| Wrong format | Messages "I only play [Gen 9] Random Battle" and declines |
| Played their games for today (`--per-player`, default 3) or the bot's daily total is reached (`--daily-games`, default 60) | Explains and declines |
| Line full (`--queue-size`, default 10) | Explains and declines |
| On the block list | Declines, no message |
| Bot shutting down (Ctrl-C) | Says goodbye to everyone waiting and declines their challenges |

At most one message per person per minute. Battles are one at a time.

**Privacy.** In public mode every opponent is recorded under a pseudonym
(`anon-` plus 10 hex digits): an HMAC of their user id with a random secret
in `data/challenges/pseudonym.key` (created on first use, `chmod 600`). The
same person always gets the same pseudonym, so ratings and player cards
still group their games, but the dataset does not name them, and without
the key nobody can check a guess. Names are replaced in the record and in
the battle log (player, title, winner, side identities; chat is never kept).
Delete the key to sever all old pseudonyms from new ones. The per-day game
counts in `data/challenges/public.json` use real ids, reset daily, and are
needed to enforce the limits.

### Daily public hours

Open the bot to public challenges for one window a day, 1-2pm Eastern by
default (`America/New_York`, so EST in winter and EDT in summer):

```bash
uv run python scripts/public_hours.py                        # run today's window by hand
scripts/install_public_hours.sh                              # every day, from launchd
scripts/install_public_hours.sh --status                     # loaded? last log lines
scripts/install_public_hours.sh --uninstall
scripts/install_public_hours.sh --install --per-player 5     # extra args go to public_hours.py
```

- **Before the window** it waits, logged out; **after** it exits; **inside**
  it opens at once (a Mac that woke up late still gets the rest of the hour).
- **While open** it is `play_official.py --public` with the status
  "Challenge me 1-2pm ET! [Gen 9] Random Battle".
- **At closing** new challengers and everyone in line get "I'm online
  1-2pm ET every day. Come back tomorrow!" (always delivered, whatever the
  one-message-a-minute limit), a battle in progress plays on, and only one
  still going 20 minutes later (`--grace`) is forfeited.
- **One run at a time** (a lock in `data/challenges/`). Output goes to
  `logs/public-hours.log`.
- **Other windows:** `--start 18:00 --end 19:30 --tz Europe/London`.

launchd starts it at 12:58 local time. It does not run while the Mac
sleeps (a missed run starts on wake). To wake the Mac for it, run
`sudo pmset repeat wakeorpoweron MTWRFSU 12:55:00` yourself, and keep the
Mac on power with the lid open over that hour to be safe. The bot is offline
whenever the Mac is.

What the adapter adds to poke-env's client:

- login as documented in the simulator's `PROTOCOL.md`, with every failure
  reported as a clear error;
- the login assertion is redacted from all logs (poke-env's and the websocket
  library's), and the password is never stored where it can be printed;
- outgoing messages are spaced 650 ms apart, inside the server's rate limit;
- the password can only be sent to the official login server.

## Human battle dataset

Every finished battle against a person becomes one JSON line in `data/human/`
(git-ignored, and separate from the bot-versus-bot logs in `logs/`). The full
layout is documented at the top of `src/psbot/dataset/schema.py`. Per battle:
id, date, format, server, the agent and its checkpoint (path and SHA-256), the
opponent's username, the outcome, both teams as known, and the public battle
log without chat. Per decision:

- both sides' Pokémon with HP, status, boosts, and the field conditions;
- the legal actions and the 26-entry action mask the learned agents use;
- the selected action;
- the heuristic engine's score for every legal action, split into its named
  components, or the policy's probability for each action (plus, for the
  hybrid, the heuristic scores it was shown);
- the observation vector at that moment;
- what the opponent was then seen to do.

Battles are partially observable, so every fact about the opponent is labelled:

| Label | Meaning |
| --- | --- |
| `revealed` | The battle log showed it: a move it used, an ability or item the log named, its Tera type. |
| `inferred` | Not shown, but certain from public random-battle data (one possible ability, a forme's required item). The species' possible moves are listed once per battle under this label. |
| `unknown` | Neither. The value is null. |

"Revealed" is read from the log, not from poke-env's Pokémon objects, because
both poke-env and our damage code fill in likely abilities and items. When the
log is ambiguous about whose ability an effect belongs to, the fact is left
unrevealed. Each decision records only what had been shown by then.

```bash
uv run python scripts/validate_dataset.py        # check and summarise data/human/
```

The validator re-reads each battle's log and rejects, among other things, a
"revealed" fact that is not in the log at that point, an illegal selected
action, and scores that do not add up. Measured on the local simulator, where
the opponent's true team is known: across 450 battles every revealed ability
(600), item (1,154) and Tera type (259) was correct, and 3,428 of 3,430
revealed moves; the two misses were Illusions that never broke, which fool the
log itself.

`psbot.dataset.to_legacy_record` converts a record to the older log layout that
`psbot.analysis` reads. The two battles played before this recorder existed
are in `logs/human/` in that older layout.

## The heuristic agent

Every legal move and switch gets a score that is the sum of named components,
all in one unit: **fractions of an HP bar**. Dealing 40% is +0.40; expecting to
take 25% is -0.25. The agent plays the highest total and logs why:

```
turn 3 | ironvaliant 100% vs palkiaorigin 70% -> move moonblast (1.4)
    damage +0.70 (91%-108% of max HP, 100% accurate)
    ko +0.70 (100% to KO before they move)
```

Damage numbers come from poke-env's port of the Smogon damage calculator.
What we cannot see about the opponent is filled in from the simulator's own
random-battle data: the standard 85 EV / 31 IV spread, each species' possible
moves, and abilities/items that are certain for a species or forme.

Results on the pinned simulator (heuristic agent's win rate):

| Opponent | Battles | Win rate | 95% CI |
| --- | --- | --- | --- |
| RandomPlayer | 100 | 100% | 96-100% |
| MaxBasePowerPlayer | 100 | 96% | 90-98% |
| SimpleHeuristicsPlayer (poke-env) | 500 | 80% | 77-84% |

Known weaknesses, for later phases to address:

- **One-turn horizon.** It assumes the opponent attacks whatever is in front
  of it and never predicts a switch, so it cannot plan sacrifices or win
  conditions.
- **Rarely sets up or lays hazards** (under 1% of decisions). The weights make
  attacking almost always look better; they are untuned guesses.
- **Blind to utility moves** such as Protect, Substitute, Taunt, Trick, screens
  and pivoting (U-turn's switch): they score as zero or as plain attacks.
- **Hidden information is assumed away**: no Choice Scarf or opposing priority
  when judging who moves first, and uncertain abilities are ignored.
- **Terastallization is offensive-only**; it never Teras defensively.

## The Phase 5 engine (`heuristic_v2`)

`heuristic` is still the baseline above, unchanged, because the trained hybrids
take its scores as input. `heuristic_v2` is the same engine with four additions
switched on (`v2_weights` in `heuristics/context.py`):

- **Opponent move model.** The simulator's own team generator is sampled
  200,000 times to count what sets each species really gets. Given what a
  Pokémon has shown, each unrevealed move gets a probability, and the threat
  to us is weighted by them. Probabilities are well calibrated (a move
  predicted at 50% is there 50% of the time). An unrevealed move is never
  treated as confirmed, even at 100%.
- **Sweep check and endgame search.** The fight is played forward with both
  sides attacking. Early on this asks what their active Pokémon costs us
  before it is stopped; once everything left is known, it searches the rest of
  the battle by minimax over replacement choices.
- **Damage refinements.** Possible unseen abilities that nullify a move,
  accuracy and evasion stages, and a discount for attacks their revealed bench
  is immune to.

Measured against the baseline in 3,000-battle runs, the move model wins 53.7%
(95% interval 51.9-55.5%). The other additions have shown no measurable effect
on top of it, and the full `heuristic_v2` wins 52.8% (51.0-54.5%). Details,
calibration tables and what remains open: [reports/phase5-engine.md](reports/phase5-engine.md).

```bash
uv run python scripts/evaluate.py heuristic_v2 --opponents heuristic simple_heuristics -n 1000
uv run python scripts/play_official.py --bot heuristic_v2 --accept-from FriendName
```

## Opponent ratings, tier list and player cards

```bash
uv run python scripts/team_strength_report.py      # after new battles: measure team luck first
uv run python scripts/opponent_report.py --write   # tier list in the terminal, pages in data/opponent_reports/
uv run python scripts/opponent_report.py --write --exclude MyOwnAccount
```

- **Rating.** Everyone plays the same bot, so the bot is the yardstick:
  1500, Elo-style. Each result is adjusted for that battle's team strength,
  so a win with a weaker team counts for more. With few games, ratings stay
  near 1500 and carry a wide "likely" range.
- **Power level.** The chance to beat the bot if both teams were equally
  strong.
- **Tiers.** S to D relative to the bot, with "B" as level with it; under
  5 games a rating is provisional.
- **Player card**, one HTML page per player, written to share with them:
  their record, tier and power level, how lucky their teams were, how they play
  and how they beat the bot, plus one thing to try. "How they play" is measured
  in the situation of each decision, not from the random teams: switching out
  of bad matchups, switch-ins that resisted the bot's attack, setup timing,
  Tera use, and closing out leads. Every statement shows its count, nothing is
  claimed from fewer than 3 examples, and other players on a card's tier list
  are anonymous unless `--name-others` is given.
- **Also written:** `tier-list.html` (everyone, named, for you) and
  `analyst.md` (the numbers with intervals). All of it names real people, so
  it lives in git-ignored `data/`.

Leads, favourite moves and "which Pokémon beat ours" are no longer
reported: with random teams they describe the draw, not the player.

## Team strength: luck of the draw or play?

Random teams are not equally strong. For each recorded human battle, both
teams are rebuilt and the same bot plays both sides hundreds of times on the
local simulator. Our team's win share is that matchup's team strength.

- **Rebuilding.** Our team is exact. For the opponent, everything the battle
  revealed is kept; unrevealed moves, items, abilities, Tera types and unseen
  Pokémon are sampled from the measured random-battle sets, and every team
  passes the simulator's own validator before it plays.
- **Validation.** On 60 bot battles where both teams are known, sampling
  agreed with the true teams (correlation 0.82, no bias), and team strength
  predicts the winner.
- **Calibration.** Raw values are too extreme, so they are calibrated against
  the actual outcomes.
- **First result.** All five losses to one player came with the weaker team
  (calibrated win chance 15-35% each). Bad draws alone give 0 wins out of 5
  about 26% of the time, so the streak does not show that the player outplayed
  the bot. More battles are needed to tell either way.

```bash
uv run python scripts/team_strength_report.py              # -> reports/team-strength.md (opponents shown as A, B, C)
uv run python scripts/team_strength_report.py --validate 60
```

Only win counts are kept (`data/team_strength/`, a few KB); replay logs are
discarded.

## Phase 7 evaluation

28,000 battles: 8 agents in a round-robin, 1,000 battles per pairing, each
battle measured from both sides. Full report with every metric and interval:
[reports/phase7-evaluation.md](reports/phase7-evaluation.md).

| Agent | Win rate vs the baseline's pool | vs all others |
| --- | --- | --- |
| `heuristic_v2` | 83.9% (82.9-84.9%) | 78.9% |
| `heuristic` (baseline, 81.3% in the final evaluation) | 82.8% (81.7-83.8%) | 77.2% |
| `hybrid` | 2.3 points below `heuristic` on the same opponents | 74.5% |
| `bc` | 65.0% | 52.3% |

- **`heuristic_v2` vs the baseline:** 52.7% head to head over 4,000 battles
  (51.2-54.2%). It gets swept less (13.3% vs 16.2%), loses fewer Pokémon
  right after switching in, and misses fewer sure KOs. Immunity hits and
  endgames are unchanged.
- **Default agent:** `heuristic` stays the default until `heuristic_v2` holds
  up against people.
- **Human results:** 6-5 over 11 battles, too few to rank anything.
- **Bots vs people:** bot opponents almost never set up a sweeper (under 3% of
  battles); the people did in 5 of 11. Bot evaluation barely tests the
  weakness that matters most.

Metrics include win rate per opponent, net knockouts by stage, setup
sweepers, sweeps, knockouts by not-yet-seen moves, endgame win rate (from
ahead, level or behind), missed sure KOs, moves into immunities, switching
mistakes and remaining Pokémon. They are defined once in
`src/psbot/evaluation/metrics.py` and computed from the full battle log for
every agent, scripted bots included.

```bash
uv run python scripts/evaluate_all.py --run-dir logs/eval/phase7-mine -n 1000 --shard 0/4   # x4 in parallel: 0/4 .. 3/4
uv run python scripts/evaluate_all.py --run-dir logs/eval/phase7-mine --report
```

## Phase A: paired evaluation and sparring partners

Each team pair is played twice with the teams swapped, so the luck of the
draw affects both agents equally. Teams come from the simulator's own
random-battle generator, from a seed, in the custom format
`gen9pairedrandombattle` (the Random Battle ruleset with player-supplied
teams; `scripts/setup_showdown.sh` installs it). Full results:
[reports/phaseA-evaluation.md](reports/phaseA-evaluation.md).

- **Pairing helps, modestly:** one paired battle is worth 1.2 to 1.5
  independent ones. Most of the noise is in-battle luck, not the teams.
- **Reproduced:** `heuristic_v2` vs `heuristic` 52.6% (51.3-54.0%) over 4,000
  paired battles. The mirror is level (no seat advantage).
- **Sparring partners** (`setup_sweeper`, `switch_predictor`): the baseline
  with one human-like habit. Against them a setup sweeper appears in 57% of
  battles (1.3% otherwise), and our moves into an immunity double to 5.7%.
  Both agents win under 40% once a sweeper is set up, and `heuristic_v2` is
  level with both bots.

```bash
uv run python scripts/evaluate_paired.py heuristic_v2 heuristic -n 2000 --seed 1 --run-dir logs/eval/paired-mine --shard 0/4   # x4: 0/4 .. 3/4
uv run python scripts/evaluate_paired.py heuristic_v2 heuristic --run-dir logs/eval/paired-mine --report
```

## Phase B engine (`heuristic_v3`)

`heuristic_v2` plus Scarf-aware speed (with Choice-lock inference: two
different moves since switching in rule out a Choice item) and a judgement of
moves against a boosted foe (undo the boosts with Haze, phazing or Encore;
do not hand it free turns with healing, Protect or our own setup). Also fixes
Greninja-Bond's ability and lookups of in-battle formes such as Tera Ogerpon.
Full results: [reports/phaseB-engine.md](reports/phaseB-engine.md).

- **Against `setup_sweeper`:** 54.9%, +4.2 points over `heuristic_v2` on the
  same team pairs (+1.7 to +6.8). Each change helps on its own.
- **Elsewhere:** level with `heuristic_v2` (50.4% over 4,000 battles);
  predicted switches are not addressed yet.
- **Candidate:** `heuristic_v3` replaces `heuristic_v2` as the agent to test
  against people; `heuristic` stays the default.
- **Tera timing (`heuristic_v3_tera`):** Tera only when it turns a hit into a
  KO or stops a KO on us, instead of on the first attack it powers up. 51.9%
  against `heuristic_v3` (50.7% to 53.2%, 2,000 pairs); turn-1 Teras fell from
  26 to 6 per 200 battles. See [reports/tera-timing.md](reports/tera-timing.md).
  It is the default `--bot` for `play_official.py` and `play_against_bot.py`.

## Phase C search (`search`)

The Phase B engine deciding by a one-turn payoff matrix: every action of
ours against every reply of theirs (attack, or switch to a revealed bench
Pokémon), each played out with turn order, knockouts, hazards and the next
turn's exchange. Full results: [reports/phaseC-search.md](reports/phaseC-search.md).

- **Best response to an attack (`search`):** 53.8% against `heuristic_v3`
  over 4,000 battles on fresh teams, and +3.1 points against
  `switch_predictor`, but -4.3 against `setup_sweeper`. A candidate, not yet
  promoted.
- **Solved as a game and sampled (`search_nash`):** 47.3% against v3.
  Hedging against switches the bots rarely make costs more than it saves.
- **Tera inside the search (`search_tera`):** `search` only ever Terastallized
  the engine's top move, by the old eager rule, whatever the search then
  chose. Here each move whose Tera passes the champion's decisive rule gets
  its own row in the matrix, played out with our Pokémon Terastallized
  (damage dealt and taken), and Tera rows lose ties. On the reserved benchmark
  (seed 20261208, 2,000 pairs each) it beats `heuristic_v3_tera` head to head
  54.8% (53.5% to 56.1%) and is better or level against every panel opponent,
  `setup_sweeper` included (+2.5%, +0.7% to +4.4%); it passes the promotion
  rule. See `reports/benchmark-search_tera.md`.
- **Wary switch-ins (`search_tera_safe`):** also charges an incoming Pokémon
  for the 30% of opponents (a first guess) who see the switch coming and use
  their best move against it, aimed at the champion's validated bad-switch
  failure. A Pokémon already doomed next turn is unaffected, since the model
  values its HP the same now or later. Sanity run against `heuristic_v3_tera`
  (seed 300, 100 pairs): 52.0% vs `search_tera`'s 59.0%, so not benchmarked.

## Phase D value network (`search_value`)

A small network trained on 484,000 positions from 8,000 search-played
battles predicts the win probability of a position. The search uses it to
score where each pairing of choices leaves the battle. Full results:
[reports/phaseD-value.md](reports/phaseD-value.md).

- **Calibration: better than the heuristics.** Brier 0.1679 on held-out team
  pairs against 0.1713 for the calibrated heuristic evaluation.
- **Play: worse.** 45.2% against `search` over 4,000 battles. The engine
  terms the search keeps are not rescaled with the network's values, so in
  lopsided positions setup and status moves outweigh attacking. Not promoted.
- **Pricing those terms per position (`search_value_local`): 46.0%.** It
  sets up less, but the gain over `search_value` (+0.7) is within noise.

```bash
uv run python scripts/evaluate_paired.py search heuristic_v3 -n 2000 --seed 100 --run-dir logs/value/search-vs-v3 --record-states
uv run python scripts/train_value.py logs/value/search-vs-v3 ... --out checkpoints/value/value_net.npz
```

## Replay intelligence pipeline

Public Gen 9 Random Battle replays become structured, per-player training
data. Everything is stored under git-ignored `data/replays/`.

### R1: collection

```bash
uv run python scripts/collect_replays.py collect --max-replays 500      # newest first; Ctrl-C safe, resumes
uv run python scripts/collect_replays.py collect --sort rating --max-pages 10
uv run python scripts/collect_replays.py collect --refresh              # new uploads since the last run
uv run python scripts/collect_replays.py collect --our-bot              # replays of our bot's games
uv run python scripts/collect_replays.py status
```

- **API** (`psbot/replays/api.py`): `search.json` (50 per page, `before`
  is a strict bound on upload time, `sort=rating` pages by `page`) and
  `<id>.json`. At least 1.5 s between requests, backoff with `Retry-After`,
  500 requests per run by default, a generic User-Agent.
- **Store** (`store.py`): the API's JSON byte for byte, gzipped, plus
  `index.jsonl`. Duplicates are refused by id and by a hash of the battle
  lines. Writes are atomic, and a crash between file and index is repaired
  on the next start.
- **Validity** (`validate.py`): public, singles, 6 v 6, started, has a
  result, and not abandoned before turn 3 by forfeit or timeout. Later
  forfeits are kept and marked. Invalid replays are stored and flagged, and
  `revalidate` re-applies changed rules without downloading again.

### R2: per-player reconstruction

```bash
uv run python scripts/parse_replays.py resim     # re-run each replay on its own simulator version
uv run python scripts/parse_replays.py parse     # per-player decision records
uv run python scripts/parse_replays.py status
```

A replay's JSON carries an `inputlog`: the simulator commit, the battle's
and both players' random seeds, and every choice. Re-running it on that
commit reproduces the battle exactly, including both teams, every request
(the exact legal actions) and each player's private view.

- **Versions** (`sims.py`): each commit is built in `vendor/sims/<commit>`
  in a few seconds, used, and deleted. Teams are generated from version-
  specific set data, so only 52% of replays reproduce on our pinned build,
  but 100% on their own.
- **Verification** (`resim.py`): a re-run is kept only if its log equals the
  replay's line for line, ignoring timestamps, chat, rating and ladder
  messages.
- **Perspective** (`perspective.py`): player N's record is built only from
  what N's client was sent: channel N of the log (their own exact HP, the
  opponent's in percent), N's requests and N's choices. These are fed to
  poke-env's `Battle` and snapshotted by the same code that records live
  battles (`battle_snapshot`). The labels are the same (revealed, inferred,
  unknown), and so are the legal actions and the 112-feature observation.
  The opponent's simultaneous choice is stored only under `labels`. The
  generated teams are stored under `hidden`, for validation only.
- **Names** are replaced by the same HMAC pseudonyms as the human dataset.

**Pilot (2026-12-08).** 252 replays: 150 newest, 100 highest rated and 2 of
our bot's games. 248 were valid, and the other 4 were forfeits before turn
3. All 248 were re-run and verified across 65 simulator versions, giving
15,334 decisions with no validator error. On our bot's replayed battle, all
51 decisions match the live record field for field, observation vectors
included. Tests: `tests/test_replays_collect.py` and
`tests/test_replays_parse.py` (truncation invariance, tampering with the
opponent's secrets, percent-only opposing HP, ground-truth teams).

Known limitation, shared with live play: when an Illusion breaks, poke-env
resets the impersonated Pokémon's HP to unknown (shown as 0) instead of its
last seen value.

### R3: decision analysis

```bash
uv run python scripts/analyze_replays.py run          # every decision of both players
uv run python scripts/analyze_replays.py calibrate    # do the estimates predict anything?
```

Each decision is analysed from the decider's own view (`analyze.py`): the
`heuristic_v3_tera` engine's scores, damage ranges and KO odds of each move,
the opponent's likely threat, setup and sweep conditions, the one-turn payoff
matrix against the opponent's plausible replies (`search`), and the value
network before and after. Four estimators (engine, attack-only search,
worst-case search, Nash) each give the chosen action a regret in HP bars,
and the estimate keeps the demonstrated action apart from its estimated
quality: `best` / `near_best` (< 0.10) / `inaccuracy` / `mistake` (≥ 0.35),
with a confidence from estimator agreement and hidden information.

**Calibration is negative so far** (248 human replays, 15,334 decisions):
- decisions graded `mistake` are followed by the same win rate as `best`
  ones at equal value-network footing (+0.013, 95% CI −0.015 to +0.041);
- the mistake rate is flat across rating bands (about 0.29–0.33);
- the engine flags 54–58% of human voluntary switches as mistakes at every
  rating, against about 25% of moves: it undervalues switching.

So the quality estimates are **not** training labels; they are stored apart
from the actions and marked unvalidated.

### R4: failure reports

```bash
uv run python scripts/failure_report.py --root data/replays --summary reports/replay-failures-human.md
uv run python scripts/failure_report.py --root data/replays-local/champion-losses --select prefix:Agent \
    --title heuristic_v3_tera --summary reports/replay-failures-champion.md --losses reports/champion-losses
```

`failures.py` detects preventable sweeps, missed KOs, bad switches, wasted
turns (a move that failed), incorrect immunity assumptions, poor setup,
endgame mistakes and incorrect opponent predictions, each with an impact
(win probability lost), a confidence and its evidence. They are ranked by
count × mean impact × mean confidence, separately for won and lost sides,
and one page per lost battle explains each failure. Each category is also
**tested against outcomes**: win rate after decisions with it minus after
decisions without, at equal value-network footing, with a bootstrap interval
over battles. Only categories whose whole interval is below zero are called
validated.

Our own battles reach the pipeline through the local server: with
`PSBOT_LOG_BATTLES=1` it writes each battle's log and inputlog, and
`psbot.replays.local.import_logs` turns them into verified replays.

**Results (2026-12-08).**

| Category | Human replays (248) | `heuristic_v3_tera` (120 local battles) |
| --- | --- | --- |
| preventable_sweep | validated, −0.31 | validated, −0.21 |
| bad_switch | not validated (−0.03, CI to 0.00) | **validated, −0.13**; 2.2 per 100 decisions in losses vs 1.4 in wins |
| endgame_mistake | not validated | validated, −0.07 (5 cases) |
| wasted_turn | validated, −0.11 | not validated |
| incorrect_prediction | most frequent, not validated | most frequent, not validated |
| missed_ko | not validated | none found |

For the champion the actionable finding is switching: switches into a
Pokémon that then loses half its HP or more on entry cost wins (63 of the
68 flagged switches are of this kind), so the engine's switch-in safety
check is the first place to look. The prediction category,
although the most frequent, does not separate wins from losses in either
data set.

### R5: versioned datasets

```bash
uv run python scripts/build_datasets.py --name all \
    --source public=data/replays --source champion=data/replays-local/champion-losses
```

Writes `data/replays/datasets/<name>-v<N>/`, never overwriting an earlier
version. Per split (`train`, `validation`, `test`, by replay id so both
sides of a battle stay together):

- `decisions-<split>.npz`: a `DecisionDataset` with one row per decision
  of either player, from that player's view (observation, mask, action,
  that player's outcome). Use it for behaviour cloning (`obs, mask ->
  action`) and value estimation (`obs -> outcome`). The action is a
  demonstration, not a correct answer, winner or loser.
- `opponent-<split>.npz` / `.jsonl`: the decider's observation and the
  opponent's same-round choice: move or switch, Tera, which already
  revealed move (or a new one), and whether the switch target was already
  seen.
- `quality-<split>.jsonl`: the R3 estimates, row for row, marked
  `validated: false`.
- `manifest.json`: git commit, parser and analyzer versions, sources, the
  replay ids of each split, simulator versions, salt, counts, skipped rows,
  file hashes, a leakage report and player overlap between splits.

`all-v1` (2026-12-08): 368 replays, 22,821 decisions (18,546 / 2,220 /
2,055), 19,836 opponent labels (19% switches; half of opponent moves had not
been revealed yet). No replay or identical observation is shared between
train and the other splits. Player overlap is high (about 70% of held-out
rows come from players also in train), mostly our local bot accounts, so
held-out scores measure new battles, not new players.

### R6: the benchmark and the promotion rule

```bash
uv run python scripts/benchmark.py run search_tera -n 2000 --shards 4         # champion's panel, once
uv run python scripts/benchmark.py run CANDIDATE -n 2000 --shards 4           # panel + head to head
uv run python scripts/benchmark.py report CANDIDATE --dataset data/replays/datasets/all-v1
```

Every candidate (any agent name, or a PPO checkpoint path; `heuristic`,
PPO and hybrid agents are unchanged) is played on paired battles with teams
from the reserved seed `20261208`, which no training or tuning run may use.
It plays a fixed panel of opponent types (`heuristic`, `setup_sweeper`,
`switch_predictor`, `max_base_power`), and the champion plays the same team
pairs, so each opponent gives a pair-by-pair difference. Then it plays the
champion head to head. The report (`reports/benchmark-<candidate>.md`) gives
win rates with paired 95% intervals by opponent type, net KOs by battle
stage, sweep prevention, switching quality, missed-KO frequency and immunity
moves, candidate beside champion, plus opponent-prediction accuracy on the
dataset's held-out replays.

**Promotion** (`psbot/evaluation/benchmark.py`) requires all of:
- at least 2,000 verified head-to-head pairs with the lower 95% bound
  above 50%;
- not credibly worse than the champion against any panel opponent;
- the benchmark seed and the champion's simulator commit.

Otherwise the champion stays. A 30-pair smoke run with `heuristic` as the
candidate exercised the whole path and, as it should, did not promote.

**Current champion: `search_tera`** (promoted 2026-12-08 from
`heuristic_v3_tera`; 54.8% head to head, 53.5–56.1%, and better or level
against every panel opponent, see `reports/benchmark-search_tera.md`). It is
the default `--bot` for local, official and public-hours play. Its panel runs
from that benchmark (`logs/benchmark/search_tera/vs-*`) are reused for the
next candidate; `heuristic_v3_tera` stays registered for comparisons, and
`heuristic` stays the frozen baseline. The R4 failure analysis above was
done on `heuristic_v3_tera`.

**Opponent prediction, held-out replays (all-v1 test split, 1,782 rows).**
The champion's opponent model (search's likeliest reply, engine threat
move) calls move vs switch right 73.6% of the time (71.5–75.6%), *below*
"always attack" at 81.2% (79.3–82.9%). It does catch 54% of switches,
and it names the exact move 41% of the time against 31%. A learned
predictor trained on `opponent-train` has a measured target to beat here.

## Learning from games (Phase 6)

Offline only; no production agent changes. Full results: [reports/phase6-learning.md](reports/phase6-learning.md).

- **Behaviour cloning.** `heuristic_v2` played 4,000 local battles as teacher,
  and the PPO agents' masked network was trained to imitate it. Data is split
  by battle and checked for leakage, and masks are kept, so no illegal action
  is possible. Result `checkpoints/bc-v1`: 60% agreement with the teacher on
  separate test battles, about PPO-level strength (20% vs heuristic, 59% vs
  SimpleHeuristics). Not promoted. Larger networks do no better: the 112 basic
  features lack what the teacher uses.
- **Self-play fine-tuning.** The cloned model resumes in `train_ppo.py`.
  Self-play against frozen checkpoints is not supported yet.
- **Opponent adaptation.** Predicting opponents' choices per person versus
  population-wide works on bots with distinct styles, after about 5 battles.
  On the 9 human battles so far there is no detectable gain.

Human opponents' actions are never used as imitation targets: from our side
we see neither their observation nor their legal actions.

```bash
uv run python scripts/generate_teacher_data.py --name v2-train -n 800   # synthetic data -> data/synthetic/
uv run python scripts/train_bc.py --run-name bc-v2 --train data/synthetic/v2-train.npz --test data/synthetic/v2-test.npz
uv run python scripts/analyze_opponent_adaptation.py                    # on data/human/
```

## The PPO agent

Built from the official poke-env Stable-Baselines3 example: a `SinglesEnv`
subclass supplies the observation and reward, poke-env supplies the 26-action
space and the legal-action mask, and a custom policy adds `-inf` to the logits
of illegal actions so they can never be chosen.

- **Observation:** 112 floats in [-1, 1]: 4 move slots and 6 team slots in the
  same order as the action indices, both active Pokémon, and global state.
  Only observable facts and basic mechanics; none of the heuristic engine's
  judgement, so Phase 4 can measure what adding it is worth.
- **Reward:** change in (our HP and survivors minus theirs), plus +/-1 for the
  result; the official example's proportions scaled so a win is worth 1.
- **Network:** MLP 128-128, about 65k parameters, trained on CPU.

Run `ppo-v1`: 503,808 steps in 10.2 minutes on 8 environments, half against
SimpleHeuristicsPlayer and half against our heuristic agent. Evaluated
afterwards in separate battles, playing its most likely action:

| Opponent | Untrained (200 battles) | Trained (500 battles) | 95% CI (trained) |
| --- | --- | --- | --- |
| RandomPlayer | 78.0% | 97.6% | 95.9-98.6% |
| MaxBasePowerPlayer | 27.0% | 84.4% | 81.0-87.3% |
| SimpleHeuristicsPlayer | 4.0% | 49.6% | 45.2-54.0% |
| Heuristic agent (Phase 2) | 1.0% | 16.4% | 13.4-19.9% |

It also beats its own 100k-step checkpoint 67.2% of the time, and chose zero
illegal actions in about 63,000 evaluation decisions.

So training works and the agent clearly learned, but it is far weaker than
the hand-written heuristic and its training curve had flattened by about 350k
steps. With these features the network must rediscover from win/loss signals
what the damage calculator already knows.

## The hybrid agent

The hybrid sees everything the PPO agent sees plus what the heuristic engine
concluded this turn (165 inputs): its score for each of the 26 actions,
expected damage and KO chance per move, entry damage and expected exchange
per switch, and the threat to our active Pokémon.

Two ways of using that were compared:

- **Features only:** the analysis is just extra input to the same masked policy.
- **Features + prior:** the heuristic scores are also added to the action
  logits, `logits = network(obs) + prior_scale * score`. The network's output
  starts near zero, so an untrained hybrid plays the heuristic's choice 100% of
  the time, and training learns where to overrule it. Nothing is forbidden:
  learned logits can outweigh any score, and `prior_scale` is itself trained.

All runs: 503,808 steps on 8 environments against SimpleHeuristicsPlayer and
the heuristic agent. Win rates in separate evaluation battles, playing the
most likely action (battles in brackets):

| Agent | vs Heuristic | vs SimpleHeuristics | vs PPO `ppo-v1` | Agrees with heuristic |
| --- | --- | --- | --- | --- |
| Heuristic (Phase 2) | 52.4% (500, mirror) | 80.2% (500) | 80.8% (500) | - |
| PPO `ppo-v1` (Phase 3) | 16.4% (500) | 49.6% (500) | - | - |
| Hybrid, features only `hybridfeat-v1` | 33.3% (800) | 66.4% (500) | 67.2% (500) | 60% |
| Hybrid, untrained | 50.4% (700) | 82.2% (400) | - | 100% |
| Hybrid, default PPO settings `hybrid-v1` | 41.9% (800) | 74.0% (500) | 76.0% (500) | 68% |
| Hybrid, fine-tuned, shaped reward `hybrid-v2-shaped` | 47.7% (1800) | 79.0% (500) | 78.0% (500) | 85% |
| Hybrid, fine-tuned, sparse reward `hybrid-v2-sparse` | 48.5% (1500) | 83.6% (500) | 80.4% (500) | 84% |

95% intervals against the heuristic: features only 30-37%, `hybrid-v1`
39-45%, shaped 45-50%, sparse 46-51%.

What the evidence supports:

- **Heuristic knowledge as input doubles what PPO learns from scratch** in the
  same budget (33% vs 16% against the heuristic, 66% vs 50% against
  SimpleHeuristics).
- **Starting from the heuristic is far better than learning it**, but training
  has not improved on it. With default PPO settings the hybrid got worse
  (42% against the heuristic). With fine-tuning settings (a sharper prior,
  50k steps of critic warm-up, lower learning rate and entropy bonus) it held
  level, changing 15% of decisions without a measurable gain or loss.
- **Reward shaping made no measurable difference** under the fine-tuning
  settings: 47.7% (shaped) vs 48.5% (win/loss only). A first comparison at 500
  battles each suggested a 7-point gap; 1,000 more battles each erased it.
- **Action selection: play the most likely action.** Sampling cost 8 points
  for `hybrid-v1` (34% vs 43%) and 6 for the features-only model.
- **Deviation from the heuristic tracks losses** across all trained hybrids:
  60% agreement scores 33%, 68% scores 42%, 85% scores 48%.

The heuristic agent and the fine-tuned hybrid are therefore about equally
strong, and no learned agent beats the heuristic yet.

## Final evaluation

A round-robin of six participants, 500 fresh battles per pairing (7,500 in
total), with learned agents frozen and playing their most likely action.
Row participant's win rate against the column participant:

| | random | max_base_power | simple_heuristics | heuristic | ppo | hybrid | overall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **random** | - | 9.6% | 1.2% | 0.4% | 2.4% | 1.0% | 2.9% |
| **heuristic** | 99.6% | 97.4% | 80.0% | - | 81.2% | 48.2% | 81.3% |
| **ppo** | 97.6% | 81.6% | 45.0% | 18.8% | - | 18.6% | 52.3% |
| **hybrid** | 99.0% | 95.6% | 77.2% | 51.8% | 81.4% | - | 81.0% |

The heuristic and the hybrid are equally strong; plain PPO is well behind. No
agent chose an illegal action (0 in about 122,000 learned decisions).

The biggest weaknesses, from 466 logged losses of the heuristic agent:

1. **Gets swept:** one opposing Pokémon took three or more knockouts in 54% of
   losses (5% of wins).
2. **Blind-sided by unseen moves:** it lost a Pokémon it expected to survive in
   80% of losses; 64% of those knockouts came from an attack not yet revealed.
3. **No endgame:** 26% of losses came after leading by two or more Pokémon.
4. **Wasted turns:** twice as many missed, failed or immune attacks in losses.

All opponents were bots, so play against people is still unmeasured. The
[full report](reports/final-evaluation.md) has every table and the reasoning.

## Layout

```
src/psbot/
  config.py          battle format, loopback-only server configuration
  server.py          fail-fast reachability check
  runner.py          run N battles between two players -> BattleSummary
  logging_setup.py   console logging
  recording.py       battle log: one JSON line per battle, with decision reasons
  heuristics/
    randbats.py      random-battle knowledge: stat spread, move pools, sure abilities/items
    damage.py        expected damage via poke-env's damage calculator
    mechanics.py     speed order, entry hazards, status immunities, Tera type
    context.py       per-turn analysis (threats, exchanges) + tunable weights
    scorers.py       one function per scoring component
    engine.py        sums components, ranks actions, decides Terastallization
    lookahead.py     forward projection: sweep check and minimax endgame (v2 only)
  opponent_model/    belief over an opposing Pokémon's set, from measured set statistics
  search/            Phase C: one-turn payoff matrix (payoff.py) and zero-sum solver (matrix.py)
  value/             Phase D: position features, state recording, value network training and
                     the value-scored search (features, collect, train, net, search)
  analytics/         per-opponent profiles; team strength by matchup replay
  training/          decision datasets, behaviour cloning, opponent-adaptation analysis
  evaluation/        Phase 7: per-battle metrics, decision probe, aggregation, report;
                     Phase A: paired.py (team pairs, swapped replays, paired intervals)
  rl/
    observation.py   battle -> 112 floats, laid out to match the action space
    env.py           Gymnasium environment (poke-env SinglesEnv) + reward
    hybrid.py        hybrid observation: basic features + the heuristic engine's analysis
    policy.py        masked PPO policy, and the hybrid policy with a learnable heuristic prior
    callbacks.py     win-rate logging, critic warm-up
  opponents.py       opponent registry: scripted players or saved checkpoints
  dataset/           human-battle records: reveal tracking, recorder, schema and validator
  hosting.py         a bot that accepts challenges from people on the local server
  battle_adapters/   official server: credentials, login, redaction, rate limit, reconnect,
                     the consent-based challenge/battle session, and public mode
                     (public.py: limits, block list, waiting line, pseudonyms)
  analysis.py        what separates losses from wins, prediction accuracy, hybrid deviations
  report.py          Markdown performance report from evaluation results
  players/           agents (poke-env Player subclasses): heuristic, ppo (also plays hybrids),
                     scenario (setup_sweeper, switch_predictor sparring partners), search
                     (search, search_nash, search_value[_local])
scripts/             server setup/start, runnable entry points; showdown/ holds our custom format
tests/               unit tests + end-to-end tests against the simulator
vendor/              Showdown checkout (git-ignored, pinned by setup script)
reports/             evaluation reports
checkpoints/         saved models (git-ignored)
logs/                battle logs, statistics, training curves (git-ignored)
data/                human battles (human/), synthetic training data (synthetic/), set statistics (git-ignored)
```

## Security

The server runs with `--no-security` (no rate limits, no login checks) so bots
can play thousands of battles quickly. `setup_showdown.sh` therefore binds it
to `127.0.0.1`, `start_server.sh` refuses to start otherwise, and
`psbot.config` rejects non-loopback hosts. Do not port-forward it.

The official-server adapter is separate: it never uses the local server's
password-less login, reads the bot account from the environment or `.env`
(never committed), and keeps the password and login assertion out of logs.

## Pinned versions

| Component | Version |
| --- | --- |
| Python | 3.12 |
| poke-env | 0.16.1 |
| gymnasium | 1.3.0 (pinned by poke-env) |
| stable-baselines3 | 2.9.2 |
| torch | 2.15.0 |
| numpy | 2.5.4 |
| Pokémon Showdown | commit `e5d26285ab` (see `scripts/setup_showdown.sh`) |
