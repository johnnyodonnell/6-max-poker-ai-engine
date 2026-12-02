# CFR engine

The bots' engine: a precomputed CFR strategy (a static "blueprint") for
6-max no-limit hold'em, trained and served on the box (`asus-nvidia`).
Everything here is Rust and is built and run on the box; this machine only
edits code, dumps the TS parity fixtures and builds the web app. It follows
the heads-up project's engine (`~/Code/heads-up-poker-ai-engine/cfr`),
generalized to six seats, live solving included (see "Live solving").

How it plays: for each decision the engine replays the hand through the
rules port, picks the tree for the table size (the 6-handed ladder, or the
heads-up ladder once two players are left) and the stack depth nearest the
bot's effective stack, maps the real betting onto the abstract tree
(off-menu sizes via the pseudo-harmonic mapping), looks up the bot's card
group, and samples from the strategy there, turning the chosen pot fraction
back into legal chips. Turn and river decisions in a pot that's just the
bot and the human are solved live instead.

## Layout

```
poker_core/       the game: a port of src/engine/game.ts (rules), cards, a 7-card
                  hand evaluator, equity and all-in EV; parity tests against TS
sixmax_cfr/       the engine:
  abs/, classes.rs  card groups: 169 preflop classes, k-means groups per street
                    (copied from the heads-up engine)
  menu.rs, tree.rs  the bet menu and the abstract trees (6 seats or heads-up),
                    built by driving the rules port
  deal.rs           dealing: every seat's card groups and showdown strength
  mccfr.rs          external-sampling MCCFR (Pluribus-style schedule)
  strategy.rs       exported strategies (1 byte per action, memory-mapped)
  engine.rs         play time: replay, seat mapping, depth choice, translation,
                    the equity fallback, the table's range guesses
  live/             live solving: subgames with dead money, vectorized DCFR,
                    showdowns, the GPU path (cuda/river.cu, build.rs)
  score.rs          advantage scoring: live solving against the table,
                    decision by decision
  lbr.rs            local best response: an exploiter in the human's seat
  eval.rs           fast matches on the abstract game; scripted bots
  toy.rs            validation games: Kuhn (2 and 3 players), Leduc
sixmax/           the `sixmax` command line: abstraction, abscheck, tree, train,
                  export, eval, probe, match, serve, livebench, releasetest, lbr
scripts/          TS run with tsx: rule scenario checks, parity fixture dumper
fixtures/         parity fixtures dumped from the TS engine (gitignored)
box_env.sh        environment for the box (sourced by everything below)
box.sh            run a command on the box inside repo/cfr
box_bg.sh         start a long job on the box, detached, logging to $SIXMAX_HOME/logs
sync_to_box.sh    rsync this working tree to the box
train_all.sh      train every table size and depth of a run, one after another
restart_on_export.sh   restart the engine service whenever a depth is exported
serve.sh, pm2.config.cjs   the engine service under pm2 (port 8791)
deploy_web.sh     build the web app and copy it to the box
release_save.sh, release_restore.sh   save a trained run to a GitHub Release, restore it
```

## The box

Everything for this project on the box lives under
`~/Workspace/6-max-poker-ai-engine/` (`$SIXMAX_HOME`): `repo/` (this repo),
`tmp/`, `data/` (card-group tables), `runs/` (training checkpoints),
`strategies/` (exported strategies), `logs/`, and `web/` (the built app).
Cargo and the Rust toolchain stay in `~/.cargo` and `~/.rustup`.

```sh
cfr/sync_to_box.sh                          # copy the working tree to the box
cfr/box.sh cargo build --release            # build there
cfr/box.sh cargo test --release             # parity, tree, solver and toy-game tests
```

## Pipeline

```sh
# 1. card groups: 169 preflop classes, 200 groups per street after (2.6 min)
cfr/box_bg.sh abs-g200 ./target/release/sixmax abstraction --name g200 --buckets 169,200,200,200
cfr/box.sh ./target/release/sixmax abscheck --name g200
# 2. train every table size and depth of a run (v1: 5.7 days)
cfr/box_bg.sh train-v1 ./train_all.sh v1 g200
cfr/box.sh tail -n 3 '$SIXMAX_HOME/logs/train-v1.log'
# 3. check it
cfr/box.sh ./target/release/sixmax probe --run v1 --players 6 --stack 200        # opening charts
cfr/box.sh ./target/release/sixmax eval --players 6 --stack 200 --strat V=v1 --vs-bots V
cfr/box.sh ./target/release/sixmax match --run v1 --vs random --hands 20000      # real rules
# 4. serve it (restart to pick up newly exported depths)
cfr/box.sh 'echo v1 > $SIXMAX_HOME/current_run && pm2 restart sixmax-engine'
cfr/box_bg.sh restart-v1 ./restart_on_export.sh train-v1   # or: restart after each export
```

The service is started once with `pm2 start cfr/pm2.config.cjs && pm2 save`
from `repo/`; `cfr/deploy_web.sh` updates the web app it serves
(http://192.168.0.185:8791). `GET /api/health` shows what's loaded.

Logs of play in the app, in `$SIXMAX_HOME/logs/`: `engine.log` (one text
line per decision), `decisions.jsonl` (every decision: the app's request and
the engine's debug output) and `hands.jsonl` (every finished hand, sent by
the app).

## The abstract game

- **Stack depths:** every table size is trained with equal stacks at
  100/70/50/35/25/12/6bb (200/140/100/70/50/24/12 chips). The engine uses
  the depth nearest (in ratio) the bot's stack against the deepest other
  player still in the hand. Deeper stacks play the 100bb strategy (a 150bb
  depth is in `notes.txt`).
- **Table sizes:** 5-, 4- and 3-handed play are the 6-handed tree with the
  early positions (UTG, then MP, then CO) folded: same blinds, same order.
  Heads-up has its own ladder (the button posts the small blind).
- **Bet menu** (fractions of the pot after calling; `menu.rs`): preflop opens
  of 0.6 and 1.0 (about 2.5 and 3.5bb from UTG), one 3-bet and one 4-bet size
  (1.0), all-in; heads-up pots after the flop bet 33%, 75% or 150% and raise
  pot; pots of three or more bet 50% and raise pot, at most two bets and
  raises a street. Fold, check and call are always offered.
- **Card groups (`g200`):** the 169 preflop classes; after the flop 200
  groups per street, by k-means on hand-strength distributions (flop and
  turn) and on equity against groups of opponent hands (river).
- **Sizes at 100bb:** 37.8M decision nodes, 16.35B (information set,
  action) entries: 61 GiB of 4-byte regrets.

## Training

External-sampling MCCFR (`mccfr.rs`), with Pluribus's recipe:

- Linear-CFR discounting every 0.5% of the run for its first 20%, then
  negative-regret pruning on 95% of iterations (the heads-up engine's
  thresholds).
- 4-byte regrets (hundredths of a chip). The average strategy is kept for
  preflop only, updated on 1 iteration in 32 (adding to the hottest
  preflop sums from 20 threads on every iteration halved the speed).
  After the flop the bot plays the final current strategy, which beat
  Pluribus-style snapshot averaging by 1.2 bb/100 in a 25bb test.
- Each depth gets about 6,000 regret updates per entry, the heads-up v1c
  level: a short warm-up measures the updates per traversal, which sets the
  number of iterations. The budget counts the work of an unpruned
  iteration, so once pruning starts a depth does far fewer updates than
  that (100bb: about 1,800 per entry, most of the skipped ones behind
  actions the strategy had already ruled out). The warm-up's uniform play
  undercounts the work per traversal (100bb: 88.9 against 113 in the
  run), so `sixmax retarget` can shorten a checkpointed run before 20%.
- Checkpoints every 2 hours (zstd), resumable; `train_all.sh` skips depths
  already exported.

## Checks

- `cargo test --release -p poker_core`: the rules port replays 300 random
  matches recorded from `game.ts` exactly, and the evaluator orders 20,000
  hands like `evaluator.ts` (`npx tsx cfr/scripts/dump_fixtures.ts`, then
  sync).
- `cargo test --release -p sixmax_cfr`: trees agree with the rules engine on
  random walks, payouts are zero-sum, short tables are subtrees; the solver
  reaches Kuhn's equilibrium (exploitability 0.0002, value -1/18), Leduc's
  (0.003, -0.0861) and an equilibrium of 3-player Kuhn (best-response gains
  0.0003); checkpoints round-trip.
- `sixmax eval`: strategies against tables of scripted bots on the abstract
  game. An 8-minute 25bb run beat random, station, maniac, min-raiser,
  shover and nit tables by +22 to +157 bb/100.
- `sixmax match`: the play-time engine under the real rules, against scripted
  bots or itself at random uneven stacks; every decision checked legal, the
  fallback rate reported. With short dev strategies: +125/+154/+87 bb/100
  against random/station/maniac, 0-2% fallback.

## Results

### v1 (trained 2026-11-24 to 2026-11-30)

`g200` card groups, menu v1, 20 threads; one depth at a time, 136.5 hours
of 6-max training in all. Pruning sped iterations up far more than in
heads-up: at 100bb from about 200k/s to about 1.4M/s (updates per
traversal fell from about 113 to 14), against the 2.3x assumed.

| 6-max | Entries | Iterations | Hours |
|---|---|---|---|
| 100bb | 16.35B | 142.2B (retargeted from 184.0B at 1%) | 61.5 |
| 70bb | 9.84B | 106.4B | 41.6 |
| 50bb | 5.16B | 65.0B | 19.6 |
| 35bb | 2.35B | 34.8B | 8.1 |
| 25bb | 1.36B | 25.7B | 4.4 |
| 12bb | 0.30B | 9.6B | 1.0 |
| 6bb | 0.06B | 4.6B | 0.3 |

The heads-up ladder (30.5M entries in all) took 28 minutes, from 44M
iterations at 6bb to 346M at 100bb.

**Scripted tables** (`sixmax eval`, the abstract game, 2M deals with the
strategy in each seat in turn; bb/100, all ± 0.1 to 5.5):

| | random | station | maniac | min-raiser | shover | nit |
|---|---|---|---|---|---|---|
| 6-max 100bb | +247 | +613 | +334 | +243 | +397 | +27 |
| 70bb | +178 | +425 | +234 | +235 | +252 | +26 |
| 50bb | +127 | +304 | +129 | +133 | +190 | +19 |
| 35bb | +93 | +226 | +125 | +92 | +117 | +16 |
| 25bb | +68 | +148 | +72 | +74 | +72 | +16 |
| 12bb | +32 | +68 | +33 | +28 | +22 | +19 |
| 6bb | +26 | +26 | +21 | +21 | +15 | +22 |
| heads-up 100bb | +185 | +162 | +225 | +380 | +153 | +54 |
| 70bb | +151 | +173 | +154 | +282 | +108 | +52 |
| 50bb | +127 | +175 | +118 | +228 | +75 | +53 |
| 35bb | +103 | +162 | +114 | +167 | +55 | +52 |
| 25bb | +82 | +136 | +92 | +133 | +34 | +59 |
| 12bb | +54 | +85 | +39 | +55 | +17 | +53 |
| 6bb | +42 | +31 | +12 | +16 | +12 | +41 |

**Against the 8-minute dev strategies** (same harness, one seat against
five): +1.7 ± 0.2 bb/100 at 25bb (176x the iterations), +0.6 ± 0.1 at 12bb.
At short stacks most of the strategy is learned early.

**The play-time engine under the real rules** (`sixmax match`, 100,000
hands each; every decision legal):

| Opponents | 100bb stacks | Random stacks (6-150bb, some seats out) |
|---|---|---|
| random | +423 ± 42 bb/100, fallback 2.1% | +217 ± 23, fallback 4.9% |
| station | +594 ± 68, fallback 0% | +373 ± 31, fallback 0% |
| maniac | +188 ± 48, fallback 0% | +80 ± 24, fallback 1.7% |
| itself | | -1.5 ± 4.8, fallback 0.03% |

Fallbacks are hands the abstract game had already ended (random bots'
moves the tree maps to a fold or an all-in); in self-play they almost never
happen.

**Opening ranges** (`sixmax probe`, raise % first in, by combos):

| 6-max | UTG | BTN | SB |
|---|---|---|---|
| 100bb | 15.1 | 42.7 | 32.1 |
| 70bb | 13.1 | 41.3 | 26.9 |
| 50bb | 16.9 | 41.2 | 30.6 |
| 35bb | 19.2 | 38.0 | 40.1 |
| 25bb | 18.2 | 32.5 | 37.9 |
| 12bb | 10.4 | 26.7 | 48.8 |
| 6bb | 21.7 | 35.6 | 61.7 |

Things to know about how it plays:

- **Limping.** Outside the small blind the bots sometimes limp strong hands
  (100bb UTG: 3.2% of hands, e.g. KK 15%, TT 31%, KQs 45% of the time,
  against 15% raised); the final current strategy agrees, and limp and raise
  are worth almost exactly the same there. At 12bb it's a deliberate trap:
  AA limps 96-97% first in (raising it sits at the regret floor), and
  re-raises when someone raises behind. Players behind do attack limps
  (12bb MP: QQ raises 97%, 99 shoves 86%). Pluribus found limping
  unprofitable outside the small blind; here the abstract game doesn't
  punish it.
- **Small re-raises.** The preflop menu has one 3-bet size (pot), so a
  real min 3-bet (say 4bb against a 2.5bb open) is read as a pot-size one
  and the bots fold too often to it.

## Live solving

Turn and river decisions in a pot that's down to a bot and the human are
solved at play time instead of looked up in the table; that includes the
endgame with one bot left. The app sends the human's seat with each request
(`humanSeat`). Everything else stays on the table: preflop and the flop, pots
between bots, pots of three or more, and side pots. A solve that fails falls
back to the table, and the decision log says why.

- **The game solved:** the rest of the hand from the start of the current
  street, with the real board, stacks and pot, all 1,326 hands for each
  player, and the folded players' chips as dead money in the pot. A real bet
  that isn't on the menu is added to the tree. Menus (`LiveMenu`): river
  bets of 25/50/75/100/150% of the pot and pot raises, three a street; turn
  bets of 33% and 75% and pot raises, two a street, with river bets of 50% and
  100% inside the turn solve. All-in is always offered.
- **Solver** (`live/`, from the heads-up engine): full-width vectorized DCFR
  (α 1.5, β 0, γ 2). Turn solves run 150 iterations, walking their river
  subtrees on the GPU (`cuda/river.cu`, bit-identical to the CPU); river
  solves run 400 on the CPU. About 0.8 s on the turn and 0.5 s on the river
  at 100bb and 200bb (`sixmax livebench`). The app shows a thinking bar
  meanwhile.
- **Ranges:** each player's hands start out weighted by the table: the
  product, over their actions this hand, of the table's probability of the
  action they took (`Engine::table_ranges`). That's exact for the bot; for
  the human it's the hands the table would hold on their line. Nothing
  carries over from earlier hands. If no hand fits the human's line, every
  hand counts. On the river after a live turn, both ranges come from the turn
  solve's strategies.
- **Unsafe:** the solve takes the guessed ranges as given (no safe
  re-solving), with no hedges.
- Solves are cached per hand, keyed on the stacks, button, seats, board and
  actions, and are deterministic.

Checks: `cargo test --release -p sixmax_cfr live` covers payoffs with dead
money against brute force, river and turn solves converging (deterministic;
on the river within 3% of the pot, 10% in 4-chip pots), off-menu bets, the GPU matching
the CPU exactly, and turn best responses against an independent walk through
the rules engine. `tests/live_engine.rs` checks that range weights equal the
table's probabilities multiplied along the replayed hand, and that multiway,
bot-vs-bot and side-pot decisions stay on the table.

### Release test (2026-11-30 to 2026-12-01)

`sixmax releasetest` plays freeze-out matches as in the app: six seats at
100bb, blinds 1/2, a new match when seat 0 busts or one player holds every
chip. Seat 0 plays the table alone in the human's place; seats 1-5 solve
live against it. Each live decision is scored by its advantage over the
table, Σ (σ_live(a) − σ_table(a))·Q(a), where Q(a) is the exact value of
action a with both tables playing on (every river card, dead money and odd
chips; `score.rs`), averaged over seat 0's exact table range. Q agrees with an
independent walk through the rules engine's payouts to 6e-14 (805 values,
`tests/score_check.rs`), and a deliberately weak setting (1 iteration) scores
−94.7 ± 5.5 bb/100 against −107.7 ± 15.7 in chips. Seat 0's chips are the
cross-check.

The bar, fixed in advance: the score's 95% interval above zero, over a number
of hands fixed from a 20,000-hand calibration run (+7.5 ± 6.6, not counted)
to fit about a day.

| 400,000 hands, seed 2026, 20 hours | bb/100 (95%) |
|---|---|
| Score: live − table | **+9.51 ± 1.64** |
| The same, on seat 0's real hand | +8.10 ± 2.47 |
| Chips: what seat 0 lost | +6.22 ± 3.87 |

That's 191,577 live decisions (about one hand in two), with no errors; 27
had no exact range for seat 0 and were scored on its real hand. The score
held between +8 and +9.5 from the third hour on. **Passed:** live solving
ships, with no switch to turn it off.

```sh
cfr/box.sh ./target/release/sixmax livebench --run v1 --street turn --stack 200
cfr/box_bg.sh release-v1 ./target/release/sixmax releasetest --run v1 --hands 400000 --seed 2026 --tag release-v1
cfr/box.sh tail -n 3 '$SIXMAX_HOME/logs/release-test.log'     # a progress line every 10 minutes
```

`releasetest` also takes `--opp RUN[@SCALE]` (another table in seat 0,
scored; `@0.6` scales its bets after the flop) and `--opp-bot random|station|maniac` (chips
only, with `--table-only` for a control without live solving). `sixmax lbr`
puts a local best response in seat 0 and plays each deal against table-only
and live bots.

### Other tests (report only, 2026-12-01 to 12-02)

Not gates; run after the release test passed. bb/100, 95%.

| Seat 0 | Hands | Result |
|---|---|---|
| v1 betting 0.6× its sizes after the flop | 100,000 | score **+7.41 ± 3.30** (real hand +6.37 ± 4.70) |
| v1 betting 1.35× its sizes | 100,000 | score **+6.90 ± 3.32** (real hand +5.22 ± 5.01) |
| dev (8-minute 25bb run, playing 100bb stacks) | 100,000 | score **−9.02 ± 3.48** (real hand −5.61 ± 4.74) |
| random bot, chips: live / table alone | 50,000 | +285 ± 27 / +283 ± 27 |
| maniac, chips | 50,000 | +357 ± 36 / +348 ± 36 |
| calling station, chips | 20,000 | +591 ± 43 / +525 ± 36 |

Live solving keeps most of its edge against bet sizes off its menu. Against
dev it loses to the table: the range guess comes from v1's 100bb table, and a
25bb strategy at 100bb plays far from it, so the unsafe solve answers the
wrong range. That is the known risk of unsafe re-solving with the plain
guess; dev is an extreme case of it. The scripted bots are chips only and too
noisy to separate live from the table.

**Local best response** (`sixmax lbr`, 40,000 deals, the same deals against
both; LBR's side, range-scored, chips in brackets):

| LBR against | bb/100 (95%) |
|---|---|
| the table alone | +57.1 ± 7.7 (+62.5 ± 9.5) |
| live solving | +27.5 ± 8.0 (+30.1 ± 9.9) |
| live − table | **−29.6 ± 7.0** (−32.3 ± 8.2) |

Live solving halves what the exploiter wins. A real-rules match (20,000
hands, random stacks, live on) had all 144,838 decisions legal and 4,620 live
solves with no failures.

## Saved runs

Trained runs are too big for git, so each one is saved to a GitHub Release
tagged `strategy-RUN`, created at the commit whose code reads its files.

| Release | Run | Card groups | Notes |
|---|---|---|---|
| [`strategy-v1`](https://github.com/johnnyodonnell/6-max-poker-ai-engine/releases/tag/strategy-v1) | v1 | g200: 169/200/200/200 | served since 2026-11-30; checkpoints only on the box |

### What a release holds

| Asset | Restores to | Size (v1) | Needed for |
|---|---|---|---|
| `abstraction-ABS.tar.zst` | `data/ABS/` | 0.68 GB (7.7 GB unpacked) | serving: maps cards to card groups |
| `strategy-RUN.tar.zst` | `strategies/RUN/` | 1.99 GB (35.5 GB unpacked) | serving: every table size and depth |
| `checkpoint-RUN-DEPTH.ckpt.partNN` | `runs/RUN/DEPTH/solver.ckpt` | 15.4 GB, not saved | only to resume training a depth |
| `SHA256SUMS` | | | checksums of every original file |
| `release.env` | | | the run and card-group names, for the restore script |

A file over GitHub's 2 GiB asset limit goes up as `NAME.partNN` pieces,
which the restore script joins. The card groups must be saved with the
strategy: the strategy is indexed by them, and rebuilding them
(multithreaded k-means) isn't guaranteed to come out identical.

### Restoring

`release_restore.sh` downloads with `gh` (logged in), unpacks with `zstd`,
and verifies every file against `SHA256SUMS`. It never overwrites an
existing run or card-group directory. v1 needs about 46 GB free.

```sh
# on the box (into $SIXMAX_HOME); add --checkpoints for a release that has them
cfr/box.sh ./release_restore.sh strategy-v1
cfr/box.sh 'echo v1 > $SIXMAX_HOME/current_run && pm2 restart sixmax-engine'
```

On a fresh box (with Rust, Node + pm2, `gh` logged in, and `zstd`), first
put the code in place and build it, then restore, start the service once and
deploy the app:

```sh
cfr/sync_to_box.sh
cfr/box.sh cargo build --release -p sixmax
cfr/box.sh ./release_restore.sh strategy-v1
cfr/box.sh 'echo v1 > $SIXMAX_HOME/current_run && pm2 start pm2.config.cjs && pm2 save'
cfr/deploy_web.sh
```

The script also works on any other machine with `gh` and `zstd`, with
`SIXMAX_HOME` pointing at where the files should go. If the file formats
change in later code, build the release's commit to read them.

### Saving a new run

```sh
# on the box: RUN, its card groups, and the (pushed) commit whose code reads them
cfr/box_bg.sh release-v1 ./release_save.sh v1 g200 <commit-sha> --no-checkpoints
cfr/box.sh tail -f '$SIXMAX_HOME/logs/release-v1.log'
```

The card groups and strategy go up first, then, unless `--no-checkpoints`,
each depth's checkpoint (already zstd-compressed, so only split). v1's
checkpoints stay on the box: they only matter for training a depth further.
Add the release to the table above.
