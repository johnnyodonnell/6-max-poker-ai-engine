//! Advantage scoring: how much better live solving plays than the table,
//! measured decision by decision instead of from the hands' outcomes
//! (adapted from the heads-up engine).
//!
//! At a live decision the pot has two players left: the bot and its
//! opponent (the human's seat; in tests a table plays it). Both players'
//! strategies are known exactly: the live solve's probabilities, the table's
//! (`Engine::table_play_all`, what the bot would have played instead) and the
//! opponent's table. So the bot's *advantage* over its table at that
//! decision is
//!
//! ```text
//! A = Σ_a (σ_live(a) − σ_table(a)) · Q(a)
//! ```
//!
//! where `Q(a)` is what the bot expects to win if it takes real action `a`
//! and both players play their tables from there on. Summed over a hand's
//! live decisions, this has exactly the same expectation as the bot's
//! result playing live minus its result playing the table, against this
//! opponent, from the same start (the performance difference lemma, Kakade &
//! Langford 2002), without the luck of the cards still to come, the
//! opponent's hand or the sampled actions.
//!
//! - **Range** (`g`): the opponent's hand weighted by its exact range (its
//!   table's probabilities of the actions it took, `Engine::table_ranges`).
//! - **Real hand** (`full`): its actual hand instead. Noisier; both are
//!   unbiased, so they must agree.
//!
//! `Q` is exact: the real game below the decision is walked with both
//! tables' real decisions (translation, rounding and fallback as in play),
//! every card dealt, showdowns and all-in run-outs settled with the dead
//! money of the players who folded earlier.

use poker_core::allin_ev::is_runout;
use poker_core::cards::Card;
use poker_core::hand_eval::eval7;
use poker_core::rules::{Action, ActionType, Phase, State, Status, Street, SEATS};

use crate::engine::{Engine, HistAction, View};
use crate::live::showdown::{hand, holes, H};

/// What scoring found at one or more of the bot's decisions, in chips.
#[derive(Clone, Copy, Debug, Default)]
pub struct Adv {
    /// Advantage over the table against the opponent's exact range.
    pub g: f64,
    /// The same against the opponent's real hand.
    pub full: f64,
    /// Decisions scored.
    pub decisions: u32,
    /// Of those, how many had no exact opponent range (its table couldn't
    /// follow the hand); `g` used the real hand there.
    pub no_range: u32,
    /// Decisions where the opponent's real hand had zero weight in its exact
    /// range (should never happen).
    pub range_misses: u32,
}

impl std::ops::AddAssign for Adv {
    fn add_assign(&mut self, o: Adv) {
        self.g += o.g;
        self.full += o.full;
        self.decisions += o.decisions;
        self.no_range += o.no_range;
        self.range_misses += o.range_misses;
    }
}

/// Both tables playing out a hand from a real state, for the bot in `seat`
/// holding `hole` against `opp_seat`.
pub struct Scorer<'a> {
    /// The bot's table (its engine played without live solving).
    pub me: &'a Engine,
    /// The opponent's table.
    pub opp: &'a Engine,
    pub seat: usize,
    pub opp_seat: usize,
    pub hole: [Card; 2],
    /// The hand's starting stacks and seed (as in the bots' views).
    pub stacks: [i32; SEATS],
    pub seed: u64,
}

fn strength(hole: [Card; 2], board: &[Card]) -> u32 {
    let mut c = [0u8; 7];
    c[0] = hole[0];
    c[1] = hole[1];
    c[2..2 + board.len()].copy_from_slice(board);
    eval7(&c[..2 + board.len()])
}

impl Scorer<'_> {
    /// Σ_h w[h] × the bot's chips won from `s` on (its share of the pot minus
    /// everything it put in), both players playing their tables and the
    /// opponent holding hand `h` (`holes()` order). `w` must be 0 on hands
    /// touching the bot's cards or the board.
    pub fn value(&self, s: &State, w: &[f64]) -> f64 {
        match s.phase {
            Phase::Betting => {
                let seat = s.to_act as usize;
                let mine = seat == self.seat;
                let (opts, p) = if mine {
                    let mut one = vec![0f64; H];
                    one[hand(self.hole)] = 1.0;
                    self.me.table_play_all(s, self.stacks, self.seed, &one)
                } else {
                    self.opp.table_play_all(s, self.stacks, self.seed, w)
                };
                let mut v = 0.0;
                for (o, &a) in opts.iter().enumerate() {
                    let row = &p[o * H..(o + 1) * H];
                    let w2: Vec<f64> = if mine {
                        let q = row[hand(self.hole)];
                        if q == 0.0 {
                            continue;
                        }
                        w.iter().map(|x| x * q).collect()
                    } else {
                        w.iter().zip(row).map(|(x, q)| x * q).collect()
                    };
                    if w2.iter().all(|&x| x == 0.0) {
                        continue;
                    }
                    let mut t = s.clone();
                    t.apply(a);
                    v += self.value(&t, &w2);
                }
                v
            }
            Phase::StreetComplete => self.street_end(s, w),
            p => panic!("scoring reached {p:?}"),
        }
    }

    /// Betting on the street is over: a fold, a showdown, an all-in run-out,
    /// or the next street's card.
    fn street_end(&self, s: &State, w: &[f64]) -> f64 {
        let me = &s.players[self.seat];
        let op = &s.players[self.opp_seat];
        let dead = s.players.iter().map(|p| p.commit).sum::<i32>() - me.commit - op.commit;
        let total: f64 = w.iter().sum();
        if me.status == Status::Folded {
            return -(me.commit as f64) * total;
        }
        if op.status == Status::Folded {
            return (op.commit + dead) as f64 * total;
        }
        let m = me.commit.min(op.commit) as f64;
        // All the dead money is in the main pot (both players matched every
        // bet up to the folds). Win: m + dead; lose: −m; tie: half the dead
        // money, the odd chip to the first winner left of the button (as
        // `poker_core::rules::award_pots`).
        let odd = dead % 2 == 1 && {
            let order = |i: usize| (i as i32 - s.button - 1).rem_euclid(SEATS as i32);
            order(self.seat) < order(self.opp_seat)
        };
        let tie = (dead / 2) as f64 + if odd { 1.0 } else { 0.0 };
        let settle = |[win, lose, ties]: [f64; 3]| win * (m + dead as f64) - lose * m + ties * tie;
        if s.street == Street::River {
            return settle(self.showdown(&s.community, w));
        }
        if is_runout(s) {
            return settle(self.runout(&s.community, w));
        }
        assert!(s.community.len() >= 3, "scoring deals no flop");
        // Each opponent hand meets the cards outside both hands and the board.
        let n = (52 - 4 - s.community.len()) as f64;
        let mut v = 0.0;
        for c in 0..52u8 {
            if self.hole.contains(&c) || s.community.contains(&c) {
                continue;
            }
            let w2: Vec<f64> = holes().iter().zip(w).map(|(&[a, b], &x)| if a == c || b == c { 0.0 } else { x / n }).collect();
            if w2.iter().all(|&x| x == 0.0) {
                continue;
            }
            let mut t = s.clone();
            t.deck.retain(|&x| x != c);
            t.deck.push(c);
            t.advance_street();
            v += self.value(&t, &w2);
        }
        v
    }

    /// The opponent weight the bot beats, loses to and ties on a complete
    /// board.
    fn showdown(&self, board: &[Card], w: &[f64]) -> [f64; 3] {
        let mine = strength(self.hole, board);
        let mut v = [0.0; 3];
        for (h, &x) in w.iter().enumerate() {
            if x != 0.0 {
                let theirs = strength(holes()[h], board);
                v[if mine > theirs {
                    0
                } else if mine < theirs {
                    1
                } else {
                    2
                }] += x;
            }
        }
        v
    }

    /// The same averaged over every run-out of the board (each opponent hand
    /// over the cards it leaves).
    fn runout(&self, board: &[Card], w: &[f64]) -> [f64; 3] {
        let free: Vec<Card> = (0..52u8).filter(|c| !self.hole.contains(c) && !board.contains(c)).collect();
        let need = 5 - board.len();
        let left = (52 - 4 - board.len()) as f64;
        let mut v = [0.0; 3];
        let mut add = |cards: &[Card], per: f64| {
            let mut b = board.to_vec();
            b.extend_from_slice(cards);
            let w2: Vec<f64> = holes().iter().zip(w).map(|(&[a, x], &y)| if cards.contains(&a) || cards.contains(&x) { 0.0 } else { y / per }).collect();
            let r = self.showdown(&b, &w2);
            for k in 0..3 {
                v[k] += r[k];
            }
        };
        match need {
            1 => free.iter().for_each(|&c| add(&[c], left)),
            2 => {
                let pairs = left * (left - 1.0) / 2.0;
                for i in 0..free.len() {
                    for j in i + 1..free.len() {
                        add(&[free[i], free[j]], pairs);
                    }
                }
            }
            _ => panic!("scoring runs out the turn or the flop only"),
        }
        v
    }
}

/// The resulting (kind, to) of a real action at `s`.
fn record(s: &State, a: Action) -> (ActionType, i32) {
    let mut t = s.clone();
    t.apply(a);
    let r = t.actions.last().expect("applied");
    (r.kind, r.to)
}

/// The advantage of the bot (`seat`, to act at `s`) over its table at this
/// decision against `opp_seat`, where it sampled from `dist`:
/// Σ_a (σ(a) − σ_table(a)) × Q(a), against the opponent's exact range and
/// against its real hand. `me` is the bot's engine (its table is what the
/// advantage is over), `opp` the opponent's (a table). `opp_exact` says the
/// opponent played every decision of the hand from its table (no
/// fallback), so its table range is exact.
#[allow(clippy::too_many_arguments)]
pub fn advantage(me: &Engine, opp: &Engine, s: &State, seat: usize, opp_seat: usize, stacks: [i32; SEATS], seed: u64, dist: &[(Action, f64)], opp_exact: bool) -> Adv {
    let hole = [s.players[seat].hole[0], s.players[seat].hole[1]];
    let opp_hole = [s.players[opp_seat].hole[0], s.players[opp_seat].hole[1]];
    let sc = Scorer { me, opp, seat, opp_seat, hole, stacks, seed };
    let mut one = vec![0f64; H];
    one[hand(hole)] = 1.0;
    let (opts, p) = me.table_play_all(s, stacks, seed, &one);

    // Both distributions over the real actions they lead to.
    let mut rows: Vec<((ActionType, i32), Action, f64, f64)> = Vec::new();
    let live_total: f64 = dist.iter().map(|x| x.1).sum();
    let table_total: f64 = (0..opts.len()).map(|o| p[o * H + hand(hole)]).sum();
    let mut put = |a: Action, live: f64, table: f64| {
        let r = record(s, a);
        match rows.iter_mut().find(|x| x.0 == r) {
            Some(x) => {
                x.2 += live;
                x.3 += table;
            }
            None => rows.push((r, a, live, table)),
        }
    };
    for &(a, x) in dist {
        put(a, x / live_total, 0.0);
    }
    for (o, &a) in opts.iter().enumerate() {
        put(a, 0.0, p[o * H + hand(hole)] / table_total);
    }

    // The opponent's exact range: its table's likelihood of its actions.
    let range: Option<Vec<f64>> = opp_exact.then(|| {
        let v = View {
            bot: opp_seat,
            button: s.button as usize,
            stacks,
            hole: opp_hole,
            board: s.community.clone(),
            actions: s.actions.iter().map(|a| HistAction { seat: a.seat, kind: a.kind, to: a.to }).collect(),
            seed,
            human: None,
        };
        let pair = if seat < opp_seat { [seat, opp_seat] } else { [opp_seat, seat] };
        let q = pair.iter().position(|&x| x == opp_seat).unwrap();
        let r = opp.table_ranges(&v, s.actions.len(), pair).ok()?;
        let hs = holes();
        Some(
            r[q].iter()
                .enumerate()
                .map(|(h, &x)| {
                    let [a, b] = hs[h];
                    if hole.contains(&a) || hole.contains(&b) || s.community.contains(&a) || s.community.contains(&b) {
                        0.0
                    } else {
                        x as f64
                    }
                })
                .collect(),
        )
    })
    .flatten();
    let mut real = vec![0f64; H];
    real[hand(opp_hole)] = 1.0;
    let mut adv = Adv { decisions: 1, ..Adv::default() };
    let range_total = range.as_ref().map(|r| r.iter().sum::<f64>()).unwrap_or(0.0);
    match &range {
        Some(r) if r[hand(opp_hole)] == 0.0 => adv.range_misses = 1,
        None => adv.no_range = 1,
        _ => {}
    }
    for &(_, a, live, table) in &rows {
        let d = live - table;
        if d.abs() < 1e-12 {
            continue;
        }
        let mut t = s.clone();
        t.apply(a);
        let q_full = sc.value(&t, &real);
        adv.full += d * q_full;
        adv.g += d * match &range {
            Some(r) if range_total > 0.0 => sc.value(&t, r) / range_total,
            _ => q_full,
        };
    }
    adv
}
