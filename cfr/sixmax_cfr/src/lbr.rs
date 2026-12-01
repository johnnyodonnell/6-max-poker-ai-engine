//! Local best response (LBR; Lisý & Bowling 2017) for 6-max, adapted from
//! the heads-up engine: an exploiter that knows the bot's strategy and looks
//! for the bets the bot answers badly. Its win rate is a lower bound on how
//! exploitable the bot is, which matches against fixed opponents can't
//! measure.
//!
//! LBR sits in seat 0 (the human's seat, which live solving plays against).
//! Preflop and in pots of three or more it plays the table. After the flop
//! in a two-player pot it holds the bot's exact range (how likely each of
//! the 1,326 hands is to have played the hand so far, through the bot's own
//! decisions: its table, or its live solves) and takes the action worth the
//! most, assuming the hand is checked and called down after it unless the
//! bot folds right away:
//!
//! ```text
//! U(call)  = wp·pot − (1 − wp)·asked
//! U(bet a) = fp·pot + (1 − fp)·(wp′·(pot + a) − (1 − wp′)·(asked + a))
//! ```
//!
//! `wp` is LBR's showdown share against the range with every remaining board
//! card dealt, `fp` the bot's probability of folding to the bet, `wp′` the
//! share against the hands that don't fold. The pot includes the dead money
//! of players who folded.
//!
//! What LBR knows is the strategy, not the bot's luck: the bot translates
//! off-menu sizes at random (seeded per hand); on streets the bot plays from
//! its table, LBR's model averages over `model_seeds` independent draws of
//! that translation. On streets solved live, where every answer costs a
//! solve, it uses one draw, sampled by how well each explains the bot's
//! play before them.
//!
//! Scoring: chips (all-in run-outs at their expectation), and range-scored:
//! a showdown or all-in between LBR and the bot is worth LBR's expected
//! share against the bot's exact range (real draws), every remaining card
//! dealt. Same expectation, less luck.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use poker_core::allin_ev::{expected_stacks, is_runout};
use poker_core::cards::Card;
use poker_core::hand_eval::eval7;
use poker_core::rules::{Action, ActionType, HandAction, Phase, State, Street, SEATS};

use crate::engine::{state_at_street, Engine, HistAction, View};
use crate::live::showdown::{holes, H};
use crate::live::subgame::two_left;
use crate::live::{self, eligible};

/// A bet or raise size LBR considers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    /// The smallest legal bet or raise.
    Min,
    /// A fraction of the pot after calling (the menus' convention).
    Pot(f32),
    AllIn,
}

impl Size {
    pub fn parse(s: &str) -> Option<Size> {
        match s {
            "min" => Some(Size::Min),
            "allin" | "all-in" => Some(Size::AllIn),
            x => x.parse::<f32>().ok().filter(|f| *f > 0.0).map(Size::Pot),
        }
    }

    pub fn parse_list(s: &str) -> Option<Vec<Size>> {
        s.split(',').filter(|x| !x.trim().is_empty()).map(|x| Size::parse(x.trim())).collect()
    }

    pub fn label(&self) -> String {
        match self {
            Size::Min => "min".into(),
            Size::Pot(f) => format!("{f}"),
            Size::AllIn => "all-in".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LbrCfg {
    /// Streets LBR plays in two-player pots (index 0 = preflop); elsewhere
    /// it plays the table.
    pub streets: [bool; 4],
    /// Bet and raise sizes it considers where the bot plays from its table.
    pub sizes: Vec<Size>,
    /// The same where the bot solves live (each one costs the bot a solve).
    pub live_sizes: Vec<Size>,
    /// Draws of the bot's translation its model averages over.
    pub model_seeds: usize,
}

impl Default for LbrCfg {
    fn default() -> LbrCfg {
        LbrCfg {
            streets: [false, true, true, true],
            sizes: Size::parse_list("min,0.33,0.5,0.75,1,1.5,2,3,allin").unwrap(),
            live_sizes: Size::parse_list("min,0.5,1,2,allin").unwrap(),
            model_seeds: 8,
        }
    }
}

/// LBR's share of the pot (1 win, ½ tie, 0 loss) against each bot hand
/// (`holes()` order), averaged over every completion of `board` (flop or
/// later). Hands touching LBR's cards or the board get 0.
pub fn shares(me: [Card; 2], board: &[Card]) -> Vec<f64> {
    let hs = holes();
    let mut dead = 0u64;
    for &c in me.iter().chain(board) {
        dead |= 1 << c;
    }
    let rest: Vec<Card> = (0..52u8).filter(|&c| dead & (1 << c) == 0).collect();
    let mut win = vec![0f64; H];
    let mut cnt = vec![0u32; H];
    let mut full = [0u8; 5];
    full[..board.len()].copy_from_slice(board);
    let mut run = |full: &[Card; 5]| {
        let mut cards = [0u8; 7];
        cards[2..].copy_from_slice(full);
        cards[0] = me[0];
        cards[1] = me[1];
        let mine = eval7(&cards);
        let mut used = dead;
        for &c in full {
            used |= 1 << c;
        }
        for (h, &[a, b]) in hs.iter().enumerate() {
            if used & ((1 << a) | (1 << b)) != 0 {
                continue;
            }
            cards[0] = a;
            cards[1] = b;
            let theirs = eval7(&cards);
            win[h] += if mine > theirs {
                1.0
            } else if mine == theirs {
                0.5
            } else {
                0.0
            };
            cnt[h] += 1;
        }
    };
    match 5 - board.len() {
        0 => run(&full),
        1 => {
            for &r in &rest {
                full[4] = r;
                run(&full);
            }
        }
        2 => {
            for i in 0..rest.len() {
                for j in i + 1..rest.len() {
                    full[3] = rest[i];
                    full[4] = rest[j];
                    run(&full);
                }
            }
        }
        n => panic!("shares: {n} board cards to come"),
    }
    win.iter().zip(&cnt).map(|(&w, &n)| if n > 0 { w / n as f64 } else { 0.0 }).collect()
}

fn act_of(ha: &HandAction) -> Action {
    match ha.kind {
        ActionType::Bet | ActionType::Raise => Action::to(ha.kind, ha.to),
        k => Action::new(k),
    }
}

/// All chips in the middle (gathered pot plus every street bet).
fn pot_total(s: &State) -> i32 {
    s.pot + s.players.iter().map(|p| p.bet).sum::<i32>()
}

/// Model draw `j` of the translation for a hand whose real seed is `seed`:
/// an independent stream (LBR never sees the real draws).
fn model_seed(seed: u64, j: usize) -> u64 {
    let mut z = seed ^ 0x4C42_5221_D00D_F00D ^ (j as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The view of seat `seat` at `s` (its real cards), the human in seat 0.
fn view_of(s: &State, seat: usize, stacks: [i32; SEATS], seed: u64) -> View {
    View {
        bot: seat,
        button: s.button as usize,
        stacks,
        hole: [s.players[seat].hole[0], s.players[seat].hole[1]],
        board: s.community.clone(),
        actions: s.actions.iter().map(|a| HistAction { seat: a.seat, kind: a.kind, to: a.to }).collect(),
        seed,
        human: Some(0),
    }
}

/// One LBR decision, for the match's statistics.
#[derive(Clone, Debug)]
pub struct Pick {
    pub street: usize,
    /// "check", "call", "fold", "bet 0.5", "raise min", "all-in", ...
    pub label: String,
    /// For bets and raises: the bot's fold probability under LBR's model,
    /// and whether it really folded.
    pub fp: Option<f64>,
    pub folded: Option<bool>,
}

/// LBR's scratch for one hand.
struct HandCtx {
    rng: SmallRng,
    /// Showdown shares for the board length they were computed at.
    shares: Option<(usize, Vec<f64>)>,
    picks: Vec<Pick>,
    /// Decisions where no model draw explained the bot's play (LBR then used
    /// the bot's real draw).
    model_misses: usize,
}

/// One deal's result for LBR: chips, range-scored.
#[derive(Clone, Copy, Debug, Default)]
pub struct DealResult {
    pub chips: f64,
    pub scored: f64,
}

pub struct Lbr<'a> {
    /// The bot under test.
    pub bot: &'a Engine,
    /// Whether the bot solves live (against seat 0).
    pub live: bool,
    pub cfg: LbrCfg,
}

impl<'a> Lbr<'a> {
    /// Whether the bot in `seat` solves its decisions at `s`'s street live.
    fn live_at(&self, s: &State, seat: usize, stacks: [i32; SEATS], seed: u64) -> bool {
        if !self.live || s.players[seat].hole.len() < 2 {
            return false;
        }
        eligible(&view_of(s, seat, stacks, seed), s).is_some()
    }

    /// The bot's play at `s` (the bot in seat `s.to_act`) for every hand
    /// (option-major probabilities, `p[o * H + h]`) as it plays with
    /// translation seed `seed`: its live solve where it solves live, its
    /// table otherwise. Hands with zero weight in `w` may come back 0.
    fn bot_play_all(&self, s: &State, stacks: [i32; SEATS], seed: u64, w: &[f64]) -> Result<(Vec<Action>, Vec<f64>), String> {
        let seat = s.to_act as usize;
        if self.live_at(s, seat, stacks, seed) {
            let v = view_of(s, seat, stacks, seed);
            let seats = eligible(&v, s).unwrap();
            live::play_all(self.bot, &v, s, seats)
        } else {
            Ok(self.bot.table_play_all(s, stacks, seed, w))
        }
    }

    /// Each hand's likelihood of the bot in seat `bot` having taken its
    /// actions in `actions`, replayed from `init`, with translation seed
    /// `seed`: the product of its probabilities of each. Hands touching
    /// `dead` get 0. Under a translation draw other than the bot's real one,
    /// a real action can be impossible: every hand's likelihood is then 0;
    /// with the real draw (`real`), that is an error.
    #[allow(clippy::too_many_arguments)]
    fn range_with(&self, init: &State, actions: &[HandAction], bot: usize, stacks: [i32; SEATS], seed: u64, dead: &[Card], real: bool) -> Result<Vec<f64>, String> {
        let hs = holes();
        let mut w: Vec<f64> = hs.iter().map(|&[a, b]| if dead.contains(&a) || dead.contains(&b) { 0.0 } else { 1.0 }).collect();
        let mut s = init.clone();
        for ha in actions {
            while s.phase == Phase::StreetComplete {
                s.advance_street();
            }
            if ha.seat == bot {
                for (h, x) in w.iter_mut().enumerate() {
                    let [a, b] = hs[h];
                    if s.community.contains(&a) || s.community.contains(&b) {
                        *x = 0.0;
                    }
                }
                let (opts, p) = self.bot_play_all(&s, stacks, seed, &w)?;
                let took: Vec<usize> = (0..opts.len())
                    .filter(|&o| {
                        let mut t = s.clone();
                        t.apply(opts[o]);
                        let r = t.actions.last().unwrap();
                        (r.kind, r.to) == (ha.kind, ha.to)
                    })
                    .collect();
                if took.is_empty() {
                    if real {
                        return Err(format!("the bot's {:?} to {} is not among its options {opts:?}", ha.kind, ha.to));
                    }
                    return Ok(vec![0.0; H]);
                }
                for (h, x) in w.iter_mut().enumerate() {
                    if *x != 0.0 {
                        *x *= took.iter().map(|&o| p[o * H + h]).sum::<f64>();
                    }
                }
            }
            s.apply(act_of(ha));
        }
        Ok(w)
    }

    fn shares_at(&self, ctx: &mut HandCtx, me: [Card; 2], board: &[Card]) -> Vec<f64> {
        if let Some((n, sh)) = &ctx.shares {
            if *n == board.len() {
                return sh.clone();
            }
        }
        let sh = shares(me, board);
        ctx.shares = Some((board.len(), sh.clone()));
        sh
    }

    /// The real action a size becomes at `s` (None if no raise is legal).
    pub fn real(size: Size, s: &State) -> Option<Action> {
        let l = s.legal()?;
        if !l.can_raise {
            return None;
        }
        let me = &s.players[s.to_act as usize];
        let to = match size {
            Size::AllIn => return Some(Action::new(ActionType::AllIn)),
            Size::Min => l.min_raise_to,
            Size::Pot(f) => {
                let pac = pot_total(s) + (s.current_bet - me.bet);
                ((s.current_bet as f64 + f as f64 * pac as f64).round() as i32).clamp(l.min_raise_to, l.max_raise_to)
            }
        };
        Some(if to >= l.max_raise_to {
            Action::new(ActionType::AllIn)
        } else {
            Action::to(if l.opening { ActionType::Bet } else { ActionType::Raise }, to)
        })
    }

    /// Index of the first action on a street the bot in `bot` solved live
    /// this hand (or the end).
    fn first_live(&self, init: &State, actions: &[HandAction], bot: usize, stacks: [i32; SEATS], seed: u64) -> usize {
        for street in [Street::Turn, Street::River] {
            let k = actions.iter().position(|a| a.street == street).unwrap_or(actions.len());
            if k == actions.len() {
                break;
            }
            // Who is in the hand at the street's start doesn't depend on the
            // cards, so the replay can deal any board.
            let v = View { bot, button: init.button as usize, stacks, hole: [init.players[bot].hole[0], init.players[bot].hole[1]], board: Vec::new(), actions: actions.iter().map(|a| HistAction { seat: a.seat, kind: a.kind, to: a.to }).collect(), seed, human: Some(0) };
            // Two players from the street's start, LBR one of them: live.
            if let Ok(st) = state_at_street(&v, k, street) {
                if self.live && two_left(&st).is_some_and(|x| x.contains(&0) && x.contains(&bot)) {
                    return k;
                }
            }
        }
        actions.len()
    }

    /// LBR's action at `s` (its turn, seat 0): the table where LBR doesn't
    /// play; `table_rng` draws the table's choices there.
    fn act(&self, s: &State, init: &State, stacks: [i32; SEATS], seed: u64, ctx: &mut HandCtx, table_rng: &mut SmallRng) -> Result<Action, String> {
        let me = 0usize;
        let st = s.street as usize;
        let pair = two_left(s);
        let mine = pair.is_some_and(|p| p.contains(&me)) && self.cfg.streets[st];
        if !mine {
            let v = view_of(s, me, stacks, seed);
            return Ok(self.bot.table_decide(&v, s, table_rng)?.action);
        }
        let [a, b] = pair.unwrap();
        let bot = if a == me { b } else { a };
        let legal = s.legal().ok_or("no legal actions")?;
        let passive = Action::new(if legal.can_check { ActionType::Check } else { ActionType::Call });
        let passive_label = if legal.can_check { "check" } else { "call" };
        let hole = [s.players[me].hole[0], s.players[me].hole[1]];
        let mut dead = s.community.clone();
        dead.extend_from_slice(&hole);
        // Will the bot answer a bet here with a live solve?
        let live = self.live && matches!(s.street, Street::Turn | Street::River) && {
            let k = s.actions.iter().position(|x| x.street == s.street).unwrap_or(s.actions.len());
            let v = view_of(s, bot, stacks, seed);
            state_at_street(&v, k, s.street).ok().and_then(|t| two_left(&t)).is_some_and(|x| x == pair.unwrap())
        };

        // The model: draws of the bot's translation, and its range under each.
        let draws: Vec<u64> = (0..self.cfg.model_seeds.max(1)).map(|j| model_seed(seed, j)).collect();
        let (mut keys, mut ranges): (Vec<u64>, Vec<Vec<f64>>) = if !live {
            let r = draws.iter().map(|&k| self.range_with(init, &s.actions, bot, stacks, k, &dead, false)).collect::<Result<Vec<_>, _>>()?;
            (draws, r)
        } else {
            // One draw (each answer costs a live solve), sampled by how well
            // each explains the bot's play before the live streets.
            let k0 = self.first_live(init, &s.actions, bot, stacks, seed);
            let fit = draws
                .iter()
                .map(|&k| self.range_with(init, &s.actions[..k0], bot, stacks, k, &dead, false).map(|w| w.iter().sum::<f64>()))
                .collect::<Result<Vec<f64>, _>>()?;
            let total: f64 = fit.iter().sum();
            let mut keys = Vec::new();
            if total > 0.0 {
                let mut x = ctx.rng.gen::<f64>() * total;
                let mut pick = fit.iter().rposition(|&f| f > 0.0).unwrap();
                for (i, &f) in fit.iter().enumerate() {
                    if x < f {
                        pick = i;
                        break;
                    }
                    x -= f;
                }
                keys.push(draws[pick]);
            }
            let r = keys.iter().map(|&k| self.range_with(init, &s.actions, bot, stacks, k, &dead, false)).collect::<Result<Vec<_>, _>>()?;
            (keys, r)
        };
        let mut mass: f64 = ranges.iter().map(|r| r.iter().sum::<f64>()).sum();
        if mass <= 0.0 {
            // No draw explains the bot's play: use its real one.
            ctx.model_misses += 1;
            keys = vec![seed];
            ranges = vec![self.range_with(init, &s.actions, bot, stacks, seed, &dead, true)?];
            mass = ranges[0].iter().sum();
            if mass <= 0.0 {
                return Err("the bot's range is empty under its own strategy".into());
            }
        }

        let sh = self.shares_at(ctx, hole, &s.community);
        let wp: f64 = ranges.iter().map(|r| r.iter().zip(&sh).map(|(w, x)| w * x).sum::<f64>()).sum::<f64>() / mass;
        let pot = pot_total(s);
        let asked = legal.to_call;
        // Calling all-in for less: the part of the bot's bet LBR can't match
        // goes back.
        let unmatched = (s.current_bet - s.players[me].bet - asked).max(0);
        let u_pass = wp * (pot - unmatched) as f64 - (1.0 - wp) * asked as f64;
        let mut best = (u_pass, passive, passive_label.to_string(), None::<f64>);

        let sizes = if live { &self.cfg.live_sizes } else { &self.cfg.sizes };
        let mut seen: Vec<Action> = Vec::new();
        for &size in sizes {
            let Some(a) = Self::real(size, s) else { continue };
            if seen.contains(&a) {
                continue;
            }
            seen.push(a);
            let mut s2 = s.clone();
            s2.apply(a);
            if s2.phase != Phase::Betting || s2.to_act as usize != bot {
                continue;
            }
            // What the bot can match of the bet (the rest would go back).
            let to = s2.players[me].bet.min(s2.players[bot].bet + s2.players[bot].stack);
            let add = (to - s.current_bet) as f64;
            let (mut fold, mut keep, mut keep_wp) = (0f64, 0f64, 0f64);
            for (&k, r) in keys.iter().zip(&ranges) {
                let (opts, p) = self.bot_play_all(&s2, stacks, k, r)?;
                let fi = opts.iter().position(|x| x.kind == ActionType::Fold);
                for h in 0..H {
                    if r[h] == 0.0 {
                        continue;
                    }
                    let f = fi.map_or(0.0, |i| p[i * H + h]);
                    fold += r[h] * f;
                    keep += r[h] * (1.0 - f);
                    keep_wp += r[h] * (1.0 - f) * sh[h];
                }
            }
            let fp = fold / mass;
            let wp2 = if keep > 0.0 { keep_wp / keep } else { 0.0 };
            let u = fp * pot as f64 + (1.0 - fp) * (wp2 * (pot as f64 + add) - (1.0 - wp2) * (asked as f64 + add));
            if u > best.0 {
                let label = match a.kind {
                    ActionType::AllIn => "all-in".to_string(),
                    _ => format!("{} {}", if legal.opening { "bet" } else { "raise" }, size.label()),
                };
                best = (u, a, label, Some(fp));
            }
        }
        let (action, label, fp) = if best.0 <= 0.0 && legal.can_fold { (Action::new(ActionType::Fold), "fold".to_string(), None) } else { (best.1, best.2, best.3) };
        ctx.picks.push(Pick { street: st, label, fp, folded: None });
        Ok(action)
    }

    /// LBR's expected result (chips) at a showdown or all-in with the bot in
    /// seat `bot`: its share against the bot's exact range (real draws),
    /// every remaining board card dealt, with the dead money (odd chips
    /// aside).
    fn range_score(&self, s: &State, init: &State, bot: usize, stacks: [i32; SEATS], seed: u64, ctx: &mut HandCtx) -> Result<f64, String> {
        let me = 0usize;
        let hole = [s.players[me].hole[0], s.players[me].hole[1]];
        let mut dead_cards = s.community.clone();
        dead_cards.extend_from_slice(&hole);
        let pi = self.range_with(init, &s.actions, bot, stacks, seed, &dead_cards, true)?;
        let mass: f64 = pi.iter().sum();
        if mass <= 0.0 {
            return Err("the bot's range is empty at the showdown".into());
        }
        let sh = self.shares_at(ctx, hole, &s.community);
        let e = pi.iter().zip(&sh).map(|(w, x)| w * x).sum::<f64>() / mass;
        let m = s.players[me].commit.min(s.players[bot].commit) as f64;
        let dead = (s.players.iter().map(|p| p.commit).sum::<i32>() - s.players[me].commit - s.players[bot].commit) as f64;
        // Win m + dead, lose m, tie dead/2.
        Ok((m + dead / 2.0) * (2.0 * e - 1.0) + dead / 2.0)
    }

    /// One play of a deal: LBR in seat 0, the bot in seats 1-5, 100bb
    /// stacks (`stack` chips each), the button at `button`, the deck `deck`,
    /// the bots' draws from `pseed`. LBR's chips (run-outs at their
    /// expectation) and range-scored result, its picks, model misses.
    pub fn play(&self, deck: &[Card], button: usize, stack: i32, pseed: u64) -> Result<(DealResult, Vec<Pick>, usize), String> {
        let mut rng = SmallRng::seed_from_u64(pseed);
        let mut table_rng = SmallRng::seed_from_u64(pseed ^ 0x7AB1E);
        let mut ctx = HandCtx { rng: SmallRng::seed_from_u64(pseed ^ 0x4C42_5200), shares: None, picks: Vec::new(), model_misses: 0 };
        let stacks = [stack; SEATS];
        let mut s = State::new_table(stacks, None);
        s.button = ((button + SEATS - 1) % SEATS) as i32;
        s.start_hand(deck.to_vec());
        let init = s.clone();
        let mut scored: Option<f64> = None;
        loop {
            match s.phase {
                Phase::Betting => {
                    let seat = s.to_act as usize;
                    let action = if seat == 0 {
                        self.act(&s, &init, stacks, pseed, &mut ctx, &mut table_rng)?
                    } else {
                        let v = view_of(&s, seat, stacks, pseed);
                        let d = self.bot.decide_mode(&v, &mut rng, self.live)?;
                        if let Some(p) = ctx.picks.last_mut() {
                            if p.fp.is_some() && p.folded.is_none() && two_left(&s).is_some_and(|x| x.contains(&0)) {
                                p.folded = Some(d.action.kind == ActionType::Fold);
                            }
                        }
                        d.action
                    };
                    s.apply(action);
                }
                Phase::StreetComplete => {
                    let pair = two_left(&s).filter(|p| p.contains(&0));
                    if is_runout(&s) {
                        let ev = expected_stacks(&s, &mut rng);
                        let chips = ev[0] - stacks[0] as f64;
                        // Preflop all-ins (the table's, LBR plays after the
                        // flop) keep their expected chips.
                        let sc = match pair {
                            Some([a, b]) if s.community.len() >= 3 => self.range_score(&s, &init, if a == 0 { b } else { a }, stacks, pseed, &mut ctx)?,
                            _ => chips,
                        };
                        return Ok((DealResult { chips, scored: sc }, ctx.picks, ctx.model_misses));
                    }
                    if let (Some([a, b]), Street::River) = (pair, s.street) {
                        scored = Some(self.range_score(&s, &init, if a == 0 { b } else { a }, stacks, pseed, &mut ctx)?);
                    }
                    s.advance_street();
                }
                Phase::HandOver | Phase::MatchOver => {
                    let chips = (s.players[0].stack - stacks[0]) as f64;
                    return Ok((DealResult { chips, scored: scored.unwrap_or(chips) }, ctx.picks, ctx.model_misses));
                }
                Phase::Waiting => unreachable!(),
            }
        }
    }
}

/// The deck and button of deal `d` (seeded): the same deals for every bot.
pub fn deal(seed: u64, d: usize) -> (Vec<Card>, usize, u64) {
    let mut rng = SmallRng::seed_from_u64(seed ^ (d as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut deck: Vec<Card> = (0..52).collect();
    for i in (1..52).rev() {
        deck.swap(i, rng.gen_range(0..=i));
    }
    let button = rng.gen_range(0..SEATS);
    (deck, button, rng.gen())
}

#[cfg(test)]
mod tests {
    use super::*;
    use poker_core::cards::parse;
    use poker_core::equity::equity;

    fn cards(s: &str) -> Vec<Card> {
        s.split_whitespace().map(|x| parse(x).unwrap()).collect()
    }

    /// Exact shares against single hands agree with the Monte Carlo equity
    /// on the flop, the turn and the river.
    #[test]
    fn shares_match_monte_carlo_equity() {
        let mut rng = SmallRng::seed_from_u64(3);
        let me = [parse("Ah").unwrap(), parse("Kh").unwrap()];
        for board in ["Qh 7d 2c", "Qh 7d 2c 9h", "Qh 7d 2c 9h 3s"] {
            let b = cards(board);
            let sh = shares(me, &b);
            for opp in ["Qs Qc", "7h 6h", "Ad Kd", "2d 2h"] {
                let o = cards(opp);
                let h = crate::live::showdown::hand([o[0], o[1]]);
                let mc = equity(&me, &[&o], &b, &[], 40_000, &mut rng);
                assert!((sh[h] - mc).abs() < 0.01, "{board} vs {opp}: exact {} mc {mc}", sh[h]);
            }
        }
    }

    #[test]
    fn sizes_parse_and_become_legal_actions() {
        assert_eq!(Size::parse_list("min,0.5,allin").unwrap(), vec![Size::Min, Size::Pot(0.5), Size::AllIn]);
        assert!(Size::parse_list("min,x").is_none());
        let mut s = State::new_table([200; SEATS], None);
        s.start_hand((0..52).collect());
        // UTG to act: 2 to match; pot after calling = 5.
        assert_eq!(Lbr::real(Size::Min, &s), Some(Action::to(ActionType::Raise, 4)));
        assert_eq!(Lbr::real(Size::Pot(1.0), &s), Some(Action::to(ActionType::Raise, 7)));
        assert_eq!(Lbr::real(Size::Pot(100.0), &s), Some(Action::new(ActionType::AllIn)));
    }
}
