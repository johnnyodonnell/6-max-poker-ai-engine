//! Live solving: at a turn or river decision in a two-player pot against
//! the human, solve the rest of the hand from the start of the current
//! street instead of looking the decision up in the table. Adapted from the
//! heads-up engine's live solver.
//!
//! - The subgame (`subgame`) has the real pot, stacks and bet sizes: the
//!   street's real actions are in the tree as they happened, so nothing is
//!   translated or rounded, and every hand is exact (no card groups). The
//!   chips of players who folded earlier are dead money for the pot's winner.
//! - Each player's range at the root is how likely each of the 1,326 hands
//!   is to have played the hand this way: from the table on streets the
//!   table played (`Engine::table_ranges`, the plain guess: no hedges), from
//!   the turn solve on the river after a live turn. If the guess leaves no
//!   hand at all (a line the table never takes), the solve takes every hand
//!   the board allows.
//! - The bot's own earlier actions on this street are frozen to the strategy
//!   it actually played (kept per hand), so its range stays consistent. The
//!   opponent's are free.
//! - Unsafe re-solving: the opponent's estimated range is taken as given.
//! - Solves are deterministic (fixed iterations, ordered sums), so anything
//!   missing from the per-hand cache is recomputed exactly.

pub mod gpu;
pub mod showdown;
pub mod solver;
pub mod subgame;

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rand::rngs::SmallRng;
use rand::Rng;
use serde::Serialize;

use poker_core::rules::{Action, ActionType, HandAction, State, Street};

use crate::engine::{action_label, state_at_street, Debug, Decision, Engine, HistAction, Opt, View};
use crate::menu::LiveMenu;
use showdown::{hand, mask, H};
use solver::Solver;
use subgame::{two_left, Kind, Subgame};

#[derive(Clone, Debug)]
pub struct LiveCfg {
    pub river_iters: u32,
    pub turn_iters: u32,
    /// Solve the 48 river cards of a turn solve in parallel.
    pub parallel: bool,
    /// The turn's menu in turn solves.
    pub turn_menu: LiveMenu,
    /// The river's menu inside turn solves (48 copies of it, so lean).
    pub river_in_turn: LiveMenu,
    /// Walk turn solves' river subtrees on the GPU when there is one (`gpu`;
    /// same results).
    pub gpu: bool,
    /// At most this many turn solves on the GPU at once, process-wide; the
    /// rest run on the CPU.
    pub gpu_slots: usize,
}

impl Default for LiveCfg {
    fn default() -> LiveCfg {
        LiveCfg {
            // The heads-up engine's fast settings: ~0.5 s per river solve,
            // ~1 s per turn solve with the GPU.
            river_iters: 400,
            turn_iters: 150,
            parallel: true,
            turn_menu: LiveMenu::turn_by_name("medium").unwrap(),
            river_in_turn: LiveMenu::river_in_turn(),
            gpu: true,
            gpu_slots: 4,
        }
    }
}

/// What a decision's live solving did (in the debug output).
#[derive(Clone, Debug, Default, Serialize)]
pub struct LiveDebug {
    pub street: String,
    /// Solves run for this decision (more than one when earlier solves of
    /// the hand had to be recomputed), and their total time.
    pub solves: u32,
    pub ms: u64,
    pub iterations: u32,
    pub decision_nodes: usize,
    /// Of the solve this decision used, in % of the pot at its root.
    pub exploitability_pct: f64,
    /// Root range sizes, in hand combos (out of 1,326): the bot's range
    /// (each hand weighted by how often it plays this way), and the
    /// effective number of hands in the opponent's estimated range.
    pub bot_range: f64,
    pub opp_range: f64,
    /// The opponent's guessed range was empty (any hand taken instead).
    pub empty_guess: bool,
    /// Chips of players who folded earlier, in the pot.
    pub dead: i32,
    /// Solves run on the GPU (of `solves`).
    pub gpu_solves: u32,
}

/// A finished solve: the tree and the average strategy at its current-street
/// decision nodes.
pub struct Solved {
    pub g: Subgame,
    pub strat: HashMap<u32, Vec<f32>>,
    /// Root ranges per player (`g.seats` order).
    pub ranges: [Vec<f32>; 2],
    pub iterations: u32,
    pub ms: u64,
    pub exploitability: f64,
    pub empty_guess: bool,
}

type HandKey = (u64, usize);
/// (street, real actions on the street, hash of everything the solve
/// depends on). The hash makes the cache content-addressed: hands that
/// share a seed never reuse each other's solves.
type SolveKey = (usize, usize, u64);

/// FNV-1a over the stacks, button, bot, human, board up to `street` and the
/// actions up to `upto`.
fn solve_hash(v: &View, street: Street, upto: usize, cfg: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for &st in &v.stacks {
        eat(st as u64);
    }
    eat(v.button as u64);
    eat(v.bot as u64);
    eat(v.human.map_or(u64::MAX, |x| x as u64));
    eat(cfg);
    for &c in &v.board[..board_len(street)] {
        eat(c as u64);
    }
    for a in &v.actions[..upto] {
        eat(a.seat as u64);
        eat(a.kind as u64);
        eat(a.to as u64);
    }
    h
}

/// The solver settings, for the cache key (a bench with other settings
/// never reuses a cached solve).
fn cfg_hash(c: &LiveCfg) -> u64 {
    let mut h = 0u64;
    for x in [c.river_iters as u64, c.turn_iters as u64, c.turn_menu.bets.len() as u64, c.turn_menu.raises.len() as u64, c.turn_menu.max_raises as u64, c.river_in_turn.bets.len() as u64, c.river_in_turn.max_raises as u64] {
        h = h.wrapping_mul(1_000_003).wrapping_add(x);
    }
    h
}

/// (Σw)² / Σw²: how many hands a weighted range amounts to.
fn effective_hands(w: &[f32]) -> f64 {
    let (s, sq) = w.iter().fold((0f64, 0f64), |(s, q), &x| (s + x as f64, q + (x as f64).powi(2)));
    if sq > 0.0 {
        s * s / sq
    } else {
        0.0
    }
}

/// Recent hands' solves, so later decisions in a hand reuse them.
pub struct Cache {
    inner: Mutex<(HashMap<HandKey, HashMap<SolveKey, Arc<Solved>>>, VecDeque<HandKey>)>,
    hands: usize,
}

impl Cache {
    pub fn new(hands: usize) -> Cache {
        Cache { inner: Mutex::new((HashMap::new(), VecDeque::new())), hands }
    }

    fn get(&self, hk: HandKey, sk: SolveKey) -> Option<Arc<Solved>> {
        self.inner.lock().unwrap().0.get(&hk).and_then(|m| m.get(&sk)).cloned()
    }

    fn put(&self, hk: HandKey, sk: SolveKey, s: Arc<Solved>) {
        let mut g = self.inner.lock().unwrap();
        let (map, order) = &mut *g;
        if !map.contains_key(&hk) {
            order.push_back(hk);
            while order.len() > self.hands {
                if let Some(old) = order.pop_front() {
                    map.remove(&old);
                }
            }
        }
        map.entry(hk).or_default().insert(sk, s);
    }
}

/// Turn solves so far, process-wide, and how many ran on the GPU.
pub static TURN_SOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static GPU_SOLVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Default)]
struct Stats {
    solves: u32,
    ms: u64,
    gpu: u32,
}

fn board_len(street: Street) -> usize {
    match street {
        Street::Preflop => 0,
        Street::Flop => 3,
        Street::Turn => 4,
        Street::River => 5,
    }
}

/// Index of the street's first action in the hand history.
fn street_start(actions: &[HandAction], street: Street) -> usize {
    actions.iter().position(|a| a.street == street).unwrap_or(actions.len())
}

/// The two seats of a live decision at `s` (the replayed state of `v`), or
/// None: the turn or river, exactly two players in the hand since the start
/// of the street (the solve starts there; so no third player's actions on
/// the street, and no side pot with a third player all-in), the bot and the
/// human.
pub fn eligible(v: &View, s: &State) -> Option<[usize; 2]> {
    if !matches!(s.street, Street::Turn | Street::River) {
        return None;
    }
    let human = v.human?;
    if human == v.bot {
        return None;
    }
    let seats = two_left(s)?;
    if !(seats.contains(&v.bot) && seats.contains(&human)) {
        return None;
    }
    let start = state_at_street(v, street_start(&s.actions, s.street), s.street).ok()?;
    (two_left(&start) == Some(seats)).then_some(seats)
}

/// Every hand the board allows (the empty guess's replacement).
fn any_hand(board: &[poker_core::cards::Card]) -> Vec<f32> {
    let mut w = vec![1f32; H];
    mask(&mut w, board);
    w
}

/// Root ranges for a solve of `street` (per player, `seats` order), board
/// hands zeroed, and whether the opponent's guess came out empty.
fn street_ranges(e: &Engine, v: &View, s: &State, key: HandKey, street: Street, seats: [usize; 2], st: &mut Stats) -> Result<([Vec<f32>; 2], bool), String> {
    let k = street_start(&s.actions, street);
    let board = &v.board[..board_len(street)];
    let mut r: Option<[Vec<f32>; 2]> = None;
    if street == Street::River {
        // After a live turn (the same two players at the turn's start and
        // the bot acting there), the last turn solve covers the whole turn:
        // the bot's actions (frozen or chosen there) and the opponent's.
        let kt = street_start(&s.actions, Street::Turn);
        let turn_live = state_at_street(v, kt, Street::Turn).ok().and_then(|t| two_left(&t)).is_some_and(|x| x == seats);
        let turn: &[HistAction] = &v.actions[kt..k];
        if let (true, Some(j)) = (turn_live, turn.iter().rposition(|a| a.seat == v.bot)) {
            let prev = solve(e, v, s, key, Street::Turn, j, seats, st)?;
            let g = &prev.g;
            let mut rr = prev.ranges.clone();
            let mut node = 0u32;
            for a in turn {
                let nd = &g.nodes[node as usize];
                let Kind::Decision(q) = nd.kind else {
                    return Err("the turn's actions left the turn solve's tree".into());
                };
                if g.seats[q as usize] != a.seat {
                    return Err("turn solve: wrong seat to act".into());
                }
                let edge = g.records(nd).iter().position(|x| *x == (a.kind, a.to)).ok_or("turn action not in the turn solve's tree")?;
                let sg = prev.strat.get(&node).ok_or("no strategy at a turn node")?;
                for (h, w) in rr[q as usize].iter_mut().enumerate() {
                    *w *= sg[edge * H + h];
                }
                node = g.children(nd)[edge];
            }
            r = Some(rr);
        }
    }
    let mut r = match r {
        Some(r) => r,
        None => e.table_ranges(v, k, seats)?,
    };
    let mut empty = false;
    for (q, x) in r.iter_mut().enumerate() {
        mask(x, board);
        if x.iter().all(|&w| w == 0.0) {
            *x = any_hand(board);
            if seats[q] != v.bot {
                empty = true;
            }
        }
    }
    Ok((r, empty))
}

/// The solve of `street` with its first `n` real actions taken (cached).
#[allow(clippy::too_many_arguments)]
fn solve(e: &Engine, v: &View, s: &State, key: HandKey, street: Street, n: usize, seats: [usize; 2], st: &mut Stats) -> Result<Arc<Solved>, String> {
    let k = street_start(&s.actions, street);
    let sk = (street as usize, n, solve_hash(v, street, k + n, cfg_hash(&e.live_cfg)));
    if let Some(x) = e.cache.get(key, sk) {
        return Ok(x);
    }
    let forced: Vec<HistAction> = v.actions[k..k + n].to_vec();
    let start = state_at_street(v, k, street)?;
    let (ranges, empty_guess) = street_ranges(e, v, s, key, street, seats, st)?;
    // The bot's own earlier actions on this street, frozen.
    let mut frozen: Vec<(usize, Vec<f32>)> = Vec::new();
    for (j, a) in forced.iter().enumerate() {
        if a.seat == v.bot {
            let prev = solve(e, v, s, key, street, j, seats, st)?;
            let node = prev.g.path[j];
            frozen.push((j, prev.strat.get(&node).ok_or("no strategy at an earlier decision")?.clone()));
        }
    }
    let cfg = &e.live_cfg;
    let menu = if street == Street::River { LiveMenu::river() } else { cfg.turn_menu.clone() };
    let g = subgame::build(&start, &forced, &menu, &cfg.river_in_turn)?;
    if g.seats != seats {
        return Err("the subgame's players aren't the decision's".into());
    }
    let mut fz = Vec::with_capacity(frozen.len());
    for (j, sg) in frozen {
        let node = g.path[j];
        if g.nodes[node as usize].n as usize * H != sg.len() {
            return Err(format!("the bot's decision {j} on this street has a different set of options than when it was made"));
        }
        fz.push((node, sg));
    }
    let iters = if street == Street::River { cfg.river_iters } else { cfg.turn_iters };
    let t0 = Instant::now();
    let board = &v.board[..board_len(street)];
    let (strat, ranges, exploitability) = {
        let mut sv = Solver::new(&g, board, ranges, fz, cfg.parallel);
        // A GPU slot if one is free (held until the solve is done).
        let _slot = if cfg.gpu && street == Street::Turn { gpu::Slot::try_take(cfg.gpu_slots) } else { None };
        if _slot.is_some() && sv.use_gpu() {
            st.gpu += 1;
            GPU_SOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if street == Street::Turn {
            TURN_SOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        sv.run(iters);
        let x = sv.exploitability();
        let mut strat = HashMap::new();
        for (i, nd) in g.nodes.iter().enumerate() {
            if matches!(nd.kind, Kind::Decision(_)) && !nd.river {
                strat.insert(i as u32, sv.strategy(i as u32));
            }
        }
        (strat, sv.ranges.clone(), x)
    };
    let ms = t0.elapsed().as_millis() as u64;
    st.solves += 1;
    st.ms += ms;
    let solved = Arc::new(Solved { g, strat, ranges, iterations: iters, ms, exploitability, empty_guess });
    e.cache.put(key, sk, solved.clone());
    Ok(solved)
}

/// The solve for the bot's current decision at `s` and its node there.
fn current(e: &Engine, v: &View, s: &State, seats: [usize; 2], st: &mut Stats) -> Result<(Arc<Solved>, u32), String> {
    let street = s.street;
    let k = street_start(&s.actions, street);
    let n = s.actions.len() - k;
    let solved = solve(e, v, s, (v.seed, v.bot), street, n, seats, st)?;
    let g = &solved.g;
    if g.path.len() != n + 1 {
        return Err("live solve: no decision at the current node".into());
    }
    let node = g.current();
    let q = g.player_of(v.bot).ok_or("the bot isn't in the subgame")?;
    if g.nodes[node as usize].kind != Kind::Decision(q as u8) {
        return Err("live solve: the current node is not the bot's".into());
    }
    Ok((solved, node))
}

/// The bot's decision at `s` (the replayed state of `v`), solved live.
pub fn decide(e: &Engine, v: &View, s: &State, seats: [usize; 2], rng: &mut SmallRng) -> Result<Decision, String> {
    let mut st = Stats::default();
    let (solved, node) = current(e, v, s, seats, &mut st)?;
    let g = &solved.g;
    let nd = &g.nodes[node as usize];
    let sg = solved.strat.get(&node).ok_or("live solve: no strategy at the current node")?;
    let h = hand(v.hole);
    let acts = g.actions(nd);
    let probs: Vec<f64> = (0..nd.n as usize).map(|a| sg[a * H + h] as f64).collect();
    let total: f64 = probs.iter().sum();
    if !(total > 0.0) {
        return Err("live solve: no strategy for the bot's hand".into());
    }
    let mut x = rng.gen::<f64>() * total;
    let mut pick = probs.len() - 1;
    for (a, p) in probs.iter().enumerate() {
        if x < *p {
            pick = a;
            break;
        }
        x -= p;
    }
    let action = acts[pick];

    let pot_now = s.pot + s.players.iter().map(|p| p.bet).sum::<i32>();
    let label = |a: &Action| -> String {
        match a.amount {
            Some(to) if a.kind != ActionType::AllIn => {
                let me = &s.players[v.bot];
                let pac = pot_now + (s.current_bet - me.bet);
                format!("{} ({:.0}% pot)", action_label(a), (to - s.current_bet) as f64 / pac.max(1) as f64 * 100.0)
            }
            _ => action_label(a),
        }
    };
    let opp = seats[1 - g.player_of(v.bot).unwrap()];
    let eff = v.stacks[v.bot].min(v.stacks[opp]);
    let players = s.players.iter().filter(|p| p.status != poker_core::rules::Status::Out).count();
    let k = street_start(&s.actions, s.street);
    let street = format!("{:?}", s.street).to_lowercase();
    let mut dbg = Debug {
        table: if players == 2 { "heads-up".into() } else { format!("6-max ({players} players)") },
        players,
        effective_bb: eff as f64 / 2.0,
        strategy_bb: eff as f64 / 2.0,
        street: street.clone(),
        bucket_label: Some("exact hand (live solve)".into()),
        node: Some(node),
        path: v.actions[k..].iter().map(|a| format!("{}: {:?} to {}", if a.seat == v.bot { "bot" } else { "opponent" }, a.kind, a.to).to_lowercase()).collect(),
        ..Debug::default()
    };
    for (a, p) in acts.iter().zip(&probs) {
        dbg.options.push(Opt { label: label(a), action: action_label(a), prob: *p });
    }
    dbg.chosen = label(&action);
    let q = g.player_of(v.bot).unwrap();
    dbg.live = Some(LiveDebug {
        street,
        solves: st.solves,
        ms: st.ms,
        iterations: solved.iterations,
        decision_nodes: g.decisions(),
        exploitability_pct: solved.exploitability / g.pot.max(1) as f64 * 100.0,
        bot_range: solved.ranges[q].iter().map(|&x| x as f64).sum(),
        opp_range: effective_hands(&solved.ranges[1 - q]),
        empty_guess: solved.empty_guess,
        dead: g.dead,
        gpu_solves: st.gpu,
    });
    let dist = acts.iter().copied().zip(probs).collect();
    Ok(Decision { action, debug: dbg, dist })
}

/// The bot's live play at `s` for every hand at once: the real options and
/// each hand's probability of each (option-major, `p[o * H + h]`, `holes()`
/// order). The same solve `decide` samples from (same cache key).
pub fn play_all(e: &Engine, v: &View, s: &State, seats: [usize; 2]) -> Result<(Vec<Action>, Vec<f64>), String> {
    let mut st = Stats::default();
    let (solved, node) = current(e, v, s, seats, &mut st)?;
    let g = &solved.g;
    let sg = solved.strat.get(&node).ok_or("live solve: no strategy at the current node")?;
    Ok((g.actions(&g.nodes[node as usize]).to_vec(), sg.iter().map(|&x| x as f64).collect()))
}

/// One solve of the bot's current decision with `iters` iterations, outside
/// the cache (for benchmarks): (ms, exploitability in % of the pot, decision
/// nodes, solver floats, dead money).
pub fn bench(e: &Engine, v: &View, iters: u32) -> Result<(u64, f64, usize, usize, i32), String> {
    let s = crate::engine::replay(v)?;
    let seats = eligible(v, &s).ok_or("not a live spot")?;
    let street = s.street;
    let k = street_start(&s.actions, street);
    let n = s.actions.len() - k;
    let mut st = Stats::default();
    // Ranges (and frozen strategies) through the normal path, then time
    // just this solve.
    let key = (v.seed ^ 0xBE4C_0000_0000_0000, v.bot);
    let (ranges, _) = street_ranges(e, v, &s, key, street, seats, &mut st)?;
    let mut fz = Vec::new();
    for (j, a) in v.actions[k..k + n].iter().enumerate() {
        if a.seat == v.bot {
            let prev = solve(e, v, &s, key, street, j, seats, &mut st)?;
            fz.push((j, prev.strat[&prev.g.path[j]].clone()));
        }
    }
    let start = state_at_street(v, k, street)?;
    let menu = if street == Street::River { LiveMenu::river() } else { e.live_cfg.turn_menu.clone() };
    let g = subgame::build(&start, &v.actions[k..k + n], &menu, &e.live_cfg.river_in_turn)?;
    let fz = fz.into_iter().map(|(j, sg)| (g.path[j], sg)).collect();
    let t0 = Instant::now();
    let mut sv = Solver::new(&g, &v.board[..board_len(street)], ranges, fz, e.live_cfg.parallel);
    if e.live_cfg.gpu {
        sv.use_gpu();
    }
    sv.run(iters);
    let ms = t0.elapsed().as_millis() as u64;
    let x = sv.exploitability();
    Ok((ms, x / g.pot.max(1) as f64 * 100.0, g.decisions(), sv.size(), g.dead))
}
