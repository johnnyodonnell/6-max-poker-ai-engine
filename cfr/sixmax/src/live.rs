//! Commands for live solving (`sixmax_cfr::live`):
//!
//!   livebench --run RUN [--street turn|river] [--stack CHIPS] [--spots 20]
//!             [--iters 150,300] [--seed 1] [live flags]
//!       time live solves and their exploitability on real two-player spots
//!       (the table playing every seat until one comes up)
//!
//! Live flags (every live command): --turn-iters N, --river-iters N,
//! --gpu on|off, --gpu-slots N.

use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use poker_core::cards::Card;
use poker_core::rules::{Phase, State, Street, SEATS};
use sixmax_cfr::engine::{replay, Engine, HistAction, View};
use sixmax_cfr::live::{self, subgame::two_left};

use crate::util::{flag, log, num, sixmax_home};

/// Load a run's engine with the live flags applied (live solving on).
pub fn load_engine(args: &[String]) -> Engine {
    let run = flag(args, "--run").expect("--run RUN");
    let abs_dir = sixmax_home().join("data").join(flag(args, "--abs").unwrap_or("g200".into()));
    let t0 = std::time::Instant::now();
    let mut e = Engine::load(&abs_dir, &sixmax_home().join("strategies").join(&run)).expect("load engine");
    e.live = true;
    let c = &mut e.live_cfg;
    c.turn_iters = num(args, "--turn-iters", c.turn_iters);
    c.river_iters = num(args, "--river-iters", c.river_iters);
    c.gpu_slots = num(args, "--gpu-slots", c.gpu_slots);
    if let Some(g) = flag(args, "--gpu") {
        c.gpu = match g.as_str() {
            "on" => true,
            "off" => false,
            x => panic!("--gpu on|off, not {x}"),
        };
    }
    log(format!(
        "engine {run} loaded in {:.0}s: 6-max depths {:?}bb, heads-up {:?}bb; live: turn {} iterations, river {}, GPU {}",
        t0.elapsed().as_secs_f64(),
        e.six.iter().map(|d| d.strategy.meta.stack / 2).collect::<Vec<_>>(),
        e.hu.iter().map(|d| d.strategy.meta.stack / 2).collect::<Vec<_>>(),
        e.live_cfg.turn_iters,
        e.live_cfg.river_iters,
        if e.live_cfg.gpu && live::gpu::available() { "on" } else { "off" }
    ));
    e
}

/// The bot's view at `s` (the seat to act).
pub fn view_at(s: &State, stacks: [i32; SEATS], seed: u64, human: Option<usize>) -> View {
    let seat = s.to_act as usize;
    View {
        bot: seat,
        button: s.button as usize,
        stacks,
        hole: [s.players[seat].hole[0], s.players[seat].hole[1]],
        board: s.community.clone(),
        actions: s.actions.iter().map(|a| HistAction { seat: a.seat, kind: a.kind, to: a.to }).collect(),
        seed,
        human,
    }
}

/// Live spots on `street`: hands the table plays in every seat (equal
/// stacks of `stack` chips) until a decision there with two players left;
/// the other player is the human.
fn spots(e: &Engine, street: Street, stack: i32, n: usize, seed: u64) -> Vec<View> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let stacks = [stack; SEATS];
    let mut out = Vec::new();
    while out.len() < n {
        let mut deck: Vec<Card> = (0..52).collect();
        deck.shuffle(&mut rng);
        let mut s = State::new_table(stacks, None);
        s.button = rng.gen_range(0..SEATS) as i32;
        s.start_hand(deck);
        let hseed: u64 = rng.gen();
        loop {
            match s.phase {
                Phase::StreetComplete => s.advance_street(),
                Phase::Betting => {
                    if s.street == street {
                        if let Some([a, b]) = two_left(&s) {
                            let bot = s.to_act as usize;
                            out.push(view_at(&s, stacks, hseed, Some(if bot == a { b } else { a })));
                        }
                        break;
                    }
                    let v = view_at(&s, stacks, hseed, None);
                    let r = replay(&v).unwrap();
                    let d = e.table_decide(&v, &r, &mut rng).unwrap();
                    s.apply(d.action);
                }
                _ => break,
            }
        }
    }
    out
}

fn stats(mut x: Vec<f64>) -> (f64, f64, f64) {
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = x.iter().sum::<f64>() / x.len().max(1) as f64;
    (mean, x[x.len() / 2], *x.last().unwrap())
}

pub fn livebench_cmd(args: &[String]) {
    let e = load_engine(args);
    let street = match flag(args, "--street").as_deref() {
        None | Some("turn") => Street::Turn,
        Some("river") => Street::River,
        Some(x) => panic!("--street turn|river, not {x}"),
    };
    let stack: i32 = num(args, "--stack", 200);
    let n: usize = num(args, "--spots", 20);
    let seed: u64 = num(args, "--seed", 1);
    let iters: Vec<u32> = flag(args, "--iters").unwrap_or_else(|| if street == Street::Turn { "150".into() } else { "400".into() }).split(',').map(|x| x.parse().expect("--iters")).collect();
    let sp = spots(&e, street, stack, n, seed);
    let dead: Vec<f64> = sp
        .iter()
        .map(|v| {
            let s = replay(v).unwrap();
            let [a, b] = two_left(&s).unwrap();
            (s.players.iter().map(|p| p.commit).sum::<i32>() - s.players[a].commit - s.players[b].commit) as f64
        })
        .collect();
    log(format!("{} {street:?} spots at {}bb; dead money {:.1} chips on average, in {} of them", sp.len(), stack / 2, stats(dead.clone()).0, dead.iter().filter(|&&d| d > 0.0).count()));
    for &it in &iters {
        let (mut ms, mut pct, mut nodes, mut floats) = (Vec::new(), Vec::new(), 0, 0);
        for v in &sp {
            let (t, x, nd, fl, _) = live::bench(&e, v, it).unwrap_or_else(|err| panic!("bench: {err}"));
            ms.push(t as f64);
            pct.push(x);
            nodes = nodes.max(nd);
            floats = floats.max(fl);
        }
        let (m, med, max) = stats(ms);
        let (xm, xmed, xmax) = stats(pct);
        log(format!(
            "  {it:5} iterations: {m:6.0} ms mean, {med:6.0} median, {max:6.0} max | exploitability {xm:.2}% of the pot mean, {xmed:.2}% median, {xmax:.2}% max | up to {nodes} decision nodes, {} MB",
            floats * 4 >> 20
        ));
    }
}
