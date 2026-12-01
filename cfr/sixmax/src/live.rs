//! Commands for live solving (`sixmax_cfr::live`):
//!
//!   livebench --run RUN [--street turn|river] [--stack CHIPS] [--spots 20]
//!             [--iters 150,300] [--seed 1] [live flags]
//!       time live solves and their exploitability on real two-player spots
//!       (the table playing every seat until one comes up)
//!
//!   releasetest --run RUN --hands N [--opp RUN[@SCALE] | --opp-bot NAME]
//!               [--seed 1] [--tag NAME] [--threads T] [--progress-min 10]
//!               [live flags]
//!       the release test: whole freeze-out matches as in the app (six
//!       seats at 100bb, blinds 1/2, a new match when seat 0 busts or one
//!       player has every chip). Seat 0 plays "you": the table only (`--opp`,
//!       default the same run; `run@1.35` bets 1.35x its sizes) or a scripted
//!       bot (`--opp-bot random|station|maniac`). Seats 1-5 are the engine
//!       with live solving against seat 0. Every live decision is scored
//!       against the table's (`sixmax_cfr::score`; not against scripted
//!       bots), and seat 0's chips are counted as the cross-check. A progress
//!       line goes to $SIXMAX_HOME/logs/release-test.log every
//!       --progress-min minutes; every hand is saved to
//!       $SIXMAX_HOME/evals/release/TAG.tsv.
//!
//!   lbr --run RUN --deals N [--seed 5] [--streets 234] [--stack 200]
//!       [--model-seeds 8] [--tag NAME] [live flags]
//!       local best response in seat 0 against the bots in seats 1-5, on
//!       the same deals against the table alone and against live solving:
//!       each result and the paired difference, chips and range-scored
//!       (`sixmax_cfr::lbr`); every deal to $SIXMAX_HOME/evals/lbr/TAG.tsv.
//!
//! Live flags (every live command): --turn-iters N, --river-iters N,
//! --gpu on|off, --gpu-slots N.

use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use poker_core::cards::Card;
use poker_core::rules::{Phase, State, Street, SEATS};
use sixmax_cfr::engine::{replay, Engine, HistAction, View};
use sixmax_cfr::live::{self, subgame::two_left};

use sixmax_cfr::score::{advantage, Adv};

use crate::play::{bot_action, Seat};
use crate::util::{flag, log, num, sixmax_home, threads};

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

/// One hand of the release test.
#[derive(Clone, Copy, Default)]
struct Rec {
    /// Seat 0's chips won (negative: lost), against its stack at the start
    /// of the hand.
    chips: f64,
    /// The live seats' advantage over their table, summed over the hand's
    /// live decisions (chips; against seat 0's exact range, and its real hand).
    adv: Adv,
    /// Players dealt in.
    players: u8,
}

/// Mean and 95% half-width of per-hand chips, in bb/100.
fn bb100(x: impl Iterator<Item = f64>) -> (f64, f64, usize) {
    let v: Vec<f64> = x.collect();
    let n = v.len().max(1) as f64;
    let m = v.iter().sum::<f64>() / n;
    let var = v.iter().map(|y| (y - m) * (y - m)).sum::<f64>() / (n - 1.0).max(1.0);
    (m / 2.0 * 100.0, 1.96 * (var / n).sqrt() / 2.0 * 100.0, v.len())
}

fn hms(d: Duration) -> String {
    let s = d.as_secs();
    format!("{}h{:02}m", s / 3600, (s / 60) % 60)
}

/// Seat 0's player in the release test.
enum You<'a> {
    Table(&'a Engine),
    Bot(Seat),
}

pub fn releasetest_cmd(args: &[String]) {
    let run = flag(args, "--run").expect("--run RUN");
    let hands: u64 = num(args, "--hands", 1000u64);
    let seed: u64 = num(args, "--seed", 1);
    let nthreads: usize = num(args, "--threads", threads());
    let every = Duration::from_secs(num(args, "--progress-min", 10u64) * 60);
    let opp_spec = flag(args, "--opp");
    let opp_bot = flag(args, "--opp-bot");
    let mut me = load_engine(args);
    // --table-only: seats 1-5 play the table alone, a control for the
    // chips-only runs against scripted bots.
    let table_only = args.iter().any(|a| a == "--table-only");
    me.live = !table_only;
    // Seat 0: the same table (no second load), another run, or a bot.
    let other: Option<Engine> = match &opp_spec {
        Some(spec) if spec != &run => {
            let (name, scale) = spec.split_once('@').map(|(a, b)| (a.to_string(), b.parse::<f64>().expect("RUN@SCALE"))).unwrap_or((spec.clone(), 1.0));
            let abs_dir = sixmax_home().join("data").join(flag(args, "--abs").unwrap_or("g200".into()));
            let mut e = Engine::load(&abs_dir, &sixmax_home().join("strategies").join(&name)).expect("load the opponent");
            e.bet_scale = scale;
            Some(e)
        }
        _ => None,
    };
    let you = match opp_bot.as_deref() {
        Some("random") => You::Bot(Seat::Random),
        Some("station") => You::Bot(Seat::Station),
        Some("maniac") => You::Bot(Seat::Maniac),
        Some(b) => panic!("--opp-bot random|station|maniac, not {b}"),
        None => You::Table(other.as_ref().unwrap_or(&me)),
    };
    let you_name = opp_bot.clone().or(opp_spec.clone()).unwrap_or(run.clone());
    let tag = flag(args, "--tag").unwrap_or(format!("{run}-vs-{}-{hands}-{seed}", you_name.replace('@', "x")));
    let dir = sixmax_home().join("evals").join("release");
    std::fs::create_dir_all(&dir).expect("evals dir");
    let log_path = sixmax_home().join("logs").join("release-test.log");
    let mut logf = std::fs::OpenOptions::new().create(true).append(true).open(&log_path).expect("release-test.log");
    let mut say = |msg: String| {
        log(msg.clone());
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        let _ = writeln!(logf, "[{}] {msg}", chrono_like(t));
    };
    let mode = if table_only {
        "the table alone (no live solving)".to_string()
    } else {
        format!("live solving (turn {} iterations, river {})", me.live_cfg.turn_iters, me.live_cfg.river_iters)
    };
    say(format!(
        "release test {tag}: {run} with {mode} in seats 1-5 against {you_name} in seat 0, {hands} hands of freeze-out matches, seed {seed}, {nthreads} threads"
    ));

    let next = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    let recs: Mutex<Vec<Rec>> = Mutex::new(Vec::with_capacity(hands as usize));
    let live_n = AtomicU64::new(0);
    let t0 = Instant::now();
    let scoring = matches!(you, You::Table(_)) && !table_only;
    let summary = |recs: &[Rec]| -> String {
        let (sm, sc, n) = bb100(recs.iter().map(|r| r.adv.g));
        let (cm, cc, _) = bb100(recs.iter().map(|r| -r.chips));
        let (fm, fc, _) = bb100(recs.iter().map(|r| r.adv.full));
        let dec: u32 = recs.iter().map(|r| r.adv.decisions).sum();
        let nr: u32 = recs.iter().map(|r| r.adv.no_range).sum();
        let miss: u32 = recs.iter().map(|r| r.adv.range_misses).sum();
        let mut line = format!("{n} hands, {dec} live decisions");
        if scoring {
            line += &format!(" | scored live - table {sm:+.2} ± {sc:.2} bb/100 (on seat 0's real hand {fm:+.2} ± {fc:.2})");
        }
        line += &format!(" | chips: seat 0 lost {cm:+.2} ± {cc:.2} bb/100");
        if nr > 0 || miss > 0 {
            line += &format!(" | {nr} decisions without an exact range, {miss} range misses");
        }
        line
    };
    std::thread::scope(|sc| {
        // Progress.
        sc.spawn(|| {
            let mut last = Instant::now();
            while !done.load(Relaxed) {
                std::thread::sleep(Duration::from_secs(5));
                if last.elapsed() >= every {
                    last = Instant::now();
                    let r = recs.lock().unwrap().clone();
                    let k = r.len() as f64;
                    let el = t0.elapsed();
                    let eta = if k > 0.0 { Duration::from_secs_f64(el.as_secs_f64() * (hands as f64 - k) / k) } else { Duration::ZERO };
                    let line = format!("progress {:.1}%: {} | {} elapsed, about {} to go", k / hands as f64 * 100.0, summary(&r), hms(el), hms(eta));
                    log(line.clone());
                    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
                    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(sixmax_home().join("logs").join("release-test.log")) {
                        let _ = writeln!(f, "[{}] {tag}: {line}", chrono_like(t));
                    }
                }
            }
        });
        let workers: Vec<_> = (0..nthreads)
            .map(|th| {
                let (me, you, next, recs, live_n) = (&me, &you, &next, &recs, &live_n);
                sc.spawn(move || {
                    let mut rng = SmallRng::seed_from_u64(seed ^ (th as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut s = State::new_table([200; SEATS], Some(0));
                    loop {
                        if next.fetch_add(1, Relaxed) >= hands {
                            return;
                        }
                        let mut deck: Vec<Card> = (0..52).collect();
                        deck.shuffle(&mut rng);
                        s.start_hand(deck.clone());
                        if s.phase == Phase::MatchOver {
                            s = State::new_table([200; SEATS], Some(0));
                            s.button = rng.gen_range(0..SEATS) as i32;
                            s.start_hand(deck);
                        }
                        let stacks: [i32; SEATS] = std::array::from_fn(|i| s.players[i].stack + s.players[i].commit);
                        let hseed: u64 = rng.gen();
                        let mut rec = Rec { players: s.players.iter().filter(|p| p.stack + p.commit > 0).count() as u8, ..Rec::default() };
                        let mut you_exact = true;
                        while !s.hand_done() {
                            if s.phase == Phase::StreetComplete {
                                s.advance_street();
                                continue;
                            }
                            let seat = s.to_act as usize;
                            let action = if seat == 0 {
                                match you {
                                    You::Bot(kind) => bot_action(*kind, &s, &mut rng),
                                    You::Table(e) => {
                                        let v = view_at(&s, stacks, hseed, None);
                                        let d = e.table_decide(&v, &s, &mut rng).unwrap_or_else(|err| panic!("seat 0: {err}"));
                                        if d.debug.fallback.is_some() {
                                            you_exact = false;
                                        }
                                        d.action
                                    }
                                }
                            } else {
                                let v = view_at(&s, stacks, hseed, Some(0));
                                let d = me.decide(&v, &mut rng).unwrap_or_else(|err| panic!("seat {seat}: {err}"));
                                if d.debug.live.is_some() {
                                    live_n.fetch_add(1, Relaxed);
                                    if let You::Table(e) = you {
                                        rec.adv += advantage(me, e, &s, seat, 0, stacks, hseed, &d.dist, you_exact);
                                    } else {
                                        rec.adv.decisions += 1;
                                    }
                                }
                                d.action
                            };
                            s.apply(action);
                        }
                        rec.chips = (s.players[0].stack - stacks[0]) as f64;
                        recs.lock().unwrap().push(rec);
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        done.store(true, Relaxed);
    });
    let r = recs.into_inner().unwrap();
    let path = dir.join(format!("{tag}.tsv"));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).expect("tsv"));
    writeln!(f, "hand\tplayers\tseat0_chips\tadv\tadv_full\tlive_decisions\tno_range\trange_misses").unwrap();
    for (i, x) in r.iter().enumerate() {
        writeln!(f, "{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", x.players, x.chips, x.adv.g, x.adv.full, x.adv.decisions, x.adv.no_range, x.adv.range_misses).unwrap();
    }
    drop(f);
    let (sm, sci, _) = bb100(r.iter().map(|x| x.adv.g));
    // The release bar: the same table in seat 0 (live + table against the
    // table alone). Other opponents are reported, not judged.
    let release = opp_bot.is_none() && opp_spec.as_deref().is_none_or(|o| o == run);
    let verdict = if table_only {
        "no verdict (control: seats 1-5 play the table alone)".to_string()
    } else if !scoring {
        "no verdict (seat 0 is a scripted bot: chips only)".to_string()
    } else if !release {
        "no verdict (report only: seat 0 isn't the bots' own table)".to_string()
    } else if sm - sci > 0.0 {
        "PASS: live solving + table beats the table alone (95% interval above zero)".to_string()
    } else {
        "NOT PASSED: the 95% interval doesn't lie above zero".to_string()
    };
    say(format!("{tag} finished in {}: {} | {verdict} | per hand: {}", hms(t0.elapsed()), summary(&r), path.display()));
    let _ = live_n;
}

/// Local time as YYYY-MM-DD HH:MM:SS (UTC offset from the TZ the box runs).
fn chrono_like(t: u64) -> String {
    let out = std::process::Command::new("date").arg("-d").arg(format!("@{t}")).arg("+%Y-%m-%d %H:%M:%S").output();
    match out {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).trim().to_string(),
        _ => t.to_string(),
    }
}

pub fn lbr_cmd(args: &[String]) {
    use rayon::prelude::*;
    use sixmax_cfr::lbr::{deal, Lbr, LbrCfg};
    let run = flag(args, "--run").expect("--run RUN");
    let deals: usize = num(args, "--deals", 1000usize);
    let seed: u64 = num(args, "--seed", 5);
    let stack: i32 = num(args, "--stack", 200);
    let mut cfg = LbrCfg::default();
    if let Some(st) = flag(args, "--streets") {
        // "234" = flop, turn and river; "none" = LBR never plays (seat 0 is
        // then the table: the sanity check).
        let mut on = [false; 4];
        if st != "none" {
            for ch in st.chars() {
                let i = ch.to_digit(10).filter(|i| (1..=4).contains(i)).unwrap_or_else(|| panic!("--streets like 234 or none, not {st}"));
                on[i as usize - 1] = true;
            }
        }
        cfg.streets = on;
    }
    cfg.model_seeds = num(args, "--model-seeds", cfg.model_seeds);
    let e = load_engine(args);
    let tag = flag(args, "--tag").unwrap_or(format!("{run}-{deals}-{seed}"));
    let t0 = Instant::now();
    let done = AtomicU64::new(0);
    log(format!("LBR against {run}: {deals} deals at {}bb, seed {seed}, LBR on streets {:?}, {} model draws", stack / 2, cfg.streets, cfg.model_seeds));
    let table = Lbr { bot: &e, live: false, cfg: cfg.clone() };
    let live = Lbr { bot: &e, live: true, cfg: cfg.clone() };
    let rows: Vec<Result<_, String>> = (0..deals)
        .into_par_iter()
        .map(|d| {
            let (deck, button, pseed) = deal(seed, d);
            let a = table.play(&deck, button, stack, pseed).map_err(|err| format!("deal {d} (table): {err}"))?;
            let b = live.play(&deck, button, stack, pseed).map_err(|err| format!("deal {d} (live): {err}"))?;
            let k = done.fetch_add(1, Relaxed) + 1;
            if k % (deals / 10).max(1) as u64 == 0 {
                log(format!("  {k}/{deals} deals, {}", hms(t0.elapsed())));
            }
            Ok((a, b))
        })
        .collect();
    let mut errors = Vec::new();
    let mut ok = Vec::new();
    for r in rows {
        match r {
            Ok(x) => ok.push(x),
            Err(e) => errors.push(e),
        }
    }
    let dir = sixmax_home().join("evals").join("lbr");
    std::fs::create_dir_all(&dir).expect("evals dir");
    let path = dir.join(format!("{tag}.tsv"));
    let mut f = std::io::BufWriter::new(std::fs::File::create(&path).expect("tsv"));
    writeln!(f, "deal\ttable_chips\ttable_scored\tlive_chips\tlive_scored").unwrap();
    for (i, ((a, _, _), (b, _, _))) in ok.iter().enumerate() {
        writeln!(f, "{i}\t{}\t{}\t{}\t{}", a.chips, a.scored, b.chips, b.scored).unwrap();
    }
    drop(f);
    let show = |name: &str, x: (f64, f64, usize)| format!("{name} {:+.1} ± {:.1}", x.0, x.1);
    for (name, pick) in [("table alone", 0usize), ("live solving", 1)] {
        let res = |k: usize| ok.iter().map(move |r| if k == 0 { r.0 .0 } else { r.1 .0 });
        let chips = bb100(res(pick).map(|x| x.chips));
        let scored = bb100(res(pick).map(|x| x.scored));
        let misses: usize = ok.iter().map(|r| if pick == 0 { r.0 .2 } else { r.1 .2 }).sum();
        log(format!("LBR against {name}: {} | {} bb/100 (LBR's side; {} hands; {misses} model misses)", show("range-scored", scored), show("chips", chips), chips.2));
    }
    let dsc = bb100(ok.iter().map(|r| r.1 .0.scored - r.0 .0.scored));
    let dch = bb100(ok.iter().map(|r| r.1 .0.chips - r.0 .0.chips));
    log(format!("live - table, same deals (LBR's side, negative = harder to exploit): {} | {} bb/100", show("range-scored", dsc), show("chips", dch)));
    // What LBR did, by street.
    for (name, pick) in [("table alone", 0usize), ("live solving", 1)] {
        let mut by: std::collections::BTreeMap<(usize, String), (usize, usize, usize)> = Default::default();
        for r in &ok {
            let picks = if pick == 0 { &r.0 .1 } else { &r.1 .1 };
            for p in picks {
                let e = by.entry((p.street, p.label.clone())).or_default();
                e.0 += 1;
                if let Some(f) = p.folded {
                    e.1 += 1;
                    e.2 += f as usize;
                }
            }
        }
        for st in 1..4 {
            let total: usize = by.iter().filter(|(k, _)| k.0 == st).map(|(_, v)| v.0).sum();
            if total == 0 {
                continue;
            }
            let mut items: Vec<_> = by.iter().filter(|(k, _)| k.0 == st).collect();
            items.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
            let txt: Vec<String> = items
                .iter()
                .take(6)
                .map(|((_, l), (n, m, f))| {
                    let fold = if *m > 0 { format!(" (bot folds {:.0}%)", *f as f64 / *m as f64 * 100.0) } else { String::new() };
                    format!("{l} {:.0}%{fold}", *n as f64 / total as f64 * 100.0)
                })
                .collect();
            log(format!("  {name}, {}: {} decisions: {}", ["preflop", "flop", "turn", "river"][st], total, txt.join(", ")));
        }
    }
    for e in errors.iter().take(10) {
        log(format!("  error: {e}"));
    }
    log(format!("{} deals in {} ({} errors); per deal: {}", ok.len(), hms(t0.elapsed()), errors.len(), path.display()));
}
