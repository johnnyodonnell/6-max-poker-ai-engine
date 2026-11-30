use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use poker_core::cards::{parse, Card};
use poker_core::hand_eval::eval7;
use poker_core::rules::{Action, ActionType, Phase, State, Status, Street, SEATS};

use super::showdown::{hand, holes, mask, H};
use super::solver::Solver;
use super::subgame::{self, Kind, Node, Subgame};
use crate::engine::HistAction;
use crate::menu::LiveMenu;

fn card(s: &str) -> Card {
    parse(s).unwrap()
}

/// What a scripted action does.
#[derive(Clone, Copy)]
enum Do {
    Fold,
    Passive,
    To(i32),
}

/// A 6-handed hand (stacks `stack` chips each, seat 0 on the button)
/// played by script until the start of `street`, with a shuffled deck.
/// The default script leaves UTG and MP heads-up with dead money: UTG
/// raises to 6, MP calls, CO/BTN/SB fold, BB calls; on the flop BB checks,
/// UTG bets 10, MP calls, BB folds (dead: SB 1 + BB 6).
fn scripted(street: Street, seed: u64, stack: i32, script: &[Do]) -> State {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut deck: Vec<Card> = (0..52).collect();
    deck.shuffle(&mut rng);
    let mut s = State::new_table([stack; SEATS], None);
    s.start_hand(deck);
    let mut k = 0;
    loop {
        match s.phase {
            Phase::Betting => {
                let l = s.legal().unwrap();
                let a = match script.get(k).copied().unwrap_or(Do::Passive) {
                    Do::Fold if l.can_fold => Action::new(ActionType::Fold),
                    Do::To(to) if l.can_raise => Action::to(if l.opening { ActionType::Bet } else { ActionType::Raise }, to),
                    _ => Action::new(if l.can_check { ActionType::Check } else { ActionType::Call }),
                };
                s.apply(a);
                k += 1;
            }
            Phase::StreetComplete => {
                s.advance_street();
                if s.street == street && s.phase == Phase::Betting {
                    return s;
                }
            }
            p => panic!("{p:?}"),
        }
    }
}

const DEAD_SCRIPT: [Do; 10] = [Do::To(6), Do::Passive, Do::Fold, Do::Fold, Do::Fold, Do::Passive, Do::Passive, Do::To(10), Do::Passive, Do::Fold];

/// The default spot: UTG and MP heads-up on `street` with 7 chips dead.
fn at_street(street: Street, seed: u64) -> State {
    let s = scripted(street, seed, 400, &DEAD_SCRIPT);
    assert_eq!(subgame::two_left(&s), Some([3, 4]));
    s
}

/// Only checks and calls until the street: everyone stays in (no live solve
/// possible), used to make a blinds-only heads-up-ish spot: everyone but SB
/// and BB folds preflop (no dead money).
fn blinds_only(street: Street, seed: u64) -> State {
    let s = scripted(street, seed, 400, &[Do::Fold, Do::Fold, Do::Fold, Do::Fold]);
    assert_eq!(subgame::two_left(&s), Some([1, 2]));
    s
}

fn random_ranges(rng: &mut SmallRng) -> [Vec<f32>; 2] {
    let mut r = || (0..H).map(|_| if rng.gen_bool(0.4) { 0.0 } else { rng.gen::<f32>() }).collect::<Vec<f32>>();
    [r(), r()]
}

/// Bettor (player 0) with sets of kings and 6-5 air against a bluff-catcher
/// (aces), one pot-size bet: the bettor bets every set and bluffs half as
/// often as it value-bets; the catcher calls half the time.
#[test]
fn polarized_river_reaches_the_known_equilibrium() {
    let node = |kind, contrib, first, n| Node { kind, river: false, contrib, first, n };
    let g = Subgame {
        nodes: vec![
            node(Kind::Decision(0), [10, 10], 0, 2),
            node(Kind::Showdown, [10, 10], 0, 0),
            node(Kind::Decision(1), [30, 10], 2, 2),
            node(Kind::Fold(0), [30, 10], 0, 0),
            node(Kind::Showdown, [30, 30], 0, 0),
        ],
        kids: vec![1, 2, 3, 4],
        acts: vec![Action::new(ActionType::Check); 4],
        recs: vec![(ActionType::Check, 0); 4],
        street: Street::River,
        path: vec![0],
        path_edges: vec![],
        path_inserted: vec![],
        pot: 20,
        dead: 0,
        seats: [0, 1],
    };
    let board = ["Kh", "Qd", "7c", "4s", "2h"].map(card);
    let mut r0 = vec![0f32; H];
    let mut r1 = vec![0f32; H];
    let kings: Vec<usize> = [("Kd", "Kc"), ("Kd", "Ks"), ("Kc", "Ks")].iter().map(|(a, b)| hand([card(a), card(b)])).collect();
    let mut air = Vec::new();
    for s6 in ["c", "d", "h", "s"] {
        for s5 in ["c", "d", "h", "s"] {
            air.push(hand([card(&format!("6{s6}")), card(&format!("5{s5}"))]));
        }
    }
    for &h in kings.iter().chain(&air) {
        r0[h] = 1.0;
    }
    let aces = ["Ac", "Ad", "Ah", "As"];
    for i in 0..4 {
        for j in i + 1..4 {
            r1[hand([card(aces[i]), card(aces[j])])] = 1.0;
        }
    }
    let mut sv = Solver::new(&g, &board, [r0, r1.clone()], vec![], false);
    sv.run(4000);
    let bet = sv.strategy(0);
    let call = sv.strategy(2);
    for &h in &kings {
        assert!(bet[H + h] > 0.98, "sets bet {}", bet[H + h]);
    }
    let bluffs: f32 = air.iter().map(|&h| bet[H + h]).sum();
    assert!((bluffs - 1.5).abs() < 0.15, "bluff combos {bluffs} (want 1.5)");
    let calls: Vec<f32> = (0..H).filter(|&h| r1[h] > 0.0).map(|h| call[H + h]).collect();
    let mean = calls.iter().sum::<f32>() / calls.len() as f32;
    assert!((mean - 0.5).abs() < 0.05, "call frequency {mean} (want 0.5)");
    let x = sv.exploitability();
    assert!(x < 0.1, "exploitability {x} chips");
}

/// Dead money changes the prices: the same toy with 20 chips dead (pot 40,
/// a 20-chip bet) has the catcher call 2/3 of the time (a bluff risks 20 to
/// win 40) and the bettor bluff a third as often as it value-bets (a call
/// risks 20 to win 60).
#[test]
fn dead_money_changes_the_equilibrium_as_it_should() {
    let node = |kind, contrib, first, n| Node { kind, river: false, contrib, first, n };
    let g = Subgame {
        nodes: vec![
            node(Kind::Decision(0), [10, 10], 0, 2),
            node(Kind::Showdown, [10, 10], 0, 0),
            node(Kind::Decision(1), [30, 10], 2, 2),
            node(Kind::Fold(0), [30, 10], 0, 0),
            node(Kind::Showdown, [30, 30], 0, 0),
        ],
        kids: vec![1, 2, 3, 4],
        acts: vec![Action::new(ActionType::Check); 4],
        recs: vec![(ActionType::Check, 0); 4],
        street: Street::River,
        path: vec![0],
        path_edges: vec![],
        path_inserted: vec![],
        pot: 40,
        dead: 20,
        seats: [0, 1],
    };
    let board = ["Kh", "Qd", "7c", "4s", "2h"].map(card);
    let mut r0 = vec![0f32; H];
    let mut r1 = vec![0f32; H];
    let kings: Vec<usize> = [("Kd", "Kc"), ("Kd", "Ks"), ("Kc", "Ks")].iter().map(|(a, b)| hand([card(a), card(b)])).collect();
    let mut air = Vec::new();
    for s6 in ["c", "d", "h", "s"] {
        for s5 in ["c", "d", "h", "s"] {
            air.push(hand([card(&format!("6{s6}")), card(&format!("5{s5}"))]));
        }
    }
    for &h in kings.iter().chain(&air) {
        r0[h] = 1.0;
    }
    let aces = ["Ac", "Ad", "Ah", "As"];
    for i in 0..4 {
        for j in i + 1..4 {
            r1[hand([card(aces[i]), card(aces[j])])] = 1.0;
        }
    }
    let mut sv = Solver::new(&g, &board, [r0, r1.clone()], vec![], false);
    sv.run(4000);
    let bet = sv.strategy(0);
    let call = sv.strategy(2);
    for &h in &kings {
        assert!(bet[H + h] > 0.98, "sets bet {}", bet[H + h]);
    }
    let bluffs: f32 = air.iter().map(|&h| bet[H + h]).sum();
    // The catcher calls 20 to win 60 (needs 25%): bluffs are a quarter of
    // the bets, a third of the 3 value combos.
    assert!((bluffs - 1.0).abs() < 0.12, "bluff combos {bluffs} (want 1)");
    let calls: Vec<f32> = (0..H).filter(|&h| r1[h] > 0.0).map(|h| call[H + h]).collect();
    let mean = calls.iter().sum::<f32>() / calls.len() as f32;
    // The bluffs must be indifferent: fold equity 40 vs a 20 bet → call 2/3.
    assert!((mean - 2.0 / 3.0).abs() < 0.05, "call frequency {mean} (want 2/3)");
    // Measured on a constant-sum game (each pair's payoffs add up to the
    // dead money), exploitability still goes to 0.
    let x = sv.exploitability();
    assert!(x.abs() < 0.1, "exploitability {x} chips");
}

#[test]
fn subgames_see_the_dead_money() {
    let s = at_street(Street::Turn, 1);
    let g = subgame::build(&s, &[], &LiveMenu::turn_by_name("medium").unwrap(), &LiveMenu::river_in_turn()).unwrap();
    assert_eq!(g.seats, [3, 4]);
    assert_eq!(g.dead, 7, "SB's blind and BB's preflop call");
    assert_eq!(g.pot, 39);
    assert_eq!(g.nodes[0].contrib, [16, 16]);
    // Three players in the hand: no subgame.
    let three = scripted(Street::Turn, 1, 400, &[Do::To(6), Do::Passive, Do::Fold, Do::Fold, Do::Fold, Do::Passive]);
    assert!(subgame::build(&three, &[], &LiveMenu::river(), &LiveMenu::river_in_turn()).is_err());
}

#[test]
fn river_solves_converge_and_are_deterministic() {
    let mut rng = SmallRng::seed_from_u64(9);
    for seed in 0..3 {
        let s = if seed == 0 { blinds_only(Street::River, seed) } else { at_street(Street::River, seed) };
        let g = subgame::build(&s, &[], &LiveMenu::river(), &LiveMenu::river_in_turn()).unwrap();
        assert!(g.decisions() > 10);
        let ranges = random_ranges(&mut rng);
        let mut a = Solver::new(&g, &s.community, ranges.clone(), vec![], false);
        a.run(50);
        let early = a.exploitability();
        a.run(550);
        let late = a.exploitability();
        let pct = late / g.pot as f64 * 100.0;
        assert!(late < early, "{early} -> {late}");
        eprintln!("river seed {seed}: pot {} dead {} nodes {}: {:.2}% -> {pct:.2}% of the pot", g.pot, g.dead, g.decisions(), early / g.pot as f64 * 100.0);
        // Single solves wander (the heads-up engine saw excursions to several
        // percent on random spots); the limped 4-chip pot with 200bb behind
        // is the harshest in pot terms (7.9% there is 0.3 chips).
        let bound = if g.pot <= 4 { 10.0 } else { 3.0 };
        assert!(pct < bound, "seed {seed}: exploitability {pct}% of the pot after 600 iterations");
        let mut b = Solver::new(&g, &s.community, ranges, vec![], false);
        b.run(600);
        assert_eq!(a.strategy(0), b.strategy(0), "same inputs, same strategy");
    }
}

#[test]
fn real_off_menu_actions_are_inserted() {
    let s = at_street(Street::River, 3);
    let first = s.to_act as usize;
    let pot = s.pot;
    // An off-menu bet (none of ¼, ½, ¾, 1, 1½ pot rounds to pot/3 + 1 here).
    let odd = pot / 3 + 1;
    let menu = LiveMenu::river();
    let on_menu: Vec<i32> = menu.bets.iter().map(|f| (f * pot as f64).round() as i32).collect();
    assert!(!on_menu.contains(&odd), "{odd} is on the menu {on_menu:?}");
    let forced = [HistAction { seat: first, kind: ActionType::Bet, to: odd }];
    let g = subgame::build(&s, &forced, &menu, &LiveMenu::river_in_turn()).unwrap();
    assert_eq!(g.path.len(), 2);
    let root = &g.nodes[g.path[0] as usize];
    assert_eq!(g.records(root)[g.path_edges[0] as usize], (ActionType::Bet, odd));
    assert!(g.path_inserted[0]);
    let second = g.seats.iter().position(|&x| x != first).unwrap();
    assert_eq!(g.nodes[g.current() as usize].kind, Kind::Decision(second as u8));
    // An on-menu action is matched, not duplicated.
    let forced = [HistAction { seat: first, kind: ActionType::Bet, to: on_menu[3] }];
    let g2 = subgame::build(&s, &forced, &menu, &LiveMenu::river_in_turn()).unwrap();
    assert_eq!(g2.nodes[0].n + 1, g.nodes[0].n);
    assert!(!g2.path_inserted[0]);
}

#[test]
fn turn_solves_converge() {
    let s = at_street(Street::Turn, 4);
    let g = subgame::build(&s, &[], &LiveMenu::turn(), &LiveMenu::river_in_turn()).unwrap();
    let mut rng = SmallRng::seed_from_u64(1);
    let ranges = random_ranges(&mut rng);
    let mut sv = Solver::new(&g, &s.community, ranges.clone(), vec![], true);
    sv.run(20);
    let early = sv.exploitability();
    sv.run(130);
    let late = sv.exploitability();
    let pct = late / g.pot as f64 * 100.0;
    assert!(late < early * 0.5, "{early} -> {late}");
    assert!(pct < 20.0, "exploitability {pct}% of the pot after 150 iterations");
    // Threading doesn't change the result.
    let mut one = Solver::new(&g, &s.community, ranges, vec![], false);
    one.run(150);
    assert_eq!(sv.strategy(0), one.strategy(0));
}

/// GPU and CPU turn solves are bit-identical (skipped without a GPU).
#[test]
fn gpu_turn_solves_match_the_cpu_bit_for_bit() {
    for (seed, s) in [(5u64, at_street(Street::Turn, 5)), (6, blinds_only(Street::Turn, 6))] {
        let g = subgame::build(&s, &[], &LiveMenu::turn_by_name("medium").unwrap(), &LiveMenu::river_in_turn()).unwrap();
        let mut rng = SmallRng::seed_from_u64(seed);
        let ranges = random_ranges(&mut rng);
        let mut cpu = Solver::new(&g, &s.community, ranges.clone(), vec![], true);
        let mut gpu = Solver::new(&g, &s.community, ranges, vec![], true);
        if !gpu.use_gpu() {
            eprintln!("no GPU: skipped");
            return;
        }
        cpu.run(40);
        gpu.run(40);
        for (i, nd) in g.nodes.iter().enumerate() {
            if matches!(nd.kind, Kind::Decision(_)) && !nd.river {
                assert_eq!(cpu.strategy(i as u32), gpu.strategy(i as u32), "node {i} (dead {})", g.dead);
            }
        }
        assert_eq!(cpu.exploitability().to_bits(), gpu.exploitability().to_bits());
    }
}

/// What player `p` wins at a terminal holding `mine` against `theirs` on a
/// complete board: pot-share accounting (the main pot is twice the smaller
/// contribution plus the dead money; a bigger contribution's excess comes
/// back), independent of the solver's formula.
fn settle(c: [i32; 2], dead: i32, p: usize, result: std::cmp::Ordering) -> f64 {
    let m = c[0].min(c[1]);
    let main = (2 * m + dead) as f64;
    let back = (c[p] - m) as f64;
    let share = match result {
        std::cmp::Ordering::Greater => main,
        std::cmp::Ordering::Equal => main / 2.0,
        std::cmp::Ordering::Less => 0.0,
    };
    share + back - c[p] as f64
}

/// The settlement formula agrees with the rules engine's own payouts: play
/// the default dead-money spot to a showdown and to a fold, every board and
/// hand settled by `State::advance_street` (odd chips aside).
#[test]
fn settlement_matches_the_rules_engine() {
    for seed in 0..40 {
        let s = at_street(Street::River, seed);
        let start: Vec<i32> = s.players.iter().map(|p| p.stack + p.commit).collect();
        let [a, b] = subgame::two_left(&s).unwrap();
        let dead = s.players.iter().map(|p| p.commit).sum::<i32>() - s.players[a].commit - s.players[b].commit;
        // Check-check showdown.
        let mut t = s.clone();
        while t.phase == Phase::Betting {
            t.apply(Action::new(ActionType::Check));
        }
        let strength = |seat: usize| {
            let mut c = t.players[seat].hole.clone();
            c.extend_from_slice(&t.community);
            eval7(&c)
        };
        let (sa, sb) = (strength(a), strength(b));
        let c = [t.players[a].commit, t.players[b].commit];
        t.advance_street();
        for (q, seat) in [a, b].into_iter().enumerate() {
            let real = (t.players[seat].stack - start[seat]) as f64;
            let ord = if q == 0 { sa.cmp(&sb) } else { sb.cmp(&sa) };
            let want = settle(c, dead, q, ord);
            assert!((real - want).abs() <= 0.5, "seed {seed} seat {seat}: rules {real}, formula {want}");
        }
        // A bet and a fold.
        let mut t = s.clone();
        let l = t.legal().unwrap();
        t.apply(Action::to(ActionType::Bet, l.min_raise_to));
        t.apply(Action::new(ActionType::Fold));
        let (bettor, folder) = if t.players[a].status == Status::Folded { (b, a) } else { (a, b) };
        t.advance_street();
        assert_eq!((t.players[bettor].stack - start[bettor]) as i32, s.players[folder].commit + dead);
    }
}

/// What `p` holding `h` wins at `node` (state `s`), best-responding to an
/// opponent who plays uniformly at random with reach `ro` (per hand,
/// `holes()` order): every action through the rules port, every river card
/// dealt from the deck, every hand settled by pot-share accounting
/// (`settle`) and `eval7`. `strength[c][h']` is hand `h'`'s strength with
/// river card `c`.
fn brute_br(g: &Subgame, s: &State, node: u32, p: usize, h: [Card; 2], ro: &[f64], strength: &[Vec<u32>]) -> f64 {
    let nd = &g.nodes[node as usize];
    let kids = g.children(nd);
    let disjoint = |x: [Card; 2]| x[0] != h[0] && x[0] != h[1] && x[1] != h[0] && x[1] != h[1];
    let [sa, sb] = g.seats;
    let commits = |s: &State| [s.players[sa].commit, s.players[sb].commit];
    let dead = s.players.iter().map(|q| q.commit).sum::<i32>() - s.players[sa].commit - s.players[sb].commit;
    match nd.kind {
        Kind::Decision(q) => {
            assert_eq!((s.phase, s.to_act), (Phase::Betting, g.seats[q as usize] as i32), "the tree's seat to act");
            let vals: Vec<f64> = g
                .actions(nd)
                .iter()
                .zip(kids)
                .map(|(&a, &k)| {
                    let mut t = s.clone();
                    t.apply(a);
                    brute_br(g, &t, k, p, h, ro, strength)
                })
                .collect();
            if q as usize == p {
                vals.iter().copied().fold(f64::MIN, f64::max)
            } else {
                vals.iter().sum::<f64>() / vals.len() as f64
            }
        }
        Kind::Chance => {
            assert_eq!(s.phase, Phase::StreetComplete);
            let mut total = 0.0;
            for c in 0..52u8 {
                if s.community.contains(&c) || h.contains(&c) {
                    continue;
                }
                let ro2: Vec<f64> = holes().iter().zip(ro).map(|(&[a, b], &x)| if a == c || b == c { 0.0 } else { x }).collect();
                let mut t = s.clone();
                t.deck.retain(|&x| x != c);
                t.deck.push(c);
                t.advance_street();
                assert_eq!(t.community.last(), Some(&c));
                total += brute_br(g, &t, kids[0], p, h, &ro2, strength);
            }
            // Each pair of hands meets the 44 cards outside both and the board.
            total / 44.0
        }
        Kind::Fold(w) => {
            let folded = [sa, sb].iter().position(|&i| s.players[i].status == Status::Folded).expect("someone folded");
            assert_eq!(1 - folded, w as usize);
            let c = commits(s);
            let v = settle(c, dead, p, if w as usize == p { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Less });
            let reach: f64 = holes().iter().zip(ro).filter(|(&x, _)| disjoint(x)).map(|(_, &r)| r).sum();
            v * reach
        }
        Kind::Showdown => {
            assert_eq!(s.community.len(), 5);
            let c = s.community[4] as usize;
            let mut cards = h.to_vec();
            cards.extend_from_slice(&s.community);
            let mine = eval7(&cards);
            let cs = commits(s);
            let mut v = 0.0;
            for (k, (&x, &r)) in holes().iter().zip(ro).enumerate() {
                if r != 0.0 && disjoint(x) {
                    v += r * settle(cs, dead, p, mine.cmp(&strength[c][k]));
                }
            }
            v
        }
    }
}

/// The turn solver's game is the real game: each hand's best response to
/// an untrained turn solve (whose average strategy is uniformly random
/// everywhere, river included), from the solver (CPU, and the GPU when the
/// `gpu` feature finds one) and from an independent walk of the same tree
/// that plays every action through the rules port, deals every river card
/// and settles every hand by pot-share accounting with the dead money
/// (`brute_br`). Covers the tree, fold and showdown payoffs, all-in
/// run-outs, the river cards and card removal between the hands, the river
/// and the board.
#[test]
fn turn_best_responses_match_the_rules_engine() {
    let spots = [(at_street(Street::Turn, 3), "medium"), (blinds_only(Street::Turn, 5), "medium"), (at_street(Street::Turn, 9), "full")];
    for (i, (s, menu)) in spots.iter().enumerate() {
        let g = subgame::build(s, &[], &LiveMenu::turn_by_name(menu).unwrap(), &LiveMenu::river_in_turn()).unwrap();
        let mut rng = SmallRng::seed_from_u64(i as u64 + 40);
        let mut ranges = random_ranges(&mut rng);
        for r in ranges.iter_mut() {
            mask(r, &s.community);
        }
        let strength: Vec<Vec<u32>> = (0..52u8)
            .map(|c| {
                holes()
                    .iter()
                    .map(|&[a, b]| {
                        if s.community.contains(&c) || [a, b].contains(&c) || s.community.contains(&a) || s.community.contains(&b) {
                            return 0;
                        }
                        let mut x = vec![a, b];
                        x.extend_from_slice(&s.community);
                        x.push(c);
                        eval7(&x)
                    })
                    .collect()
            })
            .collect();
        let ours: Vec<usize> = (0..H).filter(|&h| ranges[0][h] > 0.0 && ranges[1][h] > 0.0).step_by(37).collect();
        assert!(ours.len() >= 8);
        let mut checked = [0; 2];
        for gpu in [false, true] {
            let mut sv = Solver::new(&g, &s.community, ranges.clone(), vec![], true);
            if gpu && !sv.use_gpu() {
                continue;
            }
            for p in 0..2 {
                let br = sv.best_response_values(p);
                let ro: Vec<f64> = ranges[1 - p].iter().map(|&x| x as f64).collect();
                let want: Vec<f64> = ours.iter().map(|&h| brute_br(&g, s, 0, p, holes()[h], &ro, &strength)).collect();
                let scale = want.iter().fold(1.0f64, |m, x| m.max(x.abs()));
                for (&h, &x) in ours.iter().zip(&want) {
                    let y = br[h] as f64;
                    assert!((x - y).abs() <= 1e-4 * scale, "spot {i} ({menu}, dead {}) gpu {gpu} player {p} hand {h}: solver {y}, rules engine {x}", g.dead);
                    checked[gpu as usize] += 1;
                }
            }
        }
        assert_eq!(checked[0], 2 * ours.len());
        eprintln!("spot {i} ({menu}, dead {}): {} values on the CPU, {} on the GPU, against the rules engine", g.dead, checked[0], checked[1]);
    }
}
