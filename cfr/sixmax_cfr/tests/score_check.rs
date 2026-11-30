//! Advantage scoring's Q against an independent walk through the real game
//! (on the short `dev` run; skipped without it): after each of the bot's
//! options at real two-player turn and river spots, what the scorer says the
//! bot wins against the opponent's real hand equals the expectation over
//! both players' own `table_decide` distributions (their real cards), every
//! card still to come, and the rules engine's own settlement of the pot.

use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use poker_core::cards::Card;
use poker_core::rules::{Phase, State, Status, Street, SEATS};
use sixmax_cfr::engine::{replay, Engine, HistAction, View};
use sixmax_cfr::live::showdown::{hand, H};
use sixmax_cfr::live::subgame::two_left;
use sixmax_cfr::score::Scorer;

fn engine() -> Option<Engine> {
    let home = std::path::PathBuf::from(std::env::var("SIXMAX_HOME").ok()?);
    let (abs, run) = (home.join("data/g200"), home.join("strategies/dev"));
    if !abs.exists() || !run.exists() {
        eprintln!("no dev run or g200 card groups under $SIXMAX_HOME: skipped");
        return None;
    }
    Some(Engine::load(&abs, &run).expect("load the dev run"))
}

fn view_of(s: &State, stacks: [i32; SEATS], seat: usize, seed: u64) -> View {
    View {
        bot: seat,
        button: s.button as usize,
        stacks,
        hole: [s.players[seat].hole[0], s.players[seat].hole[1]],
        board: s.community.clone(),
        actions: s.actions.iter().map(|a| HistAction { seat: a.seat, kind: a.kind, to: a.to }).collect(),
        seed,
        human: None,
    }
}

/// What `seat` wins from `s` on (its final stack minus its stack at the
/// start of the hand), both players playing their own tables with their
/// real cards, every card dealt, the pot settled by the rules engine.
fn brute(e: &Engine, s: &State, seat: usize, opp: usize, stacks: [i32; SEATS], seed: u64) -> f64 {
    match s.phase {
        Phase::Betting => {
            let to = s.to_act as usize;
            let v = view_of(s, stacks, to, seed);
            let d = e.table_decide(&v, s, &mut SmallRng::seed_from_u64(0)).unwrap();
            let total: f64 = d.dist.iter().map(|x| x.1).sum();
            d.dist
                .iter()
                .filter(|x| x.1 > 0.0)
                .map(|&(a, p)| {
                    let mut t = s.clone();
                    t.apply(a);
                    p / total * brute(e, &t, seat, opp, stacks, seed)
                })
                .sum()
        }
        Phase::StreetComplete => {
            let in_hand = s.players.iter().filter(|p| matches!(p.status, Status::Active | Status::AllIn)).count();
            if s.street == Street::River || in_hand < 2 {
                let mut t = s.clone();
                t.advance_street();
                return (t.players[seat].stack - stacks[seat]) as f64;
            }
            let used: Vec<Card> = s.players[seat].hole.iter().chain(&s.players[opp].hole).chain(&s.community).copied().collect();
            let cards: Vec<Card> = (0..52u8).filter(|c| !used.contains(c)).collect();
            let n = cards.len() as f64;
            cards
                .iter()
                .map(|&c| {
                    let mut t = s.clone();
                    t.deck.retain(|&x| x != c);
                    t.deck.push(c);
                    t.advance_street();
                    brute(e, &t, seat, opp, stacks, seed) / n
                })
                .sum()
        }
        p => panic!("{p:?}"),
    }
}

#[test]
fn q_matches_an_independent_walk_of_the_real_game() {
    let Some(e) = engine() else { return };
    let mut rng = SmallRng::seed_from_u64(11);
    let (mut spots, mut values, mut dead_spots) = ([0usize; 2], 0usize, 0usize);
    let mut worst = 0f64;
    for seed in 0..5000u64 {
        if spots[0] >= 60 && spots[1] >= 120 {
            break;
        }
        // Equal stacks of 25bb, or uneven ones (some players short).
        let stacks: [i32; SEATS] = if seed % 2 == 0 { [50; SEATS] } else { std::array::from_fn(|_| rng.gen_range(16..=80)) };
        let mut deck: Vec<Card> = (0..52).collect();
        deck.shuffle(&mut rng);
        let mut s = State::new_table(stacks, None);
        s.button = rng.gen_range(0..SEATS) as i32;
        s.start_hand(deck);
        let hseed: u64 = rng.gen();
        let want = if seed % 3 == 0 { Street::Turn } else { Street::River };
        loop {
            match s.phase {
                Phase::StreetComplete => s.advance_street(),
                Phase::Betting => {
                    let seat = s.to_act as usize;
                    if s.street == want {
                        if let Some([a, b]) = two_left(&s) {
                            let opp = if seat == a { b } else { a };
                            let k = (want == Street::River) as usize;
                            if (k == 0 && spots[0] >= 60) || (k == 1 && spots[1] >= 120) {
                                break;
                            }
                            spots[k] += 1;
                            let hole = [s.players[seat].hole[0], s.players[seat].hole[1]];
                            let sc = Scorer { me: &e, opp: &e, seat, opp_seat: opp, hole, stacks, seed: hseed };
                            let mut one = vec![0f64; H];
                            one[hand(hole)] = 1.0;
                            let (opts, _) = e.table_play_all(&s, stacks, hseed, &one);
                            let mut real = vec![0f64; H];
                            real[hand([s.players[opp].hole[0], s.players[opp].hole[1]])] = 1.0;
                            if s.players.iter().map(|p| p.commit).sum::<i32>() > s.players[seat].commit + s.players[opp].commit {
                                dead_spots += 1;
                            }
                            for &a in &opts {
                                let mut t = s.clone();
                                t.apply(a);
                                let q = sc.value(&t, &real);
                                let b = brute(&e, &t, seat, opp, stacks, hseed);
                                let err = (q - b).abs();
                                worst = worst.max(err);
                                assert!(err < 1e-7 * b.abs().max(1.0), "seed {seed} {want:?} action {a:?}: scorer {q}, real game {b}");
                                values += 1;
                            }
                        }
                        break;
                    }
                    let v = view_of(&s, stacks, seat, hseed);
                    let r = replay(&v).unwrap();
                    let d = e.table_decide(&v, &r, &mut rng).unwrap();
                    s.apply(d.action);
                }
                _ => break,
            }
        }
    }
    assert!(spots[0] >= 30 && spots[1] >= 60, "too few spots {spots:?}");
    eprintln!("{} turn and {} river spots ({dead_spots} with dead money): {values} values agree, largest difference {worst:.2e} chips", spots[0], spots[1]);
}
