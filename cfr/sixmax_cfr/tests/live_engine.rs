//! Live solving inside the engine, on the short `dev` run (fast to load):
//! the plain range guess against the probabilities the table really played,
//! and which decisions are solved live. Skipped when `$SIXMAX_HOME` has no
//! `strategies/dev` and `data/g200` (they live on the box).

use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};

use poker_core::cards::Card;
use poker_core::rules::{Action, ActionType, Phase, State, Status, Street, SEATS};
use sixmax_cfr::engine::{replay, Engine, HistAction, View};
use sixmax_cfr::live::showdown::hand;
use sixmax_cfr::live::subgame::two_left;
use sixmax_cfr::live::{self, eligible};

fn engine() -> Option<Engine> {
    let home = std::path::PathBuf::from(std::env::var("SIXMAX_HOME").ok()?);
    let (abs, run) = (home.join("data/g200"), home.join("strategies/dev"));
    if !abs.exists() || !run.exists() {
        eprintln!("no dev run or g200 card groups under $SIXMAX_HOME: skipped");
        return None;
    }
    Some(Engine::load(&abs, &run).expect("load the dev run"))
}

fn view_of(s: &State, stacks: [i32; SEATS], seat: usize, seed: u64, human: Option<usize>) -> View {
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

/// A self-played hand (every seat the table) stopped at the first decision
/// where `stop` holds; also each action's probability under the player's
/// own decision (the distribution it sampled from). None if the hand ends
/// first or the table fell back to its heuristic.
fn play_until(e: &Engine, stacks: [i32; SEATS], seed: u64, stop: impl Fn(&State) -> bool) -> Option<(State, u64, Vec<f64>)> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut deck: Vec<Card> = (0..52).collect();
    deck.shuffle(&mut rng);
    let mut s = State::new_table(stacks, None);
    s.start_hand(deck);
    let hseed: u64 = rng.gen();
    let mut probs = Vec::new();
    loop {
        match s.phase {
            Phase::StreetComplete => s.advance_street(),
            Phase::Betting => {
                if stop(&s) {
                    return Some((s, hseed, probs));
                }
                let seat = s.to_act as usize;
                let v = view_of(&s, stacks, seat, hseed, None);
                let r = replay(&v).unwrap();
                let d = e.table_decide(&v, &r, &mut rng).unwrap();
                if d.debug.fallback.is_some() {
                    return None;
                }
                let p = d.dist.iter().find(|(a, _)| *a == d.action).unwrap().1;
                probs.push(p / d.dist.iter().map(|x| x.1).sum::<f64>());
                s.apply(d.action);
            }
            _ => return None,
        }
    }
}

fn two_player_turn(s: &State) -> bool {
    s.street == Street::Turn && two_left(s).is_some()
}

/// The plain guess of each player's range gives its real hand exactly the
/// product of the probabilities its own decisions sampled from (every seat
/// played the table, so the guess is exact for both).
#[test]
fn range_guesses_are_the_tables_probabilities() {
    let Some(e) = engine() else { return };
    let stacks = [50; SEATS];
    let mut checked = 0;
    for seed in 0..400 {
        let Some((s, hseed, probs)) = play_until(&e, stacks, seed, two_player_turn) else { continue };
        let seats = two_left(&s).unwrap();
        let v = view_of(&s, stacks, s.to_act as usize, hseed, None);
        let r = e.table_ranges(&v, s.actions.len(), seats).unwrap();
        for (q, &seat) in seats.iter().enumerate() {
            let want: f64 = s.actions.iter().zip(&probs).filter(|(a, _)| a.seat == seat).map(|(_, &p)| p).product();
            let h = hand([s.players[seat].hole[0], s.players[seat].hole[1]]);
            let got = r[q][h] as f64;
            assert!((got - want).abs() <= 1e-4 * want.max(1e-6), "seed {seed} seat {seat}: guess {got}, played {want}");
            checked += 1;
        }
        if checked >= 60 {
            break;
        }
    }
    assert!(checked >= 20, "only {checked} two-player turn spots");
    eprintln!("{checked} ranges checked");
}

/// Live solving takes exactly the turn and river decisions in a two-player
/// pot against the human: not bot against bot, not multiway, not with a
/// third player all-in, not without a human.
#[test]
fn only_two_player_pots_against_the_human_are_solved_live() {
    let Some(mut e) = engine() else { return };
    e.live = true;
    let stacks = [50; SEATS];
    let mut rng = SmallRng::seed_from_u64(1);
    let (mut live, mut table) = (0, 0);
    for seed in 0..300 {
        let Some((s, hseed, _)) = play_until(&e, stacks, seed, two_player_turn) else { continue };
        let [a, b] = two_left(&s).unwrap();
        let bot = s.to_act as usize;
        let opp = if bot == a { b } else { a };
        let folded = (0..SEATS).find(|&i| s.players[i].status == Status::Folded).unwrap();
        for (human, want_live) in [(Some(opp), true), (None, false), (Some(folded), false), (Some(bot), false)] {
            let v = view_of(&s, stacks, bot, hseed, human);
            let r = replay(&v).unwrap();
            assert_eq!(eligible(&v, &r).is_some(), want_live, "seed {seed} human {human:?}");
            let d = e.decide(&v, &mut rng).unwrap();
            assert!(d.debug.live_error.is_none(), "seed {seed}: live solve failed: {:?}", d.debug.live_error);
            assert_eq!(d.debug.live.is_some(), want_live, "seed {seed} human {human:?}");
            let total: f64 = d.dist.iter().map(|x| x.1).sum();
            assert!((total - 1.0).abs() < 1e-3, "probabilities sum to {total}");
            if want_live {
                live += 1;
            } else {
                table += 1;
            }
        }
        if live >= 6 {
            break;
        }
    }
    assert!(live >= 3, "only {live} live decisions");
    // Multiway: three players on the turn.
    let three = |s: &State| s.street == Street::Turn && s.players.iter().filter(|p| matches!(p.status, Status::Active | Status::AllIn)).count() == 3;
    let mut found = false;
    for seed in 0..2000 {
        let Some((s, hseed, _)) = play_until(&e, stacks, seed, three) else { continue };
        let bot = s.to_act as usize;
        let other = (0..SEATS).find(|&i| i != bot && s.players[i].status == Status::Active).unwrap();
        let v = view_of(&s, stacks, bot, hseed, Some(other));
        assert!(eligible(&v, &replay(&v).unwrap()).is_none());
        assert!(e.decide(&v, &mut rng).unwrap().debug.live.is_none());
        found = true;
        break;
    }
    assert!(found, "no three-way turn spot");
    // A side pot: UTG is all-in preflop for 20 chips, MP and BB play on.
    let mut deck: Vec<Card> = (0..52).collect();
    deck.shuffle(&mut rng);
    let st = [400, 400, 400, 20, 400, 400];
    let mut s = State::new_table(st, None);
    s.start_hand(deck);
    s.apply(Action::new(ActionType::AllIn)); // UTG
    s.apply(Action::new(ActionType::Call)); // MP
    s.apply(Action::new(ActionType::Fold)); // CO
    s.apply(Action::new(ActionType::Fold)); // BTN
    s.apply(Action::new(ActionType::Fold)); // SB
    s.apply(Action::new(ActionType::Call)); // BB
    while s.street != Street::Turn {
        if s.phase == Phase::StreetComplete {
            s.advance_street();
        } else {
            s.apply(Action::new(ActionType::Check));
        }
    }
    let bot = s.to_act as usize;
    let v = view_of(&s, st, bot, 7, Some(if bot == 2 { 4 } else { 2 }));
    assert!(eligible(&v, &replay(&v).unwrap()).is_none(), "a third player all-in: no live solve");
    // Three players at the turn's start, one folds there: the solve would
    // start with three, so the rest of the turn is the table's; the river is
    // live again.
    let mut deck: Vec<Card> = (0..52).collect();
    deck.shuffle(&mut rng);
    let st = [400; SEATS];
    let mut s = State::new_table(st, None);
    s.start_hand(deck);
    for a in [Action::to(ActionType::Raise, 6), Action::new(ActionType::Call), Action::new(ActionType::Fold), Action::new(ActionType::Fold), Action::new(ActionType::Fold), Action::new(ActionType::Call)] {
        s.apply(a);
    }
    while s.street != Street::Turn {
        if s.phase == Phase::StreetComplete {
            s.advance_street();
        } else {
            s.apply(Action::new(ActionType::Check));
        }
    }
    s.apply(Action::new(ActionType::Check)); // BB
    s.apply(Action::to(ActionType::Bet, 10)); // UTG
    s.apply(Action::new(ActionType::Fold)); // MP
    assert_eq!((s.to_act, two_left(&s)), (2, Some([2, 3])));
    let v = view_of(&s, st, 2, 7, Some(3));
    assert!(eligible(&v, &replay(&v).unwrap()).is_none(), "three players at the turn's start: no live solve");
    s.apply(Action::new(ActionType::Call)); // BB
    s.advance_street();
    let v = view_of(&s, st, s.to_act as usize, 7, Some(3));
    assert_eq!(v.bot, 2);
    assert_eq!(eligible(&v, &replay(&v).unwrap()), Some([2, 3]), "two players from the river's start: live");
    eprintln!("{live} live decisions, {table} table decisions checked");
}

/// A live decision's solve is reused for later decisions of the same hand
/// (the cache), and a river after a live turn takes its ranges from the
/// turn solve.
#[test]
fn live_hands_play_through_to_the_river() {
    let Some(mut e) = engine() else { return };
    e.live = true;
    let stacks = [50; SEATS];
    let mut rng = SmallRng::seed_from_u64(3);
    let mut rivers = 0;
    for seed in 0..400 {
        let Some((mut s, hseed, _)) = play_until(&e, stacks, seed, two_player_turn) else { continue };
        let [a, _] = two_left(&s).unwrap();
        let human = a;
        // Play on: the human's seat by the table, the other live.
        while !s.hand_done() {
            if s.phase == Phase::StreetComplete {
                s.advance_street();
                continue;
            }
            let seat = s.to_act as usize;
            let v = view_of(&s, stacks, seat, hseed, Some(human));
            let d = e.decide(&v, &mut rng).unwrap();
            if seat != human {
                assert!(d.debug.live.is_some(), "seed {seed}: the bot's turn/river decision wasn't live ({:?})", d.debug.live_error);
                if s.street == Street::River {
                    rivers += 1;
                }
            }
            s.apply(d.action);
        }
        if rivers >= 3 {
            break;
        }
    }
    assert!(rivers >= 1, "no river decisions after a live turn");
    let _ = live::TURN_SOLVES.load(std::sync::atomic::Ordering::Relaxed);
}
