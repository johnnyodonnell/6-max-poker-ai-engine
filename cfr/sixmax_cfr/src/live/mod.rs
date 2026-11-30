//! Live solving: at a turn or river decision in a two-player pot against
//! the human, solve the rest of the hand from the start of the current
//! street instead of looking the decision up in the table. Adapted from the
//! heads-up engine's live solver (unsafe re-solving, no range hedges), with
//! the dead money of players who folded earlier in the pot.

pub mod gpu;
pub mod showdown;
pub mod solver;
pub mod subgame;

#[cfg(test)]
mod tests;
