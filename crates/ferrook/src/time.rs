// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What `go` asks for, and how long to think.
//!
//! The time manager is deliberately simple. It splits the remaining time
//! evenly over the moves still to play, 30 if the GUI does not say, adds
//! most of the increment, and never plans to use more than four-fifths of
//! the clock. The result is a soft limit, after which no new iteration
//! starts, and a hard limit, three times as long, after which the search
//! stops. A reserve, the Move Overhead option, covers the time lost in
//! communication.
//!
//! An iteration that does not finish is thrown away, so the search does not
//! start one that is unlikely to finish: see [`Budget::starts_another`]. That
//! keeps the time per move near the soft limit on average. Without it, an
//! iteration begun just before the soft limit usually ran into the hard one,
//! the engine spent about twice its plan, and at 8+0.08 it spent most of its
//! clock within 25 moves.

use std::time::Duration;

use ferrook_core::Color;

/// The default of the Move Overhead option: milliseconds kept back on
/// every move for the GUI and the operating system.
pub const MOVE_OVERHEAD: u64 = 10;

/// The parameters of a `go` command. Times are in milliseconds.
#[derive(Clone, Debug, Default)]
pub struct Limits {
    pub white_time: Option<u64>,
    pub black_time: Option<u64>,
    pub white_increment: u64,
    pub black_increment: u64,
    pub moves_to_go: Option<u64>,
    pub move_time: Option<u64>,
    pub depth: Option<u32>,
    pub nodes: Option<u64>,
    /// Start no new iteration once this many nodes are searched. Not part
    /// of `go`: data generation sets it, with `nodes` as the hard limit.
    pub soft_nodes: Option<u64>,
    /// Search for a mate in this many moves.
    pub mate: Option<u32>,
    pub infinite: bool,
    /// Search without a time limit until `ponderhit` or `stop`.
    pub ponder: bool,
    /// Restrict the search to these root moves, in UCI notation.
    pub search_moves: Vec<String>,
    /// Milliseconds kept back on every move for the GUI and the operating
    /// system. Not part of `go`: it comes from the Move Overhead option.
    pub move_overhead: u64,
}

/// How long the search may run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// The time to aim for: no new iteration starts after it.
    pub soft: Duration,
    /// Stop searching at this point.
    pub hard: Duration,
    /// A fixed time, as `go movetime` asks: search until it is up, without
    /// stopping early.
    pub fixed: bool,
}

impl Budget {
    /// Whether to start another iteration, `elapsed` into the search, after
    /// one that took `last`, which came after one that took `before_last`.
    ///
    /// Each iteration is taken to last as many times longer than the one
    /// before as the last did, between 1.5 and 8 times, or 4 times when that
    /// is not known yet. On a clock, the next iteration starts only if it
    /// should then end within twice the soft limit, and before the hard one.
    pub fn starts_another(
        &self,
        elapsed: Duration,
        last: Duration,
        before_last: Option<Duration>,
    ) -> bool {
        if elapsed >= self.soft {
            return false;
        }
        if self.fixed {
            return true;
        }
        let growth = match before_last {
            Some(before) if !before.is_zero() => {
                (last.as_secs_f64() / before.as_secs_f64()).clamp(1.5, 8.0)
            }
            _ => 4.0,
        };
        elapsed + last.mul_f64(growth) <= (self.soft * 2).min(self.hard)
    }
}

impl Limits {
    /// The time budget for `side` to move, or `None` if the search has no
    /// time limit.
    pub fn budget(&self, side: Color) -> Option<Budget> {
        if self.infinite || self.ponder {
            return None;
        }
        if let Some(move_time) = self.move_time {
            let time = Duration::from_millis(move_time.saturating_sub(self.move_overhead).max(1));
            return Some(Budget {
                soft: time,
                hard: time,
                fixed: true,
            });
        }
        // If only the opponent's clock was sent, assume ours shows the same.
        let (time, increment) = match side {
            Color::White => (self.white_time.or(self.black_time)?, self.white_increment),
            Color::Black => (self.black_time.or(self.white_time)?, self.black_increment),
        };
        let available = time.saturating_sub(self.move_overhead).max(1);
        let most = available * 4 / 5;
        let moves = self.moves_to_go.map_or(30, |moves| moves.clamp(1, 50));
        let soft = (available / moves + increment * 3 / 4).min(most).max(1);
        let hard = (soft * 3).min(most).max(1);
        Some(Budget {
            soft: Duration::from_millis(soft),
            hard: Duration::from_millis(hard),
            fixed: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock(white: u64, increment: u64, moves_to_go: Option<u64>) -> Limits {
        Limits {
            white_time: Some(white),
            black_time: Some(white),
            white_increment: increment,
            black_increment: increment,
            moves_to_go,
            move_overhead: MOVE_OVERHEAD,
            ..Limits::default()
        }
    }

    fn millis(budget: Budget) -> (u128, u128) {
        (budget.soft.as_millis(), budget.hard.as_millis())
    }

    #[test]
    fn sudden_death_with_increment() {
        // 1+0.01: 990 ms after overhead, a thirtieth of it plus most of the
        // increment.
        let budget = clock(1_000, 10, None).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (40, 120));
        let budget = clock(8_000, 80, None).budget(Color::Black).unwrap();
        assert_eq!(millis(budget), (326, 978));
    }

    #[test]
    fn never_more_than_four_fifths_of_the_clock() {
        // The last move before the time control.
        let budget = clock(1_000, 0, Some(1)).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (792, 792));
        // Almost no time left.
        let budget = clock(5, 0, None).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (1, 1));
    }

    #[test]
    fn fixed_and_unlimited_searches() {
        let move_time = Limits {
            move_time: Some(100),
            move_overhead: MOVE_OVERHEAD,
            ..Limits::default()
        };
        assert_eq!(millis(move_time.budget(Color::White).unwrap()), (90, 90));
        let infinite = Limits {
            infinite: true,
            ..clock(1_000, 0, None)
        };
        assert_eq!(infinite.budget(Color::White), None);
        let ponder = Limits {
            ponder: true,
            ..clock(1_000, 0, None)
        };
        assert_eq!(ponder.budget(Color::White), None);
        let depth = Limits {
            depth: Some(5),
            ..Limits::default()
        };
        assert_eq!(depth.budget(Color::White), None);
    }

    #[test]
    fn a_larger_overhead_leaves_less_time() {
        // 900 ms to share: 30 per move plus 7 of the increment.
        let slow_link = Limits {
            move_overhead: 100,
            ..clock(1_000, 10, None)
        };
        assert_eq!(millis(slow_link.budget(Color::White).unwrap()), (37, 111));
    }

    #[test]
    fn another_iteration_starts_only_if_it_should_finish() {
        let ms = Duration::from_millis;
        // 300 ms to aim for, 900 at most.
        let clock = clock(9_010, 0, None).budget(Color::White).unwrap();
        assert_eq!(millis(clock), (300, 900));
        // 50 ms in, iterations growing fourfold: the next ends near 210 ms.
        assert!(clock.starts_another(ms(50), ms(40), Some(ms(10))));
        // 200 ms in, growing fivefold: it would end near 950 ms, so stop.
        assert!(!clock.starts_another(ms(200), ms(150), Some(ms(30))));
        // Fourfold when the growth is not known yet.
        assert!(clock.starts_another(ms(100), ms(100), None));
        assert!(!clock.starts_another(ms(130), ms(130), None));
        // The growth is capped at eight times.
        assert!(clock.starts_another(ms(60), ms(60), Some(Duration::from_micros(10))));
        // Never after the soft limit.
        assert!(!clock.starts_another(ms(300), ms(1), Some(ms(1))));
        // A fixed time is used to the end.
        let fixed = Limits {
            move_time: Some(310),
            move_overhead: MOVE_OVERHEAD,
            ..Limits::default()
        };
        let fixed = fixed.budget(Color::White).unwrap();
        assert!(fixed.starts_another(ms(200), ms(150), Some(ms(30))));
        assert!(!fixed.starts_another(ms(300), ms(1), None));
    }

    #[test]
    fn a_missing_clock_borrows_the_other_one() {
        let only_black = Limits {
            black_time: Some(1_000),
            ..Limits::default()
        };
        assert!(only_black.budget(Color::White).is_some());
    }
}
