// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What `go` asks for, and how long to think.
//!
//! The time manager is deliberately simple. It splits the remaining time
//! evenly over the moves still to play, 30 if the GUI does not say, adds
//! some of the increment, takes off the Move Overhead option, the time
//! each move loses in communication, and never plans to use more than
//! four-fifths of the clock. The result is a soft limit, after which no
//! new iteration starts, and a hard limit, three times as long, after
//! which the search stops.
//!
//! The increment counts for three quarters while the clock holds at least
//! 10 increments, then less and less, down to nothing at 2. Without that,
//! a search that overshoots its plan by a factor k, as iterations that
//! end late make it do, settles the clock near 30 · inc · (1/k − 3/4),
//! which reaches zero at k = 4/3: at 8+0.08 one side in ten fell below
//! 180 ms, and a hiccup of a few tens of milliseconds lost on time. With
//! it, the clock settles between about 0.35 and 0.75 s at 8+0.08 for any
//! k up to 3.
//!
//! That reserve, about nine increments, protects a small increment; with a
//! big one it only hoards: at 1+2 the clock settled near 19 s. So the
//! increments are counted in units of at most [`RESERVE_UNIT`]: of a bigger
//! increment, the part beyond the unit is spent in full, fading over the
//! same window as the rest, and the reserve stays that of a 100 ms
//! increment, until the cap of four-fifths of the clock takes over.
//!
//! Of an iteration that does not finish, at most a better move is kept, so the
//! search does not start one that is unlikely to finish: see
//! [`Budget::starts_another`]. That keeps the time per move near the soft limit
//! on average. Without it, an iteration begun just before the soft limit
//! usually ran into the hard one, the engine spent about twice its plan, and at
//! 8+0.08 it spent most of its clock within 25 moves.

use std::time::Duration;

use ferrook_core::Color;

/// The default of the Move Overhead option: milliseconds kept back on
/// every move for the GUI and the operating system.
pub const MOVE_OVERHEAD: u64 = 5;

/// The largest increment, in milliseconds, that the clock's reserve is
/// measured in: see the module's description.
pub const RESERVE_UNIT: u64 = 100;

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
    /// The most pieces a position may have for the search to consult the
    /// Syzygy tablebases, if any are loaded; 0 for never. Not part of `go`:
    /// it comes from the SyzygyProbeLimit option.
    pub syzygy_probe_limit: u32,
    /// The least remaining depth at which the search probes a position with
    /// exactly `syzygy_probe_limit` pieces; fewer are probed at any depth.
    /// From the SyzygyProbeDepth option.
    pub syzygy_probe_depth: u32,
    /// Whether the fifty-move rule turns a tablebase win or loss it would
    /// cut short into a draw: the Syzygy50MoveRule option.
    pub syzygy_rule50: bool,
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
    /// one that took `last`, which came after one that took `before_last`,
    /// with the soft limit scaled by `scale` (see [`time_scale`]).
    ///
    /// Each iteration is taken to last as many times longer than the one
    /// before as the last did, between 1.5 and 8 times, or 4 times when that
    /// is not known yet. On a clock, the next iteration starts only if it
    /// should then end within twice the scaled soft limit, and before the
    /// hard one. A fixed time is not scaled.
    pub fn starts_another(
        &self,
        elapsed: Duration,
        last: Duration,
        before_last: Option<Duration>,
        scale: f64,
    ) -> bool {
        if self.fixed {
            return elapsed < self.soft;
        }
        let soft = self.soft.mul_f64(scale);
        if elapsed >= soft {
            return false;
        }
        let growth = match before_last {
            Some(before) if !before.is_zero() => {
                (last.as_secs_f64() / before.as_secs_f64()).clamp(1.5, 8.0)
            }
            _ => 4.0,
        };
        elapsed + last.mul_f64(growth) <= (soft * 2).min(self.hard)
    }
}

/// The depth from which [`time_scale`] applies: earlier iterations change
/// their best move too easily to tell anything.
pub const TIME_SCALE_MIN_DEPTH: u32 = 4;

/// How much of its soft limit the search should use, from how settled it
/// is: `stable` counts the iterations in a row that kept the best move,
/// and `drop` is how far, in centipawns, the score fell in the last one.
/// A best move that has just changed earns half as long again; one kept
/// four times or more, about two thirds of the plan. A falling score adds
/// up to two thirds, at a fall of a pawn. The ideas are the usual ones of
/// time management (Chess Programming Wiki, "Time Management"); the
/// numbers are a first guess, for SPSA to tune.
pub fn time_scale(stable: u32, drop: i32) -> f64 {
    const STABILITY: [f64; 5] = [1.5, 1.2, 1.0, 0.85, 0.7];
    let stability = STABILITY[stable.min(4) as usize];
    stability * (1.0 + f64::from(drop.clamp(0, 100)) / 150.0)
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
        // Three quarters of the increment above 10 units on the clock, none
        // below 2, and in between in proportion; the part of the increment
        // beyond the unit counts in full, in the same proportion.
        let unit = increment.min(RESERVE_UNIT);
        let ramp = time.saturating_sub(2 * unit).min(8 * unit);
        let planned_increment = if unit == 0 {
            0
        } else {
            3 * ramp / 32 + (increment - unit) * ramp / (8 * unit)
        };
        let soft = (time / moves + planned_increment)
            .saturating_sub(self.move_overhead)
            .min(most)
            .max(1);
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
        // 1+0.01: a thirtieth of the clock, 33 ms, plus three quarters of
        // the increment, 7, less the 5 ms overhead.
        let budget = clock(1_000, 10, None).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (35, 105));
        // 8+0.08: 266 + 60 - 5.
        let budget = clock(8_000, 80, None).budget(Color::Black).unwrap();
        assert_eq!(millis(budget), (321, 963));
    }

    #[test]
    fn the_increment_counts_less_on_a_low_clock() {
        // At 8+0.08: three quarters of the increment from 10 increments
        // (800 ms) up, none at 2 (160 ms) and below.
        let soft = |time| millis(clock(time, 80, None).budget(Color::White).unwrap());
        assert_eq!(soft(1_600), (108, 324)); // 53 + 60 - 5
        assert_eq!(soft(800), (81, 243)); // 26 + 60 - 5
        assert_eq!(soft(400), (30, 90)); // 13 + 22 - 5
        assert_eq!(soft(160), (1, 3)); // 5 + 0 - 5, but at least 1
    }

    #[test]
    fn a_big_increment_is_spent_almost_whole() {
        // 1+2 with 20 s left: a thirtieth of the clock, 666 ms, plus three
        // quarters of the 100 ms unit, 75, plus the other 1,900 ms of the
        // increment, less the 5 ms overhead.
        let soft = |time| millis(clock(time, 2_000, None).budget(Color::White).unwrap());
        assert_eq!(soft(20_000), (2_636, 7_908));
        // Below 10 units (1 s) the whole increment fades, as a 100 ms one
        // would: with 600 ms, half of it counts (20 + 37 + 950 - 5), but no
        // more than four-fifths of the clock.
        assert_eq!(soft(600), (476, 476));
        // Up to the unit, nothing changes: 10 s at 100 ms is 333 + 75 - 5.
        let budget = clock(10_000, 100, None).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (403, 1_209));
    }

    #[test]
    fn never_more_than_four_fifths_of_the_clock() {
        // The last move before the time control.
        let budget = clock(1_000, 0, Some(1)).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (796, 796));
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
        assert_eq!(millis(move_time.budget(Color::White).unwrap()), (95, 95));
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
    fn the_overhead_is_paid_on_every_move() {
        // A minute of sudden death over a link that loses 100 ms a move:
        // 2,000 ms a move, less the 100 lost.
        let slow_link = Limits {
            move_overhead: 100,
            ..clock(60_000, 0, None)
        };
        assert_eq!(
            millis(slow_link.budget(Color::White).unwrap()),
            (1_900, 5_700)
        );
        // With one second left and 10 ms of increment, each move costs more
        // in overhead than it brings: no time to think beyond the minimum.
        let slow_link = Limits {
            move_overhead: 100,
            ..clock(1_000, 10, None)
        };
        assert_eq!(millis(slow_link.budget(Color::White).unwrap()), (1, 3));
    }

    #[test]
    fn another_iteration_starts_only_if_it_should_finish() {
        let ms = Duration::from_millis;
        // 300 ms to aim for, 900 at most: 9,150 / 30 - 5.
        let clock = clock(9_150, 0, None).budget(Color::White).unwrap();
        assert_eq!(millis(clock), (300, 900));
        // 50 ms in, iterations growing fourfold: the next ends near 210 ms.
        assert!(clock.starts_another(ms(50), ms(40), Some(ms(10)), 1.0));
        // 200 ms in, growing fivefold: it would end near 950 ms, so stop.
        assert!(!clock.starts_another(ms(200), ms(150), Some(ms(30)), 1.0));
        // Fourfold when the growth is not known yet.
        assert!(clock.starts_another(ms(100), ms(100), None, 1.0));
        assert!(!clock.starts_another(ms(130), ms(130), None, 1.0));
        // The growth is capped at eight times.
        assert!(clock.starts_another(ms(60), ms(60), Some(Duration::from_micros(10)), 1.0));
        // Never after the soft limit.
        assert!(!clock.starts_another(ms(300), ms(1), Some(ms(1)), 1.0));
        // A fixed time is used to the end.
        let fixed = Limits {
            move_time: Some(305),
            move_overhead: MOVE_OVERHEAD,
            ..Limits::default()
        };
        let fixed = fixed.budget(Color::White).unwrap();
        assert!(fixed.starts_another(ms(200), ms(150), Some(ms(30)), 1.0));
        assert!(!fixed.starts_another(ms(300), ms(1), None, 1.0));
    }

    #[test]
    fn the_soft_limit_scales_with_how_settled_the_search_is() {
        let ms = Duration::from_millis;
        // 300 ms to aim for, 900 at most.
        let clock = clock(9_150, 0, None).budget(Color::White).unwrap();
        // At 250 ms, a stable best move (0.7: 210 ms) stops the search, a
        // best move that just changed (1.5: 450 ms) goes on, if the next
        // iteration should end in time.
        assert!(!clock.starts_another(ms(250), ms(20), Some(ms(10)), time_scale(4, 0)));
        assert!(clock.starts_another(ms(250), ms(20), Some(ms(10)), time_scale(0, 0)));
        // Never past the hard limit, whatever the scale: doubling from
        // 200 ms at 520 ms would end at 920 ms, past the 900 ms limit.
        assert!(!clock.starts_another(ms(520), ms(200), Some(ms(100)), 2.5));
        // A fixed time ignores the scale.
        let fixed = Limits {
            move_time: Some(305),
            move_overhead: MOVE_OVERHEAD,
            ..Limits::default()
        };
        let fixed = fixed.budget(Color::White).unwrap();
        assert!(fixed.starts_another(ms(250), ms(20), None, 0.5));
        assert!(!fixed.starts_another(ms(300), ms(1), None, 2.0));
    }

    #[test]
    fn the_scale_grows_with_changes_and_falls() {
        assert_eq!(time_scale(0, 0), 1.5);
        assert_eq!(time_scale(2, 0), 1.0);
        assert_eq!(time_scale(9, 0), 0.7);
        // A fall of a pawn or more adds two thirds; a rise adds nothing.
        assert!((time_scale(2, 150) - 5.0 / 3.0).abs() < 1e-9);
        assert_eq!(time_scale(2, -50), 1.0);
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
