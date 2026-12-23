// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What `go` asks for, and how long to think.
//!
//! The time manager is deliberately simple. It splits the remaining time
//! evenly over the moves still to play, 24 if the GUI does not say, adds
//! some of the increment, takes off the Move Overhead option, the time
//! each move loses in communication, and never plans to use more than
//! four-fifths of the clock. The result is a soft limit, after which no
//! new iteration starts, and a hard limit, four times as long, after which
//! the search stops. The soft limit grows and shrinks with how settled the
//! search is: see [`time_scale`].
//!
//! The increment counts for three quarters while the clock holds at least
//! 10 increments, then less and less, down to nothing at 2. Without that,
//! a search that overshoots its plan by a factor k, as iterations that
//! end late make it do, settles the clock near 24 · inc · (1/k − 3/4),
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

use crate::tune;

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
    /// should then end within three times the scaled soft limit, and before
    /// the hard one. A fixed time is not scaled.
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
        let most = soft.mul_f64(f64::from(tune::time_most()) / 100.0);
        elapsed + last.mul_f64(growth) <= most.min(self.hard)
    }
}

/// The depth from which [`time_scale`] applies: earlier iterations change
/// their best move too easily to tell anything.
pub const TIME_SCALE_MIN_DEPTH: u32 = 4;

/// What an iteration leaves behind that tells how settled the search is.
#[derive(Clone, Copy, Debug)]
pub struct Signs {
    /// How many iterations in a row kept the best move.
    pub stable: u32,
    /// How far, in centipawns, the score fell in the last iteration.
    pub drop: i32,
    /// How far, in centipawns, it lies from the root's static evaluation, if
    /// there is one.
    pub doubt: Option<i32>,
    /// The share of the nodes so far that went into the best move.
    pub effort: f64,
}

/// How much of its soft limit the search should use, from how settled it is.
///
/// A best move that has just changed earns half as long again; one kept four
/// times or more, about two thirds of the plan. A falling score adds up to
/// two thirds, at a fall of a pawn. The larger the share of the nodes that
/// went into the best move, the less the others threaten to replace it, and
/// the less time it takes. A score far from what the evaluation says of the
/// position itself is worth a closer look. (The first three ideas are in the
/// Chess Programming Wiki's "Time Management"; the clean-room reports of M2 and
/// M4 found them in Stockfish, Reckless, Viridithas and Ethereal, the share of
/// the nodes in Weiss too, and M7's second one found the last in Caissa.)
pub fn time_scale(signs: Signs) -> f64 {
    let stability = match signs.stable {
        0 => tune::time_changed(),
        1 => tune::time_kept_once(),
        2 => tune::time_kept_twice(),
        3 => tune::time_kept_thrice(),
        _ => tune::time_settled(),
    };
    let falling = 1.0 + f64::from(signs.drop.clamp(0, 100) * tune::time_drop()) / 15_000.0;
    let usual = f64::from(tune::time_usual_effort()) / 100.0;
    let contested = 1.0 + f64::from(tune::time_effort()) / 100.0 * (usual - signs.effort);
    let doubtful = signs.doubt.map_or(1.0, |doubt| {
        1.0 + f64::from(tune::time_doubt() * (doubt.abs().min(200) - 40)) / 20_000.0
    });
    f64::from(stability) / 100.0 * falling * contested.max(0.5) * doubtful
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
        let moves = self
            .moves_to_go
            .map_or(tune::time_horizon() as u64, |moves| moves.clamp(1, 50));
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
        let hard = (soft * tune::time_hard() as u64 / 100).min(most).max(1);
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
        // 1+0.01: a 24th of the clock, 41 ms, plus three quarters of the
        // increment, 7, less the 5 ms overhead.
        let budget = clock(1_000, 10, None).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (43, 172));
        // 8+0.08: 333 + 60 - 5.
        let budget = clock(8_000, 80, None).budget(Color::Black).unwrap();
        assert_eq!(millis(budget), (388, 1_552));
    }

    #[test]
    fn the_increment_counts_less_on_a_low_clock() {
        // At 8+0.08: three quarters of the increment from 10 increments
        // (800 ms) up, none at 2 (160 ms) and below.
        let soft = |time| millis(clock(time, 80, None).budget(Color::White).unwrap());
        assert_eq!(soft(1_600), (121, 484)); // 66 + 60 - 5
        assert_eq!(soft(800), (88, 352)); // 33 + 60 - 5
        assert_eq!(soft(400), (33, 132)); // 16 + 22 - 5
        assert_eq!(soft(160), (1, 4)); // 6 + 0 - 5
        assert_eq!(soft(100), (1, 4)); // 4 + 0 - 5, but at least 1
    }

    #[test]
    fn a_big_increment_is_spent_almost_whole() {
        // 1+2 with 20 s left: a 24th of the clock, 833 ms, plus three quarters
        // of the 100 ms unit, 75, plus the other 1,900 ms of the increment,
        // less the 5 ms overhead.
        let soft = |time| millis(clock(time, 2_000, None).budget(Color::White).unwrap());
        assert_eq!(soft(20_000), (2_803, 11_212));
        // Below 10 units (1 s) the whole increment fades, as a 100 ms one
        // would: with 600 ms, half of it counts (25 + 37 + 950 - 5), but no
        // more than four-fifths of the clock.
        assert_eq!(soft(600), (476, 476));
        // Up to the unit, nothing changes: 10 s at 100 ms is 416 + 75 - 5.
        let budget = clock(10_000, 100, None).budget(Color::White).unwrap();
        assert_eq!(millis(budget), (486, 1_944));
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
        // 2,500 ms a move, less the 100 lost.
        let slow_link = Limits {
            move_overhead: 100,
            ..clock(60_000, 0, None)
        };
        assert_eq!(
            millis(slow_link.budget(Color::White).unwrap()),
            (2_400, 9_600)
        );
        // With one second left and 10 ms of increment, each move costs more
        // in overhead than it brings: no time to think beyond the minimum.
        let slow_link = Limits {
            move_overhead: 100,
            ..clock(1_000, 10, None)
        };
        assert_eq!(millis(slow_link.budget(Color::White).unwrap()), (1, 4));
    }

    #[test]
    fn another_iteration_starts_only_if_it_should_finish() {
        let ms = Duration::from_millis;
        // 300 ms to aim for, 1,200 at most: 7,320 / 24 - 5.
        let clock = clock(7_320, 0, None).budget(Color::White).unwrap();
        assert_eq!(millis(clock), (300, 1_200));
        // 50 ms in, iterations growing fourfold: the next ends near 210 ms.
        assert!(clock.starts_another(ms(50), ms(40), Some(ms(10)), 1.0));
        // 200 ms in, growing fivefold: it would end near 950 ms, past three
        // times the soft limit, so stop.
        assert!(!clock.starts_another(ms(200), ms(150), Some(ms(30)), 1.0));
        // Fourfold when the growth is not known yet.
        assert!(clock.starts_another(ms(170), ms(170), None, 1.0));
        assert!(!clock.starts_another(ms(190), ms(190), None, 1.0));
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

    /// Signs that leave the time as planned, but for the best move's age.
    fn kept(stable: u32) -> Signs {
        Signs {
            stable,
            drop: 0,
            doubt: Some(40),
            effort: 0.7,
        }
    }

    #[test]
    fn the_soft_limit_scales_with_how_settled_the_search_is() {
        let ms = Duration::from_millis;
        // 300 ms to aim for, 1,200 at most.
        let clock = clock(7_320, 0, None).budget(Color::White).unwrap();
        // At 250 ms, a stable best move (0.7: 210 ms) stops the search, a
        // best move that just changed (1.5: 450 ms) goes on, if the next
        // iteration should end in time.
        let (settled, changed) = (time_scale(kept(4)), time_scale(kept(0)));
        assert!(!clock.starts_another(ms(250), ms(20), Some(ms(10)), settled));
        assert!(clock.starts_another(ms(250), ms(20), Some(ms(10)), changed));
        // Never past the hard limit, whatever the scale: doubling from
        // 300 ms at 620 ms would end at 1,220 ms.
        assert!(!clock.starts_another(ms(620), ms(300), Some(ms(150)), 2.5));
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
    fn the_scale_grows_with_changes_falls_and_doubts() {
        let near = |signs: Signs, expected: f64| {
            let scale = time_scale(signs);
            assert!((scale - expected).abs() < 1e-9, "{signs:?}: {scale}");
        };
        near(kept(0), 1.5);
        near(kept(2), 1.0);
        near(kept(9), 0.7);
        let usual = kept(2);
        // A fall of a pawn or more adds two thirds; a rise adds nothing.
        near(Signs { drop: 150, ..usual }, 5.0 / 3.0);
        near(Signs { drop: -50, ..usual }, 1.0);
        // A best move that took every node leaves about half of the time; one
        // that took few adds half as much again and more.
        near(
            Signs {
                effort: 1.0,
                ..usual
            },
            0.55,
        );
        near(
            Signs {
                effort: 0.3,
                ..usual
            },
            1.6,
        );
        // A score two pawns off the evaluation, either way, adds a fifth; one
        // that agrees with it saves a twentieth. In check there is none.
        for doubt in [-250, 250] {
            near(
                Signs {
                    doubt: Some(doubt),
                    ..usual
                },
                1.2,
            );
        }
        near(
            Signs {
                doubt: Some(0),
                ..usual
            },
            0.95,
        );
        near(
            Signs {
                doubt: None,
                ..usual
            },
            1.0,
        );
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
