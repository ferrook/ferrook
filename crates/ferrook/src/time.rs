// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What `go` asks for, and how long to think.
//!
//! The time manager is deliberately simple. It splits the remaining time
//! over the moves still to play (about two dozen if the GUI does not say;
//! if it does, the next move gets more than those after it), adds some of
//! the increment, takes off what each move loses on its way to the GUI, and
//! never plans to use more than four-fifths of the clock. The result is a soft
//! limit, after which no new iteration starts, and a hard limit, several times
//! as long, after which the search stops. The soft limit grows and shrinks with
//! how settled the search is (see [`time_scale`]), and is longer for the side
//! ahead on the clock than for the one behind. The numbers are options of a
//! tune build: see [`tune`].
//!
//! The increment counts for three quarters while the clock holds at least
//! 10 increments, then less and less, down to nothing at 2. Without that,
//! a search that overshoots its plan of n moves by a factor k, as iterations
//! that end late make it do, settles the clock near n · inc · (1/k − 3/4),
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
//! What a move loses on its way, the engine sees itself, by the clock that the
//! next `go` brings (the clean-room reader of M7 found this in Minic; RubiChess
//! measured it before, and Incipit, Cadence and others measure it, too). Until
//! then it takes the Move Overhead option for it, which also says what a single
//! move may lose at most, or twice the usual delay if that is more. Where the
//! increment pays for the delay, it comes off each move's share once. What it
//! does not pay for adds up. Up to a time control, the delays of all moves
//! still to play come off the clock first. In a game of unknown length a share
//! s becomes s² / (s + r), r being the delay of a few moves, so that a large
//! share loses little of itself and a small one most. (Other programs keep back
//! the delays of several moves, too, in other forms: Stockfish, Weiss, Berserk,
//! Integral and Minic.)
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

/// The default of the Move Overhead option: the milliseconds that a move may
/// lose at most between the engine and the GUI's clock.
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
    /// How many nodes to search, by all threads together.
    pub nodes: Option<u64>,
    /// Start no new iteration once this many nodes are searched. Not part
    /// of `go`: data generation sets it, with `nodes` as the hard limit.
    pub soft_nodes: Option<u64>,
    /// Search for a mate in this many moves.
    pub mate: Option<u32>,
    pub infinite: bool,
    /// Search while the opponent is thinking, on the position after the move
    /// expected of them. No limit of time ends the search before `ponderhit`;
    /// `move_time` counts from there on, the clock's limits from the start.
    pub ponder: bool,
    /// Restrict the search to these root moves, in UCI notation.
    pub search_moves: Vec<String>,
    /// The milliseconds that a move may lose at most between the engine and the
    /// GUI's clock. Not part of `go`: it comes from the Move Overhead option.
    pub move_overhead: u64,
    /// Milliseconds that a move has lost on its way so far, by the clock; `None`
    /// before the first one is known. Not part of `go`: [`crate::uci`] measures
    /// it.
    pub delay: Option<u64>,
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
    /// Whether the info lines also say how often such a score wins, draws
    /// and loses: the UCI_ShowWDL option.
    pub show_wdl: bool,
    /// How many of the root's moves get a line of their own, the best ones:
    /// the MultiPV option. 0 counts as 1.
    pub multi_pv: usize,
    /// Whether castling is printed as the king's move to its rook's square:
    /// the UCI_Chess960 option.
    pub chess960: bool,
    /// Whether the game began from another arrangement of the pieces than the
    /// usual one: the network may have stacks of its own for that.
    pub rearranged: bool,
    /// How many threads search: the Threads option. 0 counts as 1.
    pub threads: usize,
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
    /// should then end within a few times the scaled soft limit, and before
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
    /// Whether the opponent played the reply that the last search expected,
    /// so that much of what it found still counts (the second clean-room
    /// report of M7 found this in Caissa).
    pub predicted: bool,
}

/// How much of its soft limit the search should use, from how settled it is.
///
/// A best move that has just changed earns more time than planned, one kept
/// for several iterations less. A falling score adds to it, the most at a fall
/// of a pawn. The larger the share of the nodes that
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
    let expected = if signs.predicted {
        f64::from(tune::time_predicted()) / 100.0
    } else {
        1.0
    };
    f64::from(stability) / 100.0 * falling * contested.max(0.5) * doubtful * expected
}

impl Limits {
    /// Whether nothing says how long to search, not even that it is to go on
    /// until `stop`.
    pub fn unlimited(&self) -> bool {
        !self.infinite
            && self.budget(Color::White).is_none()
            && self.depth.is_none()
            && self.nodes.is_none()
            && self.mate.is_none()
    }

    /// The time budget for `side` to move, or `None` if the search has no
    /// time limit.
    pub fn budget(&self, side: Color) -> Option<Budget> {
        if self.infinite {
            return None;
        }
        if let Some(move_time) = self.move_time {
            // At least half of it is for thinking, however large the overhead.
            // (The clean-room reader of M7 found such bounds in PlentyChess,
            // Alexandria, Tucano and Anvil.)
            let kept = self.move_overhead.min(move_time / 2);
            let time = Duration::from_millis((move_time - kept).max(1));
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
        // A millisecond more than measured, for what a clock does not show.
        let delay = self.delay.map_or(self.move_overhead, |delay| delay + 1);
        // One move may lose more than the usual one. (Minic, too, adds to what it
        // has measured.)
        let single = self.move_overhead.max(2 * self.delay.unwrap_or(0));
        // Up to a time control, what the later moves will lose comes off first,
        // from the plan and from the most that this move may take. (The
        // clean-room reader of M7 found the former in Stockfish, Weiss,
        // Alexandria, Obsidian and Smallbrain, the latter in RubiChess.)
        let later = self.moves_to_go.map_or(0, |moves| moves.max(1) - 1);
        let lost = later.saturating_mul(delay.saturating_sub(increment));
        let left = time.saturating_sub(lost);
        let available = left.saturating_sub(single).max(1);
        let most = available * 4 / 5;
        // In hundredths of a move. With a number of moves to go, each move
        // after the next counts for less than a whole one, so that the first
        // ones get more of the time: they decide more, and the plan is made
        // anew at every move.
        let moves = self
            .moves_to_go
            .map_or(100 * tune::time_horizon() as u64, |moves| {
                100 + (moves.clamp(1, 50) - 1) * tune::time_to_go() as u64
            });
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
        // Of the delay, `unpaid` is what neither an increment nor a time control
        // makes up for, as far as it has been measured.
        let unpaid = match (self.delay, self.moves_to_go) {
            (Some(_), None) => delay.saturating_sub(increment),
            _ => 0,
        };
        let share = (100 * left / moves + planned_increment).saturating_sub(delay - unpaid);
        let reserve = tune::time_unpaid() as u64 * unpaid;
        let kept = reserve - reserve * reserve / (share + reserve).max(1);
        let soft = share.saturating_sub(kept).min(most).max(1);
        // Less for the side behind on the clock (the second clean-room report
        // of M7 found this in Caissa and Stockfish), and more for the one
        // ahead, by the size of the lead, up to a limit. Not for the last move
        // before a time control, as in those two: the opponent's clock may
        // show the time of the next period already.
        let other = match side {
            _ if self.moves_to_go == Some(1) => None,
            Color::White => self.black_time,
            Color::Black => self.white_time,
        };
        let (own, other) = (time as i64, other.unwrap_or(time) as i64);
        let most_lead = i64::from(tune::time_lead_most());
        let lead = i64::from(tune::time_lead()) * (own - other) / own.max(other).max(1);
        let lead = lead.clamp(-most_lead, most_lead);
        let soft = (soft * (100 + lead) as u64 / 100).min(most).max(1);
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

    /// The limits for a clock of which `counted` milliseconds of the increment
    /// count. (The tests go by the tunable numbers, not by their values.)
    fn planned(time: u64, counted: u64, overhead: u64) -> (u128, u128) {
        let most = (time - overhead) * 4 / 5;
        let soft = (time / tune::time_horizon() as u64 + counted).saturating_sub(overhead);
        let soft = soft.clamp(1, most);
        let hard = (soft * tune::time_hard() as u64 / 100).min(most);
        (soft.into(), hard.into())
    }

    #[test]
    fn sudden_death_with_increment() {
        // Three quarters of the increment count.
        let budget = clock(1_000, 10, None).budget(Color::White).unwrap();
        assert_eq!(millis(budget), planned(1_000, 7, MOVE_OVERHEAD));
        let budget = clock(8_000, 80, None).budget(Color::Black).unwrap();
        assert_eq!(millis(budget), planned(8_000, 60, MOVE_OVERHEAD));
    }

    #[test]
    fn the_increment_counts_less_on_a_low_clock() {
        // At 8+0.08: three quarters of the increment from 10 increments
        // (800 ms) up, none at 2 (160 ms) and below.
        for (time, counted) in [(1_600, 60), (800, 60), (400, 22), (160, 0), (100, 0)] {
            let budget = clock(time, 80, None).budget(Color::White).unwrap();
            assert_eq!(millis(budget), planned(time, counted, MOVE_OVERHEAD));
        }
    }

    #[test]
    fn a_big_increment_is_spent_almost_whole() {
        let budget = |time, increment| {
            let clock = clock(time, increment, None);
            millis(clock.budget(Color::White).unwrap())
        };
        // 1+2 with 20 s left: three quarters of the 100 ms unit, and the other
        // 1,900 ms of the increment.
        assert_eq!(budget(20_000, 2_000), planned(20_000, 1_975, MOVE_OVERHEAD));
        // Below 10 units (1 s) the whole increment fades, as a 100 ms one
        // would: with 600 ms, half of it counts, but no more than four-fifths
        // of the clock.
        assert_eq!(budget(600, 2_000), planned(600, 987, MOVE_OVERHEAD));
        assert_eq!(budget(600, 2_000), (476, 476));
        // Up to the unit, nothing changes.
        assert_eq!(budget(10_000, 100), planned(10_000, 75, MOVE_OVERHEAD));
    }

    #[test]
    fn a_lead_on_the_clock_is_spent() {
        let soft = |own: u64, other: u64| {
            let limits = Limits {
                black_time: Some(other),
                ..clock(own, 0, None)
            };
            limits.budget(Color::White).unwrap().soft.as_millis()
        };
        let (even, own) = (soft(60_000, 60_000) as i64, 60_000);
        for other in [1_000, 30_000, 50_000, 70_000, 90_000, 600_000] {
            let share = i64::from(tune::time_lead()) * (own - other) / own.max(other);
            let most = i64::from(tune::time_lead_most());
            let now = soft(own as u64, other as u64) as i64;
            assert_eq!(now, even * (100 + share.clamp(-most, most)) / 100);
            assert!((now - even) * (own - other) >= 0);
        }
        // Before the last move to a time control the other clock counts for
        // nothing.
        let last = |other: u64| {
            let limits = Limits {
                black_time: Some(other),
                ..clock(60_000, 0, Some(1))
            };
            millis(limits.budget(Color::White).unwrap())
        };
        assert_eq!(last(1_000), last(600_000));
    }

    #[test]
    fn the_first_moves_to_a_time_control_get_more() {
        // 40 moves in 15 s: more than a fortieth for the first, and as each
        // move takes its share, the later ones get less and less.
        let (mut left, mut shares) = (15_000, Vec::new());
        for moves in (1..=40).rev() {
            let budget = clock(left, 0, Some(moves)).budget(Color::White).unwrap();
            shares.push(budget.soft.as_millis() as u64);
            left -= shares[shares.len() - 1];
        }
        assert!(shares[0] > 15_000 * 5 / 4 / 40);
        assert!(shares.is_sorted_by(|a, b| a >= b), "{shares:?}");
        assert!(left < 1_000 && shares[39] > 50, "{left} left, {shares:?}");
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
        // A pondering search plans as it would on its own clock.
        let own = clock(1_000, 0, None);
        let ponder = Limits {
            ponder: true,
            ..own.clone()
        };
        assert_eq!(ponder.budget(Color::White), own.budget(Color::White));
        let depth = Limits {
            depth: Some(5),
            ..Limits::default()
        };
        assert_eq!(depth.budget(Color::White), None);
        for limits in [move_time, infinite, ponder, depth] {
            assert!(!limits.unlimited());
        }
        let ponder = Limits {
            ponder: true,
            ..Limits::default()
        };
        assert!(ponder.unlimited());
    }

    #[test]
    fn the_overhead_is_paid_on_every_move() {
        // A minute of sudden death over a link that loses 100 ms a move.
        let slow_link = Limits {
            move_overhead: 100,
            ..clock(60_000, 0, None)
        };
        let budget = slow_link.budget(Color::White).unwrap();
        assert_eq!(millis(budget), planned(60_000, 0, 100));
        // With one second left and 10 ms of increment, each move costs more
        // in overhead than it brings: no time to think beyond the minimum.
        let slow_link = Limits {
            move_overhead: 100,
            ..clock(1_000, 10, None)
        };
        let budget = slow_link.budget(Color::White).unwrap();
        assert_eq!(budget.soft, Duration::from_millis(1));
    }

    #[test]
    fn another_iteration_starts_only_if_it_should_finish() {
        let ms = Duration::from_millis;
        let clock = Budget {
            soft: ms(300),
            hard: ms(9_000),
            fixed: false,
        };
        // 100 ms in, the next iteration may take what is then left of a few
        // times the soft limit: at the same growth as the last one, or
        // fourfold if that is not known, but between 1.5 and 8 times.
        let left = ms(300).mul_f64(f64::from(tune::time_most()) / 100.0) - ms(100);
        for (before, growth) in [
            (Some(0.2), 5.0),
            (None, 4.0),
            (Some(0.001), 8.0),
            (Some(1.0), 1.5),
        ] {
            let starts = |last: Duration| {
                let before = before.map(|share| last.mul_f64(share));
                clock.starts_another(ms(100), last, before, 1.0)
            };
            let longest = left.div_f64(growth);
            assert!(starts(longest - ms(1)), "{growth}");
            assert!(!starts(longest + ms(1)), "{growth}");
        }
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
            effort: f64::from(tune::time_usual_effort()) / 100.0,
            predicted: false,
        }
    }

    #[test]
    fn an_expected_reply_takes_less_time() {
        let predicted = Signs {
            predicted: true,
            ..kept(4)
        };
        let share = f64::from(tune::time_predicted()) / 100.0;
        assert!((time_scale(predicted) - share * time_scale(kept(4))).abs() < 1e-9);
    }

    #[test]
    fn the_soft_limit_scales_with_how_settled_the_search_is() {
        let ms = Duration::from_millis;
        let clock = Budget {
            soft: ms(300),
            hard: ms(1_200),
            fixed: false,
        };
        // Between the two soft limits, a stable best move stops the search, one
        // that just changed lets it go on, if the next iteration should end in
        // time.
        let (settled, changed) = (time_scale(kept(4)), time_scale(kept(0)));
        assert!(settled < changed);
        let between = clock.soft.mul_f64(settled.midpoint(changed));
        assert!(!clock.starts_another(between, ms(2), Some(ms(1)), settled));
        assert!(clock.starts_another(between, ms(2), Some(ms(1)), changed));
        // Never past the hard limit, whatever the scale: doubling from 300 ms,
        // the next iteration takes 600.
        assert!(clock.starts_another(ms(590), ms(300), Some(ms(150)), 9.0));
        assert!(!clock.starts_another(ms(610), ms(300), Some(ms(150)), 9.0));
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
        let percent = |number: i32| f64::from(number) / 100.0;
        let near = |signs: Signs, expected: f64| {
            let scale = time_scale(signs);
            assert!((scale - expected).abs() < 1e-9, "{signs:?}: {scale}");
        };
        near(kept(0), percent(tune::time_changed()));
        near(kept(9), percent(tune::time_settled()));
        let (usual, plan) = (kept(2), percent(tune::time_kept_twice()));
        near(usual, plan);
        // A fall counts up to a pawn; a rise does not count.
        let fall = 1.0 + percent(tune::time_drop()) / 1.5;
        near(Signs { drop: 100, ..usual }, plan * fall);
        near(Signs { drop: 150, ..usual }, plan * fall);
        near(Signs { drop: -50, ..usual }, plan);
        // The more of the nodes a best move took, the less time is left, but at
        // least half.
        for effort in [0.0, 0.3, 1.0] {
            let more = percent(tune::time_effort()) * (usual.effort - effort);
            let scale = (1.0 + more).max(0.5);
            near(Signs { effort, ..usual }, plan * scale);
        }
        // A score off the evaluation, either way, adds time up to two pawns; one
        // that agrees with it saves some. In check there is none.
        let doubt = f64::from(tune::time_doubt()) / 20_000.0;
        for (away, more) in [(-250, 160.0), (200, 160.0), (0, -40.0)] {
            let signs = Signs {
                doubt: Some(away),
                ..usual
            };
            near(signs, plan * (1.0 + doubt * more));
        }
        near(
            Signs {
                doubt: None,
                ..usual
            },
            plan,
        );
    }

    #[test]
    fn a_measured_delay_counts_instead_of_the_overhead() {
        let soft = |time, increment, moves_to_go, delay| {
            let limits = Limits {
                move_overhead: 100,
                delay,
                ..clock(time, increment, moves_to_go)
            };
            limits.budget(Color::White).unwrap().soft.as_millis() as u64
        };
        let share = |time: u64| time / tune::time_horizon() as u64;
        // Nothing is lost on the way: all but a little of the share is for
        // thinking, on a low clock too, where the overhead would leave none.
        assert_eq!(soft(1_000, 0, None, None), 1);
        for time in [1_000, 10_000, 100_000] {
            let little = tune::time_unpaid() as u64 + 1;
            let soft = soft(time, 0, None, Some(0));
            assert!(soft <= share(time) && soft + little >= share(time));
        }
        // What is lost and not paid for: the share s becomes s² / (s + r).
        let (s, r) = (share(20_000), 51 * tune::time_unpaid() as u64);
        assert!(soft(20_000, 0, None, Some(50)).abs_diff(s * s / (s + r)) <= 1);
        // An increment pays for it, but for its own once.
        assert_eq!(soft(60_000, 100, None, Some(50)), share(60_000) + 75 - 51);
        // Before a time control it comes off for every move still to play.
        let ten = |delay| soft(20_000, 0, Some(10), Some(delay));
        let counted = 100 + 9 * tune::time_to_go() as u64;
        assert!((ten(0) - ten(50)).abs_diff(50 + 100 * 9 * 50 / counted) <= 1);
        // One move may lose the whole overhead, or twice the usual delay.
        let most = |time, delay| {
            let limits = Limits {
                move_overhead: 100,
                delay: Some(delay),
                ..clock(time, 0, Some(1))
            };
            limits.budget(Color::White).unwrap().hard.as_millis() as u64
        };
        assert_eq!(most(1_100, 0), 800);
        assert_eq!(most(1_100, 300), 400);
    }

    #[test]
    fn a_time_control_is_reached_though_every_move_loses_time() {
        // 40 moves, of which each loses 100 ms on its way and thinks a third
        // longer than planned, but one takes all that it may.
        for start in [5_000, 8_000, 10_000, 15_000, 20_000, 60_000] {
            for longest in 1..=40 {
                let mut left = start;
                for moves in (1..=40).rev() {
                    let limits = Limits {
                        move_overhead: 100,
                        delay: Some(100),
                        ..clock(left, 0, Some(moves))
                    };
                    let (soft, hard) = millis(limits.budget(Color::White).unwrap());
                    let thought = if moves == longest {
                        hard
                    } else {
                        hard.min(soft * 4 / 3)
                    };
                    let used = thought as u64 + 100;
                    assert!(used < left, "{start} ms: {moves} moves to go, {left} left");
                    left -= used;
                }
            }
        }
    }

    #[test]
    fn half_of_a_fixed_time_is_for_thinking() {
        for (move_time, thinking) in [(1_000, 900), (200, 100), (100, 50), (1, 1)] {
            let limits = Limits {
                move_time: Some(move_time),
                move_overhead: 100,
                ..Limits::default()
            };
            let budget = limits.budget(Color::White).unwrap();
            assert_eq!(millis(budget), (thinking, thinking));
        }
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
