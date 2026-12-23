// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The search's tunable parameters.
//!
//! In a normal build each parameter is a constant. Built with the `tune`
//! feature, each is also a UCI spin option of the name given here, which
//! `tools/spsa.py` sets to tune it. A `tune` build with every option at its
//! default searches exactly as a normal build does, and gives the same bench.

#[cfg(feature = "tune")]
use std::sync::atomic::{AtomicI32, Ordering};

macro_rules! tunables {
    ($($(#[doc = $doc:literal])* $function:ident = $option:literal: $default:literal in $min:literal..=$max:literal;)*) => {
        /// The UCI name, default, least and greatest value of each parameter.
        #[cfg(feature = "tune")]
        pub const OPTIONS: &[(&str, i32, i32, i32)] = &[$(($option, $default, $min, $max)),*];

        #[cfg(feature = "tune")]
        static VALUES: [AtomicI32; OPTIONS.len()] = [$(AtomicI32::new($default)),*];

        tunables!(@functions 0usize; $($(#[doc = $doc])* $function = $default;)*);
    };
    (@functions $index:expr; $(#[doc = $doc:literal])* $function:ident = $default:literal; $($rest:tt)*) => {
        $(#[doc = $doc])*
        #[cfg(feature = "tune")]
        pub fn $function() -> i32 {
            VALUES[$index].load(Ordering::Relaxed)
        }

        $(#[doc = $doc])*
        #[cfg(not(feature = "tune"))]
        #[inline(always)]
        pub const fn $function() -> i32 {
            $default
        }

        tunables!(@functions $index + 1usize; $($rest)*);
    };
    (@functions $index:expr;) => {};
}

tunables! {
    /// By how many plies a new result may be shallower than the table's for
    /// the same position and still replace it.
    table_keep = "TableKeep": 3 in 0..=16;
    /// Half the width of the first aspiration window, in centipawns.
    aspiration_window = "AspirationWindow": 13 in 5..=80;
    /// Reverse futility pruning's margin per ply of depth, in centipawns.
    rfp_margin = "RfpMargin": 92 in 20..=200;
    /// How much smaller reverse futility pruning's margin is for a side that is
    /// improving, and again where the opponent's evaluation has got worse, in
    /// centipawns.
    rfp_improving = "RfpImproving": 92 in 0..=400;
    /// How far reverse futility pruning's score lies from beta towards the
    /// evaluation, in 1/64.
    rfp_blend = "RfpBlend": 32 in 0..=64;
    /// How much of a fail-high score's part above beta is taken off at depth 1,
    /// less at greater ones, in 1/64 of the score's own weight.
    temper_main = "TemperMain": 64 in 0..=256;
    /// How far the evaluation lies above beta for each ply that ProbCut's
    /// search is shallower, in centipawns.
    probcut_surplus = "ProbcutSurplus": 300 in 50..=1500;
    /// How much shallower the search after a null move is, in 1/1024 ply.
    null_move_base = "NullMoveBase": 4096 in 1024..=8192;
    /// The same per ply of depth.
    null_move_per_depth = "NullMovePerDepth": 342 in 64..=768;
    /// How little the search after a null move may fall short of beta for the
    /// node to be searched one ply shallower, in centipawns.
    null_move_near_miss = "NullMoveNearMiss": 40 in 0..=200;
    /// Razoring's margin per ply of depth, in centipawns.
    razor_margin = "RazorMargin": 193 in 50..=600;
    /// The constant term of the late-move reduction, in 1/1024 ply.
    lmr_base = "LmrBase": 576 in 0..=1536;
    /// The late-move reduction is ln(depth) * ln(move number) divided by
    /// this, in hundredths.
    lmr_divisor = "LmrDivisor": 188 in 100..=600;
    /// A late quiet move is reduced one ply less for each this much of its
    /// ordering score.
    lmr_history_divisor = "LmrHistoryDivisor": 5345 in 2048..=32768;
    /// How much less a late move is reduced on the principal variation, in
    /// 1/1024 ply.
    lmr_pv = "LmrPv": 1024 in 0..=3072;
    /// The same there again, in proportion to the part of the root's window
    /// that is left.
    lmr_window = "LmrWindow": 1024 in 0..=3072;
    /// The same for a move that gives check.
    lmr_gives_check = "LmrGivesCheck": 1024 in 0..=3072;
    /// The same for one that answers a check.
    lmr_in_check = "LmrInCheck": 1024 in 0..=3072;
    /// The same for a capture that does not lose material.
    lmr_good_capture = "LmrGoodCapture": 1024 in 0..=3072;
    /// The history score that changes a late capture's reduction by one ply.
    lmr_capture_divisor = "LmrCaptureDivisor": 5345 in 1024..=32768;
    /// How much more a late move is reduced when the side to move is not
    /// improving, in 1/1024 ply.
    lmr_not_improving = "LmrNotImproving": 1024 in 0..=3072;
    /// How much more a late move is reduced at an expected cut node, in
    /// 1/1024 ply.
    lmr_cut_node = "LmrCutNode": 1024 in 0..=3072;
    /// How much less a late move is reduced per centipawn of the evaluation's
    /// correction, in 1/1024 ply.
    lmr_correction = "LmrCorrection": 16 in 0..=64;
    /// How much more a late move is reduced off the principal variation where
    /// the static evaluation lies ten pawns below alpha, in 1/1024 ply.
    lmr_far = "LmrFar": 1024 in 0..=3072;
    /// How much more a late quiet move is reduced where it lies about a pawn
    /// below alpha, and how much less where it lies as far above.
    lmr_near = "LmrNear": 512 in 0..=3072;
    /// A late move that beats the best score by less than this is searched
    /// again one ply shallower, in centipawns.
    lmr_shallower_margin = "LmrShallowerMargin": 8 in 0..=40;
    /// The weight of threats by lesser pieces in a quiet move's ordering
    /// score, in 1/64.
    threat_order_weight = "ThreatOrderWeight": 64 in 0..=256;
    /// History pruning skips a quiet move whose ordering score lies this far
    /// below zero per ply of depth.
    history_pruning_margin = "HistoryPruningMargin": 3500 in 500..=16384;
    /// Futility pruning's margin at depth 0, in centipawns.
    futility_base = "FutilityBase": 88 in 0..=300;
    /// Futility pruning's margin per ply of depth, in centipawns.
    futility_per_depth = "FutilityPerDepth": 70 in 20..=200;
    /// Late-move pruning keeps this many quiet moves plus the square of the
    /// depth, half as many when not improving.
    lmp_base = "LmpBase": 5 in 0..=12;
    /// A quiet move may lose this many centipawns per ply of depth by static
    /// exchange evaluation before SEE pruning skips it.
    see_quiet_margin = "SeeQuietMargin": 76 in 10..=200;
    /// A capture may lose this many centipawns per ply of depth squared by
    /// static exchange evaluation before SEE pruning skips it.
    see_capture_margin = "SeeCaptureMargin": 22 in 5..=100;
    /// The history bonus of a cutoff per ply of depth.
    history_bonus_per_ply = "HistoryBonusPerPly": 165 in 16..=640;
    /// The largest history bonus of a cutoff.
    history_bonus_max = "HistoryBonusMax": 1324 in 200..=4000;
    /// What a capture gains by a cutoff, or loses by one after it, per ply of
    /// depth.
    capture_bonus_per_ply = "CaptureBonusPerPly": 165 in 16..=640;
    /// The most it gains or loses.
    capture_bonus_max = "CaptureBonusMax": 1324 in 200..=4000;
    /// The weight of a capture's history in its ordering score, in 1/1024.
    capture_history_weight = "CaptureHistoryWeight": 128 in 0..=1024;
    /// The bonus of the move that led to a node that failed low, in 1/64 of a
    /// cutoff's.
    prior_bonus = "PriorBonus": 64 in 0..=256;
    /// The largest weight, in 1/256, with which a search's result moves the
    /// correction history.
    correction_weight_max = "CorrectionWeightMax": 17 in 2..=64;
    /// The weight of each table of the correction history, in 1/64: pawns.
    correction_pawns = "CorrectionPawns": 21 in 0..=128;
    /// See `correction_pawns`: each side's pieces.
    correction_pieces = "CorrectionPieces": 21 in 0..=128;
    /// See `correction_pawns`: both sides' knights and bishops.
    correction_minor = "CorrectionMinor": 21 in 0..=128;
    /// See `correction_pawns`: the last two moves.
    correction_moves = "CorrectionMoves": 21 in 0..=128;
    /// How far below the table's score, per ply of depth, the singular
    /// extension's window lies, in 1/16 centipawn.
    se_margin = "SeMargin": 16 in 0..=160;
    /// How far below the singular extension's window every other move must
    /// fail for the table's move to be searched two plies deeper, in
    /// centipawns.
    se_double_margin = "SeDoubleMargin": 20 in 0..=100;
    /// How far above beta ProbCut's raised beta lies, in centipawns.
    probcut_margin = "ProbcutMargin": 206 in 50..=500;
    /// How many moves the clock is planned to last, if the GUI does not say.
    time_horizon = "TimeHorizon": 24 in 12..=60;
    /// The hard limit, in hundredths of the soft one.
    time_hard = "TimeHard": 400 in 150..=800;
    /// An iteration starts only if it should end within this many hundredths
    /// of the scaled soft limit.
    time_most = "TimeMost": 300 in 100..=600;
    /// How much of the soft limit a best move that has just changed gets, in
    /// hundredths.
    time_changed = "TimeChanged": 150 in 80..=300;
    /// The same for one kept once.
    time_kept_once = "TimeKeptOnce": 120 in 60..=250;
    /// The same for one kept twice.
    time_kept_twice = "TimeKeptTwice": 100 in 50..=200;
    /// The same for one kept three times.
    time_kept_thrice = "TimeKeptThrice": 85 in 40..=180;
    /// The same for one kept longer.
    time_settled = "TimeSettled": 70 in 30..=150;
    /// How much each centipawn that the score fell adds to the time, in
    /// 1/15,000.
    time_drop = "TimeDrop": 100 in 0..=400;
    /// How strongly the best move's share of the nodes changes the time, in
    /// hundredths.
    time_effort = "TimeEffort": 150 in 0..=400;
    /// The share at which it does not, in hundredths.
    time_usual_effort = "TimeUsualEffort": 70 in 30..=100;
    /// How much a score two pawns away from the root's evaluation adds to the
    /// time against one that agrees with it, in hundredths.
    time_doubt = "TimeDoubt": 25 in 0..=150;
}

/// Sets the parameter whose UCI name is `name` (any case) to `value`, kept
/// within its range, and says whether `name` was a parameter.
#[cfg(feature = "tune")]
pub fn set(name: &str, value: &str) -> bool {
    let Some(index) = OPTIONS
        .iter()
        .position(|(option, ..)| option.eq_ignore_ascii_case(name))
    else {
        return false;
    };
    let (option, _, min, max) = OPTIONS[index];
    match value.trim().parse::<i32>() {
        Ok(number) => VALUES[index].store(number.clamp(min, max), Ordering::Relaxed),
        Err(_) => println!("info string ignoring {option}: {value} is not a number"),
    }
    true
}

#[cfg(all(test, feature = "tune"))]
mod tests {
    use super::*;

    #[test]
    fn options_start_at_their_defaults_within_range() {
        for (index, &(name, default, min, max)) in OPTIONS.iter().enumerate() {
            assert!(min <= default && default <= max, "{name}");
            assert_eq!(VALUES[index].load(Ordering::Relaxed), default, "{name}");
        }
        assert_eq!(table_keep(), OPTIONS[0].1);
        assert_eq!(time_doubt(), OPTIONS[OPTIONS.len() - 1].1);
    }
}
