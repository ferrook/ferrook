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
    /// Half the width of the first aspiration window, in centipawns.
    aspiration_window = "AspirationWindow": 20 in 5..=80;
    /// Reverse futility pruning's margin per ply of depth, in centipawns.
    rfp_margin = "RfpMargin": 80 in 20..=200;
    /// Razoring's margin per ply of depth, in centipawns.
    razor_margin = "RazorMargin": 200 in 50..=600;
    /// The constant term of the late-move reduction, in 1/1024 ply.
    lmr_base = "LmrBase": 512 in 0..=1536;
    /// The late-move reduction is ln(depth) * ln(move number) divided by
    /// this, in hundredths.
    lmr_divisor = "LmrDivisor": 250 in 100..=600;
    /// A late quiet move is reduced one ply less for each this much of its
    /// ordering score.
    lmr_history_divisor = "LmrHistoryDivisor": 8192 in 2048..=32768;
    /// Futility pruning's margin at depth 0, in centipawns.
    futility_base = "FutilityBase": 80 in 0..=300;
    /// Futility pruning's margin per ply of depth, in centipawns.
    futility_per_depth = "FutilityPerDepth": 80 in 20..=200;
    /// Late-move pruning keeps this many quiet moves plus the square of the
    /// depth, half as many when not improving.
    lmp_base = "LmpBase": 3 in 0..=12;
    /// A quiet move may lose this many centipawns per ply of depth by static
    /// exchange evaluation before SEE pruning skips it.
    see_quiet_margin = "SeeQuietMargin": 50 in 10..=150;
    /// A capture may lose this many centipawns per ply of depth squared by
    /// static exchange evaluation before SEE pruning skips it.
    see_capture_margin = "SeeCaptureMargin": 25 in 5..=100;
    /// The history bonus of a cutoff per ply of depth.
    history_bonus_per_ply = "HistoryBonusPerPly": 160 in 16..=640;
    /// The largest history bonus of a cutoff.
    history_bonus_max = "HistoryBonusMax": 1200 in 200..=4000;
    /// The largest weight, in 1/256, with which a search's result moves the
    /// correction history.
    correction_weight_max = "CorrectionWeightMax": 16 in 2..=64;
    /// How far below the table's score, per ply of depth, the singular
    /// extension's window lies, in centipawns.
    se_margin = "SeMargin": 4 in 1..=16;
    /// How far above beta ProbCut's raised beta lies, in centipawns.
    probcut_margin = "ProbcutMargin": 200 in 50..=500;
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
        assert_eq!(aspiration_window(), 20);
        assert_eq!(probcut_margin(), 200);
    }
}
