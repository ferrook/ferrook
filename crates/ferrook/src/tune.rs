// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The search's tunable parameters.
//!
//! In a normal build each parameter is a constant. Built with the `tune`
//! feature, each is also a UCI spin option of the name given here, which
//! `tools/spsa.py` sets to tune it. A `tune` build with every option at its
//! default searches exactly as a normal build does, and gives the same bench.
//!
//! Most of these numbers began as Stockfish 19's, converted into Ferrook's
//! units (see [`crate::search`]); Ferrook's own games have moved most of them
//! since.

#[cfg(feature = "tune")]
use std::sync::atomic::{AtomicI32, Ordering};

macro_rules! tunables {
    ($($(#[doc = $doc:literal])* $function:ident = $option:literal: $default:literal in $min:literal..=$max:literal;)*) => {
        /// The UCI name, default, least and greatest value of each parameter.
        #[cfg(feature = "tune")]
        pub const OPTIONS: &[(&str, i32, i32, i32)] = &[$(($option, $default, $min, $max)),*];

        #[cfg(feature = "tune")]
        static VALUES: [AtomicI32; OPTIONS.len()] = [$(AtomicI32::new($default)),*];

        /// The place of each parameter in these two.
        #[cfg(feature = "tune")]
        #[allow(non_camel_case_types)]
        enum Place {
            $($function),*
        }

        $(
            $(#[doc = $doc])*
            #[cfg(feature = "tune")]
            pub fn $function() -> i32 {
                VALUES[Place::$function as usize].load(Ordering::Relaxed)
            }

            $(#[doc = $doc])*
            #[cfg(not(feature = "tune"))]
            #[inline(always)]
            pub const fn $function() -> i32 {
                $default
            }
        )*
    };
}

tunables! {
    /// By how many plies a new result may be shallower than the table's for
    /// the same position and still replace it.
    table_keep = "TableKeep": 4 in 0..=16;
    /// How many plies of depth an entry of the transposition table loses in worth
    /// with each search after its own.
    table_age = "TableAge": 6 in 0..=32;
    /// Half the width of the first aspiration window, in centipawns.
    aspiration_window = "AspirationWindow": 6 in 1..=80;
    /// How much wider it is for larger scores: this times the score's square,
    /// in 1/2^20 centipawns.
    aspiration_width = "AspirationWidth": 230 in 0..=512;
    /// How much each failure widens the next step of the window, in 1/64.
    aspiration_growth = "AspirationGrowth": 36 in 4..=128;
    /// The greatest depth at which reverse futility pruning applies.
    rfp_depth = "RfpDepth": 18 in 2..=24;
    /// Reverse futility pruning's margin per ply of depth, in centipawns.
    rfp_margin = "RfpMargin": 37 in 20..=200;
    /// How much smaller reverse futility pruning's margin is for a side that is
    /// improving, in centipawns.
    rfp_improving = "RfpImproving": 63 in 0..=400;
    /// How much it grows with the square of the depth, in 1/8 centipawn.
    rfp_quadratic = "RfpQuadratic": 22 in -64..=64;
    /// How far reverse futility pruning's score lies from beta towards the
    /// evaluation, in 1/64.
    rfp_blend = "RfpBlend": 25 in 0..=64;
    /// The margin of reverse futility pruning in check, in centipawns per ply,
    /// there for the table's score.
    rfp_check_margin = "RfpCheckMargin": 120 in 20..=400;
    /// The greatest depth at which it applies in check.
    rfp_check_depth = "RfpCheckDepth": 4 in 1..=20;
    /// How far its score in check lies from beta towards the table's score, in
    /// 1/64.
    rfp_check_blend = "RfpCheckBlend": 32 in 0..=64;
    /// The least depth at which a null move is tried.
    null_depth = "NullDepth": 2 in 2..=8;
    /// By how much less a ply the evaluation must beat beta at a node that the
    /// table does not hold.
    rfp_fresh = "RfpFresh": 13 in -60..=60;
    /// Razoring's margin for each ply of depth.
    razor_linear = "RazorLinear": 226 in 0..=900;
    /// The share of a malus that the continuation histories take, against that
    /// of a bonus, in 64ths.
    continuation_malus = "ContinuationMalus": 71 in 0..=256;
    /// What the quiet history learns of the last move from each centipawn by
    /// which it changed the evaluation.
    eval_teach = "EvalTeach": 33 in 0..=64;
    /// The largest change that counts, in centipawns.
    teach_most = "TeachMost": 160 in 8..=400;
    /// How much shallower the search after a null move is, in 1/1024 ply.
    null_move_base = "NullMoveBase": 5570 in 1024..=8192;
    /// The same per ply of depth.
    null_move_per_depth = "NullMovePerDepth": 330 in 64..=768;
    /// How many centipawns of the evaluation above beta make it a ply more.
    null_move_lead = "NullMoveLead": 180 in 40..=800;
    /// The least depth at which a node without a move from the table is searched
    /// one ply shallower.
    iir_depth = "IirDepth": 5 in 2..=12;
    /// Up to how many plies of reduction of the last move.
    iir_fresh = "IirFresh": 3 in 0..=8;
    /// The least depth at which late moves are reduced.
    lmr_depth = "LmrDepth": 2 in 2..=8;
    /// The index, counting from 0, of the first move that may be reduced.
    lmr_index = "LmrIndex": 1 in 1..=8;
    /// The constant term of the late-move reduction, in 1/1024 ply.
    lmr_base = "LmrBase": 1266 in -512..=4096;
    /// The late-move reduction is ln(depth) * ln(move number) divided by
    /// this, in hundredths.
    lmr_divisor = "LmrDivisor": 200 in 100..=600;
    /// How much less a late move is reduced on the principal variation, in
    /// 1/1024 ply.
    lmr_pv = "LmrPv": 4325 in -1024..=9000;
    /// The same there again, in proportion to the part of the root's window
    /// that is left.
    lmr_window = "LmrWindow": 504 in 0..=3072;
    /// The history score that changes a late capture's reduction by one ply.
    lmr_capture_divisor = "LmrCaptureDivisor": 15449 in 1024..=32768;
    /// How much more a late move is reduced at an expected cut node, in
    /// 1/1024 ply.
    lmr_cut_node = "LmrCutNode": 3900 in 0..=9000;
    /// The same where the table's move is a capture.
    lmr_table_capture = "LmrTableCapture": 898 in -2048..=3072;
    /// The same at an expected cut node without a move from the table.
    lmr_no_move = "LmrNoMove": 907 in -2048..=3072;
    /// The same where the nodes one ply on keep failing high.
    lmr_cutoffs = "LmrCutoffs": 1260 in -2048..=3072;
    /// How many cutoffs one ply on count as many.
    many_cutoffs = "ManyCutoffs": 2 in 0..=10;
    /// A late move that beats the best score by less than this is searched
    /// again one ply shallower, in centipawns.
    lmr_shallower_margin = "LmrShallowerMargin": 6 in 0..=40;
    /// The weight of threats by lesser pieces in a quiet move's ordering
    /// score, in 1/64.
    threat_order_weight = "ThreatOrderWeight": 64 in 0..=256;
    /// What a knight or bishop gains in the ordering by leaving a square that a
    /// lesser piece attacks.
    escape_minor = "EscapeMinor": 11000 in 0..=24000;
    /// The same of a rook.
    escape_rook = "EscapeRook": 17000 in 0..=36000;
    /// The same of a queen.
    escape_queen = "EscapeQueen": 31000 in 0..=48000;
    /// The greatest depth at which futility pruning applies: for a quiet move
    /// the depth that it would be searched to.
    futility_depth = "FutilityDepth": 12 in 2..=16;
    /// What a quiet move's margin gains by the size of the correction, in 1/64.
    fut_doubt = "FutDoubt": 32 in 0..=128;
    /// How much more is allowed to one that attacks a greater piece.
    fut_attacks = "FutAttacks": 60 in 0..=400;
    /// How much of a quiet move's margin a capture that loses material stands by, in
    /// 1/64.
    losing_fut = "LosingFut": 58 in 0..=128;
    /// Futility pruning's margin at depth 0, in centipawns.
    futility_base = "FutilityBase": 96 in 0..=300;
    /// Futility pruning's margin per ply of depth, in centipawns.
    futility_per_depth = "FutilityPerDepth": 73 in 20..=200;
    /// The greatest depth at which late-move pruning applies.
    lmp_depth = "LmpDepth": 15 in 2..=16;
    /// Late-move pruning skips the quiet moves that come after this many moves,
    lmp_base = "LmpBase": 4 in 0..=12;
    /// plus this many sixteenths of the square of the depth,
    lmp_per_depth = "LmpPerDepth": 14 in 4..=64;
    /// and so much of both, in 1/64, when the side to move is not improving.
    lmp_not_improving = "LmpNotImproving": 30 in 8..=64;
    /// What a quiet move that gives check may lose in an exchange, in 1/64 of
    /// what a capture may.
    see_check_share = "SeeCheckShare": 78 in 0..=256;
    /// The value of a knight in an exchange, where a pawn's is 100.
    see_knight = "SeeKnight": 360 in 150..=600;
    /// The same of a bishop.
    see_bishop = "SeeBishop": 390 in 150..=600;
    /// The same of a rook.
    see_rook = "SeeRook": 630 in 250..=1000;
    /// The same of a queen.
    see_queen = "SeeQueen": 1200 in 400..=2000;
    /// The history bonus of a cutoff per ply of depth.
    history_bonus_per_ply = "HistoryBonusPerPly": 300 in 16..=640;
    /// The largest history bonus of a cutoff.
    history_bonus_max = "HistoryBonusMax": 2600 in 200..=4000;
    /// What is taken off the bonus at every depth.
    history_bonus_offset = "HistoryBonusOffset": 13 in -500..=1000;
    /// What a quiet move tried before a cutoff loses in its history per ply of
    /// depth.
    history_malus_per_ply = "HistoryMalusPerPly": 1800 in 16..=4_000;
    /// The most it loses.
    history_malus_max = "HistoryMalusMax": 5300 in 200..=12_000;
    /// The same at deep iterations.
    history_malus_max_deep = "HistoryMalusMaxDeep": 4900 in 200..=12_000;
    /// What is taken off the malus at every depth.
    history_malus_offset = "HistoryMalusOffset": 790 in -4_000..=1000;
    /// The size of the changes to the continuation histories against those to
    /// the quiet history, in 1/64.
    continuation_bonus = "ContinuationBonus": 12 in 0..=256;
    /// What a quiet move's history starts from in a new game.
    quiet_start = "QuietStart": -11 in -4096..=4096;
    /// The same of its continuation histories.
    continuation_start = "ContinuationStart": -310 in -4096..=4096;
    /// What a capture gains by a cutoff per ply of depth.
    capture_bonus_per_ply = "CaptureBonusPerPly": 320 in 16..=640;
    /// The most it gains.
    capture_bonus_max = "CaptureBonusMax": 2700 in 200..=4000;
    /// The value of a knight in the order of captures, where a pawn's is 100.
    order_knight = "OrderKnight": 390 in 150..=600;
    /// The same of a bishop.
    order_bishop = "OrderBishop": 330 in 150..=600;
    /// The same of a rook.
    order_rook = "OrderRook": 630 in 250..=1000;
    /// The same of a queen.
    order_queen = "OrderQueen": 1200 in 400..=2000;
    /// The weight of a capture's history in its ordering score, in 1/1024.
    capture_history_weight = "CaptureHistoryWeight": 310 in 0..=1024;
    /// What a capture with the best history may lose, in centipawns, and still
    /// stand among the good ones; one with the worst history must win as much.
    capture_trust = "CaptureTrust": 230 in 0..=600;
    /// The weight in a quiet move's ordering score, in 1/64, of its history,
    order_quiet = "OrderQuiet": 38 in 0..=256;
    /// of its history where the pawns stood the same,
    order_pawns = "OrderPawns": 31 in 0..=256;
    /// of its continuation history after the opponent's last move,
    order_last = "OrderLast": 62 in 0..=256;
    /// and of the one after the side to move's own last move.
    order_second = "OrderSecond": 56 in 0..=256;
    /// The bonus of the move that led to a node that failed low, in 1/64 of a
    /// cutoff's.
    prior_bonus = "PriorBonus": -90 in -512..=256;
    /// At what count of the fifty-move counter, in plies, an evaluation would
    /// have faded to nothing.
    fifty_scale = "FiftyScale": 180 in 110..=400;
    /// How much more an evaluation is worth for each point of pieces beyond 35,
    /// in 1/8192 (such a scale is common; the clean-room reports found one in
    /// Stockfish, Reckless and Viridithas, among others).
    eval_officers = "EvalOfficers": 27 in -100..=100;
    /// The same at deep iterations.
    eval_officers_deep = "EvalOfficersDeep": 53 in -100..=100;
    /// The scale of an evaluation with 18 to 21 pieces on the board, in 1/256.
    stack_scale4 = "StackScale4": 264 in 64..=448;
    /// The scale of an evaluation with 30 to 32 pieces on the board, in 1/256.
    stack_scale7 = "StackScale7": 259 in 64..=448;
    /// What is added to one with 2 to 5 pieces, for the side to move.
    stack_shift0 = "StackShift0": 10 in -60..=60;
    /// How much more an error weighs for each ply of the search that found it,
    /// in 1/64.
    correction_per_depth = "CorrectionPerDepth": 160 in 16..=192;
    /// The largest correction that each of its tables holds, in centipawns, but
    /// for those after the last moves, which go to the end of their 16 bits.
    correction_limit = "CorrectionLimit": 110 in 16..=127;
    /// The weight of each table of the correction history, in 1/64: pawns.
    correction_pawns = "CorrectionPawns": 39 in 0..=128;
    /// See `correction_pawns`: each side's pieces.
    correction_pieces = "CorrectionPieces": 44 in 0..=128;
    /// See `correction_pawns`: both sides' knights and bishops.
    correction_minor = "CorrectionMinor": 29 in 0..=128;
    /// See `correction_pawns`: the last two moves.
    correction_moves = "CorrectionMoves": 35 in 0..=128;
    /// The least depth at which the table's move may get a singular extension.
    se_min_depth = "SeMinDepth": 6 in 4..=12;
    /// How many plies shallower than the node the search may have been that the
    /// table's score comes from, for the table's move to get one.
    se_table_depth = "SeTableDepth": 3 in 1..=6;
    /// How far below the table's score, per ply of depth, the singular
    /// extension's window lies, in 1/64 centipawn.
    se_margin = "SeMargin": 49 in 0..=640;
    /// The depth of the singular extension's search, in 1/64 of the node's.
    /// At the least depth of such a node it must not be none, as the
    /// quiescence search does not leave the table's move out.
    se_depth = "SeDepth": 32 in 13..=52;
    /// The least depth at which ProbCut is tried.
    probcut_depth = "ProbcutDepth": 3 in 3..=12;
    /// How many plies shallower than a normal child ProbCut's confirming search
    /// is at least.
    probcut_reduction = "ProbcutReduction": 2 in 1..=6;
    /// How far above beta ProbCut's raised beta lies, in centipawns.
    probcut_margin = "ProbcutMargin": 150 in 100..=500;
    /// How many moves the clock is planned to last, if the GUI does not say.
    time_horizon = "TimeHorizon": 21 in 12..=60;
    /// How much of a move each one after the next counts for in the plan, in
    /// hundredths, with a number of moves to go.
    time_to_go = "TimeToGo": 71 in 20..=200;
    /// The hard limit, in hundredths of the soft one.
    time_hard = "TimeHard": 998 in 150..=1200;
    /// How many moves' delays the clock keeps back where no increment pays for
    /// them.
    time_unpaid = "TimeUnpaid": 17 in 0..=60;
    /// How much more time a move gets for a lead on the clock, in per cent
    /// for a lead of all of it.
    time_lead = "TimeLead": 102 in 0..=150;
    /// The most that a lead or a deficit on the clock changes, in per cent.
    time_lead_most = "TimeLeadMost": 30 in 0..=60;
    /// An iteration starts only if it should end within this many hundredths
    /// of the scaled soft limit.
    time_most = "TimeMost": 577 in 100..=600;
    /// How much of the soft limit a best move that has just changed gets, in
    /// hundredths.
    time_changed = "TimeChanged": 194 in 80..=300;
    /// The same for one kept once.
    time_kept_once = "TimeKeptOnce": 133 in 60..=250;
    /// The same for one kept twice.
    time_kept_twice = "TimeKeptTwice": 97 in 50..=200;
    /// The same for one kept three times.
    time_kept_thrice = "TimeKeptThrice": 126 in 40..=180;
    /// The same for one kept longer.
    time_settled = "TimeSettled": 79 in 30..=150;
    /// The share of a move's time that it gets where the opponent played the
    /// reply that the last search expected.
    time_predicted = "TimePredicted": 89 in 40..=100;
    /// How much each centipawn that the score fell adds to the time, in
    /// 1/15,000.
    time_drop = "TimeDrop": 117 in 0..=400;
    /// How strongly the best move's share of the nodes changes the time, in
    /// hundredths.
    time_effort = "TimeEffort": 232 in 0..=400;
    /// The share at which it does not, in hundredths.
    time_usual_effort = "TimeUsualEffort": 74 in 30..=100;
    /// How much a score two pawns away from the root's evaluation adds to the
    /// time against one that agrees with it, in hundredths.
    time_doubt = "TimeDoubt": 17 in 0..=150;
    /// How much of the quiet moves' scores by their squares is lost before each
    /// search, in 1/64; the other histories lose nothing.
    main_keep_less = "MainKeepLess": 21 in 0..=60;
    /// The weight of a quiet move's history after the side's own move two turns
    /// ago in its ordering score, in 1/64.
    order_fourth = "OrderFourth": 55 in 0..=128;
    /// How far the window opens around the mean of the last scores instead of
    /// the last one, in 1/64.
    asp_average = "AspAverage": 60 in 0..=64;
    /// What part of the evaluation's correction, whichever way it goes, reverse
    /// futility pruning asks for in addition, in 1/64.
    rfp_correction = "RfpCorrection": 60 in -128..=192;
    /// The evaluation from which on a null move is tried: at depth 0, in
    /// centipawns above beta.
    null_line_base = "NullLineBase": 260 in 0..=500;
    /// How many centipawns lower it lies for each ply of depth.
    null_line_ply = "NullLinePly": 12 in -10..=40;
    /// How many centipawns lower ProbCut's raised beta is for an improving
    /// side.
    prob_improving = "ProbImproving": 43 in -100..=100;
    /// How much less late moves are reduced where the table remembers the
    /// principal variation, in 1/1024 ply.
    lmr_marked = "LmrMarked": 3563 in -2048..=9000;
    /// How much of that is taken back if the table's score lies at or below
    /// alpha.
    lmr_marked_low = "LmrMarkedLow": 1022 in -2048..=3072;
    /// How much less yet if the table's entry is as deep as the node.
    lmr_marked_deep = "LmrMarkedDeep": 876 in -2048..=3072;
    /// How much less yet at an expected cut node.
    lmr_marked_cut = "LmrMarkedCut": 438 in -2048..=3072;
    /// What each 16 centipawns of the evaluation's correction take off the
    /// reductions, in 1/1024 ply.
    lmr_correction = "LmrCorrection": 115 in -512..=1024;
    /// LmrBase in the reduction that the pruning of single moves goes by.
    prune_base = "PruneBase": 1700 in -512..=4096;
    /// LmrDivisor in it.
    prune_divisor = "PruneDivisor": 180 in 100..=600;
    /// How many centipawns more a quiet move may lose by exchange for a quarter
    /// of the square of the depth that it would be searched to.
    see_quiet_square = "SeeQuietSquare": 58 in -40..=80;
    /// How much less a capture is reduced that takes a piece of 1,000 centipawns,
    /// in 1/1024 ply.
    cap_taken = "CapTaken": 1700 in -2048..=3072;
    /// By how many centipawns a reduced move must beat the best score so far for
    /// a second search a ply deeper than the move would get unreduced.
    deeper_from = "DeeperFrom": 38 in 0..=300;
    /// How much more it gets if the score lies `PriorBelowFrom` below the
    /// evaluation.
    prior_below = "PriorBelow": 73 in -64..=256;
    /// How much more it gets if the score lies `PriorPromisedFrom` below what
    /// the evaluation before that move had promised.
    prior_promised = "PriorPromised": 87 in -64..=256;
    /// How many centipawns are added to the evaluation's change that teaches.
    teach_bias = "TeachBias": 40 in -48..=48;
    /// How fast the corrections learn that an evaluation was too high, in 1/64.
    corr_down = "CorrDown": 120 in 0..=192;
    /// How fast those by each side's pieces learn, in 1/64.
    corr_rate_pieces = "CorrRatePieces": 120 in 0..=192;
    /// How fast the one by the minor pieces learns, in 1/64.
    corr_rate_minor = "CorrRateMinor": 71 in 0..=192;
    /// By how much the evaluation grows for each pawn on the board beyond ten,
    /// in 1/8192.
    eval_pawns = "EvalPawns": 14 in -600..=600;
    /// How many centipawns a capture may lose in quiescence.
    qs_bar_base = "QsBarBase": 39 in -100..=200;
    /// What the evaluation may lack for alpha in quiescence beside all that a
    /// capture takes.
    qs_fut_margin = "QsFutMargin": 200 in 0..=400;
    /// The weight of the correction by the last move after the one four plies
    /// back, in 1/64.
    correction_fourth = "CorrectionFourth": 16 in 0..=128;
    /// How much more, in centipawns, a capture with the best history may lose,
    /// and one with the worst less.
    see_cap_hist = "SeeCapHist": 200 in 0..=250;
    /// How much less a move is reduced for each move before it, in 1/1024 ply,
    /// beside the product of logarithms.
    lmr_linear = "LmrLinear": 64 in -128..=256;
    /// How much more a move is reduced after two cutoffs one ply on, in 1/1024
    /// ply.
    lmr_cutoffs_two = "LmrCutoffsTwo": 315 in -1024..=2048;
    /// The weight of what followed the side's own move three turns ago, in
    /// 1/64.
    order_sixth = "OrderSixth": 78 in 0..=128;
    /// What the quiet move that led to a node loses in the histories after
    /// earlier moves where the table ends the node above beta, in 1/64 of the
    /// most that a failure costs.
    refuted_by_table = "RefutedByTable": 43 in 0..=256;
    /// Among how many first moves of its own node it must have been for that.
    refuted_places = "RefutedPlaces": 5 in 1..=64;
    /// The same where a search finds a best move, for the first move after the
    /// table's.
    refuted_by_search = "RefutedBySearch": 66 in 0..=256;
    /// How much of the evaluation's change the history by the pawns' structure
    /// learns, where the table does not know the node.
    teach_by_pawns = "TeachByPawns": 51 in 0..=64;
    /// How many plies shallower the rest of a node is searched after a move that
    /// raised alpha, at the depths from `RaiseFrom` to `RaiseTo`.
    raise_less = "RaiseLess": 3 in 0..=3;
    /// How much of a stand-pat score's lead over beta is kept, in 1/64.
    qs_pat_share = "QsPatShare": 21 in 0..=64;
    /// The most that a change of the evaluation for the worse teaches.
    teach_floor = "TeachFloor": 48 in 0..=400;
    /// What the pruning's own reduction adds at a node that was on the
    /// principal variation, in 1/1024 ply.
    prune_marked = "PruneMarked": 780 in -1024..=3072;
    /// The score in the order below which quiet moves come after the losing
    /// captures.
    quiet_bar = "QuietBar": -9100 in -40000..=40000;
    /// What a quiet move gains in the order that gives check at no great cost.
    check_order = "CheckOrder": 5800 in 0..=40000;
    /// How much of a move's record takes a ply off its reduction.
    lmr_three = "LmrThree": 5526 in 256..=20_000;
    /// The share of a bonus that the history by the pawns' structure takes, in
    /// 1/64,
    pawns_bonus = "PawnsBonus": 56 in 0..=256;
    /// and of a malus.
    pawns_malus = "PawnsMalus": 34 in 0..=256;
    /// What a capture may lose per ply of depth by static exchange evaluation.
    see_capture_line = "SeeCaptureLine": 81 in 0..=400;
    /// The share of the reward for the quiet move that led to a failed node
    /// that the history by squares takes, in 1/64,
    prior_main = "PriorMain": 43 in 0..=1024;
    /// the history by the pawns' structure,
    prior_pawns = "PriorPawns": 230 in 0..=1024;
    /// and the histories after earlier moves.
    prior_after = "PriorAfter": 170 in 0..=1024;
    /// How far above beta a lower bound from the table must lie to end a node
    /// although its search was up to `TableFarDepth` plies shallower.
    table_far = "TableFar": 340 in 0..=1_000;
    /// What the table's move gains besides when it cuts off.
    bonus_table = "BonusTable": 760 in 0..=4_000;
    /// What each later quiet move that failed loses, in 1/1024 of what the one
    /// before it did.
    malus_each = "MalusEach": 960 in 512..=1_024;
    /// The weight in the order of what followed the opponent's move before the
    /// last, in 1/64.
    order_third = "OrderThird": 73 in 0..=128;
    /// How much of a lesson the history after the move two plies back takes,
    /// in 1/64 of what the one after the last move does;
    cont_second = "ContSecond": 67 in 0..=128;
    /// three plies back;
    cont_third = "ContThird": 19 in 0..=128;
    /// four;
    cont_fourth = "ContFourth": 40 in 0..=128;
    /// and six.
    cont_sixth = "ContSixth": 28 in 0..=128;
    /// What the history after the last move gains besides at every lesson, a
    /// loss included.
    cont_lift = "ContLift": 29 in 0..=256;
    /// What a move that beats alpha in a reduced search gains in the histories
    /// after earlier moves, in the units of a cutoff's bonus.
    reduced_gain = "ReducedGain": 4423 in 0..=8_000;
    /// The most that a cutoff by the table teaches.
    table_lesson_most = "TableLessonMost": 1200 in 200..=4_000;
    /// What each ply of depth adds to the share of the move that led to a
    /// failed node, in 1/64,
    prior_by_depth = "PriorByDepth": 27 in 0..=128;
    /// and the most that they add together.
    prior_depth_most = "PriorDepthMost": 240 in 0..=1_024;
    /// How much more it gets as the tenth of its node or later.
    prior_tenth = "PriorTenth": 130 in 0..=512;
    /// How much less it gets the better its record was, for the best.
    prior_record = "PriorRecord": 260 in 0..=512;
    /// How far below the node's own evaluation the score must lie for more,
    prior_below_from = "PriorBelowFrom": 84 in 0..=300;
    /// and how far short of what the evaluation before the move had promised.
    prior_promised_from = "PriorPromisedFrom": 49 in 0..=300;
    /// The most that the share can be, in 1/64,
    prior_most = "PriorMost": 1024 in 64..=2_048;
    /// and the most of the bonus that it is a share of.
    prior_bonus_most = "PriorBonusMost": 2400 in 200..=4_000;
    /// What the bonus of a capture that cuts off falls short of its rate per
    /// ply,
    capture_bonus_offset = "CaptureBonusOffset": 180 in -1_000..=1_000;
    /// and what the table's move gets besides.
    capture_bonus_table = "CaptureBonusTable": 800 in 0..=4_000;
    /// What a capture that failed before a cutoff loses per ply of depth,
    capture_malus_per_ply = "CaptureMalusPerPly": 2000 in 0..=4_000;
    /// what that falls short of its rate,
    capture_malus_offset = "CaptureMalusOffset": 510 in -1_000..=2_000;
    /// and the most.
    capture_malus_max = "CaptureMalusMax": 4000 in 200..=12_000;
    /// What a capture that led to a failed node gains at any depth, whatever
    /// the node was expected to do.
    prior_capture_flat = "PriorCaptureFlat": 1400 in 0..=4_000;
    /// How much of the record of the move before a cutoff's bonus takes over,
    /// in 1/1024.
    bonus_parent = "BonusParent": 30 in 0..=512;
    /// The share of a lesson that the history after the move five plies back
    /// takes, in 1/64.
    cont_fifth = "ContFifth": 13 in 0..=128;
    /// What a cutoff by the table teaches per ply of depth.
    table_lesson_per_ply = "TableLessonPerPly": 300 in 0..=1_000;
    /// How much of a quiet move's record (its histories after the last two moves,
    /// by squares and with these pawns) takes a ply off the reduction that its
    /// pruning goes by.
    prune_own = "PruneOwn": 2200 in 64..=20_000;
    /// The share of the history by squares in that record, in 64ths.
    prune_own_main = "PruneOwnMain": 32 in 0..=128;
    /// The share of the history with these pawns in that record and in the one
    /// of `HistoryOwn`, in 64ths.
    prune_own_pawns = "PruneOwnPawns": 15 in 0..=128;
    /// A quiet move is skipped if its histories after the last two moves and
    /// that share of the one with these pawns lie together below minus this for
    /// each ply of the node's depth.
    history_own = "HistoryOwn": 2645 in 0..=20_000;
    /// The futility margin's extra where the evaluation lies above alpha.
    fut_above = "FutAbove": 71 in 0..=400;
    /// How much of the product of the logarithms a late move is reduced by more
    /// where the side to move is not improving, in 1/1024.
    not_improving_share = "NotImprovingShare": 440 in 0..=1_024;
    /// More reduction at an expected all node where more than one cutoff was
    /// counted a ply on, in 1/1024 ply.
    lmr_cutoffs_all = "LmrCutoffsAll": 1418 in -2_048..=4_096;
    /// By what share, divided by the depth plus one, a reduction grows at an
    /// expected all node, in 1/1024.
    lmr_all_grows = "LmrAllGrows": 965 in 0..=4_096;
    /// More reduction of a quiet move for each unit that the evaluation lies
    /// below alpha, in 1/65536 ply.
    lmr_gap = "LmrGap": 256 in 0..=1_024;
    /// How many plies beyond the full depth a late move may go when its
    /// reduction is negative.
    lmr_deeper_most = "LmrDeeperMost": 2 in 0..=2;
    /// What the quiet moves' history with the pawns begins with.
    pawns_start = "PawnsStart": -2600 in -8_192..=4_096;
    /// How many plies deeper a node must be for a singular test where it is, or
    /// was, on the principal variation.
    se_marked_later = "SeMarkedLater": 1 in 0..=4;
    /// How far below alpha the evaluation must lie for an extension without that test,
    /// nearer the horizon.
    se_low = "SeLow": 20 in 0..=300;
    /// By how much the record of how often the table's move turns out best
    /// lowers the bar of a singular move's second ply, at the record's end.
    se_habit = "SeHabit": 76 in 0..=400;
    /// What that record gains where the table's move was the best, loses where
    /// another was, and loses at a multi-cut, with so much more for each ply of
    /// the node's depth.
    habit_gain = "HabitGain": 1800 in 0..=16_384;
    habit_loss = "HabitLoss": 1400 in 0..=16_384;
    habit_multi = "HabitMulti": 800 in 0..=16_384;
    /// How much lower the bar of the second ply lies beyond the iteration's
    /// depth.
    se_beyond_two = "SeBeyondTwo": 35 in 0..=200;
    /// The same for the third ply.
    se_beyond_three = "SeBeyondThree": 38 in 0..=200;
    /// Futility pruning of a capture: what the evaluation may lack for alpha
    /// beside all that it takes, at depth 0 and for each ply.
    cap_fut_base = "CapFutBase": 190 in 0..=800;
    cap_fut_ply = "CapFutPly": 140 in 0..=600;
    /// By how much a move must have worsened its side for less depth in
    /// hindsight.
    hind_shallower = "HindShallower": 100 in 0..=400;
    /// The lessons of the history by squares, in 1/64.
    quiet_lesson = "QuietLesson": 82 in 16..=256;
    /// Added to the bars of a singular move's second and third ply.
    se_shift = "SeShift": 9 in -200..=200;
    /// From which sum on the first move off the principal variation is
    /// searched a ply less deep, in 1/1024 ply.
    first_less = "FirstLess": 3700 in 0..=20000;
    /// More where the table names no move for it: the first moves' own term
    /// beside those of the later ones, in 1/1024 ply.
    first_no_move = "FirstNoMove": 2400 in 0..=8192;
    /// Less where the table names it and few nodes a ply on fail high.
    first_named = "FirstNamed": 2600 in 0..=8192;
    /// The most that an evaluation below alpha adds to a reduction, in 1/1024
    /// ply.
    lmr_gap_most = "LmrGapMost": 236 in 0..=4096;
    /// The reduction, in plies, from which on the node after a move is searched
    /// a ply deeper if the move did its own side no harm, and from which on a
    /// ply less deep if it did much.
    hind_deeper_from = "HindDeeperFrom": 2 in 1..=8;
    hind_shallower_from = "HindShallowerFrom": 3 in 1..=8;
    /// The least depth at which the entry of the position after the table's move
    /// must agree with the table's cutoff.
    dispute_depth = "DisputeDepth": 10 in 2..=40;
    /// How far above beta a score from the table must lie for its entry to end a node
    /// of its own depth.
    equal_deep = "EqualDeep": 100 in 1..=1_000;
    /// The least depth at which an entry that says nothing here loses a ply.
    weaken_depth = "WeakenDepth": 6 in 2..=40;
    /// How much smaller reverse futility pruning's margin is where the opponent's
    /// last move left it worse off, in centipawns.
    rfp_worsening = "RfpWorsening": 2 in 0..=100;
    /// How much lower the bar for a null move lies for a side that is improving.
    null_improving = "NullImproving": 33 in 0..=200;
    /// A null move that fails by less than this takes a ply off the node's depth.
    null_near = "NullNear": 70 in 0..=300;
    /// The least depth at which a null move's cutoff is confirmed by a search.
    null_verify = "NullVerify": 16 in 6..=60;
    /// How many plies less deep ProbCut searches for a side that is improving.
    probcut_improving = "ProbcutImproving": 3 in 0..=4;
    /// By how many plies an entry far above beta may be too shallow.
    table_far_depth = "TableFarDepth": 4 in 1..=10;
    /// How much wider the margin of a singular extension is where the table
    /// remembers the principal variation.
    se_margin_marked = "SeMarginMarked": 58 in -160..=400;
    /// How much a large correction adds to what the other moves fall short, in
    /// 1/64 of it.
    se_correction = "SeCorrection": 43 in 0..=192;
    /// By how much the other moves must fall short for a second ply and for a
    /// third: of a quiet move and of a capture, on the principal variation and
    /// off it; and how much more for the third where the table remembers it.
    se_pv_quiet_two = "SePvQuietTwo": 40 in -300..=400;
    se_pv_quiet_three = "SePvQuietThree": 190 in -300..=600;
    se_pv_capture_two = "SePvCaptureTwo": 170 in -300..=600;
    se_pv_capture_three = "SePvCaptureThree": 370 in -300..=900;
    se_quiet_two = "SeQuietTwo": -130 in -400..=400;
    se_quiet_three = "SeQuietThree": -99 in -400..=400;
    se_capture_two = "SeCaptureTwo": 0 in -400..=400;
    se_capture_three = "SeCaptureThree": 56 in -400..=400;
    se_marked_three = "SeMarkedThree": 66 in -100..=300;
    /// What a multi-cut takes from the record of the table's moves for each ply.
    habit_multi_ply = "HabitMultiPly": 200 in 0..=2_000;
    /// The planned depth below which a capture may be futile, and what its
    /// history counts for there, in centipawns.
    cap_fut_depth = "CapFutDepth": 7 in 2..=20;
    cap_fut_history = "CapFutHistory": 630 in 0..=4_000;
    /// How much more must speak against a node's first move for a second ply
    /// less, in 1/1024 ply.
    first_less_two = "FirstLessTwo": 550 in 1..=8_192;
    /// The depths from which and up to which the moves after one that raised
    /// alpha are searched less deep.
    raise_from = "RaiseFrom": 4 in 1..=12;
    raise_to = "RaiseTo": 11 in 3..=40;
    /// How much more than others a capture with the best history may lose in
    /// quiescence, and one with the worst less.
    qs_trust = "QsTrust": 120 in 0..=400;
    /// How many moves quiescence looks at out of check, beside those of special
    /// kinds.
    qs_moves = "QsMoves": 2 in 1..=12;
    /// How much of what a capture's score lies above beta quiescence keeps, in
    /// 1/64.
    qs_won_share = "QsWonShare": 30 in 0..=64;
    /// The ply and the count of the fifty-move counter from which on a line can go
    /// to and fro.
    shuffle_ply = "ShufflePly": 16 in 4..=100;
    shuffle_clock = "ShuffleClock": 12 in 4..=60;
    /// How much an evaluation above alpha can lower a quiet move's reduction, in
    /// 1/1024 ply.
    lmr_gap_least = "LmrGapLeast": 180 in 0..=4_096;
    /// How much of what a capture takes it may lose and still stand among the good
    /// ones, in 1/64.
    taken_trust = "TakenTrust": 9 in 0..=64;
    /// How much a quiet move that gives check may lose and still come early.
    check_loss = "CheckLoss": 39 in 0..=300;
    /// The weight of the root's own history in the order, in 1/64.
    order_root = "OrderRoot": 150 in 0..=512;
    /// How much more a piece is worth to the evaluation than in an exchange, in
    /// 1/64.
    worth_share = "WorthShare": 130 in 32..=384;
    /// What a capture's record holds of what it takes, and of its history, in
    /// 1/64.
    record_taken = "RecordTaken": 530 in 0..=2_048;
    record_capture = "RecordCapture": 18 in 0..=128;
    /// From how many men on the root's board the network for many men is used.
    many_from = "ManyFrom": 12 in 2..=33;
    /// How many milliseconds a move must have for it, all threads together: it
    /// judges a position better, but lets the search see fewer of them.
    many_time = "ManyTime": 0 in 0..=10_000;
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
        Err(_) => crate::output::say!("info string ignoring {option}: {value} is not a number"),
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
        assert_eq!(many_time(), OPTIONS[OPTIONS.len() - 1].1);
    }
}
