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
    table_keep = "TableKeep": 5 in 0..=16;
    /// How many plies of depth an entry of the transposition table loses in worth
    /// with each search after its own.
    table_age = "TableAge": 3 in 0..=32;
    /// Half the width of the first aspiration window, in centipawns.
    aspiration_window = "AspirationWindow": 17 in 5..=80;
    /// How much wider it is for larger scores: this times the score's square,
    /// in 1/2^20 centipawns.
    aspiration_width = "AspirationWidth": 88 in 0..=512;
    /// How much each failure widens the next step of the window, in 1/64.
    aspiration_growth = "AspirationGrowth": 30 in 4..=128;
    /// The greatest depth at which reverse futility pruning applies.
    rfp_depth = "RfpDepth": 11 in 2..=16;
    /// Reverse futility pruning's margin per ply of depth, in centipawns.
    rfp_margin = "RfpMargin": 47 in 20..=200;
    /// The same at deep iterations.
    rfp_margin_deep = "RfpMarginDeep": 63 in 20..=200;
    /// How much smaller reverse futility pruning's margin is for a side that is
    /// improving, in centipawns.
    rfp_improving = "RfpImproving": 5 in 0..=400;
    /// How much it grows with the square of the depth, in 1/8 centipawn.
    rfp_quadratic = "RfpQuadratic": 40 in -64..=64;
    /// How far reverse futility pruning's score lies from beta towards the
    /// evaluation, in 1/64.
    rfp_blend = "RfpBlend": 26 in 0..=64;
    /// The margin of reverse futility pruning in check, in centipawns per ply,
    /// there for the table's score.
    rfp_check_margin = "RfpCheckMargin": 138 in 20..=400;
    /// The greatest depth at which it applies in check.
    rfp_check_depth = "RfpCheckDepth": 12 in 1..=20;
    /// How far its score in check lies from beta towards the table's score, in
    /// 1/64.
    rfp_check_blend = "RfpCheckBlend": 40 in 0..=64;
    /// How many plies deeper reverse futility pruning goes for a side that is
    /// improving.
    rfp_improve_depth = "RfpImproveDepth": 5 in 0..=8;
    /// How much of a fail-high score's part above beta is taken off at depth 1,
    /// less at greater ones, in 1/64 of the score's own weight.
    temper_main = "TemperMain": 78 in 0..=256;
    /// How far the evaluation lies above beta for each ply that ProbCut's
    /// search is shallower, in centipawns.
    probcut_surplus = "ProbcutSurplus": 147 in 50..=1500;
    /// The least depth at which a null move is tried: not 1, as one that just
    /// misses takes a ply off the node's depth.
    null_depth = "NullDepth": 2 in 2..=8;
    /// By how much less a ply the evaluation must beat beta at an expected cut
    /// node that the table does not hold.
    rfp_fresh = "RfpFresh": 6 in -60..=60;
    /// Razoring's margin for the square of the depth.
    razor_quadratic = "RazorQuadratic": 30 in -100..=100;
    /// The share of a malus that the continuation histories take, against that
    /// of a bonus, in 64ths.
    continuation_malus = "ContinuationMalus": 61 in 0..=256;
    /// What the quiet history learns of the last move from each centipawn by
    /// which it changed the evaluation.
    eval_teach = "EvalTeach": 8 in 0..=24;
    /// The largest change that counts, in centipawns.
    teach_most = "TeachMost": 89 in 8..=400;
    /// Below this depth a move learns so even where the table knows the node.
    teach_depth = "TeachDepth": 17 in 1..=24;
    /// How much of the decay of the histories after earlier moves goes by what
    /// they say together, in 1/64; the rest goes by each one's own score.
    base_share = "BaseShare": 51 in 0..=64;
    /// How much shallower the search after a null move is, in 1/1024 ply.
    null_move_base = "NullMoveBase": 5104 in 1024..=8192;
    /// The same per ply of depth.
    null_move_per_depth = "NullMovePerDepth": 309 in 64..=768;
    /// How many centipawns of the evaluation above beta make it a ply more.
    null_move_lead = "NullMoveLead": 245 in 40..=800;
    /// How much shallower that search is for a side that is improving, in
    /// 1/1024 ply.
    null_deep_improving = "NullDeepImproving": -102 in -2048..=2048;
    /// How far the evaluation must lie above beta for a null move, in
    /// centipawns, but for what each ply of depth and an improving side take
    /// off.
    null_bar = "NullBar": 200 in 0..=500;
    /// How little the search after a null move may fall short of beta for the
    /// node to be searched one ply shallower, in centipawns.
    null_move_near_miss = "NullMoveNearMiss": 61 in 0..=200;
    /// The least depth at which a node without a move from the table is searched
    /// one ply shallower.
    iir_depth = "IirDepth": 3 in 2..=12;
    /// How many plies shallower than a node the search must have been that
    /// the table's move comes from, for the move to count for as little as
    /// none.
    iir_gap = "IirGap": 5 in 1..=12;
    /// The same at deep iterations.
    iir_gap_deep = "IirGapDeep": 7 in 1..=12;
    /// The greatest depth at which razoring applies.
    razor_depth = "RazorDepth": 3 in 1..=8;
    /// Razoring's margin per ply of depth, in centipawns.
    razor_margin = "RazorMargin": 172 in 50..=600;
    /// The least depth at which late moves are reduced.
    lmr_depth = "LmrDepth": 3 in 2..=8;
    /// The index, counting from 0, of the first move that may be reduced.
    lmr_index = "LmrIndex": 1 in 1..=8;
    /// The constant term of the late-move reduction, in 1/1024 ply.
    lmr_base = "LmrBase": 1748 in -512..=4096;
    /// The late-move reduction is ln(depth) * ln(move number) divided by
    /// this, in hundredths.
    lmr_divisor = "LmrDivisor": 225 in 100..=600;
    /// How much it grows with ln(depth) alone, in 1/1024 ply,
    lmr_by_depth = "LmrByDepth": -268 in -1024..=1024;
    /// A late quiet move is reduced one ply less for each this much of its
    /// ordering score.
    lmr_history_divisor = "LmrHistoryDivisor": 7600 in 2048..=32768;
    /// How much less a late move is reduced on the principal variation, in
    /// 1/1024 ply.
    lmr_pv = "LmrPv": 2604 in -1024..=4096;
    /// The same there again, in proportion to the part of the root's window
    /// that is left.
    lmr_window = "LmrWindow": 1421 in 0..=3072;
    /// The same for a move that gives check.
    lmr_gives_check = "LmrGivesCheck": 1539 in 0..=3072;
    /// The same for one that answers a check.
    lmr_in_check = "LmrInCheck": 645 in 0..=3072;
    /// The same for a capture that does not lose material.
    lmr_good_capture = "LmrGoodCapture": 914 in 0..=3072;
    /// The history score that changes a late capture's reduction by one ply.
    lmr_capture_divisor = "LmrCaptureDivisor": 1798 in 1024..=32768;
    /// How much more a late move is reduced when the side to move is not
    /// improving, in 1/1024 ply.
    lmr_not_improving = "LmrNotImproving": 657 in 0..=3072;
    /// How much more a late move is reduced at an expected cut node, in
    /// 1/1024 ply.
    lmr_cut_node = "LmrCutNode": 2007 in 0..=3072;
    /// How much more a late move is reduced off the principal variation where
    /// the static evaluation lies ten pawns below alpha, in 1/1024 ply.
    lmr_far = "LmrFar": 1348 in 0..=3072;
    /// How much less a late capture is reduced than a quiet move would be: the
    /// share left, in 1/64.
    lmr_capture_share = "LmrCaptureShare": 34 in 0..=64;
    /// How much more a late move is reduced where the opponent's last move left
    /// it worse off, in 1/1024 ply, as are the next.
    lmr_worsening = "LmrWorsening": 498 in -2048..=2048;
    /// The same where the table's result is as deep as the search.
    lmr_hit_depth = "LmrHitDepth": 316 in -2048..=2048;
    /// The same of a quiet move where the table's move is a capture.
    lmr_table_capture = "LmrTableCapture": 785 in -2048..=3072;
    /// The same at an expected cut node without a move from the table.
    lmr_no_move = "LmrNoMove": 411 in -2048..=3072;
    /// The same for each time that alpha has risen at the node.
    lmr_raise = "LmrRaise": 810 in -2048..=3072;
    /// The same where the nodes one ply on keep failing high.
    lmr_cutoffs = "LmrCutoffs": 508 in -2048..=3072;
    /// How many cutoffs one ply on count as many.
    many_cutoffs = "ManyCutoffs": 2 in 0..=10;
    /// How much less a pawn's move to the sixth or seventh rank is reduced.
    lmr_passed = "LmrPassed": 332 in -2048..=2048;
    /// How much less a move is reduced that takes a piece off a lesser one's
    /// squares, and how much more one that puts it there.
    lmr_escape = "LmrEscape": 351 in -2048..=2048;
    /// How much less a late move is reduced per 16 centipawns that the
    /// evaluation gained since the side's last move.
    lmr_improvement = "LmrImprovement": 65 in -256..=256;
    /// How much less a quiet move is reduced that improves the evaluation by
    /// more than any reduced before it, in 1/1024 ply.
    lmr_record = "LmrRecord": 2130 in 0..=3072;
    /// A late move that beats the best score by less than this is searched
    /// again one ply shallower, in centipawns.
    lmr_shallower_margin = "LmrShallowerMargin": 19 in 0..=40;
    /// By how many centipawns a later move must beat alpha on the principal
    /// variation.
    pv_step = "PvStep": 2 in 0..=24;
    /// The weight of threats by lesser pieces in a quiet move's ordering
    /// score, in 1/64.
    threat_order_weight = "ThreatOrderWeight": 51 in 0..=256;
    /// What a knight or bishop gains in the ordering by leaving a square that a
    /// lesser piece attacks.
    escape_minor = "EscapeMinor": 4532 in 0..=24000;
    /// The same of a rook.
    escape_rook = "EscapeRook": 11109 in 0..=36000;
    /// The same of a queen.
    escape_queen = "EscapeQueen": 9267 in 0..=48000;
    /// History pruning skips a quiet move whose ordering score lies this far
    /// below zero per ply of depth.
    history_pruning_margin = "HistoryPruningMargin": 3977 in 500..=16384;
    /// How much further below zero that bound lies at every depth.
    history_pruning_base = "HistoryPruningBase": -194 in -8192..=8192;
    /// How much lower it is for a side that is improving.
    prune_improving = "PruneImproving": 205 in -8192..=8192;
    /// The greatest depth at which futility pruning applies: for a quiet move
    /// the depth that it would be searched to.
    futility_depth = "FutilityDepth": 10 in 2..=16;
    /// Futility pruning's margin at depth 0, in centipawns.
    futility_base = "FutilityBase": 134 in 0..=300;
    /// Futility pruning's margin per ply of depth, in centipawns.
    futility_per_depth = "FutilityPerDepth": 101 in 20..=200;
    /// The futility margin of captures that lose material, in 1/64 of that of
    /// quiet moves.
    losing_futility = "LosingFutility": 58 in 0..=256;
    /// The greatest depth at which late-move pruning applies.
    lmp_depth = "LmpDepth": 10 in 2..=16;
    /// Late-move pruning keeps this many quiet moves,
    lmp_base = "LmpBase": 7 in 0..=12;
    /// plus this many sixteenths of the square of the depth,
    lmp_per_depth = "LmpPerDepth": 17 in 4..=64;
    /// and so much of both, in 1/64, when the side to move is not improving.
    lmp_not_improving = "LmpNotImproving": 38 in 8..=64;
    /// The share of it at an expected cut node, in 64ths.
    lmp_cut = "LmpCut": 70 in 16..=256;
    /// The greatest depth at which SEE pruning applies.
    see_depth = "SeeDepth": 14 in 3..=20;
    /// The same at deep iterations.
    see_depth_deep = "SeeDepthDeep": 17 in 3..=20;
    /// A quiet move may lose this many centipawns per ply of depth by static
    /// exchange evaluation before SEE pruning skips it.
    see_quiet_margin = "SeeQuietMargin": 58 in 10..=200;
    /// A capture may lose this many centipawns per ply of depth squared by
    /// static exchange evaluation before SEE pruning skips it.
    see_capture_margin = "SeeCaptureMargin": 37 in 5..=100;
    /// What the history of a quiet move adds to what it may lose, in 1/65536.
    see_history = "SeeHistory": 163 in 0..=256;
    /// How much more a move may lose at an expected cut node.
    see_cut_node = "SeeCutNode": 3 in -200..=200;
    /// How much more a move may lose where the opponent's last move left it
    /// worse off.
    see_worsening = "SeeWorsening": 11 in -200..=200;
    /// How much more a capture may lose at depth 2.
    see_capture_two = "SeeCaptureTwo": -51 in -400..=400;
    /// What a quiet move that gives check may lose in an exchange, in 1/64 of
    /// what a capture may.
    see_check_share = "SeeCheckShare": 40 in 0..=256;
    /// The value of a knight in an exchange, where a pawn's is 100.
    see_knight = "SeeKnight": 293 in 150..=600;
    /// The same of a bishop.
    see_bishop = "SeeBishop": 349 in 150..=600;
    /// The same of a rook.
    see_rook = "SeeRook": 595 in 250..=1000;
    /// The same of a queen.
    see_queen = "SeeQueen": 1417 in 400..=2000;
    /// The history bonus of a cutoff per ply of depth.
    history_bonus_per_ply = "HistoryBonusPerPly": 141 in 16..=640;
    /// The largest history bonus of a cutoff.
    history_bonus_max = "HistoryBonusMax": 1482 in 200..=4000;
    /// What is taken off the bonus at every depth.
    history_bonus_offset = "HistoryBonusOffset": -302 in -500..=1000;
    /// Each move tried in vain before the one that cut off raises the bonus by a
    /// sixteenth, up to so many moves.
    tried_most = "TriedMost": 18 in 0..=48;
    /// Up to this depth, a quiet move gains nothing if it was the first quiet
    /// one tried.
    trivial_depth = "TrivialDepth": 2 in 0..=8;
    /// What a quiet move tried before a cutoff loses in its history per ply of
    /// depth.
    history_malus_per_ply = "HistoryMalusPerPly": 327 in 16..=640;
    /// The most it loses.
    history_malus_max = "HistoryMalusMax": 933 in 200..=4000;
    /// The same at deep iterations.
    history_malus_max_deep = "HistoryMalusMaxDeep": 1041 in 200..=4000;
    /// What is taken off the malus at every depth.
    history_malus_offset = "HistoryMalusOffset": -126 in -500..=1000;
    /// The size of the changes to the continuation histories against those to
    /// the quiet history, in 1/64.
    continuation_bonus = "ContinuationBonus": 79 in 0..=256;
    /// What a quiet move's history starts from in a new game.
    quiet_start = "QuietStart": -613 in -4096..=4096;
    /// The same of its continuation histories.
    continuation_start = "ContinuationStart": -215 in -4096..=4096;
    /// How much of the moves' histories is kept from one search to the next, in
    /// 1/64.
    history_keep = "HistoryKeep": 62 in 0..=64;
    /// What a capture gains by a cutoff, or loses by one after it, per ply of
    /// depth.
    capture_bonus_per_ply = "CaptureBonusPerPly": 189 in 16..=640;
    /// The most it gains or loses.
    capture_bonus_max = "CaptureBonusMax": 1657 in 200..=4000;
    /// The value of a knight in the order of captures, where a pawn's is 100.
    order_knight = "OrderKnight": 343 in 150..=600;
    /// The same of a bishop.
    order_bishop = "OrderBishop": 249 in 150..=600;
    /// The same of a rook.
    order_rook = "OrderRook": 506 in 250..=1000;
    /// The same of a queen.
    order_queen = "OrderQueen": 1077 in 400..=2000;
    /// The weight of a capture's history in its ordering score, in 1/1024.
    capture_history_weight = "CaptureHistoryWeight": 525 in 0..=1024;
    /// What a capture with the best history may lose, in centipawns, and still
    /// stand among the good ones; one with the worst history must win as much.
    capture_trust = "CaptureTrust": 286 in 0..=600;
    /// The weight in a quiet move's ordering score, in 1/64, of its history,
    order_quiet = "OrderQuiet": 48 in 0..=256;
    /// of its history where the pawns stood the same,
    order_pawns = "OrderPawns": 40 in 0..=256;
    /// of its continuation history after the opponent's last move,
    order_last = "OrderLast": 80 in 0..=256;
    /// of the one after the side to move's own last move,
    order_second = "OrderSecond": 60 in 0..=256;
    /// and of the one after its own move before that.
    order_fourth = "OrderFourth": 43 in 0..=128;
    /// The bonus of the move that led to a node that failed low, in 1/64 of a
    /// cutoff's.
    prior_bonus = "PriorBonus": 69 in 0..=256;
    /// At what count of the fifty-move counter, in plies, an evaluation would
    /// have faded to nothing.
    fifty_scale = "FiftyScale": 198 in 110..=400;
    /// How much more an evaluation is worth for each point of pieces beyond 35,
    /// in 1/8192 (such a scale is common; the clean-room reports found one in
    /// Stockfish, Reckless and Viridithas, among others).
    eval_officers = "EvalOfficers": 16 in -100..=100;
    /// The same at deep iterations.
    eval_officers_deep = "EvalOfficersDeep": 57 in -100..=100;
    /// The scale of an evaluation with 18 to 21 pieces on the board, in 1/256.
    stack_scale4 = "StackScale4": 264 in 64..=448;
    /// The scale of an evaluation with 30 to 32 pieces on the board, in 1/256.
    stack_scale7 = "StackScale7": 259 in 64..=448;
    /// What is added to one with 2 to 5 pieces, for the side to move.
    stack_shift0 = "StackShift0": 10 in -60..=60;
    /// The largest weight, in 1/256, with which a search's result moves the
    /// correction history.
    correction_weight_max = "CorrectionWeightMax": 32 in 2..=64;
    /// How much more an error weighs for each ply of the search that found it,
    /// in 1/64.
    correction_per_depth = "CorrectionPerDepth": 190 in 16..=192;
    /// Larger errors of the static evaluation than this count as this much for
    /// the correction history, in centipawns: they come from tactics more than
    /// from the arrangement of the pieces.
    correction_error_limit = "CorrectionErrorLimit": 232 in 32..=1024;
    /// The largest correction that each of its tables holds, in centipawns.
    correction_limit = "CorrectionLimit": 61 in 16..=127;
    /// The same at deep iterations.
    correction_limit_deep = "CorrectionLimitDeep": 84 in 16..=127;
    /// The weight of each table of the correction history, in 1/64: pawns.
    correction_pawns = "CorrectionPawns": 55 in 0..=128;
    /// See `correction_pawns`: each side's pieces.
    correction_pieces = "CorrectionPieces": 76 in 0..=128;
    /// The same at deep iterations.
    correction_pieces_deep = "CorrectionPiecesDeep": 99 in 0..=128;
    /// See `correction_pawns`: both sides' knights and bishops.
    correction_minor = "CorrectionMinor": 31 in 0..=128;
    /// The weight of the correction by the squares of both kings, in 64ths.
    correction_kings = "CorrectionKings": 9 in -64..=128;
    /// See `correction_pawns`: the last two moves.
    correction_moves = "CorrectionMoves": 84 in 0..=128;
    /// The least depth at which the table's move may get a singular extension.
    se_min_depth = "SeMinDepth": 6 in 4..=12;
    /// How many plies shallower than the node the search may have been that the
    /// table's score comes from, for the table's move to get one.
    se_table_depth = "SeTableDepth": 3 in 1..=6;
    /// The same at deep iterations.
    se_table_depth_deep = "SeTableDepthDeep": 5 in 1..=6;
    /// From so many plies beyond the first on, a line's moves are extended by
    /// one ply at most.
    se_most_doubles = "SeMostDoubles": 9 in 1..=20;
    /// How far below the table's score, per ply of depth, the singular
    /// extension's window lies, in 1/16 centipawn.
    se_margin = "SeMargin": 25 in 0..=160;
    /// What each ply of the table's search from three less than the node on
    /// adds to it, in 1/16 centipawn.
    se_deeper = "SeDeeper": -15 in -200..=200;
    /// How far below the singular extension's window every other move must
    /// fail for the table's move to be searched two plies deeper, in
    /// centipawns.
    se_double_margin = "SeDoubleMargin": 0 in 0..=100;
    /// The same for a quiet move of the table to be searched three plies deeper.
    se_triple_margin = "SeTripleMargin": 16 in 0..=400;
    /// The depth of the singular extension's search, in 1/64 of the node's.
    /// At the least depth of such a node it must not be none, as the
    /// quiescence search does not leave the table's move out.
    se_depth = "SeDepth": 28 in 13..=52;
    /// The least depth at which ProbCut is tried.
    probcut_depth = "ProbcutDepth": 6 in 3..=12;
    /// How many plies shallower than a normal child ProbCut's confirming search
    /// is at least.
    probcut_reduction = "ProbcutReduction": 4 in 1..=6;
    /// How far above beta ProbCut's raised beta lies, in centipawns.
    probcut_margin = "ProbcutMargin": 210 in 50..=500;
    /// How much higher it is raised for each ply of depth beyond six.
    probcut_per_depth = "ProbcutPerDepth": 13 in -40..=40;
    /// How many captures quiescence searches before it becomes choosy.
    qs_moves = "QsMoves": 3 in 1..=8;
    /// How many more it searches at its first ply where the main search has run
    /// out of depth.
    qs_first = "QsFirst": 1 in -3..=8;
    /// How many centipawns more it may lose at quiescence's first ply where the
    /// main search has run out of depth.
    qs_give_first = "QsGiveFirst": -9 in -300..=400;
    /// How many moves the clock is planned to last, if the GUI does not say.
    time_horizon = "TimeHorizon": 23 in 12..=60;
    /// How much of a move each one after the next counts for in the plan, in
    /// hundredths, with a number of moves to go.
    time_to_go = "TimeToGo": 70 in 20..=200;
    /// The hard limit, in hundredths of the soft one.
    time_hard = "TimeHard": 895 in 150..=1200;
    /// How many moves' delays the clock keeps back where no increment pays for
    /// them.
    time_unpaid = "TimeUnpaid": 16 in 0..=60;
    /// How much more time a move gets for a lead on the clock, in per cent
    /// for a lead of all of it.
    time_lead = "TimeLead": 90 in 0..=150;
    /// The most that a lead or a deficit on the clock changes, in per cent.
    time_lead_most = "TimeLeadMost": 31 in 0..=60;
    /// An iteration starts only if it should end within this many hundredths
    /// of the scaled soft limit.
    time_most = "TimeMost": 539 in 100..=600;
    /// How much of the soft limit a best move that has just changed gets, in
    /// hundredths.
    time_changed = "TimeChanged": 185 in 80..=300;
    /// The same for one kept once.
    time_kept_once = "TimeKeptOnce": 144 in 60..=250;
    /// The same for one kept twice.
    time_kept_twice = "TimeKeptTwice": 110 in 50..=200;
    /// The same for one kept three times.
    time_kept_thrice = "TimeKeptThrice": 117 in 40..=180;
    /// The same for one kept longer.
    time_settled = "TimeSettled": 77 in 30..=150;
    /// The share of a move's time that it gets where the opponent played the
    /// reply that the last search expected.
    time_predicted = "TimePredicted": 89 in 40..=100;
    /// How much each centipawn that the score fell adds to the time, in
    /// 1/15,000.
    time_drop = "TimeDrop": 118 in 0..=400;
    /// How strongly the best move's share of the nodes changes the time, in
    /// hundredths.
    time_effort = "TimeEffort": 171 in 0..=400;
    /// The share at which it does not, in hundredths.
    time_usual_effort = "TimeUsualEffort": 62 in 30..=100;
    /// How much a score two pawns away from the root's evaluation adds to the
    /// time against one that agrees with it, in hundredths.
    time_doubt = "TimeDoubt": 25 in 0..=150;
    /// What each iteration beyond the twelfth, up to twelve, adds to the root's
    /// window, in 1/16 of a centipawn.
    asp_deep = "AspDeep": -8 in -32..=64;
    /// How far the window opens around the mean of the last scores instead of
    /// the last one, in 1/64.
    asp_average = "AspAverage": 48 in 0..=64;
    /// How many centipawns lower ProbCut's raised beta is for an improving
    /// side.
    prob_improving = "ProbImproving": 19 in -200..=200;
    /// How far ProbCut's score is drawn towards beta, in 1/64.
    prob_draw = "ProbDraw": 13 in 0..=64;
    /// How much less late moves are reduced where the table remembers the
    /// principal variation, in 1/1024 ply.
    lmr_marked = "LmrMarked": 1374 in -2048..=3072;
    /// How much of that is taken back if the table's score lies at or below
    /// alpha.
    lmr_marked_low = "LmrMarkedLow": 232 in -2048..=3072;
    /// How much less yet if the table's entry is as deep as the node.
    lmr_marked_deep = "LmrMarkedDeep": 233 in -2048..=3072;
    /// How much less yet at an expected cut node.
    lmr_marked_cut = "LmrMarkedCut": 124 in -2048..=3072;
    /// LmrBase in the reduction that the pruning of quiet moves goes by.
    prune_base = "PruneBase": 1725 in -512..=4096;
    /// LmrDivisor in it.
    prune_divisor = "PruneDivisor": 282 in 100..=600;
    /// LmrCutNode in it.
    prune_cut_node = "PruneCutNode": 332 in -1024..=3072;
    /// LmrWorsening in it.
    prune_worsening = "PruneWorsening": 434 in -1024..=3072;
    /// LmrHitDepth in it.
    prune_hit_depth = "PruneHitDepth": 226 in -1024..=2048;
    /// LmrPv in it.
    prune_pv = "PrunePv": 576 in -1024..=4096;
    /// How many centipawns narrower futility's margin is where the table's
    /// score is an upper bound.
    fut_upper = "FutUpper": 32 in -100..=200;
    /// How many centipawns the best history adds to it.
    fut_history = "FutHistory": 165 in -80..=400;
    /// How many centipawns more a quiet move may lose by exchange for a quarter
    /// of the square of the depth that it would be searched to.
    see_quiet_square = "SeeQuietSquare": 19 in -40..=80;
    /// What is added to a capture's reduction, in 1/1024 ply.
    cap_base = "CapBase": 75 in -2048..=2048;
    /// What is added to it at an expected cut node.
    cap_cut = "CapCut": 210 in -2048..=2048;
    /// What a piece of 1,000 centipawns takes off it.
    cap_taken = "CapTaken": 90 in -2048..=3072;
    /// How much less each later quiet move loses when another one cuts off, in
    /// 1/1024, for ten moves.
    malus_later = "MalusLater": 14 in -100..=100;
    /// How much less each of them loses for each one tried, up to sixteen, in
    /// 1/1024.
    malus_by_count = "MalusByCount": 9 in -60..=60;
    /// What a capture tried before a cutoff loses, in 1/64 of what one that
    /// cuts off gains.
    capture_malus = "CaptureMalus": 112 in 0..=256;
    /// How much more it gets if the score lies 35 centipawns below what the
    /// evaluation before that move had promised.
    prior_promised = "PriorPromised": 47 in -64..=256;
    /// How many centipawns are added to the evaluation's change that teaches.
    teach_bias = "TeachBias": 7 in -48..=48;
    /// How much a change for the worse counts in the lesson, in 1/64 of one for
    /// the better.
    teach_loss = "TeachLoss": 14 in 0..=160;
    /// How fast the corrections learn that an evaluation was too high, in 1/64.
    corr_down = "CorrDown": 74 in 0..=192;
    /// How fast those by each side's pieces learn, in 1/64.
    corr_rate_pieces = "CorrRatePieces": 76 in 0..=192;
    /// How fast the one by the minor pieces learns, in 1/64.
    corr_rate_minor = "CorrRateMinor": 78 in 0..=192;
    /// By how much the evaluation grows for each pawn on the board beyond ten,
    /// in 1/8192.
    eval_pawns = "EvalPawns": 11 in -600..=600;
    /// The weight of the correction by the last move after the one four plies
    /// back, in 1/64.
    correction_fourth = "CorrectionFourth": 51 in 0..=128;
    /// Which part of the order's share of the history with these pawns the
    /// reductions leave out, in 1/64.
    lmr_pawns_less = "LmrPawnsLess": 26 in 0..=64;
    /// What part of the evaluation's correction, whichever way it goes, is
    /// added to the margin of reverse futility pruning, in 1/64.
    rfp_correction = "RfpCorrection": 42 in -128..=192;
    /// What each 16 centipawns of the evaluation's correction take off the
    /// reductions, in 1/1024 ply.
    lmr_correction = "LmrCorrection": 80 in -512..=1024;
    /// What part of the correction the margins for a second and third ply of a
    /// singular extension give back, in 1/64.
    se_corr = "SeCorr": 8 in -64..=128;
    /// How much further, in centipawns, the other moves must fall short on the
    /// principal variation for the table's move to be searched two plies deeper
    /// there.
    se_pv_two = "SePvTwo": 90 in 0..=1000;
    /// By how many centipawns the null move's bar falls for each null move that
    /// has already held after another move of the same parent, up to four.
    null_siblings = "NullSiblings": 30 in 0..=200;
    /// The bonus of the move that led to a node that failed low as expected, in
    /// 1/64 of a cutoff's.
    prior_all = "PriorAll": 40 in -64..=256;
    /// How much more such a move gets for each eight moves before it in its
    /// order, up to sixteen.
    prior_late = "PriorLate": 40 in -64..=128;
    /// How much more it gets if it was the table's move.
    prior_table = "PriorTable": 56 in -64..=256;
    /// How much more it gets if the score lies 35 centipawns below the
    /// evaluation.
    prior_below = "PriorBelow": 64 in -64..=256;
    /// From how many men on the root's board the network for many men is used.
    many_from = "ManyFrom": 18 in 2..=33;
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
