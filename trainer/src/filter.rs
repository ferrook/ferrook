// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Which positions of a Stockfish-format binpack are trained on, for
//! `binpack`, which decodes them into bulletformat, and for `train
//! --binpack`, which decodes them on the way (`unpack.rs`). A position is kept
//! from ply 16 on, not in check, played on with a quiet move (no capture,
//! promotion, castling or en passant; `train --losing-captures` also keeps
//! those before a capture that loses material) and scored within [`DECISIVE`]
//! centipawns: the conditions of the filter in bullet's `examples/simple.rs`,
//! with a bound of 3,000 centipawns. Ferrook's own games pass through the same
//! rules in `convert`, apart from the first plies, which its random openings
//! already skip.

use sfbinpack::TrainingDataEntry;
use sfbinpack::chess::{r#move::MoveType, piecetype::PieceType};

/// The score beyond which the filter drops a position, and to which
/// `binpack --clamp` clamps it instead.
pub const DECISIVE: i16 = 3_000;

/// The score by which a filtered set marks the positions to leave out
/// (Stockfish's "no value"): those of the public `v6` sets whose best move
/// wins by far, by a search with several lines.
pub const LEFT_OUT: i16 = 32_002;

/// The filter's verdict on a position: one reason for each dropped position,
/// the score's last, so that `Decisive` counts only positions dropped for
/// their score alone.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Kept,
    /// Before ply 16.
    Early,
    /// The side to move is in check.
    Check,
    /// Played on with a capture, a promotion, castling or en passant.
    Noisy,
    /// Scored beyond 3,000 centipawns.
    Decisive,
    /// Marked by the set it comes from as not to be trained on.
    LeftOut,
}

/// Whether the game went on with a capture that is neither a promotion nor en
/// passant.
#[allow(dead_code)] // Only `train` asks; `binpack` drops them all.
pub fn is_plain_capture(entry: &TrainingDataEntry) -> bool {
    entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() != PieceType::None
}

pub fn verdict(entry: &TrainingDataEntry) -> Verdict {
    if entry.score == LEFT_OUT {
        Verdict::LeftOut
    } else if entry.ply < 16 {
        Verdict::Early
    } else if entry.pos.is_checked(entry.pos.side_to_move()) {
        Verdict::Check
    } else if entry.mv.mtype() != MoveType::Normal
        || entry.pos.piece_at(entry.mv.to()).piece_type() != PieceType::None
    {
        Verdict::Noisy
    } else if entry.score.unsigned_abs() > DECISIVE.unsigned_abs() {
        Verdict::Decisive
    } else {
        Verdict::Kept
    }
}
