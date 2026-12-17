// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Which positions of a Stockfish-format binpack are trained on, for
//! `binpack`, which decodes them into bulletformat, and for `train
//! --binpack`, which reads them through bullet's binpack loader. A position
//! is kept from ply 16 on, not in check, played on with a quiet move (no
//! capture, promotion, castling or en passant) and scored within
//! [`DECISIVE`] centipawns: the conditions of the filter in bullet's
//! `examples/simple.rs`, with a bound of 3,000 centipawns. Ferrook's own
//! games pass through the same rules in `convert`, apart from the first
//! plies, which its random openings already skip.

use sfbinpack::TrainingDataEntry;
use sfbinpack::chess::{r#move::MoveType, piecetype::PieceType};

/// The score beyond which the filter drops a position, and to which
/// `binpack --clamp` clamps it instead.
pub const DECISIVE: i16 = 3_000;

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
}

pub fn verdict(entry: &TrainingDataEntry) -> Verdict {
    if entry.ply < 16 {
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
