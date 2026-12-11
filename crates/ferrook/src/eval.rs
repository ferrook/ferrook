// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What the evaluation shares with the rest of the engine: the score type,
//! and the rule that a position where neither side can mate is a draw. The
//! evaluation itself is the network in [`crate::nnue`].

use ferrook_core::{PieceKind, Position};

/// A score in centipawns, from the side to move's point of view.
pub type Score = i32;

/// Whether neither side can possibly mate: no pawns, rooks or queens, and
/// at most one knight or bishop on the board.
pub fn is_insufficient_material(position: &Position) -> bool {
    let heavy = position.by_kind(PieceKind::Pawn)
        | position.by_kind(PieceKind::Rook)
        | position.by_kind(PieceKind::Queen);
    let minors = position.by_kind(PieceKind::Knight) | position.by_kind(PieceKind::Bishop);
    heavy.is_empty() && !minors.more_than_one()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_kings_and_single_minors_are_draws() {
        for fen in [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/3NK3 w - - 0 1",
            "4k3/8/8/8/8/8/8/3BK3 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            assert!(is_insufficient_material(&position), "{fen}");
        }
        let two_knights = Position::from_fen("4k3/8/8/8/8/8/8/2NNK3 w - - 0 1").unwrap();
        assert!(!is_insufficient_material(&two_knights));
    }
}
