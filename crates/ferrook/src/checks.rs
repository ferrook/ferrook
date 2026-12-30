// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Whether a move gives check, told from what is found once for a position:
//! the squares from which each kind of piece would attack the enemy king, and
//! the pieces that hide him from a slider of their own side (CPW, "Check",
//! "Discovered Check" and "Checks and Pinned Pieces (Bitboards)"; Stockfish
//! keeps the same for each position, as the twelfth clean-room report of M7
//! found).

use ferrook_core::attacks::{
    between, bishop_attacks, knight_attacks, line, pawn_attacks, rook_attacks,
};
use ferrook_core::{Bitboard, Move, PieceKind, Position, Square};

/// From where the side to move gives check.
pub struct Checks {
    /// For each kind of piece, the squares from which it attacks the enemy king.
    pub squares: [Bitboard; 6],
    /// The side's pieces that stand alone between one of its sliders and the
    /// enemy king: one that leaves the line uncovers a check.
    shields: Bitboard,
    /// Where the enemy king stands.
    king: Square,
}

impl Checks {
    /// What gives check in `position`.
    pub fn of(position: &Position) -> Self {
        let us = position.side_to_move();
        let (king, occupied) = (position.king(!us), position.occupied());
        let straight = rook_attacks(king, occupied);
        let slanting = bishop_attacks(king, occupied);
        let mut squares = [Bitboard::EMPTY; 6];
        squares[PieceKind::Pawn.index()] = pawn_attacks(!us, king);
        squares[PieceKind::Knight.index()] = knight_attacks(king);
        squares[PieceKind::Bishop.index()] = slanting;
        squares[PieceKind::Rook.index()] = straight;
        squares[PieceKind::Queen.index()] = straight | slanting;
        // A shield is to this side what a pinned piece is to the other, and is
        // found in the same way (the wiki's page on pinned pieces): without this
        // side's first piece on each line one of its sliders may reach the king,
        // and that piece was what kept it from him.
        let own = position.by_color(us);
        let sliders = |kind| own & (position.by_kind(kind) | position.by_kind(PieceKind::Queen));
        let mut shields = Bitboard::EMPTY;
        let nearest = straight & own;
        if nearest.any() {
            let behind = rook_attacks(king, occupied ^ nearest) & sliders(PieceKind::Rook);
            for slider in behind {
                shields |= between(king, slider) & nearest;
            }
        }
        let nearest = slanting & own;
        if nearest.any() {
            let behind = bishop_attacks(king, occupied ^ nearest) & sliders(PieceKind::Bishop);
            for slider in behind {
                shields |= between(king, slider) & nearest;
            }
        }
        Self {
            squares,
            shields,
            king,
        }
    }

    /// Whether `mv`, a legal move of `position`, gives check: the answer of
    /// [`Position::gives_check`], which is asked where more than one piece
    /// changes.
    #[inline]
    pub fn given_by(&self, position: &Position, mv: Move) -> bool {
        if mv.is_castling() || mv.is_en_passant() || mv.promotion().is_some() {
            return position.gives_check(mv);
        }
        let (from, to) = (mv.from(), mv.to());
        let kind = position
            .piece_at(from)
            .map_or(PieceKind::Pawn, |piece| piece.kind());
        self.squares[kind.index()].contains(to)
            || self.shields.contains(from) && !line(self.king, from).contains(to)
    }
}

#[cfg(test)]
mod tests {
    use ferrook_core::rng::SplitMix64;

    use super::*;

    #[test]
    fn checks_are_told_as_by_playing_the_move() {
        // Random games from positions with many lines, promotions, castling and
        // captures en passant: every legal move, against playing it.
        let mut rng = SplitMix64::new(41);
        let (mut direct, mut uncovered, mut special) = (0, 0, 0);
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "3k4/3P4/3K4/8/1b1B1b2/8/R2N2R1/3Q4 w - - 0 1",
        ] {
            for _ in 0..if cfg!(debug_assertions) { 4 } else { 200 } {
                let mut position = Position::from_fen(fen).unwrap();
                for _ in 0..80 {
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let checks = Checks::of(&position);
                    for &mv in &moves {
                        let mut child = position.clone();
                        child.play(mv);
                        let told = checks.given_by(&position, mv);
                        assert_eq!(told, child.in_check(), "{mv:?} in {}", position);
                        if told {
                            let kind = position.piece_at(mv.from()).unwrap().kind();
                            if mv.is_castling() || mv.is_en_passant() || mv.promotion().is_some() {
                                special += 1;
                            } else if checks.squares[kind.index()].contains(mv.to()) {
                                direct += 1;
                            } else {
                                uncovered += 1;
                            }
                        }
                    }
                    position.play(moves[rng.below(moves.len() as u64) as usize]);
                }
            }
        }
        assert!(
            direct > 100 && uncovered > 10 && special > 10,
            "{direct} {uncovered} {special}"
        );
    }
}
