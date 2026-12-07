// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Make and unmake: playing a move in place and taking it back, the
//! alternative to playing it on a copy of the position ("copy-make"). CPW,
//! "Copy-Make", describes both and lists forum threads that compared their
//! speed, such as Robert Hyatt's "copy/make vs make/unmake test results"
//! (CCC, 2009).
//!
//! The engine uses copy-make. Measured at perft on 7 December 2026 with
//! `examples/make-bench.rs`, the two tied on an Apple M4 and copy-make was
//! 4.4% faster on an AMD Zen 3. Make and unmake stays, tested, so that the
//! comparison can be repeated once the search and its evaluation state
//! exist.

use crate::bitboard::Bitboard;
use crate::moves::Move;
use crate::piece::{Piece, PieceKind};
use crate::position::{CastlingRights, Position};
use crate::square::Square;

/// What [`Position::unmake`] needs to restore the position before a move:
/// the captured piece and the state that a move cannot be undone from.
#[derive(Clone, Copy, Debug)]
pub struct Undo {
    captured: Option<Piece>,
    castling: CastlingRights,
    en_passant: Option<Square>,
    halfmove_clock: u16,
    fullmove_number: u16,
    key: u64,
    checkers: Bitboard,
}

impl Position {
    /// Plays `mv` as [`play`](Self::play) does, and returns what
    /// [`unmake`](Self::unmake) needs to take it back.
    pub fn make(&mut self, mv: Move) -> Undo {
        let captured = if mv.is_en_passant() {
            Some(Piece::new(!self.side_to_move, PieceKind::Pawn))
        } else if mv.is_capture() {
            self.board[mv.to().index()]
        } else {
            None
        };
        let undo = Undo {
            captured,
            castling: self.castling,
            en_passant: self.en_passant,
            halfmove_clock: self.halfmove_clock,
            fullmove_number: self.fullmove_number,
            key: self.key,
            checkers: self.checkers,
        };
        self.play(mv);
        undo
    }

    /// Takes back `mv`, which must be the last move made, given the
    /// [`Undo`] that [`make`](Self::make) returned for it.
    pub fn unmake(&mut self, mv: Move, undo: Undo) {
        let us = !self.side_to_move;
        let from = mv.from();
        let to = mv.to();
        if mv.is_castling() {
            let (king_file, rook_file) = if mv.flag() == Move::KINGSIDE_CASTLE {
                (6, 5)
            } else {
                (2, 3)
            };
            let rank = u32::from(from.rank());
            self.shift(Square::from_index(rank * 8 + king_file), from);
            self.shift(Square::from_index(rank * 8 + rook_file), to);
        } else {
            if mv.promotion().is_some() {
                self.lift(to);
                self.place(Piece::new(us, PieceKind::Pawn), from);
            } else {
                self.shift(to, from);
            }
            if let Some(piece) = undo.captured {
                let square = if mv.is_en_passant() {
                    Square::from_index(u32::from(from.rank()) * 8 + u32::from(to.file()))
                } else {
                    to
                };
                self.place(piece, square);
            }
        }
        self.side_to_move = us;
        self.castling = undo.castling;
        self.en_passant = undo.en_passant;
        self.halfmove_clock = undo.halfmove_clock;
        self.fullmove_number = undo.fullmove_number;
        self.key = undo.key;
        self.checkers = undo.checkers;
    }

    // Board changes without key updates: unmake restores the key whole.

    fn place(&mut self, piece: Piece, square: Square) {
        let bit = square.bitboard();
        self.by_color[piece.color().index()] |= bit;
        self.by_kind[piece.kind().index()] |= bit;
        self.board[square.index()] = Some(piece);
    }

    fn lift(&mut self, square: Square) -> Piece {
        let piece = self.board[square.index()].take().expect("a piece to lift");
        let bit = square.bitboard();
        self.by_color[piece.color().index()] ^= bit;
        self.by_kind[piece.kind().index()] ^= bit;
        piece
    }

    fn shift(&mut self, from: Square, to: Square) {
        let piece = self.lift(from);
        self.place(piece, to);
    }
}

/// [`perft`](crate::perft) computed by make and unmake on one position,
/// instead of by playing each move on a copy.
pub fn perft_unmake(position: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = position.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0;
    for &mv in &moves {
        let undo = position.make(mv);
        nodes += perft_unmake(position, depth - 1);
        position.unmake(mv, undo);
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perft::perft;
    use crate::rng::SplitMix64;

    /// Every legal move of every position along random games is made and
    /// taken back, which must restore the position exactly.
    #[test]
    fn unmake_restores_the_position() {
        let starts = [
            crate::fen::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        let plies = if cfg!(miri) { 3 } else { 150 };
        let mut rng = SplitMix64::new(4);
        for fen in starts {
            let mut position = Position::from_fen(fen).unwrap();
            for _ in 0..plies {
                let moves = position.legal_moves();
                if moves.is_empty() {
                    break;
                }
                for &mv in &moves {
                    let before = position.clone();
                    let undo = position.make(mv);
                    position.unmake(mv, undo);
                    assert_eq!(position, before, "{mv} in {before}");
                }
                position.play(moves[rng.below(moves.len() as u64) as usize]);
            }
        }
    }

    #[test]
    fn perft_unmake_matches_perft() {
        let depth = if cfg!(miri) { 2 } else { 3 };
        for fen in [
            crate::fen::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        ] {
            let mut position = Position::from_fen(fen).unwrap();
            let expected = perft(&position, depth);
            assert_eq!(perft_unmake(&mut position, depth), expected, "{fen}");
            assert_eq!(position, Position::from_fen(fen).unwrap());
        }
    }
}
