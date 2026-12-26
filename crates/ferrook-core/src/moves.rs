// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Moves and move lists.

use std::fmt;

use crate::list::List;
use crate::piece::PieceKind;
use crate::square::Square;

/// A move, packed into 16 bits as the Chess Programming Wiki's "Encoding
/// Moves" page describes: the from-square in bits 0–5, the to-square in bits
/// 6–11 and a four-bit flag in bits 12–15.
///
/// | flag  | move                                                 |
/// |-------|------------------------------------------------------|
/// | 0     | quiet                                                |
/// | 1     | double pawn push                                     |
/// | 2     | kingside castling                                    |
/// | 3     | queenside castling                                   |
/// | 4     | capture                                              |
/// | 5     | en passant capture                                   |
/// | 8–11  | promotion to knight, bishop, rook or queen           |
/// | 12–15 | capture and promotion to knight, bishop, rook, queen |
///
/// Bit 2 of the flag marks every capture and bit 3 every promotion. A
/// castling move goes from the king's square to the rook's square; its UCI
/// form, which [`Display`](fmt::Display) prints, names the king's
/// destination instead, but for Chess960 (see [`Move::to_uci`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Move(u16);

impl Move {
    pub(crate) const QUIET: u16 = 0;
    pub(crate) const DOUBLE_PUSH: u16 = 1;
    pub(crate) const KINGSIDE_CASTLE: u16 = 2;
    pub(crate) const QUEENSIDE_CASTLE: u16 = 3;
    pub(crate) const CAPTURE: u16 = 4;
    pub(crate) const EN_PASSANT: u16 = 5;
    pub(crate) const PROMOTION: u16 = 8;

    pub(crate) const fn new(from: Square, to: Square, flag: u16) -> Move {
        Move(from.index() as u16 | (to.index() as u16) << 6 | flag << 12)
    }

    /// The flag of a promotion to `kind`, which must be a knight, bishop,
    /// rook or queen.
    pub(crate) const fn promotion_flag(kind: PieceKind, capture: bool) -> u16 {
        debug_assert!(matches!(
            kind,
            PieceKind::Knight | PieceKind::Bishop | PieceKind::Rook | PieceKind::Queen
        ));
        let capture = if capture { Move::CAPTURE } else { 0 };
        Move::PROMOTION | capture | (kind.index() as u16 - 1)
    }

    /// The square the moving piece leaves; for castling, the king's.
    pub const fn from(self) -> Square {
        Square::from_index((self.0 & 63) as u32)
    }

    /// The square the moving piece goes to; for castling, the rook's.
    pub const fn to(self) -> Square {
        Square::from_index((self.0 >> 6 & 63) as u32)
    }

    pub(crate) const fn flag(self) -> u16 {
        self.0 >> 12
    }

    /// The move's 16 bits, for storing it compactly, for example in a
    /// transposition table.
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// The move with these 16 bits, as [`to_bits`](Self::to_bits) gave
    /// them. Any 16 bits make some move, legal or not: check a move read
    /// back from storage against the legal moves before playing it.
    pub const fn from_bits(bits: u16) -> Move {
        Move(bits)
    }

    /// Whether the move captures, en passant included.
    pub const fn is_capture(self) -> bool {
        self.flag() & Move::CAPTURE != 0
    }

    /// Whether the move is an en passant capture.
    pub const fn is_en_passant(self) -> bool {
        self.flag() == Move::EN_PASSANT
    }

    /// Whether the move castles.
    pub const fn is_castling(self) -> bool {
        self.flag() == Move::KINGSIDE_CASTLE || self.flag() == Move::QUEENSIDE_CASTLE
    }

    /// The piece a pawn promotes to, if this is a promotion.
    pub const fn promotion(self) -> Option<PieceKind> {
        if self.flag() & Move::PROMOTION != 0 {
            Some(PieceKind::ALL[(self.flag() & 3) as usize + 1])
        } else {
            None
        }
    }

    /// Where a castling move, which this must be, takes the king and the rook:
    /// to the g- and the f-file kingside, to the c- and the d-file queenside,
    /// from wherever they stood.
    pub const fn castled(self) -> [Square; 2] {
        debug_assert!(self.is_castling());
        let first = self.from().rank() as u32 * 8;
        if self.flag() == Move::KINGSIDE_CASTLE {
            [Square::from_index(first + 6), Square::from_index(first + 5)]
        } else {
            [Square::from_index(first + 2), Square::from_index(first + 3)]
        }
    }

    /// The king's destination for a castling move, else the to-square.
    const fn uci_target(self) -> Square {
        if self.is_castling() {
            self.castled()[0]
        } else {
            self.to()
        }
    }

    /// The move in UCI notation, as [`Display`](fmt::Display) prints it, or
    /// with `chess960` as the protocol wants it in a game of Chess960:
    /// castling as the king's move to its rook's square, such as `e1h1`, since
    /// the king's destination may be a square that it can also step to.
    pub fn to_uci(self, chess960: bool) -> String {
        if chess960 && self.is_castling() {
            format!("{}{}", self.from(), self.to())
        } else {
            self.to_string()
        }
    }
}

/// The move in UCI notation, such as `e2e4`, `e1g1` or `a7a8q`.
impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.from(), self.uci_target())?;
        if let Some(kind) = self.promotion() {
            write!(f, "{}", kind.letter())?;
        }
        Ok(())
    }
}

impl fmt::Debug for Move {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// The legal moves of a position, with room for more than any position has:
/// the maximum in a reachable position is 218 (CPW, "Chess Position").
pub type MoveList = List<Move, 256>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fields_round_trip() {
        let mv = Move::new(
            Square::E7,
            Square::D8,
            Move::promotion_flag(PieceKind::Knight, true),
        );
        assert_eq!(mv.from(), Square::E7);
        assert_eq!(mv.to(), Square::D8);
        assert!(mv.is_capture());
        assert_eq!(mv.promotion(), Some(PieceKind::Knight));
        assert_eq!(mv.to_string(), "e7d8n");

        let mv = Move::new(
            Square::A2,
            Square::A1,
            Move::promotion_flag(PieceKind::Queen, false),
        );
        assert!(!mv.is_capture());
        assert_eq!(mv.promotion(), Some(PieceKind::Queen));
        assert_eq!(mv.to_string(), "a2a1q");

        let mv = Move::new(Square::E5, Square::D6, Move::EN_PASSANT);
        assert!(mv.is_capture() && mv.is_en_passant() && !mv.is_castling());
        assert_eq!(mv.promotion(), None);
    }

    #[test]
    fn castling_prints_the_king_destination() {
        assert_eq!(
            Move::new(Square::E1, Square::H1, Move::KINGSIDE_CASTLE).to_string(),
            "e1g1"
        );
        assert_eq!(
            Move::new(Square::E1, Square::A1, Move::QUEENSIDE_CASTLE).to_string(),
            "e1c1"
        );
        assert_eq!(
            Move::new(Square::E8, Square::H8, Move::KINGSIDE_CASTLE).to_string(),
            "e8g8"
        );
        assert_eq!(
            Move::new(Square::E8, Square::A8, Move::QUEENSIDE_CASTLE).to_string(),
            "e8c8"
        );
        assert!(Move::new(Square::E8, Square::A8, Move::QUEENSIDE_CASTLE).is_castling());
    }

    #[test]
    fn castling_goes_to_the_rook_in_chess960() {
        let mv = Move::new(Square::F1, Square::G1, Move::KINGSIDE_CASTLE);
        assert_eq!(mv.castled(), [Square::G1, Square::F1]);
        assert_eq!(
            (mv.to_uci(true), mv.to_uci(false)),
            ("f1g1".into(), "f1g1".into())
        );
        let mv = Move::new(Square::G8, Square::B8, Move::QUEENSIDE_CASTLE);
        assert_eq!(mv.castled(), [Square::C8, Square::D8]);
        assert_eq!(
            (mv.to_uci(true), mv.to_uci(false)),
            ("g8b8".into(), "g8c8".into())
        );
        // Other moves are written alike.
        let mv = Move::new(Square::E2, Square::E4, Move::DOUBLE_PUSH);
        assert_eq!(
            (mv.to_uci(true), mv.to_uci(false)),
            ("e2e4".into(), "e2e4".into())
        );
    }

    #[test]
    fn every_promotion_flag_decodes() {
        for kind in [
            PieceKind::Knight,
            PieceKind::Bishop,
            PieceKind::Rook,
            PieceKind::Queen,
        ] {
            for capture in [false, true] {
                let mv = Move::new(Square::B7, Square::B8, Move::promotion_flag(kind, capture));
                assert_eq!(mv.promotion(), Some(kind));
                assert_eq!(mv.is_capture(), capture);
            }
        }
    }
}
