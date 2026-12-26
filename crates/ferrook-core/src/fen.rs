// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Forsyth–Edwards Notation, as section 16.1 of the PGN standard (Steven J.
//! Edwards, 1994) defines it; see also CPW, "Forsyth-Edwards Notation".
//!
//! Two departures from the standard, both to accept what other programs
//! write and to keep one form per position:
//! - The half-move clock and the move number may be left out; they default
//!   to 0 and 1, as in EPD.
//! - The standard records the en passant square after every double pawn
//!   push. Ferrook keeps it only when an en passant capture is legal, as
//!   FIDE's rule on repeated positions implies (see [`Position`]), and
//!   writes it back the same way.
//!
//! For Chess960, [`Position::from_chess960_fen`] reads the castling field as
//! X-FEN and Shredder-FEN write it (CPW, "Forsyth-Edwards Notation"): `K` and
//! `Q` stand for the outermost rook on their side of the king, the letter of
//! a file for the rook there. Positions are written in X-FEN, which is FEN for
//! those of the standard game.

use std::error::Error;
use std::fmt;

use crate::bitboard::Bitboard;
use crate::piece::{Color, Piece, PieceKind};
use crate::position::{CastlingRights, Position};
use crate::square::Square;

/// The FEN of the standard starting position.
pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Why a FEN string was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FenError {
    /// Fewer than four fields: placement, side to move, castling and en
    /// passant are required.
    MissingFields,
    /// More than six fields.
    TooManyFields,
    /// The piece placement is malformed, for the reason given.
    Placement(&'static str),
    /// The side to move is neither `w` nor `b`.
    SideToMove,
    /// The castling field is neither `-` nor a set of `KQkq`; in Chess960
    /// the letters of files may be among them.
    Castling,
    /// The en passant field is neither `-` nor a square where a pawn could
    /// have just passed.
    EnPassant,
    /// The half-move clock is not a number from 0 to 65535.
    HalfmoveClock,
    /// The move number is not a number from 1 to 65535.
    FullmoveNumber,
    /// The fields are well formed but describe an impossible position, for
    /// the reason given.
    IllegalPosition(&'static str),
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FenError::MissingFields => f.write_str("a FEN needs at least four fields"),
            FenError::TooManyFields => f.write_str("a FEN has at most six fields"),
            FenError::Placement(why) => write!(f, "bad piece placement: {why}"),
            FenError::SideToMove => f.write_str("the side to move must be w or b"),
            FenError::Castling => {
                f.write_str("the castling field must be -, or KQkq or (in Chess960) rooks' files")
            }
            FenError::EnPassant => f.write_str("bad en passant square"),
            FenError::HalfmoveClock => f.write_str("bad half-move clock"),
            FenError::FullmoveNumber => f.write_str("bad move number"),
            FenError::IllegalPosition(why) => write!(f, "illegal position: {why}"),
        }
    }
}

impl Error for FenError {}

impl Position {
    /// Parses a position of the standard game in FEN.
    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        Position::parse(fen, false)
    }

    /// Parses a position of Chess960, in X-FEN or Shredder-FEN: the king and
    /// the rooks that may castle can stand on any file of the back rank.
    pub fn from_chess960_fen(fen: &str) -> Result<Position, FenError> {
        Position::parse(fen, true)
    }

    fn parse(fen: &str, chess960: bool) -> Result<Position, FenError> {
        let fields: Vec<&str> = fen.split_ascii_whitespace().collect();
        if fields.len() < 4 {
            return Err(FenError::MissingFields);
        }
        if fields.len() > 6 {
            return Err(FenError::TooManyFields);
        }
        let mut position = Position::empty();
        parse_placement(&mut position, fields[0])?;
        position.side_to_move = match fields[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(FenError::SideToMove),
        };
        position.castling = parse_castling(&position, fields[2], chess960)?;
        let en_passant = match fields[3] {
            "-" => None,
            text => Some(Square::parse(text).ok_or(FenError::EnPassant)?),
        };
        if let Some(text) = fields.get(4) {
            position.halfmove_clock = text.parse().map_err(|_| FenError::HalfmoveClock)?;
        }
        if let Some(text) = fields.get(5) {
            position.fullmove_number = text
                .parse()
                .ok()
                .filter(|&number| number >= 1)
                .ok_or(FenError::FullmoveNumber)?;
        }
        position.validate(en_passant, chess960)?;
        position.key = position.compute_key();
        position.checkers = position.compute_checkers();
        Ok(position)
    }

    /// The position in FEN.
    pub fn to_fen(&self) -> String {
        self.to_string()
    }

    /// Checks the parsed pieces and rights, and records the en passant
    /// square if the side to move can legally capture there.
    fn validate(&mut self, en_passant: Option<Square>, chess960: bool) -> Result<(), FenError> {
        for color in Color::ALL {
            if self.pieces(color, PieceKind::King).count() != 1 {
                return Err(FenError::IllegalPosition(
                    "each side needs exactly one king",
                ));
            }
        }
        // No game has more, and the rest of Ferrook counts on it: a move list,
        // for one, holds 256 moves (a search for the most that 16 pieces can
        // have found 241).
        for color in Color::ALL {
            if self.by_color(color).count() > 16 {
                return Err(FenError::IllegalPosition("a side has more than 16 pieces"));
            }
            if self.pieces(color, PieceKind::Pawn).count() > 8 {
                return Err(FenError::IllegalPosition("a side has more than 8 pawns"));
            }
        }
        if (self.by_kind(PieceKind::Pawn) & (Bitboard::rank(0) | Bitboard::rank(7))).any() {
            return Err(FenError::IllegalPosition(
                "a pawn stands on the first or last rank",
            ));
        }
        for color in Color::ALL {
            let may_castle = self.castling.rooks(color).any();
            let king_home = chess960 || self.king(color).file() == 4;
            if may_castle && !(king_home && self.castling_fits(color)) {
                return Err(NOT_AT_HOME);
            }
        }
        let us = self.side_to_move;
        if self.is_attacked(self.king(!us), us, self.occupied()) {
            return Err(FenError::IllegalPosition(
                "the side not to move is in check",
            ));
        }
        if let Some(square) = en_passant {
            // From the side to move's point of view, the square must be on
            // the sixth rank, with the pawn that just moved two squares
            // below it and the square that pawn started from above it.
            let relative = square.relative_to(us);
            let pawn = relative.offset(0, -1).map(|s| s.relative_to(us));
            let start = relative.offset(0, 1).map(|s| s.relative_to(us));
            if relative.rank() != 5
                || self.piece_at(square).is_some()
                || start.and_then(|s| self.piece_at(s)).is_some()
                || pawn.and_then(|s| self.piece_at(s)) != Some(Piece::new(!us, PieceKind::Pawn))
            {
                return Err(FenError::EnPassant);
            }
            if self.en_passant_capturers(square).any() {
                self.en_passant = Some(square);
            }
        }
        Ok(())
    }
}

const NOT_AT_HOME: FenError = FenError::IllegalPosition(
    "a castling right without the king and rook on their starting squares",
);

fn parse_placement(position: &mut Position, text: &str) -> Result<(), FenError> {
    let rows: Vec<&str> = text.split('/').collect();
    if rows.len() != 8 {
        return Err(FenError::Placement("there must be 8 ranks"));
    }
    for (row, rank) in rows.iter().zip((0..8u8).rev()) {
        let mut file = 0u8;
        for letter in row.chars() {
            if let Some(empty) = letter.to_digit(10) {
                if !(1..=8).contains(&empty) {
                    return Err(FenError::Placement("a run of empty squares must be 1 to 8"));
                }
                file += empty as u8;
            } else {
                let piece = Piece::from_fen_letter(letter)
                    .ok_or(FenError::Placement("unknown piece letter"))?;
                if file >= 8 {
                    return Err(FenError::Placement("a rank has more than 8 squares"));
                }
                position.put_piece(piece, Square::from_index(u32::from(rank * 8 + file)));
                file += 1;
            }
            if file > 8 {
                return Err(FenError::Placement("a rank has more than 8 squares"));
            }
        }
        if file != 8 {
            return Err(FenError::Placement("a rank has fewer than 8 squares"));
        }
    }
    Ok(())
}

/// The castling field `text` for the pieces of `position`, whose rooks tell in
/// Chess960 what `K` and `Q` mean.
fn parse_castling(
    position: &Position,
    text: &str,
    chess960: bool,
) -> Result<CastlingRights, FenError> {
    if text == "-" {
        return Ok(CastlingRights::NONE);
    }
    let mut rights = CastlingRights::NONE;
    for letter in text.chars() {
        let color = if letter.is_ascii_uppercase() {
            Color::White
        } else {
            Color::Black
        };
        let right = match letter.to_ascii_lowercase() {
            'k' if !chess960 => CastlingRights::kingside(color),
            'q' if !chess960 => CastlingRights::queenside(color),
            side @ ('k' | 'q') => {
                let [kingside, queenside] = position.outermost_rooks(color);
                let rook = if side == 'k' { kingside } else { queenside };
                CastlingRights::with_rook(rook.ok_or(NOT_AT_HOME)?)
            }
            file @ 'a'..='h' if chess960 => {
                let square = Square::from_index(u32::from(file) - u32::from('a'));
                CastlingRights::with_rook(square.relative_to(color))
            }
            _ => return Err(FenError::Castling),
        };
        if rights.contains(right) {
            return Err(FenError::Castling);
        }
        rights = rights.union(right);
    }
    Ok(rights)
}

impl Position {
    /// `color`'s rooks on its back rank that are the outermost to the right
    /// of its king, seen from White, and to its left.
    fn outermost_rooks(&self, color: Color) -> [Option<Square>; 2] {
        let Some(king) = self.pieces(color, PieceKind::King).first() else {
            return [None; 2];
        };
        let back = Bitboard::rank(Square::A1.relative_to(color).rank());
        let rooks = self.pieces(color, PieceKind::Rook) & back;
        [
            rooks.into_iter().last().filter(|&rook| rook > king),
            rooks.first().filter(|&rook| rook < king),
        ]
    }

    /// The castling field, in X-FEN.
    fn write_castling(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.castling.is_empty() {
            return f.write_str("-");
        }
        for color in Color::ALL {
            let outermost = self.outermost_rooks(color);
            for (side, kingside) in [('k', true), ('q', false)] {
                if let Some(rook) = self.castling.rook(color, self.king(color), kingside) {
                    let letter = if outermost.contains(&Some(rook)) {
                        side
                    } else {
                        char::from(b'a' + rook.file())
                    };
                    write!(f, "{}", color.letter_case(letter))?;
                }
            }
        }
        Ok(())
    }
}

/// The position in FEN, or in X-FEN if only Chess960 has it.
impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.board[rank * 8 + file] {
                    None => empty += 1,
                    Some(piece) => {
                        if empty > 0 {
                            write!(f, "{empty}")?;
                            empty = 0;
                        }
                        write!(f, "{}", piece.fen_letter())?;
                    }
                }
            }
            if empty > 0 {
                write!(f, "{empty}")?;
            }
            if rank > 0 {
                f.write_str("/")?;
            }
        }
        let side = match self.side_to_move {
            Color::White => 'w',
            Color::Black => 'b',
        };
        write!(f, " {side} ")?;
        self.write_castling(f)?;
        f.write_str(" ")?;
        match self.en_passant {
            Some(square) => write!(f, "{square}")?,
            None => f.write_str("-")?,
        }
        write!(f, " {} {}", self.halfmove_clock, self.fullmove_number)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIWIPETE: &str = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

    #[test]
    fn round_trips() {
        for fen in [
            STARTPOS_FEN,
            KIWIPETE,
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ] {
            let position = Position::from_fen(fen).unwrap();
            assert_eq!(position.to_fen(), fen);
            assert_eq!(position.check_invariants(), Ok(()));
        }
    }

    #[test]
    fn counters_default_when_absent() {
        let position =
            Position::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq -")
                .unwrap();
        assert_eq!(position.to_fen(), KIWIPETE);
    }

    #[test]
    fn keeps_en_passant_only_when_a_capture_is_legal() {
        // The pawn on e5 attacks d6, but taking en passant would leave the
        // white king on a5 facing the rook on h5.
        let position = Position::from_fen("8/8/8/K2pP2r/8/8/8/7k w - d6 0 1").unwrap();
        assert_eq!(position.en_passant(), None);
        // After 1. e4 no black pawn attacks e3.
        let position =
            Position::from_fen("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
                .unwrap();
        assert_eq!(position.en_passant(), None);
        assert!(position.to_fen().contains(" b KQkq - "));
        // With a black pawn on d4 the square is kept.
        let position =
            Position::from_fen("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
                .unwrap();
        assert_eq!(position.en_passant(), Some(Square::E3));
    }

    #[test]
    fn rejects_malformed_fields() {
        let cases = [
            ("", FenError::MissingFields),
            ("8/8/8/8/8/8/8/8 w -", FenError::MissingFields),
            (
                "4k3/8/8/8/8/8/8/4K3 w - - 0 1 extra",
                FenError::TooManyFields,
            ),
            (
                "4k3/8/8/8/8/8/8 w - - 0 1",
                FenError::Placement("there must be 8 ranks"),
            ),
            (
                "4k3/8/8/8/8/8/8/4K4 w - - 0 1",
                FenError::Placement("a rank has more than 8 squares"),
            ),
            (
                "4k3/8/8/8/8/8/8/4K2 w - - 0 1",
                FenError::Placement("a rank has fewer than 8 squares"),
            ),
            (
                "4k3/8/8/8/8/8/8/4X3 w - - 0 1",
                FenError::Placement("unknown piece letter"),
            ),
            (
                "4k3/8/8/8/8/8/8/09 w - - 0 1",
                FenError::Placement("a run of empty squares must be 1 to 8"),
            ),
            ("4k3/8/8/8/8/8/8/4K3 x - - 0 1", FenError::SideToMove),
            ("4k3/8/8/8/8/8/8/4K3 w X - 0 1", FenError::Castling),
            ("r3k3/8/8/8/8/8/8/4K3 w qq - 0 1", FenError::Castling),
            ("4k3/8/8/8/8/8/8/4K3 w - e9 0 1", FenError::EnPassant),
            ("4k3/8/8/8/8/8/8/4K3 w - e6 0 1", FenError::EnPassant),
            ("4k3/8/8/8/8/8/8/4K3 w - - x 1", FenError::HalfmoveClock),
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 0", FenError::FullmoveNumber),
        ];
        for (fen, error) in cases {
            assert_eq!(Position::from_fen(fen), Err(error), "{fen:?}");
        }
    }

    #[test]
    fn reads_and_writes_chess960() {
        // Each castling field, and how it is written: K and Q for the
        // outermost rook on their side of the king, else the rook's file.
        for (placement, fields) in [
            (
                "1rk2r2/8/8/8/8/8/8/1RK2R2",
                [["FBfb", "KQkq"], ["KQkq", "KQkq"], ["Bf", "Qk"]],
            ),
            (
                "1rkr1r2/8/8/8/8/8/8/1RKR1R2",
                [["DBdb", "DQdq"], ["KQkq", "KQkq"], ["Kd", "Kd"]],
            ),
            (
                "rr1k3r/8/8/8/8/8/8/RR1K3R",
                [["HBhb", "KBkb"], ["KAq", "KQq"], ["-", "-"]],
            ),
        ] {
            for [field, written] in fields {
                let fen = |field| format!("{placement} w {field} - 0 1");
                let position = Position::from_chess960_fen(&fen(field)).unwrap();
                assert_eq!(position.to_fen(), fen(written));
                assert_eq!(position.check_invariants(), Ok(()));
                assert_eq!(
                    Position::from_chess960_fen(&fen(written)).as_ref(),
                    Ok(&position)
                );
            }
        }
        // The standard game reads the same in both notations, and its own
        // reader takes nothing else.
        for fen in [STARTPOS_FEN, KIWIPETE] {
            let position = Position::from_fen(fen).unwrap();
            assert_eq!(Position::from_chess960_fen(fen).as_ref(), Ok(&position));
            let files = fen.replace("KQkq", "HAha");
            assert_eq!(Position::from_chess960_fen(&files).as_ref(), Ok(&position));
            assert_eq!(Position::from_fen(&files), Err(FenError::Castling));
        }
        let elsewhere = "1rk2r2/8/8/8/8/8/8/1RK2R2 w KQkq - 0 1";
        assert_eq!(Position::from_fen(elsewhere), Err(NOT_AT_HOME));
        for (fen, error) in [
            // No rook on that side or file, the king off its back rank, two
            // rooks on one side, the same rook twice, no such file.
            ("4k3/8/8/8/8/8/8/R3K3 w K - 0 1", NOT_AT_HOME),
            ("4k3/8/8/8/8/8/8/R3K3 w B - 0 1", NOT_AT_HOME),
            ("4k3/8/8/8/8/8/4K3/R7 w A - 0 1", NOT_AT_HOME),
            ("4k3/8/8/8/8/8/8/RR2K3 w AB - 0 1", NOT_AT_HOME),
            ("4k3/8/8/8/8/8/8/R3K3 w AQ - 0 1", FenError::Castling),
            ("4k3/8/8/8/8/8/8/R3K3 w I - 0 1", FenError::Castling),
        ] {
            assert_eq!(Position::from_chess960_fen(fen), Err(error), "{fen}");
        }
    }

    #[test]
    fn rejects_impossible_positions() {
        for fen in [
            "8/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/3KK3 w - - 0 1",
            "4k3/8/8/8/8/8/8/P3K3 w - - 0 1",
            "4k2P/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w K - 0 1",
            "4k3/8/8/8/8/8/8/R3K3 w K - 0 1",
            "r3k3/8/8/8/8/8/8/4K3 w k - 0 1",
            "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",
            "3k4/8/8/8/8/8/8/3QK3 w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/N7/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "QQQQQQQK/Q6Q/Q6Q/Q6Q/Q6Q/2Q4Q/pp5Q/kBNQQQQQ w - - 0 1",
            "4k3/8/8/8/8/8/PPPPPPPP/P3K3 w - - 0 1",
            "4k3/pppppppp/p7/8/8/8/8/4K3 w - - 0 1",
        ] {
            assert!(
                matches!(Position::from_fen(fen), Err(FenError::IllegalPosition(_))),
                "{fen}"
            );
        }
    }
}
