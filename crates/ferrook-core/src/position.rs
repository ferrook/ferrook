// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The position: where the pieces stand and what each side may still do.

use std::fmt;

use crate::attacks;
use crate::bitboard::Bitboard;
use crate::moves::Move;
use crate::piece::{Color, Piece, PieceKind};
use crate::square::Square;
use crate::zobrist;

/// Which castling moves each side may still make later in the game.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CastlingRights(u8);

impl CastlingRights {
    /// No castling rights.
    pub const NONE: CastlingRights = CastlingRights(0);
    /// White may castle kingside.
    pub const WHITE_KINGSIDE: CastlingRights = CastlingRights(1);
    /// White may castle queenside.
    pub const WHITE_QUEENSIDE: CastlingRights = CastlingRights(2);
    /// Black may castle kingside.
    pub const BLACK_KINGSIDE: CastlingRights = CastlingRights(4);
    /// Black may castle queenside.
    pub const BLACK_QUEENSIDE: CastlingRights = CastlingRights(8);
    /// All four rights.
    pub const ALL: CastlingRights = CastlingRights(15);

    /// The kingside right of `color`.
    pub const fn kingside(color: Color) -> CastlingRights {
        match color {
            Color::White => CastlingRights::WHITE_KINGSIDE,
            Color::Black => CastlingRights::BLACK_KINGSIDE,
        }
    }

    /// The queenside right of `color`.
    pub const fn queenside(color: Color) -> CastlingRights {
        match color {
            Color::White => CastlingRights::WHITE_QUEENSIDE,
            Color::Black => CastlingRights::BLACK_QUEENSIDE,
        }
    }

    /// Whether every right in `other` is also in `self`.
    pub const fn contains(self, other: CastlingRights) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether no right is left.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The rights in either set.
    pub const fn union(self, other: CastlingRights) -> CastlingRights {
        CastlingRights(self.0 | other.0)
    }

    /// The rights in `self` but not in `other`.
    pub const fn without(self, other: CastlingRights) -> CastlingRights {
        CastlingRights(self.0 & !other.0)
    }

    pub(crate) const fn bits(self) -> u8 {
        self.0
    }

    /// The rights lost when a piece leaves or lands on `square`: a king or
    /// rook leaving its starting square, or a rook captured on it.
    const fn lost_at(square: Square) -> CastlingRights {
        match square {
            Square::A1 => CastlingRights::WHITE_QUEENSIDE,
            Square::E1 => CastlingRights(3),
            Square::H1 => CastlingRights::WHITE_KINGSIDE,
            Square::A8 => CastlingRights::BLACK_QUEENSIDE,
            Square::E8 => CastlingRights(12),
            Square::H8 => CastlingRights::BLACK_KINGSIDE,
            _ => CastlingRights::NONE,
        }
    }
}

/// The rights as FEN writes them: some of `KQkq` in that order, or `-`.
impl fmt::Display for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("-");
        }
        for (right, letter) in [
            (CastlingRights::WHITE_KINGSIDE, 'K'),
            (CastlingRights::WHITE_QUEENSIDE, 'Q'),
            (CastlingRights::BLACK_KINGSIDE, 'k'),
            (CastlingRights::BLACK_QUEENSIDE, 'q'),
        ] {
            if self.contains(right) {
                write!(f, "{letter}")?;
            }
        }
        Ok(())
    }
}

impl fmt::Debug for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// A chess position: the pieces, the side to move, the castling rights, the
/// en passant square and the move counters.
///
/// It also keeps, up to date, its Zobrist key and the pieces giving check.
/// The en passant square is recorded only when a pawn of the side to move
/// attacks it, so that positions which differ only by an en passant capture
/// that cannot be made have the same key.
#[derive(Clone, PartialEq, Eq)]
pub struct Position {
    pub(crate) by_color: [Bitboard; 2],
    pub(crate) by_kind: [Bitboard; 6],
    pub(crate) board: [Option<Piece>; 64],
    pub(crate) side_to_move: Color,
    pub(crate) castling: CastlingRights,
    pub(crate) en_passant: Option<Square>,
    pub(crate) halfmove_clock: u16,
    pub(crate) fullmove_number: u16,
    pub(crate) key: u64,
    pub(crate) checkers: Bitboard,
}

impl Position {
    /// A board with no pieces, White to move: the starting point for
    /// parsing FEN.
    pub(crate) const fn empty() -> Position {
        Position {
            by_color: [Bitboard::EMPTY; 2],
            by_kind: [Bitboard::EMPTY; 6],
            board: [None; 64],
            side_to_move: Color::White,
            castling: CastlingRights::NONE,
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            key: 0,
            checkers: Bitboard::EMPTY,
        }
    }

    /// The standard starting position.
    pub fn startpos() -> Position {
        Position::from_fen(crate::fen::STARTPOS_FEN).expect("the starting position's FEN is valid")
    }

    /// The side to move.
    pub fn side_to_move(&self) -> Color {
        self.side_to_move
    }

    /// The castling rights.
    pub fn castling_rights(&self) -> CastlingRights {
        self.castling
    }

    /// The square a pawn of the side to move can capture en passant, if
    /// any. It is recorded only when such a pawn exists; the capture may
    /// still be illegal, for instance if that pawn is pinned.
    pub fn en_passant(&self) -> Option<Square> {
        self.en_passant
    }

    /// The number of half-moves since the last capture or pawn move.
    pub fn halfmove_clock(&self) -> u16 {
        self.halfmove_clock
    }

    /// The move number, starting at 1 and increased after each Black move.
    pub fn fullmove_number(&self) -> u16 {
        self.fullmove_number
    }

    /// The Zobrist key of the position.
    pub fn key(&self) -> u64 {
        self.key
    }

    /// The pieces giving check to the side to move.
    pub fn checkers(&self) -> Bitboard {
        self.checkers
    }

    /// Whether the side to move is in check.
    pub fn in_check(&self) -> bool {
        self.checkers.any()
    }

    /// The piece on `square`, if any.
    pub fn piece_at(&self, square: Square) -> Option<Piece> {
        self.board[square.index()]
    }

    /// All occupied squares.
    pub fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    /// The squares of `color`'s pieces.
    pub fn by_color(&self, color: Color) -> Bitboard {
        self.by_color[color.index()]
    }

    /// The squares of the pieces of `kind`, of either colour.
    pub fn by_kind(&self, kind: PieceKind) -> Bitboard {
        self.by_kind[kind.index()]
    }

    /// The squares of `color`'s pieces of `kind`.
    pub fn pieces(&self, color: Color, kind: PieceKind) -> Bitboard {
        self.by_color(color) & self.by_kind(kind)
    }

    /// The square of `color`'s king.
    pub fn king(&self, color: Color) -> Square {
        let king = self.pieces(color, PieceKind::King);
        debug_assert_eq!(king.count(), 1);
        Square::from_index(king.0.trailing_zeros())
    }

    /// The pieces of both colours that attack `square`, with `occupied` as
    /// the occupied squares (which may differ from the board's, to look
    /// through a piece that is about to move).
    pub fn attackers_to(&self, square: Square, occupied: Bitboard) -> Bitboard {
        let pawns = self.by_kind(PieceKind::Pawn);
        let queens = self.by_kind(PieceKind::Queen);
        // A white pawn attacks `square` from where a black pawn on `square`
        // would attack, and the other way round.
        (attacks::pawn_attacks(Color::Black, square) & pawns & self.by_color(Color::White))
            | (attacks::pawn_attacks(Color::White, square) & pawns & self.by_color(Color::Black))
            | (attacks::knight_attacks(square) & self.by_kind(PieceKind::Knight))
            | (attacks::king_attacks(square) & self.by_kind(PieceKind::King))
            | (attacks::bishop_attacks(square, occupied)
                & (self.by_kind(PieceKind::Bishop) | queens))
            | (attacks::rook_attacks(square, occupied) & (self.by_kind(PieceKind::Rook) | queens))
    }

    /// Whether a piece of `by` attacks `square`, with `occupied` as the
    /// occupied squares.
    pub fn is_attacked(&self, square: Square, by: Color, occupied: Bitboard) -> bool {
        (self.attackers_to(square, occupied) & self.by_color(by)).any()
    }

    /// Plays `mv`, which must be one of [`legal_moves`](Self::legal_moves).
    ///
    /// Anything else may leave the position inconsistent, or panic.
    pub fn play(&mut self, mv: Move) {
        let us = self.side_to_move;
        let them = !us;
        let from = mv.from();
        let to = mv.to();
        let flag = mv.flag();
        let moving = self.board[from.index()].expect("a move starts on an occupied square");
        debug_assert_eq!(moving.color(), us);

        if let Some(square) = self.en_passant.take() {
            self.key ^= zobrist::en_passant(square.file());
        }
        self.halfmove_clock = self.halfmove_clock.saturating_add(1);

        if mv.is_castling() {
            // The move goes from the king to the rook; both end up on the
            // g- and f-files, or on the c- and d-files.
            let (king_file, rook_file) = if flag == Move::KINGSIDE_CASTLE {
                (6, 5)
            } else {
                (2, 3)
            };
            let rank = u32::from(from.rank());
            self.move_piece(from, Square::from_index(rank * 8 + king_file));
            self.move_piece(to, Square::from_index(rank * 8 + rook_file));
        } else {
            if flag == Move::EN_PASSANT {
                // The captured pawn stands beside the capturing one.
                let rank = u32::from(from.rank());
                self.remove_piece(Square::from_index(rank * 8 + u32::from(to.file())));
            } else if mv.is_capture() {
                self.remove_piece(to);
            }
            match mv.promotion() {
                Some(kind) => {
                    self.remove_piece(from);
                    self.put_piece(Piece::new(us, kind), to);
                }
                None => self.move_piece(from, to),
            }
            if mv.is_capture() || moving.kind() == PieceKind::Pawn {
                self.halfmove_clock = 0;
            }
            if flag == Move::DOUBLE_PUSH {
                let passed = Square::from_index((from.index() + to.index()) as u32 / 2);
                if (attacks::pawn_attacks(us, passed) & self.pieces(them, PieceKind::Pawn)).any() {
                    self.en_passant = Some(passed);
                    self.key ^= zobrist::en_passant(passed.file());
                }
            }
        }

        let lost = CastlingRights::lost_at(from).union(CastlingRights::lost_at(to));
        let rights = self.castling.without(lost);
        if rights != self.castling {
            self.key ^= zobrist::castling(self.castling.bits()) ^ zobrist::castling(rights.bits());
            self.castling = rights;
        }

        if us == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.side_to_move = them;
        self.key ^= zobrist::black_to_move();
        self.checkers = self.attackers_to(self.king(them), self.occupied()) & self.by_color(us);
    }

    pub(crate) fn put_piece(&mut self, piece: Piece, square: Square) {
        debug_assert!(self.board[square.index()].is_none());
        let bit = square.bitboard();
        self.by_color[piece.color().index()] |= bit;
        self.by_kind[piece.kind().index()] |= bit;
        self.board[square.index()] = Some(piece);
        self.key ^= zobrist::piece(piece, square);
    }

    fn remove_piece(&mut self, square: Square) -> Piece {
        let piece = self.board[square.index()]
            .take()
            .expect("a piece to remove");
        let bit = square.bitboard();
        self.by_color[piece.color().index()] ^= bit;
        self.by_kind[piece.kind().index()] ^= bit;
        self.key ^= zobrist::piece(piece, square);
        piece
    }

    fn move_piece(&mut self, from: Square, to: Square) {
        let piece = self.remove_piece(from);
        self.put_piece(piece, to);
    }

    /// The Zobrist key computed from scratch.
    pub(crate) fn compute_key(&self) -> u64 {
        let mut key = zobrist::castling(self.castling.bits());
        for square in self.occupied() {
            if let Some(piece) = self.board[square.index()] {
                key ^= zobrist::piece(piece, square);
            }
        }
        if let Some(square) = self.en_passant {
            key ^= zobrist::en_passant(square.file());
        }
        if self.side_to_move == Color::Black {
            key ^= zobrist::black_to_move();
        }
        key
    }

    /// The pieces giving check, computed from scratch.
    pub(crate) fn compute_checkers(&self) -> Bitboard {
        let us = self.side_to_move;
        self.attackers_to(self.king(us), self.occupied()) & self.by_color(!us)
    }

    /// Checks that the position is consistent: that the bitboards and the
    /// board agree, that the castling rights and en passant square fit the
    /// pieces, that the side not to move is not in check, and that the key
    /// and checkers match their values computed from scratch. For tests and
    /// debugging; [`play`](Self::play) keeps all of this true.
    pub fn check_invariants(&self) -> Result<(), &'static str> {
        if (self.by_color[0] & self.by_color[1]).any() {
            return Err("a square holds pieces of both colours");
        }
        let mut seen = Bitboard::EMPTY;
        for kind in PieceKind::ALL {
            if (seen & self.by_kind(kind)).any() {
                return Err("a square holds two kinds of piece");
            }
            seen |= self.by_kind(kind);
        }
        if seen != self.occupied() {
            return Err("the colour and kind bitboards disagree");
        }
        for square in Square::all() {
            let from_bitboards = Color::ALL.into_iter().find_map(|color| {
                PieceKind::ALL
                    .into_iter()
                    .find(|&kind| self.pieces(color, kind).contains(square))
                    .map(|kind| Piece::new(color, kind))
            });
            if self.board[square.index()] != from_bitboards {
                return Err("the board and the bitboards disagree");
            }
        }
        for color in Color::ALL {
            if self.pieces(color, PieceKind::King).count() != 1 {
                return Err("a side does not have exactly one king");
            }
            let back = match color {
                Color::White => 0,
                Color::Black => 7,
            };
            let at = |file: u8| self.board[usize::from(back * 8 + file)];
            let king_home = at(4) == Some(Piece::new(color, PieceKind::King));
            let rook_home = |file: u8| at(file) == Some(Piece::new(color, PieceKind::Rook));
            let kingside = self.castling.contains(CastlingRights::kingside(color));
            let queenside = self.castling.contains(CastlingRights::queenside(color));
            if (kingside && !(king_home && rook_home(7)))
                || (queenside && !(king_home && rook_home(0)))
            {
                return Err("a castling right without its king and rook at home");
            }
        }
        if (self.by_kind(PieceKind::Pawn) & (Bitboard::rank(0) | Bitboard::rank(7))).any() {
            return Err("a pawn on the first or last rank");
        }
        let us = self.side_to_move;
        if self.is_attacked(self.king(!us), us, self.occupied()) {
            return Err("the side not to move is in check");
        }
        if let Some(square) = self.en_passant {
            let rank = match us {
                Color::White => 5,
                Color::Black => 2,
            };
            // Seen from the side to move, the pawn that just moved two
            // squares stands one rank below the en passant square, and the
            // square it started from is one rank above.
            let below = square
                .relative_to(us)
                .offset(0, -1)
                .map(|s| s.relative_to(us));
            let above = square
                .relative_to(us)
                .offset(0, 1)
                .map(|s| s.relative_to(us));
            if square.rank() != rank
                || self.piece_at(square).is_some()
                || above.and_then(|s| self.piece_at(s)).is_some()
                || below.and_then(|s| self.piece_at(s)) != Some(Piece::new(!us, PieceKind::Pawn))
                || (attacks::pawn_attacks(!us, square) & self.pieces(us, PieceKind::Pawn))
                    .is_empty()
            {
                return Err("an en passant square that no pawn can capture on");
            }
        }
        if self.key != self.compute_key() {
            return Err("the key differs from the key computed from scratch");
        }
        if self.checkers != self.compute_checkers() {
            return Err("the checkers differ from the checkers computed from scratch");
        }
        Ok(())
    }
}

impl fmt::Debug for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Position(\"{self}\")")
    }
}
