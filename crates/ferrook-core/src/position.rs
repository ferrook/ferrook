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

/// The rooks with which each side's king may still castle, now or later in
/// the game: White's on the first rank and Black's on the last.
///
/// In the standard game they come from the a- and the h-file. In Chess960
/// they can stand on any file, one at most on either side of the king; to
/// castle with the one on its right, seen from White, is to castle kingside.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CastlingRights(u16);

impl CastlingRights {
    /// No castling rights.
    pub const NONE: CastlingRights = CastlingRights(0);
    /// White may castle with the rook on h1: kingside in the standard game.
    pub const WHITE_KINGSIDE: CastlingRights = CastlingRights::with_rook(Square::H1);
    /// White may castle with the rook on a1: queenside in the standard game.
    pub const WHITE_QUEENSIDE: CastlingRights = CastlingRights::with_rook(Square::A1);
    /// Black may castle with the rook on h8: kingside in the standard game.
    pub const BLACK_KINGSIDE: CastlingRights = CastlingRights::with_rook(Square::H8);
    /// Black may castle with the rook on a8: queenside in the standard game.
    pub const BLACK_QUEENSIDE: CastlingRights = CastlingRights::with_rook(Square::A8);
    /// All four rights of the standard game.
    pub const ALL: CastlingRights = CastlingRights(
        CastlingRights::WHITE_KINGSIDE.0
            | CastlingRights::WHITE_QUEENSIDE.0
            | CastlingRights::BLACK_KINGSIDE.0
            | CastlingRights::BLACK_QUEENSIDE.0,
    );

    /// The right to castle with the rook on `square`: White's on the first
    /// rank and Black's on the last. No right for any other square.
    pub const fn with_rook(square: Square) -> CastlingRights {
        CastlingRights::with_rooks(square.bitboard())
    }

    /// The rights to castle with the rooks on `squares`: a bit for each file
    /// of the first rank, then of the last.
    const fn with_rooks(squares: Bitboard) -> CastlingRights {
        CastlingRights((squares.0 & 0xff) as u16 | (squares.0 >> 48) as u16 & 0xff00)
    }

    /// The rooks with which `color` may still castle.
    pub const fn rooks(self, color: Color) -> Bitboard {
        match color {
            Color::White => Bitboard((self.0 & 0xff) as u64),
            Color::Black => Bitboard(((self.0 >> 8) as u64) << 56),
        }
    }

    /// The rook with which `color`, its king on `king`, may still castle
    /// `kingside`, or else queenside.
    pub fn rook(self, color: Color, king: Square, kingside: bool) -> Option<Square> {
        let right_of_king = Bitboard(!0 << king.index());
        let rooks = self.rooks(color);
        let side = if kingside {
            rooks & right_of_king
        } else {
            rooks & !right_of_king
        };
        side.first()
    }

    /// The kingside right of `color` in the standard game.
    pub const fn kingside(color: Color) -> CastlingRights {
        match color {
            Color::White => CastlingRights::WHITE_KINGSIDE,
            Color::Black => CastlingRights::BLACK_KINGSIDE,
        }
    }

    /// The queenside right of `color` in the standard game.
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

    /// The bits of the rooks' files, White's in the low byte.
    pub(crate) const fn bits(self) -> u16 {
        self.0
    }

    /// The right with the rook of the highest file first, White's before
    /// Black's: kingside before queenside.
    fn in_order(self) -> impl Iterator<Item = (Color, u8)> {
        Color::ALL.into_iter().flat_map(move |color| {
            let files = (self.0 >> (8 * color.index())) as u8;
            (0..8)
                .rev()
                .filter(move |file| files >> file & 1 != 0)
                .map(move |file| (color, file))
        })
    }
}

/// The rights of the standard game as FEN writes them, some of `KQkq` in that
/// order, or `-` for none. Others, which only Chess960 has, are given by the
/// letters of their rooks' files (Shredder-FEN).
impl fmt::Display for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_empty() {
            return f.write_str("-");
        }
        for (color, file) in self.in_order() {
            let letter = match file {
                0 => 'q',
                7 => 'k',
                _ => char::from(b'a' + file),
            };
            write!(f, "{}", color.letter_case(letter))?;
        }
        Ok(())
    }
}

impl fmt::Debug for CastlingRights {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// The squares that one side's pieces attack, by the worth of the pieces: its
/// own pieces' squares included where another piece protects them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attacked {
    /// The squares its pawns attack.
    pub by_pawns: Bitboard,
    /// The squares its pawns, knights or bishops attack.
    pub by_minors: Bitboard,
    /// The squares its pawns, knights, bishops or rooks attack.
    pub by_rooks: Bitboard,
    /// The squares any of its pieces attacks.
    pub by_any: Bitboard,
}

/// A chess position: the pieces, the side to move, the castling rights, the
/// en passant square and the move counters.
///
/// It also keeps, up to date, its Zobrist key and the pieces giving check.
/// The en passant square is recorded only when an en passant capture is
/// legal. FIDE's Laws of Chess (article 9.2.3) count two positions as the
/// same when the same moves are possible in both, so a capture that cannot
/// be made must not make positions, or their keys, differ.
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

    /// The square where the side to move can legally capture en passant, if
    /// there is one.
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

    /// The squares that the pieces of `by` attack.
    pub fn attacked(&self, by: Color) -> Attacked {
        let occupied = self.occupied();
        let pawns = self.pieces(by, PieceKind::Pawn);
        let left = (pawns & !Bitboard::file(0)).0;
        let right = (pawns & !Bitboard::file(7)).0;
        let by_pawns = Bitboard(match by {
            Color::White => left << 7 | right << 9,
            Color::Black => left >> 9 | right >> 7,
        });
        let mut by_minors = by_pawns;
        for knight in self.pieces(by, PieceKind::Knight) {
            by_minors |= attacks::knight_attacks(knight);
        }
        for bishop in self.pieces(by, PieceKind::Bishop) {
            by_minors |= attacks::bishop_attacks(bishop, occupied);
        }
        let mut by_rooks = by_minors;
        for rook in self.pieces(by, PieceKind::Rook) {
            by_rooks |= attacks::rook_attacks(rook, occupied);
        }
        let mut by_any = by_rooks | attacks::king_attacks(self.king(by));
        for queen in self.pieces(by, PieceKind::Queen) {
            by_any |= attacks::bishop_attacks(queen, occupied);
            by_any |= attacks::rook_attacks(queen, occupied);
        }
        Attacked {
            by_pawns,
            by_minors,
            by_rooks,
            by_any,
        }
    }

    /// Whether `mv`, which must be one of [`legal_moves`](Self::legal_moves),
    /// gives check: what [`in_check`](Self::in_check) says once it is played,
    /// without playing it.
    pub fn gives_check(&self, mv: Move) -> bool {
        let from = mv.from();
        let to = mv.to();
        if mv.is_castling() || mv.is_en_passant() || mv.promotion().is_some() {
            // More than one piece changes, which is rare.
            let mut child = self.clone();
            child.play(mv);
            return child.in_check();
        }
        let us = self.side_to_move;
        let king = self.king(!us);
        let kind = self.board[from.index()].map_or(PieceKind::Pawn, |piece| piece.kind());
        // The piece itself, unless it slides.
        if kind == PieceKind::Pawn && attacks::pawn_attacks(us, to).contains(king)
            || kind == PieceKind::Knight && attacks::knight_attacks(to).contains(king)
        {
            return true;
        }
        // A sliding piece, the one that moved or one that its leaving uncovers.
        let occupied = (self.occupied() ^ from.bitboard()) | to.bitboard();
        let queens = self.by_kind(PieceKind::Queen);
        let sliders = |kinds: Bitboard| {
            let moved = if kinds.contains(from) {
                to.bitboard()
            } else {
                Bitboard::EMPTY
            };
            (kinds & self.by_color(us) & !from.bitboard()) | moved
        };
        let diagonal = sliders(self.by_kind(PieceKind::Bishop) | queens);
        let straight = sliders(self.by_kind(PieceKind::Rook) | queens);
        ((attacks::bishop_attacks(king, occupied) & diagonal)
            | (attacks::rook_attacks(king, occupied) & straight))
            .any()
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
        let mut passed = None;

        if mv.is_castling() {
            // The move goes from the king to the rook. In Chess960 either may
            // land where the other one stood, so both are lifted first.
            let [king_to, rook_to] = mv.castled();
            let king = self.remove_piece(from);
            let rook = self.remove_piece(to);
            self.put_piece(king, king_to);
            self.put_piece(rook, rook_to);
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
                passed = Some(Square::from_index((from.index() + to.index()) as u32 / 2));
            }
        }

        if !self.castling.is_empty() {
            // A rook that moves or is captured takes one right with it, a king
            // that moves all of its own.
            let mut rooks = from.bitboard() | to.bitboard();
            if moving.kind() == PieceKind::King {
                rooks |= self.castling.rooks(us);
            }
            let rights = self.castling.without(CastlingRights::with_rooks(rooks));
            if rights != self.castling {
                self.key ^= zobrist::castling(self.castling) ^ zobrist::castling(rights);
                self.castling = rights;
            }
        }

        if us == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.side_to_move = them;
        self.key ^= zobrist::black_to_move();
        self.checkers = self.attackers_to(self.king(them), self.occupied()) & self.by_color(us);

        // After a double push, the square passed over becomes the en passant
        // square if the opponent, now to move, can legally capture there. A
        // pawn must attack it first, which rules most double pushes out.
        if let Some(passed) = passed
            && (attacks::pawn_attacks(us, passed) & self.pieces(them, PieceKind::Pawn)).any()
            && self.en_passant_capturers(passed).any()
        {
            self.en_passant = Some(passed);
            self.key ^= zobrist::en_passant(passed.file());
        }
    }

    /// The key that the position will most likely have after `mv`, worked out
    /// without playing it: right for every move but castling, en passant and
    /// promotions, unless castling rights or an en passant square change. It
    /// serves to ask memory for what is stored under that key before the move
    /// is made.
    #[inline]
    pub fn likely_key_after(&self, mv: Move) -> u64 {
        let (from, to) = (mv.from(), mv.to());
        let moved = self.board[from.index()].map_or(0, |piece| {
            zobrist::piece(piece, from) ^ zobrist::piece(piece, to)
        });
        let captured = self.board[to.index()].map_or(0, |piece| zobrist::piece(piece, to));
        self.key ^ zobrist::black_to_move() ^ moved ^ captured
    }

    /// Passes the turn without moving a piece: a null move, which the
    /// search uses to test whether a position is so good that even moving
    /// twice in a row would not help the opponent (CPW, "Null Move
    /// Pruning"). It is not a move of chess, and the side to move must not
    /// be in check. The en passant square goes, and the move counters
    /// advance as for a quiet move.
    pub fn play_null(&mut self) {
        debug_assert!(!self.in_check(), "a null move while in check");
        if let Some(square) = self.en_passant.take() {
            self.key ^= zobrist::en_passant(square.file());
        }
        self.halfmove_clock = self.halfmove_clock.saturating_add(1);
        if self.side_to_move == Color::Black {
            self.fullmove_number = self.fullmove_number.saturating_add(1);
        }
        self.side_to_move = !self.side_to_move;
        self.key ^= zobrist::black_to_move();
        // Nothing moved, and the side not to move is never in check.
        self.checkers = Bitboard::EMPTY;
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
        let mut key = zobrist::castling(self.castling);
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

    /// Whether `color`'s pieces, among them one king, stand as its castling
    /// rights say: the king and the rooks on the back rank, no two of these
    /// on the same side of the king.
    pub(crate) fn castling_fits(&self, color: Color) -> bool {
        let rooks = self.castling.rooks(color);
        let king = self.king(color);
        let of_king = |kingside| self.castling.rook(color, king, kingside);
        rooks.is_empty()
            || king.relative_to(color).rank() == 0
                && (rooks & !self.pieces(color, PieceKind::Rook)).is_empty()
                && of_king(true).into_iter().chain(of_king(false)).count() as u32 == rooks.count()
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
            if !self.castling_fits(color) {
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
            {
                return Err("an en passant square where no pawn just moved two squares");
            }
            if self.en_passant_capturers(square).is_empty() {
                return Err("an en passant square without a legal capture");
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

#[cfg(test)]
mod tests {
    use super::*;

    fn after(fen: &str, uci: &str) -> Position {
        let mut position = Position::from_fen(fen).unwrap();
        position.play(position.parse_move(uci).unwrap());
        assert_eq!(position.check_invariants(), Ok(()));
        position
    }

    #[test]
    fn a_double_push_records_en_passant_only_when_the_capture_is_legal() {
        // The pawn on e5 can take d5 en passant.
        let open = after("3k4/3p4/8/K3P3/8/8/8/8 b - - 0 1", "d7d5");
        assert_eq!(open.en_passant(), Some(Square::D6));
        // With a rook on h5 that capture would expose the king on a5, so the
        // square is not recorded, and the position, key included, equals one
        // where it never was.
        let pinned = after("3k4/3p4/8/K3P2r/8/8/8/8 b - - 0 1", "d7d5");
        assert_eq!(pinned.en_passant(), None);
        assert_eq!(
            pinned,
            Position::from_fen("3k4/8/8/K2pP2r/8/8/8/8 w - - 0 2").unwrap()
        );
        // No pawn beside d5: nothing to record.
        assert_eq!(
            after("3k4/3p4/8/K7/8/8/8/8 b - - 0 1", "d7d5").en_passant(),
            None
        );
    }

    #[test]
    fn a_null_move_passes_the_turn() {
        // After 1. e4 d5 2. e5 f5, White could take on f6 en passant.
        let fen = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3";
        let mut position = Position::from_fen(fen).unwrap();
        assert_eq!(position.en_passant(), Some(Square::F6));
        position.play_null();
        assert_eq!(position.check_invariants(), Ok(()));
        assert_eq!(
            position,
            Position::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR b KQkq - 1 3")
                .unwrap()
        );
        position.play_null();
        assert_eq!(position.check_invariants(), Ok(()));
        assert_eq!(
            position,
            Position::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq - 2 4")
                .unwrap()
        );
    }
}
