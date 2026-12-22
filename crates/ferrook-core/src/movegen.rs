// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Legal move generation.
//!
//! Moves are generated legal from the start, instead of generating
//! pseudo-legal moves and testing each, following the Chess Programming Wiki
//! pages "Move Generation" and "Checks and Pinned Pieces (Bitboards)":
//! - The king steps only to squares the opponent does not attack, judged
//!   with the king lifted off the board, so that a checking slider also
//!   covers the squares behind the king.
//! - In double check, only the king moves.
//! - In single check, any other move must capture the checker or block
//!   between it and the king.
//! - A pinned piece moves only along the line through its king and itself.
//! - En passant is made on a copy of the occupancy and kept only if the king
//!   is then not attacked, since the capture empties two squares of a rank.
//! - Castling needs the king not to be in check and not to pass through or
//!   land on an attacked square.

use crate::attacks;
use crate::bitboard::Bitboard;
use crate::moves::{Move, MoveList};
use crate::piece::{Color, PieceKind};
use crate::position::{CastlingRights, Position};
use crate::square::Square;

impl Position {
    /// All legal moves, in no particular order.
    #[inline]
    pub fn legal_moves(&self) -> MoveList {
        let mut moves = MoveList::new();
        self.generate::<false>(&mut moves);
        moves
    }

    /// The legal moves that capture (en passant included) and the pushes
    /// that promote to a queen: the moves of [`Position::legal_moves`] for
    /// which `is_capture()` holds or `promotion()` is a queen, in the same
    /// order, generated without the others.
    #[inline]
    pub fn legal_captures(&self) -> MoveList {
        let mut moves = MoveList::new();
        self.generate::<true>(&mut moves);
        moves
    }

    /// Whether the side to move has a legal move, as `!legal_moves().is_empty()`
    /// says, found without generating them all: it stops at the first.
    pub fn has_legal_move(&self) -> bool {
        let us = self.side_to_move();
        let them = !us;
        let own = self.by_color(us);
        let enemy = self.by_color(them);
        let occupied = own | enemy;
        let king = self.king(us);
        let king_lifted = occupied.without(king);
        if (attacks::king_attacks(king) & !own)
            .into_iter()
            .any(|to| !self.is_attacked(to, them, king_lifted))
        {
            return true;
        }
        let checkers = self.checkers();
        if checkers.more_than_one() {
            return false;
        }
        let targets = !own
            & match checkers.first() {
                Some(checker) => attacks::between(king, checker).with(checker),
                None => Bitboard::FULL,
            };
        let pinned = self.pinned(us, king, occupied);
        let pin_line = |from: Square| {
            if pinned.contains(from) {
                attacks::line(king, from)
            } else {
                Bitboard::FULL
            }
        };
        let queens = self.pieces(us, PieceKind::Queen);
        let moves = |pieces: Bitboard, reach: &dyn Fn(Square) -> Bitboard| {
            pieces
                .into_iter()
                .any(|from| (reach(from) & targets & pin_line(from)).any())
        };
        if moves(
            self.pieces(us, PieceKind::Knight) & !pinned,
            &attacks::knight_attacks,
        ) || moves(self.pieces(us, PieceKind::Bishop) | queens, &|from| {
            attacks::bishop_attacks(from, occupied)
        }) || moves(self.pieces(us, PieceKind::Rook) | queens, &|from| {
            attacks::rook_attacks(from, occupied)
        }) {
            return true;
        }
        for from in self.pieces(us, PieceKind::Pawn) {
            let allowed = targets & pin_line(from);
            let one = step_forward(from, us);
            if !occupied.contains(one) {
                if allowed.contains(one) {
                    return true;
                }
                if from.relative_to(us).rank() == 1 {
                    let two = step_forward(one, us);
                    if !occupied.contains(two) && allowed.contains(two) {
                        return true;
                    }
                }
            }
            if (attacks::pawn_attacks(us, from) & enemy & allowed).any() {
                return true;
            }
        }
        if self
            .en_passant()
            .is_some_and(|target| self.en_passant_capturers(target).any())
        {
            return true;
        }
        let mut castling = MoveList::new();
        if checkers.is_empty() {
            self.castling_moves(&mut castling, occupied);
        }
        !castling.is_empty()
    }

    /// The legal moves, or with `CAPTURES` only those of
    /// [`Position::legal_captures`], in one order: the king's, then the
    /// knights', bishops' and queens' diagonal, rooks' and queens' straight,
    /// the pawns', en passant, castling.
    fn generate<const CAPTURES: bool>(&self, moves: &mut MoveList) {
        let us = self.side_to_move();
        let them = !us;
        let own = self.by_color(us);
        let enemy = self.by_color(them);
        let occupied = own | enemy;
        let king = self.king(us);
        // Where captures may land: only on enemy pieces when they alone
        // are wanted.
        let landing = if CAPTURES { enemy } else { !own };

        let king_lifted = occupied.without(king);
        for to in attacks::king_attacks(king) & landing {
            if !self.is_attacked(to, them, king_lifted) {
                moves.push(Move::new(king, to, capture_flag(enemy, to)));
            }
        }

        let checkers = self.checkers();
        if checkers.more_than_one() {
            return;
        }
        // Where any other piece may go: anywhere but onto its own pieces,
        // and when in check only onto the checker or between it and the king.
        let targets = !own
            & match checkers.first() {
                Some(checker) => attacks::between(king, checker).with(checker),
                None => Bitboard::FULL,
            };
        let pinned = self.pinned(us, king, occupied);
        let pin_line = |from: Square| {
            if pinned.contains(from) {
                attacks::line(king, from)
            } else {
                Bitboard::FULL
            }
        };

        for from in self.pieces(us, PieceKind::Knight) & !pinned {
            push_moves(
                moves,
                from,
                attacks::knight_attacks(from) & targets & landing,
                enemy,
            );
        }
        let queens = self.pieces(us, PieceKind::Queen);
        for from in self.pieces(us, PieceKind::Bishop) | queens {
            let reach =
                attacks::bishop_attacks(from, occupied) & targets & landing & pin_line(from);
            push_moves(moves, from, reach, enemy);
        }
        for from in self.pieces(us, PieceKind::Rook) | queens {
            let reach = attacks::rook_attacks(from, occupied) & targets & landing & pin_line(from);
            push_moves(moves, from, reach, enemy);
        }
        // A pawn's push lands on an empty square, so pawns take the targets
        // without `landing`; with CAPTURES only a push to a queen stays.
        for from in self.pieces(us, PieceKind::Pawn) {
            self.pawn_moves::<CAPTURES>(moves, from, targets & pin_line(from), occupied);
        }
        self.en_passant_moves(moves);
        if !CAPTURES && checkers.is_empty() {
            self.castling_moves(moves, occupied);
        }
    }

    /// The legal move written `text` in UCI notation, with castling written
    /// as the king's two-square move, if there is one.
    pub fn parse_move(&self, text: &str) -> Option<Move> {
        self.legal_moves()
            .iter()
            .copied()
            .find(|mv| mv.to_string() == text)
    }

    /// Our pieces that stand alone between our king and an enemy slider on
    /// the same line, and so may only move along that line.
    fn pinned(&self, us: Color, king: Square, occupied: Bitboard) -> Bitboard {
        let them = !us;
        let enemy = self.by_color(them);
        let queens = self.pieces(them, PieceKind::Queen);
        // Enemy sliders that would attack the king if only enemy pieces
        // stood on the board: between such a slider and the king there are
        // only our pieces.
        let snipers = (attacks::rook_attacks(king, enemy)
            & (self.pieces(them, PieceKind::Rook) | queens))
            | (attacks::bishop_attacks(king, enemy)
                & (self.pieces(them, PieceKind::Bishop) | queens));
        let mut pinned = Bitboard::EMPTY;
        for sniper in snipers {
            let between = attacks::between(king, sniper) & occupied;
            if between.any() && !between.more_than_one() {
                pinned |= between;
            }
        }
        pinned
    }

    /// The pushes and captures of the pawn on `from`, which may only land in
    /// `allowed`; with `CAPTURES`, its captures and a push to a queen only.
    fn pawn_moves<const CAPTURES: bool>(
        &self,
        moves: &mut MoveList,
        from: Square,
        allowed: Bitboard,
        occupied: Bitboard,
    ) {
        let us = self.side_to_move();
        let one = step_forward(from, us);
        if !occupied.contains(one) {
            if allowed.contains(one) {
                if !CAPTURES {
                    push_pawn_move(moves, from, one, false);
                } else if one.rank() == 0 || one.rank() == 7 {
                    let flag = Move::promotion_flag(PieceKind::Queen, false);
                    moves.push(Move::new(from, one, flag));
                }
            }
            if !CAPTURES && from.relative_to(us).rank() == 1 {
                let two = step_forward(one, us);
                if !occupied.contains(two) && allowed.contains(two) {
                    moves.push(Move::new(from, two, Move::DOUBLE_PUSH));
                }
            }
        }
        for to in attacks::pawn_attacks(us, from) & self.by_color(!us) & allowed {
            push_pawn_move(moves, from, to, true);
        }
    }

    fn en_passant_moves(&self, moves: &mut MoveList) {
        if let Some(target) = self.en_passant() {
            for from in self.en_passant_capturers(target) {
                moves.push(Move::new(from, target, Move::EN_PASSANT));
            }
        }
    }

    /// The pawns of the side to move that can legally capture en passant on
    /// `target`, the square just passed by an enemy pawn's double push. The
    /// capture is played on the occupancy and kept only if the king is then
    /// not attacked: it empties two squares of one rank, which can expose
    /// the king along that rank, and it may also remove a checking pawn.
    ///
    /// Move generation, [`Position::play`] and FEN parsing all use this one
    /// test, so the en passant square, and with it the key, is recorded the
    /// same way however a position was reached.
    pub(crate) fn en_passant_capturers(&self, target: Square) -> Bitboard {
        let us = self.side_to_move();
        let them = !us;
        let king = self.king(us);
        let captured = step_forward(target, them);
        let occupied = self.occupied();
        let enemy_after = self.by_color(them).without(captured);
        let mut capturers = Bitboard::EMPTY;
        for from in attacks::pawn_attacks(them, target) & self.pieces(us, PieceKind::Pawn) {
            let occupied_after = occupied.without(from).without(captured).with(target);
            if (self.attackers_to(king, occupied_after) & enemy_after).is_empty() {
                capturers = capturers.with(from);
            }
        }
        capturers
    }

    fn castling_moves(&self, moves: &mut MoveList, occupied: Bitboard) {
        let us = self.side_to_move();
        let them = !us;
        let rank: u32 = match us {
            Color::White => 0,
            Color::Black => 7,
        };
        let square = |file: u32| Square::from_index(rank * 8 + file);
        let empty = |files: &[u32]| files.iter().all(|&file| !occupied.contains(square(file)));
        let safe = |files: &[u32]| {
            files
                .iter()
                .all(|&file| !self.is_attacked(square(file), them, occupied))
        };
        let rights = self.castling_rights();
        if rights.contains(CastlingRights::kingside(us)) && empty(&[5, 6]) && safe(&[5, 6]) {
            moves.push(Move::new(square(4), square(7), Move::KINGSIDE_CASTLE));
        }
        if rights.contains(CastlingRights::queenside(us)) && empty(&[1, 2, 3]) && safe(&[3, 2]) {
            moves.push(Move::new(square(4), square(0), Move::QUEENSIDE_CASTLE));
        }
    }
}

fn capture_flag(enemy: Bitboard, to: Square) -> u16 {
    if enemy.contains(to) {
        Move::CAPTURE
    } else {
        Move::QUIET
    }
}

fn push_moves(moves: &mut MoveList, from: Square, targets: Bitboard, enemy: Bitboard) {
    for to in targets {
        moves.push(Move::new(from, to, capture_flag(enemy, to)));
    }
}

/// Adds a pawn move, as four promotions if it reaches the last rank.
fn push_pawn_move(moves: &mut MoveList, from: Square, to: Square, capture: bool) {
    if to.rank() == 0 || to.rank() == 7 {
        for kind in [
            PieceKind::Queen,
            PieceKind::Rook,
            PieceKind::Bishop,
            PieceKind::Knight,
        ] {
            moves.push(Move::new(from, to, Move::promotion_flag(kind, capture)));
        }
    } else {
        let flag = if capture { Move::CAPTURE } else { Move::QUIET };
        moves.push(Move::new(from, to, flag));
    }
}

/// The square in front of `square` for a pawn of `color`. Pawns never stand
/// on their last rank, so it always exists.
fn step_forward(square: Square, color: Color) -> Square {
    let index = square.index() as u32;
    match color {
        Color::White => Square::from_index(index + 8),
        Color::Black => Square::from_index(index - 8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moves_of(fen: &str) -> Vec<String> {
        let position = Position::from_fen(fen).unwrap();
        let mut moves: Vec<String> = position.legal_moves().iter().map(Move::to_string).collect();
        moves.sort();
        moves
    }

    /// Positions with every kind of move: the CPW perft positions (castling,
    /// en passant, promotions, pins, checks), stalemates and mates, and
    /// random games from them.
    fn rich_positions() -> Vec<Position> {
        let fens = [
            crate::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
            "k7/1R6/1K6/8/8/8/8/8 b - - 0 1",
            "6rk/6pp/8/8/8/8/8/R5K1 b - - 0 1",
            "8/8/8/8/8/5k2/4p3/4K3 w - - 0 1",
            "8/P7/8/8/8/2k5/7p/K7 w - - 0 1",
            "4k3/8/8/2pP4/8/8/8/4K3 w - c6 0 2",
        ];
        let mut rng = crate::rng::SplitMix64::new(11);
        let mut positions = Vec::new();
        for fen in fens {
            let start = Position::from_fen(fen).unwrap();
            for _ in 0..if cfg!(miri) { 2 } else { 60 } {
                let mut position = start.clone();
                for _ in 0..if cfg!(miri) { 6 } else { 80 } {
                    positions.push(position.clone());
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    position.play(moves[rng.below(moves.len() as u64) as usize]);
                }
            }
        }
        positions
    }

    #[test]
    fn captures_are_the_legal_moves_that_capture_in_their_order() {
        let mut queen_pushes = 0;
        for position in rich_positions() {
            let all = position.legal_moves();
            let expected: Vec<Move> = all
                .iter()
                .copied()
                .filter(|mv| mv.is_capture() || mv.promotion() == Some(PieceKind::Queen))
                .collect();
            let captures = position.legal_captures();
            assert_eq!(
                captures.iter().copied().collect::<Vec<_>>(),
                expected,
                "{}",
                position.to_fen()
            );
            queen_pushes += expected.iter().filter(|mv| !mv.is_capture()).count();
        }
        assert!(queen_pushes > 0, "no push to a queen was seen");
    }

    #[test]
    fn a_legal_move_is_found_where_there_is_one() {
        let (mut none, mut some) = (0, 0);
        for position in rich_positions() {
            let expected = !position.legal_moves().is_empty();
            assert_eq!(position.has_legal_move(), expected, "{}", position.to_fen());
            if expected { some += 1 } else { none += 1 }
        }
        assert!(
            none >= 4 && some > 100,
            "{none} without a move, {some} with"
        );
    }

    #[test]
    fn twenty_moves_from_the_start() {
        assert_eq!(Position::startpos().legal_moves().len(), 20);
    }

    #[test]
    fn positions_with_218_moves() {
        // 218 is the most legal moves a reachable position can have (CPW,
        // "Chess Position"); these two positions by A. Dickins (1968), from
        // CPW's "Encoding Moves", have that many.
        for fen in [
            "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",
            "3Q4/1Q4Q1/4Q3/2Q4R/Q4Q2/3Q4/1Q4Rp/1K1BBNNk w - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            assert_eq!(position.legal_moves().len(), 218, "{fen}");
        }
    }

    #[test]
    fn en_passant_that_would_expose_the_king_is_illegal() {
        // Taking d5 en passant removes both pawns from the fifth rank and
        // leaves the white king on a5 facing the rook on h5.
        let moves = moves_of("8/8/8/K2pP2r/8/8/8/7k w - d6 0 1");
        assert!(!moves.contains(&"e5d6".to_string()));
        assert!(moves.contains(&"e5e6".to_string()));
    }

    #[test]
    fn en_passant_can_capture_the_checking_pawn() {
        // After d7-d5 the pawn checks the king on e4; exd6 removes it.
        let moves = moves_of("8/8/8/3pP3/4K3/8/8/7k w - d6 0 1");
        assert!(moves.contains(&"e5d6".to_string()));
        assert!(!moves.contains(&"e5e6".to_string()));
    }

    #[test]
    fn a_pinned_piece_moves_only_along_the_pin() {
        // The rook on e4 is pinned by the rook on e8; the knight on d2 by
        // the bishop on b4.
        let moves = moves_of("4r2k/8/8/8/1b2R3/8/3N4/4K3 w - - 0 1");
        assert!(moves.iter().any(|m| m == "e4e8"));
        assert!(moves.iter().any(|m| m == "e4e2"));
        assert!(!moves.iter().any(|m| m == "e4a4" || m == "e4h4"));
        assert!(!moves.iter().any(|m| m.starts_with("d2")));
    }

    #[test]
    fn in_check_only_evasions() {
        // The rook on e8 checks along the e-file. The bishop on b5 can block
        // on e2 or capture on e8; the king can step off the file, but not to
        // e2, which the rook still covers once the king has left e1.
        let moves = moves_of("4r2k/8/8/1B6/8/8/8/4K3 w - - 0 1");
        assert_eq!(moves, ["b5e2", "b5e8", "e1d1", "e1d2", "e1f1", "e1f2"]);
    }

    #[test]
    fn double_check_allows_only_king_moves() {
        let moves = moves_of("4r2k/8/8/8/8/5n2/8/R3K3 w Q - 0 1");
        assert!(moves.iter().all(|m| m.starts_with("e1")));
        assert!(!moves.contains(&"e1c1".to_string()));
    }

    #[test]
    fn castling_through_or_into_attack_is_illegal() {
        // The bishop on c4 covers f1, so White may not castle kingside; b1
        // may be attacked, so queenside castling is fine.
        let moves = moves_of("4k3/8/8/8/2b5/8/8/R3K2R w KQ - 0 1");
        assert!(!moves.contains(&"e1g1".to_string()));
        assert!(moves.contains(&"e1c1".to_string()));
        let moves = moves_of("4k3/8/8/8/8/8/8/Rn2K2R w KQ - 0 1");
        assert!(!moves.contains(&"e1c1".to_string()));
        assert!(moves.contains(&"e1g1".to_string()));
    }

    #[test]
    fn promotions_come_in_fours() {
        let moves = moves_of("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        for piece in ["q", "r", "b", "n"] {
            assert!(moves.contains(&format!("a7a8{piece}")));
            assert!(moves.contains(&format!("a7b8{piece}")));
        }
    }

    #[test]
    fn parse_move_finds_legal_moves_only() {
        let position = Position::startpos();
        assert!(position.parse_move("e2e4").is_some());
        assert!(position.parse_move("e2e5").is_none());
        assert!(position.parse_move("e1g1").is_none());
    }
}
