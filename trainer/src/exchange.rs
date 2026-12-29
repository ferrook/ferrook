// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Whether a capture that a game went on with loses material, for `train
//! --losing-captures`: a static exchange evaluation (see "Static Exchange
//! Evaluation" in the Chess Programming Wiki) on the boards that `sfbinpack`
//! decodes. It does not look at pins, nor at promotions among the captures that
//! follow.

use ferrook_core::{Bitboard, Color, Square, attacks};
use sfbinpack::TrainingDataEntry;
use sfbinpack::chess::{color, piecetype::PieceType};

/// What the pieces are worth in an exchange, pawns to kings, in centipawns. A
/// king takes only what is not defended, so its worth is never lost.
const VALUES: [i32; 6] = [100, 320, 330, 500, 950, 0];
const KING: usize = 5;
/// A capture that loses more than this loses material: a bishop for a knight
/// is an even trade.
const EVEN: i32 = 50;

/// A position's pieces, the side to move being White, playing up the board.
struct Pieces {
    /// By owner: the side to move, the other side.
    sides: [u64; 2],
    /// By kind, pawns to kings, of both sides.
    kinds: [u64; 6],
}

/// Whether the capture that a game went on with loses its side material once
/// the exchange on its square is over. (Not for captures en passant or with a
/// promotion.)
pub fn loses(entry: &TrainingDataEntry) -> bool {
    let (position, side) = (&entry.pos, entry.pos.side_to_move());
    let black = side == color::Color::Black;
    let turned = |bits: u64| if black { bits.swap_bytes() } else { bits };
    let kinds = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ];
    let pieces = Pieces {
        sides: [side, !side].map(|side| turned(position.pieces_bb(side).bits())),
        kinds: kinds.map(|kind| turned(position.pieces_bb_type(kind).bits())),
    };
    let flip = if black { 56 } else { 0 };
    let [from, to] = [entry.mv.from(), entry.mv.to()].map(|square| square.index() ^ flip);
    let value = |square: u32| {
        let kind = pieces.kinds.iter().position(|kind| kind >> square & 1 != 0);
        VALUES[kind.expect("a capture has two pieces")]
    };
    let after = (pieces.sides[0] | pieces.sides[1]) ^ 1 << from;
    value(to) - pieces.retake(to, value(from), after) < -EVEN
}

impl Pieces {
    /// The pieces of both sides that attack `to` when `occupied` is.
    fn attackers(&self, to: u32, occupied: u64) -> u64 {
        let to = Square::new(to as u8).expect("a square of the board");
        let [pawns, knights, bishops, rooks, queens, kings] = self.kinds;
        // A pawn attacks a square from where one of the other colour on it
        // would attack.
        let by_pawns = attacks::pawn_attacks(Color::Black, to).0 & self.sides[0]
            | attacks::pawn_attacks(Color::White, to).0 & self.sides[1];
        (by_pawns & pawns
            | attacks::knight_attacks(to).0 & knights
            | attacks::king_attacks(to).0 & kings
            | attacks::bishop_attacks(to, Bitboard(occupied)).0 & (bishops | queens)
            | attacks::rook_attacks(to, Bitboard(occupied)).0 & (rooks | queens))
            & occupied
    }

    /// What the side not to move wins by taking the piece worth `standing` on
    /// `to`, if that pays, when `occupied` is.
    fn retake(&self, to: u32, standing: i32, mut occupied: u64) -> i32 {
        // What each capture wins if the exchange stops after it, counted for
        // the side that makes it.
        let mut gains = [0; 32];
        let (mut count, mut side, mut standing) = (0, 1, standing);
        loop {
            let own = self.attackers(to, occupied) & self.sides[side];
            let Some(kind) = (0..6).find(|&kind| own & self.kinds[kind] != 0) else {
                break;
            };
            occupied ^= 1 << (own & self.kinds[kind]).trailing_zeros();
            if kind == KING && self.attackers(to, occupied) & self.sides[1 - side] != 0 {
                break;
            }
            gains[count] = standing;
            count += 1;
            standing = VALUES[kind];
            side = 1 - side;
        }
        // Each side takes only as long as it pays.
        let gains = gains[..count].iter().rev();
        gains.fold(0, |lost, gain| (gain - lost).max(0))
    }
}

#[cfg(test)]
mod tests {
    use sfbinpack::chess::{coords, r#move::Move, position::Position};

    use super::*;

    #[test]
    fn a_capture_loses_what_is_taken_back() {
        let losing = |fen: &str, from: &str, to: &str| {
            let square = |name| coords::Square::from_string(name).unwrap();
            loses(&TrainingDataEntry {
                pos: Position::from_fen(fen).unwrap(),
                mv: Move::normal(square(from), square(to)),
                score: 0,
                ply: 40,
                result: 0,
            })
        };
        // A queen for a defended pawn, an undefended pawn, and the same with
        // Black to move.
        assert!(losing("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 30", "d1", "d5"));
        assert!(!losing("4k3/8/8/3p4/8/8/8/3QK3 w - - 0 30", "d1", "d5"));
        assert!(losing("3qk3/8/8/8/3P4/4P3/8/4K3 b - - 0 30", "d8", "d4"));
        assert!(!losing("3qk3/8/8/8/3P4/8/8/4K3 b - - 0 30", "d8", "d4"));
        // Bishop for knight is an even trade, a rook for one is not; two
        // rooks win a pawn that one defends.
        assert!(!losing("4k3/8/4p3/3n4/8/1B6/8/4K3 w - - 0 30", "b3", "d5"));
        assert!(losing("4k3/8/4p3/3n4/8/8/8/3RK3 w - - 0 30", "d1", "d5"));
        assert!(!losing("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 30", "d2", "d5"));
        // A king takes back only what nothing else defends.
        assert!(losing("8/8/4k3/3p4/8/8/8/3QK3 w - - 0 30", "d1", "d5"));
        assert!(!losing("8/8/4k3/3p4/8/8/6B1/3QK3 w - - 0 30", "d1", "d5"));
    }
}
