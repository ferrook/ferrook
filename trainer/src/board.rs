// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! bullet's 32-byte record of a position ("bulletformat"), as `convert`
//! makes it from Ferrook's game records and `binpack` from Stockfish-format
//! binpacks.

use bulletformat::ChessBoard;

use crate::symmetry;

/// The record of a position given by its pieces of each colour (White's,
/// then Black's) and of each kind (pawns to kings), every bitboard turned by
/// the symmetry numbered `transform` (0 for none; see `symmetry.rs`), with
/// `side` to move (0 White, 1 Black), and the score and the result (0, 0.5 or
/// 1) from White's point of view.
pub fn record(
    colours: [u64; 2],
    kinds: [u64; 6],
    side: usize,
    white_score: i16,
    white_result: f32,
    transform: u8,
) -> ChessBoard {
    // The record shows the board to the side to move.
    let turned = |bits: u64| {
        let bits = symmetry::bitboard(bits, transform);
        if side == 0 { bits } else { bits.swap_bytes() }
    };
    let [ours, theirs] = [colours[side], colours[1 - side]].map(turned);
    let [_, knights, bishops, rooks, queens, kings] = kinds.map(turned);
    let (score, points) = if side == 0 {
        (white_score, white_result)
    } else {
        (-white_score, 1.0 - white_result)
    };
    // A piece's number: its kind, 0 to 5, and 8 for the other side's. Each of
    // these holds one bit of it for every square.
    let bits = [
        knights | rooks | kings,
        bishops | rooks,
        queens | kings,
        theirs,
    ];
    let occ = ours | theirs;
    let (mut left, mut pcs) = (occ, [0; 16]);
    for two in &mut pcs {
        for shift in [0, 4] {
            if left != 0 {
                let square = left.trailing_zeros();
                let bit = |place: usize| (bits[place] >> square & 1) << place;
                *two |= ((bit(0) | bit(1) | bit(2) | bit(3)) as u8) << shift;
                left &= left - 1;
            }
        }
    }
    ChessBoard {
        occ,
        pcs,
        score,
        result: (2.0 * points) as u8,
        ksq: (ours & kings).trailing_zeros() as u8,
        opp_ksq: (theirs & kings).trailing_zeros() as u8 ^ 56,
        extra: [0; 3],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::rng::SplitMix64;
    use ferrook_core::{Color, PieceKind, Position};

    #[test]
    fn a_record_is_what_bulletformat_makes() {
        let mut rng = SplitMix64::new(1);
        for _ in 0..200 {
            let mut position =
                Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
                    .unwrap();
            for _ in 0..150 {
                let moves = position.legal_moves();
                if moves.is_empty() {
                    break;
                }
                position.play(moves[rng.below(moves.len() as u64) as usize]);
                let colours = Color::ALL.map(|color| position.by_color(color).0);
                let kinds = PieceKind::ALL.map(|kind| position.by_kind(kind).0);
                let side = position.side_to_move().index();
                let score = rng.below(6001) as i16 - 3000;
                let result = rng.below(3) as f32 / 2.0;
                let transform = rng.below(8) as u8;
                let mut boards = [0; 8];
                for (to, from) in boards.iter_mut().zip(colours.into_iter().chain(kinds)) {
                    *to = symmetry::bitboard(from, transform);
                }
                assert_eq!(
                    record(colours, kinds, side, score, result, transform),
                    ChessBoard::from_raw(boards, side, score, result).unwrap(),
                );
            }
        }
    }
}
