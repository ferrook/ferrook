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
    let mut bitboards = [0u64; 8];
    for (slot, bits) in bitboards.iter_mut().zip(colours.into_iter().chain(kinds)) {
        *slot = symmetry::bitboard(bits, transform);
    }
    ChessBoard::from_raw(bitboards, side, white_score, white_result)
        .expect("a legal position converts")
}
