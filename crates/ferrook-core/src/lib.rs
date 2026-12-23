// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The rules of chess for the Ferrook engine: the board, legal move
//! generation, making moves, Zobrist keys, FEN and perft.
//!
//! The board is a set of bitboards, one per colour and one per kind of
//! piece, plus a square-indexed array of pieces. Attack sets come from
//! tables computed at compile time, with magic bitboards for bishops and
//! rooks. [`Position::legal_moves`] generates legal moves directly, and
//! [`Position::play`] updates the position, its Zobrist key and its checkers
//! in place; to keep the old position, play on a clone.
//!
//! Nothing here allocates on the hot paths: move lists live on the stack.
//!
//! ```
//! use ferrook_core::{Position, perft};
//!
//! let start = Position::startpos();
//! assert_eq!(start.legal_moves().len(), 20);
//! assert_eq!(perft(&start, 3), 8902);
//!
//! let mut position = start.clone();
//! position.play(position.parse_move("e2e4").unwrap());
//! assert_eq!(position.to_fen(), "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
//! ```

pub mod attacks;
mod bitboard;
pub mod cycles;
mod fen;
pub mod hq;
mod list;
pub mod magic;
mod movegen;
mod moves;
mod perft;
mod piece;
mod position;
#[cfg(kani)]
mod proofs;
pub mod record;
pub mod rng;
mod sliders;
mod square;
pub mod syzygy;
pub mod threats;
mod unmake;
mod zobrist;

pub use bitboard::{Bitboard, Squares};
pub use fen::{FenError, STARTPOS_FEN};
pub use list::List;
pub use moves::{Move, MoveList};
pub use perft::{divide, perft};
pub use piece::{Color, Piece, PieceKind};
pub use position::{Attacked, CastlingRights, Position};
pub use square::Square;
pub use unmake::{Undo, perft_unmake};
