// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What `binpack` and `train --binpack` share in reading Stockfish-format
//! binpacks: their chunks, and the record of an entry.
//!
//! A binpack is a series of chunks, each decodable alone: the bytes "BINP",
//! the payload's length as a little-endian `u32`, then the payload.

use std::io;

use bulletformat::ChessBoard;
use ferrook_core::rng::SplitMix64;
use sfbinpack::TrainingDataEntry;
use sfbinpack::chess::{color::Color, piecetype::PieceType};

use crate::board;
use crate::filter::DECISIVE;

/// The bytes before a chunk's payload.
pub const HEADER: usize = 8;

/// The length of the payload that follows `header`.
pub fn payload(header: [u8; HEADER]) -> io::Result<usize> {
    let wrong = |what| Err(io::Error::new(io::ErrorKind::InvalidData, what));
    let [b'B', b'I', b'N', b'P', size @ ..] = header else {
        return wrong("a chunk without the BINP mark");
    };
    let size = u32::from_le_bytes(size) as usize;
    if size > 100 << 20 {
        return wrong("a chunk over 100 MiB");
    }
    Ok(size)
}

/// The entry as bullet's record, made as `convert` makes its records
/// (`board::record`), its score clamped to ±3,000 (which changes only the
/// positions `--clamp` keeps). A binpack gives the score and the result (1,
/// 0 or -1) for the side to move, the record takes them for White.
pub fn to_chess_board(entry: &TrainingDataEntry, transform: u8) -> ChessBoard {
    let position = &entry.pos;
    let colours = [Color::White, Color::Black].map(|colour| position.pieces_bb(colour).bits());
    let kinds = [
        PieceType::Pawn,
        PieceType::Knight,
        PieceType::Bishop,
        PieceType::Rook,
        PieceType::Queen,
        PieceType::King,
    ]
    .map(|kind| position.pieces_bb_type(kind).bits());
    let side = usize::from(position.side_to_move().ordinal());
    let score = entry.score.clamp(-DECISIVE, DECISIVE);
    let (white_score, white_points) = if side == 0 {
        (score, entry.result)
    } else {
        (-score, -entry.result)
    };
    board::record(
        colours,
        kinds,
        side,
        white_score,
        f32::from(white_points + 1) / 2.0,
        transform,
    )
}

/// One of the board's eight symmetries, drawn at random, for a position
/// without pawns or castling rights, and none for any other (see
/// `symmetry.rs`).
pub fn random_symmetry(entry: &TrainingDataEntry, rng: &mut SplitMix64) -> u8 {
    let pawns = entry.pos.pieces_bb_type(PieceType::Pawn).bits();
    if pawns == 0 && entry.pos.castling_rights().count_ones() == 0 {
        (rng.next_u64() % 8) as u8
    } else {
        0
    }
}
