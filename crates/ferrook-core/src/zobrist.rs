// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Zobrist keys (Albert Zobrist, "A New Hashing Method with Application for
//! Game Playing", 1970; CPW, "Zobrist Hashing").
//!
//! A position's key is the XOR of one random 64-bit key per feature: each
//! piece on its square, the castling rights, the en passant file and the side
//! to move. Making a move updates the key by XORing out the features it
//! removes and XORing in the ones it adds.

use crate::piece::Piece;
use crate::position::CastlingRights;
use crate::rng::SplitMix64;
use crate::square::Square;

/// The seed of the keys: the ASCII bytes of "ZOBRIST" and a zero byte.
/// Changing it changes every key.
const SEED: u64 = 0x5A4F_4252_4953_5400;

struct Keys {
    pieces: [[u64; 64]; 12],
    /// One key per rook that a king may castle with: White's by the file of
    /// the first rank, then Black's by that of the last.
    castling: [u64; 16],
    en_passant_file: [u64; 8],
    black_to_move: u64,
}

static KEYS: Keys = generate();

const fn generate() -> Keys {
    let mut rng = SplitMix64::new(SEED);
    let mut pieces = [[0; 64]; 12];
    let mut piece = 0;
    while piece < 12 {
        let mut square = 0;
        while square < 64 {
            pieces[piece][square] = rng.next_u64();
            square += 1;
        }
        piece += 1;
    }
    // The rooks of the standard game: h1, a1, h8 and a8.
    let mut castling = [0; 16];
    castling[7] = rng.next_u64();
    castling[0] = rng.next_u64();
    castling[15] = rng.next_u64();
    castling[8] = rng.next_u64();
    let mut en_passant_file = [0; 8];
    let mut file = 0;
    while file < 8 {
        en_passant_file[file] = rng.next_u64();
        file += 1;
    }
    let black_to_move = rng.next_u64();
    // Chess960's other rooks come last, so that the standard game's keys are
    // what they were before Ferrook knew them.
    let mut rook = 0;
    while rook < 16 {
        if castling[rook] == 0 {
            castling[rook] = rng.next_u64();
        }
        rook += 1;
    }
    Keys {
        pieces,
        castling,
        en_passant_file,
        black_to_move,
    }
}

/// The key of `piece` standing on `square`.
#[inline]
pub(crate) fn piece(piece: Piece, square: Square) -> u64 {
    KEYS.pieces[piece.index()][square.index()]
}

/// The key of a set of castling rights: the XOR of the keys of its rooks, 0
/// for none.
#[inline]
pub(crate) fn castling(rights: CastlingRights) -> u64 {
    let mut rooks = rights.bits();
    let mut key = 0;
    while rooks != 0 {
        key ^= KEYS.castling[rooks.trailing_zeros() as usize & 15];
        rooks &= rooks - 1;
    }
    key
}

/// The key of an en passant square on `file`.
#[inline]
pub(crate) fn en_passant(file: u8) -> u64 {
    KEYS.en_passant_file[usize::from(file & 7)]
}

/// The key XORed in when Black is to move.
#[inline]
pub(crate) fn black_to_move() -> u64 {
    KEYS.black_to_move
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn keys_are_distinct_and_nonzero() {
        let mut keys: Vec<u64> = KEYS.pieces.iter().flatten().copied().collect();
        keys.extend(KEYS.castling);
        keys.extend(KEYS.en_passant_file);
        keys.push(KEYS.black_to_move);
        assert_eq!(keys.len(), 12 * 64 + 16 + 8 + 1);
        assert!(keys.iter().all(|&key| key != 0));
        assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn castling_keys_combine_by_xor() {
        assert_eq!(castling(CastlingRights::NONE), 0);
        let rooks = [Square::B1, Square::H1, Square::A8, Square::F8];
        let rights = rooks.map(CastlingRights::with_rook);
        let all = rights
            .into_iter()
            .fold(CastlingRights::NONE, CastlingRights::union);
        let keys = rights.map(castling);
        assert_eq!(castling(all), keys[0] ^ keys[1] ^ keys[2] ^ keys[3]);
    }
}
