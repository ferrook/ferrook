// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The eight symmetries of the board, for augmenting positions without
//! pawns: there chess is the same game mirrored left to right, flipped top
//! to bottom or across the long diagonal, as long as no castling right
//! remains, since every piece but the pawn moves the same way in each
//! direction. A bare ending whose kings stand on their first ranks can so
//! also train a network as one whose kings stand elsewhere, and the other
//! way round: king buckets see more of the positions that are rare for
//! them (the M7 clean-room report found this in Caissa's trainer).

/// The symmetry numbered `transform`, from 0 (none) to 7, applied to one
/// square (0 = a1, 7 = h1, 63 = h8): bit 0 mirrors the files, bit 1 flips
/// the ranks, bit 2 swaps files and ranks (the long diagonal), in that
/// order.
pub fn square(square: u32, transform: u8) -> u32 {
    let (mut file, mut rank) = (square % 8, square / 8);
    if transform & 1 != 0 {
        file = 7 - file;
    }
    if transform & 2 != 0 {
        rank = 7 - rank;
    }
    if transform & 4 != 0 {
        (file, rank) = (rank, file);
    }
    rank * 8 + file
}

/// The symmetry numbered `transform` applied to every square of a
/// bitboard.
pub fn bitboard(mut bits: u64, transform: u8) -> u64 {
    if transform == 0 {
        return bits;
    }
    let mut out = 0;
    while bits != 0 {
        let from = bits.trailing_zeros();
        out |= 1 << square(from, transform);
        bits &= bits - 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_eight_symmetries_are_distinct_bijections() {
        let mut images = std::collections::HashSet::new();
        for transform in 0..8 {
            let mut seen = [false; 64];
            for from in 0..64 {
                let to = square(from, transform) as usize;
                assert!(!seen[to], "transform {transform} maps two squares to {to}");
                seen[to] = true;
            }
            // Where a1, b1 and a2 go tells the eight apart.
            images.insert([
                square(0, transform),
                square(1, transform),
                square(8, transform),
            ]);
        }
        assert_eq!(images.len(), 8);
    }

    #[test]
    fn bitboards_keep_their_pieces() {
        let bits: u64 = 0x0000_0010_0000_8001;
        for transform in 0..8 {
            assert_eq!(bitboard(bits, transform).count_ones(), bits.count_ones());
        }
        // e1 mirrored is d1, flipped is e8, across the diagonal is a5.
        assert_eq!(square(4, 1), 3);
        assert_eq!(square(4, 2), 60);
        assert_eq!(square(4, 4), 32);
    }
}
