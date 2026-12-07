// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Bishop and rook attacks by hyperbola quintessence (CPW, "Hyperbola
//! Quintessence") and first-rank lookups (CPW, "First Rank Attacks").
//!
//! On a line with at most one square per rank (a file, a diagonal or an
//! anti-diagonal), let `o` be the occupied squares of the line without the
//! slider and `r` the slider's bit. Subtracting `r` from `o` borrows from the
//! nearest blocker above the slider, so `(o - r) ^ o` holds the squares from
//! the slider up to that blocker. Flipping the board vertically, a byte swap,
//! reverses the order of the line's squares, which turns "below" into
//! "above"; so the attacks are `((o - r) ^ flip(flip(o) - flip(r))) & line`,
//! where the two copies of `o` cancel. A rank has all eight squares in one
//! byte, which a byte swap does not reverse, so rank attacks come from a
//! 512-byte table indexed by the file and the occupancy of the rank's six
//! inner squares.
//!
//! The engine does not use this method. Measured at perft on 7 December
//! 2026, it was 3.2% slower than magic bitboards on an Apple M4 and 9.8%
//! slower on an AMD Zen 3 (where PEXT was 3.4% faster than magic), so
//! [`crate::attacks`] uses magic bitboards and PEXT. It stays as an
//! independent implementation that the tests check against ray-walking, and
//! behind `--cfg ferrook_sliders="hq"` for repeating the comparison, for
//! instance once the search exists and its speed can be measured.

use crate::bitboard::Bitboard;
use crate::sliders;
use crate::square::Square;

/// The lines through a square, without the square itself.
#[derive(Clone, Copy)]
struct Lines {
    file: u64,
    diagonal: u64,
    anti_diagonal: u64,
}

static LINES: [Lines; 64] = lines();

/// `RANK_ATTACKS[file][inner]`: the attacks, as a byte, of a rook on `file`
/// of a rank whose six inner squares (b to g) have occupancy `inner`.
static RANK_ATTACKS: [[u8; 64]; 8] = rank_attacks_table();

/// The squares a bishop on `square` attacks, given the occupied squares.
#[inline]
pub fn bishop_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    let lines = &LINES[square.index()];
    let bit = square.bitboard().0;
    Bitboard(
        line_attacks(bit, lines.diagonal, occupied.0)
            | line_attacks(bit, lines.anti_diagonal, occupied.0),
    )
}

/// The squares a rook on `square` attacks, given the occupied squares.
#[inline]
pub fn rook_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    let lines = &LINES[square.index()];
    let file = line_attacks(square.bitboard().0, lines.file, occupied.0);
    let shift = 8 * u32::from(square.rank());
    let inner = ((occupied.0 >> shift) >> 1) & 63;
    let rank = u64::from(RANK_ATTACKS[usize::from(square.file())][inner as usize]) << shift;
    Bitboard(file | rank)
}

/// The attacks along `line`, which must hold at most one square per rank
/// and not the slider's own square `bit`.
#[inline]
const fn line_attacks(bit: u64, line: u64, occupied: u64) -> u64 {
    let above = occupied & line;
    let below = above.swap_bytes();
    let above = above.wrapping_sub(bit);
    let below = below.wrapping_sub(bit.swap_bytes());
    (above ^ below.swap_bytes()) & line
}

const fn lines() -> [Lines; 64] {
    let none = Lines {
        file: 0,
        diagonal: 0,
        anti_diagonal: 0,
    };
    let mut lines = [none; 64];
    let mut square = 0;
    while square < 64 {
        lines[square] = Lines {
            file: both_ways(square as u8, (0, 1)),
            diagonal: both_ways(square as u8, (1, 1)),
            anti_diagonal: both_ways(square as u8, (1, -1)),
        };
        square += 1;
    }
    lines
}

/// The empty-board line through `square` along `step`, without the square.
const fn both_ways(square: u8, (files, ranks): (i8, i8)) -> u64 {
    sliders::ray(square, (files, ranks), 0) | sliders::ray(square, (-files, -ranks), 0)
}

const fn rank_attacks_table() -> [[u8; 64]; 8] {
    let mut table = [[0; 64]; 8];
    let mut file = 0;
    while file < 8 {
        let mut inner = 0;
        while inner < 64 {
            // A rook on the first rank, with blockers on the inner squares.
            let occupied = (inner as u64) << 1;
            let attacks = sliders::ray(file as u8, (1, 0), occupied)
                | sliders::ray(file as u8, (-1, 0), occupied);
            table[file][inner] = attacks as u8;
            inner += 1;
        }
        file += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attacks::{BISHOP_DIRECTIONS, ROOK_DIRECTIONS, ray_attacks};
    use crate::magic::relevant_squares;
    use crate::rng::SplitMix64;

    /// Every occupancy of every square's relevant squares, as for the magic
    /// tables. Under Miri, a few squares only.
    #[test]
    fn matches_ray_walking_for_every_relevant_occupancy() {
        let squares: Vec<Square> = if cfg!(miri) {
            vec![Square::A1, Square::E4, Square::H7]
        } else {
            Square::all().collect()
        };
        for square in squares {
            for (directions, lookup) in [
                (
                    &ROOK_DIRECTIONS,
                    rook_attacks as fn(Square, Bitboard) -> Bitboard,
                ),
                (&BISHOP_DIRECTIONS, bishop_attacks),
            ] {
                let mask = relevant_squares(square, directions).0;
                let mut subset = 0u64;
                loop {
                    let occupied = Bitboard(subset);
                    assert_eq!(
                        lookup(square, occupied),
                        ray_attacks(square, occupied, directions),
                        "{square}, occupancy {subset:#x}"
                    );
                    subset = subset.wrapping_sub(mask) & mask;
                    if subset == 0 {
                        break;
                    }
                }
            }
        }
    }

    /// Whole boards, including occupied edge squares and the slider's own
    /// square, which the lookups must ignore.
    #[test]
    fn matches_ray_walking_for_random_boards() {
        let mut rng = SplitMix64::new(3);
        let rounds = if cfg!(miri) { 2 } else { 200 };
        for _ in 0..rounds {
            let mut bits = u64::MAX;
            for _ in 0..=rng.below(4) {
                bits &= rng.next_u64();
            }
            for square in Square::all() {
                for occupied in [Bitboard(bits), Bitboard(bits).with(square)] {
                    assert_eq!(
                        rook_attacks(square, occupied),
                        ray_attacks(square, occupied, &ROOK_DIRECTIONS)
                    );
                    assert_eq!(
                        bishop_attacks(square, occupied),
                        ray_attacks(square, occupied, &BISHOP_DIRECTIONS)
                    );
                }
            }
        }
    }
}
