// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Bishop and rook attacks by magic bitboards.
//!
//! The technique is Pradyumna Kannan's ("Magic Move-Bitboard Generation in
//! Computer Chess", 2007), as described on the Chess Programming Wiki pages
//! "Magic Bitboards" and "Looking for Magics". A slider's attacks depend only
//! on the occupancy of its *relevant* squares: its empty-board rays without
//! each ray's last square, since a piece there hides nothing. Multiplying
//! those bits by a magic number and keeping the top bits gives an index into
//! a table of attack sets. Each square has its own slice of one shared table,
//! as long as its relevant squares have subsets.
//!
//! The magic numbers are Ferrook's own: [`find_magics`] produced them from
//! [`SEED`] by trial and error with random numbers that have few bits set
//! (Tord Romstad's method, from "Looking for Magics"). The build script
//! fills the table from the same geometry and numbers (see `build.rs`) and
//! stops the build if a magic maps two occupancies with different attacks to
//! one entry.

use crate::bitboard::Bitboard;
use crate::rng::SplitMix64;
use crate::sliders::{self, BISHOP_ENTRIES, MagicEntry, ROOK_ENTRIES, TABLE_SIZE};
use crate::square::Square;

/// The seed from which [`find_magics`] found the magic numbers in use: the
/// ASCII bytes of "FERROOK" and a zero byte.
pub const SEED: u64 = 0x4645_5252_4F4F_4B00;

static ROOK: [MagicEntry; 64] = ROOK_ENTRIES;
static BISHOP: [MagicEntry; 64] = BISHOP_ENTRIES;
static ATTACKS: [u64; TABLE_SIZE] = include!(concat!(env!("OUT_DIR"), "/slider_attacks.rs"));

/// The squares a rook on `square` attacks, given the occupied squares.
#[inline]
pub(crate) fn rook_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    Bitboard(ATTACKS[ROOK[square.index()].index(occupied.0)])
}

/// The squares a bishop on `square` attacks, given the occupied squares.
#[inline]
pub(crate) fn bishop_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    Bitboard(ATTACKS[BISHOP[square.index()].index(occupied.0)])
}

/// The squares whose occupancy decides a slider's attacks from `square`:
/// its empty-board rays in `directions`, each without its last square.
pub const fn relevant_squares(square: Square, directions: &[(i8, i8); 4]) -> Bitboard {
    Bitboard(sliders::relevant_mask(square.index() as u8, directions))
}

/// Searches for a rook and a bishop magic number for every square, by trial
/// and error with random candidates that have few bits set.
///
/// The result depends only on `seed`; the numbers in use came from
/// `find_magics(SEED)`, which a test checks. Run
/// `cargo run --release -p ferrook-core --example find-magics` to print a set.
pub fn find_magics(seed: u64) -> ([u64; 64], [u64; 64]) {
    let mut rng = SplitMix64::new(seed);
    let rook =
        std::array::from_fn(|square| find_magic(square as u8, &sliders::ROOK_DIRECTIONS, &mut rng));
    let bishop = std::array::from_fn(|square| {
        find_magic(square as u8, &sliders::BISHOP_DIRECTIONS, &mut rng)
    });
    (rook, bishop)
}

fn find_magic(square: u8, directions: &[(i8, i8); 4], rng: &mut SplitMix64) -> u64 {
    let mask = sliders::relevant_mask(square, directions);
    let bits = mask.count_ones();
    let mut occupancies = Vec::with_capacity(1 << bits);
    let mut subset = 0u64;
    loop {
        occupancies.push((subset, sliders::ray_attacks(square, subset, directions)));
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }
    // `used[i] == attempt` marks entry `i` as filled during this attempt, so
    // the table need not be cleared between attempts.
    let mut table = vec![0u64; 1 << bits];
    let mut used = vec![0u32; 1 << bits];
    let mut attempt = 0u32;
    loop {
        let magic = rng.next_u64() & rng.next_u64() & rng.next_u64();
        // Romstad's quick test: a good magic spreads the mask's bits into
        // the top byte of the product.
        if (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        attempt += 1;
        let fits = occupancies.iter().all(|&(occupancy, attacks)| {
            let slot = (occupancy.wrapping_mul(magic) >> (64 - bits)) as usize;
            if used[slot] == attempt {
                table[slot] == attacks
            } else {
                used[slot] = attempt;
                table[slot] = attacks;
                true
            }
        });
        if fits {
            return magic;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attacks::{
        BISHOP_DIRECTIONS, ROOK_DIRECTIONS, bishop_attacks, ray_attacks, rook_attacks,
    };
    use crate::sliders::{BISHOP_MAGICS, BISHOP_TABLE_SIZE, ROOK_MAGICS, ROOK_TABLE_SIZE};

    #[test]
    fn tables_have_the_minimal_size() {
        // Rook: 4 corners with 12 relevant squares, 24 other edge squares
        // with 11 and 36 inner squares with 10.
        assert_eq!(ROOK_TABLE_SIZE, 4 * 4096 + 24 * 2048 + 36 * 1024);
        assert_eq!(BISHOP_TABLE_SIZE, 5248);
    }

    #[test]
    fn relevant_squares_leave_out_the_edges() {
        let rook = relevant_squares(Square::A1, &ROOK_DIRECTIONS);
        assert_eq!(rook.count(), 12);
        assert!(!rook.contains(Square::A8) && !rook.contains(Square::H1));
        assert_eq!(relevant_squares(Square::E4, &ROOK_DIRECTIONS).count(), 10);
        assert_eq!(relevant_squares(Square::E4, &BISHOP_DIRECTIONS).count(), 9);
        assert_eq!(relevant_squares(Square::A1, &BISHOP_DIRECTIONS).count(), 6);
    }

    /// Every occupancy of every square's relevant squares, compared with the
    /// ray-walking reference. Under Miri, which is slow, only a few squares.
    #[test]
    fn lookups_match_ray_walking_for_every_relevant_occupancy() {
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

    /// Occupancies of the whole board, not only of the relevant squares.
    #[test]
    fn lookups_match_ray_walking_for_random_boards() {
        let mut rng = SplitMix64::new(1);
        let rounds = if cfg!(miri) { 2 } else { 200 };
        for _ in 0..rounds {
            // Each square is occupied with probability 1/2, 1/4, 1/8 or 1/16.
            let mut bits = u64::MAX;
            for _ in 0..=rng.below(4) {
                bits &= rng.next_u64();
            }
            let occupied = Bitboard(bits);
            for square in Square::all() {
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

    /// The numbers in use are the ones `find_magics(SEED)` returns. Too slow
    /// for debug builds and Miri, so it runs with `cargo test --release`.
    #[test]
    #[cfg_attr(
        debug_assertions,
        ignore = "slow without optimisation; run with --release"
    )]
    fn magics_in_use_come_from_the_seed() {
        assert_eq!(find_magics(SEED), (ROOK_MAGICS, BISHOP_MAGICS));
    }
}
