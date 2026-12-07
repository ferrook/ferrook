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
//!
//! On x86-64 builds with BMI2 enabled (for example `-C target-cpu=native`
//! on a CPU that has it), the BMI2 instruction PEXT computes the index
//! instead of the multiplication, with a table laid out to match (CPW,
//! "BMI2", section "PEXT Bitboards"). The choice is made at compile time.
//! Builds for AMD's Zen and Zen 2 should leave BMI2 off: PEXT is very slow
//! there (see the forum threads that page lists, such as Gian-Carlo
//! Pascutto's "PEXT/PDEP are even slower than you think on Zen", 2019).

use crate::bitboard::Bitboard;
use crate::rng::SplitMix64;
use crate::sliders::{self, BISHOP_ENTRIES, MagicEntry, ROOK_ENTRIES, TABLE_SIZE};
use crate::square::Square;

/// The seed from which [`find_magics`] found the magic numbers in use: the
/// ASCII bytes of "FERROOK" and a zero byte.
pub const SEED: u64 = 0x4645_5252_4F4F_4B00;

static ROOK: [MagicEntry; 64] = ROOK_ENTRIES;
static BISHOP: [MagicEntry; 64] = BISHOP_ENTRIES;

#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "bmi2",
    not(ferrook_sliders = "magic")
)))]
static ATTACKS: [u64; TABLE_SIZE] = include!(concat!(env!("OUT_DIR"), "/slider_attacks_magic.rs"));

#[cfg(all(
    target_arch = "x86_64",
    target_feature = "bmi2",
    not(ferrook_sliders = "magic")
))]
static ATTACKS: [u64; TABLE_SIZE] = include!(concat!(env!("OUT_DIR"), "/slider_attacks_pext.rs"));

/// Whether this build finds slider attacks with PEXT rather than magic
/// multiplication: on x86-64 with BMI2 enabled, unless the benchmarking
/// switch `--cfg ferrook_sliders="magic"` is set.
pub const USES_PEXT: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "bmi2",
    not(ferrook_sliders = "magic")
));

/// The index of `occupied`'s attacks in [`ATTACKS`], by PEXT.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "bmi2",
    not(ferrook_sliders = "magic")
))]
#[inline]
#[allow(unsafe_code)]
fn index(entry: &MagicEntry, occupied: Bitboard) -> usize {
    // SAFETY: `_pext_u64` is unsafe to call only because it needs a CPU with
    // BMI2. This function is compiled only when BMI2 is enabled for the whole
    // build, which lets the compiler emit BMI2 instructions anywhere, so the
    // build cannot run correctly on a CPU without it in any case. Rust 1.100
    // does not count a build-wide target feature as the caller's, hence the
    // unsafe block.
    let hash = unsafe { core::arch::x86_64::_pext_u64(occupied.0, entry.mask) };
    entry.offset + hash as usize
}

/// The index of `occupied`'s attacks in [`ATTACKS`], by magic
/// multiplication.
#[cfg(not(all(
    target_arch = "x86_64",
    target_feature = "bmi2",
    not(ferrook_sliders = "magic")
)))]
#[inline]
fn index(entry: &MagicEntry, occupied: Bitboard) -> usize {
    entry.index(occupied.0)
}

/// The squares a rook on `square` attacks, given the occupied squares.
#[inline]
pub fn rook_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    Bitboard(ATTACKS[index(&ROOK[square.index()], occupied)])
}

/// The squares a bishop on `square` attacks, given the occupied squares.
#[inline]
pub fn bishop_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    Bitboard(ATTACKS[index(&BISHOP[square.index()], occupied)])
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

    /// Both table layouts, whichever this build uses, checked through the
    /// software index functions on every subset of every square's relevant
    /// squares. Skipped under Miri, where the exhaustive test above already
    /// checks the layout in use.
    #[test]
    #[cfg_attr(miri, ignore = "slow under Miri")]
    fn both_table_layouts_match_ray_walking() {
        static MAGIC: [u64; TABLE_SIZE] =
            include!(concat!(env!("OUT_DIR"), "/slider_attacks_magic.rs"));
        static PEXT: [u64; TABLE_SIZE] =
            include!(concat!(env!("OUT_DIR"), "/slider_attacks_pext.rs"));
        for (entries, directions) in [
            (&ROOK_ENTRIES, &ROOK_DIRECTIONS),
            (&BISHOP_ENTRIES, &BISHOP_DIRECTIONS),
        ] {
            for (square, entry) in (0u8..).zip(entries) {
                let mut subset = 0u64;
                loop {
                    let expected = sliders::ray_attacks(square, subset, directions);
                    assert_eq!(MAGIC[entry.index(subset)], expected);
                    assert_eq!(PEXT[entry.pext_index(subset)], expected);
                    subset = subset.wrapping_sub(entry.mask) & entry.mask;
                    if subset == 0 {
                        break;
                    }
                }
            }
        }
    }

    /// CI's BMI2 job sets `FERROOK_EXPECT_PEXT` so that a build which
    /// silently fell back to magic multiplication fails.
    #[test]
    fn pext_is_used_when_expected() {
        let expected = std::env::var_os("FERROOK_EXPECT_PEXT").is_some();
        assert!(
            USES_PEXT || !expected,
            "FERROOK_EXPECT_PEXT is set, but this build does not use PEXT"
        );
    }

    #[test]
    fn software_pext_packs_the_masked_bits() {
        assert_eq!(sliders::pext(0b1011_0110, 0b1111_0000), 0b1011);
        assert_eq!(sliders::pext(0b1011_0110, 0b0101_0101), 0b0110);
        assert_eq!(sliders::pext(0xDEAD_BEEF, 0), 0);
        assert_eq!(
            sliders::pext(0xDEAD_BEEF_0123_4567, u64::MAX),
            0xDEAD_BEEF_0123_4567
        );
        assert_eq!(sliders::pext(u64::MAX, 0x8000_0000_0000_0001), 0b11);
    }

    /// The software PEXT that lays out the table agrees with the instruction
    /// the lookups use.
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    #[test]
    #[allow(unsafe_code)]
    fn software_pext_matches_the_instruction() {
        let mut rng = SplitMix64::new(2);
        for _ in 0..10_000 {
            let (value, mask) = (rng.next_u64(), rng.next_u64() & rng.next_u64());
            // SAFETY: compiled only with BMI2 enabled for the whole build;
            // see `index`.
            let hardware = unsafe { core::arch::x86_64::_pext_u64(value, mask) };
            assert_eq!(sliders::pext(value, mask), hardware);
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
