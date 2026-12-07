// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Proofs for the Kani model checker:
//!
//! ```text
//! cargo kani -p ferrook-core
//! ```
//!
//! Kani proves that the bishop and rook attack lookups equal the attacks
//! that walking the rays square by square gives ([`ray_attacks`]), for every
//! square and every one of the 2^64 occupancies. Each harness leaves both
//! the square and the occupancy symbolic:
//! - `rook_magic` and `bishop_magic` check [`attacks::rook_attacks`] and
//!   [`attacks::bishop_attacks`], the functions move generation calls, in a
//!   build without BMI2. That is the magic-multiplication lookup.
//! - `rook_pext` and `bishop_pext` check the PEXT-ordered table that BMI2
//!   builds read, indexed by the software PEXT. That the PEXT instruction
//!   equals the software version is tested on BMI2 hardware, not proved.
//!
//! Kani also checks that no array index is out of bounds, no arithmetic
//! overflows, and every loop finishes within its unwinding bound.

use crate::attacks::{self, BISHOP_DIRECTIONS, ROOK_DIRECTIONS, ray_attacks};
use crate::bitboard::Bitboard;
use crate::sliders::{BISHOP_ENTRIES, MagicEntry, ROOK_ENTRIES, TABLE_SIZE};
use crate::square::Square;

static PEXT_ATTACKS: [u64; TABLE_SIZE] =
    include!(concat!(env!("OUT_DIR"), "/slider_attacks_pext.rs"));

/// Any square.
fn any_square() -> Square {
    let index: u8 = kani::any();
    kani::assume(index < 64);
    Square::new(index).expect("an index below 64")
}

fn check_lookup(lookup: impl Fn(Square, Bitboard) -> Bitboard, directions: &[(i8, i8); 4]) {
    let square = any_square();
    let occupied = Bitboard(kani::any());
    assert_eq!(
        lookup(square, occupied),
        ray_attacks(square, occupied, directions)
    );
}

fn check_pext_table(entries: &[MagicEntry; 64], directions: &[(i8, i8); 4]) {
    let square = any_square();
    let occupied = Bitboard(kani::any());
    let attacks = PEXT_ATTACKS[entries[square.index()].pext_index(occupied.0)];
    assert_eq!(Bitboard(attacks), ray_attacks(square, occupied, directions));
}

// A ray has at most 7 steps, so 8 iterations always exit; the software PEXT
// loops once per relevant square, at most 12 times.

#[kani::proof]
#[kani::unwind(9)]
fn rook_magic() {
    check_lookup(attacks::rook_attacks, &ROOK_DIRECTIONS);
}

#[kani::proof]
#[kani::unwind(9)]
fn bishop_magic() {
    check_lookup(attacks::bishop_attacks, &BISHOP_DIRECTIONS);
}

#[kani::proof]
#[kani::unwind(13)]
fn rook_pext() {
    check_pext_table(&ROOK_ENTRIES, &ROOK_DIRECTIONS);
}

#[kani::proof]
#[kani::unwind(13)]
fn bishop_pext() {
    check_pext_table(&BISHOP_ENTRIES, &BISHOP_DIRECTIONS);
}
