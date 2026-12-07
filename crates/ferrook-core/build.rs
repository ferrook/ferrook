// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Builds the magic-bitboard attack table and writes it to
//! `$OUT_DIR/slider_attacks.rs` as an array literal, which `src/magic.rs`
//! includes as a static.
//!
//! Computing the 107,648 entries here takes milliseconds; computing them
//! with `const fn` took rustc about seven seconds of interpretation per
//! build. The geometry and the magic numbers come from `src/sliders.rs`,
//! which the library compiles too, so both use the same index function.

use std::env;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[allow(dead_code)]
mod sliders {
    include!("src/sliders.rs");
}

use sliders::{
    BISHOP_DIRECTIONS, BISHOP_ENTRIES, MagicEntry, ROOK_DIRECTIONS, ROOK_ENTRIES, TABLE_SIZE,
    ray_attacks,
};

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/sliders.rs");

    let mut table = vec![0u64; TABLE_SIZE];
    fill(&mut table, &ROOK_ENTRIES, &ROOK_DIRECTIONS);
    fill(&mut table, &BISHOP_ENTRIES, &BISHOP_DIRECTIONS);

    let mut source = String::with_capacity(TABLE_SIZE * 21 + 64);
    source.push_str("[\n");
    for row in table.chunks(4) {
        for attacks in row {
            write!(source, "{attacks:#018x}, ").expect("writing to a String cannot fail");
        }
        source.push('\n');
    }
    source.push_str("]\n");
    let out_dir = env::var_os("OUT_DIR").expect("cargo sets OUT_DIR for build scripts");
    fs::write(Path::new(&out_dir).join("slider_attacks.rs"), source)
        .expect("write slider_attacks.rs");
}

/// Stores the attacks for every subset of every square's relevant mask.
/// Two subsets may share an entry only if their attacks are equal; entries
/// that no subset reaches stay zero and are never read.
fn fill(table: &mut [u64], entries: &[MagicEntry; 64], directions: &[(i8, i8); 4]) {
    for (square, entry) in (0u8..).zip(entries) {
        // Visits every subset of the mask, the empty one first, by the
        // carry-rippler trick (CPW, "Traversing Subsets of a Set").
        let mut subset = 0u64;
        loop {
            let attacks = ray_attacks(square, subset, directions);
            let slot = entry.index(subset);
            assert!(
                table[slot] == 0 || table[slot] == attacks,
                "the magic number of square {square} maps two different attack sets to one entry"
            );
            table[slot] = attacks;
            subset = subset.wrapping_sub(entry.mask) & entry.mask;
            if subset == 0 {
                break;
            }
        }
    }
}
