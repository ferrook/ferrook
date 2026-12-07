// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Builds the bishop and rook attack tables and writes each to `$OUT_DIR` as
//! an array literal, which `src/magic.rs` includes as a static:
//! - `slider_attacks_magic.rs`, indexed by magic multiplication;
//! - `slider_attacks_pext.rs`, indexed by PEXT, for x86-64 builds with BMI2.
//!
//! Both are always written, so this script's output never depends on the
//! target's features; the library picks one at compile time.
//!
//! Computing the 107,648 entries of a table here takes milliseconds;
//! computing them with `const fn` took rustc about seven seconds of
//! interpretation per build. The geometry and the magic numbers come from
//! `src/sliders.rs`, which the library compiles too, so both use the same
//! index functions.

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

/// Where a square's attacks for an occupancy go in a table.
type Index = fn(&MagicEntry, u64) -> usize;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=src/sliders.rs");
    // `--cfg ferrook_sliders="magic"` or `"hq"` chooses how slider attacks
    // are computed, for comparing the methods (see `src/attacks.rs`).
    println!("cargo::rustc-check-cfg=cfg(ferrook_sliders, values(\"magic\", \"hq\"))");
    // Kani, the model checker, compiles with `cfg(kani)` (see `src/proofs.rs`).
    println!("cargo::rustc-check-cfg=cfg(kani)");

    let out_dir = env::var_os("OUT_DIR").expect("cargo sets OUT_DIR for build scripts");
    let layouts: [(&str, Index); 2] = [
        ("slider_attacks_magic.rs", MagicEntry::index),
        ("slider_attacks_pext.rs", MagicEntry::pext_index),
    ];
    for (file, index) in layouts {
        let mut table = vec![0u64; TABLE_SIZE];
        fill(&mut table, &ROOK_ENTRIES, &ROOK_DIRECTIONS, index);
        fill(&mut table, &BISHOP_ENTRIES, &BISHOP_DIRECTIONS, index);
        fs::write(Path::new(&out_dir).join(file), array_literal(&table)).expect("write a table");
    }
}

/// Stores the attacks for every subset of every square's relevant mask at
/// `index(entry, subset)`. Two subsets may share an entry only if their
/// attacks are equal; entries that no subset reaches stay zero and are never
/// read.
fn fill(table: &mut [u64], entries: &[MagicEntry; 64], directions: &[(i8, i8); 4], index: Index) {
    for (square, entry) in (0u8..).zip(entries) {
        // Visits every subset of the mask, the empty one first, by the
        // carry-rippler trick (CPW, "Traversing Subsets of a Set").
        let mut subset = 0u64;
        loop {
            let attacks = ray_attacks(square, subset, directions);
            let slot = index(entry, subset);
            assert!(
                table[slot] == 0 || table[slot] == attacks,
                "square {square}: two different attack sets map to one entry"
            );
            table[slot] = attacks;
            subset = subset.wrapping_sub(entry.mask) & entry.mask;
            if subset == 0 {
                break;
            }
        }
    }
}

fn array_literal(table: &[u64]) -> String {
    let mut source = String::with_capacity(table.len() * 21 + 64);
    source.push_str("[\n");
    for row in table.chunks(4) {
        for attacks in row {
            write!(source, "{attacks:#018x}, ").expect("writing to a String cannot fail");
        }
        source.push('\n');
    }
    source.push_str("]\n");
    source
}
