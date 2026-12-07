// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Prints magic numbers found from a seed, laid out like the tables in
//! `src/sliders.rs`:
//!
//! ```text
//! cargo run --release -p ferrook-core --example find-magics [seed]
//! ```
//!
//! Without a seed it uses `ferrook_core::magic::SEED`, which reproduces the
//! numbers in use.

use std::process::ExitCode;

use ferrook_core::magic::{SEED, find_magics};

fn main() -> ExitCode {
    let seed = match std::env::args().nth(1) {
        None => SEED,
        Some(text) => match parse_seed(&text) {
            Some(seed) => seed,
            None => {
                eprintln!("usage: find-magics [seed], the seed in decimal or 0x-prefixed hex");
                return ExitCode::from(2);
            }
        },
    };
    let (rook, bishop) = find_magics(seed);
    println!("// find_magics({seed:#018x})");
    print_table("ROOK_MAGICS", &rook);
    print_table("BISHOP_MAGICS", &bishop);
    ExitCode::SUCCESS
}

fn parse_seed(text: &str) -> Option<u64> {
    match text.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(&hex.replace('_', ""), 16).ok(),
        None => text.replace('_', "").parse().ok(),
    }
}

fn print_table(name: &str, magics: &[u64; 64]) {
    println!("pub const {name}: [u64; 64] = [");
    for row in magics.chunks(4) {
        let cells: Vec<String> = row.iter().map(|&magic| grouped_hex(magic)).collect();
        println!("    {},", cells.join(", "));
    }
    println!("];");
}

/// `0x0123_4567_89AB_CDEF`
fn grouped_hex(value: u64) -> String {
    let digits = format!("{value:016X}");
    let groups: Vec<&str> = (0..4).map(|i| &digits[4 * i..4 * i + 4]).collect();
    format!("0x{}", groups.join("_"))
}
