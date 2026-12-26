// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Perft against the Chess Programming Wiki's reference counts, in
//! `tests/perft.epd` and, for Chess960, `tests/perft-chess960.epd`.
//!
//! The quick test checks every count up to a node budget that depends on the
//! build, so that it takes about a second everywhere. The full test checks
//! every count in the files, about 37.8 billion nodes:
//!
//! ```text
//! cargo test --release -p ferrook-core --test perft -- --ignored
//! ```

use ferrook_core::{Position, perft};

struct Case {
    fen: String,
    position: Position,
    counts: Vec<(u32, u64)>,
}

/// The cases of both files.
fn suite() -> Vec<Case> {
    let mut cases = read(include_str!("perft.epd"), |fen| {
        Position::from_fen(fen).expect("a valid FEN")
    });
    cases.extend(read(include_str!("perft-chess960.epd"), |fen| {
        Position::from_chess960_fen(fen).expect("a valid FEN of Chess960")
    }));
    cases
}

fn read(file: &str, parse: impl Fn(&str) -> Position) -> Vec<Case> {
    file.lines()
        .filter(|line| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|line| {
            let mut fields = line.split(';');
            let fen = fields.next().expect("a FEN").trim().to_owned();
            let counts = fields
                .map(|field| {
                    let (depth, nodes) = field.trim().split_once(' ').expect("D<depth> <nodes>");
                    let depth = depth
                        .strip_prefix('D')
                        .expect("D<depth>")
                        .parse()
                        .expect("a depth");
                    (depth, nodes.parse().expect("a node count"))
                })
                .collect();
            Case {
                position: parse(&fen),
                fen,
                counts,
            }
        })
        .collect()
}

/// Checks every count not above `limit` and returns how many it checked.
fn check_up_to(limit: u64) -> usize {
    let mut checked = 0;
    for case in suite() {
        for &(depth, expected) in &case.counts {
            if expected <= limit {
                assert_eq!(
                    perft(&case.position, depth),
                    expected,
                    "{} at depth {depth}",
                    case.fen
                );
                checked += 1;
            }
        }
    }
    checked
}

#[test]
fn reference_counts_quick() {
    let limit = if cfg!(miri) {
        500
    } else if cfg!(debug_assertions) {
        200_000
    } else {
        20_000_000
    };
    let checked = check_up_to(limit);
    // The budget for Miri still covers at least one count per position.
    assert!(checked >= 27, "only {checked} counts were checked");
}

#[test]
#[ignore = "about 37.8 billion nodes; run with --release and --ignored"]
fn reference_counts_full() {
    let total = suite().iter().map(|case| case.counts.len()).sum();
    assert_eq!(check_up_to(u64::MAX), total);
}
