// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Times perft by copy-make (playing each move on a clone) against perft by
//! make and unmake:
//!
//! ```text
//! cargo run --release -p ferrook-core --example make-bench [rounds]
//! ```
//!
//! Each round runs both methods over the same 671 million leaf nodes, in
//! alternating order, and prints one line per run: the method, the seconds
//! and the millions of leaf nodes per second.

use std::time::Instant;

use ferrook_core::{Position, perft, perft_unmake};

const RUNS: [(&str, u32, u64); 5] = [
    (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        6,
        119_060_324,
    ),
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        5,
        193_690_690,
    ),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7, 178_633_661),
    (
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        5,
        15_833_292,
    ),
    (
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        5,
        164_075_551,
    ),
];

fn main() {
    let rounds: usize = std::env::args()
        .nth(1)
        .map_or(7, |text| text.parse().expect("the number of rounds"));
    let positions: Vec<(Position, u32, u64)> = RUNS
        .iter()
        .map(|&(fen, depth, nodes)| (Position::from_fen(fen).expect("a valid FEN"), depth, nodes))
        .collect();
    for round in 1..=rounds {
        let order = if round % 2 == 1 {
            ["copy", "unmake"]
        } else {
            ["unmake", "copy"]
        };
        for method in order {
            let start = Instant::now();
            let mut nodes = 0;
            for (position, depth, expected) in &positions {
                let count = if method == "copy" {
                    perft(position, *depth)
                } else {
                    perft_unmake(&mut position.clone(), *depth)
                };
                assert_eq!(count, *expected, "{position} at depth {depth}");
                nodes += count;
            }
            let seconds = start.elapsed().as_secs_f64();
            println!(
                "round {round} {method}: {seconds:.3} s {:.1} Mnps",
                nodes as f64 / seconds / 1e6
            );
        }
    }
}
