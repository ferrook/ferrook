// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Times slider attacks, to compare magic bitboards, PEXT and hyperbola
//! quintessence:
//!
//! ```text
//! cargo run --release -p ferrook-core --example slider-bench
//! RUSTFLAGS='--cfg ferrook_sliders="hq"' cargo run --release -p ferrook-core --example slider-bench
//! ```
//!
//! Prints one line per workload: the method this build uses, then
//! - `perft`: seconds for a fixed set of perft runs (671 million leaf
//!   nodes), and millions of leaf nodes per second;
//! - `lookups`: nanoseconds per bishop-and-rook lookup on positions from
//!   random games, through the method this build uses and, for reference,
//!   through hyperbola quintessence and through the magic module.

use std::hint::black_box;
use std::time::Instant;

use ferrook_core::rng::SplitMix64;
use ferrook_core::{Bitboard, PieceKind, Position, Square, attacks, hq, magic, perft};

const PERFT_RUNS: [(&str, u32, u64); 5] = [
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
    let method = if cfg!(ferrook_sliders = "hq") {
        "hq"
    } else if magic::USES_PEXT {
        "pext"
    } else {
        "magic"
    };

    let start = Instant::now();
    let mut nodes = 0;
    for (fen, depth, expected) in PERFT_RUNS {
        let position = Position::from_fen(fen).expect("a valid FEN");
        let count = perft(&position, depth);
        assert_eq!(count, expected, "{fen} at depth {depth}");
        nodes += count;
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{method} perft {seconds:.3} s {:.1} Mnps",
        nodes as f64 / seconds / 1e6
    );

    // Each method gets its own inlined loop; after a warm-up pass, the
    // fastest of five interleaved timings counts.
    let samples = slider_samples();
    let selected = |s, o| attacks::bishop_attacks(s, o) | attacks::rook_attacks(s, o);
    let via_hq = |s, o| hq::bishop_attacks(s, o) | hq::rook_attacks(s, o);
    let via_magic = |s, o| magic::bishop_attacks(s, o) | magic::rook_attacks(s, o);
    time(&samples, 20, selected);
    time(&samples, 20, via_hq);
    time(&samples, 20, via_magic);
    let mut best = [f64::INFINITY; 3];
    for _ in 0..5 {
        best[0] = best[0].min(time(&samples, 40, selected));
        best[1] = best[1].min(time(&samples, 40, via_hq));
        best[2] = best[2].min(time(&samples, 40, via_magic));
    }
    println!(
        "{method} lookups {:.3} ns (hq {:.3} ns, magic module {:.3} ns, {} samples)",
        best[0],
        best[1],
        best[2],
        samples.len()
    );
}

/// Nanoseconds per call of `lookup` over `rounds` passes through `samples`.
fn time(
    samples: &[(Square, Bitboard)],
    rounds: usize,
    lookup: impl Fn(Square, Bitboard) -> Bitboard,
) -> f64 {
    let start = Instant::now();
    let mut fold = 0u64;
    for _ in 0..rounds {
        for &(square, occupied) in samples {
            fold ^= lookup(black_box(square), black_box(occupied)).0;
        }
    }
    black_box(fold);
    start.elapsed().as_secs_f64() * 1e9 / (rounds * samples.len()) as f64
}

/// The square and occupancy of every bishop, rook and queen in the
/// positions of 2,000 random games.
fn slider_samples() -> Vec<(Square, Bitboard)> {
    let mut rng = SplitMix64::new(0xBE4C);
    let mut samples = Vec::new();
    for _ in 0..2_000 {
        let mut position = Position::startpos();
        for _ in 0..200 {
            let sliders = position.by_kind(PieceKind::Bishop)
                | position.by_kind(PieceKind::Rook)
                | position.by_kind(PieceKind::Queen);
            samples.extend(
                sliders
                    .into_iter()
                    .map(|square| (square, position.occupied())),
            );
            let moves = position.legal_moves();
            if moves.is_empty() {
                break;
            }
            position.play(moves[rng.below(moves.len() as u64) as usize]);
        }
    }
    samples
}
