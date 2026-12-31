// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `ferrook bench`: a fixed search whose node count identifies the search.
//!
//! Each position is searched to [`DEPTH`] with a fresh 16 MiB hash table, on
//! one thread, without any time limit, so the node count depends only on the
//! code and is the same on every machine. The last line has the form
//! `<nodes> nodes <nps> nps`, which is what OpenBench parses. Commits that
//! change the search or evaluation record the count as `Bench: <nodes>`;
//! commits that do not must leave it unchanged.

use std::sync::atomic::AtomicBool;
use std::time::Instant;

use ferrook_core::Position;

use crate::output::say;
use crate::search::{Histories, Search};
use crate::time::Limits;
use crate::tt::TranspositionTable;

/// The depth each position is searched to: deep enough that the parts of the
/// search acting only far from the horizon count too.
pub const DEPTH: u32 = 12;
const HASH_MEGABYTES: usize = 16;

/// Thirty-three positions. The first six are from the Chess Programming
/// Wiki's "Perft Results". The next 24 come from Ferrook playing itself at
/// depth 6 from twelve evenly spaced openings of the UHO_Lichess_4852_v1
/// book (CC0): the positions 16 and 48 plies later, so middlegames and
/// endgames. `tests::print_bench_candidates` generated them on 7 December
/// 2026. The last three cover what games rarely give the search: a
/// checkmated root, a stalemated root, and a fifty-move counter that runs
/// out four plies in.
pub(crate) const POSITIONS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnb1kb1r/ppp3pp/4q3/3p1p2/1P1P4/P1P5/3BNPPP/R2QKB1R w KQkq - 1 12",
    "rnb2qk1/1p3r1p/6p1/1P1R1p2/3P1B1P/2QB4/p4PP1/1K5R w - - 0 28",
    "r2q1rk1/1p1bn1pp/2pppn2/1P3p2/P7/3P1NP1/2QBPPBP/R4RK1 w - - 1 14",
    "5rk1/6pp/5P2/5N2/n3B3/6P1/b1rB1P1P/1q1R2K1 w - - 0 30",
    "r1b1k1nr/pp4pp/3p1q2/2pP1p2/2PbpP2/2N1B3/PP2BPPP/R2Q1RK1 w kq c6 0 14",
    "8/1b1k3p/1P1p2p1/r2n1p2/4p2P/8/PR3PP1/3R2K1 w - - 1 30",
    "r1bqk2r/1p2b1pp/p3pp2/1N1Pn3/4P3/5PB1/PP1QBP1P/2KR3R w kq - 0 15",
    "2k4r/2b2R2/p7/1p2P2p/4b1pP/P1Pr2B1/2K5/3R4 w - - 0 31",
    "r3k2r/2pqn1pp/2pbbp2/p3p3/Q7/P1NP1N2/1PP2PPP/R1B2RK1 b kq - 6 14",
    "1r5r/6p1/2k2p2/2p1p2p/p4P2/PbNP4/1P1R2P1/1RB1n1K1 b - - 4 30",
    "r4rk1/1p1nqp2/p2pbn1p/P1p5/2P3p1/1P1QP3/1B1NBPPP/R3K2R b KQ - 1 16",
    "r4k2/5p2/p1r1bB1p/R1p5/2P1N1P1/1P2P3/7P/4K1R1 b - - 4 32",
    "r1bqk2r/2n3pp/p1pp4/3pP3/RP6/2NQ1N2/2P2PPP/5RK1 w kq - 0 17",
    "2b3k1/r7/p1Qn1q2/2N3p1/RP1p2p1/8/5P1P/R5K1 w - - 4 33",
    "rn1qkb1r/pp2n1p1/8/3p1p2/P2Q4/7P/1P2PPB1/RNB1K2R w KQkq - 1 14",
    "N4bk1/1p1Rnr2/p5p1/8/P4pQ1/7P/1Pq2PB1/4R1K1 w - - 2 30",
    "r3kb1r/pp3pp1/2pp1q1p/4pn2/4P3/P1P2N1P/1PP2PPQ/R1BK3R b kq - 0 13",
    "r4rk1/ppq3b1/6Qp/4Np2/P1P1p2P/1P6/R5P1/1K2R3 b - - 0 29",
    "r2q1b1r/1p3k1p/3p1np1/p1p2b2/2BB4/P1N5/1PP2PPP/R2QR1K1 b - - 3 15",
    "3qrn2/r6k/1pbp2P1/p1pNb1Pp/P1B4P/1P1QB3/2P5/3R1RK1 b - - 0 31",
    "q6r/5kpp/2pb4/3p4/8/P1PP1NP1/1P3PBP/nN2K2R w K - 1 17",
    "7k/6pp/2p1B3/n2p4/3P3P/2q3P1/5PK1/8 w - - 2 33",
    "1r3rk1/pQp2q2/3pb2p/2b1ppp1/2P1P3/2P2NBP/PP3PP1/R3K2R w KQ - 1 17",
    "6k1/p7/2p1b1r1/4B3/4p1P1/7P/PP3b2/2K1R3 w - - 0 33",
    "R6k/6pp/8/8/8/8/8/6K1 b - - 0 1",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "8/8/3k4/8/8/4r3/2Q5/3K4 w - - 96 90",
];

/// Searches every position and prints the total nodes and the speed.
pub fn run() {
    let (nodes, nanoseconds) = measure();
    let nps = u128::from(nodes) * 1_000_000_000 / nanoseconds.max(1);
    say!("{nodes} nodes {nps} nps");
}

/// The total nodes of the benchmark, and the nanoseconds it took.
fn measure() -> (u64, u128) {
    let mut table = TranspositionTable::new(HASH_MEGABYTES);
    let stop = AtomicBool::new(false);
    let limits = Limits {
        depth: Some(DEPTH),
        ..Limits::default()
    };
    // The networks are made ready first: a part of no search.
    let _ = (crate::nnue::current(), crate::nnue::for_many());
    let start = Instant::now();
    let mut nodes = 0;
    for fen in POSITIONS {
        let position = Position::from_fen(fen).expect("a valid bench position");
        table.clear();
        let mut histories = Histories::new();
        histories.age();
        nodes += Search::new(
            &table,
            &histories,
            &stop,
            &limits,
            &position,
            &[],
            Instant::now(),
            false,
        )
        .run(&position)
        .nodes;
    }
    (nodes, start.elapsed().as_nanos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_are_valid() {
        for fen in POSITIONS {
            assert!(Position::from_fen(fen).is_ok(), "{fen}");
        }
    }

    /// Prints candidate bench positions: from twelve evenly spaced openings
    /// of the UHO_Lichess_4852_v1 book, Ferrook plays itself at depth 6,
    /// and the positions 16 and 48 plies later are printed.
    ///
    /// ```text
    /// FERROOK_BOOK=UHO_Lichess_4852_v1.epd cargo test --release -p ferrook \
    ///     -- --ignored --nocapture print_bench_candidates
    /// ```
    #[test]
    #[ignore = "needs the UHO book in FERROOK_BOOK"]
    fn print_bench_candidates() {
        let path = std::env::var("FERROOK_BOOK").expect("FERROOK_BOOK names the book");
        let book = std::fs::read_to_string(path).expect("a readable book");
        let lines: Vec<&str> = book
            .lines()
            .filter(|line| !line.trim().is_empty())
            .collect();
        let stop = AtomicBool::new(false);
        let limits = Limits {
            depth: Some(6),
            ..Limits::default()
        };
        for i in 0..12 {
            let epd = lines[i * lines.len() / 12];
            let mut position = Position::from_fen(epd).expect("a valid opening");
            let table = TranspositionTable::new(HASH_MEGABYTES);
            let mut history = Vec::new();
            for ply in 1..=48 {
                let mut histories = Histories::new();
                histories.age();
                let outcome = Search::new(
                    &table,
                    &histories,
                    &stop,
                    &limits,
                    &position,
                    &history,
                    Instant::now(),
                    false,
                )
                .run(&position);
                let Some(mv) = outcome.best_move else { break };
                history.push(position.key());
                position.play(mv);
                if ply == 16 || ply == 48 {
                    println!("    \"{}\",", position.to_fen());
                }
            }
        }
    }
}
