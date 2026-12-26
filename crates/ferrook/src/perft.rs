// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `ferrook perft <depth> [<fen>]`: the perft count of a position, the start
//! position by default, broken down by first move ("divide").
//!
//! Each line is `<move>: <count>`, then the total and the speed. The FEN may
//! be given as one argument or as several. One that the standard game does not
//! have is taken for Chess960's, and castling is then written as UCI does there.

use std::process::ExitCode;
use std::time::Instant;

use ferrook_core::{Position, divide};

use crate::output::say;

pub fn run(depth: &str, fen: &[&str]) -> ExitCode {
    let Ok(depth) = depth.parse::<u32>() else {
        eprintln!("ferrook perft: the depth must be a whole number, not {depth:?}");
        return ExitCode::from(2);
    };
    let fen = fen.join(" ");
    let (position, chess960) = if fen.is_empty() {
        (Position::startpos(), false)
    } else {
        match (Position::from_fen(&fen), Position::from_chess960_fen(&fen)) {
            (Ok(position), _) => (position, false),
            (_, Ok(position)) => (position, true),
            (_, Err(error)) => {
                eprintln!("ferrook perft: {error}");
                return ExitCode::from(2);
            }
        }
    };

    let start = Instant::now();
    let counts = divide(&position, depth);
    let seconds = start.elapsed().as_secs_f64();

    for (mv, nodes) in &counts {
        say!("{}: {nodes}", mv.to_uci(chess960));
    }
    let total: u64 = if depth == 0 {
        1
    } else {
        counts.iter().map(|&(_, nodes)| nodes).sum()
    };
    say!("");
    say!("Nodes: {total}");
    say!(
        "Time: {seconds:.3} s, {:.1} million nodes per second",
        total as f64 / seconds.max(1e-9) / 1e6
    );
    ExitCode::SUCCESS
}
