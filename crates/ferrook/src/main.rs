// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The Ferrook engine.
//!
//! Without arguments the engine speaks UCI on standard input and output.
//! Commands:
//! - `ferrook bench` searches a fixed set of positions to a fixed depth and
//!   prints the node count, which identifies the search, and the speed.
//! - `ferrook perft <depth> [<fen>]` counts the legal move sequences of
//!   length `depth` from a position, move by move.

mod bench;
mod eval;
mod perft;
mod search;
mod see;
mod time;
mod tt;
mod tune;
mod uci;

use std::process::ExitCode;

const USAGE: &str = "usage: ferrook [bench | perft <depth> [<fen>]]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] => {
            uci::run();
            ExitCode::SUCCESS
        }
        ["bench"] => {
            bench::run();
            ExitCode::SUCCESS
        }
        ["perft", depth, fen @ ..] => perft::run(depth, fen),
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
