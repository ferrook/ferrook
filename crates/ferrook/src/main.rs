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
//! - `ferrook datagen --out <dir> --games <n> ...` plays games against
//!   itself and records them as training data: see [`datagen`].
//! - `ferrook eval [<fen>]` prints the network's evaluation of a position,
//!   the starting position by default, in centipawns for the side to move.

mod bench;
mod chances;
mod checks;
#[allow(dead_code)] // The small file is the build script's and the trainer's part.
mod chess960;
mod cpu;
mod datagen;
mod eval;
mod memory;
mod nnue;
mod numa;
#[allow(dead_code)] // Reordering is the build script's part.
mod order;
mod output;
#[cfg(test)]
mod packed;
mod perft;
mod sample;
mod search;
mod see;
#[cfg(test)]
mod sha256;
mod shared;
mod simd;
mod tablebase;
mod threads;
mod time;
mod tt;
mod tune;
mod uci;

use std::io::Write;
use std::process::ExitCode;

use output::say;

const USAGE: &str =
    "usage: ferrook [bench | perft <depth> [<fen>] | datagen <options> | eval [<fen>]]";

/// Asks first whether the CPU can run this build, before any code that may
/// need its instructions.
fn main() -> ExitCode {
    if let Some(complaint) = cpu::complaint() {
        // Nothing more can be done if nobody reads it.
        let _ = std::io::stdout().write_all(complaint.as_bytes());
        return ExitCode::FAILURE;
    }
    start()
}

#[inline(never)]
fn start() -> ExitCode {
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
        ["datagen", options @ ..] => datagen::run(options),
        ["eval", fen @ ..] => {
            let fen = if fen.is_empty() {
                ferrook_core::STARTPOS_FEN.to_string()
            } else {
                fen.join(" ")
            };
            match ferrook_core::Position::from_chess960_fen(&fen) {
                Ok(position) => {
                    say!("{}", nnue::evaluate(&position));
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("bad FEN: {error}");
                    ExitCode::from(2)
                }
            }
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
