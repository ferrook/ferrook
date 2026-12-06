// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The Ferrook engine.
//!
//! Without arguments the engine is to speak UCI on standard input and output;
//! the protocol is not written yet. `ferrook bench` prints the benchmark
//! signature that CI compares across machines.

mod bench;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        ["bench"] => {
            bench::run();
            ExitCode::SUCCESS
        }
        [] => {
            eprintln!("ferrook: the UCI protocol is not implemented yet");
            ExitCode::FAILURE
        }
        _ => {
            eprintln!("usage: ferrook [bench]");
            ExitCode::from(2)
        }
    }
}
