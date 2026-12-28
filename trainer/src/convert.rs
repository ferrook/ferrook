// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `convert`: turns the game records of `ferrook datagen` into a file of
//! bullet's `ChessBoard` records ("bulletformat", 32 bytes a position), in
//! random order, ready for bullet's sequential loader.
//!
//! ```text
//! convert --out <file> [--seed <n>] [--max-score <cp>] [--augment] [--first <n>] <games file>...
//! ```
//!
//! Which positions are kept, and what `--max-score` and `--augment` do, is
//! described in `games.rs`. `--first` leaves out what follows a game's first
//! `n` plies, as after `datagen --late <n>`, whose later searches were short.
//!
//! The kept positions are shuffled with a Fisher–Yates shuffle driven by
//! `--seed`, so the output depends only on the input and the options. They
//! are held in memory: 32 bytes a position, 3.2 GB for 100 million. `pool`
//! makes the same data into one shuffled file of any size.

use std::fs::File;
use std::io::BufWriter;
use std::process::ExitCode;

use bulletformat::{BulletFormat, ChessBoard};
use ferrook_core::rng::SplitMix64;

use crate::games::{Counts, Keep};

mod board;
mod games;
mod symmetry;

const USAGE: &str = "usage: convert --out <file> [--seed <n>] [--max-score <cp>] [--augment] \
                     [--first <n>] <games file>...";

struct Options {
    out: String,
    seed: u64,
    keep: Keep,
    inputs: Vec<String>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: String::new(),
        seed: 1,
        keep: Keep {
            max_score: 3_000,
            augment: false,
            first: usize::MAX,
        },
        inputs: Vec::new(),
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--out" => options.out = value()?.clone(),
            "--seed" => options.seed = value()?.parse().map_err(|_| "--seed needs a number")?,
            "--augment" => options.keep.augment = true,
            "--first" => {
                options.keep.first = value()?.parse().map_err(|_| "--first needs a number")?
            }
            "--max-score" => {
                options.keep.max_score =
                    value()?.parse().map_err(|_| "--max-score needs a number")?
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            input => options.inputs.push(input.to_string()),
        }
    }
    if options.out.is_empty() || options.inputs.is_empty() {
        return Err("--out and at least one games file are required".into());
    }
    Ok(options)
}

fn convert(options: &Options) -> std::io::Result<()> {
    let mut counts = Counts::default();
    let mut boards = Vec::new();
    // A stream of its own, so that --augment leaves the shuffle as it was.
    let mut turns = SplitMix64::new(options.seed ^ 0x5DEE_CE66_D1CE_4E5B);
    for input in &options.inputs {
        games::read(input, &options.keep, &mut turns, &mut counts, |board| {
            boards.push(board);
        })?;
    }

    let mut rng = SplitMix64::new(options.seed);
    for i in (1..boards.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        boards.swap(i, j);
    }
    let mut output = BufWriter::new(File::create(&options.out)?);
    ChessBoard::write_to_bin(&mut output, &boards)?;

    eprintln!("{}", counts.summary(options.keep.max_score));
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = match parse(&args) {
        Ok(options) => options,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match convert(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("convert failed: {error}");
            ExitCode::FAILURE
        }
    }
}
