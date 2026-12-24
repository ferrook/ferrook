// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `pack`: turns a network as bullet saves it (`quantised.bin`) into the
//! engine's network file, the same weights after a header that names the
//! layout (see `netfile.rs`).
//!
//! ```text
//! pack --buckets <none|kb4|kb8|kb12|kb12q|kb32> [--outputs 1] [--stacks <a>x<b>] [--hidden 512] <quantised.bin> <out>
//! ```
//!
//! `train` packs its final checkpoint itself; this is for other
//! checkpoints, and for the networks saved before the header existed
//! (`--buckets none`).

mod netfile;

use std::process::ExitCode;

use netfile::{Layout, Stacks};

const USAGE: &str = "usage: pack --buckets <none|kb4|kb8|kb12|kb12q|kb32> [--outputs <n>] [--stacks <a>x<b>] \
                     [--hidden <n>] <quantised.bin> <out>";

fn run(args: &[String]) -> Result<(), String> {
    let mut layout = None;
    let mut hidden = 512;
    let mut outputs = 1;
    let mut stacks = None;
    let mut files = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--buckets" => {
                let name = args.next().ok_or("--buckets needs a value")?;
                layout = Some(Layout::by_name(name).ok_or(format!("no layout {name}"))?);
            }
            "--outputs" => {
                let value = args.next().ok_or("--outputs needs a value")?;
                outputs = value
                    .parse()
                    .map_err(|_| format!("--outputs cannot be {value}"))?;
            }
            "--stacks" => {
                let value = args.next().ok_or("--stacks needs a value")?;
                stacks = Some(netfile::parse_stacks(value)?);
            }
            "--hidden" => {
                let value = args.next().ok_or("--hidden needs a value")?;
                hidden = value
                    .parse()
                    .map_err(|_| format!("--hidden cannot be {value}"))?;
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            file => files.push(file.to_string()),
        }
    }
    let layout = layout.ok_or("--buckets is required")?;
    let [weights, out] = files.as_slice() else {
        return Err("give the weights and the output file".into());
    };
    let bytes = std::fs::read(weights).map_err(|error| format!("{weights}: {error}"))?;
    let file = netfile::pack(&layout, hidden, outputs, stacks, None, &bytes)?;
    std::fs::write(out, &file).map_err(|error| format!("{out}: {error}"))?;
    let stacked = match stacks {
        Some(Stacks { first, second, .. }) => format!(", stacks of {first} and {second}"),
        None => String::new(),
    };
    println!(
        "{out}: {} layout, {hidden} hidden, {outputs} output buckets{stacked}, {} bytes",
        layout.name,
        file.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}
