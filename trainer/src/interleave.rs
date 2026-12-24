// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `interleave`: merges shuffled bulletformat files into one shuffled file,
//! streaming, so that data too large to shuffle in memory can still be
//! trained on as one file.
//!
//! ```text
//! interleave --out <file> [--seed <n>] <data file>...
//! ```
//!
//! `convert` and `binpack` shuffle what they write, but hold all of it in
//! memory while they do (32 bytes a position). So each part (a round of
//! games, a month of Lc0 data) is converted on its own and the parts are
//! merged here, the workflow bullet's documentation recommends ("shuffle the
//! individual converted files", then "interleave the shuffled files";
//! `bullet-utils` offers both). `train` needs no merged file: it mixes the
//! files it is given as it reads them (`mixed.rs`).
//!
//! Each next position comes from an input chosen with probability
//! proportional to the positions it has left. With inputs of n₁, …, nₖ
//! positions and N in all, every interleaving then has probability
//! n₁!·…·nₖ!/N!: along the way input i's chances have numerators nᵢ, nᵢ−1,
//! …, 1 and the denominators run N, N−1, …, 1. So if each input is a
//! uniformly random order of its positions, each order of all N positions
//! has probability 1/N!: the output is uniformly shuffled. (The choice uses
//! `SplitMix64::below`, biased by at most N/2⁶⁴.)

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process::ExitCode;

use bulletformat::ChessBoard;
use ferrook_core::rng::SplitMix64;

const USAGE: &str = "usage: interleave --out <file> [--seed <n>] <data file>...";

/// The size of one position in bulletformat.
const RECORD: usize = 32;
const _: () = assert!(size_of::<ChessBoard>() == RECORD);

/// Positions between progress lines.
const PROGRESS: u64 = 1 << 27;

struct Options {
    out: String,
    seed: u64,
    inputs: Vec<String>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: String::new(),
        seed: 1,
        inputs: Vec::new(),
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--out" => options.out = value()?.clone(),
            "--seed" => options.seed = value()?.parse().map_err(|_| "--seed needs a number")?,
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            input => options.inputs.push(input.to_string()),
        }
    }
    if options.out.is_empty() || options.inputs.is_empty() {
        return Err("--out and at least one data file are required".into());
    }
    Ok(options)
}

/// Copies every record of `inputs` (each a reader and its number of records)
/// to `out`, choosing each next record's input with probability proportional
/// to the records it has left; calls `progress` with the count so far every
/// [`PROGRESS`] records. Returns the number of records written.
fn interleave<R: Read, W: Write>(
    inputs: &mut [(R, u64)],
    out: &mut W,
    rng: &mut SplitMix64,
    mut progress: impl FnMut(u64),
) -> io::Result<u64> {
    let mut left: u64 = inputs.iter().map(|(_, count)| count).sum();
    let mut written: u64 = 0;
    let mut record = [0u8; RECORD];
    while left > 0 {
        let mut pick = rng.below(left);
        let (reader, count) = inputs
            .iter_mut()
            .find(|(_, count)| {
                if pick < *count {
                    true
                } else {
                    pick -= *count;
                    false
                }
            })
            .expect("the pick lies below the records left");
        reader.read_exact(&mut record)?;
        out.write_all(&record)?;
        *count -= 1;
        left -= 1;
        written += 1;
        if written.is_multiple_of(PROGRESS) {
            progress(written);
        }
    }
    Ok(written)
}

fn run(options: &Options) -> io::Result<()> {
    let mut inputs = Vec::new();
    for path in &options.inputs {
        let file = File::open(path)?;
        let bytes = file.metadata()?.len();
        if bytes % RECORD as u64 != 0 {
            return Err(io::Error::other(format!(
                "{path}: {bytes} bytes, not a whole number of {RECORD}-byte positions"
            )));
        }
        eprintln!("{path}: {} positions", bytes / RECORD as u64);
        inputs.push((
            BufReader::with_capacity(8 << 20, file),
            bytes / RECORD as u64,
        ));
    }
    let mut out = BufWriter::with_capacity(16 << 20, File::create(&options.out)?);
    let mut rng = SplitMix64::new(options.seed);
    let written = interleave(&mut inputs, &mut out, &mut rng, |count| {
        eprintln!("{count} positions written");
    })?;
    out.flush()?;
    eprintln!(
        "interleaved {written} positions from {} files into {}",
        inputs.len(),
        options.out
    );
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
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("interleave failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `count` records, each filled with `tag` and then its index.
    fn records(tag: u8, count: u8) -> Vec<u8> {
        (0..count)
            .flat_map(|i| [[tag, i], [0; 2]].concat().repeat(RECORD / 4))
            .collect()
    }

    fn merge(inputs: &[Vec<u8>], seed: u64) -> Vec<[u8; RECORD]> {
        let mut readers: Vec<(&[u8], u64)> = inputs
            .iter()
            .map(|bytes| (bytes.as_slice(), (bytes.len() / RECORD) as u64))
            .collect();
        let mut out = Vec::new();
        let written =
            interleave(&mut readers, &mut out, &mut SplitMix64::new(seed), |_| {}).unwrap();
        assert_eq!(written as usize * RECORD, out.len());
        out.as_chunks::<RECORD>().0.to_vec()
    }

    #[test]
    fn every_record_comes_once_and_each_input_keeps_its_order() {
        let inputs = [records(1, 7), records(2, 0), records(3, 30), records(4, 1)];
        for seed in 0..20 {
            let out = merge(&inputs, seed);
            assert_eq!(out.len(), 38);
            for (tag, count) in [(1u8, 7u8), (2, 0), (3, 30), (4, 1)] {
                let indices: Vec<u8> = out.iter().filter(|r| r[0] == tag).map(|r| r[1]).collect();
                assert_eq!(indices, (0..count).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn every_interleaving_is_equally_likely() {
        // One record against two: the single one comes first, second or
        // third, each with probability 1/3. 30,000 trials put each count's
        // standard deviation at about 82, so 600 is more than 7 of them.
        let inputs = [records(1, 1), records(2, 2)];
        let mut seen = [0u32; 3];
        for seed in 0..30_000 {
            let out = merge(&inputs, seed);
            seen[out.iter().position(|r| r[0] == 1).unwrap()] += 1;
        }
        for count in seen {
            assert!(count.abs_diff(10_000) < 600, "{seen:?}");
        }
    }

    #[test]
    fn a_short_input_is_an_error() {
        let bytes = records(1, 2);
        let mut readers = [(&bytes[..RECORD], 2u64)];
        let result = interleave(
            &mut readers,
            &mut Vec::<u8>::new(),
            &mut SplitMix64::new(1),
            |_| {},
        );
        assert_eq!(result.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    }
}
