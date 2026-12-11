// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `binpack`: turns Stockfish-format binpacks, such as the Lc0 data of the
//! fast lineage, into a shuffled file of bullet's `ChessBoard` records, on
//! every core.
//!
//! ```text
//! binpack --out <file> [--sample <fraction>] [--max <n>] [--threads <n>] [--seed <n>] <binpack>...
//! ```
//!
//! `train --binpack` reads binpacks directly, but its loader decodes them
//! on about two cores, so the GPU waits most of the time. Converting once
//! lets `train --data` read the positions at the GPU's pace.
//!
//! One thread reads the files chunk by chunk (a binpack is a series of
//! chunks, each decodable alone: the bytes "BINP", the payload's length as
//! a little-endian `u32`, then the payload), and the others decode the
//! chunks. The reader parses the chunk headers itself rather than through
//! sfbinpack's `read_chunk_into`, which seeks to the end of the file and
//! back before every chunk; through a buffered reader that discards the
//! buffer each time, and January 2025 alone has 6.6 million chunks. A
//! position is kept if it passes the same filter as `train --binpack`
//! (from ply 16 on, not in check, a score within 3,000 centipawns, played
//! on with a quiet move), and then with probability `--sample`. Each chunk
//! draws its random numbers from the seed and the chunk's index, and the
//! results are put back in chunk order, so the output depends only on the
//! input and the options, not on how the threads ran. The kept positions,
//! held in memory at 32 bytes each, are shuffled, cut to `--max` if given,
//! and written.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read};
use std::process::ExitCode;
use std::sync::{Mutex, mpsc};
use std::time::Instant;

use bulletformat::{BulletFormat, ChessBoard};
use ferrook_core::rng::SplitMix64;
use sfbinpack::chess::{color::Color, r#move::MoveType, piecetype::PieceType};
use sfbinpack::{ChunkReader, TrainingDataEntry};

const USAGE: &str = "usage: binpack --out <file> [--sample <fraction>] [--max <n>] [--threads <n>] [--seed <n>] <binpack>...";

struct Options {
    out: String,
    inputs: Vec<String>,
    sample: f64,
    max: Option<usize>,
    threads: usize,
    seed: u64,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: String::new(),
        inputs: Vec::new(),
        sample: 1.0,
        max: None,
        threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        seed: 1,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            options.inputs.push(arg.clone());
            continue;
        }
        let value = args.next().ok_or(format!("{arg} needs a value"))?;
        let bad = || format!("{arg} cannot be {value}");
        match arg.as_str() {
            "--out" => options.out = value.clone(),
            "--sample" => options.sample = value.parse().map_err(|_| bad())?,
            "--max" => options.max = Some(value.parse().map_err(|_| bad())?),
            "--threads" => options.threads = value.parse::<usize>().map_err(|_| bad())?.max(2),
            "--seed" => options.seed = value.parse().map_err(|_| bad())?,
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if options.out.is_empty() || options.inputs.is_empty() {
        return Err("--out and at least one binpack are required".into());
    }
    if !(options.sample > 0.0 && options.sample <= 1.0) {
        return Err("--sample must lie in (0, 1]".into());
    }
    Ok(options)
}

/// The positions to train on, as `train --binpack` chooses them.
fn keep(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 3_000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

/// The entry as bullet's record. The binpack's score and result are from
/// the side to move's point of view; `ChessBoard::from_raw` takes them from
/// White's.
fn to_chess_board(entry: &TrainingDataEntry) -> ChessBoard {
    let pos = &entry.pos;
    let kind = |pt| {
        pos.pieces_bb_color(Color::White, pt).bits() | pos.pieces_bb_color(Color::Black, pt).bits()
    };
    let bitboards = [
        pos.pieces_bb(Color::White).bits(),
        pos.pieces_bb(Color::Black).bits(),
        kind(PieceType::Pawn),
        kind(PieceType::Knight),
        kind(PieceType::Bishop),
        kind(PieceType::Rook),
        kind(PieceType::Queen),
        kind(PieceType::King),
    ];
    let side = usize::from(pos.side_to_move().ordinal());
    let mut score = entry.score;
    let mut result = f32::from(1 + entry.result) / 2.0;
    if side == 1 {
        score = -score;
        result = 1.0 - result;
    }
    ChessBoard::from_raw(bitboards, side, score, result).expect("a binpack position converts")
}

/// What one decoding thread produced: kept positions by chunk index, and
/// the entries it read and the ones that passed the filter.
type Part = (Vec<(u64, Vec<ChessBoard>)>, u64, u64);

fn run(options: &Options) -> io::Result<()> {
    let start = Instant::now();
    let (sender, receiver) = mpsc::sync_channel::<(u64, Vec<u8>)>(2 * options.threads);
    let receiver = Mutex::new(receiver);
    let threshold = (options.sample * 2f64.powi(64)).min(u64::MAX as f64) as u64;
    let (parts, chunks) = std::thread::scope(|scope| -> io::Result<(Vec<Part>, u64)> {
        let workers: Vec<_> = (0..options.threads - 1)
            .map(|_| {
                let receiver = &receiver;
                scope.spawn(move || -> Part {
                    let mut out = Vec::new();
                    let (mut entries, mut passed) = (0u64, 0u64);
                    loop {
                        let next = receiver.lock().expect("the receiver lock").recv();
                        let Ok((index, chunk)) = next else { break };
                        let mut rng = SplitMix64::new(
                            options.seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                        );
                        let mut reader = ChunkReader::default();
                        let mut boards = Vec::new();
                        while reader.has_next(&chunk) {
                            let entry = reader.next(&chunk);
                            entries += 1;
                            if keep(&entry) {
                                passed += 1;
                                if options.sample >= 1.0 || rng.next_u64() < threshold {
                                    boards.push(to_chess_board(&entry));
                                }
                            }
                        }
                        out.push((index, boards));
                    }
                    (out, entries, passed)
                })
            })
            .collect();
        let mut index = 0u64;
        for path in &options.inputs {
            let mut file = BufReader::with_capacity(1 << 20, File::open(path)?);
            while let Some(chunk) = next_chunk(&mut file)? {
                if sender.send((index, chunk)).is_err() {
                    break;
                }
                index += 1;
            }
        }
        drop(sender);
        let parts = workers
            .into_iter()
            .map(|worker| worker.join().expect("a decoding thread panicked"))
            .collect();
        Ok((parts, index))
    })?;

    let entries: u64 = parts.iter().map(|part| part.1).sum();
    let passed: u64 = parts.iter().map(|part| part.2).sum();
    let mut by_chunk: Vec<(u64, Vec<ChessBoard>)> =
        parts.into_iter().flat_map(|part| part.0).collect();
    by_chunk.sort_unstable_by_key(|(index, _)| *index);
    let mut boards: Vec<ChessBoard> =
        Vec::with_capacity(by_chunk.iter().map(|(_, b)| b.len()).sum());
    for (_, part) in by_chunk {
        boards.extend(part);
    }
    let decoded = start.elapsed().as_secs_f64();

    let mut rng = SplitMix64::new(options.seed);
    for i in (1..boards.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        boards.swap(i, j);
    }
    if let Some(max) = options.max {
        boards.truncate(max);
    }
    let mut output = BufWriter::with_capacity(1 << 22, File::create(&options.out)?);
    ChessBoard::write_to_bin(&mut output, &boards)?;
    drop(output);

    eprintln!(
        "{chunks} chunks, {entries} positions; {passed} passed the filter ({:.1}%), {} written \
         (sample {}, max {}); decoded in {decoded:.0} s on {} threads ({:.1} M positions/s), \
         {:.0} s in all",
        100.0 * passed as f64 / entries.max(1) as f64,
        boards.len(),
        options.sample,
        options.max.map_or("none".into(), |max| max.to_string()),
        options.threads - 1,
        entries as f64 / decoded.max(1e-9) / 1e6,
        start.elapsed().as_secs_f64(),
    );
    Ok(())
}

/// The next chunk's payload, or `None` at the end of the file.
fn next_chunk(file: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut header = [0u8; 8];
    let mut filled = 0;
    while filled < header.len() {
        match file.read(&mut header[filled..])? {
            0 if filled == 0 => return Ok(None),
            0 => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "a chunk header cut short",
                ));
            }
            n => filled += n,
        }
    }
    if &header[..4] != b"BINP" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "a chunk without the BINP mark",
        ));
    }
    let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if size > 100 << 20 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "a chunk over 100 MiB",
        ));
    }
    let mut payload = vec![0u8; size];
    file.read_exact(&mut payload)?;
    Ok(Some(payload))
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
            eprintln!("binpack failed: {error}");
            ExitCode::FAILURE
        }
    }
}
