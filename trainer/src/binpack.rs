// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `binpack`: turns Stockfish-format binpacks, such as the Lc0 data of the
//! fast lineage, into a shuffled file of bullet's `ChessBoard` records, on
//! every core.
//!
//! ```text
//! binpack --out <file> [--sample <fraction>] [--max <n>] [--threads <n>] [--seed <n>] [--clamp] [--augment] <binpack>...
//! binpack --stats [--threads <n>] <binpack>...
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
//!
//! `--clamp` keeps the positions the filter drops only for their score
//! (beyond 3,000 centipawns), with the score clamped to ±3,000: nearly
//! bare endings are scored that high, and without them a network has few
//! examples of them. Clamping hardly changes the training target, since
//! `sigmoid(3000 / 400)` is already 0.9994.
//!
//! `--augment` turns each kept position without pawns or castling rights
//! by one of the board's eight symmetries, chosen at random, as `convert
//! --augment` does (see `symmetry.rs`).
//!
//! `--stats` writes no file: it counts the positions by output bucket (the
//! number of pieces, kings included, less two, over four) and by the
//! filter's verdict, and, among the quiet positions of at most nine pieces,
//! those with a king on its own first rank, kept or dropped for their score.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read};
use std::process::ExitCode;
use std::sync::{Mutex, mpsc};
use std::time::Instant;

use bulletformat::{BulletFormat, ChessBoard};
use ferrook_core::rng::SplitMix64;
use sfbinpack::chess::{color::Color, r#move::MoveType, piecetype::PieceType};
use sfbinpack::{ChunkReader, TrainingDataEntry};

mod symmetry;

const USAGE: &str = "usage: binpack (--out <file> | --stats) [--sample <fraction>] [--max <n>] [--threads <n>] [--seed <n>] [--clamp] [--augment] <binpack>...";

struct Options {
    out: String,
    inputs: Vec<String>,
    sample: f64,
    max: Option<usize>,
    threads: usize,
    seed: u64,
    clamp: bool,
    augment: bool,
    stats: bool,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: String::new(),
        inputs: Vec::new(),
        sample: 1.0,
        max: None,
        threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        seed: 1,
        clamp: false,
        augment: false,
        stats: false,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            options.inputs.push(arg.clone());
            continue;
        }
        match arg.as_str() {
            "--clamp" => {
                options.clamp = true;
                continue;
            }
            "--augment" => {
                options.augment = true;
                continue;
            }
            "--stats" => {
                options.stats = true;
                continue;
            }
            _ => {}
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
    if options.inputs.is_empty() || options.out.is_empty() != options.stats {
        return Err("give at least one binpack, and either --out or --stats".into());
    }
    if !(options.sample > 0.0 && options.sample <= 1.0) {
        return Err("--sample must lie in (0, 1]".into());
    }
    Ok(options)
}

/// The score beyond which the filter drops a position, and to which
/// `--clamp` clamps it instead.
const DECISIVE: i16 = 3_000;

/// The filter's verdict on a position, as `train --binpack` chooses: one
/// reason for each dropped position, the score's last, so that `Decisive`
/// counts only positions dropped for their score alone.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Verdict {
    Kept,
    /// Before ply 16.
    Early,
    /// The side to move is in check.
    Check,
    /// Played on with a capture, a promotion, castling or en passant.
    Noisy,
    /// Scored beyond 3,000 centipawns.
    Decisive,
}

fn verdict(entry: &TrainingDataEntry) -> Verdict {
    if entry.ply < 16 {
        Verdict::Early
    } else if entry.pos.is_checked(entry.pos.side_to_move()) {
        Verdict::Check
    } else if entry.mv.mtype() != MoveType::Normal
        || entry.pos.piece_at(entry.mv.to()).piece_type() != PieceType::None
    {
        Verdict::Noisy
    } else if entry.score.unsigned_abs() > DECISIVE.unsigned_abs() {
        Verdict::Decisive
    } else {
        Verdict::Kept
    }
}

/// Counts for `--stats`.
#[derive(Clone, Default)]
struct Stats {
    /// By output bucket of eight, the positions of each verdict, in the
    /// order of [`Verdict`].
    by_bucket: [[u64; 5]; 8],
    /// Quiet positions from ply 16 on, not in check, of at most nine
    /// pieces: [no king on its own first rank, a king on it] by [kept,
    /// dropped for its score].
    sparse: [[u64; 2]; 2],
}

impl Stats {
    fn add(&mut self, entry: &TrainingDataEntry, verdict: Verdict) {
        let pieces = entry.pos.occupied().bits().count_ones();
        let bucket = (pieces.saturating_sub(2) / 4).min(7) as usize;
        self.by_bucket[bucket][verdict as usize] += 1;
        if pieces <= 9 && matches!(verdict, Verdict::Kept | Verdict::Decisive) {
            let white = entry
                .pos
                .pieces_bb_color(Color::White, PieceType::King)
                .bits();
            let black = entry
                .pos
                .pieces_bb_color(Color::Black, PieceType::King)
                .bits();
            let home = (white & 0xFF != 0) || (black & 0xFF00_0000_0000_0000 != 0);
            self.sparse[usize::from(home)][usize::from(verdict == Verdict::Decisive)] += 1;
        }
    }

    fn merge(&mut self, other: &Stats) {
        for (mine, theirs) in self.by_bucket.iter_mut().zip(&other.by_bucket) {
            for (a, b) in mine.iter_mut().zip(theirs) {
                *a += b;
            }
        }
        for (mine, theirs) in self.sparse.iter_mut().zip(&other.sparse) {
            for (a, b) in mine.iter_mut().zip(theirs) {
                *a += b;
            }
        }
    }

    fn print(&self) {
        println!(
            "output bucket (pieces)      kept       early       check       noisy    decisive   decisive share of trainable"
        );
        for (bucket, counts) in self.by_bucket.iter().enumerate() {
            let low = 2 + 4 * bucket;
            let trainable = counts[0] + counts[4];
            println!(
                "{bucket} ({low:>2}-{:>2}) {:>14} {:>11} {:>11} {:>11} {:>11} {:>10.2}%",
                (low + 3).min(32),
                counts[0],
                counts[1],
                counts[2],
                counts[3],
                counts[4],
                100.0 * counts[4] as f64 / trainable.max(1) as f64
            );
        }
        println!("trainable positions of at most nine pieces (quiet, not in check, from ply 16):");
        for (home, label) in [
            "no king on its own first rank",
            "a king on its own first rank",
        ]
        .iter()
        .enumerate()
        {
            let [kept, dropped] = self.sparse[home];
            println!(
                "  {label}: {kept} kept, {dropped} dropped for their score ({:.1}% dropped)",
                100.0 * dropped as f64 / (kept + dropped).max(1) as f64
            );
        }
    }
}

/// The entry as bullet's record, its score clamped to ±3,000 (which changes
/// only the positions `--clamp` keeps). The binpack's score and result are
/// from the side to move's point of view; `ChessBoard::from_raw` takes them
/// from White's. Converted as bullet_lib's binpack loader converts entries
/// (bullet, MIT licence, by Jamie Whiting), with the clamp and the board's
/// symmetry added.
fn to_chess_board(entry: &TrainingDataEntry, transform: u8) -> ChessBoard {
    let pos = &entry.pos;
    let kind = |pt| {
        pos.pieces_bb_color(Color::White, pt).bits() | pos.pieces_bb_color(Color::Black, pt).bits()
    };
    let mut bitboards = [
        pos.pieces_bb(Color::White).bits(),
        pos.pieces_bb(Color::Black).bits(),
        kind(PieceType::Pawn),
        kind(PieceType::Knight),
        kind(PieceType::Bishop),
        kind(PieceType::Rook),
        kind(PieceType::Queen),
        kind(PieceType::King),
    ];
    for bits in &mut bitboards {
        *bits = symmetry::bitboard(*bits, transform);
    }
    let side = usize::from(pos.side_to_move().ordinal());
    let mut score = entry.score.clamp(-DECISIVE, DECISIVE);
    let mut result = f32::from(1 + entry.result) / 2.0;
    if side == 1 {
        score = -score;
        result = 1.0 - result;
    }
    ChessBoard::from_raw(bitboards, side, score, result).expect("a binpack position converts")
}

/// What one decoding thread produced: kept positions by chunk index, the
/// entries it read and the ones that passed the filter, and its counts for
/// `--stats`.
type Part = (Vec<(u64, Vec<ChessBoard>)>, u64, u64, Stats);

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
                    let mut stats = Stats::default();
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
                            let verdict = verdict(&entry);
                            if options.stats {
                                stats.add(&entry, verdict);
                                continue;
                            }
                            let keep = verdict == Verdict::Kept
                                || (options.clamp && verdict == Verdict::Decisive);
                            if keep {
                                passed += 1;
                                if options.sample >= 1.0 || rng.next_u64() < threshold {
                                    let pawns = entry
                                        .pos
                                        .pieces_bb_color(Color::White, PieceType::Pawn)
                                        .bits()
                                        | entry
                                            .pos
                                            .pieces_bb_color(Color::Black, PieceType::Pawn)
                                            .bits();
                                    let transform = if options.augment
                                        && pawns == 0
                                        && entry.pos.castling_rights().count_ones() == 0
                                    {
                                        (rng.next_u64() % 8) as u8
                                    } else {
                                        0
                                    };
                                    boards.push(to_chess_board(&entry, transform));
                                }
                            }
                        }
                        out.push((index, boards));
                    }
                    (out, entries, passed, stats)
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
    if options.stats {
        let mut stats = Stats::default();
        for part in &parts {
            stats.merge(&part.3);
        }
        eprintln!(
            "{chunks} chunks, {entries} positions, counted in {:.0} s",
            start.elapsed().as_secs_f64()
        );
        stats.print();
        return Ok(());
    }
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
         (sample {}, max {}, clamp {}, augment {}); decoded in {decoded:.0} s on {} threads ({:.1} M positions/s), \
         {:.0} s in all",
        100.0 * passed as f64 / entries.max(1) as f64,
        boards.len(),
        options.sample,
        options.max.map_or("none".into(), |max| max.to_string()),
        if options.clamp { "on" } else { "off" },
        if options.augment { "on" } else { "off" },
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
