// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `binpack`: turns Stockfish-format binpacks, such as the Lc0 data of the
//! fast lineage, into a shuffled file of bullet's `ChessBoard` records, on
//! every core.
//!
//! ```text
//! binpack --out <file> [--noisy | --tree] [--sample <fraction>] [--part <i>/<n>] [--max <n>] [--threads <n>] [--seed <n>] [--clamp] [--augment] <binpack>...
//! binpack --stats [--threads <n>] <binpack>...
//! ```
//!
//! `train --binpack` decodes games on the way instead, which needs less disk
//! but some cores all the time; positions that no game led to take as much
//! room in a binpack as in a record.
//!
//! One thread reads the files chunk by chunk (see `packs.rs`), and the others
//! decode the chunks. The reader parses the chunk headers itself rather than through
//! sfbinpack's `read_chunk_into`, which seeks to the end of the file and
//! back before every chunk; through a buffered reader that discards the
//! buffer each time, and January 2025 alone has 6.6 million chunks. A
//! position is kept if it passes the same filter as `train --binpack`
//! (from ply 16 on, not in check, a score within 3,000 centipawns, played
//! on with a quiet move), and then with probability `--sample`. Each chunk
//! draws its random numbers from the seed and the chunk's index, and the
//! results are put back in chunk order, so the output depends only on the
//! input and the options, not on how the threads ran. The kept positions,
//! held in memory at 32 bytes each (and for a moment twice over, when the
//! threads' results are put together), are shuffled, cut to `--max` if
//! given, and written.
//!
//! The input `-` is what comes in through a pipe, so that a month can be
//! converted while it is downloaded, without room for it on the disk. The
//! bytes read are printed, to compare with the file's size.
//!
//! `--part <i>/<n>` takes only every n-th chunk, from the i-th on: a month
//! of Lc0 data too large for the memory becomes n shuffled files, each
//! spread over the whole month, which `train` mixes (`mixed.rs`).
//!
//! `--noisy` keeps the other positions out of check: those played on with a
//! capture, a promotion, castling or en passant. A search asks for the
//! evaluation of such positions as well, and a network trained without them
//! judges them far worse. In a file of their own, `train` can mix them with
//! the quiet ones.
//!
//! `--tree` reads positions that a search met, not a game (such as the sets
//! sf-searchtree and t80-randmove, scored by an Lc0 network): it keeps all
//! but those in check. They have no result; each gets one drawn at random
//! with the mean the network expects, which follows from the score (see
//! `expected.rs`). `train --scored` trains on that mean instead.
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
use sfbinpack::chess::{color::Color, piecetype::PieceType};
use sfbinpack::{ChunkReader, TrainingDataEntry};

mod board;
mod expected;
mod filter;
mod packs;
mod symmetry;

use filter::{DECISIVE, Verdict, verdict};
use packs::{HEADER, payload, random_symmetry, to_chess_board};

const USAGE: &str = "usage: binpack (--out <file> | --stats) [--noisy | --tree] [--sample <fraction>] [--part <i>/<n>] [--max <n>] [--threads <n>] [--seed <n>] [--clamp] [--augment] <binpack>...";

struct Options {
    out: String,
    inputs: Vec<String>,
    sample: f64,
    /// Of every `part.1` chunks, only number `part.0`, from 0.
    part: (u64, u64),
    max: Option<usize>,
    threads: usize,
    seed: u64,
    noisy: bool,
    tree: bool,
    clamp: bool,
    augment: bool,
    stats: bool,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: String::new(),
        inputs: Vec::new(),
        sample: 1.0,
        part: (0, 1),
        max: None,
        threads: std::thread::available_parallelism().map_or(4, |n| n.get()),
        seed: 1,
        noisy: false,
        tree: false,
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
            "--noisy" => {
                options.noisy = true;
                continue;
            }
            "--tree" => {
                options.tree = true;
                continue;
            }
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
            "--part" => {
                let (part, parts) = value.split_once('/').ok_or_else(bad)?;
                let part: u64 = part.parse().map_err(|_| bad())?;
                let parts: u64 = parts.parse().map_err(|_| bad())?;
                if !(1..=parts).contains(&part) {
                    return Err(bad());
                }
                options.part = (part - 1, parts);
            }
            "--max" => options.max = Some(value.parse().map_err(|_| bad())?),
            "--threads" => options.threads = value.parse::<usize>().map_err(|_| bad())?.max(2),
            "--seed" => options.seed = value.parse().map_err(|_| bad())?,
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if options.inputs.is_empty() || options.out.is_empty() != options.stats {
        return Err("give at least one binpack, and either --out or --stats".into());
    }
    if options.noisy && options.tree {
        return Err("--noisy and --tree exclude each other".into());
    }
    if !(options.sample > 0.0 && options.sample <= 1.0) {
        return Err("--sample must lie in (0, 1]".into());
    }
    Ok(options)
}

/// Counts for `--stats`.
#[derive(Clone, Default)]
struct Stats {
    /// By output bucket of eight, the positions of each verdict, in the
    /// order of [`Verdict`].
    by_bucket: [[u64; 6]; 8],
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
            "output bucket (pieces)      kept       early       check       noisy    decisive    left out   decisive share of trainable"
        );
        for (bucket, counts) in self.by_bucket.iter().enumerate() {
            let low = 2 + 4 * bucket;
            let trainable = counts[0] + counts[4];
            println!(
                "{bucket} ({low:>2}-{:>2}) {:>14} {:>11} {:>11} {:>11} {:>11} {:>11} {:>10.2}%",
                (low + 3).min(32),
                counts[0],
                counts[1],
                counts[2],
                counts[3],
                counts[4],
                counts[5],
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

/// A result (1, 0 or -1) for a position without a game, scored `score` for
/// the side to move: one of the two nearest its expectation, drawn so that the
/// mean is right.
fn drawn_result(score: i16, expected: &[f64], rng: &mut SplitMix64) -> i16 {
    let points = expected[usize::from(score.unsigned_abs().min(i16::MAX as u16))];
    let points = if score < 0 { 2.0 - points } else { points };
    let chance = points - points.floor();
    let more = ((rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64) < chance;
    points.floor() as i16 + i16::from(more) - 1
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
    let expected = expected::doubled_points();
    let mut bytes = 0;
    let (parts, chunks) = std::thread::scope(|scope| -> io::Result<(Vec<Part>, u64)> {
        let workers: Vec<_> = (0..options.threads - 1)
            .map(|_| {
                let (receiver, expected) = (&receiver, &expected);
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
                            let mut entry = reader.next(&chunk);
                            entries += 1;
                            let verdict = verdict(&entry);
                            if options.stats {
                                stats.add(&entry, verdict);
                                continue;
                            }
                            let decisive = entry.score.unsigned_abs() > DECISIVE.unsigned_abs();
                            let keep = if options.noisy {
                                verdict == Verdict::Noisy && (options.clamp || !decisive)
                            } else if options.tree {
                                !matches!(verdict, Verdict::Check | Verdict::LeftOut)
                            } else {
                                verdict == Verdict::Kept
                                    || (options.clamp && verdict == Verdict::Decisive)
                            };
                            if keep {
                                passed += 1;
                                if options.sample >= 1.0 || rng.next_u64() < threshold {
                                    let transform = if options.augment {
                                        random_symmetry(&entry, &mut rng)
                                    } else {
                                        0
                                    };
                                    if options.tree {
                                        entry.result =
                                            drawn_result(entry.score, expected, &mut rng);
                                    }
                                    boards.push(to_chess_board(&entry, transform));
                                }
                            }
                        }
                        boards.shrink_to_fit();
                        out.push((index, boards));
                    }
                    (out, entries, passed, stats)
                })
            })
            .collect();
        let (part, parts) = options.part;
        let (mut index, mut taken) = (0u64, 0);
        for path in &options.inputs {
            let input: Box<dyn Read> = if path == "-" {
                Box::new(io::stdin())
            } else {
                Box::new(File::open(path)?)
            };
            let mut file = BufReader::with_capacity(1 << 20, input);
            while let Some(chunk) = next_chunk(&mut file)? {
                bytes += 8 + chunk.len();
                if index % parts == part {
                    taken += 1;
                    if sender.send((index, chunk)).is_err() {
                        break;
                    }
                }
                index += 1;
            }
        }
        drop(sender);
        let parts = workers
            .into_iter()
            .map(|worker| worker.join().expect("a decoding thread panicked"))
            .collect();
        Ok((parts, taken))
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
        "{chunks} chunks of {bytes} bytes read, {entries} positions; {passed} passed the filter ({:.1}%), {} written \
         (sample {}, max {}, noisy {}, clamp {}, augment {}); decoded in {decoded:.0} s on {} threads ({:.1} M positions/s), \
         {:.0} s in all",
        100.0 * passed as f64 / entries.max(1) as f64,
        boards.len(),
        options.sample,
        options.max.map_or("none".into(), |max| max.to_string()),
        if options.noisy {
            "only"
        } else if options.tree {
            "kept (search samples)"
        } else {
            "left out"
        },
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
    let mut header = [0u8; HEADER];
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
    let mut chunk = vec![0u8; payload(header)?];
    file.read_exact(&mut chunk)?;
    Ok(Some(chunk))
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

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::{Color as Side, PieceKind, Position};

    /// The record `convert` makes of `position`, with White's score and result.
    fn as_game_record(position: &Position, score: i16, result: f32, transform: u8) -> ChessBoard {
        let mut kinds = [0u64; 6];
        for kind in PieceKind::ALL {
            kinds[kind.index()] = position.by_kind(kind).0;
        }
        let colours = [
            position.by_color(Side::White).0,
            position.by_color(Side::Black).0,
        ];
        board::record(
            colours,
            kinds,
            position.side_to_move().index(),
            score,
            result,
            transform,
        )
    }

    #[test]
    fn results_are_drawn_with_the_expected_mean() {
        let expected = expected::doubled_points();
        let mut rng = SplitMix64::new(5);
        for score in [i16::MIN, -3_000, -331, -40, 0, 1, 120, 331, 700, i16::MAX] {
            let draws = 200_000;
            let total: i64 = (0..draws)
                .map(|_| i64::from(drawn_result(score, &expected, &mut rng)))
                .sum();
            let size = usize::from(score.unsigned_abs().min(i16::MAX as u16));
            let q = (expected[size] - 1.0) * f64::from(score.signum());
            let mean = total as f64 / f64::from(draws);
            assert!((mean - q).abs() < 0.006, "{score}: {mean}, not {q}");
        }
    }

    #[test]
    fn binpack_entries_convert_as_game_records_do() {
        // Positions of random games, given as binpack entries scored and
        // decided for the side to move, become the records `convert` makes
        // of them scored and decided for White, under every symmetry.
        let mut rng = SplitMix64::new(7);
        let mut checked = 0;
        for _ in 0..40 {
            let mut position = Position::startpos();
            for _ in 0..80 {
                let moves = position.legal_moves();
                if moves.is_empty() {
                    break;
                }
                position.play(moves[rng.below(moves.len() as u64) as usize]);
                let score = rng.below(8_001) as i16 - 4_000;
                let result = rng.below(3) as i16 - 1;
                let pos =
                    sfbinpack::chess::position::Position::from_fen(&position.to_fen()).unwrap();
                let entry = TrainingDataEntry {
                    pos,
                    mv: Default::default(),
                    score,
                    ply: 20,
                    result,
                };
                let clamped = score.clamp(-DECISIVE, DECISIVE);
                let (white_score, white_result) = match position.side_to_move() {
                    Side::White => (clamped, f32::from(1 + result) / 2.0),
                    Side::Black => (-clamped, f32::from(1 - result) / 2.0),
                };
                for transform in 0..8 {
                    let record = to_chess_board(&entry, transform);
                    assert_eq!(
                        record,
                        as_game_record(&position, white_score, white_result, transform)
                    );
                    checked += 1;
                }
            }
        }
        assert!(checked > 20_000, "{checked} records");
    }

    #[test]
    fn parts_share_out_the_chunks() {
        // Seven chunks of ten positions, told apart by their scores.
        let folder = std::env::temp_dir().join(format!("ferrook-parts-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = |name: &str| folder.join(name).to_str().unwrap().to_owned();
        let square = |name| sfbinpack::chess::coords::Square::from_string(name).unwrap();
        let mut file = Vec::new();
        for chunk in 0..7 {
            let mut writer = sfbinpack::CompressedTrainingDataEntryWriter::new_in_memory().unwrap();
            for score in 10 * chunk..10 * chunk + 10 {
                let fen = "k7/8/8/8/8/8/8/K6R w - - 0 20";
                writer
                    .write_entry(&TrainingDataEntry {
                        pos: sfbinpack::chess::position::Position::from_fen(fen).unwrap(),
                        mv: sfbinpack::chess::r#move::Move::normal(square("h1"), square("h2")),
                        score,
                        ply: 40,
                        result: 0,
                    })
                    .unwrap();
            }
            file.extend(writer.into_bytes().unwrap());
        }
        std::fs::write(path("in"), file).unwrap();
        let scores = |part: &str| {
            let args = [
                "--out",
                &path("out"),
                "--threads",
                "3",
                "--part",
                part,
                &path("in"),
            ];
            run(&parse(&args.map(String::from)).unwrap()).unwrap();
            let mut scores: Vec<i16> = std::fs::read(path("out"))
                .unwrap()
                .chunks(size_of::<ChessBoard>())
                .map(|record| i16::from_le_bytes([record[24], record[25]]))
                .collect();
            scores.sort_unstable();
            scores
        };
        assert_eq!(scores("1/1"), (0..70).collect::<Vec<_>>());
        let chunks = |numbers: &[i16]| -> Vec<i16> {
            numbers.iter().flat_map(|n| 10 * n..10 * n + 10).collect()
        };
        assert_eq!(scores("1/3"), chunks(&[0, 3, 6]));
        assert_eq!(scores("2/3"), chunks(&[1, 4]));
        assert_eq!(scores("3/3"), chunks(&[2, 5]));
        for part in ["0/2", "3/2", "1", "a/b"] {
            assert!(parse(&["--out", "x", "--part", part, "y"].map(String::from)).is_err());
        }
        std::fs::remove_dir_all(folder).unwrap();
    }
}
