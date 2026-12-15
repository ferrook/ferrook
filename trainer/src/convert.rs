// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `convert`: turns the game records of `ferrook datagen` into a file of
//! bullet's `ChessBoard` records ("bulletformat", 32 bytes a position), in
//! random order, ready for bullet's sequential loader.
//!
//! ```text
//! convert --out <file> [--seed <n>] [--max-score <cp>] [--augment] <games file>...
//! ```
//!
//! Every position of every game is replayed, each move checked for
//! legality, and kept unless:
//! - the side to move is in check;
//! - the move played from it captures or promotes, since the score of such
//!   a position rests on the exchange in progress rather than on the
//!   position itself;
//! - its score lies beyond `--max-score` centipawns (default 3,000) for
//!   either side, which also drops every mate score.
//!
//! `--augment` turns each kept position without pawns or castling rights
//! by one of the board's eight symmetries, chosen at random (see
//! `symmetry.rs`), so that rare king squares of bare endings are spread
//! over the king buckets.
//!
//! The kept positions are shuffled with a Fisher–Yates shuffle driven by
//! `--seed`, so the output depends only on the input and the options. They
//! are held in memory: 32 bytes a position, 3.2 GB for 100 million.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::process::ExitCode;

use bulletformat::{BulletFormat, ChessBoard};
use ferrook_core::record::{GameRecord, GameResult};
use ferrook_core::rng::SplitMix64;
use ferrook_core::{Color, PieceKind, Position};

mod symmetry;

const USAGE: &str =
    "usage: convert --out <file> [--seed <n>] [--max-score <cp>] [--augment] <games file>...";

struct Options {
    out: String,
    seed: u64,
    max_score: i32,
    augment: bool,
    inputs: Vec<String>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: String::new(),
        seed: 1,
        max_score: 3_000,
        augment: false,
        inputs: Vec::new(),
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--out" => options.out = value()?.clone(),
            "--seed" => options.seed = value()?.parse().map_err(|_| "--seed needs a number")?,
            "--augment" => options.augment = true,
            "--max-score" => {
                options.max_score = value()?.parse().map_err(|_| "--max-score needs a number")?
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

/// Why positions were left out.
#[derive(Default)]
struct Counts {
    games: u64,
    positions: u64,
    in_check: u64,
    noisy: u64,
    extreme: u64,
    kept: u64,
    /// Kept positions turned by a symmetry other than the identity.
    turned: u64,
    /// Games won by White, drawn, won by Black.
    results: [u64; 3],
}

/// The position as bullet's record: bitboards White, Black, pawns, knights,
/// bishops, rooks, queens, kings, each turned by the symmetry numbered
/// `transform` (0 for none); `score` from White's point of view.
fn to_chess_board(
    position: &Position,
    white_score: i16,
    white_result: f32,
    transform: u8,
) -> ChessBoard {
    let mut bitboards = [0u64; 8];
    bitboards[0] = position.by_color(Color::White).0;
    bitboards[1] = position.by_color(Color::Black).0;
    for kind in PieceKind::ALL {
        bitboards[2 + kind.index()] = position.by_kind(kind).0;
    }
    for bits in &mut bitboards {
        *bits = symmetry::bitboard(*bits, transform);
    }
    let side = position.side_to_move().index();
    ChessBoard::from_raw(bitboards, side, white_score, white_result)
        .expect("a legal position converts")
}

fn convert(options: &Options) -> std::io::Result<()> {
    let mut counts = Counts::default();
    let mut boards = Vec::new();
    // A stream of its own, so that --augment leaves the shuffle as it was.
    let mut turns = SplitMix64::new(options.seed ^ 0x5DEE_CE66_D1CE_4E5B);
    for input in &options.inputs {
        let mut reader = BufReader::new(File::open(input)?);
        loop {
            let record = match GameRecord::read_from(&mut reader) {
                Ok(Some(record)) => record,
                Ok(None) => break,
                Err(error) => {
                    // A file cut short while it was written, for example.
                    eprintln!("{input}: stopped after {} games: {error}", counts.games);
                    break;
                }
            };
            let positions = match record.positions() {
                Ok(positions) => positions,
                Err(error) => {
                    eprintln!("{input}: skipped a game: {error}");
                    continue;
                }
            };
            counts.games += 1;
            let white_result = record.result.for_white();
            counts.results[match record.result {
                GameResult::WhiteWins => 0,
                GameResult::Draw => 1,
                GameResult::BlackWins => 2,
            }] += 1;
            for (position, mv, score) in positions {
                counts.positions += 1;
                if position.in_check() {
                    counts.in_check += 1;
                } else if mv.is_capture() || mv.promotion().is_some() {
                    counts.noisy += 1;
                } else if i32::from(score).abs() > options.max_score {
                    counts.extreme += 1;
                } else {
                    let white_score = match position.side_to_move() {
                        Color::White => score,
                        Color::Black => -score,
                    };
                    let transform = if options.augment
                        && position.by_kind(PieceKind::Pawn).is_empty()
                        && position.castling_rights().is_empty()
                    {
                        (turns.next_u64() % 8) as u8
                    } else {
                        0
                    };
                    counts.turned += u64::from(transform != 0);
                    boards.push(to_chess_board(
                        &position,
                        white_score,
                        white_result,
                        transform,
                    ));
                    counts.kept += 1;
                }
            }
        }
    }

    let mut rng = SplitMix64::new(options.seed);
    for i in (1..boards.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        boards.swap(i, j);
    }
    let mut output = BufWriter::new(File::create(&options.out)?);
    ChessBoard::write_to_bin(&mut output, &boards)?;

    let share = |n: u64| 100.0 * n as f64 / counts.positions.max(1) as f64;
    eprintln!(
        "{} games (White won {}, drew {}, Black won {}), {} positions: kept {} ({:.1}%), \
         in check {} ({:.1}%), capture or promotion {} ({:.1}%), beyond {} cp {} ({:.1}%); \
         turned by a symmetry {}",
        counts.games,
        counts.results[0],
        counts.results[1],
        counts.results[2],
        counts.positions,
        counts.kept,
        share(counts.kept),
        counts.in_check,
        share(counts.in_check),
        counts.noisy,
        share(counts.noisy),
        options.max_score,
        counts.extreme,
        share(counts.extreme),
        counts.turned,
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
    match convert(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("convert failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bullet stores a record from the side to move's point of view: the
    /// board flipped and the colours swapped when Black is to move.
    #[test]
    fn records_are_relative_to_the_side_to_move() {
        let white = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1").unwrap();
        let black = Position::from_fen("4k3/4p3/8/8/8/8/8/4K3 b - - 0 1").unwrap();
        // The same position for the side to move, so the same record.
        let a = to_chess_board(&white, 50, 1.0, 0);
        let b = to_chess_board(&black, -50, 0.0, 0);
        assert_eq!(a, b);
        assert_eq!(a.score, 50);
        assert_eq!(a.result, 2);
        // Our king on e1, theirs on e8 seen from their side, e1 too.
        assert_eq!((a.ksq, a.opp_ksq), (4, 4));
    }

    /// A bare ending turned by each symmetry keeps its pieces, side to move,
    /// score and result, and its kings reach other squares.
    #[test]
    fn symmetries_turn_the_whole_board() {
        let position = Position::from_fen("4k3/8/8/3q4/8/8/8/2R1K3 b - - 0 1").unwrap();
        let plain = to_chess_board(&position, -300, 1.0, 0);
        let mut kings = std::collections::HashSet::new();
        for transform in 0..8 {
            let turned = to_chess_board(&position, -300, 1.0, transform);
            assert_eq!(turned.occ.count_ones(), plain.occ.count_ones());
            assert_eq!((turned.score, turned.result), (plain.score, plain.result));
            kings.insert((turned.ksq, turned.opp_ksq));
        }
        assert_eq!(kings.len(), 8);
    }
}
