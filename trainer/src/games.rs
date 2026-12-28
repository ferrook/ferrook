// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Reading Ferrook's game records as training positions, shared by
//! `convert`, `pool` and `train --games`.
//!
//! Every position of every game is replayed, each move checked for
//! legality, and kept unless:
//! - the side to move is in check;
//! - the move played from it captures or promotes, since the score of such
//!   a position rests on the exchange in progress rather than on the
//!   position itself;
//! - its score lies beyond [`Keep::max_score`] centipawns for either side,
//!   which also drops every mate score.
//!
//! With [`Keep::augment`], each kept position without pawns or castling
//! rights is turned by one of the board's eight symmetries, chosen at random
//! (see `symmetry.rs`), so that rare king squares of bare endings are spread
//! over the king buckets.

use std::fs::File;
use std::io::{self, BufReader, Read};

use bulletformat::ChessBoard;
use ferrook_core::record::{GameRecord, GameResult};
use ferrook_core::rng::SplitMix64;
use ferrook_core::{Color, PieceKind, Position};

use crate::board;

/// Which positions to keep, and how.
#[derive(Clone)]
pub struct Keep {
    pub max_score: i32,
    pub augment: bool,
    /// How many plies of each game count, from its start.
    pub first: usize,
}

/// Why positions were left out.
#[derive(Clone, Default)]
pub struct Counts {
    pub games: u64,
    pub positions: u64,
    pub in_check: u64,
    pub noisy: u64,
    pub extreme: u64,
    pub kept: u64,
    /// Kept positions turned by a symmetry other than the identity.
    pub turned: u64,
    /// Games won by White, drawn, won by Black.
    pub results: [u64; 3],
}

/// The position as bullet's record: bitboards White, Black, pawns, knights,
/// bishops, rooks, queens, kings, each turned by the symmetry numbered
/// `transform` (0 for none); `score` from White's point of view.
pub fn to_chess_board(
    position: &Position,
    white_score: i16,
    white_result: f32,
    transform: u8,
) -> ChessBoard {
    let mut kinds = [0u64; 6];
    for kind in PieceKind::ALL {
        kinds[kind.index()] = position.by_kind(kind).0;
    }
    let colours = [
        position.by_color(Color::White).0,
        position.by_color(Color::Black).0,
    ];
    let side = position.side_to_move().index();
    board::record(colours, kinds, side, white_score, white_result, transform)
}

impl Counts {
    /// Adds another thread's counts to these.
    #[allow(dead_code)] // Only `pool` counts on several threads.
    pub fn add(&mut self, other: &Counts) {
        self.games += other.games;
        self.positions += other.positions;
        self.in_check += other.in_check;
        self.noisy += other.noisy;
        self.extreme += other.extreme;
        self.kept += other.kept;
        self.turned += other.turned;
        for (total, count) in self.results.iter_mut().zip(other.results) {
            *total += count;
        }
    }

    /// The counts in one line; positions scored beyond `max_score` were left
    /// out.
    #[allow(dead_code)] // `train` counts none.
    pub fn summary(&self, max_score: i32) -> String {
        let share = |n: u64| 100.0 * n as f64 / self.positions.max(1) as f64;
        format!(
            "{} games (White won {}, drew {}, Black won {}), {} positions: kept {} ({:.1}%), \
             in check {} ({:.1}%), capture or promotion {} ({:.1}%), beyond {max_score} cp {} \
             ({:.1}%); turned by a symmetry {}",
            self.games,
            self.results[0],
            self.results[1],
            self.results[2],
            self.positions,
            self.kept,
            share(self.kept),
            self.in_check,
            share(self.in_check),
            self.noisy,
            share(self.noisy),
            self.extreme,
            share(self.extreme),
            self.turned,
        )
    }
}

/// Reads the game file `input` and calls `keep` with each position worth
/// training on, in the games' order; `turns` chooses the symmetries. A file
/// cut short, for example while it was still being written, is read up to
/// its last whole game.
#[allow(dead_code)] // `train` reads its files a stretch at a time.
pub fn read(
    input: &str,
    rules: &Keep,
    turns: &mut SplitMix64,
    counts: &mut Counts,
    mut keep: impl FnMut(ChessBoard),
) -> io::Result<()> {
    let mut reader = BufReader::new(File::open(input)?);
    replay(&mut reader, input, rules, turns, counts, |board, _| {
        keep(board);
    });
    Ok(())
}

/// Does the work of [`read`] for the games in `reader`, which come from the
/// file `input`, and lends `keep` the generator that chooses the symmetries.
pub fn replay(
    reader: &mut impl Read,
    input: &str,
    rules: &Keep,
    turns: &mut SplitMix64,
    counts: &mut Counts,
    mut keep: impl FnMut(ChessBoard, &mut SplitMix64),
) {
    let before = counts.games;
    loop {
        let record = match GameRecord::read_from(reader) {
            Ok(Some(record)) => record,
            Ok(None) => break,
            Err(error) => {
                // A file cut short while it was written, for example.
                let games = counts.games - before;
                eprintln!("{input}: stopped after {games} games: {error}");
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
        for (position, mv, score) in positions.into_iter().take(rules.first) {
            counts.positions += 1;
            if position.in_check() {
                counts.in_check += 1;
            } else if mv.is_capture() || mv.promotion().is_some() {
                counts.noisy += 1;
            } else if i32::from(score).abs() > rules.max_score {
                counts.extreme += 1;
            } else {
                let white_score = match position.side_to_move() {
                    Color::White => score,
                    Color::Black => -score,
                };
                let transform = if rules.augment
                    && position.by_kind(PieceKind::Pawn).is_empty()
                    && position.castling_rights().is_empty()
                {
                    (turns.next_u64() % 8) as u8
                } else {
                    0
                };
                counts.turned += u64::from(transform != 0);
                let board = to_chess_board(&position, white_score, white_result, transform);
                keep(board, turns);
                counts.kept += 1;
            }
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
