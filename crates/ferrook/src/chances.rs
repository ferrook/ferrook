// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What a score is worth: how often Ferrook wins with it, and the
//! centipawns it is shown as.
//!
//! The network's units have no meaning outside the engine, so a GUI gets
//! scores in which 100 centipawns win every second game. With `x` the score
//! and `m` the points on the board (a pawn 1, a knight or a bishop 3, a rook
//! 5, a queen 9, both sides together), the side to move wins with
//! probability
//!
//! ```text
//! 1 / (1 + exp((even(m) - x) / spread(m)))
//! ```
//!
//! and loses with the same for `-x`; the rest are draws. The fewer points are
//! left, the more it takes to win, so both parameters fall with `m`, as a
//! constant and a term over `m`. They were fitted to the 802,414 scored moves
//! of 5,609 games at 40 seconds and 0.4 a move between versions of Ferrook,
//! both sides' moves, so that neither side's strength counts, and without
//! endings of at most five men that have no pawns: a rule plays most of those.
//! The logistic form, and showing 1.00 where a win is as likely as not, come
//! from the documentation of Stockfish's WDL model
//! (<https://github.com/official-stockfish/WDL_model>).

use ferrook_core::{PieceKind, Position};

use crate::eval::Score;
use crate::tablebase;

/// The points on the board, both sides together: 78 at the start.
pub fn points(position: &Position) -> u32 {
    let worth = |kind| match kind {
        PieceKind::Pawn => 1,
        PieceKind::Knight | PieceKind::Bishop => 3,
        PieceKind::Rook => 5,
        PieceKind::Queen => 9,
        PieceKind::King => 0,
    };
    PieceKind::ALL
        .iter()
        .map(|&kind| worth(kind) * position.by_kind(kind).count())
        .sum()
}

/// The score that wins every second game with `points` on the board.
fn even(points: u32) -> f64 {
    180.0 + 2235.0 / f64::from(points.max(FEWEST))
}

/// How far the score has to rise from there for the odds of a win to grow
/// by a factor of e.
fn spread(points: u32) -> f64 {
    43.0 + 314.0 / f64::from(points.max(FEWEST))
}

/// With fewer points than this the parameters stay as they are: hardly any
/// game was scored there.
const FEWEST: u32 = 6;

/// `score` in the centipawns shown to the user, with `points` on the board.
/// Mates and the tablebases' wins stay as they are.
pub fn centipawns(score: Score, points: u32) -> Score {
    if score.abs() >= tablebase::WIN {
        score
    } else {
        (100.0 * f64::from(score) / even(points)).round() as Score
    }
}

/// How many of a thousand games the side to move wins, draws and loses with
/// `score` and `points` on the board.
pub fn win_draw_loss(score: Score, points: u32) -> [u32; 3] {
    if score.abs() >= tablebase::WIN {
        return of_verdict(score);
    }
    let wins = |x: f64| 1000.0 / (1.0 + ((even(points) - x) / spread(points)).exp());
    let win = wins(f64::from(score)).round() as u32;
    let loss = wins(-f64::from(score)).round() as u32;
    [win, 1000 - win - loss, loss]
}

/// The same for a verdict of the tablebases, where nothing is left to
/// chance.
pub fn of_verdict(score: Score) -> [u32; 3] {
    if score >= tablebase::WIN {
        [1000, 0, 0]
    } else if score <= -tablebase::WIN {
        [0, 0, 1000]
    } else {
        [0, 1000, 0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::MATE;

    #[test]
    fn the_start_has_78_points() {
        assert_eq!(points(&Position::startpos()), 78);
        let endgame = Position::from_fen("8/5k2/8/3q4/8/2R5/PP3K2/8 w - - 0 1").unwrap();
        assert_eq!(points(&endgame), 16);
    }

    #[test]
    fn a_hundred_centipawns_win_every_second_game() {
        for points in 0..=100 {
            let score = even(points).round() as Score;
            assert_eq!(centipawns(score, points), 100);
            assert_eq!(centipawns(-score, points), -100);
            let [win, draw, loss] = win_draw_loss(score, points);
            assert!(
                (497..=503).contains(&win) && loss < 20,
                "{points}: {win} {loss}"
            );
            assert_eq!(win + draw + loss, 1000);
        }
    }

    #[test]
    fn a_higher_score_never_shows_or_wins_less() {
        for points in [0, 6, 20, 58, 78, 103] {
            let mut last = (-tablebase::WIN, 0, 1000);
            for score in -tablebase::WIN..=tablebase::WIN {
                let shown = centipawns(score, points);
                let [win, draw, loss] = win_draw_loss(score, points);
                assert!(shown >= last.0 && win >= last.1 && loss <= last.2);
                assert!(win + draw + loss == 1000 && draw <= 1000);
                assert_eq!(win_draw_loss(-score, points), [loss, draw, win]);
                last = (shown, win, loss);
            }
        }
    }

    #[test]
    fn mates_and_tablebase_wins_are_shown_as_they_are() {
        for score in [tablebase::WIN, MATE - 5, MATE] {
            assert_eq!(centipawns(score, 20), score);
            assert_eq!(centipawns(-score, 20), -score);
            assert_eq!(win_draw_loss(score, 20), [1000, 0, 0]);
            assert_eq!(win_draw_loss(-score, 20), [0, 0, 1000]);
        }
    }
}
