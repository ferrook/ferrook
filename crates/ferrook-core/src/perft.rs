// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Perft: the number of legal move sequences of a given length, the standard
//! test of move generation (CPW, "Perft").

use crate::moves::Move;
use crate::position::Position;

/// The number of legal move sequences of length `depth` from `position`.
///
/// The last ply is counted without playing its moves ("bulk counting"),
/// which gives the same number faster.
pub fn perft(position: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = position.legal_moves();
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0;
    for &mv in &moves {
        let mut child = position.clone();
        child.play(mv);
        nodes += perft(&child, depth - 1);
    }
    nodes
}

/// For each legal move, the perft count at `depth - 1` of the position it
/// leads to: the breakdown of `perft(position, depth)` by first move. Depth
/// 0 gives an empty list.
pub fn divide(position: &Position, depth: u32) -> Vec<(Move, u64)> {
    if depth == 0 {
        return Vec::new();
    }
    position
        .legal_moves()
        .iter()
        .map(|&mv| {
            let mut child = position.clone();
            child.play(mv);
            (mv, perft(&child, depth - 1))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_position_counts() {
        let start = Position::startpos();
        assert_eq!(perft(&start, 0), 1);
        assert_eq!(perft(&start, 1), 20);
        assert_eq!(perft(&start, 2), 400);
        if !cfg!(miri) {
            assert_eq!(perft(&start, 3), 8902);
        }
    }

    #[test]
    fn divide_adds_up_to_perft() {
        let start = Position::startpos();
        let split = divide(&start, 2);
        assert_eq!(split.len(), 20);
        assert_eq!(split.iter().map(|&(_, nodes)| nodes).sum::<u64>(), 400);
        assert!(divide(&start, 0).is_empty());
    }
}
