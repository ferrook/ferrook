// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The threat and pawn-pair inputs of `train --threats`, those of
//! `ferrook_core::threats`. The network takes them beside its king-bucketed
//! piece-square inputs, in a list of their own.
//!
//! bulletformat stores a position from the side to move's point of view (its
//! pieces have colour 0), so the board built from it has White to move, and
//! `ferrook_core::threats` gives the side to move's inputs as White's and the
//! other side's as Black's. Each side has as many threat inputs as the other
//! (every threat counts once a side), and pawn pairs likewise, so the two
//! sides' lists are equally long.

use bulletformat::ChessBoard;
use ferrook_core::threats::{Board, NO_INPUT, PAIRS, THREATS};
use ferrook_core::{Color, Piece, PieceKind, Square};

/// The number of these inputs: the pawn pairs follow the threats.
pub const INPUTS: usize = THREATS + PAIRS;

/// The threat inputs a side has room for. Every position takes this much
/// of each batch, used or not, on its way to the GPU, so the room is what
/// positions of games need and not what is possible: of two million, none had
/// more than 49, half of them 9 at most. What does not fit is left out.
const MAX_THREATS: usize = 64;
/// The same for the pawn pairs: at most 42 there, half of them 13 at most.
const MAX_PAIRS: usize = 48;
/// The room of a side's list.
pub const ROOM: usize = MAX_THREATS + MAX_PAIRS;

/// Lists the inputs of `position`, the side to move's and the other side's
/// in pairs; which pairs with which means nothing.
pub fn list(position: &ChessBoard, mut add: impl FnMut(usize, usize)) {
    let board = Board::from_pieces(position.into_iter().map(|(piece, square)| {
        let color = if piece & 8 > 0 {
            Color::Black
        } else {
            Color::White
        };
        let kind = PieceKind::ALL[usize::from(piece & 7)];
        (
            Square::new(square).expect("a square of the board"),
            Piece::new(color, kind),
        )
    }));
    let (mut ours, mut theirs) = (Side::new(), Side::new());
    board.threats_of_both(|[our, their]| {
        ours.push(our);
        theirs.push(their);
    });
    let count = ours.count.min(theirs.count);
    for (&our, &their) in ours.inputs[..count].iter().zip(&theirs.inputs[..count]) {
        add(our, their);
    }
    let mut pairs = 0;
    board.pairs_of_both(|[our, their]| {
        if pairs < MAX_PAIRS {
            add(our, their);
            pairs += 1;
        }
    });
}

/// The first threat inputs of a side, as many as fit.
struct Side {
    inputs: [usize; MAX_THREATS],
    count: usize,
}

impl Side {
    fn new() -> Side {
        Side {
            inputs: [0; MAX_THREATS],
            count: 0,
        }
    }

    fn push(&mut self, input: usize) {
        if input != NO_INPUT && self.count < MAX_THREATS {
            self.inputs[self.count] = input;
            self.count += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::Position;

    /// The trainer's inputs of `fen` for the side to move and for the other
    /// side, sorted.
    fn inputs(fen: &str) -> (Vec<usize>, Vec<usize>) {
        let board: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
        let (mut stm, mut ntm) = (Vec::new(), Vec::new());
        list(&board, |s, n| {
            stm.push(s);
            ntm.push(n);
        });
        assert!(stm.len() <= ROOM && stm.iter().chain(&ntm).all(|&i| i < INPUTS));
        stm.sort_unstable();
        ntm.sort_unstable();
        (stm, ntm)
    }

    /// The engine's threat and pair inputs of `position` for `side`, numbered
    /// as in the trainer (the pairs after the threats), sorted.
    fn engine_inputs(position: &Position, side: Color) -> Vec<usize> {
        let board = Board::from_position(position);
        let mut inputs = Vec::new();
        board.threats(side, |i| inputs.push(i));
        board.pairs(side, |i| inputs.push(THREATS + i));
        inputs.sort_unstable();
        inputs
    }

    #[test]
    fn the_inputs_are_the_engines() {
        // Positions of random games from several starts, either side to
        // move: the trainer reads bulletformat's board, stored from the side
        // to move's point of view, and must give the side to move the
        // engine's inputs for it, and the other side the engine's for that
        // side.
        let starts = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
        ];
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut checked = 0;
        for start in starts {
            for _ in 0..20 {
                let mut position = Position::from_fen(start).unwrap();
                for _ in 0..120 {
                    let fen = position.to_fen();
                    let side = position.side_to_move();
                    let (stm, ntm) = inputs(&fen);
                    assert_eq!(stm, engine_inputs(&position, side), "{fen}, side to move");
                    assert_eq!(ntm, engine_inputs(&position, !side), "{fen}, other side");
                    checked += 1;
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    position.play(moves[(next() % moves.len() as u64) as usize]);
                }
            }
        }
        assert!(checked > 5_000, "only {checked} positions");
    }

    #[test]
    fn inputs_without_room_are_left_out() {
        // 30 queens: as many threats as a position can hold, about.
        let mut full = 0;
        for fen in [
            "kqqqqqqq/qqqqqqqq/8/8/8/8/QQQQQQQQ/KQQQQQQQ w - - 0 1",
            "kq1q1q1q/1q1q1q1q/q1q1q1q1/8/8/Q1Q1Q1Q1/1Q1Q1Q1Q/KQ1Q1Q1Q w - - 0 1",
            "k1q1q1q1/q1q1q1q1/1q1q1q1q/q1q1Q1Q1/1Q1Q1Q1Q/Q1Q1Q1Q1/1Q1Q1Q1Q/K7 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            let side = position.side_to_move();
            let all = engine_inputs(&position, side);
            let kept = inputs(fen).0;
            full += usize::from(all.len() > MAX_THREATS);
            assert_eq!(kept.len(), all.len().min(MAX_THREATS), "{fen}");
            assert!(kept.iter().all(|input| all.contains(input)), "{fen}");
        }
        assert!(full > 0, "no position fills the room");
    }

    /// `cargo test --release --features metal -- --ignored --nocapture
    /// mapping`, with a bulletformat file in FERROOK_SAMPLE: how many inputs
    /// its positions have, and how long listing them takes.
    #[test]
    #[ignore = "a measurement"]
    fn mapping_speed_and_counts() {
        let mut boards = Vec::new();
        bulletformat::DataLoader::<ChessBoard>::new(std::env::var("FERROOK_SAMPLE").unwrap(), 64)
            .unwrap()
            .map_positions(|board| boards.push(*board));
        for _ in 0..3 {
            let start = std::time::Instant::now();
            let mut sum = 0;
            for board in &boards {
                list(board, |a, b| sum += a ^ b);
            }
            let each = start.elapsed().as_nanos() as f64 / boards.len() as f64;
            println!("{} positions, {each:.0} ns each ({sum})", boards.len());
        }
        let (mut threat, mut pair) = (vec![0u64; 512], vec![0u64; 512]);
        for board in &boards {
            let (mut t, mut p) = (0, 0);
            list(board, |a, _| {
                t += usize::from(a < THREATS);
                p += usize::from(a >= THREATS);
            });
            threat[t] += 1;
            pair[p] += 1;
        }
        for (name, counts) in [("threats", threat), ("pairs", pair)] {
            let all: u64 = counts.iter().sum();
            let at = |part: f64| {
                let mut below = 0;
                counts.iter().position(|&n| {
                    below += n;
                    below as f64 >= part * all as f64
                })
            };
            println!(
                "{name}: median {:?}, 99% {:?}, 99.9% {:?}, 99.99% {:?}, 99.999% {:?}, most {:?}",
                at(0.5),
                at(0.99),
                at(0.999),
                at(0.9999),
                at(0.99999),
                at(1.0)
            );
        }
    }

    #[test]
    fn the_start_has_the_counted_inputs() {
        // 28 threats and 36 pawn pairs a side (counted in
        // ferrook_core::threats's tests).
        let (stm, ntm) = inputs("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert_eq!(stm.len(), 28 + 36);
        assert_eq!(ntm.len(), stm.len());
        // The start is the same from either side: the same inputs.
        assert_eq!(stm, ntm);
    }

    #[test]
    fn the_side_to_move_sees_its_own_inputs() {
        // A position and the same with colours swapped and ranks flipped,
        // the other side to move: bulletformat stores both from the side to
        // move, so their inputs are the same.
        let a = inputs("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        let b = inputs("r3k2r/pppbbppp/2n2q1P/1P2p3/3pn3/BN2PNP1/P1PPQPB1/R3K2R b KQkq - 0 1");
        assert_eq!(a, b);
    }
}
