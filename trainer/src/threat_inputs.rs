// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The inputs of `train --threats`: the king-bucketed piece-square inputs,
//! the factoriser as 768 inputs of its own, then the threat and pawn-pair
//! inputs of `ferrook_core::threats`.
//!
//! The factoriser is an input set here, not a weight added to every bucket
//! in the graph (as without threats), because one weight matrix covers every
//! input and the factoriser must reach only the bucketed columns: each piece
//! turns on its bucketed input and the factoriser input of the same index
//! mod 768, the piece-square with the board mirrored as for the buckets (as
//! bullet's own factoriser for these buckets derives it); saving adds the
//! factoriser's columns into each bucket's and drops them.
//!
//! bulletformat stores a position from the side to move's point of view (its
//! pieces have colour 0), so the board built from it has White to move, and
//! `ferrook_core::threats` gives the side to move's inputs as White's and the
//! other side's as Black's. Each side has as many threat inputs as the other
//! (every threat counts once a side), and pawn pairs likewise, so the two
//! lists are paired one to one as bullet asks; which input pairs with which
//! does not matter.

use bullet_lib::game::inputs::{ChessBucketsMirrored, SparseInputType};
use bulletformat::ChessBoard;
use ferrook_core::threats::{Board, PAIRS, THREATS};
use ferrook_core::{Color, Piece, PieceKind, Square};

/// The most threat inputs a side may have in one position: at most 30
/// pieces other than kings attack, each at most 8 others (a queen or a
/// knight), so 240 at most.
const MAX_THREATS: usize = 256;
/// The most pawn pairs a side may have: 16 pawns, all within a file of each
/// other, make 120.
const MAX_PAIRS: usize = 128;

#[derive(Clone, Copy)]
pub struct Threats {
    buckets: ChessBucketsMirrored,
}

impl Threats {
    pub fn new(buckets: ChessBucketsMirrored) -> Threats {
        Threats { buckets }
    }

    /// The first of the factoriser's 768 inputs.
    pub fn factoriser(&self) -> usize {
        self.buckets.num_inputs()
    }

    /// The first threat input; the pawn pairs follow the threats.
    pub fn first_threat(&self) -> usize {
        self.factoriser() + 768
    }
}

/// Both sides' inputs of one kind, paired one to one.
fn paired<F: FnMut(usize, usize)>(
    base: usize,
    mut ours: impl FnMut(&mut dyn FnMut(usize)),
    mut theirs: impl FnMut(&mut dyn FnMut(usize)),
    f: &mut F,
    max: usize,
) {
    let mut first = [0u32; MAX_THREATS];
    let mut count = 0;
    ours(&mut |i| {
        if count < max {
            first[count] = i as u32;
            count += 1;
        }
    });
    let mut used = 0;
    theirs(&mut |i| {
        if used < count {
            f(base + first[used] as usize, base + i);
            used += 1;
        }
    });
}

impl SparseInputType for Threats {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        self.first_threat() + THREATS + PAIRS
    }

    fn max_active(&self) -> usize {
        32 + 32 + MAX_THREATS + MAX_PAIRS
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let factoriser = self.factoriser();
        self.buckets.map_features(pos, |stm, ntm| {
            f(stm, ntm);
            f(factoriser + stm % 768, factoriser + ntm % 768);
        });
        let board = Board::from_pieces(pos.into_iter().map(|(piece, square)| {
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
        let base = self.first_threat();
        paired(
            base,
            |input| board.threats(Color::White, input),
            |input| board.threats(Color::Black, input),
            &mut f,
            MAX_THREATS,
        );
        paired(
            base + THREATS,
            |input| board.pairs(Color::White, input),
            |input| board.pairs(Color::Black, input),
            &mut f,
            MAX_PAIRS,
        );
    }

    fn shorthand(&self) -> String {
        format!("{}+768f+threats+pairs", self.buckets.shorthand())
    }

    fn description(&self) -> String {
        "King-bucketed piece squares with a factoriser, threats and pawn pairs".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::Position;

    const KB4: [usize; 32] = [
        0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        3, 3,
    ];

    /// The trainer's threat and pair inputs of `fen` for the side to move
    /// and for the other side, less the first threat input, sorted.
    fn threat_inputs(fen: &str) -> (Vec<usize>, Vec<usize>) {
        let board: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
        let threats = Threats::new(ChessBucketsMirrored::new(KB4));
        let first = threats.first_threat();
        let (mut stm, mut ntm) = (Vec::new(), Vec::new());
        threats.map_features(&board, |s, n| {
            if s >= first {
                stm.push(s - first);
            }
            if n >= first {
                ntm.push(n - first);
            }
        });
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
                    let (stm, ntm) = threat_inputs(&fen);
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
    fn the_merged_columns_give_the_trained_sums() {
        // Random integer weights for every input: for each side of positions
        // with the kings on every file (so mirrored and not), the trained
        // form's sum over the active inputs (bucketed, factoriser, threats,
        // pairs) equals the saved form's, where each factoriser column is
        // merged into the bucketed ones and dropped. This holds only if each
        // piece's factoriser input is its bucketed input's index mod 768.
        let threats = Threats::new(ChessBucketsMirrored::new(KB4));
        let (hidden, buckets) = (2, 4);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let weights: Vec<f32> = (0..threats.num_inputs() * hidden)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % 2001) as f32 - 1000.0
            })
            .collect();
        let merged = crate::merge_factoriser_columns(&weights, buckets, hidden);
        let first = threats.first_threat();
        let column = |w: &[f32], c: usize| (w[c * hidden], w[c * hidden + 1]);
        let mut checked = 0;
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "1k6/8/8/8/8/8/8/6KQ w - - 0 1",
            "6k1/8/8/8/8/8/8/1K1Q4 b - - 0 1",
            "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8",
            "2kr3r/ppp2ppp/2n5/8/8/2N5/PPP2PPP/2KR3R b - - 0 14",
        ] {
            let board: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
            let (mut stm, mut ntm) = (Vec::new(), Vec::new());
            threats.map_features(&board, |s, n| {
                stm.push(s);
                ntm.push(n);
            });
            for features in [&stm, &ntm] {
                let trained = features.iter().fold((0.0, 0.0), |sum, &f| {
                    let (a, b) = column(&weights, f);
                    (sum.0 + a, sum.1 + b)
                });
                let saved = features
                    .iter()
                    .filter(|&&f| f < threats.factoriser() || f >= first)
                    .map(|&f| if f >= first { f - 768 } else { f })
                    .fold((0.0, 0.0), |sum, f| {
                        let (a, b) = column(&merged, f);
                        (sum.0 + a, sum.1 + b)
                    });
                assert_eq!(trained, saved, "{fen}");
                checked += 1;
            }
        }
        assert_eq!(checked, 12);
    }

    #[test]
    fn a_board_of_queens_stays_within_the_bounds() {
        // 30 queens: as many threats as a position can hold, about.
        for fen in [
            "kqqqqqqq/qqqqqqqq/8/8/8/8/QQQQQQQQ/KQQQQQQQ w - - 0 1",
            "kq1q1q1q/1q1q1q1q/q1q1q1q1/8/8/Q1Q1Q1Q1/1Q1Q1Q1Q/KQ1Q1Q1Q w - - 0 1",
            "k1q1q1q1/q1q1q1q1/1q1q1q1q/q1q1Q1Q1/1Q1Q1Q1Q/Q1Q1Q1Q1/1Q1Q1Q1Q/K7 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            let side = position.side_to_move();
            let threats = engine_inputs(&position, side).len();
            assert!(threats <= MAX_THREATS, "{fen}: {threats}");
            assert_eq!(
                threat_inputs(fen).0,
                engine_inputs(&position, side),
                "{fen}"
            );
        }
    }

    /// Each side's inputs of `fen`, sorted.
    fn inputs(fen: &str) -> (Vec<usize>, Vec<usize>) {
        let board: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
        let threats = Threats::new(ChessBucketsMirrored::new([
            0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3,
        ]));
        let (mut stm, mut ntm) = (Vec::new(), Vec::new());
        threats.map_features(&board, |s, n| {
            stm.push(s);
            ntm.push(n);
        });
        assert!(stm.iter().chain(&ntm).all(|&i| i < threats.num_inputs()));
        stm.sort_unstable();
        ntm.sort_unstable();
        (stm, ntm)
    }

    #[test]
    fn the_start_has_the_counted_inputs() {
        // 32 piece squares, 32 factoriser inputs, 28 threats and 36 pawn pairs
        // a side (counted in ferrook_core::threats's tests).
        let (stm, ntm) = inputs("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        assert_eq!(stm.len(), 32 + 32 + 28 + 36);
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
