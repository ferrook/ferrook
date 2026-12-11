// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The evaluation network: a perspective network `(768 -> HIDDEN)x2 -> 1`,
//! as bullet's documentation describes it ("NNUE Basics").
//!
//! Each side sees the board from its own point of view: an input per piece
//! kind, owner (its own or the opponent's) and square, the square mirrored
//! top to bottom for Black, 768 in all. A hidden layer of [`HIDDEN`] values
//! per side, the accumulator, sums the weights of the inputs present and a
//! bias; the same weights serve both sides. The output reads the side to
//! move's accumulator, then the other, each value through the squared
//! clipped ReLU (`clamp(x, 0, 1)²`), times its output weight, plus a bias.
//!
//! The arithmetic is in integers, quantised as the trainer saves the
//! network: hidden weights and biases times [`QA`], output weights times
//! [`QB`], the output bias times `QA * QB`. An activation is then
//! `clamp(x, 0, QA)²`, scaled by `QA²`; dividing the output sum by `QA`
//! leaves `QA * QB`, the bias's scale, and [`SCALE`] turns the result into
//! centipawns.
//!
//! A move changes at most four inputs, so the search updates the
//! accumulators instead of summing them afresh: see [`Change`].

use std::sync::{Arc, LazyLock, RwLock};

use ferrook_core::{Color, Move, Piece, PieceKind, Position, Square};

use crate::eval::Score;

/// The width of each side's hidden layer.
pub const HIDDEN: usize = 512;
/// The scale of the hidden layer's weights and biases.
const QA: i32 = 255;
/// The scale of the output weights.
const QB: i32 = 64;
/// Centipawns per unit of the network's output: the trainer fits
/// `sigmoid(output)` to `sigmoid(score / SCALE)`.
const SCALE: i32 = 400;
/// The most pieces on a board, so the most inputs one side sees at once.
const MAX_PIECES: i32 = 32;
/// The largest output weight for which an activation times the weight fits
/// in 16 bits: `QA * 128` is 32,640.
const MAX_OUTPUT_WEIGHT: i32 = i16::MAX as i32 / QA;
/// How many output terms [`dot`] adds in 32 bits before moving the sum to
/// 64: each term is at most `QA² * MAX_OUTPUT_WEIGHT`, and 256 of them,
/// 2,130,739,200, still fit.
const CHUNK: usize = if HIDDEN < 256 { HIDDEN } else { 256 };
const _: () =
    assert!(CHUNK as i64 * (QA as i64 * QA as i64) * MAX_OUTPUT_WEIGHT as i64 <= i32::MAX as i64);
const _: () = assert!(HIDDEN.is_multiple_of(CHUNK));

/// The network built into the engine.
static BUILT_IN: &[u8] = include_bytes!("../networks/default.bin");

/// The built-in network, read on first use.
static BUILT_IN_NETWORK: LazyLock<Arc<Network>> = LazyLock::new(|| {
    Arc::new(Network::from_bytes(BUILT_IN, "built-in").expect("the built-in network is valid"))
});

/// The network chosen instead of the built-in one, if any: by the EvalFile
/// option, or by `datagen --net`.
static CHOSEN: RwLock<Option<Arc<Network>>> = RwLock::new(None);

/// The network searches start with: the chosen one, else the built-in one.
/// A search keeps the network it started with.
pub fn current() -> Arc<Network> {
    let chosen = CHOSEN
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    chosen
        .clone()
        .unwrap_or_else(|| Arc::clone(&BUILT_IN_NETWORK))
}

/// Makes `network` the one later searches use, or the built-in one again
/// for `None`.
pub fn choose(network: Option<Network>) {
    let mut chosen = CHOSEN
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *chosen = network.map(Arc::new);
}

/// A hidden layer, or a column of hidden weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(align(64))]
pub struct Layer(pub [i16; HIDDEN]);

/// The weights of the network.
pub struct Network {
    /// Where it came from: a file name, or "built-in".
    pub name: String,
    /// A 64-bit FNV-1a hash of the file, to tell networks apart in logs.
    pub hash: u64,
    /// The hidden layer's weights, one column of [`HIDDEN`] per input.
    hidden_weights: Box<[Layer; 768]>,
    hidden_bias: Layer,
    /// The output weights for the side to move's activations, then the
    /// other side's.
    output_weights: [Layer; 2],
    output_bias: i16,
}

impl Network {
    /// The number of `i16` values in a network file, before its padding.
    const VALUES: usize = 768 * HIDDEN + HIDDEN + 2 * HIDDEN + 1;

    /// Reads a network as the trainer saves it: little-endian `i16`s, the
    /// hidden weights input by input, the hidden biases, the output
    /// weights, the output bias, then padding up to a multiple of 64 bytes
    /// (bullet fills it with the word "bullet", repeated).
    ///
    /// Refuses a network whose integer arithmetic could overflow: see
    /// [`Accumulator`] and [`Accumulator::evaluate`] for the bounds.
    pub fn from_bytes(bytes: &[u8], name: &str) -> Result<Network, String> {
        let length = (2 * Network::VALUES).next_multiple_of(64);
        if bytes.len() != length {
            return Err(format!("a network has {length} bytes, not {}", bytes.len()));
        }
        let mut values = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| i16::from_le_bytes(pair));
        let mut layer = || {
            let mut layer = Layer([0; HIDDEN]);
            for (slot, value) in layer.0.iter_mut().zip(&mut values) {
                *slot = value;
            }
            layer
        };
        let hidden_weights: Box<[Layer; 768]> = (0..768)
            .map(|_| layer())
            .collect::<Vec<_>>()
            .into_boxed_slice()
            .try_into()
            .expect("768 columns");
        let hidden_bias = layer();
        let output_weights = [layer(), layer()];
        let output_bias = values.next().expect("the length was checked");
        let network = Network {
            name: name.to_string(),
            hash: fnv1a(bytes),
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
        };
        network.check_bounds()?;
        Ok(network)
    }

    /// Reads a network file.
    pub fn from_file(path: &std::path::Path) -> Result<Network, String> {
        let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Network::from_bytes(&bytes, &path.display().to_string())
            .map_err(|why| format!("{}: {why}", path.display()))
    }

    /// Checks that no sum can overflow. An accumulator value is a bias plus
    /// at most one weight per piece, in 16 bits. An output weight times an
    /// activation must fit in 16 bits too; [`dot`] then sums the output
    /// terms exactly, whatever the width.
    fn check_bounds(&self) -> Result<(), String> {
        let largest = |layer: &Layer| {
            layer
                .0
                .iter()
                .map(|w| i32::from(*w).abs())
                .max()
                .unwrap_or(0)
        };
        let weight = self.hidden_weights.iter().map(largest).max().unwrap_or(0);
        let bias = largest(&self.hidden_bias);
        if bias + MAX_PIECES * weight > i32::from(i16::MAX) {
            return Err("the hidden layer could overflow 16 bits".into());
        }
        if self.output_weights.iter().map(largest).max().unwrap_or(0) > MAX_OUTPUT_WEIGHT {
            return Err(format!("an output weight exceeds {MAX_OUTPUT_WEIGHT}"));
        }
        Ok(())
    }
}

/// The 64-bit FNV-1a hash of `bytes` (Fowler, Noll and Vo).
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The input for `piece` on `square`, as `perspective` sees it.
fn input(perspective: Color, piece: Piece, square: Square) -> usize {
    let theirs = usize::from(piece.color() != perspective);
    let square = match perspective {
        Color::White => square.index(),
        Color::Black => square.index() ^ 56,
    };
    384 * theirs + 64 * piece.kind().index() + square
}

/// Both sides' hidden layers for one position, before activation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accumulator {
    /// White's, then Black's.
    sides: [Layer; 2],
}

impl Accumulator {
    /// Sums the accumulators of `position` afresh.
    pub fn new(network: &Network, position: &Position) -> Accumulator {
        let mut accumulator = Accumulator {
            sides: [network.hidden_bias; 2],
        };
        for square in position.occupied() {
            let piece = position
                .piece_at(square)
                .expect("an occupied square holds a piece");
            accumulator.add(network, piece, square);
        }
        accumulator
    }

    fn add(&mut self, network: &Network, piece: Piece, square: Square) {
        for perspective in Color::ALL {
            let column = &network.hidden_weights[input(perspective, piece, square)];
            for (value, weight) in self.sides[perspective.index()].0.iter_mut().zip(&column.0) {
                *value += *weight;
            }
        }
    }

    fn remove(&mut self, network: &Network, piece: Piece, square: Square) {
        for perspective in Color::ALL {
            let column = &network.hidden_weights[input(perspective, piece, square)];
            for (value, weight) in self.sides[perspective.index()].0.iter_mut().zip(&column.0) {
                *value -= *weight;
            }
        }
    }

    /// Updates the accumulators for a move: see [`Change`].
    pub fn apply(&mut self, network: &Network, change: &Change) {
        for &(piece, square) in change.removed() {
            self.remove(network, piece, square);
        }
        for &(piece, square) in change.added() {
            self.add(network, piece, square);
        }
    }

    /// The network's output in centipawns, for `side` to move.
    ///
    /// [`dot`] sums the terms exactly in 64 bits, where even the widest
    /// network's largest output is far from overflowing.
    pub fn evaluate(&self, network: &Network, side: Color) -> Score {
        let ours = &self.sides[side.index()];
        let theirs = &self.sides[(!side).index()];
        let sum = dot(ours, &network.output_weights[0]) + dot(theirs, &network.output_weights[1]);
        let output = sum / i64::from(QA) + i64::from(network.output_bias);
        (output * i64::from(SCALE) / i64::from(QA * QB)) as Score
    }
}

/// The sum over the layer of `clamp(value, 0, QA)²` times the weight.
///
/// The activation times the weight fits in 16 bits, since
/// [`Network::check_bounds`] keeps the output weights within
/// [`MAX_OUTPUT_WEIGHT`]; multiplying that by the activation again in 32
/// bits gives the same sum as the plain formula, in the shape of a
/// multiply-add that vector units do in one step. The terms are added in
/// 32 bits [`CHUNK`] at a time, which cannot overflow, and the chunks' sums
/// in 64.
fn dot(layer: &Layer, weights: &Layer) -> i64 {
    let (values, _) = layer.0.as_chunks::<CHUNK>();
    let (weights, _) = weights.0.as_chunks::<CHUNK>();
    values
        .iter()
        .zip(weights)
        .map(|(values, weights)| {
            let mut sum = 0i32;
            for (&value, &weight) in values.iter().zip(weights) {
                let activation = value.clamp(0, QA as i16);
                sum += i32::from(activation * weight) * i32::from(activation);
            }
            i64::from(sum)
        })
        .sum()
}

/// What a move changes on the board: at most two pieces removed and two
/// added. Castling moves the king and the rook; a capture removes the
/// captured piece; a promotion removes the pawn and adds the new piece.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Change {
    removed: [Option<(Piece, Square)>; 2],
    added: [Option<(Piece, Square)>; 2],
}

impl Change {
    /// No change: a null move.
    pub const NONE: Change = Change {
        removed: [None; 2],
        added: [None; 2],
    };

    /// What `mv`, legal in `position`, changes.
    pub fn of(position: &Position, mv: Move) -> Change {
        let from = mv.from();
        let to = mv.to();
        let moving = position.piece_at(from).expect("a move starts on a piece");
        let us = moving.color();
        let on_rank = |file: u8, rank: u8| Square::from_coords(file, rank).expect("a square");
        if mv.is_castling() {
            // The move goes from the king to the rook; both end up on the
            // g- and f-files, or on the c- and d-files.
            let (king_file, rook_file) = if to.file() > from.file() {
                (6, 5)
            } else {
                (2, 3)
            };
            let rook = Piece::new(us, PieceKind::Rook);
            return Change {
                removed: [Some((moving, from)), Some((rook, to))],
                added: [
                    Some((moving, on_rank(king_file, from.rank()))),
                    Some((rook, on_rank(rook_file, from.rank()))),
                ],
            };
        }
        let captured = if mv.is_en_passant() {
            // The captured pawn stands beside the capturing one.
            Some((
                Piece::new(!us, PieceKind::Pawn),
                on_rank(to.file(), from.rank()),
            ))
        } else if mv.is_capture() {
            Some((position.piece_at(to).expect("a capture takes a piece"), to))
        } else {
            None
        };
        let arriving = match mv.promotion() {
            Some(kind) => Piece::new(us, kind),
            None => moving,
        };
        Change {
            removed: [Some((moving, from)), captured],
            added: [Some((arriving, to)), None],
        }
    }

    fn removed(&self) -> impl Iterator<Item = &(Piece, Square)> {
        self.removed.iter().flatten()
    }

    fn added(&self) -> impl Iterator<Item = &(Piece, Square)> {
        self.added.iter().flatten()
    }
}

/// The evaluation of `position` from scratch, for the side to move: for
/// tests and for callers outside the search.
pub fn evaluate(position: &Position) -> Score {
    let network = current();
    Accumulator::new(&network, position).evaluate(&network, position.side_to_move())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::STARTPOS_FEN;

    static NETWORK: LazyLock<Arc<Network>> = LazyLock::new(|| Arc::clone(&BUILT_IN_NETWORK));

    const FENS: &[&str] = &[
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ];

    /// The same position with the colours swapped and the board mirrored,
    /// via FEN: placement reversed and case swapped, side to move flipped.
    fn mirrored(position: &Position) -> Position {
        let fen = position.to_fen();
        let fields: Vec<&str> = fen.split(' ').collect();
        let swap = |c: char| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c.to_ascii_uppercase()
            }
        };
        let placement: Vec<String> = fields[0]
            .split('/')
            .rev()
            .map(|row| row.chars().map(swap).collect())
            .collect();
        let side = if fields[1] == "w" { "b" } else { "w" };
        Position::from_fen(&format!("{} {side} - - 0 1", placement.join("/"))).unwrap()
    }

    #[test]
    fn updates_match_a_fresh_sum() {
        // Every legal move from each position, and two plies deep from
        // the first two: quiet moves, captures, castling, en passant and
        // promotions all occur.
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            let start = Accumulator::new(&NETWORK, &position);
            for &mv in &position.legal_moves() {
                let mut child = position.clone();
                child.play(mv);
                let mut updated = start.clone();
                updated.apply(&NETWORK, &Change::of(&position, mv));
                assert_eq!(updated, Accumulator::new(&NETWORK, &child), "{fen} {mv}");
                for &reply in &child.legal_moves() {
                    let mut grandchild = child.clone();
                    grandchild.play(reply);
                    let mut twice = updated.clone();
                    twice.apply(&NETWORK, &Change::of(&child, reply));
                    assert_eq!(
                        twice,
                        Accumulator::new(&NETWORK, &grandchild),
                        "{fen} {mv} {reply}"
                    );
                }
            }
        }
    }

    #[test]
    fn mirrored_positions_evaluate_the_same() {
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            assert_eq!(evaluate(&position), evaluate(&mirrored(&position)), "{fen}");
        }
    }

    #[test]
    fn a_null_move_changes_nothing() {
        let position = Position::startpos();
        let mut accumulator = Accumulator::new(&NETWORK, &position);
        accumulator.apply(&NETWORK, &Change::NONE);
        assert_eq!(accumulator, Accumulator::new(&NETWORK, &position));
    }

    #[test]
    fn material_points_the_right_way() {
        // Queen odds from the start: good for the side with the queen, bad
        // for the other. Positions this close to real games are where the
        // network has learnt; bare endings, rare in its training data, may
        // come out wrong.
        let white =
            Position::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        let black =
            Position::from_fen("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1").unwrap();
        assert!(evaluate(&white) > 500, "{}", evaluate(&white));
        assert!(evaluate(&black) < -500, "{}", evaluate(&black));
    }

    #[test]
    fn malformed_networks_are_refused() {
        assert!(Network::from_bytes(&BUILT_IN[..BUILT_IN.len() - 64], "short").is_err());
        // Hidden weights so large that 32 pieces would overflow.
        let mut huge = BUILT_IN.to_vec();
        huge[..2].copy_from_slice(&2_000i16.to_le_bytes());
        assert!(Network::from_bytes(&huge, "huge").is_err());
    }

    #[test]
    fn the_largest_output_is_exact() {
        // Every output weight at the largest the loader allows, every
        // activation at its ceiling: 2 * HIDDEN terms of QA² * 128, more
        // than 32 bits hold once HIDDEN reaches 256.
        let mut bytes = BUILT_IN.to_vec();
        let start = 2 * (768 * HIDDEN + HIDDEN);
        for pair in bytes[start..start + 4 * HIDDEN].as_chunks_mut::<2>().0 {
            *pair = (MAX_OUTPUT_WEIGHT as i16).to_le_bytes();
        }
        bytes[start + 4 * HIDDEN..start + 4 * HIDDEN + 2].copy_from_slice(&0i16.to_le_bytes());
        let network = Network::from_bytes(&bytes, "largest").unwrap();
        let accumulator = Accumulator {
            sides: [Layer([QA as i16; HIDDEN]); 2],
        };
        // (2 * HIDDEN * QA² * 128 / QA) * SCALE / (QA * QB) = 1,600 * HIDDEN.
        assert_eq!(
            accumulator.evaluate(&network, Color::White),
            1_600 * HIDDEN as Score
        );
    }
}
