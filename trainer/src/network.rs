// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! A network with stacks and threat inputs in memory, for `finish`: rounded
//! from the exact weights of a checkpoint, read from and written to the
//! engine's network file, and evaluated plainly with the engine's integers
//! (`crates/ferrook/src/nnue.rs`).

use std::collections::BTreeMap;

use bulletformat::ChessBoard;
use ferrook_core::threats::{Board, NO_INPUT};
use ferrook_core::{Color, Piece, PieceKind, Square};

use crate::netfile::{
    HEADER, QA, QB, Stacks, THREAT_COLUMNS, THREATS_INT8, VERSION_STACKS, set_against,
};

/// Header byte 61 of a network whose threat weights stand at twice [`QA`].
const THREATS_TWICE: u8 = 1;

/// What the stacks' first layer reads, the products of the hidden layer,
/// counts this much a unit.
pub const PRODUCT: i32 = 254;
/// What the later layers read counts this much a unit.
pub const READ: i32 = 127;
/// Their sums count this much a unit: the weights are stored [`QB`] a unit.
pub const UNIT: i32 = READ * QB as i32;

/// The exact weights of a checkpoint, `optimiser_state/weights.bin`, by the
/// names that `train` gives them.
#[derive(Clone, Debug, PartialEq)]
pub struct Exact(BTreeMap<String, Vec<f32>>);

impl Exact {
    /// Reads bullet's file: for each table its name, a line feed, the number
    /// of its values as a `u64`, and the values.
    pub fn read(mut bytes: &[u8]) -> Result<Exact, String> {
        let mut tables = BTreeMap::new();
        while !bytes.is_empty() {
            let cut = || "not a whole weights.bin".to_string();
            let end = bytes.iter().position(|&b| b == b'\n').ok_or_else(cut)?;
            let name = String::from_utf8(bytes[..end].to_vec()).map_err(|_| cut())?;
            let (count, rest) = bytes[end + 1..].split_first_chunk().ok_or_else(cut)?;
            let length = usize::try_from(u64::from_le_bytes(*count))
                .ok()
                .and_then(|count| count.checked_mul(4))
                .filter(|&length| length <= rest.len())
                .ok_or_else(cut)?;
            let values = rest[..length].as_chunks().0.iter();
            let values = values.map(|&value| f32::from_le_bytes(value));
            tables.insert(name, values.collect());
            bytes = &rest[length..];
        }
        Ok(Exact(tables))
    }

    /// The mean of several checkpoints' weights.
    pub fn mean(checkpoints: &[Exact]) -> Result<Exact, String> {
        let (first, others) = checkpoints.split_first().ok_or("no checkpoint")?;
        let sizes = |exact: &Exact| -> Vec<(String, usize)> {
            let tables = exact.0.iter();
            tables.map(|(name, t)| (name.clone(), t.len())).collect()
        };
        if others.iter().any(|other| sizes(other) != sizes(first)) {
            return Err("the checkpoints are of networks of different shapes".into());
        }
        let mean = first.0.iter().map(|(name, table)| {
            let mean = (0..table.len()).map(|i| {
                let sum: f64 = checkpoints.iter().map(|c| f64::from(c.0[name][i])).sum();
                (sum / checkpoints.len() as f64) as f32
            });
            (name.clone(), mean.collect())
        });
        Ok(Exact(mean.collect()))
    }

    fn table(&self, name: &str, length: usize) -> Result<&[f32], String> {
        match self.0.get(name) {
            Some(table) if table.len() == length => Ok(table),
            Some(table) => Err(format!("{name} has {} values, not {length}", table.len())),
            None => Err(format!("no {name} among the weights")),
        }
    }

    /// Every stack's weights, with the part that all stacks share added in
    /// if the network was trained with one.
    pub fn stacks(&self, shape: &Shape) -> Result<Vec<Stack<f64>>, String> {
        let mut stacks = vec![Stack::default(); shape.outputs];
        for (number, (inputs, neurons)) in shape.layers().into_iter().enumerate() {
            let (name, columns) = (number + 1, shape.outputs * neurons);
            let weights = self.table(&format!("l{name}w"), inputs * columns)?;
            let biases = self.table(&format!("l{name}b"), columns)?;
            let shared = if self.0.contains_key(&format!("l{name}fw")) {
                let weights = self.table(&format!("l{name}fw"), inputs * neurons)?;
                Some((weights, self.table(&format!("l{name}fb"), neurons)?))
            } else {
                None
            };
            for column in 0..columns {
                let (stack, neuron) = (&mut stacks[column / neurons], column % neurons);
                stack.weights[number].extend((0..inputs).map(|input| {
                    let shared = shared.map_or(0.0, |(w, _)| w[input * neurons + neuron]);
                    f64::from(weights[input * columns + column]) + f64::from(shared)
                }));
                let shared = shared.map_or(0.0, |(_, b)| b[neuron]);
                stack.biases[number].push(f64::from(biases[column]) + f64::from(shared));
            }
        }
        Ok(stacks)
    }
}

/// What a network file's header says of its weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// The king bucket of each square of files a-d, rank 1 first.
    pub squares: [usize; 32],
    pub buckets: usize,
    pub mirrored: bool,
    /// How many sets the buckets come in (see `Layout::sets`).
    pub sets: usize,
    pub hidden: usize,
    /// How many hidden units the threat inputs feed, the first ones.
    pub width: usize,
    pub outputs: usize,
    pub stacks: Stacks,
}

impl Shape {
    pub fn of(header: &[u8]) -> Result<Shape, String> {
        if header.len() < HEADER || header[..4] != *b"FRKN" {
            return Err("not a network file".into());
        }
        let word = |at: usize| usize::from(u16::from_le_bytes([header[at], header[at + 1]]));
        if word(4) != usize::from(VERSION_STACKS) || header[41] != THREATS_INT8 {
            return Err("a network without stacks or without threat inputs".into());
        }
        if header[62] != 0 {
            return Err("an engine's own copy of its network, ordered for its CPU".into());
        }
        let hidden = word(42);
        let width = if word(56) == 0 { hidden } else { word(56) };
        let fours = hidden.is_multiple_of(8) && width.is_multiple_of(4);
        let sets = header[59] <= 2;
        if hidden == 0 || !fours || width > hidden || !(1..=32).contains(&word(44)) || !sets {
            return Err("a network of a shape that no engine has".into());
        }
        Ok(Shape {
            squares: std::array::from_fn(|i| usize::from(header[8 + i])),
            buckets: word(6),
            mirrored: header[40] == 1,
            sets: 1 + usize::from(header[59]),
            hidden,
            width,
            outputs: word(44),
            stacks: Stacks {
                first: word(52),
                second: word(54),
                dual: header[58] & 1 != 0,
                skip: header[58] & 2 != 0,
            },
        })
    }

    /// The inputs and the neurons of each layer of a stack.
    pub fn layers(&self) -> [(usize, usize); 3] {
        [
            (self.hidden, self.stacks.first),
            (self.stacks.second_inputs(), self.stacks.second),
            (self.stacks.output_inputs(), 1),
        ]
    }

    /// Which stack evaluates `position`: bullet's `MaterialCount`.
    pub fn stack_of(&self, position: &ChessBoard) -> usize {
        let pieces = position.occ().count_ones() as usize;
        (pieces - 2) / 32usize.div_ceil(self.outputs)
    }
}

/// A stack of three small dense layers: for each layer a row of weights for
/// each neuron, and a bias for each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stack<T> {
    pub weights: [Vec<T>; 3],
    pub biases: [Vec<T>; 3],
}

/// A network, rounded.
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    header: [u8; HEADER],
    pub shape: Shape,
    /// A row of hidden units for each of a bucket's 768 inputs.
    pub squares: Vec<i16>,
    /// A row of the first [`Shape::width`] units for each threat input, in
    /// steps of half those of the other inputs.
    pub threats: Vec<i8>,
    pub biases: Vec<i16>,
    /// The stacks' weights [`QB`] a unit, their biases [`UNIT`].
    pub stacks: Vec<Stack<i32>>,
}

/// `value` in steps of 1/`unit`, rounded to the nearest, if that is within
/// `most` steps of zero.
fn steps(value: f64, unit: i32, most: i32) -> Result<i32, String> {
    let steps = (value * f64::from(unit)).round();
    if steps.abs() > f64::from(most) {
        return Err(format!("a weight of {value} does not fit"));
    }
    Ok(steps as i32)
}

impl Network {
    /// Rounds `exact` under the header of a network of the same training, as
    /// `train` does, but for the threat weights, whose steps are half as large
    /// as `train`'s.
    pub fn rounded(header: &[u8], exact: &Exact) -> Result<Network, String> {
        let shape = Shape::of(header)?;
        let unit = i32::from(QA);
        let word = |value: f64| steps(value, unit, i16::MAX.into()).map(|w| w as i16);
        let row = 768 * shape.hidden;
        let shared = exact.table("l0f", row)?.iter().cycle();
        let own = exact.table("l0w", shape.buckets * row)?.iter();
        let squares = own
            .zip(shared)
            .map(|(&w, &s)| word(f64::from(w) + f64::from(s)));
        let biases = exact.table("l0b", shape.hidden)?.iter();
        let threats = exact.table("l0t", THREAT_COLUMNS * shape.width)?.iter();
        let byte = |&w: &f32| steps(w.into(), 2 * unit, i8::MAX.into()).map(|w| w as i8);
        let round = |stack: Stack<f64>| {
            let mut rounded = Stack::default();
            for layer in 0..3 {
                let weights = stack.weights[layer].iter();
                let weights = weights.map(|&w| steps(w, QB.into(), i8::MAX.into()));
                rounded.weights[layer] = weights.collect::<Result<_, _>>()?;
                let biases = stack.biases[layer].iter();
                let biases = biases.map(|&b| steps(b, UNIT, i32::MAX));
                rounded.biases[layer] = biases.collect::<Result<_, _>>()?;
            }
            Ok::<_, String>(rounded)
        };
        let mut header: [u8; HEADER] = header[..HEADER].try_into().expect("Shape::of looked");
        header[61] = THREATS_TWICE;
        Ok(Network {
            header,
            squares: squares.collect::<Result<_, _>>()?,
            threats: threats.map(byte).collect::<Result<_, _>>()?,
            biases: biases.map(|&b| word(b.into())).collect::<Result<_, _>>()?,
            stacks: exact
                .stacks(&shape)?
                .into_iter()
                .map(round)
                .collect::<Result<_, _>>()?,
            shape,
        })
    }

    /// Reads a network file. Threat weights at QA become their doubles, as in
    /// the engine.
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        let shape = Shape::of(bytes)?;
        let (header, mut rest) = bytes.split_at(HEADER);
        let mut take = |length: usize| {
            let (taken, left) = rest.split_at_checked(length).ok_or("not a whole network")?;
            rest = left;
            Ok::<_, String>(taken)
        };
        let words = |bytes: &[u8]| -> Vec<i16> {
            let words = bytes.as_chunks().0.iter();
            words.map(|&word| i16::from_le_bytes(word)).collect()
        };
        let squares = words(take(2 * 768 * shape.buckets * shape.hidden)?);
        let threats = take(THREAT_COLUMNS * shape.width)?;
        let biases = words(take(2 * shape.hidden)?);
        let mut stacks = vec![Stack::default(); shape.outputs];
        for (number, (inputs, neurons)) in shape.layers().into_iter().enumerate() {
            for stack in &mut stacks {
                let weights = take(inputs * neurons)?.iter();
                stack.weights[number] = weights.map(|&w| i32::from(w as i8)).collect();
            }
            for stack in &mut stacks {
                let biases = take(4 * neurons)?.as_chunks().0.iter();
                stack.biases[number] = biases.map(|&b| i32::from_le_bytes(b)).collect();
            }
        }
        let mut header: [u8; HEADER] = header.try_into().expect("split there");
        let factor = if header[61] == THREATS_TWICE { 1 } else { 2 };
        header[61] = THREATS_TWICE;
        let threats = threats.iter().map(|&w| (w as i8).checked_mul(factor));
        Ok(Network {
            header,
            squares,
            threats: threats
                .collect::<Option<_>>()
                .ok_or("a threat weight too large to double")?,
            biases,
            stacks,
            shape,
        })
    }

    /// The network file, filled up with zeros to a multiple of 64 bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = self.header.to_vec();
        bytes.extend(self.squares.iter().flat_map(|w| w.to_le_bytes()));
        bytes.extend(self.threats.iter().map(|&w| w as u8));
        bytes.extend(self.biases.iter().flat_map(|w| w.to_le_bytes()));
        bytes.extend(self.stack_bytes());
        bytes.resize(bytes.len().next_multiple_of(HEADER), 0);
        bytes
    }

    /// The stacks as the file holds them: for each layer the weights of every
    /// stack, then their biases.
    pub fn stack_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for layer in 0..3 {
            for stack in &self.stacks {
                bytes.extend(stack.weights[layer].iter().map(|&w| w as i8 as u8));
            }
            for stack in &self.stacks {
                bytes.extend(stack.biases[layer].iter().flat_map(|b| b.to_le_bytes()));
            }
        }
        bytes
    }

    /// The scale in the header: centipawns per unit of the output.
    pub fn scale(&self) -> u16 {
        u16::from_le_bytes([self.header[50], self.header[51]])
    }

    pub fn set_scale(&mut self, scale: u16) {
        self.header[50..52].copy_from_slice(&scale.to_le_bytes());
    }

    /// What feeds the stacks at `position`, [`PRODUCT`] a unit: for each side,
    /// the one to move first, the products of its hidden units in pairs. The
    /// units are doubled for it, as the threat weights stand at twice [`QA`].
    pub fn stack_inputs(&self, position: &ChessBoard) -> Vec<u8> {
        let Shape { hidden, width, .. } = self.shape;
        let biases = self.biases.iter().map(|&b| i32::from(b));
        let mut sums = [biases.clone().collect::<Vec<_>>(), biases.collect()];
        for (sums, inputs) in sums.iter_mut().zip(self.square_inputs(position)) {
            for input in inputs {
                let row = &self.squares[input * hidden..][..hidden];
                sums.iter_mut()
                    .zip(row)
                    .for_each(|(s, &w)| *s += i32::from(w));
            }
            sums.iter_mut().for_each(|sum| *sum *= 2);
        }
        list_threats(position, |side, input| {
            let row = &self.threats[input * width..][..width];
            sums[side]
                .iter_mut()
                .zip(row)
                .for_each(|(s, &w)| *s += i32::from(w));
        });
        let mut products = Vec::with_capacity(hidden);
        for sums in &sums {
            let clip = |value: i32| value.clamp(0, 2 * i32::from(QA));
            let (low, high) = sums.split_at(hidden / 2);
            let pairs = low.iter().zip(high);
            let product = |(&a, &b)| ((clip(a) * clip(b) + 512) >> 10) as u8;
            products.extend(pairs.map(product));
        }
        products
    }

    /// The bucketed piece-square inputs of both sides.
    fn square_inputs(&self, position: &ChessBoard) -> [Vec<usize>; 2] {
        let pieces: Vec<(u8, u8)> = position.into_iter().collect();
        std::array::from_fn(|side| {
            // The other side sees the board from its own end, and its own
            // pieces come first.
            let (turn, own) = (56 * side as u8, 8 * side as u8);
            let square_of = |piece| pieces.iter().find(|&&(p, _)| p == piece).map(|p| p.1);
            let king = square_of(own | 5).expect("a king") ^ turn;
            let mirror = if self.shape.mirrored && king & 4 != 0 {
                7
            } else {
                0
            };
            let king = usize::from(king ^ mirror);
            let mut bucket = self.shape.squares[4 * (king / 8) + king % 4];
            let theirs = |kind: u8| square_of(own ^ 8 | kind).is_some();
            let set = set_against(self.shape.sets, theirs(4), theirs(3));
            bucket += self.shape.buckets / self.shape.sets * set;
            let inputs = pieces.iter().map(|&(piece, square)| {
                let theirs = usize::from((piece ^ own) & 8 != 0);
                let square = usize::from(square ^ turn ^ mirror);
                768 * bucket + 384 * theirs + 64 * usize::from(piece & 7) + square
            });
            inputs.collect()
        })
    }

    /// The evaluation for the side to move, [`UNIT`] a unit.
    pub fn evaluate(&self, position: &ChessBoard) -> i32 {
        let stack = &self.stacks[self.shape.stack_of(position)];
        let inputs = self.stack_inputs(position);
        stack.read(&inputs, self.shape.stacks).output
    }

    /// Puts the pairs of hidden units into the order `pairs`, which names for
    /// each place the pair that it gets. What the network computes stays the
    /// same.
    pub fn reorder(&mut self, pairs: &[usize]) {
        let Shape { hidden, width, .. } = self.shape;
        let units = [0, hidden / 2].into_iter();
        let units: Vec<usize> = units
            .flat_map(|half| pairs.iter().map(move |p| half + p))
            .collect();
        fn sort<T: Copy>(table: &mut [T], order: &[usize]) {
            for row in table.chunks_exact_mut(order.len()) {
                let before = row.to_vec();
                row.iter_mut()
                    .zip(order)
                    .for_each(|(slot, &i)| *slot = before[i]);
            }
        }
        sort(&mut self.squares, &units);
        sort(&mut self.threats, &units[..width]);
        sort(&mut self.biases, &units);
        for stack in &mut self.stacks {
            sort(&mut stack.weights[0], &units);
        }
    }
}

/// Calls `add` with every threat and pawn-pair input of the side to move (0)
/// and of the other side (1), the side first.
pub fn list_threats(position: &ChessBoard, mut add: impl FnMut(usize, usize)) {
    let board = Board::from_pieces(position.into_iter().map(|(piece, square)| {
        let color = if piece & 8 == 0 {
            Color::White
        } else {
            Color::Black
        };
        let kind = PieceKind::ALL[usize::from(piece & 7)];
        let square = Square::new(square).expect("a square of the board");
        (square, Piece::new(color, kind))
    }));
    let mut both = |inputs: [usize; 2]| {
        for (side, input) in inputs.into_iter().enumerate() {
            if input != NO_INPUT {
                add(side, input);
            }
        }
    };
    board.threats_of_both(&mut both);
    board.pairs_of_both(&mut both);
}

/// What the layers of a stack read and add up at one position.
pub struct Reading {
    /// What the second layer reads, [`READ`] a unit.
    pub second: Vec<i32>,
    /// What the output reads, [`READ`] a unit.
    pub last: Vec<i32>,
    /// The output, [`UNIT`] a unit.
    pub output: i32,
}

/// The square of a sum clipped to [0, 1], [`READ`] a unit.
fn squared(sum: i32) -> i32 {
    let sum = i64::from(sum.clamp(0, UNIT));
    ((sum * sum + (127 << 11)) / (127 << 12)) as i32
}

impl Stack<i32> {
    fn sums(&self, layer: usize, inputs: &[i32]) -> Vec<i32> {
        let rows = self.weights[layer].chunks_exact(inputs.len());
        let sum = |(row, &bias): (&[i32], &i32)| {
            bias + row.iter().zip(inputs).map(|(&w, &x)| w * x).sum::<i32>()
        };
        rows.zip(&self.biases[layer]).map(sum).collect()
    }

    /// Evaluates the stack on what [`Network::stack_inputs`] gives.
    pub fn read(&self, inputs: &[u8], stacks: Stacks) -> Reading {
        let inputs: Vec<i32> = inputs.iter().map(|&x| x.into()).collect();
        // The products stand at twice what the later layers read, so these
        // sums are taken at twice `UNIT` and halved, rounded to the nearest.
        let mut first = self.sums(0, &inputs);
        for (sum, bias) in first.iter_mut().zip(&self.biases[0]) {
            *sum = (*sum + bias + 1) >> 1;
        }
        let second: Vec<i32> = if stacks.dual {
            let values = first.iter().map(|&sum| (sum.clamp(0, UNIT) + 32) / 64);
            values
                .chain(first.iter().map(|&sum| squared(sum.abs())))
                .collect()
        } else {
            first.iter().map(|&sum| squared(sum)).collect()
        };
        let mut last = self.sums(1, &second);
        last.iter_mut().for_each(|sum| *sum = squared(*sum));
        if stacks.skip {
            last.extend(&second);
        }
        let output = self.sums(2, &last)[0];
        Reading {
            second,
            last,
            output,
        }
    }
}

#[cfg(test)]
pub mod tests {
    use ferrook_core::rng::SplitMix64;

    use super::*;
    use crate::netfile::Layout;

    /// Positions that differ in material, kings and queens.
    pub fn positions() -> Vec<ChessBoard> {
        [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.5",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1 | 25 | 1.0",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1 | -10 | 0.0",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10 | 5 | 0.5",
            "4k3/8/8/3q4/8/8/8/4K2R b K - 0 1 | -400 | 0.0",
        ]
        .iter()
        .map(|line| line.parse().expect("a position"))
        .collect()
    }

    /// The header and the exact weights of a small random network.
    pub fn random(hidden: usize, width: usize, seed: u64) -> (Vec<u8>, Exact) {
        random_of(Layout::KB12Q, hidden, width, seed)
    }

    fn random_of(layout: Layout, hidden: usize, width: usize, seed: u64) -> (Vec<u8>, Exact) {
        let stacks = Stacks {
            first: 4,
            second: 4,
            dual: true,
            skip: true,
        };
        let header = layout.header(hidden, 8, Some(stacks), Some(width));
        let shape = Shape::of(&header).unwrap();
        let mut rng = SplitMix64::new(seed);
        let mut table = |length: usize, most: f32| -> Vec<f32> {
            let mut one = || rng.below(20_001) as f32 / 10_000.0 - 1.0;
            (0..length).map(|_| most * one()).collect()
        };
        let mut tables = BTreeMap::from([
            (
                "l0w".to_string(),
                table(layout.buckets * 768 * hidden, 0.15),
            ),
            ("l0f".to_string(), table(768 * hidden, 0.15)),
            ("l0t".to_string(), table(THREAT_COLUMNS * width, 0.1)),
            ("l0b".to_string(), table(hidden, 0.5)),
        ]);
        for (number, (inputs, neurons)) in shape.layers().into_iter().enumerate() {
            let name = number + 1;
            tables.insert(format!("l{name}w"), table(inputs * 8 * neurons, 0.3));
            tables.insert(format!("l{name}b"), table(8 * neurons, 0.3));
            tables.insert(format!("l{name}fw"), table(inputs * neurons, 0.3));
            tables.insert(format!("l{name}fb"), table(neurons, 0.3));
        }
        (header.to_vec(), Exact(tables))
    }

    pub fn random_network(hidden: usize, width: usize, seed: u64) -> Network {
        let (header, exact) = random(hidden, width, seed);
        Network::rounded(&header, &exact).unwrap()
    }

    #[test]
    fn exact_weights_are_read_and_averaged() {
        let (_, one) = random(16, 8, 1);
        let mut bytes = Vec::new();
        for (name, table) in &one.0 {
            bytes.extend(name.bytes().chain(*b"\n"));
            bytes.extend((table.len() as u64).to_le_bytes());
            bytes.extend(table.iter().flat_map(|value| value.to_le_bytes()));
        }
        assert_eq!(Exact::read(&bytes).unwrap(), one);
        assert!(Exact::read(&bytes[..bytes.len() - 1]).is_err());

        let (_, other) = random(16, 8, 2);
        let mean = Exact::mean(&[one.clone(), other.clone()]).unwrap();
        for (name, table) in &mean.0 {
            for (i, &value) in table.iter().enumerate() {
                assert!((value - (one.0[name][i] + other.0[name][i]) / 2.0).abs() < 1e-6);
            }
        }
        assert_eq!(Exact::mean(std::slice::from_ref(&one)).unwrap(), one);
        assert!(Exact::mean(&[one, random(32, 8, 1).1]).is_err());
        assert!(Exact::mean(&[]).is_err());
    }

    #[test]
    fn a_network_file_holds_the_rounded_weights() {
        let (header, exact) = random(16, 8, 3);
        let mut network = Network::rounded(&header, &exact).unwrap();
        network.set_scale(300);
        let bytes = network.to_bytes();
        let stacks = Some(network.shape.stacks);
        let length = Layout::KB12Q.weights_length(16, 8, stacks, Some(8));
        assert_eq!(bytes.len(), HEADER + length);
        let read = Network::from_bytes(&bytes).unwrap();
        assert_eq!((read.scale(), &read), (300, &network));
        assert!(Network::from_bytes(&bytes[..bytes.len() - 64]).is_err());
        // The weights of an input in the second bucket: its own part and the
        // one that all buckets share.
        let (own, shared) = (exact.0["l0w"][768 * 16 + 5], exact.0["l0f"][5]);
        let weight = (255.0 * (f64::from(own) + f64::from(shared))).round();
        assert_eq!(f64::from(network.squares[768 * 16 + 5]), weight);
        // The threat weights stand at 510. In a file of `train`'s they stand
        // at 255, and are doubled here.
        let weight = (510.0 * f64::from(exact.0["l0t"][5])).round();
        assert_eq!(f64::from(network.threats[5]), weight);
        assert_eq!(bytes[61], THREATS_TWICE);
        let mut plain = network.clone();
        plain.threats.iter_mut().for_each(|weight| *weight /= 2);
        let mut bytes = plain.to_bytes();
        bytes[61] = 0;
        let read = Network::from_bytes(&bytes).unwrap();
        plain.threats.iter_mut().for_each(|weight| *weight *= 2);
        assert_eq!(read, plain);
        plain.threats[7] = 64;
        let mut bytes = plain.to_bytes();
        bytes[61] = 0;
        assert!(Network::from_bytes(&bytes).is_err());
        // Networks without stacks or threat inputs are not for this tool.
        assert!(Shape::of(&Layout::KB4.header(512, 8, None, Some(128))).is_err());
        assert!(Shape::of(&Layout::KB4.header(512, 8, stacks, None)).is_err());
        assert!(Shape::of(&Layout::KB4.header(512, 8, stacks, Some(256))).is_ok());
        assert!(Shape::of(&Layout::KB4.header(512, 8, stacks, Some(512))).is_ok());
        assert!(Shape::of(&bytes[..HEADER - 1]).is_err());
        bytes[62] = 2;
        assert!(Shape::of(&bytes).is_err());
    }

    #[test]
    fn both_sides_see_a_position_alike() {
        // With the colours changed over and the board turned, each side
        // stands where the other stood. So for threats that feed the first
        // units, and all.
        let networks = [random_network(16, 8, 4), random_network(16, 16, 4)];
        let [white, black] = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1 | 0 | 0.5",
            "r3k2r/pppbbppp/2n2q1P/1P2p3/3pn3/BN2PNP1/P1PPQPB1/R3K2R b KQkq - 0 1 | 0 | 0.5",
        ]
        .map(|line| line.parse::<ChessBoard>().unwrap());
        for network in networks {
            let inputs = network.stack_inputs(&white);
            assert!(inputs.iter().any(|&x| x > 0));
            assert_eq!(inputs, network.stack_inputs(&black));
            assert_eq!(network.evaluate(&white), network.evaluate(&black));
            assert_eq!(network.shape.stack_of(&white), 7);
        }
    }

    #[test]
    fn what_the_opponent_has_left_picks_the_set() {
        // For each of the positions, the set of the side to move and that of
        // the other side.
        for (layout, sets) in [
            (Layout::KB12, [[0, 0]; 5]),
            (Layout::KB12Q, [[1, 1], [1, 1], [0, 0], [1, 1], [0, 1]]),
            (Layout::KB32H, [[2, 2], [2, 2], [1, 1], [2, 2], [1, 2]]),
        ] {
            let (header, exact) = random_of(layout, 8, 4, 6);
            let network = Network::rounded(&header, &exact).unwrap();
            for (position, sets) in positions().iter().zip(sets) {
                let columns = 768 * layout.buckets / layout.sets;
                for (inputs, set) in network.square_inputs(position).iter().zip(sets) {
                    assert!(!inputs.is_empty());
                    assert!(
                        inputs.iter().all(|&input| input / columns == set),
                        "{}, {position:?}",
                        layout.name
                    );
                }
            }
        }
    }

    #[test]
    fn the_order_of_the_units_changes_nothing() {
        for (hidden, width) in [(16, 4), (16, 8)] {
            let network = random_network(hidden, width, 5);
            let mut other = network.clone();
            // Pairs may change places only where the threats feed both alike.
            other.reorder(&[2, 0, 3, 1, 7, 6, 4, 5]);
            assert_ne!(network, other);
            for position in positions() {
                assert_eq!(network.evaluate(&position), other.evaluate(&position));
            }
        }
    }
}
