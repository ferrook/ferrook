// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The evaluation network: a perspective network `(768 x B -> HIDDEN)x2 -> 1`,
//! as bullet's documentation describes it ("NNUE Basics"), where B is the
//! number of input buckets that the kings choose (1 for a network without).
//!
//! Each side sees the board from its own point of view: an input per piece
//! kind, owner (its own or the opponent's) and square, the square mirrored
//! top to bottom for Black, 768 in all. A network with king buckets has B
//! sets of these inputs, as bullet's `ChessBucketsMirrored` defines them:
//! the square of a side's own king, as that side sees it, picks the set its
//! view uses (the network's layout says which), and in a mirrored network a
//! side whose king stands on files e–h sees the board mirrored left to
//! right as well. A hidden layer of [`HIDDEN`] values per side, the
//! accumulator, sums the weights of the inputs present and a bias; the same
//! weights serve both sides. The output reads the side to move's
//! accumulator, then the other, each value through the squared clipped ReLU
//! (`clamp(x, 0, 1)²`), times its output weight, plus a bias.
//!
//! The arithmetic is in integers, quantised as the trainer saves the
//! network: hidden weights and biases times [`QA`], output weights times
//! [`QB`], the output bias times `QA * QB`. An activation is then
//! `clamp(x, 0, QA)²`, scaled by `QA²`; dividing the output sum by `QA`
//! leaves `QA * QB`, the bias's scale, and [`SCALE`] turns the result into
//! centipawns.
//!
//! A move changes at most four inputs, so the search updates the
//! accumulators instead of summing them afresh: see [`Change`]. A king that
//! moves to another bucket, or across the middle of the board in a mirrored
//! network, changes every input of its side's view; that side is then summed
//! again, through a [`Cache`] that holds the sums last made for each bucket.

use std::sync::{Arc, LazyLock, RwLock};

use ferrook_core::{Bitboard, Color, Move, Piece, PieceKind, Position, Square};

use crate::eval::Score;
use crate::simd;

/// The width of each side's hidden layer.
pub const HIDDEN: usize = 512;
/// The scale of the hidden layer's weights and biases.
pub(crate) const QA: i32 = 255;
/// The scale of the output weights.
const QB: i32 = 64;
/// Centipawns per unit of the network's output: the trainer fits
/// `sigmoid(output)` to `sigmoid(score / SCALE)`.
const SCALE: i32 = 400;
/// The most pieces on a board, so the most inputs one side sees at once.
const MAX_PIECES: i32 = 32;
/// The largest output weight for which an activation times the weight fits
/// in 16 bits: `QA * 128` is 32,640.
pub(crate) const MAX_OUTPUT_WEIGHT: i32 = i16::MAX as i32 / QA;
/// The most input buckets: one per king square of files a–d.
const MAX_BUCKETS: usize = 32;
/// The most output buckets: one per number of pieces beside the kings.
const MAX_OUTPUT_BUCKETS: usize = 32;
/// The length of a network file's header.
const HEADER: usize = 64;
/// The network file format this engine reads.
const FORMAT: u16 = 1;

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
    /// A 64-bit FNV-1a hash of the weights, the file after its header, to
    /// tell networks apart in logs: the same hash as the whole file had
    /// before files had headers, so logs of older data still match.
    pub hash: u64,
    /// The bucket a king square selects, for the square as the king's own
    /// side sees it (its first rank is rank 1).
    buckets: [u8; 64],
    /// How many buckets there are: the hidden weights have 768 columns for
    /// each.
    bucket_count: usize,
    /// Whether a side whose king stands on files e–h sees the board
    /// mirrored left to right.
    mirrored: bool,
    /// Whether a king move can change a side's inputs: with buckets or
    /// mirroring.
    refreshes: bool,
    /// The hidden layer's weights, one column of [`HIDDEN`] per input,
    /// bucket after bucket.
    hidden_weights: Box<[Layer]>,
    hidden_bias: Layer,
    /// The output weights of each output bucket: for the side to move's
    /// activations, then the other side's.
    output_weights: Box<[[Layer; 2]]>,
    /// The output bias of each output bucket.
    output_bias: Box<[i16]>,
    /// A position's pieces, kings included, less two and divided by this,
    /// give its output bucket, as bullet's `MaterialCount` defines it.
    material_divisor: u32,
}

impl Network {
    /// Reads a network file: a header of [`HEADER`] bytes, then the weights
    /// as the trainer saves them, little-endian `i16`s: the hidden weights
    /// input by input, bucket after bucket, the hidden biases, the output
    /// weights, the output bias, then padding up to a multiple of 64 bytes
    /// (bullet fills it with the word "bullet", repeated).
    ///
    /// The header (the trainer's `netfile.rs` writes it): the magic `FRKN`;
    /// the format version (u16 at byte 4); the number of input buckets (u16
    /// at 6); the bucket of each king square of files a–d, rank 1 first (32
    /// bytes at 8), files e–h taking the bucket of their mirror image; 1 at
    /// byte 40 if a side's view is mirrored when its king stands on files
    /// e–h; the hidden layer's width (u16 at 42); the number of output
    /// buckets (u16 at 44); QA, QB and SCALE (u16s at 46, 48 and 50). Every
    /// field must be one this engine runs.
    ///
    /// Refuses a network whose integer arithmetic could overflow: see
    /// [`Accumulator`] and [`Accumulator::evaluate`] for the bounds.
    pub fn from_bytes(bytes: &[u8], name: &str) -> Result<Network, String> {
        if bytes.get(..4) != Some(b"FRKN".as_slice()) {
            return Err(
                "not a Ferrook network file: the networks of Ferrook 0.1 and 0.2 have \
                        no header, which the trainer's `pack --buckets none` adds"
                    .into(),
            );
        }
        if bytes.len() < HEADER {
            return Err("the header is cut short".into());
        }
        let word = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let format = word(4);
        if format != FORMAT {
            return Err(format!(
                "network format {format}, where this engine reads {FORMAT}"
            ));
        }
        let bucket_count = usize::from(word(6));
        if !(1..=MAX_BUCKETS).contains(&bucket_count) {
            return Err(format!("{bucket_count} input buckets"));
        }
        let layout = &bytes[8..40];
        if let Some(bucket) = layout.iter().find(|&&b| usize::from(b) >= bucket_count) {
            return Err(format!(
                "the layout names bucket {bucket}, of {bucket_count}"
            ));
        }
        let mirrored = match bytes[40] {
            0 => false,
            1 => true,
            other => return Err(format!("a mirroring flag of {other}")),
        };
        let hidden = usize::from(word(42));
        if hidden != HIDDEN {
            return Err(format!(
                "a hidden layer of {hidden}, where this engine has {HIDDEN}"
            ));
        }
        let outputs = usize::from(word(44));
        if !(1..=MAX_OUTPUT_BUCKETS).contains(&outputs) {
            return Err(format!("{outputs} output buckets"));
        }
        let quantisation = (word(46), word(48), word(50));
        if quantisation != (QA as u16, QB as u16, SCALE as u16) {
            return Err(format!(
                "quantisation {quantisation:?}, where this engine has ({QA}, {QB}, {SCALE})"
            ));
        }
        let columns = 768 * bucket_count;
        let values = columns * HIDDEN + HIDDEN + outputs * (2 * HIDDEN + 1);
        let length = HEADER + (2 * values).next_multiple_of(64);
        if bytes.len() != length {
            return Err(format!(
                "a network of {bucket_count} buckets has {length} bytes, not {}",
                bytes.len()
            ));
        }
        let mut buckets = [0u8; 64];
        for (square, bucket) in buckets.iter_mut().enumerate() {
            let file = [0, 1, 2, 3, 3, 2, 1, 0][square % 8];
            *bucket = layout[square / 8 * 4 + file];
        }
        let weights = &bytes[HEADER..];
        let mut values = weights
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
        let hidden_weights: Box<[Layer]> = (0..columns).map(|_| layer()).collect();
        let hidden_bias = layer();
        let output_weights: Box<[[Layer; 2]]> = (0..outputs).map(|_| [layer(), layer()]).collect();
        let output_bias: Box<[i16]> = (0..outputs)
            .map(|_| values.next().expect("the length was checked"))
            .collect();
        let network = Network {
            name: name.to_string(),
            hash: fnv1a(weights),
            buckets,
            bucket_count,
            mirrored,
            refreshes: bucket_count > 1 || mirrored,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            material_divisor: 32u32.div_ceil(outputs as u32),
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
    /// activation must fit in 16 bits too; [`simd::dot`] then sums the
    /// output terms exactly, whatever the width.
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
        if self
            .output_weights
            .iter()
            .flatten()
            .map(largest)
            .max()
            .unwrap_or(0)
            > MAX_OUTPUT_WEIGHT
        {
            return Err(format!("an output weight exceeds {MAX_OUTPUT_WEIGHT}"));
        }
        Ok(())
    }

    /// What `perspective`'s king on `king` makes of that side's inputs.
    fn key(&self, perspective: Color, king: Square) -> Key {
        let own = seen_by(perspective, king.index());
        Key {
            offset: 768 * usize::from(self.buckets[own]),
            flip: if self.mirrored && own % 8 > 3 { 7 } else { 0 },
        }
    }

    /// Where a [`Cache`] keeps `perspective`'s sums for `key`.
    fn slot(&self, perspective: Color, key: Key) -> usize {
        let bucket = key.offset / 768;
        (perspective.index() * self.bucket_count + bucket) * 2 + usize::from(key.flip != 0)
    }
}

/// The 64-bit FNV-1a hash of `bytes` (Fowler, Noll and Vo).
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// What a side's king square makes of that side's inputs: the first column
/// of its bucket, and the XOR that mirrors a square left to right (7), or
/// leaves it as it is (0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    offset: usize,
    flip: usize,
}

impl Key {
    /// The first bucket, unmirrored: the only key of a network without
    /// buckets or mirroring.
    const NONE: Key = Key { offset: 0, flip: 0 };
}

/// The index of `square` as `perspective` sees it: mirrored top to bottom
/// for Black.
fn seen_by(perspective: Color, square: usize) -> usize {
    match perspective {
        Color::White => square,
        Color::Black => square ^ 56,
    }
}

/// The input for `piece` on `square`, as `perspective` sees it while its
/// king gives `key`.
fn input(perspective: Color, piece: Piece, square: Square, key: Key) -> usize {
    let theirs = usize::from(piece.color() != perspective);
    key.offset
        + 384 * theirs
        + 64 * piece.kind().index()
        + (seen_by(perspective, square.index()) ^ key.flip)
}

/// The board of `position` as the network's refreshes take it: a bitboard
/// per piece, in the order of [`Piece::index`].
pub fn pieces(position: &Position) -> [u64; 12] {
    Piece::ALL.map(|piece| position.pieces(piece.color(), piece.kind()).0)
}

/// Both sides' hidden layers for one position, before activation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accumulator {
    /// White's, then Black's.
    sides: [Layer; 2],
    /// What each side's king makes of its inputs, White's then Black's.
    keys: [Key; 2],
}

/// Which sides an update left for [`Accumulator::refresh`], White's then
/// Black's: those whose king moved to another bucket or mirroring.
pub type Refresh = [bool; 2];

impl Accumulator {
    /// Sums the accumulators of `position` afresh.
    pub fn new(network: &Network, position: &Position) -> Accumulator {
        let keys =
            Color::ALL.map(|perspective| network.key(perspective, position.king(perspective)));
        let mut sides = [network.hidden_bias; 2];
        for perspective in Color::ALL {
            let key = keys[perspective.index()];
            let layer = &mut sides[perspective.index()];
            for square in position.occupied() {
                let piece = position
                    .piece_at(square)
                    .expect("an occupied square holds a piece");
                let column = &network.hidden_weights[input(perspective, piece, square, key)];
                for (value, weight) in layer.0.iter_mut().zip(&column.0) {
                    *value += *weight;
                }
            }
        }
        Accumulator { sides, keys }
    }

    /// The accumulators after a move, from `parent`, those before it (see
    /// [`Change`]): for each side, the parent's layer minus the columns of
    /// the pieces the move removes, plus those of the pieces it adds, in
    /// one pass over the layer.
    ///
    /// A side whose king moved to another bucket or mirroring sees every
    /// input change: its layer is left alone and the result says so, and
    /// the caller sums it again with [`Accumulator::refresh`], from the
    /// board after the move.
    #[must_use]
    pub fn apply_from(
        &mut self,
        parent: &Accumulator,
        network: &Network,
        change: &Change,
    ) -> Refresh {
        if !network.refreshes {
            // No buckets and no mirroring: the inputs never depend on the
            // kings, and every key stays the same.
            for perspective in Color::ALL {
                self.update(parent, network, change, perspective, Key::NONE);
            }
            return [false; 2];
        }
        self.keys = parent.keys;
        let mut refresh = [false; 2];
        for &(piece, square) in change.added() {
            if piece.kind() == PieceKind::King {
                let side = piece.color().index();
                self.keys[side] = network.key(piece.color(), square);
                refresh[side] = self.keys[side] != parent.keys[side];
            }
        }
        for perspective in Color::ALL {
            let side = perspective.index();
            if !refresh[side] {
                self.update(parent, network, change, perspective, self.keys[side]);
            }
        }
        refresh
    }

    /// `perspective`'s layer after `change`, from `parent`'s, its king
    /// giving `key` before and after the move.
    #[inline(always)]
    fn update(
        &mut self,
        parent: &Accumulator,
        network: &Network,
        change: &Change,
        perspective: Color,
        key: Key,
    ) {
        let mut subtract = [&network.hidden_bias; 2];
        let mut removed = 0;
        for &(piece, square) in change.removed() {
            subtract[removed] = &network.hidden_weights[input(perspective, piece, square, key)];
            removed += 1;
        }
        let mut add = [&network.hidden_bias; 2];
        let mut added = 0;
        for &(piece, square) in change.added() {
            add[added] = &network.hidden_weights[input(perspective, piece, square, key)];
            added += 1;
        }
        let side = perspective.index();
        simd::update(
            &mut self.sides[side],
            &parent.sides[side],
            &subtract[..removed],
            &add[..added],
        );
    }

    /// Sums `perspective`'s layer again, for the board of `pieces` (see
    /// [`pieces`]), through `cache`.
    pub fn refresh(
        &mut self,
        network: &Network,
        cache: &mut Cache,
        perspective: Color,
        pieces: &[u64; 12],
    ) {
        let side = perspective.index();
        cache.refresh(
            network,
            perspective,
            self.keys[side],
            pieces,
            &mut self.sides[side],
        );
    }

    /// The network's output in centipawns, for `side` to move in a position
    /// of `pieces` pieces, kings included, which pick the output bucket.
    ///
    /// [`simd::dot`] sums the terms exactly in 64 bits, where even the
    /// widest network's largest output is far from overflowing.
    pub fn evaluate(&self, network: &Network, side: Color, pieces: u32) -> Score {
        let bucket = (pieces.saturating_sub(2) / network.material_divisor) as usize;
        let bucket = bucket.min(network.output_weights.len() - 1);
        let [ours_weights, theirs_weights] = &network.output_weights[bucket];
        let ours = &self.sides[side.index()];
        let theirs = &self.sides[(!side).index()];
        let sum = simd::dot(ours, ours_weights) + simd::dot(theirs, theirs_weights);
        let output = sum / i64::from(QA) + i64::from(network.output_bias[bucket]);
        (output * i64::from(SCALE) / i64::from(QA * QB)) as Score
    }
}

/// The accumulator cache of a search thread, the "Finny tables" of Cosmo
/// Bobak's "NNUE performance improvements" (1 June 2024): for each side and
/// each bucket and mirroring of its king, the layer last summed there and
/// the board it was summed for. Summing a side again then adds and removes
/// only the pieces that differ between that board and the new one. Each
/// entry starts as the bias over an empty board.
pub struct Cache {
    entries: Box<[CacheEntry]>,
}

#[derive(Clone)]
struct CacheEntry {
    layer: Layer,
    pieces: [u64; 12],
}

impl Cache {
    /// An empty cache for `network`.
    pub fn new(network: &Network) -> Cache {
        let entry = CacheEntry {
            layer: network.hidden_bias,
            pieces: [0; 12],
        };
        Cache {
            entries: vec![entry; 2 * network.bucket_count * 2].into_boxed_slice(),
        }
    }

    /// Sets `out` to `perspective`'s layer for the board of `pieces`, where
    /// its king gives `key`.
    fn refresh(
        &mut self,
        network: &Network,
        perspective: Color,
        key: Key,
        pieces: &[u64; 12],
        out: &mut Layer,
    ) {
        let entry = &mut self.entries[network.slot(perspective, key)];
        let mut subtract = [&network.hidden_bias; MAX_PIECES as usize];
        let mut add = [&network.hidden_bias; MAX_PIECES as usize];
        let (mut removed, mut added) = (0, 0);
        for piece in Piece::ALL {
            let index = piece.index();
            for square in Bitboard(entry.pieces[index] & !pieces[index]) {
                subtract[removed] = &network.hidden_weights[input(perspective, piece, square, key)];
                removed += 1;
            }
            for square in Bitboard(pieces[index] & !entry.pieces[index]) {
                add[added] = &network.hidden_weights[input(perspective, piece, square, key)];
                added += 1;
            }
        }
        simd::update_in_place(&mut entry.layer, &subtract[..removed], &add[..added]);
        entry.pieces = *pieces;
        *out = entry.layer;
    }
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

    /// Takes the change back on the board of `pieces` (see [`pieces`]):
    /// the board before the move, from the board after it.
    pub fn undo(&self, pieces: &mut [u64; 12]) {
        for &(piece, square) in self.added() {
            pieces[piece.index()] &= !square.bitboard().0;
        }
        for &(piece, square) in self.removed() {
            pieces[piece.index()] |= square.bitboard().0;
        }
    }
}

/// The evaluation of `position` from scratch, for the side to move: for
/// tests and for callers outside the search.
pub fn evaluate(position: &Position) -> Score {
    let network = current();
    Accumulator::new(&network, position).evaluate(
        &network,
        position.side_to_move(),
        position.occupied().count(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::STARTPOS_FEN;
    use ferrook_core::rng::SplitMix64;

    static NETWORK: LazyLock<Arc<Network>> = LazyLock::new(|| Arc::clone(&BUILT_IN_NETWORK));

    const FENS: &[&str] = &[
        STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    ];

    /// Positions where the kings castle, walk across buckets and across the
    /// middle of the board, and where pawns take en passant and promote.
    const KING_FENS: &[&str] = &[
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "8/2k5/8/8/8/8/5K2/8 b - - 0 1",
        "8/1P4k1/8/8/8/8/6p1/4K3 w - - 0 1",
        "2r3k1/5ppp/8/8/8/8/5PPP/2R3K1 w - - 0 1",
    ];

    /// The four buckets of the trainer's `kb4` layout.
    #[rustfmt::skip]
    const KB4: [u8; 32] = [
        0, 0, 1, 1,
        2, 2, 2, 2,
        3, 3, 3, 3, 3, 3, 3, 3,
        3, 3, 3, 3, 3, 3, 3, 3,
        3, 3, 3, 3, 3, 3, 3, 3,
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

    /// The same position mirrored left to right, files a–h becoming h–a,
    /// without castling rights (which the network does not see).
    fn mirrored_left_right(position: &Position) -> Position {
        let fen = position.to_fen();
        let fields: Vec<&str> = fen.split(' ').collect();
        let placement: Vec<String> = fields[0]
            .split('/')
            .map(|row| row.chars().rev().collect())
            .collect();
        let en_passant: String = match fields[3] {
            "-" => "-".into(),
            square => {
                let file = (b'a' + b'h' - square.as_bytes()[0]) as char;
                format!("{file}{}", &square[1..])
            }
        };
        let fen = format!(
            "{} {} - {en_passant} {} {}",
            placement.join("/"),
            fields[1],
            fields[4],
            fields[5]
        );
        Position::from_fen(&fen).unwrap()
    }

    /// A network file of `buckets` buckets laid out as `layout`, with
    /// random weights from `seed`, small enough to pass the bounds: hidden
    /// weights and biases within ±200 (200 + 32 × 200 is far below 32,767).
    fn synthetic_bytes(
        layout: &[u8; 32],
        buckets: u16,
        mirrored: bool,
        outputs: u16,
        seed: u64,
    ) -> Vec<u8> {
        let mut rng = SplitMix64::new(seed);
        let columns = 768 * usize::from(buckets);
        let values = columns * HIDDEN + HIDDEN + usize::from(outputs) * (2 * HIDDEN + 1);
        let mut bytes = vec![0u8; HEADER + (2 * values).next_multiple_of(64)];
        bytes[0..4].copy_from_slice(b"FRKN");
        bytes[4..6].copy_from_slice(&FORMAT.to_le_bytes());
        bytes[6..8].copy_from_slice(&buckets.to_le_bytes());
        bytes[8..40].copy_from_slice(layout);
        bytes[40] = u8::from(mirrored);
        bytes[42..44].copy_from_slice(&(HIDDEN as u16).to_le_bytes());
        bytes[44..46].copy_from_slice(&outputs.to_le_bytes());
        bytes[46..48].copy_from_slice(&(QA as u16).to_le_bytes());
        bytes[48..50].copy_from_slice(&(QB as u16).to_le_bytes());
        bytes[50..52].copy_from_slice(&(SCALE as u16).to_le_bytes());
        let mut weights = Vec::with_capacity(values);
        for _ in 0..columns * HIDDEN + HIDDEN {
            weights.push(rng.below(401) as i16 - 200);
        }
        for _ in 0..usize::from(outputs) * 2 * HIDDEN {
            weights.push(
                rng.below(2 * MAX_OUTPUT_WEIGHT as u64 + 1) as i16 - MAX_OUTPUT_WEIGHT as i16,
            );
        }
        for _ in 0..outputs {
            weights.push(rng.below(2_001) as i16 - 1_000);
        }
        for (pair, weight) in bytes[HEADER..]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(weights)
        {
            *pair = weight.to_le_bytes();
        }
        bytes
    }

    fn synthetic(layout: &[u8; 32], buckets: u16, mirrored: bool, seed: u64) -> Network {
        let bytes = synthetic_bytes(layout, buckets, mirrored, 1, seed);
        Network::from_bytes(&bytes, "synthetic").unwrap()
    }

    /// Random positions reached from `fens`, `plies` random moves deep.
    fn random_positions(fens: &[&str], seed: u64, games: usize, plies: usize) -> Vec<Position> {
        let mut rng = SplitMix64::new(seed);
        let mut positions = Vec::new();
        for fen in fens {
            for _ in 0..games {
                let mut position = Position::from_fen(fen).unwrap();
                for _ in 0..plies {
                    positions.push(position.clone());
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    position.play(moves[rng.below(moves.len() as u64) as usize]);
                }
            }
        }
        positions
    }

    /// Every legal move from each position, and two plies deep from the
    /// first two (quiet moves, captures, castling, en passant and
    /// promotions all occur): the accumulators updated, and summed again
    /// through a cache where a king changed bucket, equal a fresh sum. A
    /// network without buckets never asks for a refresh.
    fn check_updates(network: &Network) {
        let mut cache = Cache::new(network);
        let mut update = |from: &Accumulator, position: &Position, mv: Move| {
            let mut child = position.clone();
            child.play(mv);
            let mut updated = from.clone();
            let refresh = updated.apply_from(from, network, &Change::of(position, mv));
            assert!(network.refreshes || refresh == [false; 2], "{mv}");
            let board = pieces(&child);
            for perspective in Color::ALL {
                if refresh[perspective.index()] {
                    updated.refresh(network, &mut cache, perspective, &board);
                }
            }
            assert_eq!(updated, Accumulator::new(network, &child), "{mv}");
            (child, updated)
        };
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            let start = Accumulator::new(network, &position);
            for &mv in &position.legal_moves() {
                let (child, updated) = update(&start, &position, mv);
                for &reply in &child.legal_moves() {
                    update(&updated, &child, reply);
                }
            }
        }
    }

    #[test]
    fn updates_match_a_fresh_sum() {
        // The built-in network has no buckets, so it never asks for a
        // refresh; the clean one has king buckets, so it does.
        check_updates(&NETWORK);
        let clean = Network::from_bytes(include_bytes!("../networks/clean.bin"), "clean").unwrap();
        check_updates(&clean);
    }

    #[test]
    fn bucketed_updates_match_a_fresh_sum() {
        // Random games in which the kings change bucket and mirroring: an
        // update asks for a refresh exactly when a king does, and every
        // ply's accumulators, updated incrementally or summed again through
        // the cache, equal a fresh sum.
        let network = synthetic(&KB4, 4, true, 1);
        let mut rng = SplitMix64::new(7);
        let mut refreshes = 0;
        for fen in FENS.iter().chain(KING_FENS) {
            for _ in 0..6 {
                let mut cache = Cache::new(&network);
                let mut position = Position::from_fen(fen).unwrap();
                let mut accumulator = Accumulator::new(&network, &position);
                for _ in 0..120 {
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[rng.below(moves.len() as u64) as usize];
                    let mover = position.side_to_move();
                    let before = network.key(mover, position.king(mover));
                    let mut next = accumulator.clone();
                    let refresh =
                        next.apply_from(&accumulator, &network, &Change::of(&position, mv));
                    position.play(mv);
                    let moved = network.key(mover, position.king(mover)) != before;
                    let expected = Color::ALL.map(|side| side == mover && moved);
                    assert_eq!(refresh, expected, "{fen} {mv}");
                    let board = pieces(&position);
                    for perspective in Color::ALL {
                        if refresh[perspective.index()] {
                            next.refresh(&network, &mut cache, perspective, &board);
                            refreshes += 1;
                        }
                    }
                    assert_eq!(next, Accumulator::new(&network, &position), "{fen} {mv}");
                    accumulator = next;
                }
            }
        }
        assert!(refreshes > 100, "only {refreshes} refreshes");
    }

    #[test]
    fn changes_taken_back_restore_the_board() {
        // As the search rebuilds the board of an earlier ply: from the last
        // board, every change taken back in turn gives each earlier one.
        let mut rng = SplitMix64::new(9);
        for fen in FENS.iter().chain(KING_FENS) {
            let mut position = Position::from_fen(fen).unwrap();
            let mut boards = vec![pieces(&position)];
            let mut changes = Vec::new();
            for _ in 0..80 {
                let moves = position.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let mv = moves[rng.below(moves.len() as u64) as usize];
                changes.push(Change::of(&position, mv));
                position.play(mv);
                boards.push(pieces(&position));
            }
            let mut board = pieces(&position);
            for (change, before) in changes.iter().zip(&boards).rev() {
                change.undo(&mut board);
                assert_eq!(&board, before, "{fen}");
            }
        }
    }

    /// The inputs as bullet's `ChessBucketsMirrored` over `Chess768` maps
    /// them, written from bullet's description rather than from this
    /// module: the board as the side to move sees it (bulletformat's
    /// `ChessBoard`), the other side's king from its own side, the bucket of
    /// a king square from the 32-entry layout mirrored onto files e–h, and
    /// every input of a view XORed with 7 when its king stands on files e–h.
    /// Sorted, for the side to move and then the other.
    fn bullet_inputs(layout: &[u8; 32], position: &Position) -> (Vec<usize>, Vec<usize>) {
        let stm = position.side_to_move();
        let view = |square: Square| match stm {
            Color::White => square.index(),
            Color::Black => square.index() ^ 56,
        };
        let bucket = |square: usize| {
            usize::from(layout[square / 8 * 4 + [0, 1, 2, 3, 3, 2, 1, 0][square % 8]])
        };
        let flip = |square: usize| if square % 8 > 3 { 7 } else { 0 };
        let our_king = view(position.king(stm));
        let their_king = view(position.king(!stm)) ^ 56;
        let (mut ours, mut theirs) = (Vec::new(), Vec::new());
        for square in position.occupied() {
            let piece = position.piece_at(square).unwrap();
            let c = usize::from(piece.color() != stm);
            let kind = piece.kind().index();
            let stm_input = [0, 384][c] + 64 * kind + view(square);
            let ntm_input = [384, 0][c] + 64 * kind + (view(square) ^ 56);
            ours.push(768 * bucket(our_king) + (stm_input ^ flip(our_king)));
            theirs.push(768 * bucket(their_king) + (ntm_input ^ flip(their_king)));
        }
        ours.sort_unstable();
        theirs.sort_unstable();
        (ours, theirs)
    }

    #[test]
    fn the_inputs_are_bullets() {
        let network = synthetic(&KB4, 4, true, 4);
        for position in random_positions(&[FENS, KING_FENS].concat(), 5, 4, 60) {
            let engine = |perspective: Color| {
                let key = network.key(perspective, position.king(perspective));
                let mut inputs: Vec<usize> = position
                    .occupied()
                    .into_iter()
                    .map(|square| {
                        input(perspective, position.piece_at(square).unwrap(), square, key)
                    })
                    .collect();
                inputs.sort_unstable();
                inputs
            };
            let stm = position.side_to_move();
            let (ours, theirs) = bullet_inputs(&KB4, &position);
            assert_eq!(engine(stm), ours, "{}", position.to_fen());
            assert_eq!(engine(!stm), theirs, "{}", position.to_fen());
        }
    }

    #[test]
    fn output_buckets_follow_the_material() {
        // 2, 4 and 8 output buckets with no output weights and a bias of
        // their own: each position scores its bucket's bias, and its bucket
        // is bullet's MaterialCount, (pieces - 2) / ceil(32 / n), kings
        // included in the pieces.
        let positions = random_positions(&[FENS, KING_FENS].concat(), 12, 3, 80);
        for outputs in [2usize, 4, 8] {
            let mut bytes = synthetic_bytes(&KB4, 4, true, outputs as u16, 11);
            let weights = HEADER + 2 * (768 * 4 * HIDDEN + HIDDEN);
            let biases = weights + 2 * outputs * 2 * HIDDEN;
            bytes[weights..biases].fill(0);
            for bucket in 0..outputs {
                let bias = (1_000 * (bucket as i16 + 1)).to_le_bytes();
                bytes[biases + 2 * bucket..biases + 2 * bucket + 2].copy_from_slice(&bias);
            }
            let network = Network::from_bytes(&bytes, "outputs").unwrap();
            let mut seen = vec![false; outputs];
            for position in &positions {
                let pieces = position.occupied().count();
                let bucket = (pieces as usize - 2) / 32usize.div_ceil(outputs);
                seen[bucket] = true;
                let expected = 1_000 * (bucket as i64 + 1) * i64::from(SCALE) / i64::from(QA * QB);
                let accumulator = Accumulator::new(&network, position);
                let score = accumulator.evaluate(&network, position.side_to_move(), pieces);
                assert_eq!(
                    i64::from(score),
                    expected,
                    "{outputs}: {}",
                    position.to_fen()
                );
            }
            assert!(seen.iter().all(|&seen| seen), "{outputs}: {seen:?}");
        }
    }

    #[test]
    fn mirrored_positions_evaluate_the_same() {
        for fen in FENS {
            let position = Position::from_fen(fen).unwrap();
            assert_eq!(evaluate(&position), evaluate(&mirrored(&position)), "{fen}");
        }
        // A bucketed network, mirrored left to right too: whatever its
        // weights, a position, its colour-swapped mirror image and its
        // left-right mirror image give the same inputs.
        let network = synthetic(&KB4, 4, true, 2);
        let eval = |position: &Position| {
            Accumulator::new(&network, position).evaluate(
                &network,
                position.side_to_move(),
                position.occupied().count(),
            )
        };
        for position in random_positions(&[FENS, KING_FENS].concat(), 6, 3, 40) {
            let fen = position.to_fen();
            assert_eq!(eval(&position), eval(&mirrored(&position)), "{fen}");
            assert_eq!(
                eval(&position),
                eval(&mirrored_left_right(&position)),
                "{fen}"
            );
        }
    }

    #[test]
    fn a_null_move_changes_nothing() {
        for network in [Arc::clone(&NETWORK), Arc::new(synthetic(&KB4, 4, true, 3))] {
            let position = Position::startpos();
            let accumulator = Accumulator::new(&network, &position);
            // Overwritten whole: start from another position's accumulators.
            let mut after = Accumulator::new(&network, &Position::from_fen(FENS[1]).unwrap());
            let refresh = after.apply_from(&accumulator, &network, &Change::NONE);
            assert_eq!(refresh, [false; 2]);
            assert_eq!(after, accumulator);
        }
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
    fn bare_endings_point_the_right_way() {
        // A rook against a bare king, and a queen against a rook, with the
        // kings on their first ranks (castled or not), on their second and
        // further up: the stronger side, to move, must stand clearly
        // better. Positions like these are rare in the training data, and
        // a four-bucket network (fast-kb4-001) judged them the wrong way
        // round when the kings stood on their first ranks. Every network
        // Ferrook ships must pass: the built-in one and the clean one.
        let clean = Network::from_bytes(include_bytes!("../networks/clean.bin"), "clean").unwrap();
        let networks = [Arc::clone(&NETWORK), Arc::new(clean)];
        for fen in [
            "4k3/8/8/8/8/8/8/R3K3 w - - 0 1",
            "6k1/8/8/8/8/8/8/R5K1 w - - 0 1",
            "8/4k3/8/8/8/8/4K3/R7 w - - 0 1",
            "8/8/8/4k3/8/4K3/8/R7 w - - 0 1",
            "4k3/8/8/3q4/8/8/8/2R1K3 b - - 0 1",
            "6k1/8/8/3q4/8/8/8/2R3K1 b - - 0 1",
            "8/4k3/8/3q4/8/8/4K3/2R5 b - - 0 1",
            "8/8/3q4/4k3/8/4K3/8/2R5 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            for network in &networks {
                let score = Accumulator::new(network, &position).evaluate(
                    network,
                    position.side_to_move(),
                    position.occupied().count(),
                );
                assert!(score > 100, "{}, {fen}: {score}", network.name);
            }
        }
    }

    #[test]
    fn malformed_networks_are_refused() {
        assert!(Network::from_bytes(&BUILT_IN[..BUILT_IN.len() - 64], "short").is_err());
        // Hidden weights so large that 32 pieces would overflow.
        let mut huge = BUILT_IN.to_vec();
        huge[HEADER..HEADER + 2].copy_from_slice(&2_000i16.to_le_bytes());
        assert!(Network::from_bytes(&huge, "huge").is_err());
    }

    #[test]
    fn headers_are_checked() {
        let good = synthetic_bytes(&KB4, 4, true, 1, 8);
        assert!(Network::from_bytes(&good, "good").is_ok());
        // A network saved before the header existed.
        let old = Network::from_bytes(&BUILT_IN[HEADER..], "old")
            .err()
            .unwrap();
        assert!(old.contains("no header"), "{old}");
        let broken = |at: usize, bytes: &[u8]| {
            let mut file = good.clone();
            file[at..at + bytes.len()].copy_from_slice(bytes);
            Network::from_bytes(&file, "broken")
        };
        assert!(broken(4, &2u16.to_le_bytes()).is_err(), "format");
        assert!(broken(6, &0u16.to_le_bytes()).is_err(), "no buckets");
        assert!(broken(6, &3u16.to_le_bytes()).is_err(), "bucket 3 of 3");
        assert!(broken(8, &[4]).is_err(), "bucket 4 of 4");
        assert!(broken(40, &[2]).is_err(), "mirroring");
        assert!(broken(42, &256u16.to_le_bytes()).is_err(), "width");
        assert!(broken(44, &0u16.to_le_bytes()).is_err(), "no outputs");
        assert!(broken(44, &33u16.to_le_bytes()).is_err(), "33 outputs");
        assert!(
            broken(44, &8u16.to_le_bytes()).is_err(),
            "8 outputs, 1 in the file"
        );
        assert!(broken(46, &256u16.to_le_bytes()).is_err(), "QA");
        assert!(broken(48, &32u16.to_le_bytes()).is_err(), "QB");
        assert!(broken(50, &410u16.to_le_bytes()).is_err(), "SCALE");
        assert!(Network::from_bytes(&good[..good.len() - 64], "short").is_err());
    }

    #[test]
    fn network_hashes_cover_the_weights() {
        // A network's hash is that of its weights alone, so it is the same
        // with or without a header: the built-in one's, and the hash that
        // the clean data's logs record for clean-kb4-ob8-001.
        assert_eq!(NETWORK.hash, fnv1a(&BUILT_IN[HEADER..]));
        let clean = Network::from_bytes(include_bytes!("../networks/clean.bin"), "clean").unwrap();
        assert_eq!(clean.hash, 0x41b5_dc8b_709f_a569);
    }

    #[test]
    fn the_largest_output_is_exact() {
        // Every output weight at the largest the loader allows, every
        // activation at its ceiling: 2 * HIDDEN terms of QA² * 128, more
        // than 32 bits hold once HIDDEN reaches 256.
        let mut bytes = BUILT_IN.to_vec();
        let buckets = usize::from(u16::from_le_bytes([bytes[6], bytes[7]]));
        let start = HEADER + 2 * (768 * buckets * HIDDEN + HIDDEN);
        for pair in bytes[start..start + 4 * HIDDEN].as_chunks_mut::<2>().0 {
            *pair = (MAX_OUTPUT_WEIGHT as i16).to_le_bytes();
        }
        bytes[start + 4 * HIDDEN..start + 4 * HIDDEN + 2].copy_from_slice(&0i16.to_le_bytes());
        let network = Network::from_bytes(&bytes, "largest").unwrap();
        let accumulator = Accumulator {
            sides: [Layer([QA as i16; HIDDEN]); 2],
            keys: [Key::NONE; 2],
        };
        // (2 * HIDDEN * QA² * 128 / QA) * SCALE / (QA * QB) = 1,600 * HIDDEN.
        assert_eq!(
            accumulator.evaluate(&network, Color::White, 32),
            1_600 * HIDDEN as Score
        );
    }
}
