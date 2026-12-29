// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The evaluation network: a perspective network `(768 x B -> H)x2 -> 1`,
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
//! right as well. A hidden layer of `H` values per side, the
//! accumulator, sums the weights of the inputs present and a bias; the same
//! weights serve both sides. The output reads the side to move's
//! accumulator, then the other, each value through the squared clipped ReLU
//! (`clamp(x, 0, 1)²`), times its output weight, plus a bias.
//!
//! The arithmetic is in integers, quantised as the trainer saves the
//! network: hidden weights and biases times [`QA`], output weights times
//! [`QB`], the output bias times `QA * QB`. An activation is then
//! `clamp(x, 0, QA)²`, scaled by `QA²`; dividing the output sum by `QA`
//! leaves `QA * QB`, the bias's scale, and the scale that the network's file
//! names turns the result into centipawns.
//!
//! A network may have several output buckets, chosen by the number of
//! pieces on the board as bullet's `MaterialCount` does. In a network of
//! format 2, each output bucket holds a stack of small dense layers instead
//! of an output layer, as in bullet's multi-layer example: see [`Stacks`].
//!
//! A move changes at most four inputs, so the search updates the
//! accumulators instead of summing them afresh: see [`Change`]. A king that
//! moves to another bucket, or across the middle of the board in a mirrored
//! network, changes every input of its side's view; that side is then summed
//! again, through a [`Cache`] that holds the sums last made for each bucket.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, LazyLock, RwLock};
use std::time::Duration;
use std::time::SystemTime;

use ferrook_core::threats::{self, ThreatList};
use ferrook_core::{Bitboard, Color, Move, Piece, PieceKind, Position, Square};

use crate::chess960::fnv1a;
use crate::eval::Score;
use crate::memory::{Pages, Rows};
use crate::{order, shared, simd, tune};

/// The width of each side's hidden layer in the narrow networks, such as the
/// smaller built-in one. The arithmetic takes any width `H` that is a multiple of
/// [`STEP`], up to [`MOST_UNITS`].
pub const HIDDEN: usize = 512;
/// What a hidden layer's width is a multiple of.
pub const STEP: usize = 256;
/// The most units that a side's hidden layer may have: those of the wide
/// networks.
pub const MOST_UNITS: usize = 1024;

const _: () = assert!(STEP.is_multiple_of(simd::DOT_STEP));
/// The scale of the hidden layer's weights and biases.
pub(crate) const QA: i32 = 255;
/// The scale of the output weights.
const QB: i32 = 64;
/// Header byte 61 of a network with stacks whose threat and pawn-pair weights
/// stand at twice [`QA`].
const THREATS_TWICE: u8 = 1;
/// How many centipawns a unit of a network's output may stand for. The
/// trainer fits `sigmoid(output)` to `sigmoid(score / 400)` and writes 400;
/// a file may name another scale, which the search's margins then meet.
const SCALES: std::ops::RangeInclusive<u16> = 100..=1000;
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
/// The network file format of one output layer per output bucket.
const FORMAT: u16 = 1;
/// The network file format of a stack of small dense layers per output
/// bucket: see [`Stacks`].
const FORMAT_STACKS: u16 = 2;
/// Header byte 41 of a network whose int8 threat and pawn-pair columns follow
/// its bucketed ones.
const THREATS_INT8: u8 = 2;
/// The scale of a stack layer's weights, int8: 64 per 1.0 (bullet's
/// multi-layer example).
pub(crate) const QW: i32 = 64;
/// The scale of the bytes that a stack's layers pass on: 127 per 1.0 (the
/// products that the first layer reads stand at 254).
pub(crate) const QI: i32 = 127;
/// The scale of a stack layer's sums and biases, int32: 8,128 per 1.0.
pub(crate) const QS: i32 = QI * QW;
/// The most neurons a stack layer may have.
const MAX_STACK_WIDTH: usize = 64;

/// The networks built into the engine, as the build script unpacks and orders
/// them (see [`order`]): `networks/default.bin`, and `networks/many.bin`, with
/// more hidden units, for searches from positions with many men (see
/// [`for_root`]).
static BUILT_IN: &[u8] = &ALIGNED.0;
static BUILT_IN_FOR_MANY: &[u8] = &ALIGNED_FOR_MANY.0;
/// Their [`Network::hash`]es, as the build script worked them out from the
/// files.
const BUILT_IN_HASH: u64 = include!(concat!(env!("OUT_DIR"), "/default.hash"));
const BUILT_IN_HASH_FOR_MANY: u64 = include!(concat!(env!("OUT_DIR"), "/many.hash"));
/// Hashes of what lies in `BUILT_IN` and `BUILT_IN_FOR_MANY` in this build.
const BUILT_IN_KEY: u64 = include!(concat!(env!("OUT_DIR"), "/default.key"));
const BUILT_IN_KEY_FOR_MANY: u64 = include!(concat!(env!("OUT_DIR"), "/many.key"));
const _: () = assert!(order::COLUMNS == threats::NO_INPUT);
static ALIGNED: &Aligned<[u8]> =
    &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/default.nnue")));
static ALIGNED_FOR_MANY: &Aligned<[u8]> =
    &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/many.nnue")));

/// Something that starts where a cache line does, so that the rows of a
/// network file's weights do too.
#[repr(C, align(64))]
struct Aligned<T: ?Sized>(T);

/// The built-in networks, each read on first use.
static BUILT_IN_NETWORK: LazyLock<Arc<Network>> =
    LazyLock::new(|| built_in(BUILT_IN, BUILT_IN_KEY));
static BUILT_IN_NETWORK_FOR_MANY: LazyLock<Arc<Network<MOST_UNITS>>> =
    LazyLock::new(|| built_in(BUILT_IN_FOR_MANY, BUILT_IN_KEY_FOR_MANY));

/// The built-in network in `bytes`. Its rows of weights are shared with the other
/// engines that run now, where that is possible (see [`shared`]).
fn built_in<const H: usize>(bytes: &'static [u8], key: u64) -> Arc<Network<H>> {
    let network = Network::read(bytes, "built-in", shared::copy(bytes, key));
    Arc::new(network.expect("the built-in networks are valid"))
}

/// The network chosen instead of the built-in ones, if any: by the EvalFile
/// option, or by `datagen --net`.
static CHOSEN: RwLock<Option<Arc<Network>>> = RwLock::new(None);

/// The network that searches start with, unless their position has many men
/// (see [`for_root`]): the chosen one, else the smaller built-in one. A search
/// keeps the network it started with.
pub fn current() -> Arc<Network> {
    let chosen = CHOSEN
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    chosen
        .clone()
        .unwrap_or_else(|| Arc::clone(&BUILT_IN_NETWORK))
}

/// Makes `network` the one later searches use, or the built-in ones again
/// for `None`.
pub fn choose(network: Option<Network>) {
    let mut chosen = CHOSEN
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *chosen = network.map(Arc::new);
}

/// Makes the network of the file at `path` the one later searches use, and
/// says whether it is another one than before. The file in use is read again
/// only if it has changed: fastchess names it before every game.
pub fn choose_file(path: &Path) -> Result<(Arc<Network>, bool), String> {
    let now = current();
    let Some(network) = read_if_changed(&now, path)? else {
        return Ok((now, false));
    };
    choose(Some(network));
    Ok((current(), true))
}

/// The network of the file at `path`, unless `now` was read from it and it has
/// not changed since.
fn read_if_changed<const H: usize>(
    now: &Network<H>,
    path: &Path,
) -> Result<Option<Network<H>>, String> {
    let state = file_state(path);
    if state.is_some() && now.file == state && now.name == path.display().to_string() {
        return Ok(None);
    }
    Network::from_file(path).map(Some)
}

/// What tells a file that has changed: its length, when it was last written
/// to, and a hash of samples from all over it, as networks of one shape are of
/// one length, and one copied over another may keep its time.
fn file_state(path: &Path) -> Option<(u64, SystemTime, u64)> {
    const SAMPLES: u64 = 64;
    const SAMPLE: u64 = 4096;
    let mut file = File::open(path).ok()?;
    let about = file.metadata().ok()?;
    let last = about.len().saturating_sub(SAMPLE);
    let mut samples = Vec::new();
    for i in 0..SAMPLES {
        let from = SeekFrom::Start(last * i / (SAMPLES - 1));
        file.seek(from).ok()?;
        let mut sample = file.by_ref().take(SAMPLE);
        sample.read_to_end(&mut samples).ok()?;
    }
    Some((about.len(), about.modified().ok()?, fnv1a(&samples)))
}

/// A hidden layer, or a column of hidden weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Layer<const H: usize>(pub [i16; H]);

/// A column of int8 hidden weights: a threat or pawn-pair input's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Layer8<const H: usize>(pub [i8; H]);

/// The bytes that the small layers read: like [`Layer`]'s values, they begin
/// where a cache line does.
#[repr(C, align(64))]
struct Bytes<const H: usize>([u8; H]);

/// A row of weights as a network file holds it.
///
/// # Safety
///
/// Any bytes must be a valid row.
#[allow(unsafe_code)]
unsafe trait Row {}

// SAFETY: an array of integers, and nothing else, as its length is a
// multiple of its alignment.
#[allow(unsafe_code)]
unsafe impl<const H: usize> Row for Layer<H> {}

// SAFETY: as for `Layer`.
#[allow(unsafe_code)]
unsafe impl<const H: usize> Row for Layer8<H> {}

/// The rows that `bytes` are, where they lie; `None` if they do not start
/// where a row must, or if this machine reads 16 bits the other way round.
#[allow(unsafe_code)]
fn rows_in<T: Row>(bytes: &'static [u8]) -> Option<&'static [T]> {
    // SAFETY: any bytes are a valid row (see `Row`).
    let (before, rows, after) = unsafe { bytes.align_to::<T>() };
    (before.is_empty() && after.is_empty() && cfg!(target_endian = "little")).then_some(rows)
}

/// The weights of the network.
pub struct Network<const H: usize = HIDDEN> {
    /// Where it came from: a file name, or "built-in".
    pub name: String,
    /// The state of the file it was read from, if any.
    file: Option<(u64, SystemTime, u64)>,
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
    /// How many sets of buckets there are, laid out alike, one after the
    /// other. What a side's opponent has left tells which of them the side
    /// uses: see [`Network::set_against`].
    sets: usize,
    /// Whether a side whose king stands on files e–h sees the board
    /// mirrored left to right.
    mirrored: bool,
    /// Whether a king move can change a side's inputs: with buckets or
    /// mirroring.
    refreshes: bool,
    /// The hidden layer's weights, one column of `H` per input,
    /// bucket after bucket.
    hidden_weights: Rows<Layer<H>>,
    hidden_bias: Layer<H>,
    /// The output weights of each output bucket: for the side to move's
    /// activations, then the other side's.
    output_weights: Box<[[Layer<H>; 2]]>,
    /// The output bias of each output bucket.
    output_bias: Box<[i16]>,
    /// A position's pieces, kings included, less two and divided by this,
    /// give its output bucket, as bullet's `MaterialCount` defines it.
    material_divisor: u32,
    /// How many output buckets there are.
    outputs: usize,
    /// Centipawns per unit of the output.
    scale: i32,
    /// In a network of format 2, the dense layers after the accumulator,
    /// which then take the place of the output layers.
    stacks: Option<Stacks<H>>,
    /// The stacks for games of Chess960, in a network that has others for
    /// them.
    chess960: Option<Stacks<H>>,
    /// In a network with threat inputs, their int8 columns: the threats,
    /// then the pawn pairs (`ferrook_core::threats`); none otherwise.
    threat_weights: Rows<Layer8<H>>,
}

/// The dense layers of a network of format 2, one stack per output bucket,
/// as in bullet's multi-layer examples: each perspective's accumulator
/// halves are clipped to [0, 1] and multiplied pairwise into bytes (side to
/// move first, `H` bytes in all), then a layer of `first` neurons,
/// one of `second`, and one output, with the squared clipped ReLU between
/// them. Weights are int8 at [`QW`], inputs bytes at [`QI`] (those of the
/// first layer at twice as much, and its sums of products are halved), sums
/// and biases int32 at [`QS`]: integers, so every build gives the same result.
struct Stacks<const H: usize> {
    first: usize,
    second: usize,
    /// Whether the second layer reads each neuron of the first twice, its
    /// value and its square, both clipped to [0, 1], instead of the square
    /// of its clipped value.
    dual: bool,
    /// Whether the output reads what the second layer reads, too.
    skip: bool,
    /// Per output bucket and neuron, `H` weights.
    first_weights: Box<[i8]>,
    first_bias: Box<[i32]>,
    /// Per output bucket and neuron, a weight for each value the layer reads.
    second_weights: Box<[i8]>,
    second_bias: Box<[i32]>,
    /// Per output bucket, a weight for each value the output reads.
    output_weights: Box<[i8]>,
    output_bias: Box<[i32]>,
    /// For stacks of 16 and 32 neurons, the weights of the first two
    /// layers again, in the order of the vector versions.
    grouped: Option<Grouped>,
}

impl<const H: usize> Stacks<H> {
    /// How many values the second layer reads, and how many the output, in a
    /// network whose header (see [`Network::from_bytes`]) says `dual` and
    /// `skip` of layers of `first` and `second` neurons.
    fn reads(first: usize, second: usize, dual: bool, skip: bool) -> (usize, usize) {
        let by_second = if dual { 2 * first } else { first };
        (by_second, if skip { second + by_second } else { second })
    }

    /// What the second layer reads of the first one's `sums`.
    #[inline(always)]
    fn activate_first(&self, sums: &[i32], out: &mut [u8]) {
        if self.dual {
            let (values, squares) = out.split_at_mut(sums.len());
            for ((value, square), &sum) in values.iter_mut().zip(squares).zip(sums) {
                *value = simd::clipped(sum);
                *square = simd::squared(sum.abs());
            }
        } else {
            for (value, &sum) in out.iter_mut().zip(sums) {
                *value = simd::squared(sum);
            }
        }
    }

    /// The output of `bucket`'s stack on `input`, at [`QS`], for stacks of 16
    /// and 32 neurons whose second layer reads `READ` values. Every length
    /// is a constant, so that the compiler can use vectors throughout.
    #[inline(always)]
    fn output_of<const READ: usize>(
        &self,
        grouped: &Grouped,
        input: &[u8; H],
        bucket: usize,
    ) -> i32 {
        let bias = self.first_bias[16 * bucket..][..16].try_into();
        let sums = simd::first_layer(input, &grouped.first[bucket], bias.expect("16"));
        let mut first = [0; READ];
        self.activate_first(&sums, &mut first);
        let bias = self.second_bias[32 * bucket..][..32].try_into();
        let blocks = 32 * READ / 64;
        let weights = &grouped.second[blocks * bucket..][..blocks];
        let second = simd::second_layer(&first, weights, bias.expect("32")).map(simd::squared);
        let read = if self.skip { 32 + READ } else { 32 };
        let (weights, skipped) = self.output_weights[read * bucket..][..read].split_at(32);
        let mut output = self.output_bias[bucket] + dot(weights, &second);
        if self.skip {
            output += dot(&skipped[..READ], &first);
        }
        output
    }

    /// As [`Stacks::output_of`], for stacks of any size.
    fn output_of_any(&self, input: &[u8; H], bucket: usize) -> i32 {
        let layer = |weights: &[i8], bias: &[i32], inputs: &[u8], neurons: usize| -> Vec<i32> {
            (bucket * neurons..(bucket + 1) * neurons)
                .map(|row| bias[row] + dot(&weights[row * inputs.len()..][..inputs.len()], inputs))
                .collect()
        };
        let (by_second, by_output) = Self::reads(self.first, self.second, self.dual, self.skip);
        let mut first = vec![0; by_second];
        // As in `simd::first_layer`: half the products, to the nearest.
        let sums: Vec<i32> = self.first_bias[bucket * self.first..][..self.first]
            .iter()
            .zip(
                self.first_weights[bucket * self.first * H..]
                    .as_chunks::<H>()
                    .0,
            )
            .map(|(&bias, weights)| (2 * bias + 1 + dot(weights, input)) >> 1)
            .collect();
        self.activate_first(&sums, &mut first);
        let sums = layer(&self.second_weights, &self.second_bias, &first, self.second);
        // The output reads the second layer, then what that one reads.
        let mut read: Vec<u8> = sums.into_iter().map(simd::squared).collect();
        read.extend(first);
        let weights = &self.output_weights[by_output * bucket..][..by_output];
        self.output_bias[bucket] + dot(weights, &read[..by_output])
    }
}

/// The sum of the products of `weights` and `inputs`.
#[inline(always)]
fn dot(weights: &[i8], inputs: &[u8]) -> i32 {
    weights
        .iter()
        .zip(inputs)
        .map(|(&weight, &input)| i32::from(weight) * i32::from(input))
        .sum()
}

/// The weights of stacks of 16 and 32 neurons in the order that
/// [`simd::first_layer`] and [`simd::second_layer`] take, per output
/// bucket.
struct Grouped {
    first: Box<[simd::FirstWeights]>,
    second: Box<[simd::Block]>,
}

/// `rows` (one row of `inputs` weights per neuron, `outputs` neurons per
/// output bucket) in the order of [`simd::portable::dense`]: per output
/// bucket, for each group of four inputs, the four weights of each neuron.
fn grouped(rows: &[i8], inputs: usize, outputs: usize) -> Vec<i8> {
    let mut grouped = Vec::with_capacity(rows.len());
    for bucket in rows.chunks_exact(inputs * outputs) {
        for group in 0..inputs / 4 {
            for row in bucket.chunks_exact(inputs) {
                grouped.extend_from_slice(&row[4 * group..4 * group + 4]);
            }
        }
    }
    grouped
}

impl<const H: usize> Network<H> {
    /// Reads a network file: a header of [`HEADER`] bytes, then the weights
    /// as the trainer saves them, little-endian `i16`s: the hidden weights
    /// input by input, bucket after bucket, the hidden biases, the output
    /// weights, the output bias, then padding up to a multiple of 64 bytes
    /// (bullet fills it with the word "bullet", repeated). In format 2 the
    /// stacks take the output layers' place: per output bucket and layer,
    /// the int8 weights a neuron at a time, then the int32 biases (see
    /// [`Stacks`]).
    ///
    /// The header (the trainer's `netfile.rs` writes it): the magic `FRKN`;
    /// the format version (u16 at byte 4); the number of input buckets (u16
    /// at 6); the bucket of each king square of files a–d, rank 1 first (32
    /// bytes at 8), files e–h taking the bucket of their mirror image; 1 at
    /// byte 40 if a side's view is mirrored when its king stands on files
    /// e–h; the hidden layer's width (u16 at 42); the number of output
    /// buckets (u16 at 44); QA and QB (u16s at 46 and 48); the centipawns a
    /// unit of the output stands for (u16 at 50, one of [`SCALES`]); in
    /// format 2, the widths of the stacks' two dense layers (u16s at 52 and
    /// 54); the hidden units that the threat and pawn-pair inputs feed, if
    /// only the first ones (u16 at 56); what the layers read (byte 58: 1 for
    /// [`Stacks::dual`] plus 2 for [`Stacks::skip`]); 1 at byte 59 if every
    /// input bucket comes twice, first for a side whose opponent has no queen,
    /// then for one whose opponent has, and 2 if it comes three times, first for
    /// a side whose opponent has neither queen nor rook, then for one whose
    /// opponent has a rook, but no queen, then for one whose opponent has a
    /// queen; 1 at byte 61 if the threat and pawn-pair weights stand at twice
    /// QA, which a network with stacks may have; at byte 62, only in the
    /// engine's own copy of its network, how [`order`] has ordered those that
    /// feed every unit; and 1 at byte 63 if a second set of stacks, the one for
    /// games of Chess960, follows the padding, and padding again. Every field
    /// must be one this engine runs.
    ///
    /// Refuses a network whose integer arithmetic could overflow: see
    /// [`Accumulator`] and [`Accumulator::evaluate`] for the bounds.
    pub fn from_bytes(bytes: &[u8], name: &str) -> Result<Self, String> {
        Self::read(bytes, name, None)
    }

    /// The same. If `shared` is given, `bytes` again where several engines use
    /// them, the network uses its rows of weights there.
    fn read(bytes: &[u8], name: &str, shared: Option<&'static [u8]>) -> Result<Self, String> {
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
        if format != FORMAT && format != FORMAT_STACKS {
            return Err(format!(
                "network format {format}, where this engine reads {FORMAT} and {FORMAT_STACKS}"
            ));
        }
        // Format 2's stack widths, in fields format 1 leaves at zero.
        let (first, second) = (usize::from(word(52)), usize::from(word(54)));
        if format == FORMAT_STACKS
            && !((1..=MAX_STACK_WIDTH).contains(&first) && (1..=MAX_STACK_WIDTH).contains(&second))
        {
            return Err(format!("stack layers of {first} and {second}"));
        }
        let bucket_count = usize::from(word(6));
        let sets = match bytes[59] {
            more @ 0..=2 => 1 + usize::from(more),
            other => return Err(format!("{} sets of input buckets", 1 + usize::from(other))),
        };
        if bucket_count == 0 || bucket_count % sets != 0 || bucket_count / sets > MAX_BUCKETS {
            return Err(format!("{bucket_count} input buckets"));
        }
        let layout = &bytes[8..40];
        if let Some(bucket) = layout
            .iter()
            .find(|&&b| usize::from(b) >= bucket_count / sets)
        {
            return Err(format!(
                "the layout names bucket {bucket}, of {}",
                bucket_count / sets
            ));
        }
        let mirrored = match bytes[40] {
            0 => false,
            1 => true,
            other => return Err(format!("a mirroring flag of {other}")),
        };
        // Byte 41: 2 when the threat and pawn-pair inputs follow the
        // bucketed piece-square ones, their weights int8. (1, the same in 16
        // bits, is no longer read.)
        let threat_inputs = match bytes[41] {
            0 => false,
            THREATS_INT8 => true,
            other => return Err(format!("an inputs flag of {other}")),
        };
        let hidden = usize::from(word(42));
        if hidden != H {
            return Err(format!(
                "a hidden layer of {hidden}, where this engine has {H}"
            ));
        }
        // Bytes 56-57: the hidden units the threat inputs feed when they feed
        // only the first ones (0 when they feed all, or there are none). The
        // others then get weights of zero.
        let fed = match usize::from(word(56)) {
            0 => H,
            fed if threat_inputs && fed < H && fed.is_multiple_of(8) => fed,
            other => return Err(format!("threat inputs feeding {other} units")),
        };
        let (dual, skip) = (bytes[58] & 1 != 0, bytes[58] & 2 != 0);
        if bytes[58] > 3 || (bytes[58] != 0 && format != FORMAT_STACKS) {
            return Err(format!("a stacks flag of {}", bytes[58]));
        }
        if bytes[60] == 1 {
            return Err(
                "packed as the source code holds the built-in network: the trainer's \
                        `pack --plain` makes a network file of it"
                    .into(),
            );
        }
        // In memory, a network with stacks always has them so.
        let twice = bytes[61] == THREATS_TWICE;
        if bytes[61] > THREATS_TWICE || twice && !(threat_inputs && format == FORMAT_STACKS) {
            return Err(format!(
                "a scale flag of {} for the threat weights",
                bytes[61]
            ));
        }
        // The order of the threat columns: the units' own in a file.
        let ordered = match bytes[order::LANES] {
            0 => 1,
            lanes @ (2 | 4) if threat_inputs && fed == H => usize::from(lanes),
            other => return Err(format!("threat weights in an order for {other} lanes")),
        };
        if bytes[60] != 0 {
            return Err("header byte 60, which is unused, is not zero".into());
        }
        let two_sets = match bytes[63] {
            0 => false,
            1 if format == FORMAT_STACKS => true,
            other => return Err(format!("a flag of {other} for the stacks of Chess960")),
        };
        let outputs = usize::from(word(44));
        if !(1..=MAX_OUTPUT_BUCKETS).contains(&outputs) {
            return Err(format!("{outputs} output buckets"));
        }
        let quantisation = (word(46), word(48));
        if quantisation != (QA as u16, QB as u16) {
            return Err(format!(
                "quantisation {quantisation:?}, where this engine has ({QA}, {QB})"
            ));
        }
        let scale = word(50);
        if !SCALES.contains(&scale) {
            return Err(format!("a scale of {scale}, not one of {SCALES:?}"));
        }
        let bucketed = 768 * bucket_count;
        let threat_bytes = if threat_inputs {
            (threats::THREATS + threats::PAIRS) * fed
        } else {
            0
        };
        let (read_by_second, read_by_output) = Stacks::<H>::reads(first, second, dual, skip);
        let output_bytes = if format == FORMAT_STACKS {
            let weights = first * H + second * read_by_second + read_by_output;
            outputs * (weights + 4 * (first + second + 1))
        } else {
            2 * outputs * (2 * H + 1)
        };
        let one_set =
            HEADER + (2 * (bucketed * H + H) + threat_bytes + output_bytes).next_multiple_of(64);
        let length = one_set + usize::from(two_sets) * output_bytes.next_multiple_of(64);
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
        // The 16-bit values: the bucketed columns, then, after the int8
        // threat columns if any, the rest.
        let (head, tail) = weights.split_at(2 * bucketed * H);
        let (threat_block, rest) = tail.split_at(threat_bytes);
        fn numbers(bytes: &[u8]) -> impl Iterator<Item = i16> {
            let pairs = bytes.as_chunks::<2>().0.iter();
            pairs.map(|&pair| i16::from_le_bytes(pair))
        }
        // The rows of a narrower network lack units, so they cannot be used
        // where they lie.
        let shared = shared
            .filter(|_| hidden == H)
            .map(|bytes| bytes[HEADER..].split_at(head.len()));
        let hidden_weights = match shared.and_then(|(head, _)| rows_in::<Layer<H>>(head)) {
            Some(rows) => Rows::Shared(rows),
            None => {
                let mut rows = Pages::new(bucketed, || Layer([0; H]));
                let mut values = numbers(head);
                for row in rows.iter_mut() {
                    for (slot, value) in row.0[..hidden].iter_mut().zip(&mut values) {
                        *slot = value;
                    }
                }
                Rows::Own(rows)
            }
        };
        let mut values = numbers(rest);
        let mut layer = || {
            let mut layer = Layer([0; H]);
            for (slot, value) in layer.0.iter_mut().zip(&mut values) {
                *slot = value;
            }
            layer
        };
        let hidden_bias = layer();
        let double = threat_inputs && format == FORMAT_STACKS && !twice;
        let most = i8::MAX / 2;
        if double
            && threat_block
                .iter()
                .any(|&byte| (byte as i8).unsigned_abs() > most as u8)
        {
            return Err(format!(
                "a threat weight beyond {most} (train with --threat-clip {most})"
            ));
        }
        let threat_rows = shared
            .filter(|_| !double && fed == H && ordered == simd::lanes())
            .map(|(_, tail)| &tail[..threat_bytes]);
        let threat_weights = match threat_rows.and_then(rows_in::<Layer8<H>>) {
            Some(rows) => Rows::Shared(rows),
            None => {
                let factor = if double { 2 } else { 1 };
                let places = |lanes| -> Vec<usize> {
                    let eights = 0..H / 8;
                    eights.map(|eight| order::place_of(eight, lanes)).collect()
                };
                let (from, to) = (places(ordered), places(simd::lanes()));
                let mut rows = Pages::new(threat_bytes / fed, || Layer8([0; H]));
                for (row, column) in rows.iter_mut().zip(threat_block.chunks_exact(fed)) {
                    let (own, column) = (row.0.as_chunks_mut::<8>().0, column.as_chunks::<8>().0);
                    for (&from, &to) in from.iter().zip(&to).take(column.len()) {
                        own[to] = column[from].map(|byte| factor * byte as i8);
                    }
                }
                Rows::Own(rows)
            }
        };
        let (output_weights, output_bias, stacks, chess960) = if format == FORMAT_STACKS {
            let read = |mut rest: &[u8]| {
                let mut take = |count: usize| -> Box<[i8]> {
                    let (taken, left) = rest.split_at(count);
                    rest = left;
                    taken.iter().map(|&byte| byte as i8).collect()
                };
                let first_weights = take(outputs * first * H);
                let first_bias = words(&take(4 * outputs * first));
                let second_weights = take(outputs * second * read_by_second);
                let second_bias = words(&take(4 * outputs * second));
                let output_weights = take(outputs * read_by_output);
                let output_bias = words(&take(4 * outputs));
                let grouped = ((first, second) == (16, 32)).then(|| Grouped {
                    first: grouped(&first_weights, H, first)
                        .chunks_exact(16 * H)
                        .map(simd::FirstWeights::new)
                        .collect(),
                    second: simd::in_blocks(&grouped(&second_weights, read_by_second, second)),
                });
                Stacks {
                    grouped,
                    first,
                    second,
                    dual,
                    skip,
                    first_weights,
                    first_bias,
                    second_weights,
                    second_bias,
                    output_weights,
                    output_bias,
                }
            };
            let standard = read(&rest[2 * H..]);
            let chess960 = two_sets.then(|| read(&bytes[one_set..]));
            (Box::default(), Box::default(), Some(standard), chess960)
        } else {
            let output_weights: Box<[[Layer<H>; 2]]> =
                (0..outputs).map(|_| [layer(), layer()]).collect();
            let output_bias: Box<[i16]> = (0..outputs)
                .map(|_| values.next().expect("the length was checked"))
                .collect();
            (output_weights, output_bias, None, None)
        };
        let network = Network {
            name: name.to_string(),
            file: None,
            hash: if std::ptr::eq(bytes, BUILT_IN) {
                BUILT_IN_HASH
            } else if std::ptr::eq(bytes, BUILT_IN_FOR_MANY) {
                BUILT_IN_HASH_FOR_MANY
            } else {
                fnv1a(weights)
            },
            buckets,
            bucket_count,
            sets,
            mirrored,
            refreshes: bucket_count > 1 || mirrored,
            hidden_weights,
            hidden_bias,
            output_weights,
            output_bias,
            material_divisor: 32u32.div_ceil(outputs as u32),
            outputs,
            scale: i32::from(scale),
            stacks,
            chess960,
            threat_weights,
        };
        network.check_bounds()?;
        Ok(network)
    }

    /// Reads a network file.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        let file = file_state(path);
        let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        let network = Self::from_bytes(&bytes, &path.display().to_string())
            .map_err(|why| format!("{}: {why}", path.display()))?;
        Ok(Network { file, ..network })
    }

    /// Checks that no sum can overflow. An accumulator value is a bias plus
    /// at most one weight per piece, in 16 bits. An output weight times an
    /// activation must fit in 16 bits too; [`simd::dot`] then sums the
    /// output terms exactly, whatever the width.
    fn check_bounds(&self) -> Result<(), String> {
        let largest = |layer: &Layer<H>| {
            layer
                .0
                .iter()
                .map(|w| i32::from(*w).abs())
                .max()
                .unwrap_or(0)
        };
        // The bucketed columns are summed in 16 bits. (The threat and pair
        // inputs, summed apart, need no check: see `ThreatSums`.)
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
        // A stack layer's sum is a bias, in the first layer twice one, plus at
        // most H products of a byte and an int8 weight, under 2^25: biases
        // within 2^24 keep it far from overflowing 32 bits.
        for stacks in self.stacks.iter().chain(&self.chess960) {
            let biases = stacks
                .first_bias
                .iter()
                .chain(&*stacks.second_bias)
                .chain(&*stacks.output_bias);
            if biases.map(|b| b.unsigned_abs()).max().unwrap_or(0) > 1 << 24 {
                return Err("a stack layer's bias exceeds 2^24".into());
            }
        }
        Ok(())
    }

    /// Whether the network has the threat and pawn-pair inputs (see
    /// [`ThreatSums`]).
    pub fn has_threats(&self) -> bool {
        !self.threat_weights.is_empty()
    }

    /// The stacks, if the network has any, for games that began from the usual
    /// position or from another arrangement.
    fn stacks_for(&self, rearranged: bool) -> Option<&Stacks<H>> {
        let own = self.chess960.as_ref().filter(|_| rearranged);
        own.or(self.stacks.as_ref())
    }

    /// The output bucket of a position of `pieces` pieces, kings included.
    fn bucket(&self, pieces: u32) -> usize {
        let bucket = (pieces.saturating_sub(2) / self.material_divisor) as usize;
        bucket.min(self.outputs - 1)
    }

    /// The output in centipawns of `bucket` for the sum `sum` of its output
    /// layer's terms.
    fn output(&self, bucket: usize, sum: i64) -> Score {
        let output = sum / i64::from(QA) + i64::from(self.output_bias[bucket]);
        (output * i64::from(self.scale) / i64::from(QA * QB)) as Score
    }

    /// What `perspective`'s king on `king` makes of that side's inputs, in the
    /// set `set` of the buckets.
    fn key(&self, perspective: Color, king: Square, set: usize) -> Key {
        let own = seen_by(perspective, king.index());
        Key {
            offset: 768 * usize::from(self.buckets[own]) + set * self.set_size(),
            flip: if self.mirrored && own % 8 > 3 { 7 } else { 0 },
        }
    }

    /// [`Network::key`] for `perspective` in `position`.
    fn key_in(&self, perspective: Color, position: &Position) -> Key {
        let pieces = |kind| position.pieces(!perspective, kind).0;
        let left = Heaviest::of(pieces(PieceKind::Queen), pieces(PieceKind::Rook));
        self.key(
            perspective,
            position.king(perspective),
            self.set_against(left),
        )
    }

    /// The set of buckets for a side whose opponent has `left`: with two sets
    /// a queen makes the difference, with three a rook does too.
    fn set_against(&self, left: Heaviest) -> usize {
        match self.sets {
            1 => 0,
            2 => usize::from(left == Heaviest::Queen),
            _ => left as usize,
        }
    }

    /// How many columns the buckets of a set have.
    fn set_size(&self) -> usize {
        768 * self.bucket_count / self.sets
    }

    /// Where a [`Cache`] keeps `perspective`'s sums for `key`.
    fn slot(&self, perspective: Color, key: Key) -> usize {
        let bucket = key.offset / 768;
        (perspective.index() * self.bucket_count + bucket) * 2 + usize::from(key.flip != 0)
    }
}

/// Little-endian `i32`s from their bytes (as `i8`s).
fn words(bytes: &[i8]) -> Box<[i32]> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| i32::from_le_bytes(word.map(|byte| byte as u8)))
        .collect()
}

/// The heaviest piece that a side has left besides its king, as far as sets
/// of input buckets go by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
enum Heaviest {
    /// Neither a queen nor a rook.
    Minor,
    Rook,
    Queen,
}

impl Heaviest {
    /// For a side with these queens and rooks (bitboards).
    fn of(queens: u64, rooks: u64) -> Heaviest {
        if queens != 0 {
            Heaviest::Queen
        } else if rooks != 0 {
            Heaviest::Rook
        } else {
            Heaviest::Minor
        }
    }
}

/// How a side's inputs are numbered, as its king's square says and, in a
/// network with several sets of buckets, what its opponent has left: the first
/// column of its bucket, and the XOR that mirrors a square left to right (7),
/// or leaves it as it is (0).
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

/// The input for `piece` on `square`, as `perspective` numbers it by `key`.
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
pub struct Accumulator<const H: usize = HIDDEN> {
    /// White's, then Black's.
    sides: [Layer<H>; 2],
    /// How each side's inputs are numbered, White's then Black's.
    keys: [Key; 2],
}

/// Which sides an update left for [`Accumulator::refresh`], White's then
/// Black's: those whose `Key` the move changed.
pub type Refresh = [bool; 2];

impl<const H: usize> Accumulator<H> {
    /// Sums the accumulators of `position` afresh.
    pub fn new(network: &Network<H>, position: &Position) -> Accumulator<H> {
        let keys = Color::ALL.map(|perspective| network.key_in(perspective, position));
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
    /// A side whose king moved to another bucket or mirroring, or whose
    /// opponent lost or won a piece that puts the side in another set of
    /// buckets, sees every input change: its layer is left alone and the
    /// result says so, and the caller sums it again with
    /// [`Accumulator::refresh`], from the board after the move.
    #[must_use]
    pub fn apply_from(
        &mut self,
        parent: &Accumulator<H>,
        network: &Network<H>,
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
        let size = network.set_size();
        for &(piece, square) in change.added() {
            if piece.kind() == PieceKind::King {
                let side = piece.color().index();
                let set = if network.sets > 1 {
                    parent.keys[side].offset / size
                } else {
                    0
                };
                self.keys[side] = network.key(piece.color(), square, set);
                refresh[side] = self.keys[side] != parent.keys[side];
            }
        }
        if network.sets > 1 {
            for side in 0..2 {
                if let Some(left) = change.against[side] {
                    let offset = &mut self.keys[side].offset;
                    let before = *offset;
                    *offset = before % size + network.set_against(left) * size;
                    refresh[side] |= *offset != before;
                }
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

    /// `perspective`'s layer after `change`, from `parent`'s, its inputs
    /// numbered by `key` before and after the move.
    #[inline(always)]
    fn update(
        &mut self,
        parent: &Accumulator<H>,
        network: &Network<H>,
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
        network: &Network<H>,
        cache: &mut Cache<H>,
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

    /// The evaluation for the side to move in `position`, which this
    /// accumulator belongs to, in standard chess: [`Accumulator::evaluate`], or in a network
    /// with threat inputs [`Accumulator::evaluate_with`] their sums for
    /// `position` taken afresh. For tests.
    #[cfg(test)]
    pub fn evaluate_position(&self, network: &Network<H>, position: &Position) -> Score {
        let (side, pieces) = (position.side_to_move(), position.occupied().count());
        if network.has_threats() {
            let sums = ThreatSums::new(network, &threats::Board::from_position(position));
            self.evaluate_with(network, &sums, side, pieces, false)
        } else {
            self.evaluate(network, side, pieces, false)
        }
    }

    /// [`Accumulator::evaluate`] with the threat and pawn-pair sums `sums`
    /// added to each side's layer, in the loop that sums the output (see
    /// [`simd::dot_shifted`] and [`simd::pairwise_shifted`]).
    pub fn evaluate_with(
        &self,
        network: &Network<H>,
        sums: &ThreatSums<H>,
        side: Color,
        pieces: u32,
        rearranged: bool,
    ) -> Score {
        let bucket = network.bucket(pieces);
        if let Some(stacks) = network.stacks_for(rearranged) {
            return self.evaluate_stacks(network, stacks, Some(sums), side, bucket);
        }
        let [ours_weights, theirs_weights] = &network.output_weights[bucket];
        let sum_for = |side: Color, weights: &Layer<H>| -> i64 {
            let s = side.index();
            simd::dot_shifted(&self.sides[s].0, &sums.sides[s], &weights.0)
        };
        network.output(
            bucket,
            sum_for(side, ours_weights) + sum_for(!side, theirs_weights),
        )
    }

    /// The network's output in centipawns, for `side` to move in a position
    /// of `pieces` pieces, kings included, which pick the output bucket, in a
    /// game of Chess960 or not.
    ///
    /// [`simd::dot`] sums the terms exactly in 64 bits, where even the
    /// widest network's largest output is far from overflowing.
    pub fn evaluate(
        &self,
        network: &Network<H>,
        side: Color,
        pieces: u32,
        rearranged: bool,
    ) -> Score {
        let bucket = network.bucket(pieces);
        if let Some(stacks) = network.stacks_for(rearranged) {
            return self.evaluate_stacks(network, stacks, None, side, bucket);
        }
        let [ours_weights, theirs_weights] = &network.output_weights[bucket];
        let ours = &self.sides[side.index()];
        let theirs = &self.sides[(!side).index()];
        let sum = simd::dot(&ours.0, &ours_weights.0) + simd::dot(&theirs.0, &theirs_weights.0);
        network.output(bucket, sum)
    }

    /// The output of `bucket`'s stack among `stacks`, `network`'s own (see
    /// [`Stacks`]), in centipawns, for `side` to move, `sums` added to each
    /// side's layer in a network with threat inputs (see
    /// [`simd::pairwise_shifted`]).
    fn evaluate_stacks(
        &self,
        network: &Network<H>,
        stacks: &Stacks<H>,
        sums: Option<&ThreatSums<H>>,
        side: Color,
        bucket: usize,
    ) -> Score {
        let mut input = Bytes([0; H]);
        let input = &mut input.0;
        for (half, side) in input.chunks_exact_mut(H / 2).zip([side, !side]) {
            let layer = &self.sides[side.index()];
            match sums {
                Some(sums) => simd::pairwise_shifted(layer, &sums.sides[side.index()], half),
                None => simd::pairwise(layer, half),
            }
        }
        let output = match &stacks.grouped {
            Some(grouped) if stacks.dual => stacks.output_of::<32>(grouped, input, bucket),
            Some(grouped) => stacks.output_of::<16>(grouped, input, bucket),
            None => stacks.output_of_any(input, bucket),
        };
        (i64::from(output) * i64::from(network.scale) / i64::from(QS)) as Score
    }
}

/// The most threat and pawn-pair inputs that a side sees in a position with
/// `pawns` pawns that a game can reach. A queen or a knight attacks at most 8
/// others, a rook or a bishop 4, a pawn 2 (a slider only the first piece in
/// each direction): 40 for the queen, rooks, bishops and knights that each
/// side starts with, and 8 for each of the other pawns, promoted to queens or
/// knights. And every two pawns are a pair.
const fn most_inputs(pawns: i32) -> i32 {
    2 * 40 + 2 * pawns + 8 * (16 - pawns) + pawns * (pawns - 1) / 2
}
/// The most with any number of pawns: 232, with all 16.
const MAX_INPUTS: i32 = {
    let (mut most, mut pawns) = (0, 0);
    while pawns <= 16 {
        if most_inputs(pawns) > most {
            most = most_inputs(pawns);
        }
        pawns += 1;
    }
    most
};
/// So the sums of int8 weights stay far enough within 16 bits for
/// [`simd::pairwise_shifted`], too.
const _: () = assert!(MAX_INPUTS * 128 <= i16::MAX as i32 - 2 * QA);

/// The threat and pawn-pair part of both sides' hidden layers, in a network
/// with those inputs (see [`ferrook_core::threats`]): the sums of their
/// columns in 16 bits, which hold them whatever the weights are (see
/// [`MAX_INPUTS`]), added to the piece-square layers at evaluation
/// ([`Accumulator::evaluate_with`]). With stacks they stand at twice [`QA`].
///
/// They begin where a cache line does, so that no vector of them lies in two.
#[derive(Clone, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct ThreatSums<const H: usize = HIDDEN> {
    /// White's, then Black's.
    sides: [[i16; H]; 2],
    /// Which way each side saw the board (see [`threats::mirror_of`]).
    mirrors: [usize; 2],
}

impl<const H: usize> ThreatSums<H> {
    /// The sums for `board`, afresh.
    pub fn new(network: &Network<H>, board: &threats::Board) -> ThreatSums<H> {
        let mut sums = ThreatSums {
            sides: [[0; H]; 2],
            mirrors: Color::ALL.map(|side| board.mirror(side)),
        };
        for side in Color::ALL {
            sums.sum(network, board, side);
        }
        sums
    }

    /// `side`'s sums for `board`, afresh.
    fn sum(&mut self, network: &Network<H>, board: &threats::Board, side: Color) {
        let columns = &network.threat_weights;
        let sums = &mut self.sides[side.index()];
        // Long enough for any position: at most 8 threats by each of 30 pieces
        // beside the kings, and 120 pairs of 16 pawns.
        let mut inputs = [0; 512];
        let mut count = 0;
        let mut list = |input: usize| {
            simd::prefetch_column(columns, input);
            inputs[count] = input as u32;
            count += 1;
        };
        board.threats(side, &mut list);
        board.pairs(side, |input| list(threats::THREATS + input));
        if simd::in_pairs() && !count.is_multiple_of(2) {
            inputs[count] = threats::NO_INPUT as u32;
            count += 1;
        }
        simd::accumulate(sums, &[0; H], columns, &[], &inputs[..count]);
    }

    /// The sums after a move, from `parent`, those before it. `board`, the
    /// board before the move, is played forward by `change`, and what that
    /// breaks and makes goes into `list` (see
    /// [`threats::Board::list_move`]). It is numbered for both sides first,
    /// so that the columns come from memory while the numbering goes on;
    /// then each side's go onto the parent's sums in one pass (see
    /// [`simd::accumulate`]). A side whose
    /// king crosses the middle sees the board the other way round, every
    /// input changed: its sums are taken afresh from the board after the
    /// move.
    pub fn apply_from(
        &mut self,
        parent: &ThreatSums<H>,
        network: &Network<H>,
        board: &mut threats::Board,
        change: &Change,
        list: &mut ThreatList,
    ) {
        let mut mirrors = parent.mirrors;
        for &(piece, square) in change.added() {
            if piece.kind() == PieceKind::King {
                mirrors[piece.color().index()] = threats::mirror_of(square);
            }
        }
        self.mirrors = mirrors;
        change.play(board, list);
        for side in Color::ALL {
            list.number(side, mirrors[side.index()], |input| {
                simd::prefetch_column(&network.threat_weights, input);
            });
        }
        for side in Color::ALL {
            let s = side.index();
            if mirrors[s] == parent.mirrors[s] {
                let [broken, made] = list.inputs(side, simd::in_pairs());
                let columns = &network.threat_weights;
                simd::accumulate(&mut self.sides[s], &parent.sides[s], columns, broken, made);
            } else {
                self.sum(network, board, side);
            }
        }
    }
}

/// The accumulator cache of a search thread, the "Finny tables" of Cosmo
/// Bobak's "NNUE performance improvements" (1 June 2024): for each side and
/// each `Key` it can have, the layer last summed there and the board it was
/// summed for. Summing a side again then adds and removes only the pieces
/// that differ between that board and the new one. Each entry starts as the
/// bias over an empty board.
pub struct Cache<const H: usize = HIDDEN> {
    entries: Box<[CacheEntry<H>]>,
}

#[derive(Clone)]
struct CacheEntry<const H: usize> {
    layer: Layer<H>,
    pieces: [u64; 12],
}

impl<const H: usize> Cache<H> {
    /// An empty cache for `network`.
    pub fn new(network: &Network<H>) -> Cache<H> {
        let entry = CacheEntry {
            layer: network.hidden_bias,
            pieces: [0; 12],
        };
        Cache {
            entries: vec![entry; 2 * network.bucket_count * 2].into_boxed_slice(),
        }
    }

    /// Sets `out` to `perspective`'s layer for the board of `pieces`, its
    /// inputs numbered by `key`.
    fn refresh(
        &mut self,
        network: &Network<H>,
        perspective: Color,
        key: Key,
        pieces: &[u64; 12],
        out: &mut Layer<H>,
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    /// The moving piece, or the castling king, comes first.
    removed: [(Piece, Square); 2],
    added: [(Piece, Square); 2],
    /// How many of the removed and of the added ones count.
    counts: [u8; 2],
    /// What White's opponent, then Black's, has left after the move, if it
    /// is not what that side had before.
    against: [Option<Heaviest>; 2],
}

impl Change {
    /// No change: a null move.
    pub const NONE: Change = Change {
        removed: [Change::NOTHING; 2],
        added: [Change::NOTHING; 2],
        counts: [0; 2],
        against: [None; 2],
    };

    /// What stands in a place that does not count.
    const NOTHING: (Piece, Square) = (Piece::WhitePawn, Square::A1);

    /// What `mv`, legal in `position`, changes.
    pub fn of(position: &Position, mv: Move) -> Change {
        let from = mv.from();
        let to = mv.to();
        let moving = position.piece_at(from).expect("a move starts on a piece");
        let us = moving.color();
        let on_rank = |file: u8, rank: u8| Square::from_coords(file, rank).expect("a square");
        if mv.is_castling() {
            // The move goes from the king to the rook.
            let [king_to, rook_to] = mv.castled();
            let rook = Piece::new(us, PieceKind::Rook);
            return Change {
                removed: [(moving, from), (rook, to)],
                added: [(moving, king_to), (rook, rook_to)],
                counts: [2, 2],
                against: [None; 2],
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
        // Taking a queen or a rook can leave the opponent less, promoting to
        // one can give the mover more.
        let of = |side: Color, without: u64| {
            let pieces = |kind| position.pieces(side, kind).0 & !without;
            Heaviest::of(pieces(PieceKind::Queen), pieces(PieceKind::Rook))
        };
        let mut against = [None; 2];
        if let Some((piece, square)) = captured
            && matches!(piece.kind(), PieceKind::Queen | PieceKind::Rook)
        {
            let left = of(!us, 1 << square.index());
            against[us.index()] = (left != of(!us, 0)).then_some(left);
        }
        if let Some(kind @ (PieceKind::Queen | PieceKind::Rook)) = mv.promotion() {
            let made = match kind {
                PieceKind::Queen => Heaviest::Queen,
                _ => Heaviest::Rook,
            };
            let before = of(us, 0);
            against[(!us).index()] = (made > before).then_some(made);
        }
        Change {
            removed: [(moving, from), captured.unwrap_or(Change::NOTHING)],
            added: [(arriving, to), Change::NOTHING],
            counts: [1 + u8::from(captured.is_some()), 1],
            against,
        }
    }

    fn removed(&self) -> &[(Piece, Square)] {
        &self.removed[..usize::from(self.counts[0]).min(2)]
    }

    fn added(&self) -> &[(Piece, Square)] {
        &self.added[..usize::from(self.counts[1]).min(2)]
    }

    /// Makes the change on `board`, and leaves in `list` the threats and
    /// pawn pairs that it breaks and makes.
    fn play(&self, board: &mut threats::Board, list: &mut ThreatList) {
        list.clear();
        match (self.removed(), self.added()) {
            (&[from], &[to]) => board.list_move(from, None, to, list),
            (&[from, captured], &[to]) => board.list_move(from, Some(captured), to, list),
            (&[king, rook], &[king_to, rook_to]) => {
                board.list_castling([king, rook], [king_to, rook_to], list);
            }
            // A null move.
            _ => {}
        }
    }

    /// Takes the change back on `board`: the board before the move, from
    /// the board after it.
    pub fn undo_board(&self, board: &mut threats::Board) {
        for &(_, square) in self.added() {
            board.take(square);
        }
        for &(piece, square) in self.removed() {
            board.put(square, piece);
        }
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

/// A network at work on the positions of a line of play, one a ply.
pub struct Line<const H: usize> {
    network: Arc<Network<H>>,
    /// Per ply, the accumulator for the position there, valid where the
    /// search says so; the root's always is.
    accumulators: Box<[Accumulator<H>]>,
    /// Per ply likewise, in a network with threat inputs, their sums (see
    /// [`ThreatSums`]); empty for any other network.
    threat_sums: Box<[ThreatSums<H>]>,
    /// The sums kept for each king bucket, for this thread's refreshes.
    cache: Cache<H>,
    /// Whether the game began from another arrangement of the pieces than the
    /// usual one, for which a network may have stacks of its own.
    rearranged: bool,
}

impl<const H: usize> Line<H> {
    /// `network` at work on lines of up to `plies` positions from `root` on.
    fn new(network: Arc<Network<H>>, root: &Position, plies: usize, rearranged: bool) -> Line<H> {
        let threat_sums = if network.has_threats() {
            let root = ThreatSums::new(&network, &threats::Board::from_position(root));
            vec![root; plies].into_boxed_slice()
        } else {
            Box::new([])
        };
        Line {
            accumulators: vec![Accumulator::new(&network, root); plies].into_boxed_slice(),
            threat_sums,
            cache: Cache::new(&network),
            network,
            rearranged,
        }
    }

    /// The evaluation of `position`, the one at `ply` of the line, for the
    /// side to move, once the accumulators are brought up to date from the
    /// last valid one: `changes` holds what each move changed, at the ply that
    /// it leads to.
    fn evaluate(
        &mut self,
        position: &Position,
        ply: usize,
        changes: &[Change],
        computed: &mut [bool],
        list: &mut ThreatList,
    ) -> Score {
        let mut valid = ply;
        while !computed[valid] {
            valid -= 1;
        }
        if valid < ply && !self.threat_sums.is_empty() {
            // The board at `valid`, the one at `ply` with the later moves
            // taken back, played forward again ply by ply.
            let mut board = threats::Board::from_position(position);
            for change in changes[valid + 1..=ply].iter().rev() {
                change.undo_board(&mut board);
            }
            for next in valid + 1..=ply {
                let (before, after) = self.threat_sums.split_at_mut(next);
                after[0].apply_from(
                    &before[next - 1],
                    &self.network,
                    &mut board,
                    &changes[next],
                    list,
                );
            }
        }
        for next in valid + 1..=ply {
            let (before, after) = self.accumulators.split_at_mut(next);
            let refresh = after[0].apply_from(&before[next - 1], &self.network, &changes[next]);
            if refresh.contains(&true) {
                // A king changed bucket: that side is summed again from the
                // board at `next`, the one at `ply` with the later moves
                // taken back.
                let mut pieces = pieces(position);
                for change in changes[next + 1..=ply].iter().rev() {
                    change.undo(&mut pieces);
                }
                for perspective in Color::ALL {
                    if refresh[perspective.index()] {
                        after[0].refresh(&self.network, &mut self.cache, perspective, &pieces);
                    }
                }
            }
            computed[next] = true;
        }
        let (side, pieces) = (position.side_to_move(), position.occupied().count());
        let accumulator = &self.accumulators[ply];
        match self.threat_sums.get(ply) {
            Some(sums) => {
                #[cfg(test)]
                assert_eq!(
                    *sums,
                    ThreatSums::new(&self.network, &threats::Board::from_position(position)),
                    "threat sums at ply {ply}: {}",
                    position.to_fen()
                );
                accumulator.evaluate_with(&self.network, sums, side, pieces, self.rearranged)
            }
            None => accumulator.evaluate(&self.network, side, pieces, self.rearranged),
        }
    }
}

/// The network that a search has chosen, at work on its line.
pub enum Evaluator {
    Narrow(Line<HIDDEN>),
    Wide(Line<MOST_UNITS>),
}

impl Evaluator {
    /// See [`Line::evaluate`].
    #[inline]
    pub fn evaluate(
        &mut self,
        position: &Position,
        ply: usize,
        changes: &[Change],
        computed: &mut [bool],
        list: &mut ThreatList,
    ) -> Score {
        match self {
            Evaluator::Narrow(line) => line.evaluate(position, ply, changes, computed, list),
            Evaluator::Wide(line) => line.evaluate(position, ply, changes, computed, list),
        }
    }
}

/// Which network serves searches from positions with many men.
enum ForMany {
    /// The built-in one for them, unless another network takes the place of
    /// the built-in ones: that one then serves all searches.
    BuiltIn,
    /// The one that serves all other searches.
    None,
    Chosen(Arc<Network<MOST_UNITS>>),
}

/// The choice for later searches, by the EvalFileMany option.
static FOR_MANY: RwLock<ForMany> = RwLock::new(ForMany::BuiltIn);

/// The network that searches from positions with many men start with, if they
/// have one of their own.
pub fn for_many() -> Option<Arc<Network<MOST_UNITS>>> {
    let choice = FOR_MANY
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let chosen = CHOSEN
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match &*choice {
        ForMany::Chosen(network) => Some(Arc::clone(network)),
        ForMany::BuiltIn if chosen.is_none() => Some(Arc::clone(&BUILT_IN_NETWORK_FOR_MANY)),
        ForMany::BuiltIn | ForMany::None => None,
    }
}

/// The network for a search of `root` that has `time` for all its threads
/// together, if it is on the clock, in a game that is `rearranged` (see
/// [`Line`]) or not, at work on lines of up to `plies` positions. All of the
/// search uses it, so that its evaluations agree with each other, however many
/// men are left at the end of a line. (Scorpio has chosen among its networks by
/// the number of men at the root since 2019. Booot and Patricia have several
/// built in and go by the pieces or the material, as Stockfish did from version
/// 16.1 to version 18.)
pub fn for_root(
    root: &Position,
    plies: usize,
    time: Option<Duration>,
    rearranged: bool,
) -> Evaluator {
    let least = Duration::from_millis(tune::many_time() as u64);
    let many = root.occupied().count() as i32 >= tune::many_from()
        && time.is_none_or(|time| time >= least);
    match for_many().filter(|_| many) {
        Some(network) => Evaluator::Wide(Line::new(network, root, plies, rearranged)),
        None => Evaluator::Narrow(Line::new(current(), root, plies, rearranged)),
    }
}

/// `network` for a search of `root`: for tests.
#[cfg(test)]
pub fn at_work(network: Arc<Network>, root: &Position, plies: usize) -> Evaluator {
    Evaluator::Narrow(Line::new(network, root, plies, false))
}

/// Makes the built-in network for positions with many men serve them again, or
/// none, so that one network serves all searches.
pub fn choose_for_many(built_in: bool) {
    let choice = if built_in {
        ForMany::BuiltIn
    } else {
        ForMany::None
    };
    *FOR_MANY
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = choice;
}

/// [`choose_file`] for positions with many men.
pub fn choose_file_for_many(path: &Path) -> Result<(Arc<Network<MOST_UNITS>>, bool), String> {
    let now = for_many();
    let network = match &now {
        Some(now) => read_if_changed(now, path)?,
        None => Some(Network::from_file(path)?),
    };
    let another = network.is_some();
    let network = network
        .map(Arc::new)
        .or(now)
        .expect("the network in use, if the file is still its own");
    *FOR_MANY
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = ForMany::Chosen(Arc::clone(&network));
    Ok((network, another))
}

/// A random network with king buckets and threat inputs, for tests.
#[cfg(test)]
pub(crate) fn test_network_with_threats(seed: u64) -> Network {
    tests::threats_network(seed)
}

/// The evaluation of `position` from scratch, for the side to move, by the
/// network that a search of it would use: for tests and for callers outside the
/// search.
pub fn evaluate(position: &Position) -> Score {
    let mut list = ThreatList::new();
    for_root(position, 1, None, false).evaluate(position, 0, &[], &mut [true], &mut list)
}

#[cfg(test)]
mod tests {
    use super::*;

    type Network = super::Network<HIDDEN>;
    type Accumulator = super::Accumulator<HIDDEN>;
    type ThreatSums = super::ThreatSums<HIDDEN>;
    type Cache = super::Cache<HIDDEN>;
    use ferrook_core::STARTPOS_FEN;
    use ferrook_core::rng::SplitMix64;

    use crate::chess960;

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
    /// middle of the board, and where pawns take en passant and promote; some
    /// are of Chess960.
    const KING_FENS: &[&str] = &[
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "8/2k5/8/8/8/8/5K2/8 b - - 0 1",
        "8/1P4k1/8/8/8/8/6p1/4K3 w - - 0 1",
        "2r3k1/5ppp/8/8/8/8/5PPP/2R3K1 w - - 0 1",
        // Chess960: the king or the rook lands on the other's square, or the
        // king stays.
        "1r3kr1/1p1n1ppb/3q4/8/4Q3/8/1P1N1PPB/1R3KR1 w GBgb - 0 1",
        "rk4r1/pp1n1ppb/3q4/8/4Q3/8/PP1N1PPB/RK4R1 w GAga - 0 1",
        "1r4kr/1p3npp/8/8/8/8/1P3NPP/1R4KR w HBhb - 0 1",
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
        bytes[50..52].copy_from_slice(&400u16.to_le_bytes());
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

    /// A format-2 network file (see [`Stacks`]): `synthetic_bytes`'s
    /// accumulator weights, then for each of `outputs` stacks random int8
    /// weights and int32 biases of `first` and `second` neurons and one
    /// output.
    fn synthetic_stack_bytes(
        layout: &[u8; 32],
        buckets: u16,
        mirrored: bool,
        outputs: u16,
        (first, second): (usize, usize),
        largest: i16,
        seed: u64,
    ) -> Vec<u8> {
        let base = synthetic_bytes(layout, buckets, mirrored, outputs, seed);
        with_stacks(&base, (first, second), largest, seed)
    }

    /// `base`, a network file of format 1, with random stacks (as
    /// [`synthetic_stack_bytes`] makes them) in place of its output layers:
    /// its accumulator, and so the sparsity of the stacks' inputs, stays.
    fn with_stacks(
        base: &[u8],
        (first, second): (usize, usize),
        largest: i16,
        seed: u64,
    ) -> Vec<u8> {
        with_flagged_stacks(base, (first, second), 0, largest, seed)
    }

    /// [`with_stacks`] whose layers read what `flags`, the header's byte 58,
    /// says.
    fn with_flagged_stacks(
        base: &[u8],
        (first, second): (usize, usize),
        flags: u8,
        largest: i16,
        seed: u64,
    ) -> Vec<u8> {
        let word = |at: usize| usize::from(u16::from_le_bytes([base[at], base[at + 1]]));
        let columns = 768 * word(6);
        let outputs = word(44);
        let threat_bytes = if base[41] == THREATS_INT8 {
            (threats::THREATS + threats::PAIRS) * HIDDEN
        } else {
            0
        };
        let accumulator = 2 * (columns * HIDDEN + HIDDEN) + threat_bytes;
        let mut bytes = base[..HEADER + accumulator].to_vec();
        bytes[4..6].copy_from_slice(&FORMAT_STACKS.to_le_bytes());
        bytes[52..54].copy_from_slice(&(first as u16).to_le_bytes());
        bytes[54..56].copy_from_slice(&(second as u16).to_le_bytes());
        bytes[58] = flags;
        let read_by_second = first * (1 + usize::from(flags & 1));
        let read_by_output = second + read_by_second * usize::from(flags / 2);
        let mut rng = SplitMix64::new(seed ^ 0xABCD);
        let mut weights = |count: usize, bytes: &mut Vec<u8>| {
            for _ in 0..count {
                let weight = rng.below(2 * largest as u64 + 1) as i16 - largest;
                bytes.push(weight as i8 as u8);
            }
        };
        let mut biased = SplitMix64::new(seed ^ 0x1234);
        let mut biases = |count: usize, bytes: &mut Vec<u8>| {
            for _ in 0..count {
                let bound = 300 * i32::from(largest);
                let bias = biased.below(2 * bound as u64 + 1) as i32 - bound;
                bytes.extend_from_slice(&bias.to_le_bytes());
            }
        };
        weights(outputs * first * HIDDEN, &mut bytes);
        biases(outputs * first, &mut bytes);
        weights(outputs * second * read_by_second, &mut bytes);
        biases(outputs * second, &mut bytes);
        weights(outputs * read_by_output, &mut bytes);
        biases(outputs, &mut bytes);
        let length = bytes.len().next_multiple_of(64);
        bytes.resize(length, 0);
        bytes
    }

    #[test]
    fn games_of_chess960_have_stacks_of_their_own() {
        // The same hidden layer with one set of stacks, with another, and with
        // both.
        let base = synthetic_bytes(&KB4, 4, true, 8, 7);
        let base = with_threat_columns(&base, |column, row| {
            ((column * 13 + row * 5) % 127) as i8 - 63
        });
        let [one, other] = [8, 9].map(|seed| with_flagged_stacks(&base, (16, 32), 3, 60, seed));
        let columns = threats::THREATS + threats::PAIRS;
        let start = HEADER + 2 * (4 * 768 + 1) * HIDDEN + columns * HIDDEN;
        let mut both = one.clone();
        let small = chess960::file(&other[start..], chess960::fnv1a(&one[HEADER..]));
        chess960::join(&mut both, &small).unwrap();
        for (what, value) in [("one set, not two", 0), ("a flag of 2", 2)] {
            let mut broken = both.clone();
            broken[63] = value;
            assert!(Network::from_bytes(&broken, what).is_err(), "{what}");
        }
        let networks = [one, other, both].map(|file| Network::from_bytes(&file, "it").unwrap());
        let [one, other, both] = &networks;
        let (mut differ, mut seen) = (0, 0);
        for position in random_positions(&[FENS, KING_FENS].concat(), 11, 2, 20) {
            let accumulator = Accumulator::new(both, &position);
            let sums = ThreatSums::new(both, &threats::Board::from_position(&position));
            let (side, pieces) = (position.side_to_move(), position.occupied().count());
            let evaluate = |network: &Network, chess960| {
                accumulator.evaluate_with(network, &sums, side, pieces, chess960)
            };
            let fen = position.to_fen();
            assert_eq!(evaluate(both, false), evaluate(one, false), "{fen}");
            assert_eq!(evaluate(both, true), evaluate(other, false), "{fen}");
            // A network with one set has it for both.
            assert_eq!(evaluate(one, true), evaluate(one, false), "{fen}");
            differ += usize::from(evaluate(both, true) != evaluate(both, false));
            seen += 1;
        }
        assert!(differ > seen / 2, "{differ} of {seen}");
    }

    /// The stacks' output written again from [`Stacks`]'s definition, apart
    /// from the engine's code: as integers (exactly the engine's result)
    /// and in floating point from the dequantised weights.
    fn stack_reference(network: &Network, position: &Position) -> (Score, f64) {
        let stacks = network.stacks.as_ref().unwrap();
        let accumulator = Accumulator::new(network, position);
        let side = position.side_to_move();
        let pieces = position.occupied().count();
        let bucket = (((pieces - 2) / 32u32.div_ceil(network.outputs as u32)) as usize)
            .min(network.outputs - 1);
        let half = HIDDEN / 2;
        let mut bytes = Vec::new();
        let mut floats = Vec::new();
        let sums = network
            .has_threats()
            .then(|| ThreatSums::new(network, &threats::Board::from_position(position)));
        for perspective in [side, !side] {
            // At 510 per 1.0, where the threat sums stand.
            let values = accumulator.sides[perspective.index()].0;
            let mut values = values.map(|value| 2 * i64::from(value));
            if let Some(sums) = &sums {
                for (value, &sum) in values.iter_mut().zip(&sums.sides[perspective.index()]) {
                    *value += i64::from(sum);
                }
            }
            for i in 0..half {
                let a = values[i].clamp(0, 510);
                let b = values[i + half].clamp(0, 510);
                bytes.push((a * b + 512) / 1024);
                floats.push((a as f64 / 510.0) * (b as f64 / 510.0));
            }
        }
        let dense = |inputs: &[i64], weights: &[i8], bias: i32| -> i64 {
            i64::from(bias)
                + inputs
                    .iter()
                    .zip(weights)
                    .map(|(&x, &w)| x * i64::from(w))
                    .sum::<i64>()
        };
        let dense_float = |inputs: &[f64], weights: &[i8], bias: i32| -> f64 {
            f64::from(bias) / 8128.0
                + inputs
                    .iter()
                    .zip(weights)
                    .map(|(&x, &w)| x * f64::from(w) / 64.0)
                    .sum::<f64>()
        };
        let squared = |sum: i64| {
            let x = sum.clamp(0, 8128);
            (x * x + 8128 * 32) / (8128 * 64)
        };
        let squared_float = |x: f64| x.clamp(0.0, 1.0).powi(2);
        // What the second layer reads of the first's sums.
        let read = |sums: &[i64]| -> Vec<i64> {
            let squares = |sums: Vec<i64>| sums.into_iter().map(squared);
            if stacks.dual {
                let values = sums.iter().map(|sum| (sum.clamp(&0, &8128) + 32) / 64);
                values
                    .chain(squares(sums.iter().map(|sum| sum.abs()).collect()))
                    .collect()
            } else {
                squares(sums.to_vec()).collect()
            }
        };
        let read_float = |sums: &[f64]| -> Vec<f64> {
            if stacks.dual {
                let values = sums.iter().map(|x| x.clamp(0.0, 1.0));
                values
                    .chain(sums.iter().map(|x| (x * x).min(1.0)))
                    .collect()
            } else {
                sums.iter().map(|&x| squared_float(x)).collect()
            }
        };
        let (f, g) = (stacks.first, stacks.second);
        let row = |weights: &[i8], width: usize, row: usize| {
            weights[row * width..(row + 1) * width].to_vec()
        };
        let (mut first, mut first_float) = (Vec::new(), Vec::new());
        for neuron in 0..f {
            let index = bucket * f + neuron;
            let weights = row(&stacks.first_weights, HIDDEN, index);
            let bias = stacks.first_bias[index];
            // The products stand at 254 per 1.0, the sums at 127 * 64.
            let products = dense(&bytes, &weights, 0);
            first.push(i64::from(bias) + (products + 1).div_euclid(2));
            first_float.push(dense_float(&floats, &weights, bias));
        }
        let (first, first_float) = (read(&first), read_float(&first_float));
        let (mut second, mut second_float) = (Vec::new(), Vec::new());
        for neuron in 0..g {
            let index = bucket * g + neuron;
            let weights = row(&stacks.second_weights, first.len(), index);
            let bias = stacks.second_bias[index];
            second.push(squared(dense(&first, &weights, bias)));
            second_float.push(squared_float(dense_float(&first_float, &weights, bias)));
        }
        if stacks.skip {
            second.extend(first);
            second_float.extend(first_float);
        }
        let weights = row(&stacks.output_weights, second.len(), bucket);
        let output = dense(&second, &weights, stacks.output_bias[bucket]);
        let output_float = dense_float(&second_float, &weights, stacks.output_bias[bucket]);
        ((output * 400 / 8128) as Score, output_float * 400.0)
    }

    /// `base` (a network without threat inputs) with the threat and
    /// pawn-pair columns inserted after its bucketed ones, each weight
    /// `weight(column, row)`, and the header's inputs flag set.
    fn with_threat_columns(base: &[u8], weight: impl Fn(usize, usize) -> i8) -> Vec<u8> {
        let buckets = usize::from(u16::from_le_bytes([base[6], base[7]]));
        let split = HEADER + 2 * 768 * buckets * HIDDEN;
        let extra = threats::THREATS + threats::PAIRS;
        let mut bytes = base[..split].to_vec();
        bytes[41] = THREATS_INT8;
        bytes.reserve(extra * HIDDEN + base.len() - split);
        for column in 0..extra {
            for row in 0..HIDDEN {
                bytes.push(weight(column, row) as u8);
            }
        }
        // The rest (format 1: the hidden bias and the output layers), then
        // padding to a multiple of 64 bytes again.
        assert_eq!(u16::from_le_bytes([base[4], base[5]]), FORMAT);
        let outputs = usize::from(u16::from_le_bytes([base[44], base[45]]));
        let rest = 2 * HIDDEN + 2 * outputs * (2 * HIDDEN + 1);
        bytes.extend_from_slice(&base[split..split + rest]);
        let length = HEADER + (bytes.len() - HEADER).next_multiple_of(64);
        bytes.resize(length, 0);
        bytes
    }

    /// Random positions reached from `fens`, `plies` random moves deep.
    fn random_positions(fens: &[&str], seed: u64, games: usize, plies: usize) -> Vec<Position> {
        let mut rng = SplitMix64::new(seed);
        let mut positions = Vec::new();
        for fen in fens {
            for _ in 0..games {
                let mut position = Position::from_chess960_fen(fen).unwrap();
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
        for fen in FENS.iter().chain(KING_FENS) {
            let position = Position::from_chess960_fen(fen).unwrap();
            let start = Accumulator::new(network, &position);
            for &mv in &position.legal_moves() {
                let (child, updated) = update(&start, &position, mv);
                for &reply in &child.legal_moves() {
                    update(&updated, &child, reply);
                }
            }
        }
    }

    /// The file of the clean lineage's network. The repository holds it; the
    /// crate that Cargo publishes does not, as crates.io limits a crate's
    /// size, so its tests pass without it.
    fn clean_network() -> Option<Vec<u8>> {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let file = std::fs::read(folder.join("networks/clean.bin")).ok();
        let published = folder.join("Cargo.toml.orig").exists();
        assert!(file.is_some() || published, "networks/clean.bin is missing");
        file
    }

    /// The narrow networks that Ferrook ships: the smaller built-in one and the
    /// clean one.
    fn shipped_networks() -> Vec<Arc<Network>> {
        let clean =
            clean_network().map(|bytes| Arc::new(Network::from_bytes(&bytes, "clean").unwrap()));
        std::iter::once(Arc::clone(&NETWORK)).chain(clean).collect()
    }

    #[test]
    fn updates_match_a_fresh_sum() {
        for network in shipped_networks() {
            check_updates(&network);
        }
    }

    #[test]
    fn bucketed_updates_match_a_fresh_sum() {
        // Random games in which the kings change bucket and mirroring: an
        // update asks for a refresh exactly when a king does, and every
        // ply's accumulators, updated incrementally or summed again through
        // the cache, equal a fresh sum.
        // The same with every bucket twice or three times, by what the
        // opponent has left.
        check_refreshes(&synthetic(&KB4, 4, true, 1));
        for sets in [2, 3] {
            let mut bytes = synthetic_bytes(&KB4, 4 * u16::from(sets), true, 1, 1);
            bytes[59] = sets - 1;
            check_refreshes(&Network::from_bytes(&bytes, "sets").unwrap());
        }
    }

    fn check_refreshes(network: &Network) {
        let mut rng = SplitMix64::new(7);
        let mut refreshes = 0;
        let mut by_pieces = 0;
        for fen in FENS.iter().chain(KING_FENS) {
            for _ in 0..6 {
                let mut cache = Cache::new(network);
                let mut position = Position::from_chess960_fen(fen).unwrap();
                let mut accumulator = Accumulator::new(network, &position);
                for _ in 0..120 {
                    let moves = position.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[rng.below(moves.len() as u64) as usize];
                    let keys =
                        |position: &Position| Color::ALL.map(|side| network.key_in(side, position));
                    let before = keys(&position);
                    let mut next = accumulator.clone();
                    let change = Change::of(&position, mv);
                    let refresh = next.apply_from(&accumulator, network, &change);
                    position.play(mv);
                    let after = keys(&position);
                    let expected = [before[0] != after[0], before[1] != after[1]];
                    assert_eq!(refresh, expected, "{fen} {mv}");
                    by_pieces += usize::from(change.against != [None; 2]);
                    let board = pieces(&position);
                    for perspective in Color::ALL {
                        if refresh[perspective.index()] {
                            next.refresh(network, &mut cache, perspective, &board);
                            refreshes += 1;
                        }
                    }
                    assert_eq!(next, Accumulator::new(network, &position), "{fen} {mv}");
                    accumulator = next;
                }
            }
        }
        assert!(refreshes > 100, "only {refreshes} refreshes");
        assert!(
            by_pieces > 20,
            "only {by_pieces} changes of what a side has left"
        );
    }

    #[test]
    fn changes_taken_back_restore_the_board() {
        // As the search rebuilds the board of an earlier ply: from the last
        // board, every change taken back in turn gives each earlier one.
        let mut rng = SplitMix64::new(9);
        for fen in FENS.iter().chain(KING_FENS) {
            let mut position = Position::from_chess960_fen(fen).unwrap();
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
                let key = network.key_in(perspective, &position);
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
                let expected = 1_000 * (bucket as i64 + 1) * 400 / i64::from(QA * QB);
                let accumulator = Accumulator::new(&network, position);
                let score = accumulator.evaluate(&network, position.side_to_move(), pieces, false);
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
    fn stacks_match_their_definition() {
        // The engine's stacks against the reference written apart: exactly
        // as integers, on random networks with weights of every size an
        // int8 holds; and in floating point, on networks with weights of
        // the size trained networks have (within 1/4), where rounding errors
        // stay small and must be unbiased.
        let positions = random_positions(&[FENS, KING_FENS].concat(), 13, 3, 60);
        let (mut worst, mut total, mut count) = (0.0f64, 0.0f64, 0.0f64);
        // The flags say what the later layers read: see the header's byte 58.
        for (seed, widths, flags, largest, with_threats) in [
            (21, (16, 32), 0, 127, false),
            (22, (8, 4), 0, 127, false),
            (23, (1, 1), 0, 127, false),
            (24, (16, 32), 0, 16, false),
            (25, (32, 16), 0, 16, false),
            (26, (16, 32), 0, 127, true),
            (27, (8, 4), 0, 127, true),
            (28, (16, 32), 0, 16, true),
            (29, (16, 32), 1, 127, true),
            (30, (16, 32), 2, 127, true),
            (31, (16, 32), 3, 127, true),
            (32, (8, 4), 1, 127, false),
            (33, (8, 4), 2, 127, false),
            (34, (8, 4), 3, 127, false),
            (35, (16, 32), 3, 16, true),
            (36, (8, 4), 3, 16, false),
        ] {
            let mut base = synthetic_bytes(&KB4, 4, true, 8, seed);
            if with_threats {
                // Every other network has them at twice QA, up to the largest.
                let most = if seed % 2 == 0 { 63 } else { 127 };
                base = with_threat_columns(&base, |column, row| {
                    let mut rng = SplitMix64::new(seed + (column * HIDDEN + row) as u64);
                    (rng.below(2 * most as u64 + 1) as i64 - most) as i8
                });
            }
            let mut bytes = with_flagged_stacks(&base, widths, flags, largest, seed);
            if with_threats && seed % 2 == 1 {
                bytes[61] = THREATS_TWICE;
            }
            let network = Network::from_bytes(&bytes, "stacks").unwrap();
            assert_eq!(network.has_threats(), with_threats);
            for position in &positions {
                let (exact, float) = stack_reference(&network, position);
                let engine =
                    Accumulator::new(&network, position).evaluate_position(&network, position);
                assert_eq!(engine, exact, "{widths:?} {flags} {}", position.to_fen());
                if largest == 16 {
                    let difference = f64::from(engine) - float;
                    worst = worst.max(difference.abs());
                    total += difference;
                    count += 1.0;
                }
            }
        }
        let mean = total / count;
        eprintln!("stacks against floating point: worst {worst:.2} cp, mean {mean:.2} cp");
        assert!(
            worst < 10.0 && mean.abs() < 2.0,
            "worst {worst}, mean {mean}"
        );
    }

    #[test]
    #[ignore = "a diagnosis, run by hand with FERROOK_NET set: --release --ignored --nocapture"]
    fn accumulator_range_with_threats() {
        // The largest and smallest value any hidden unit takes, bias, piece
        // squares and threat sums together, over the positions of random
        // games and of the bench, with the network of FERROOK_NET: how far
        // real positions stay from the 16-bit limits.
        let path = std::env::var("FERROOK_NET").expect("FERROOK_NET names a network");
        let network = Network::from_file(std::path::Path::new(&path)).unwrap();
        let mut positions = random_positions(&[FENS, KING_FENS].concat(), 93, 40, 160);
        positions.extend(
            crate::bench::POSITIONS
                .iter()
                .map(|fen| Position::from_fen(fen).unwrap()),
        );
        let (mut low, mut high) = (i32::MAX, i32::MIN);
        let (mut threat_low, mut threat_high) = (i32::MAX, i32::MIN);
        for position in &positions {
            let accumulator = Accumulator::new(&network, position);
            let sums = ThreatSums::new(&network, &threats::Board::from_position(position));
            for side in 0..2 {
                for (&a, &t) in accumulator.sides[side].0.iter().zip(&sums.sides[side]) {
                    let t = i32::from(t);
                    let total = i32::from(a) + t;
                    low = low.min(total);
                    high = high.max(total);
                    threat_low = threat_low.min(t);
                    threat_high = threat_high.max(t);
                }
            }
        }
        println!(
            "{} positions: totals from {low} to {high}, threat sums from {threat_low} to {threat_high}",
            positions.len()
        );
    }

    #[test]
    #[ignore = "a timing, run by hand with FERROOK_NET set: --release --ignored --nocapture"]
    fn threat_update_speed() {
        // The time of a move's threat update with the network of
        // FERROOK_NET (one with threat inputs), over the moves of random
        // games, and of its bookkeeping alone: the changes enumerated and
        // indexed for both sides, without their columns.
        let path = std::env::var("FERROOK_NET").expect("FERROOK_NET names a network");
        let network = Network::from_file(std::path::Path::new(&path)).unwrap();
        assert!(network.has_threats(), "{path} has no threat inputs");
        let mut rng = SplitMix64::new(91);
        let mut moves = Vec::new();
        for fen in FENS.iter().chain(KING_FENS) {
            for _ in 0..20 {
                let mut position = Position::from_chess960_fen(fen).unwrap();
                for _ in 0..100 {
                    let legal = position.legal_moves();
                    if legal.is_empty() {
                        break;
                    }
                    let mv = legal[rng.below(legal.len() as u64) as usize];
                    let board = threats::Board::from_position(&position);
                    let sums = ThreatSums::new(&network, &board);
                    moves.push((board, Change::of(&position, mv), sums));
                    position.play(mv);
                }
            }
        }
        let rounds = 20;
        let mut list = ThreatList::new();
        let mut next = moves[0].2.clone();
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            for (board, change, sums) in &moves {
                let mut board = board.clone();
                next.apply_from(sums, &network, &mut board, change, &mut list);
                std::hint::black_box(&next);
            }
        }
        let full = start.elapsed().as_nanos() as f64 / (rounds * moves.len()) as f64;
        // The same work on 100 moves over and over, whose columns stay in the
        // caches.
        let hot = &moves[..100];
        let repeats = rounds * moves.len() / hot.len();
        let start = std::time::Instant::now();
        for _ in 0..repeats {
            for (board, change, sums) in hot {
                let mut board = board.clone();
                next.apply_from(sums, &network, &mut board, change, &mut list);
                std::hint::black_box(&next);
            }
        }
        let cached = start.elapsed().as_nanos() as f64 / (repeats * hot.len()) as f64;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            for (board, change, sums) in &moves {
                let mut board = board.clone();
                change.play(&mut board, &mut list);
                for side in Color::ALL {
                    let mirror = sums.mirrors[side.index()];
                    list.number(side, mirror, |_| {});
                    std::hint::black_box(list.inputs(side, simd::in_pairs()));
                }
            }
        }
        let bookkeeping = start.elapsed().as_nanos() as f64 / (rounds * moves.len()) as f64;
        println!(
            "{} moves: update {full:.1} ns a move ({cached:.1} ns over 100 moves repeated), of which bookkeeping {bookkeeping:.1} ns",
            moves.len()
        );
    }

    #[test]
    #[ignore = "a timing, run by hand: --release --ignored --nocapture"]
    fn evaluation_speed() {
        // The time of one evaluation from a ready accumulator, with output
        // layers and with stacks: over a few thousand positions, whose
        // accumulators (2 KiB each) outgrow a level-2 cache, and over 16,
        // whose accumulators stay in the level-1 cache as the one just
        // updated does in a search.
        let positions = random_positions(&[FENS, KING_FENS].concat(), 15, 3, 200);
        // The clean network as shipped, and with random stacks on its
        // accumulator: real accumulators, so the stacks' inputs are as
        // sparse as such an accumulator makes them.
        let clean = clean_network().expect("the repository's clean network");
        let layers = Network::from_bytes(&clean, "clean").unwrap();
        let stacks = Network::from_bytes(&with_stacks(&clean, (16, 32), 16, 51), "stacks").unwrap();
        for (name, network) in [("output layers", &layers), ("stacks 16x32", &stacks)] {
            for count in [positions.len(), 16] {
                let ready: Vec<_> = positions[..count]
                    .iter()
                    .map(|p| {
                        (
                            Accumulator::new(network, p),
                            p.side_to_move(),
                            p.occupied().count(),
                        )
                    })
                    .collect();
                let rounds = 1_200_000 / count;
                let start = std::time::Instant::now();
                let mut total = 0i64;
                for _ in 0..rounds {
                    for (accumulator, side, pieces) in &ready {
                        let score = std::hint::black_box(accumulator)
                            .evaluate(network, *side, *pieces, false);
                        total += i64::from(score);
                    }
                }
                let each = start.elapsed().as_nanos() as f64 / (rounds * count) as f64;
                eprintln!("{name}, {count} positions: {each:.1} ns an evaluation ({total})");
            }
        }
    }

    #[test]
    #[ignore = "a measurement, run by hand with FERROOK_NET set: --release --ignored --nocapture"]
    fn pairwise_sparsity_of_a_network() {
        // How many of the bytes that feed a network's stacks, and of their
        // groups of four, are zero, over random games' positions.
        let path = std::env::var("FERROOK_NET").expect("FERROOK_NET names a network");
        let network = Network::from_file(std::path::Path::new(&path)).unwrap();
        let positions = random_positions(&[FENS, KING_FENS].concat(), 16, 3, 200);
        let (mut zero_bytes, mut zero_groups, mut total) = (0usize, 0usize, 0usize);
        let mut used = vec![0u32; HIDDEN / 2];
        for position in &positions {
            let accumulator = Accumulator::new(&network, position);
            let sums = network
                .has_threats()
                .then(|| ThreatSums::new(&network, &threats::Board::from_position(position)));
            for side in [Color::White, Color::Black] {
                let mut layer = accumulator.sides[side.index()];
                if let Some(sums) = &sums {
                    for (value, &shift) in layer.0.iter_mut().zip(&sums.sides[side.index()]) {
                        *value = value.saturating_add(shift);
                    }
                }
                let mut out = [0u8; HIDDEN / 2];
                simd::pairwise(&layer, &mut out);
                zero_bytes += out.iter().filter(|&&b| b == 0).count();
                let groups = out.as_chunks::<4>().0;
                zero_groups += groups.iter().filter(|g| **g == [0; 4]).count();
                for (used, &byte) in used.iter_mut().zip(&out) {
                    *used += u32::from(byte != 0);
                }
                total += 1;
            }
        }
        // The groups that would be zero if units used about as often stood
        // together: the chance that all four of a group are zero, were they
        // independent, sorted by use (a bound to compare with, no more).
        used.sort_unstable();
        let share = |count: u32| 1.0 - f64::from(count) / total as f64;
        let sorted: f64 = used
            .as_chunks::<4>()
            .0
            .iter()
            .map(|group| group.iter().map(|&count| share(count)).product::<f64>())
            .sum();
        eprintln!(
            "{path}: {:.1}% of bytes and {:.1}% of groups zero; sorted by use, if independent, {:.1}%",
            100.0 * zero_bytes as f64 / (total * HIDDEN / 2) as f64,
            100.0 * zero_groups as f64 / (total * HIDDEN / 8) as f64,
            100.0 * sorted / (HIDDEN / 8) as f64
        );
    }

    #[test]
    #[ignore = "a diagnosis, run by hand with FERROOK_NET and FERROOK_FENS set"]
    fn stack_precision_of_a_network() {
        // For each position: the engine's evaluation, the same network in
        // floating point from its quantised weights (activations unrounded),
        // and the bucket: how much of a difference from bullet comes from
        // rounding the activations to bytes.
        let bytes = std::fs::read(std::env::var("FERROOK_NET").unwrap()).unwrap();
        let network = Network::from_bytes(&bytes, "probe").unwrap();
        let fens = std::fs::read_to_string(std::env::var("FERROOK_FENS").unwrap()).unwrap();
        for fen in fens.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let position = Position::from_fen(fen).unwrap();
            let pieces = position.occupied().count();
            let engine = Accumulator::new(&network, &position).evaluate(
                &network,
                position.side_to_move(),
                pieces,
                false,
            );
            let (exact, float) = stack_reference(&network, &position);
            eprintln!(
                "{fen} | bucket {} | engine {engine} | reference {exact} | float {float:.2}",
                (pieces - 2) / 4
            );
        }
    }

    #[test]
    #[ignore = "a diagnosis, run by hand with FERROOK_NET_A and FERROOK_NET_B set"]
    fn compare_two_networks() {
        // Over random positions: each network's mean absolute evaluation, the
        // least-squares slope of B on A and their correlation, by bucket of
        // material too; and for a stacks network, how many groups of four of
        // the first layer's inputs are zero.
        let load = |var: &str| {
            let path = std::env::var(var).unwrap();
            Network::from_bytes(&std::fs::read(&path).unwrap(), &path).unwrap()
        };
        let (a, b) = (load("FERROOK_NET_A"), load("FERROOK_NET_B"));
        let positions = random_positions(&[FENS, KING_FENS].concat(), 18, 6, 160);
        let mut by_bucket: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 9];
        let (mut zero_groups, mut groups) = (0usize, 0usize);
        for position in &positions {
            let side = position.side_to_move();
            let pieces = position.occupied().count();
            let ea = f64::from(Accumulator::new(&a, position).evaluate(&a, side, pieces, false));
            let accumulator = Accumulator::new(&b, position);
            let eb = f64::from(accumulator.evaluate(&b, side, pieces, false));
            let bucket = ((pieces as usize).saturating_sub(2) / 4).min(7);
            by_bucket[bucket].push((ea, eb));
            by_bucket[8].push((ea, eb));
            if b.stacks.is_some() {
                for layer in &accumulator.sides {
                    let mut out = [0u8; HIDDEN / 2];
                    simd::pairwise(layer, &mut out);
                    zero_groups += out
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .filter(|g| **g == [0; 4])
                        .count();
                    groups += HIDDEN / 8;
                }
            }
        }
        for (bucket, pairs) in by_bucket.iter().enumerate() {
            if pairs.len() < 20 {
                continue;
            }
            let n = pairs.len() as f64;
            let (ma, mb) = (
                pairs.iter().map(|p| p.0).sum::<f64>() / n,
                pairs.iter().map(|p| p.1).sum::<f64>() / n,
            );
            let cov = pairs.iter().map(|p| (p.0 - ma) * (p.1 - mb)).sum::<f64>() / n;
            let (va, vb) = (
                pairs.iter().map(|p| (p.0 - ma).powi(2)).sum::<f64>() / n,
                pairs.iter().map(|p| (p.1 - mb).powi(2)).sum::<f64>() / n,
            );
            let (abs_a, abs_b) = (
                pairs.iter().map(|p| p.0.abs()).sum::<f64>() / n,
                pairs.iter().map(|p| p.1.abs()).sum::<f64>() / n,
            );
            let name = if bucket == 8 {
                "all".to_string()
            } else {
                format!("bucket {bucket}")
            };
            eprintln!(
                "{name:>9}: {n:>5} positions, mean |A| {abs_a:7.1}, mean |B| {abs_b:7.1}, slope B on A {:.3}, correlation {:.3}",
                cov / va,
                cov / (va * vb).sqrt()
            );
        }
        if groups > 0 {
            eprintln!(
                "B's zero groups of four: {:.1}%",
                100.0 * zero_groups as f64 / groups as f64
            );
        }
    }

    /// A random network with king buckets and threat columns of small
    /// weights, as a trained one has.
    pub(super) fn threats_network(seed: u64) -> Network {
        threats_network_of(seed, 30)
    }

    /// A random network with king buckets and threat weights from
    /// `-largest` to `largest`.
    fn threats_network_of(seed: u64, largest: i8) -> Network {
        let base = synthetic_bytes(&KB4, 4, true, 8, seed);
        let bytes = with_threat_columns(&base, |column, row| {
            let mut rng = SplitMix64::new(seed ^ (column * HIDDEN + row) as u64);
            (rng.below(2 * largest as u64 + 1) as i64 - i64::from(largest)) as i8
        });
        Network::from_bytes(&bytes, "threats").unwrap()
    }

    #[test]
    fn no_position_has_more_threat_inputs_than_the_sums_can_take() {
        assert_eq!(MAX_INPUTS, 232);
        for position in random_positions(&[FENS, KING_FENS].concat(), 75, 3, 80) {
            let board = threats::Board::from_position(&position);
            for side in Color::ALL {
                let mut present = 0;
                board.threats(side, |_| present += 1);
                board.pairs(side, |_| present += 1);
                assert!(present <= MAX_INPUTS, "{}", position.to_fen());
            }
        }
    }

    #[test]
    fn threat_weights_at_either_scale_mean_the_same() {
        // A file with its threat weights at QA, and one with their doubles at
        // twice QA.
        let base = synthetic_bytes(&KB4, 4, true, 8, 76);
        let file = |factor: i8, flag: u8, largest: i8| {
            let threats = with_threat_columns(&base, |column, row| {
                let mut rng = SplitMix64::new((column * HIDDEN + row) as u64);
                factor * (rng.below(2 * largest as u64 + 1) as i64 - i64::from(largest)) as i8
            });
            let mut bytes = with_flagged_stacks(&threats, (16, 32), 3, 16, 76);
            bytes[61] = flag;
            Network::from_bytes(&bytes, "threats")
        };
        let (coarse, fine) = (file(1, 0, 63).unwrap(), file(2, THREATS_TWICE, 63).unwrap());
        for position in random_positions(&[FENS, KING_FENS].concat(), 77, 2, 40) {
            let [a, b] = [&coarse, &fine].map(|network| {
                Accumulator::new(network, &position).evaluate_position(network, &position)
            });
            assert_eq!(a, b, "{}", position.to_fen());
        }
        // The double of 64 is no int8.
        assert!(file(1, 0, 64).is_err());
        assert!(file(1, THREATS_TWICE, 127).is_ok());
        assert!(file(1, 2, 1).is_err(), "no such flag");
        // One output layer after the hidden one reads the sums at QA.
        let mut bytes = with_threat_columns(&base, |_, _| 1);
        assert!(Network::from_bytes(&bytes, "format 1").is_ok());
        bytes[61] = THREATS_TWICE;
        assert!(Network::from_bytes(&bytes, "format 1").is_err());
    }

    #[test]
    fn threats_may_feed_only_the_first_units() {
        // A network whose file has threat weights for the first units alone
        // evaluates as one that has them all, those of the others zero.
        const FED: usize = HIDDEN / 2;
        let base = synthetic_bytes(&KB4, 4, true, 8, 71);
        let zeros = with_threat_columns(&base, |column, row| {
            if row < FED {
                (column * 31 + row * 7) as i8 / 3
            } else {
                0
            }
        });
        let zeros = with_flagged_stacks(&zeros, (16, 32), 3, 40, 73);
        let start = HEADER + 2 * 768 * 4 * HIDDEN;
        let end = start + (threats::THREATS + threats::PAIRS) * HIDDEN;
        let mut short = zeros[..start].to_vec();
        short[56..58].copy_from_slice(&(FED as u16).to_le_bytes());
        for column in zeros[start..end].as_chunks::<HIDDEN>().0 {
            short.extend_from_slice(&column[..FED]);
        }
        short.extend_from_slice(&zeros[end..]);
        short.resize(HEADER + (short.len() - HEADER).next_multiple_of(64), 0);
        let zeros = Network::from_bytes(&zeros, "zeros").unwrap();
        let short = Network::from_bytes(&short, "short").unwrap();
        assert!(*zeros.threat_weights == *short.threat_weights);
        for position in random_positions(FENS, 74, 2, 20) {
            let score = |network| {
                Accumulator::new(network, &position).evaluate_position(network, &position)
            };
            assert_eq!(score(&zeros), score(&short), "{}", position.to_fen());
        }
    }

    #[test]
    fn threat_sums_follow_the_moves() {
        // Random games in which kings cross the middle: the threat sums
        // updated along each game, the board played forward by each move,
        // equal sums taken afresh at every ply; with small weights, as
        // trained, and with the largest that there are.
        let mut rng = SplitMix64::new(74);
        let games = if cfg!(debug_assertions) { 1 } else { 6 };
        for largest in [30, 127] {
            let network = threats_network_of(73, largest);
            let mut list = ThreatList::new();
            let (mut moves, mut fresh) = (0, 0);
            for fen in FENS.iter().chain(KING_FENS) {
                for _ in 0..games {
                    let mut position = Position::from_chess960_fen(fen).unwrap();
                    let mut board = threats::Board::from_position(&position);
                    let mut sums = ThreatSums::new(&network, &board);
                    for _ in 0..120 {
                        let legal = position.legal_moves();
                        if legal.is_empty() {
                            break;
                        }
                        let mv = legal[rng.below(legal.len() as u64) as usize];
                        let mut next = sums.clone();
                        let change = Change::of(&position, mv);
                        next.apply_from(&sums, &network, &mut board, &change, &mut list);
                        position.play(mv);
                        let expected =
                            ThreatSums::new(&network, &threats::Board::from_position(&position));
                        fresh += usize::from(next.mirrors != sums.mirrors);
                        assert_eq!(next, expected, "{fen}: {mv}, now {}", position.to_fen());
                        sums = next;
                        moves += 1;
                    }
                }
            }
            assert!(
                moves > 500 && fresh > 5,
                "{moves} moves, {fresh} views changed"
            );
        }
    }

    #[test]
    fn threat_inputs_add_their_columns() {
        let base = synthetic_bytes(&KB4, 4, true, 8, 71);
        let plain = Network::from_bytes(&base, "plain").unwrap();
        // Zero threat weights: the evaluation of the network without them.
        let zero = Network::from_bytes(&with_threat_columns(&base, |_, _| 0), "zero").unwrap();
        // Random ones of every size.
        let random = Network::from_bytes(
            &with_threat_columns(&base, |column, row| {
                let mut rng = SplitMix64::new((column * HIDDEN + row) as u64);
                rng.below(256) as u8 as i8
            }),
            "random",
        )
        .unwrap();
        let mut changed = 0;
        for position in random_positions(&[FENS, KING_FENS].concat(), 19, 2, 50) {
            let (side, pieces) = (position.side_to_move(), position.occupied().count());
            let expected =
                Accumulator::new(&plain, &position).evaluate(&plain, side, pieces, false);
            let fen = position.to_fen();
            assert_eq!(
                Accumulator::new(&zero, &position).evaluate_position(&zero, &position),
                expected,
                "{fen}"
            );
            // Against the inputs summed afresh from the definition: every
            // bucketed input and every threat and pair, in 32 bits, clamped.
            let engine = Accumulator::new(&random, &position).evaluate_position(&random, &position);
            let board = threats::Board::from_position(&position);
            let mut reference = Accumulator::new(&random, &position);
            for perspective in Color::ALL {
                let mut sums = [0i32; HIDDEN];
                for (sum, &bias) in sums.iter_mut().zip(&random.hidden_bias.0) {
                    *sum = i32::from(bias);
                }
                let key = random.key_in(perspective, &position);
                let mut columns = Vec::new();
                for square in position.occupied() {
                    let piece = position.piece_at(square).unwrap();
                    columns.push(input(perspective, piece, square, key));
                }
                for column in columns {
                    for (sum, &w) in sums.iter_mut().zip(&random.hidden_weights[column].0) {
                        *sum += i32::from(w);
                    }
                }
                let mut extra = Vec::new();
                board.threats(perspective, |i| extra.push(i));
                board.pairs(perspective, |i| extra.push(threats::THREATS + i));
                for column in extra {
                    let weights = &random.threat_weights[column].0;
                    for (unit, sum) in sums.iter_mut().enumerate() {
                        let place = 8 * order::place_of(unit / 8, simd::lanes()) + unit % 8;
                        *sum += i32::from(weights[place]);
                    }
                }
                reference.sides[perspective.index()] = Layer(sums.map(|s| s.clamp(0, QA) as i16));
            }
            assert_eq!(
                engine,
                reference.evaluate(&random, side, pieces, false),
                "{fen}"
            );
            changed += usize::from(engine != expected);
        }
        assert!(
            changed > 50,
            "the threat columns changed only {changed} evaluations"
        );
    }

    #[test]
    fn threat_inputs_see_each_side_alike() {
        // A position and its colour-flipped twin, evaluated by a network with
        // random threat weights: the same score for the side to move.
        let base = synthetic_bytes(&KB4, 4, true, 8, 72);
        let network = Network::from_bytes(
            &with_threat_columns(&base, |column, row| {
                ((column * 7 + row * 13) % 61) as i8 - 30
            }),
            "threats",
        )
        .unwrap();
        for position in random_positions(&[FENS, KING_FENS].concat(), 20, 2, 40) {
            let flipped = mirrored(&position);
            assert_eq!(
                Accumulator::new(&network, &position).evaluate_position(&network, &position),
                Accumulator::new(&network, &flipped).evaluate_position(&network, &flipped),
                "{}",
                position.to_fen()
            );
        }
    }

    #[test]
    fn each_stack_serves_its_material() {
        // Stacks with no weights and an output bias of their own: each
        // position scores its material bucket's bias.
        let mut bytes = synthetic_stack_bytes(&KB4, 4, true, 8, (16, 32), 127, 31);
        let outputs = 8;
        let start = HEADER + 2 * (768 * 4 * HIDDEN + HIDDEN);
        let first_bias = start + outputs * 16 * HIDDEN;
        let second_weights = first_bias + 4 * outputs * 16;
        let output_weights = second_weights + outputs * 32 * 16 + 4 * outputs * 32;
        let output_bias = output_weights + outputs * 32;
        assert!(output_bias + 4 * outputs <= bytes.len());
        bytes[start..first_bias].fill(0);
        bytes[second_weights..second_weights + outputs * 32 * 16].fill(0);
        bytes[output_weights..output_bias].fill(0);
        for bucket in 0..outputs {
            let value = (813 * (bucket as i32 + 1)).to_le_bytes();
            bytes[output_bias + 4 * bucket..output_bias + 4 * bucket + 4].copy_from_slice(&value);
        }
        let network = Network::from_bytes(&bytes, "stacks").unwrap();
        let mut seen = [false; 8];
        for position in random_positions(&[FENS, KING_FENS].concat(), 14, 3, 80) {
            let pieces = position.occupied().count();
            let bucket = (pieces as usize - 2) / 4;
            seen[bucket] = true;
            let score = Accumulator::new(&network, &position).evaluate(
                &network,
                position.side_to_move(),
                pieces,
                false,
            );
            let expected = 813 * (bucket as Score + 1) * 400 / 8128;
            assert_eq!(score, expected, "{}", position.to_fen());
        }
        assert!(seen.iter().filter(|&&seen| seen).count() >= 6, "{seen:?}");
    }

    #[test]
    fn stack_headers_are_checked() {
        let good = synthetic_stack_bytes(&KB4, 4, true, 8, (16, 32), 127, 41);
        assert!(Network::from_bytes(&good, "good").is_ok());
        let broken = |at: usize, bytes: &[u8]| {
            let mut file = good.clone();
            file[at..at + bytes.len()].copy_from_slice(bytes);
            Network::from_bytes(&file, "broken")
        };
        assert!(broken(52, &0u16.to_le_bytes()).is_err(), "no first layer");
        assert!(
            broken(54, &65u16.to_le_bytes()).is_err(),
            "65 in the second layer"
        );
        assert!(
            broken(52, &8u16.to_le_bytes()).is_err(),
            "8, where the file holds 16"
        );
        assert!(broken(58, &[4]).is_err(), "layers that read something else");
        assert!(
            broken(58, &[1]).is_err(),
            "a second layer on 32, where the file holds 16"
        );
        assert!(
            broken(4, &1u16.to_le_bytes()).is_err(),
            "format 1, stacks' length"
        );
        assert!(Network::from_bytes(&good[..good.len() - 64], "short").is_err());
        // A bias beyond 2^24 could overflow a sum.
        let mut huge = good.clone();
        let first_bias = HEADER + 2 * (768 * 4 * HIDDEN + HIDDEN) + 8 * 16 * HIDDEN;
        huge[first_bias..first_bias + 4].copy_from_slice(&(1i32 << 25).to_le_bytes());
        assert!(Network::from_bytes(&huge, "huge").is_err());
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
        let stacked = Network::from_bytes(
            &synthetic_stack_bytes(&KB4, 4, true, 8, (16, 32), 127, 2),
            "stacks",
        )
        .unwrap();
        let stacked_eval = |position: &Position| {
            Accumulator::new(&stacked, position).evaluate(
                &stacked,
                position.side_to_move(),
                position.occupied().count(),
                false,
            )
        };
        let eval = |position: &Position| {
            Accumulator::new(&network, position).evaluate(
                &network,
                position.side_to_move(),
                position.occupied().count(),
                false,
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
            assert_eq!(
                stacked_eval(&position),
                stacked_eval(&mirrored(&position)),
                "{fen}"
            );
            assert_eq!(
                stacked_eval(&position),
                stacked_eval(&mirrored_left_right(&position)),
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
        // Ferrook ships must pass.
        let networks = shipped_networks();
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
                    false,
                );
                assert!(score > 100, "{}, {fen}: {score}", network.name);
            }
        }
    }

    #[test]
    fn a_file_is_read_again_only_if_it_has_changed() {
        let path = std::env::temp_dir().join(format!("ferrook-{}.nnue", std::process::id()));
        std::fs::write(&path, BUILT_IN).unwrap();
        // The network of the process stays as it is: other tests search.
        let read = |now: &Network| read_if_changed(now, &path);
        let first = read(&NETWORK).unwrap().expect("another file");
        assert!(read(&first).unwrap().is_none());
        // Written to again, it may hold other weights.
        let later = SystemTime::now() + std::time::Duration::from_secs(10);
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(later).unwrap();
        drop(file);
        let second = read(&first).unwrap().expect("written to again");
        assert!(read(&second).unwrap().is_none());
        // So does another network of the same length and time.
        let mut other = BUILT_IN.to_vec();
        let place = other.len() - 100;
        other[place] ^= 1;
        std::fs::write(&path, &other).unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_modified(later).unwrap();
        drop(file);
        let third = read(&second).unwrap().expect("other weights");
        assert!(third.hash != second.hash);
        std::fs::remove_file(&path).unwrap();
        assert!(read(&third).is_err());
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
    fn rows_used_where_they_lie_are_the_files() {
        let copied = Network::read(BUILT_IN, "copied", None).unwrap();
        let lying = Network::read(BUILT_IN, "in the program", Some(BUILT_IN)).unwrap();
        assert!(matches!(lying.hidden_weights, Rows::Shared(_)));
        // Threat weights at QA are doubled, and rows for the first units
        // alone filled up with zeros, so they cannot be used there; nor can
        // those in another order than this CPU's, as in a build that finds out
        // at its start that there is AVX2.
        let lies = matches!(lying.threat_weights, Rows::Shared(_));
        let ordered = usize::from(BUILT_IN[order::LANES].max(1)) == simd::lanes();
        let usable = BUILT_IN[61] == THREATS_TWICE && BUILT_IN[56..58] == [0, 0] && ordered;
        assert_eq!(lies, usable);
        assert!(lying.hidden_weights[..] == copied.hidden_weights[..]);
        assert!(lying.threat_weights[..] == copied.threat_weights[..]);
        assert_eq!(lying.hidden_bias, copied.hidden_bias);
        assert_eq!(lying.hash, copied.hash);
    }

    #[test]
    fn columns_in_another_order_mean_the_same() {
        // The order for the registers of AVX2, and for those of AVX-512.
        let base = synthetic_bytes(&KB4, 4, true, 8, 75);
        let file = with_threat_columns(&base, |column, row| (column * 31 + row * 7) as i8);
        let own = Network::from_bytes(&file, "own").unwrap();
        for lanes in [2, 4] {
            let mut ordered = file.clone();
            order::reorder(&mut ordered, lanes);
            assert!(ordered[HEADER..] != file[HEADER..]);
            let read = Network::from_bytes(&ordered, "ordered").unwrap();
            assert!(*read.threat_weights == *own.threat_weights);
            // Columns that feed only the first units have the units' order.
            ordered[56..58].copy_from_slice(&16u16.to_le_bytes());
            let refused = Network::from_bytes(&ordered, "few units").err().unwrap();
            assert!(refused.contains("in an order"), "{refused}");
        }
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
        assert!(broken(50, &410u16.to_le_bytes()).is_ok(), "scale 410");
        assert!(broken(50, &99u16.to_le_bytes()).is_err(), "scale 99");
        assert!(broken(50, &1001u16.to_le_bytes()).is_err(), "scale 1001");
        // What the stacks' layers read, in a network without stacks.
        for flags in 1..=3 {
            assert!(broken(58, &[flags]).is_err(), "flags {flags}, no stacks");
        }
        assert!(broken(59, &[1]).is_err(), "bucket 3 of twice 2");
        assert!(broken(59, &[3]).is_err(), "sets of buckets");
        let packed = broken(60, &[1]).err().unwrap();
        assert!(packed.contains("pack --plain"), "{packed}");
        assert!(broken(60, &[2]).is_err(), "byte 60");
        for at in [61, 62, 63] {
            assert!(broken(at, &[1]).is_err(), "unused byte {at}");
        }
        assert!(Network::from_bytes(&good[..good.len() - 64], "short").is_err());
    }

    #[test]
    fn the_file_names_the_scale() {
        // The same weights at 1,000 centipawns a unit and at 100, with an
        // output layer and with stacks: both scores are cut towards zero, so
        // a tenth of the first is the second.
        let base = synthetic_bytes(&KB4, 4, true, 8, 31);
        let stacks = with_stacks(&base, (16, 32), 127, 32);
        let positions = random_positions(FENS, 14, 2, 40);
        for bytes in [base, stacks] {
            let scaled = |scale: u16| {
                let mut file = bytes.clone();
                file[50..52].copy_from_slice(&scale.to_le_bytes());
                Network::from_bytes(&file, "scaled").unwrap()
            };
            let (large, small) = (scaled(1000), scaled(100));
            let mut seen = 0;
            for position in &positions {
                let score = |network: &Network| {
                    Accumulator::new(network, position).evaluate_position(network, position)
                };
                assert_eq!(score(&large) / 10, score(&small), "{}", position.to_fen());
                seen += usize::from(score(&small) != 0);
            }
            assert!(seen > positions.len() / 2, "{seen}");
        }
    }

    #[test]
    fn positions_with_many_men_have_a_network_of_their_own() {
        let network = |fen: &str| for_root(&Position::from_fen(fen).unwrap(), 1, None, false);
        let wide = |fen: &str| matches!(network(fen), Evaluator::Wide(_));
        assert!(wide(STARTPOS_FEN));
        assert!(!wide("8/8/4kp2/8/3K1P2/8/5R2/3r4 w - - 0 1"));
        // Its hash, too, is that of the weights in its file.
        let many = &BUILT_IN_NETWORK_FOR_MANY;
        if BUILT_IN_FOR_MANY[order::LANES] == 0 {
            assert_eq!(many.hash, fnv1a(&BUILT_IN_FOR_MANY[HEADER..]));
        }
    }

    #[test]
    fn network_hashes_cover_the_weights() {
        // A network's hash is that of its weights alone, so it is the same
        // with or without a header: the built-in one's, and the hash that
        // crates/ferrook/networks/README.md records for clean-kb12-ls8-thr-k256-sb640-fin.
        // (The build script takes it before it changes the columns' order.)
        if BUILT_IN[order::LANES] == 0 {
            assert_eq!(NETWORK.hash, fnv1a(&BUILT_IN[HEADER..]));
        }
        if let Some(clean) = clean_network() {
            let clean = Network::from_bytes(&clean, "clean").unwrap();
            assert_eq!(clean.hash, 0x9bd6_b1ad_686f_b9b5);
        }
    }

    #[test]
    fn the_largest_output_is_exact() {
        // Every output weight at the largest the loader allows, every
        // activation at its ceiling: 2 * HIDDEN terms of QA² * 128, more
        // than 32 bits hold once HIDDEN reaches 256.
        // In every output bucket, so whichever the pieces choose.
        let outputs = 8;
        let mut bytes = synthetic_bytes(&KB4, 4, true, outputs as u16, 9);
        let start = HEADER + 2 * (768 * 4 * HIDDEN + HIDDEN);
        let biases = start + outputs * 4 * HIDDEN;
        for pair in bytes[start..biases].as_chunks_mut::<2>().0 {
            *pair = (MAX_OUTPUT_WEIGHT as i16).to_le_bytes();
        }
        bytes[biases..biases + 2 * outputs].fill(0);
        let network = Network::from_bytes(&bytes, "largest").unwrap();
        let accumulator = Accumulator {
            sides: [Layer([QA as i16; HIDDEN]); 2],
            keys: [Key::NONE; 2],
        };
        // (2 * HIDDEN * QA² * 128 / QA) * 400 / (QA * QB) = 1,600 * HIDDEN.
        assert_eq!(
            accumulator.evaluate(&network, Color::White, 32, false),
            1_600 * HIDDEN as Score
        );
    }
}
