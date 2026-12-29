// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Vector arithmetic for the evaluation network ([`crate::nnue`]): a hidden
//! layer updated for a move, the threat sums updated for one, the output's
//! sum of activations times weights, and the stacks' pairwise products and
//! dense layers.
//!
//! Each operation has a portable version and versions for AVX-512, AVX2,
//! SSE4.1 and NEON:
//! - AVX-512 is for builds that enable AVX512BW (`-C target-cpu` or
//!   `-C target-feature`), and uses VNNI's multiply, add and accumulate when
//!   AVX512VNNI is enabled as well;
//! - AVX2 is for builds that enable it, and for all others where the CPU turns
//!   out to have it when the engine starts; it uses the same instructions from
//!   AVX-VNNI when `avxvnni` is enabled;
//! - SSE4.1, with SSSE3, serves those other builds where the CPU has no AVX2;
//! - NEON is part of every 64-bit Arm target; its layers use the dot product
//!   of bytes where the build enables it or the CPU turns out to have it.
//!
//! Every version does the same integer arithmetic, rounding included, and
//! nothing overflows (the bounds in [`crate::nnue`] see to that), so every
//! version gives the same results: the tests compare
//! each with the portable one, and the bench node count is the same on
//! every build. The instructions are used as Intel's and Arm's intrinsics
//! references describe them.
//!
//! The update is specialised to the shapes a move produces (one piece off
//! and one on; two off and one on for a capture; two and two for castling),
//! so that its inner loops have fixed lengths. The sums keep [`UNROLL`]
//! accumulators, so that a multiply-add need not wait for the one before.

use std::sync::atomic::AtomicI16;

use crate::nnue::{Layer, Layer8, MAX_OUTPUT_WEIGHT, MOST_UNITS, QA, QS, QW, STEP};

/// The largest output term in size: an activation (at most [`QA`]) times an
/// output weight (at most [`MAX_OUTPUT_WEIGHT`] in size), times the
/// activation again.
const MAX_TERM: i64 = QA as i64 * MAX_OUTPUT_WEIGHT as i64 * QA as i64;

/// Hints that the weights of threat input `input`, a column of `columns`,
/// will be read soon (see [`prefetch`]). It may lie beyond the last one.
///
/// Of a wide network's columns only the first [`AHEAD`] weights are asked for
/// here: [`accumulate`] asks for the next ones while it adds those before
/// them. A processor keeps track of a few dozen cache lines on their way at
/// most, and whole columns of so many lines made it wait.
#[inline(always)]
pub fn prefetch_column<const H: usize>(columns: &[Layer8<H>], input: usize) {
    let column = columns.as_ptr().wrapping_add(input).cast::<u8>();
    let count = const { if in_parts::<H>() { AHEAD } else { H } };
    // Counted from 0 to a constant, so that the compiler knows how many
    // lines there are.
    for line in (0..count).step_by(64) {
        prefetch(column.wrapping_add(line));
    }
}

/// How many weights of a wide network's threat column are asked for ahead of
/// their use (as Stockfish does, too).
const AHEAD: usize = 128;

/// Whether the columns of a network of `H` units are asked for part by part.
const fn in_parts<const H: usize>() -> bool {
    H > 512
}

/// Hints, in a wide network, that the `COUNT` weights of `column` that lie
/// [`AHEAD`] behind those from `block` on will be read soon. The last blocks,
/// with nothing after them to ask for, ask for themselves again.
#[inline(always)]
fn prefetch_next<const H: usize, const COUNT: usize>(column: *const i8, block: usize) {
    if const { in_parts::<H>() } {
        let next = (block + AHEAD).min(H - COUNT);
        for line in (0..COUNT).step_by(64) {
            prefetch(column.wrapping_add(next + line).cast());
        }
    }
}

/// The scores of a learning table, from the start of a cache line on, so that
/// those of a piece for its 64 destinations lie in two lines.
pub struct Scores(Box<[ScoreLine]>);

/// A cache line of scores.
#[repr(C, align(64))]
struct ScoreLine([AtomicI16; 32]);

impl Scores {
    /// `count` scores that start at `start`: whole lines of them.
    pub fn new(count: usize, start: i16) -> Scores {
        assert_eq!(count % 32, 0, "a table is made of whole lines");
        let line = || ScoreLine(std::array::from_fn(|_| AtomicI16::new(start)));
        Scores(std::iter::repeat_with(line).take(count / 32).collect())
    }
}

impl std::ops::Deref for Scores {
    type Target = [AtomicI16];

    #[inline(always)]
    #[allow(unsafe_code)]
    fn deref(&self) -> &[AtomicI16] {
        const { assert!(size_of::<ScoreLine>() == 32 * size_of::<AtomicI16>()) };
        // SAFETY: a line is 32 scores and nothing else, by its size, so the
        // scores of all lines lie one behind the other. They are borrowed for
        // as long as the lines are.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), 32 * self.0.len()) }
    }
}

impl std::ops::DerefMut for Scores {
    #[inline(always)]
    #[allow(unsafe_code)]
    fn deref_mut(&mut self) -> &mut [AtomicI16] {
        // SAFETY: as in `deref`, and the lines are borrowed for this alone.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast(), 32 * self.0.len()) }
    }
}

/// Hints that the cache line at `address` will be read soon. The processor
/// may load it early or ignore the hint; no result depends on it, and any
/// address is allowed, as a prefetch never faults.
#[inline(always)]
#[allow(unsafe_code)]
pub fn prefetch(address: *const u8) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        // SAFETY: SSE is part of every x86-64 target, and a prefetch neither
        // faults nor changes anything a program can observe.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(address.cast()) };
    }
    #[cfg(target_arch = "aarch64")]
    // SAFETY: PRFM is a hint of the base A64 instruction set: at most it
    // reads the line into the caches, and it never faults, whatever the
    // address, nor writes memory or flags.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{address}]",
            address = in(reg) address,
            options(readonly, nostack, preserves_flags),
        );
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = address;
    }
}

/// How many vectors the sums work on at once, each with an accumulator of
/// its own.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
const UNROLL: usize = 4;

/// Ends a function with the best version of an operation that the build and
/// the CPU have. An engine built for AVX-512 or AVX2 runs on such CPUs only,
/// and calls that version without asking. Any other x86-64 build asks the CPU
/// first (the standard library does so once and keeps the answer).
macro_rules! best {
    ($name:ident $(::<$($generic:tt),*>)? ($($argument:expr),*)) => {{
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
        #[allow(unsafe_code)]
        // SAFETY: the engine is built for CPUs with AVX-512 (F and BW).
        return unsafe { avx512::$name$(::<$($generic),*>)?($($argument),*) };
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
        #[allow(unsafe_code)]
        if has_avx2() {
            // SAFETY: the CPU has AVX2.
            return unsafe { avx2::$name$(::<$($generic),*>)?($($argument),*) };
        }
        #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
        #[allow(unsafe_code)]
        if has_sse41() {
            // SAFETY: the CPU has SSSE3 and SSE4.1.
            return unsafe { sse41::$name$(::<$($generic),*>)?($($argument),*) };
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        return neon::$name$(::<$($generic),*>)?($($argument),*);
        #[cfg(not(any(
            all(target_arch = "x86_64", target_feature = "avx512bw"),
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        portable::$name$(::<$($generic),*>)?($($argument),*)
    }};
}

/// Whether the CPU has AVX2 or Arm's dot product of bytes, for builds that do
/// not know: the CPU is asked once. The environment variable
/// `FERROOK_OLDER_CPU` makes the engine take it for one without them, so that
/// one machine can test and profile both kinds of code of such a build.
#[cfg(any(
    all(target_arch = "x86_64", not(target_feature = "avx2")),
    all(target_arch = "aarch64", target_feature = "neon")
))]
static IS_NEWER: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
    #[cfg(target_arch = "x86_64")]
    let newer = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(target_arch = "aarch64")]
    let newer = std::arch::is_aarch64_feature_detected!("dotprod");
    newer && std::env::var_os("FERROOK_OLDER_CPU").is_none()
});

/// Whether the CPU has AVX2; true without asking in a build for such CPUs.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avx512bw")
))]
#[inline(always)]
fn has_avx2() -> bool {
    true
}

/// See the build for CPUs with AVX2 only, above.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(test)]
    if tests::OLDER.get() {
        return false;
    }
    *IS_NEWER
}

/// Whether the CPU has SSE4.1 and SSSE3, as those since about 2008 do.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[inline(always)]
fn has_sse41() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1") && std::arch::is_x86_feature_detected!("ssse3")
}

/// Whether the CPU has the dot product of bytes (FEAT_DotProd), as newer Arm
/// CPUs do; true without asking in a build for such CPUs, as macOS's are.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
fn has_dot_product() -> bool {
    #[cfg(test)]
    if tests::OLDER.get() {
        return false;
    }
    cfg!(target_feature = "dotprod") || *IS_NEWER
}

/// `from`, minus each layer of `subtract`, plus each layer of `add`, written
/// to `out`.
///
/// The arithmetic wraps at 16 bits, which changes nothing: the network's
/// bounds keep every value of an accumulator within 16 bits.
#[inline]
pub fn update<const H: usize>(
    out: &mut Layer<H>,
    from: &Layer<H>,
    subtract: &[&Layer<H>],
    add: &[&Layer<H>],
) {
    match (subtract, add) {
        ([], []) => *out = *from,
        ([one], [on]) => fixed(out, from, [*one], [*on]),
        ([one, two], [on]) => fixed(out, from, [*one, *two], [*on]),
        ([one, two], [on, other]) => fixed(out, from, [*one, *two], [*on, *other]),
        // No move changes the board otherwise.
        _ => portable::update(out, from, subtract, add),
    }
}

/// `layer` minus the columns of `subtract` and plus those of `add`, any
/// number of each, in place: for the accumulator cache's refreshes (see
/// [`crate::nnue::Cache`]), which happen only when a king changes bucket, so
/// these plain loops are left to the compiler to vectorise. The arithmetic
/// wraps, as every version's does; the result is exact whenever it fits in
/// 16 bits, which the network's bounds ensure.
pub fn update_in_place<const H: usize>(
    layer: &mut Layer<H>,
    subtract: &[&Layer<H>],
    add: &[&Layer<H>],
) {
    for column in subtract {
        for (value, weight) in layer.0.iter_mut().zip(&column.0) {
            *value = value.wrapping_sub(*weight);
        }
    }
    for column in add {
        for (value, weight) in layer.0.iter_mut().zip(&column.0) {
            *value = value.wrapping_add(*weight);
        }
    }
}

/// [`update`] for `S` layers off and `A` on.
#[inline(always)]
fn fixed<const H: usize, const S: usize, const A: usize>(
    out: &mut Layer<H>,
    from: &Layer<H>,
    subtract: [&Layer<H>; S],
    add: [&Layer<H>; A],
) {
    best!(update(out, from, &subtract, &add))
}

/// `from`, minus the columns of `columns` that `subtract` names, plus those
/// `add` names, written to `out`: one side's threat sums after a move (see
/// [`crate::nnue::ThreatSums::apply_from`]). One pass over the sums, held in
/// registers while the int8 columns are widened onto them; it walks
/// `subtract` and `add` once for every 128 sums.
///
/// With [`in_pairs`] it takes the columns two at a time: both lists must have
/// an even length, what is no column counting as one of zeros, and the columns
/// the order of [`crate::order`].
///
/// The arithmetic wraps at 16 bits, which changes nothing: no position that
/// a game can reach has enough of these inputs to leave them (see
/// [`crate::nnue`]).
#[inline]
pub fn accumulate<const H: usize>(
    out: &mut [i16; H],
    from: &[i16; H],
    columns: &[Layer8<H>],
    subtract: &[u32],
    add: &[u32],
) {
    // The number after the last column's stands for none.
    let known = |&index: &u32| index as usize <= columns.len();
    debug_assert!(subtract.iter().chain(add).all(known));
    best!(accumulate(out, from, columns, subtract, add))
}

/// The 16-byte lanes of the registers in which [`accumulate`] adds two columns
/// at a time, as it does with AVX2 and AVX-512; 1 if it takes one at a time.
#[inline(always)]
pub fn lanes() -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    return 4;
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    return if has_avx2() { 2 } else { 1 };
    #[cfg(not(target_arch = "x86_64"))]
    1
}

/// Whether [`accumulate`] takes the columns two at a time.
#[inline(always)]
pub fn in_pairs() -> bool {
    lanes() > 1
}

/// The column of [`ferrook_core::threats::NO_INPUT`], which makes the number of
/// columns even.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
static NO_COLUMN: Layer8<MOST_UNITS> = Layer8([0; MOST_UNITS]);

/// The lengths [`dot`] takes are multiples of this: the most values any of
/// its vector paths takes in one step (AVX-512's, four vectors of 32).
pub const DOT_STEP: usize = 128;

/// The sum over `values` of `clamp(value, 0, QA)²` times the matching
/// weight, exact. `values` and `weights` have the same length, a multiple of
/// [`DOT_STEP`] and at most [`MOST_UNITS`]: the evaluation passes a whole side's
/// layer. Checked here, since the vector paths' loads rely on it.
///
/// The network's bounds keep an activation times an output weight within 16
/// bits, so the sum is computed as that product times the activation again:
/// the shape of the multiply-add that vector units do in one step.
#[inline]
pub fn dot(values: &[i16], weights: &[i16]) -> i64 {
    dispatch::<false>(values, &[], weights)
}

/// [`dot`] over `values` with the matching `shifts` added: the units with
/// their threat sums (see [`crate::nnue::Accumulator::evaluate_with`]).
/// The additions saturate at 16 bits, which changes nothing: the clamp to
/// [0, [`QA`]] that follows sends a saturated value where it would send the
/// exact one.
#[inline]
pub fn dot_shifted(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
    assert!(
        shifts.len() == values.len(),
        "{} shifts for {} values",
        shifts.len(),
        values.len()
    );
    dispatch::<true>(values, shifts, weights)
}

/// The version of [`dot`] or, with `SHIFTED`, of [`dot_shifted`] that the
/// build has; without it, `shifts` is empty and never read.
#[inline(always)]
fn dispatch<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
    assert!(
        values.len() == weights.len()
            && values.len() <= MOST_UNITS
            && values.len().is_multiple_of(DOT_STEP),
        "a dot product over {} values and {} weights",
        values.len(),
        weights.len()
    );
    best!(dot::<SHIFTED>(values, shifts, weights))
}

/// The bytes a perspective's accumulator gives the stacks: its two halves
/// clamped to [0, QA] and multiplied pairwise, `(a·b + 128) >> 8`, which is
/// the product at 254 per 1.0 rounded to the nearest, at most 254. (The units
/// are doubled for it, `(2a·2b + 512) >> 10`, as the threat sums need it: see
/// [`pairwise_shifted`].)
#[inline]
pub fn pairwise<const H: usize>(layer: &Layer<H>, out: &mut [u8]) {
    products::<false, H>(layer, &[0; H], out);
}

/// [`pairwise`] with `shifts` added to the units: these stand at twice [`QA`],
/// so the units are doubled first and clamped to [0, 2·QA]. The doubling and
/// the addition stop at the ends of 16 bits, which changes nothing while a
/// shift is at most 32,767 - 2·QA in size: a unit whose double passes 16 bits
/// then lies beyond the same end of the clamp with any shift. (Threat sums stay
/// below 29,700, see [`crate::nnue::ThreatSums`].)
#[inline]
pub fn pairwise_shifted<const H: usize>(layer: &Layer<H>, shifts: &[i16; H], out: &mut [u8]) {
    products::<true, H>(layer, shifts, out);
}

/// [`pairwise`], or [`pairwise_shifted`] if `SHIFTED`, by the best version
/// for the CPU the build is for.
#[inline]
fn products<const SHIFTED: bool, const H: usize>(
    layer: &Layer<H>,
    shifts: &[i16; H],
    out: &mut [u8],
) {
    assert!(out.len() == H / 2, "a side's products");
    best!(pairwise::<SHIFTED, H>(layer, shifts, out))
}

/// The clipped ReLU of a stack layer's sum, at [`QS`] per 1.0, as a byte at
/// 127 per 1.0, rounded to the nearest.
#[inline(always)]
pub fn clipped(sum: i32) -> u8 {
    ((sum.clamp(0, QS) + QW / 2) / QW) as u8
}

/// The squared clipped ReLU of a stack layer's sum, on the same scales:
/// `clamp(x, 0, QS)²` over [`UNIT`], rounded to the nearest. (No square of a
/// clamped sum lies halfway: that would take a square with an odd power of
/// two, 2^11, as a factor.)
///
/// The division goes in steps that a vector of 32-bit values can take: a
/// shift right by 12, then the division by 127 as a multiplication by 16,514
/// and a shift right by 21, exact for every square of a clamped sum plus
/// `UNIT / 2` (at most 16,192 after the first shift, so the product stays
/// within 31 bits; a test checks every sum).
#[inline(always)]
pub fn squared(sum: i32) -> u8 {
    let x = sum.clamp(0, QS);
    ((((x * x + UNIT / 2) >> 12) * 16_514) >> 21) as u8
}

/// What a squared sum is divided by to give a byte at 127 per 1.0:
/// `QS² / 127`, which is `127 << 12`.
const UNIT: i32 = QS / 127 * QS;
const _: () = assert!(UNIT == 127 << 12);
const _: () = assert!(((QS * QS + UNIT / 2) >> 12) * 16_514 < i32::MAX);

/// 64 weights of a small layer, which begin where a cache line does, so that
/// no vector of them lies in two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct Block([i8; 64]);

/// `weights` in blocks.
pub fn in_blocks(weights: &[i8]) -> Box<[Block]> {
    let (blocks, rest) = weights.as_chunks();
    assert!(rest.is_empty(), "a small layer's weights");
    blocks.iter().map(|&weights| Block(weights)).collect()
}

/// The weights of `blocks` in a row.
#[inline(always)]
#[allow(unsafe_code)]
fn in_a_row(blocks: &[Block]) -> &[i8] {
    // SAFETY: a block is 64 weights and nothing else, so a slice of blocks is
    // one of 64 times as many weights.
    unsafe { std::slice::from_raw_parts(blocks.as_ptr().cast(), 64 * blocks.len()) }
}

/// The weights of a stack's first layer of 16 neurons, as [`first_layer`]
/// takes them.
pub struct FirstWeights {
    /// For each group of four inputs, the four weights of each neuron in turn.
    groups: Box<[Block]>,
    /// What [`FirstWeights::new`] took off some of them.
    rests: Box<[Rest]>,
}

/// A part of the weights for the group of four inputs with this number.
struct Rest {
    group: usize,
    weights: Block,
}

/// Whether the vector versions multiply bytes as x86 did before VNNI: an
/// unsigned with a signed one, two neighbouring products added in 16 bits.
const ADDS_IN_16_BITS: bool = cfg!(target_arch = "x86_64")
    && if cfg!(target_feature = "avx512bw") {
        !cfg!(target_feature = "avx512vnni")
    } else {
        !cfg!(target_feature = "avxvnni")
    };

impl FirstWeights {
    /// `weights`, in the order of [`portable::dense`].
    ///
    /// The inputs go up to 254 (see [`pairwise`]), so where two products are
    /// added in 16 bits, two weights of one sign that are above 129 together
    /// could be too much. Half of such a pair is kept by itself, and its
    /// group of inputs is taken a second time. (There are few: 142 pairs of
    /// 32,768 in the network of Ferrook 0.5.1. An input above 127 is in most
    /// evaluations.)
    pub fn new(weights: &[i8]) -> FirstWeights {
        let mut groups = in_blocks(weights);
        let mut rests = Vec::new();
        if ADDS_IN_16_BITS {
            for (group, block) in groups.iter_mut().enumerate() {
                let mut rest = Block([0; 64]);
                let pairs = block.0.as_chunks_mut::<2>().0.iter_mut();
                for (pair, rest) in pairs.zip(rest.0.as_chunks_mut::<2>().0) {
                    let fits = [1, -1].iter().all(|sign| {
                        let sum: i32 = pair.iter().map(|&w| (sign * i32::from(w)).max(0)).sum();
                        254 * sum <= i32::from(i16::MAX)
                    });
                    if !fits {
                        *rest = pair.map(|weight| weight - weight / 2);
                        *pair = pair.map(|weight| weight / 2);
                    }
                }
                if rest.0 != [0; 64] {
                    let weights = rest;
                    rests.push(Rest { group, weights });
                }
            }
        }
        let rests = rests.into_boxed_slice();
        FirstWeights { groups, rests }
    }
}

/// A stack's first layer, of 16 neurons: for each, its bias plus half the
/// products of `input`'s bytes with its weights ([`pairwise`]'s products
/// stand at 254 per 1.0, the sums at 127 times the weights' scale), rounded
/// to the nearest. The groups of four inputs that are all zero, as most are,
/// are left out.
#[inline]
pub fn first_layer<const H: usize>(
    input: &[u8; H],
    weights: &FirstWeights,
    bias: &[i32; 16],
) -> [i32; 16] {
    assert!(weights.groups.len() == H / 4, "a stack's first layer");
    let mut sums = bias.map(|bias| 2 * bias + 1);
    first(input, weights, &mut sums);
    sums.map(|sum| sum >> 1)
}

/// A stack's second layer, of 32 neurons on the 16 or 32 bytes that the
/// first gives it: for each, its bias plus the products of `input`'s bytes,
/// at most 127, with its weights, which `weights` holds in the order of
/// [`portable::dense`].
#[inline(always)]
pub fn second_layer<const READ: usize>(
    input: &[u8; READ],
    weights: &[Block],
    bias: &[i32; 32],
) -> [i32; 32] {
    let mut sums = [0; 32];
    second(input, in_a_row(weights), bias, &mut sums);
    sums
}

/// Adds the products of [`first_layer`] to `sums`.
#[inline(always)]
fn first<const H: usize>(input: &[u8; H], weights: &FirstWeights, sums: &mut [i32; 16]) {
    best!(sparse(input, weights, sums))
}

/// Numbers of groups of four inputs. Listed like this, one loop takes all the
/// groups in use, and its end is the only branch that a CPU cannot foresee.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
type Numbers = [u8; MOST_UNITS / 4];

/// Takes the next eight groups, for whose number `eights` lie before them:
/// adds those whose bit is set in `marks`, the lowest for the first of them,
/// to the `count` in `numbers`, and returns how many there are then. (The
/// caller keeps the count: beside the numbers it would stay in memory with
/// them, and each step would wait for the one before.)
///
/// # Safety
///
/// `eights` is below `MOST_UNITS / 32`, and `count` at most eight times as
/// large.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline(always)]
#[allow(unsafe_code)]
unsafe fn take_eight(eights: usize, marks: u8, numbers: &mut Numbers, count: usize) -> usize {
    const { assert!(MOST_UNITS / 4 <= 256, "a group's number takes a byte") };
    debug_assert!(eights < MOST_UNITS / 32 && count <= 8 * eights);
    // For every byte the places of its bits, one to a byte, the lowest first.
    // The last byte says how many they are, less one: where there are eight,
    // this is the last place, too.
    static PLACES: [u64; 256] = {
        let mut table = [0; 256];
        let mut marks = 0;
        while marks < 256 {
            let (mut places, mut count, mut place) = ([0; 8], 0, 0);
            while place < 8 {
                if marks >> place & 1 == 1 {
                    places[count] = place;
                    count += 1;
                }
                place += 1;
            }
            places[7] = (count as u8).wrapping_sub(1);
            table[marks] = u64::from_le_bytes(places);
            marks += 1;
        }
        table
    };
    let places = PLACES[usize::from(marks)];
    // Every byte gets the groups that lie before. Only the last one of a mark
    // without a bit overflows, and out of the word.
    let eight = places.wrapping_add(0x0808_0808_0808_0808 * eights as u64);
    // SAFETY: by the caller's word, the eight bytes end within the numbers.
    unsafe {
        let end = numbers.as_mut_ptr().add(count);
        end.cast::<[u8; 8]>().write(eight.to_le_bytes());
    }
    count.wrapping_add_signed((places as i64 >> 56) as isize + 1)
}

#[inline(always)]
fn second(input: &[u8], weights: &[i8], bias: &[i32; 32], sums: &mut [i32; 32]) {
    best!(second(input, weights, bias, sums))
}

/// The versions for any CPU: the fallback, and the reference the tests hold
/// the others to.
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    ),
    allow(dead_code)
)]
pub mod portable {
    use super::{FirstWeights, Layer, Layer8, MAX_TERM, QA, STEP};

    /// How many output terms [`dot`] adds in 32 bits before moving the sum
    /// to 64: 256 terms of at most [`MAX_TERM`], 2,130,739,200, still fit.
    const CHUNK: usize = 256;
    const _: () = assert!(CHUNK as i64 * MAX_TERM <= i32::MAX as i64);
    const _: () = assert!(STEP.is_multiple_of(CHUNK));

    /// See [`super::update`].
    pub fn update<const H: usize>(
        out: &mut Layer<H>,
        from: &Layer<H>,
        subtract: &[&Layer<H>],
        add: &[&Layer<H>],
    ) {
        for (i, slot) in out.0.iter_mut().enumerate() {
            let mut value = from.0[i];
            for layer in subtract {
                value = value.wrapping_sub(layer.0[i]);
            }
            for layer in add {
                value = value.wrapping_add(layer.0[i]);
            }
            *slot = value;
        }
    }

    /// See [`super::accumulate`].
    pub fn accumulate<const H: usize>(
        out: &mut [i16; H],
        from: &[i16; H],
        columns: &[Layer8<H>],
        subtract: &[u32],
        add: &[u32],
    ) {
        *out = *from;
        for &index in subtract {
            for (sum, &weight) in out.iter_mut().zip(&columns[index as usize].0) {
                *sum = sum.wrapping_sub(i16::from(weight));
            }
        }
        for &index in add {
            for (sum, &weight) in out.iter_mut().zip(&columns[index as usize].0) {
                *sum = sum.wrapping_add(i16::from(weight));
            }
        }
    }

    /// See [`super::pairwise`].
    pub fn pairwise<const SHIFTED: bool, const H: usize>(
        layer: &Layer<H>,
        shifts: &[i16; H],
        out: &mut [u8],
    ) {
        let unit = |i: usize| {
            let shift = if SHIFTED { shifts[i] } else { 0 };
            let value = layer.0[i].saturating_mul(2).saturating_add(shift);
            i32::from(value.clamp(0, 2 * QA as i16))
        };
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = ((unit(i) * unit(H / 2 + i) + 512) >> 10) as u8;
        }
    }

    /// For each neuron, its bias plus the products of `input`'s bytes with its
    /// weights, into `sums`. `weights`
    /// holds, for each group of four inputs in turn, the four weights of each
    /// neuron in turn, the order in which a vector takes one group for
    /// several neurons at once.
    pub fn dense(input: &[u8], weights: &[i8], bias: &[i32], sums: &mut [i32]) {
        let outputs = sums.len();
        assert_eq!(weights.len(), input.len() * outputs);
        sums.copy_from_slice(bias);
        let groups = input.as_chunks::<4>().0;
        for (group, block) in groups.iter().zip(weights.chunks_exact(4 * outputs)) {
            add_group(group, block, sums);
        }
    }

    /// Adds the products of four inputs with their weights to every neuron's sum.
    #[inline(always)]
    fn add_group(group: &[u8; 4], block: &[i8], sums: &mut [i32]) {
        for (sum, neuron) in sums.iter_mut().zip(block.as_chunks::<4>().0) {
            for (&input, &weight) in group.iter().zip(neuron) {
                *sum += i32::from(input) * i32::from(weight);
            }
        }
    }

    /// See [`super::first_layer`].
    pub fn sparse<const H: usize>(input: &[u8; H], weights: &FirstWeights, sums: &mut [i32; 16]) {
        let groups = input.as_chunks::<4>().0;
        for (group, block) in groups.iter().zip(&weights.groups) {
            if *group != [0; 4] {
                add_group(group, &block.0, sums);
            }
        }
        for rest in &weights.rests {
            add_group(&groups[rest.group], &rest.weights.0, sums);
        }
    }

    /// See [`super::second_layer`].
    pub fn second(input: &[u8], weights: &[i8], bias: &[i32; 32], sums: &mut [i32; 32]) {
        dense(input, weights, bias, sums);
    }

    /// See [`super::dot`]. The terms are added in 32 bits [`CHUNK`] at a
    /// time, and the chunks' sums in 64.
    pub fn dot<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
        let shift = |i: usize| if SHIFTED { shifts[i] } else { 0 };
        values
            .chunks(CHUNK)
            .zip(weights.chunks(CHUNK))
            .enumerate()
            .map(|(chunk, (values, weights))| {
                let mut sum = 0i32;
                for (k, (&value, &weight)) in values.iter().zip(weights).enumerate() {
                    let value = value.saturating_add(shift(chunk * CHUNK + k));
                    let activation = value.clamp(0, QA as i16);
                    sum += i32::from(activation * weight) * i32::from(activation);
                }
                i64::from(sum)
            })
            .sum()
    }
}

/// AVX-512: 32 values a vector, sums of 16 lanes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[allow(unsafe_code)]
mod avx512 {
    use core::arch::x86_64::*;

    use super::{
        Block, FirstWeights, Layer, Layer8, MAX_TERM, MOST_UNITS, NO_COLUMN, QA, STEP, UNROLL,
        prefetch_next, take_eight,
    };

    const WIDTH: usize = 32;
    const _: () = assert!(STEP.is_multiple_of(UNROLL * WIDTH));
    const _: () = assert!(super::DOT_STEP.is_multiple_of(UNROLL * WIDTH));
    // Each of the 16 lanes of an accumulator gets two terms per vector it
    // takes.
    const _: () = assert!((MOST_UNITS / (UNROLL * WIDTH) * 2) as i64 * MAX_TERM <= i32::MAX as i64);

    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn update<const H: usize, const S: usize, const A: usize>(
        out: &mut Layer<H>,
        from: &Layer<H>,
        subtract: &[&Layer<H>; S],
        add: &[&Layer<H>; A],
    ) {
        const { assert!(H.is_multiple_of(STEP)) };
        // SAFETY: each load and store covers WIDTH values from offset `i`, a
        // multiple of WIDTH below H, so inside the layer's array; the
        // unaligned forms need no alignment, and `out` is a distinct mutable
        // borrow.
        unsafe {
            for i in (0..H).step_by(WIDTH) {
                let mut value = _mm512_loadu_si512(from.0.as_ptr().add(i).cast());
                for layer in subtract {
                    let column = _mm512_loadu_si512(layer.0.as_ptr().add(i).cast());
                    value = _mm512_sub_epi16(value, column);
                }
                for layer in add {
                    let column = _mm512_loadu_si512(layer.0.as_ptr().add(i).cast());
                    value = _mm512_add_epi16(value, column);
                }
                _mm512_storeu_si512(out.0.as_mut_ptr().add(i).cast(), value);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn accumulate<const H: usize>(
        out: &mut [i16; H],
        from: &[i16; H],
        columns: &[Layer8<H>],
        subtract: &[u32],
        add: &[u32],
    ) {
        /// The sums a pass holds in registers: 128 of them.
        const VECTORS: usize = 4;
        const BLOCK: usize = VECTORS * WIDTH;
        const { assert!(H.is_multiple_of(BLOCK)) };
        // SAFETY: as in `update`: every load and store of sums covers WIDTH
        // values from a multiple of WIDTH below H. `columns[..]`
        // checks each index, and each load of a column takes 2 * WIDTH int8
        // values from a multiple of that below H, its length.
        unsafe {
            // Each byte times one, and two neighbours, one of either column, added.
            let ones = _mm512_set1_epi8(1);
            for block in (0..H).step_by(BLOCK) {
                let mut sums = [_mm512_setzero_si512(); VECTORS];
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm512_loadu_si512(from.as_ptr().add(block + k * WIDTH).cast());
                }
                for pair in subtract.as_chunks::<2>().0 {
                    let [a, b] = pair.map(|index| {
                        let column = columns.get(index as usize);
                        let column = column.map_or(NO_COLUMN.0.as_ptr(), |own| own.0.as_ptr());
                        prefetch_next::<H, BLOCK>(column, block);
                        column.add(block)
                    });
                    for k in 0..VECTORS / 2 {
                        let a = _mm512_loadu_si512(a.add(2 * k * WIDTH).cast());
                        let b = _mm512_loadu_si512(b.add(2 * k * WIDTH).cast());
                        let low = _mm512_maddubs_epi16(ones, _mm512_unpacklo_epi8(a, b));
                        let high = _mm512_maddubs_epi16(ones, _mm512_unpackhi_epi8(a, b));
                        sums[2 * k] = _mm512_sub_epi16(sums[2 * k], low);
                        sums[2 * k + 1] = _mm512_sub_epi16(sums[2 * k + 1], high);
                    }
                }
                for pair in add.as_chunks::<2>().0 {
                    let [a, b] = pair.map(|index| {
                        let column = columns.get(index as usize);
                        let column = column.map_or(NO_COLUMN.0.as_ptr(), |own| own.0.as_ptr());
                        prefetch_next::<H, BLOCK>(column, block);
                        column.add(block)
                    });
                    for k in 0..VECTORS / 2 {
                        let a = _mm512_loadu_si512(a.add(2 * k * WIDTH).cast());
                        let b = _mm512_loadu_si512(b.add(2 * k * WIDTH).cast());
                        let low = _mm512_maddubs_epi16(ones, _mm512_unpacklo_epi8(a, b));
                        let high = _mm512_maddubs_epi16(ones, _mm512_unpackhi_epi8(a, b));
                        sums[2 * k] = _mm512_add_epi16(sums[2 * k], low);
                        sums[2 * k + 1] = _mm512_add_epi16(sums[2 * k + 1], high);
                    }
                }
                for (k, &sum) in sums.iter().enumerate() {
                    _mm512_storeu_si512(out.as_mut_ptr().add(block + k * WIDTH).cast(), sum);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn dot<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
        let mut lanes = [[0i32; 16]; UNROLL];
        // SAFETY: as in `update`; VNNI's instruction is used only when the
        // build enables AVX512VNNI too. `super::dispatch` checked that
        // `values` and `weights` have the same length, a multiple of DOT_STEP
        // and so of UNROLL * WIDTH, and `super::dot_shifted` that `shifts`,
        // read only if SHIFTED, has it too, so each load takes WIDTH values
        // inside them; at most MOST_UNITS values keep the lanes' sums within 32
        // bits. Each final store writes 16 lanes of 32 bits into an array of
        // exactly that.
        unsafe {
            let zero = _mm512_setzero_si512();
            let top = _mm512_set1_epi16(QA as i16);
            let mut sums = [_mm512_setzero_si512(); UNROLL];
            for i in (0..values.len()).step_by(UNROLL * WIDTH) {
                for (k, sum) in sums.iter_mut().enumerate() {
                    let at = i + k * WIDTH;
                    let mut value = _mm512_loadu_si512(values.as_ptr().add(at).cast());
                    if SHIFTED {
                        let shift = _mm512_loadu_si512(shifts.as_ptr().add(at).cast());
                        value = _mm512_adds_epi16(value, shift);
                    }
                    let weight = _mm512_loadu_si512(weights.as_ptr().add(at).cast());
                    let activation = _mm512_min_epi16(_mm512_max_epi16(value, zero), top);
                    let product = _mm512_mullo_epi16(activation, weight);
                    #[cfg(target_feature = "avx512vnni")]
                    {
                        *sum = _mm512_dpwssd_epi32(*sum, product, activation);
                    }
                    #[cfg(not(target_feature = "avx512vnni"))]
                    {
                        *sum = _mm512_add_epi32(*sum, _mm512_madd_epi16(product, activation));
                    }
                }
            }
            for (lanes, sum) in lanes.iter_mut().zip(sums) {
                _mm512_storeu_si512(lanes.as_mut_ptr().cast(), sum);
            }
        }
        lanes
            .as_flattened()
            .iter()
            .map(|&lane| i64::from(lane))
            .sum()
    }
    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn pairwise<const SHIFTED: bool, const H: usize>(
        layer: &Layer<H>,
        shifts: &[i16; H],
        out: &mut [u8],
    ) {
        const { assert!(H.is_multiple_of(STEP) && STEP.is_multiple_of(4 * WIDTH)) };
        let half = H / 2;
        assert!(out.len() == half);
        // SAFETY: as in `update`. Each load takes WIDTH values from a multiple
        // of WIDTH below H, the length of the layer and of `shifts`, and each
        // store 64 bytes from a multiple of 64 below half of H.
        unsafe {
            let zero = _mm512_setzero_si512();
            let twice = _mm512_set1_epi16(2 * QA as i16);
            // The pack takes 128-bit lanes from each source in turn: these
            // put its 64-bit halves of lanes back in order.
            let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
            // Units, doubled, with their threat sums, at most 2·QA.
            let units = |at: usize| {
                let value = _mm512_loadu_si512(layer.0.as_ptr().add(at).cast());
                let mut value = _mm512_adds_epi16(value, value);
                if SHIFTED {
                    let shift = _mm512_loadu_si512(shifts.as_ptr().add(at).cast());
                    value = _mm512_adds_epi16(value, shift);
                }
                _mm512_min_epi16(value, twice)
            };
            for i in (0..half).step_by(2 * WIDTH) {
                // The rounding high half of 32a times b, (32ab + 2^14) >> 15,
                // is (ab + 512) >> 10; 32a is at most 16,320. Only a needs its
                // lower limit: where b is negative, so is the product, and
                // the pack makes 0 of it.
                let product = |at: usize| {
                    let first = _mm512_max_epi16(units(at), zero);
                    _mm512_mulhrs_epi16(_mm512_slli_epi16::<5>(first), units(half + at))
                };
                let bytes = _mm512_packus_epi16(product(i), product(i + WIDTH));
                let bytes = _mm512_permutexvar_epi64(order, bytes);
                _mm512_storeu_si512(out.as_mut_ptr().add(i).cast(), bytes);
            }
        }
    }

    /// See [`super::first_layer`], with `V` vectors of 16 neurons and `S`
    /// sets of sums taking the groups of inputs in turn, so that a
    /// multiply-add need not wait for the one before.
    #[target_feature(enable = "avx512f,avx512bw")]
    fn dense<const V: usize, const S: usize>(
        input: &[u8],
        weights: &[i8],
        bias: &[i32],
        sums: &mut [i32],
    ) {
        assert!(weights.len() == input.len() * 16 * V && input.len().is_multiple_of(4 * S));
        // SAFETY: as in `update`; VNNI's instruction is used only when the
        // build enables AVX512VNNI too. By the assertion,
        // group `g`'s vector `j` of 64 weights at 64·(V·g + j) lies inside
        // `weights`.
        unsafe {
            #[cfg(not(target_feature = "avx512vnni"))]
            let ones = _mm512_set1_epi16(1);
            let mut sets = [[_mm512_setzero_si512(); V]; S];
            let groups = input.as_chunks::<4>().0;
            for (c, chunk) in groups.as_chunks::<S>().0.iter().enumerate() {
                for (k, group) in chunk.iter().enumerate() {
                    let g = c * S + k;
                    let x = _mm512_set1_epi32(i32::from_le_bytes(*group));
                    for (j, sum) in sets[k].iter_mut().enumerate() {
                        let w = _mm512_loadu_si512(weights.as_ptr().add(64 * (V * g + j)).cast());
                        #[cfg(target_feature = "avx512vnni")]
                        {
                            *sum = _mm512_dpbusd_epi32(*sum, x, w);
                        }
                        #[cfg(not(target_feature = "avx512vnni"))]
                        {
                            let pairs = _mm512_maddubs_epi16(x, w);
                            *sum = _mm512_add_epi32(*sum, _mm512_madd_epi16(pairs, ones));
                        }
                    }
                }
            }
            finish(&sets, bias, sums);
        }
    }

    /// See [`super::second_layer`].
    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn second(input: &[u8], weights: &[i8], bias: &[i32; 32], sums: &mut [i32; 32]) {
        dense::<2, 2>(input, weights, bias, sums);
    }

    /// See [`super::first_layer`]. One chain of sums is enough, as only the
    /// addition waits for the one before.
    #[target_feature(enable = "avx512f,avx512bw")]
    pub fn sparse<const H: usize>(input: &[u8; H], weights: &FirstWeights, sums: &mut [i32; 16]) {
        assert!(weights.groups.len() == H / 4 && H <= MOST_UNITS);
        let groups = input.as_chunks::<4>().0;
        let (mut used, mut count) = ([0; _], 0);
        // SAFETY: as in `update`; VNNI's instruction is used only when the
        // build enables AVX512VNNI too. Each load of 64 input bytes is one of
        // `input`'s chunks, whose sixteen groups follow those of the chunks
        // before; so every number listed is below H / 4, the number of
        // groups and of their blocks of 64 weights.
        unsafe {
            for (i, chunk) in input.as_chunks::<64>().0.iter().enumerate() {
                let bits = _mm512_loadu_si512(chunk.as_ptr().cast());
                let [low, high] = _mm512_test_epi32_mask(bits, bits).to_le_bytes();
                count = take_eight(2 * i, low, &mut used, count);
                count = take_eight(2 * i + 1, high, &mut used, count);
            }
            let mut total = _mm512_loadu_si512(sums.as_ptr().cast());
            let mut add = |group: &[u8; 4], block: &Block| {
                let x = _mm512_set1_epi32(i32::from_le_bytes(*group));
                let w = _mm512_loadu_si512(block.0.as_ptr().cast());
                #[cfg(target_feature = "avx512vnni")]
                let products = _mm512_dpbusd_epi32(_mm512_setzero_si512(), x, w);
                #[cfg(not(target_feature = "avx512vnni"))]
                let products = _mm512_madd_epi16(_mm512_maddubs_epi16(x, w), _mm512_set1_epi16(1));
                total = _mm512_add_epi32(total, products);
            };
            for &g in used.get_unchecked(..count) {
                let g = usize::from(g);
                add(groups.get_unchecked(g), weights.groups.get_unchecked(g));
            }
            for rest in &weights.rests {
                add(&groups[rest.group], &rest.weights);
            }
            _mm512_storeu_si512(sums.as_mut_ptr().cast(), total);
        }
    }

    /// The sums of every set plus `bias`, into `sums`.
    #[inline(always)]
    fn finish<const V: usize, const S: usize>(
        sets: &[[__m512i; V]; S],
        bias: &[i32],
        sums: &mut [i32],
    ) {
        assert!(bias.len() == 16 * V && sums.len() == 16 * V);
        // SAFETY: as in `accumulate`. By the assertion, each 16 biases or sums
        // at 16·j lie inside `bias` or `sums`.
        unsafe {
            for j in 0..V {
                let mut total = _mm512_loadu_si512(bias.as_ptr().add(16 * j).cast());
                for set in sets {
                    total = _mm512_add_epi32(total, set[j]);
                }
                _mm512_storeu_si512(sums.as_mut_ptr().add(16 * j).cast(), total);
            }
        }
    }
}

/// AVX2: 16 values a vector, sums of 8 lanes. Its functions may be called
/// only on a CPU that has it, which [`best`] sees to.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
#[allow(unsafe_code)]
mod avx2 {
    use core::arch::x86_64::*;

    use super::{
        Block, FirstWeights, Layer, Layer8, MAX_TERM, MOST_UNITS, NO_COLUMN, QA, STEP, UNROLL,
        prefetch_next, take_eight,
    };

    const WIDTH: usize = 16;
    const _: () = assert!(STEP.is_multiple_of(UNROLL * WIDTH));
    const _: () = assert!(super::DOT_STEP.is_multiple_of(UNROLL * WIDTH));
    // Each of the 8 lanes of an accumulator gets two terms per vector it
    // takes.
    const _: () = assert!((MOST_UNITS / (UNROLL * WIDTH) * 2) as i64 * MAX_TERM <= i32::MAX as i64);

    #[target_feature(enable = "avx2")]
    pub fn update<const H: usize, const S: usize, const A: usize>(
        out: &mut Layer<H>,
        from: &Layer<H>,
        subtract: &[&Layer<H>; S],
        add: &[&Layer<H>; A],
    ) {
        const { assert!(H.is_multiple_of(STEP)) };
        // SAFETY: each load and store covers WIDTH values from offset `i`, a
        // multiple of WIDTH below H, so inside the layer's array; the
        // unaligned forms need no alignment, and `out` is a distinct mutable
        // borrow.
        unsafe {
            for i in (0..H).step_by(WIDTH) {
                let mut value = _mm256_loadu_si256(from.0.as_ptr().add(i).cast());
                for layer in subtract {
                    let column = _mm256_loadu_si256(layer.0.as_ptr().add(i).cast());
                    value = _mm256_sub_epi16(value, column);
                }
                for layer in add {
                    let column = _mm256_loadu_si256(layer.0.as_ptr().add(i).cast());
                    value = _mm256_add_epi16(value, column);
                }
                _mm256_storeu_si256(out.0.as_mut_ptr().add(i).cast(), value);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub fn accumulate<const H: usize>(
        out: &mut [i16; H],
        from: &[i16; H],
        columns: &[Layer8<H>],
        subtract: &[u32],
        add: &[u32],
    ) {
        /// The sums a pass holds in registers: 128 of them.
        const VECTORS: usize = 8;
        const BLOCK: usize = VECTORS * WIDTH;
        const { assert!(H.is_multiple_of(BLOCK)) };
        // SAFETY: as in `update`: every load and store of sums covers WIDTH
        // values from a multiple of WIDTH below H. `columns[..]`
        // checks each index, and each load of a column takes 2 * WIDTH int8
        // values from a multiple of that below H, its length.
        unsafe {
            // Each byte times one, and two neighbours, one of either column, added.
            let ones = _mm256_set1_epi8(1);
            for block in (0..H).step_by(BLOCK) {
                let mut sums = [_mm256_setzero_si256(); VECTORS];
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm256_loadu_si256(from.as_ptr().add(block + k * WIDTH).cast());
                }
                for pair in subtract.as_chunks::<2>().0 {
                    let [a, b] = pair.map(|index| {
                        let column = columns.get(index as usize);
                        let column = column.map_or(NO_COLUMN.0.as_ptr(), |own| own.0.as_ptr());
                        prefetch_next::<H, BLOCK>(column, block);
                        column.add(block)
                    });
                    for k in 0..VECTORS / 2 {
                        let a = _mm256_loadu_si256(a.add(2 * k * WIDTH).cast());
                        let b = _mm256_loadu_si256(b.add(2 * k * WIDTH).cast());
                        let low = _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a, b));
                        let high = _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a, b));
                        sums[2 * k] = _mm256_sub_epi16(sums[2 * k], low);
                        sums[2 * k + 1] = _mm256_sub_epi16(sums[2 * k + 1], high);
                    }
                }
                for pair in add.as_chunks::<2>().0 {
                    let [a, b] = pair.map(|index| {
                        let column = columns.get(index as usize);
                        let column = column.map_or(NO_COLUMN.0.as_ptr(), |own| own.0.as_ptr());
                        prefetch_next::<H, BLOCK>(column, block);
                        column.add(block)
                    });
                    for k in 0..VECTORS / 2 {
                        let a = _mm256_loadu_si256(a.add(2 * k * WIDTH).cast());
                        let b = _mm256_loadu_si256(b.add(2 * k * WIDTH).cast());
                        let low = _mm256_maddubs_epi16(ones, _mm256_unpacklo_epi8(a, b));
                        let high = _mm256_maddubs_epi16(ones, _mm256_unpackhi_epi8(a, b));
                        sums[2 * k] = _mm256_add_epi16(sums[2 * k], low);
                        sums[2 * k + 1] = _mm256_add_epi16(sums[2 * k + 1], high);
                    }
                }
                for (k, &sum) in sums.iter().enumerate() {
                    _mm256_storeu_si256(out.as_mut_ptr().add(block + k * WIDTH).cast(), sum);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub fn dot<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
        let mut lanes = [[0i32; 8]; UNROLL];
        // SAFETY: as in `update`; AVX-VNNI's instruction is used only when
        // the build enables `avxvnni` too. `super::dispatch` checked that
        // `values` and `weights` have the same length, a multiple of DOT_STEP
        // and so of UNROLL * WIDTH, and `super::dot_shifted` that `shifts`,
        // read only if SHIFTED, has it too, so each load takes WIDTH values
        // inside them; at most MOST_UNITS values keep the lanes' sums within 32
        // bits. Each final store writes 8 lanes of 32 bits into an array of
        // exactly that.
        unsafe {
            let zero = _mm256_setzero_si256();
            let top = _mm256_set1_epi16(QA as i16);
            let mut sums = [_mm256_setzero_si256(); UNROLL];
            for i in (0..values.len()).step_by(UNROLL * WIDTH) {
                for (k, sum) in sums.iter_mut().enumerate() {
                    let at = i + k * WIDTH;
                    let mut value = _mm256_loadu_si256(values.as_ptr().add(at).cast());
                    if SHIFTED {
                        let shift = _mm256_loadu_si256(shifts.as_ptr().add(at).cast());
                        value = _mm256_adds_epi16(value, shift);
                    }
                    let weight = _mm256_loadu_si256(weights.as_ptr().add(at).cast());
                    let activation = _mm256_min_epi16(_mm256_max_epi16(value, zero), top);
                    let product = _mm256_mullo_epi16(activation, weight);
                    #[cfg(target_feature = "avxvnni")]
                    {
                        *sum = _mm256_dpwssd_avx_epi32(*sum, product, activation);
                    }
                    #[cfg(not(target_feature = "avxvnni"))]
                    {
                        *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(product, activation));
                    }
                }
            }
            for (lanes, sum) in lanes.iter_mut().zip(sums) {
                _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
            }
        }
        lanes
            .as_flattened()
            .iter()
            .map(|&lane| i64::from(lane))
            .sum()
    }
    #[target_feature(enable = "avx2")]
    pub fn pairwise<const SHIFTED: bool, const H: usize>(
        layer: &Layer<H>,
        shifts: &[i16; H],
        out: &mut [u8],
    ) {
        const { assert!(H.is_multiple_of(STEP) && STEP.is_multiple_of(4 * WIDTH)) };
        let half = H / 2;
        assert!(out.len() == half);
        // SAFETY: as in `update`. Each load takes WIDTH values from a multiple
        // of WIDTH below H, the length of the layer and of `shifts`, and each
        // store 32 bytes from a multiple of 32 below half of H.
        unsafe {
            let zero = _mm256_setzero_si256();
            let twice = _mm256_set1_epi16(2 * QA as i16);
            // Units, doubled, with their threat sums, at most 2·QA.
            let units = |at: usize| {
                let value = _mm256_loadu_si256(layer.0.as_ptr().add(at).cast());
                let mut value = _mm256_adds_epi16(value, value);
                if SHIFTED {
                    let shift = _mm256_loadu_si256(shifts.as_ptr().add(at).cast());
                    value = _mm256_adds_epi16(value, shift);
                }
                _mm256_min_epi16(value, twice)
            };
            for i in (0..half).step_by(2 * WIDTH) {
                // The rounding high half of 32a times b, (32ab + 2^14) >> 15,
                // is (ab + 512) >> 10; 32a is at most 16,320. Only a needs its
                // lower limit: where b is negative, so is the product, and
                // the pack makes 0 of it.
                let product = |at: usize| {
                    let first = _mm256_max_epi16(units(at), zero);
                    _mm256_mulhrs_epi16(_mm256_slli_epi16::<5>(first), units(half + at))
                };
                // The pack takes 128-bit lanes from each source in turn: the
                // permutation puts its 64-bit quarters back in order.
                let bytes = _mm256_packus_epi16(product(i), product(i + WIDTH));
                let bytes = _mm256_permute4x64_epi64::<0b11_01_10_00>(bytes);
                _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), bytes);
            }
        }
    }

    /// See [`super::first_layer`], with `V` vectors of 8 neurons and `S`
    /// sets of sums taking the groups of inputs in turn, so that a
    /// multiply-add need not wait for the one before. Without AVX-VNNI, the
    /// byte multiply-add's 16-bit pair sums cannot saturate: the inputs are
    /// at most 127, so a pair is at most 2·127·128 = 32,512 in size.
    #[target_feature(enable = "avx2")]
    fn dense<const V: usize, const S: usize>(
        input: &[u8],
        weights: &[i8],
        bias: &[i32],
        sums: &mut [i32],
    ) {
        assert!(weights.len() == input.len() * 8 * V && input.len().is_multiple_of(4 * S));
        // SAFETY: as in `update`; AVX-VNNI's instruction is used only when
        // the build enables `avxvnni` too. By the assertion,
        // group `g`'s vector `j` of 32 weights at 32·(V·g + j) lies inside
        // `weights`.
        unsafe {
            #[cfg(not(target_feature = "avxvnni"))]
            let ones = _mm256_set1_epi16(1);
            let mut sets = [[_mm256_setzero_si256(); V]; S];
            let groups = input.as_chunks::<4>().0;
            for (c, chunk) in groups.as_chunks::<S>().0.iter().enumerate() {
                for (k, group) in chunk.iter().enumerate() {
                    let g = c * S + k;
                    let x = _mm256_set1_epi32(i32::from_le_bytes(*group));
                    for (j, sum) in sets[k].iter_mut().enumerate() {
                        let w = _mm256_loadu_si256(weights.as_ptr().add(32 * (V * g + j)).cast());
                        #[cfg(target_feature = "avxvnni")]
                        {
                            *sum = _mm256_dpbusd_avx_epi32(*sum, x, w);
                        }
                        #[cfg(not(target_feature = "avxvnni"))]
                        {
                            let pairs = _mm256_maddubs_epi16(x, w);
                            *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, ones));
                        }
                    }
                }
            }
            finish(&sets, bias, sums);
        }
    }

    /// See [`super::second_layer`].
    #[target_feature(enable = "avx2")]
    pub fn second(input: &[u8], weights: &[i8], bias: &[i32; 32], sums: &mut [i32; 32]) {
        dense::<4, 1>(input, weights, bias, sums);
    }

    /// See [`super::first_layer`]. One chain of sums a vector is enough, as
    /// only the addition waits for the one before.
    #[target_feature(enable = "avx2")]
    pub fn sparse<const H: usize>(input: &[u8; H], weights: &FirstWeights, sums: &mut [i32; 16]) {
        assert!(weights.groups.len() == H / 4 && H <= MOST_UNITS);
        let groups = input.as_chunks::<4>().0;
        let (mut used, mut count) = ([0; _], 0);
        // SAFETY: as in `update`; AVX-VNNI's instruction is used only when
        // the build enables `avxvnni` too. Each load of 32 input bytes is one
        // of `input`'s chunks, whose eight groups follow those of the chunks
        // before; so every number listed is below H / 4, the number of
        // groups and of their blocks, whose vectors of weights, at 32·j, lie
        // inside them. The 8 sums at 8·j lie inside `sums`.
        unsafe {
            for (i, chunk) in input.as_chunks::<32>().0.iter().enumerate() {
                let bits = _mm256_loadu_si256(chunk.as_ptr().cast());
                let zero = _mm256_cmpeq_epi32(bits, _mm256_setzero_si256());
                let marks = !_mm256_movemask_ps(_mm256_castsi256_ps(zero)) as u8;
                count = take_eight(i, marks, &mut used, count);
            }
            let start = |j: usize| _mm256_loadu_si256(sums.as_ptr().add(8 * j).cast());
            let mut totals = [start(0), start(1)];
            let mut add = |group: &[u8; 4], block: &Block| {
                let x = _mm256_set1_epi32(i32::from_le_bytes(*group));
                for (j, total) in totals.iter_mut().enumerate() {
                    let w = _mm256_loadu_si256(block.0.as_ptr().add(32 * j).cast());
                    #[cfg(target_feature = "avxvnni")]
                    let products = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, w);
                    #[cfg(not(target_feature = "avxvnni"))]
                    let products = {
                        let pairs = _mm256_maddubs_epi16(x, w);
                        _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
                    };
                    *total = _mm256_add_epi32(*total, products);
                }
            };
            for &g in used.get_unchecked(..count) {
                let g = usize::from(g);
                add(groups.get_unchecked(g), weights.groups.get_unchecked(g));
            }
            for rest in &weights.rests {
                add(&groups[rest.group], &rest.weights);
            }
            for (j, total) in totals.into_iter().enumerate() {
                _mm256_storeu_si256(sums.as_mut_ptr().add(8 * j).cast(), total);
            }
        }
    }

    /// The sums of every set plus `bias`, into `sums`.
    #[inline(always)]
    fn finish<const V: usize, const S: usize>(
        sets: &[[__m256i; V]; S],
        bias: &[i32],
        sums: &mut [i32],
    ) {
        assert!(bias.len() == 8 * V && sums.len() == 8 * V);
        // SAFETY: as in `accumulate`. By the assertion, each 8 biases or sums
        // at 8·j lie inside `bias` or `sums`.
        unsafe {
            for j in 0..V {
                let mut total = _mm256_loadu_si256(bias.as_ptr().add(8 * j).cast());
                for set in sets {
                    total = _mm256_add_epi32(total, set[j]);
                }
                _mm256_storeu_si256(sums.as_mut_ptr().add(8 * j).cast(), total);
            }
        }
    }
}

/// SSE4.1, with SSSE3's multiplications: 8 values a vector, sums of 4 lanes,
/// for x86-64 CPUs without AVX2. Its functions may be called only on a CPU
/// that has both, which [`best`] sees to.
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[allow(unsafe_code)]
mod sse41 {
    use core::arch::x86_64::*;

    use super::{
        Block, FirstWeights, Layer, Layer8, MOST_UNITS, QA, STEP, prefetch_next, take_eight,
    };

    const WIDTH: usize = 8;
    const _: () = assert!(STEP.is_multiple_of(WIDTH));

    /// Only a network without stacks needs it: left to the compiler.
    #[target_feature(enable = "sse4.1,ssse3")]
    pub fn dot<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
        super::portable::dot::<SHIFTED>(values, shifts, weights)
    }

    #[target_feature(enable = "sse4.1,ssse3")]
    pub fn update<const H: usize, const S: usize, const A: usize>(
        out: &mut Layer<H>,
        from: &Layer<H>,
        subtract: &[&Layer<H>; S],
        add: &[&Layer<H>; A],
    ) {
        const { assert!(H.is_multiple_of(STEP)) };
        // SAFETY: each load and store covers WIDTH values from offset `i`, a
        // multiple of WIDTH below H, so inside the layer's array; the
        // unaligned forms need no alignment, and `out` is a distinct mutable
        // borrow.
        unsafe {
            for i in (0..H).step_by(WIDTH) {
                let mut value = _mm_loadu_si128(from.0.as_ptr().add(i).cast());
                for layer in subtract {
                    value = _mm_sub_epi16(value, _mm_loadu_si128(layer.0.as_ptr().add(i).cast()));
                }
                for layer in add {
                    value = _mm_add_epi16(value, _mm_loadu_si128(layer.0.as_ptr().add(i).cast()));
                }
                _mm_storeu_si128(out.0.as_mut_ptr().add(i).cast(), value);
            }
        }
    }

    #[target_feature(enable = "sse4.1,ssse3")]
    pub fn accumulate<const H: usize>(
        out: &mut [i16; H],
        from: &[i16; H],
        columns: &[Layer8<H>],
        subtract: &[u32],
        add: &[u32],
    ) {
        /// The sums a pass holds in registers: 64 of them.
        const VECTORS: usize = 8;
        const BLOCK: usize = VECTORS * WIDTH;
        const { assert!(H.is_multiple_of(BLOCK)) };
        // SAFETY: as in `update`: every load and store of sums covers WIDTH
        // values from a multiple of WIDTH below H. `columns[..]`
        // checks each index, and each load of a column takes WIDTH int8
        // values from a multiple of WIDTH below H, its length.
        unsafe {
            for block in (0..H).step_by(BLOCK) {
                let mut sums = [_mm_setzero_si128(); VECTORS];
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm_loadu_si128(from.as_ptr().add(block + k * WIDTH).cast());
                }
                for &index in subtract {
                    let column = columns[index as usize].0.as_ptr();
                    prefetch_next::<H, BLOCK>(column, block);
                    let column = column.add(block);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        let weights = _mm_loadl_epi64(column.add(k * WIDTH).cast());
                        *sum = _mm_sub_epi16(*sum, _mm_cvtepi8_epi16(weights));
                    }
                }
                for &index in add {
                    let column = columns[index as usize].0.as_ptr();
                    prefetch_next::<H, BLOCK>(column, block);
                    let column = column.add(block);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        let weights = _mm_loadl_epi64(column.add(k * WIDTH).cast());
                        *sum = _mm_add_epi16(*sum, _mm_cvtepi8_epi16(weights));
                    }
                }
                for (k, &sum) in sums.iter().enumerate() {
                    _mm_storeu_si128(out.as_mut_ptr().add(block + k * WIDTH).cast(), sum);
                }
            }
        }
    }

    #[target_feature(enable = "sse4.1,ssse3")]
    pub fn pairwise<const SHIFTED: bool, const H: usize>(
        layer: &Layer<H>,
        shifts: &[i16; H],
        out: &mut [u8],
    ) {
        const { assert!(H.is_multiple_of(STEP) && STEP.is_multiple_of(4 * WIDTH)) };
        let half = H / 2;
        assert!(out.len() == half);
        // SAFETY: as in `update`. Each load takes WIDTH values from a multiple
        // of WIDTH below H, the length of the layer and of `shifts`, and each
        // store 16 bytes from a multiple of 16 below half of H.
        unsafe {
            let zero = _mm_setzero_si128();
            let twice = _mm_set1_epi16(2 * QA as i16);
            // Units, doubled, with their threat sums, at most 2·QA.
            let units = |at: usize| {
                let value = _mm_loadu_si128(layer.0.as_ptr().add(at).cast());
                let mut value = _mm_adds_epi16(value, value);
                if SHIFTED {
                    let shift = _mm_loadu_si128(shifts.as_ptr().add(at).cast());
                    value = _mm_adds_epi16(value, shift);
                }
                _mm_min_epi16(value, twice)
            };
            for i in (0..half).step_by(2 * WIDTH) {
                // The rounding high half of 32a times b, (32ab + 2^14) >> 15,
                // is (ab + 512) >> 10; 32a is at most 16,320. Only a needs its
                // lower limit: where b is negative, so is the product, and
                // the pack makes 0 of it.
                let product = |at: usize| {
                    let first = _mm_max_epi16(units(at), zero);
                    _mm_mulhrs_epi16(_mm_slli_epi16::<5>(first), units(half + at))
                };
                let bytes = _mm_packus_epi16(product(i), product(i + WIDTH));
                _mm_storeu_si128(out.as_mut_ptr().add(i).cast(), bytes);
            }
        }
    }

    /// `sum` plus the products of four inputs, repeated in `x`, with the weights
    /// of four neurons. The 16-bit pair sums cannot saturate: the inputs are at
    /// most 127, so a pair is at most 2·127·128 = 32,512 in size, or the
    /// weights are such that they cannot (see [`FirstWeights::new`]).
    #[inline]
    #[target_feature(enable = "sse4.1,ssse3")]
    fn add_products(sum: __m128i, w: __m128i, x: __m128i) -> __m128i {
        let pairs = _mm_maddubs_epi16(x, w);
        _mm_add_epi32(sum, _mm_madd_epi16(pairs, _mm_set1_epi16(1)))
    }

    /// See [`super::second_layer`].
    #[target_feature(enable = "sse4.1,ssse3")]
    pub fn second(input: &[u8], weights: &[i8], bias: &[i32; 32], sums: &mut [i32; 32]) {
        const VECTORS: usize = 8;
        assert!(weights.len() == input.len() * 4 * VECTORS && input.len().is_multiple_of(4));
        // SAFETY: as in `update`. By the assertion, group `g`'s vector `j` of
        // 16 weights at 16·(VECTORS·g + j) lies inside `weights`; each 4 biases
        // or sums at 4·j lie inside `bias` or `sums`.
        unsafe {
            let mut totals = [_mm_setzero_si128(); VECTORS];
            for (j, total) in totals.iter_mut().enumerate() {
                *total = _mm_loadu_si128(bias.as_ptr().add(4 * j).cast());
            }
            for (g, group) in input.as_chunks::<4>().0.iter().enumerate() {
                let x = _mm_set1_epi32(i32::from_le_bytes(*group));
                for (j, total) in totals.iter_mut().enumerate() {
                    let w = _mm_loadu_si128(weights.as_ptr().add(16 * (VECTORS * g + j)).cast());
                    *total = add_products(*total, w, x);
                }
            }
            for (j, total) in totals.iter().enumerate() {
                _mm_storeu_si128(sums.as_mut_ptr().add(4 * j).cast(), *total);
            }
        }
    }

    /// See [`super::first_layer`].
    #[target_feature(enable = "sse4.1,ssse3")]
    pub fn sparse<const H: usize>(input: &[u8; H], weights: &FirstWeights, sums: &mut [i32; 16]) {
        assert!(weights.groups.len() == H / 4 && H <= MOST_UNITS);
        let groups = input.as_chunks::<4>().0;
        let (mut used, mut count) = ([0; _], 0);
        // SAFETY: as in `update`. The two loads of 16 input bytes lie in one
        // of `input`'s chunks, whose eight groups follow those of the chunks
        // before; so every number listed is below H / 4, the number of
        // groups and of their blocks, whose vectors of weights, at 16·j, lie
        // inside them. The 4 sums at 4·j lie inside `sums`.
        unsafe {
            for (i, chunk) in input.as_chunks::<32>().0.iter().enumerate() {
                let zero = |at: usize| {
                    let bits = _mm_loadu_si128(chunk.as_ptr().add(at).cast());
                    _mm_cmpeq_epi32(bits, _mm_setzero_si128())
                };
                let zero = _mm_packs_epi32(zero(0), zero(16));
                let marks = !_mm_movemask_epi8(_mm_packs_epi16(zero, zero)) as u8;
                count = take_eight(i, marks, &mut used, count);
            }
            let start = |j: usize| _mm_loadu_si128(sums.as_ptr().add(4 * j).cast());
            let mut totals = [start(0), start(1), start(2), start(3)];
            let mut add = |group: &[u8; 4], block: &Block| {
                let x = _mm_set1_epi32(i32::from_le_bytes(*group));
                for (j, total) in totals.iter_mut().enumerate() {
                    let w = _mm_loadu_si128(block.0.as_ptr().add(16 * j).cast());
                    *total = add_products(*total, w, x);
                }
            };
            for &g in used.get_unchecked(..count) {
                let g = usize::from(g);
                add(groups.get_unchecked(g), weights.groups.get_unchecked(g));
            }
            for rest in &weights.rests {
                add(&groups[rest.group], &rest.weights);
            }
            for (j, total) in totals.into_iter().enumerate() {
                _mm_storeu_si128(sums.as_mut_ptr().add(4 * j).cast(), total);
            }
        }
    }
}

/// NEON: 8 values a vector, sums of two vectors of 4 lanes each.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)]
mod neon {
    use core::arch::aarch64::*;

    use super::{
        Block, FirstWeights, Layer, Layer8, MAX_TERM, MOST_UNITS, Numbers, QA, STEP, UNROLL,
        prefetch_next, take_eight,
    };

    const WIDTH: usize = 8;
    const _: () = assert!(STEP.is_multiple_of(UNROLL * WIDTH));
    const _: () = assert!(super::DOT_STEP.is_multiple_of(UNROLL * WIDTH));
    // Each of the 8 lanes of an accumulator's pair of vectors gets one term
    // per vector it takes.
    const _: () = assert!((MOST_UNITS / (UNROLL * WIDTH)) as i64 * MAX_TERM <= i32::MAX as i64);

    pub fn update<const H: usize, const S: usize, const A: usize>(
        out: &mut Layer<H>,
        from: &Layer<H>,
        subtract: &[&Layer<H>; S],
        add: &[&Layer<H>; A],
    ) {
        const { assert!(H.is_multiple_of(STEP)) };
        // SAFETY: the intrinsics need NEON, which every 64-bit Arm target
        // has and this module is compiled only with. Each load and store
        // covers WIDTH values from offset `i`, a multiple of WIDTH below
        // H, so inside the layer's array; these forms need only the
        // alignment of an `i16`, and `out` is a distinct mutable borrow.
        unsafe {
            for i in (0..H).step_by(WIDTH) {
                let mut value = vld1q_s16(from.0.as_ptr().add(i));
                for layer in subtract {
                    value = vsubq_s16(value, vld1q_s16(layer.0.as_ptr().add(i)));
                }
                for layer in add {
                    value = vaddq_s16(value, vld1q_s16(layer.0.as_ptr().add(i)));
                }
                vst1q_s16(out.0.as_mut_ptr().add(i), value);
            }
        }
    }

    pub fn accumulate<const H: usize>(
        out: &mut [i16; H],
        from: &[i16; H],
        columns: &[Layer8<H>],
        subtract: &[u32],
        add: &[u32],
    ) {
        /// The sums a pass holds in registers: 128 of them.
        const VECTORS: usize = 16;
        const BLOCK: usize = VECTORS * WIDTH;
        const { assert!(H.is_multiple_of(BLOCK)) };
        // SAFETY: as in `update`: every load and store of sums covers WIDTH
        // values from a multiple of WIDTH below H. `columns[..]`
        // checks each index, and each load of a column takes 2 * WIDTH int8
        // values from a multiple of that below H, its length.
        unsafe {
            for block in (0..H).step_by(BLOCK) {
                let mut sums = [vdupq_n_s16(0); VECTORS];
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = vld1q_s16(from.as_ptr().add(block + k * WIDTH));
                }
                for &index in subtract {
                    let column = columns[index as usize].0.as_ptr();
                    prefetch_next::<H, BLOCK>(column, block);
                    let column = column.add(block);
                    for k in 0..VECTORS / 2 {
                        let weights = vld1q_s8(column.add(2 * k * WIDTH));
                        sums[2 * k] = vsubw_s8(sums[2 * k], vget_low_s8(weights));
                        sums[2 * k + 1] = vsubw_high_s8(sums[2 * k + 1], weights);
                    }
                }
                for &index in add {
                    let column = columns[index as usize].0.as_ptr();
                    prefetch_next::<H, BLOCK>(column, block);
                    let column = column.add(block);
                    for k in 0..VECTORS / 2 {
                        let weights = vld1q_s8(column.add(2 * k * WIDTH));
                        sums[2 * k] = vaddw_s8(sums[2 * k], vget_low_s8(weights));
                        sums[2 * k + 1] = vaddw_high_s8(sums[2 * k + 1], weights);
                    }
                }
                for (k, &sum) in sums.iter().enumerate() {
                    vst1q_s16(out.as_mut_ptr().add(block + k * WIDTH), sum);
                }
            }
        }
    }

    pub fn dot<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
        // SAFETY: as in `update`. `super::dispatch` checked that `values` and
        // `weights` have the same length, a multiple of DOT_STEP and so of
        // UNROLL * WIDTH, and `super::dot_shifted` that `shifts`, read only if
        // SHIFTED, has it too, so each load takes WIDTH values inside them; at
        // most MOST_UNITS values keep the lanes' sums within 32 bits.
        unsafe {
            let zero = vdupq_n_s16(0);
            let top = vdupq_n_s16(QA as i16);
            let mut low = [vdupq_n_s32(0); UNROLL];
            let mut high = [vdupq_n_s32(0); UNROLL];
            for i in (0..values.len()).step_by(UNROLL * WIDTH) {
                for k in 0..UNROLL {
                    let at = i + k * WIDTH;
                    let mut value = vld1q_s16(values.as_ptr().add(at));
                    if SHIFTED {
                        value = vqaddq_s16(value, vld1q_s16(shifts.as_ptr().add(at)));
                    }
                    let weight = vld1q_s16(weights.as_ptr().add(at));
                    let activation = vminq_s16(vmaxq_s16(value, zero), top);
                    let product = vmulq_s16(activation, weight);
                    low[k] = vmlal_s16(low[k], vget_low_s16(product), vget_low_s16(activation));
                    high[k] = vmlal_high_s16(high[k], product, activation);
                }
            }
            low.iter().chain(&high).map(|&sum| vaddlvq_s32(sum)).sum()
        }
    }
    pub fn pairwise<const SHIFTED: bool, const H: usize>(
        layer: &Layer<H>,
        shifts: &[i16; H],
        out: &mut [u8],
    ) {
        const { assert!(H.is_multiple_of(STEP) && STEP.is_multiple_of(4 * WIDTH)) };
        let half = H / 2;
        assert!(out.len() == half);
        // SAFETY: as in `update`. Each load takes WIDTH values from a multiple
        // of WIDTH below H, the length of the layer and of `shifts`, and each
        // store 16 bytes from a multiple of 16 below half of H.
        unsafe {
            let zero = vdupq_n_s16(0);
            let twice = vdupq_n_s16(2 * QA as i16);
            // Units, doubled, with their threat sums, at most 2·QA.
            let units = |at: usize| {
                let value = vld1q_s16(layer.0.as_ptr().add(at));
                let mut value = vqaddq_s16(value, value);
                if SHIFTED {
                    value = vqaddq_s16(value, vld1q_s16(shifts.as_ptr().add(at)));
                }
                vminq_s16(value, twice)
            };
            for i in (0..half).step_by(2 * WIDTH) {
                // The rounding high half of 64a times b, (64ab + 2^15) >> 16,
                // is (ab + 512) >> 10; the instruction doubles 32a, at most
                // 16,320, by itself. The result, at most 254, fits a byte. Only
                // a needs its lower limit: where b is negative, so is the
                // product, and the narrowing makes 0 of it.
                let product = |at: usize| {
                    let first = vmaxq_s16(units(at), zero);
                    vqmovun_s16(vqrdmulhq_s16(vshlq_n_s16::<5>(first), units(half + at)))
                };
                vst1q_u8(
                    out.as_mut_ptr().add(i),
                    vcombine_u8(product(i), product(i + WIDTH)),
                );
            }
        }
    }

    /// `sum` plus the products of four inputs, repeated in `x`, with the weights
    /// of four neurons: by the dot product of bytes if `DOT`, else as 16-bit
    /// products that are added in pairs and then in pairs of pairs. No pair can
    /// overflow: the inputs are at most 127, so it is at most 2·127·128 = 32,512
    /// in size.
    ///
    /// # Safety
    ///
    /// The CPU must have the dot product if `DOT`.
    #[inline(always)]
    unsafe fn add_products<const DOT: bool>(
        sum: int32x4_t,
        w: int8x16_t,
        x: int8x16_t,
    ) -> int32x4_t {
        // SAFETY: NEON is part of the target, and the rest is the caller's part.
        unsafe {
            if DOT {
                vdotq_s32(sum, w, x)
            } else {
                let low = vmull_s8(vget_low_s8(w), vget_low_s8(x));
                let high = vmull_high_s8(w, x);
                vpadalq_s16(sum, vpaddq_s16(low, high))
            }
        }
    }

    /// See [`super::second_layer`].
    pub fn second(input: &[u8], weights: &[i8], bias: &[i32; 32], sums: &mut [i32; 32]) {
        if super::has_dot_product() {
            // SAFETY: the CPU has the dot product.
            unsafe { second_with_dot(input, weights, bias, sums) }
        } else {
            // SAFETY: without `DOT` nothing is asked of the CPU.
            unsafe { dense::<8, 1, false>(input, weights, bias, sums) }
        }
    }

    #[target_feature(enable = "dotprod")]
    fn second_with_dot(input: &[u8], weights: &[i8], bias: &[i32; 32], sums: &mut [i32; 32]) {
        // SAFETY: this function's caller sees to the dot product.
        unsafe { dense::<8, 1, true>(input, weights, bias, sums) }
    }

    /// See [`super::first_layer`].
    pub fn sparse<const H: usize>(input: &[u8; H], weights: &FirstWeights, sums: &mut [i32; 16]) {
        if super::has_dot_product() {
            // SAFETY: the CPU has the dot product.
            unsafe { sparse_with_dot(input, weights, sums) }
        } else {
            // SAFETY: without `DOT` nothing is asked of the CPU.
            unsafe { sparse_by::<false, H>(input, weights, sums) }
        }
    }

    #[target_feature(enable = "dotprod")]
    fn sparse_with_dot<const H: usize>(
        input: &[u8; H],
        weights: &FirstWeights,
        sums: &mut [i32; 16],
    ) {
        // SAFETY: this function's caller sees to the dot product.
        unsafe { sparse_by::<true, H>(input, weights, sums) }
    }

    /// See [`super::first_layer`], with `V` vectors of 4 neurons and `S`
    /// sets of sums taking the groups of inputs in turn, so that a
    /// multiply-add need not wait for the one before. The inputs, at most
    /// 127, read the same as signed bytes, for the signed dot product.
    ///
    /// # Safety
    ///
    /// The CPU must have the dot product if `DOT`.
    #[inline(always)]
    unsafe fn dense<const V: usize, const S: usize, const DOT: bool>(
        input: &[u8],
        weights: &[i8],
        bias: &[i32],
        sums: &mut [i32],
    ) {
        assert!(weights.len() == input.len() * 4 * V && input.len().is_multiple_of(4 * S));
        // SAFETY: as in `update`; the caller sees to the dot product. By the
        // assertion, group `g`'s vector `j` of 16 weights at 16·(V·g + j) lies inside
        // `weights`.
        unsafe {
            let mut sets = [[vdupq_n_s32(0); V]; S];
            let groups = input.as_chunks::<4>().0;
            for (c, chunk) in groups.as_chunks::<S>().0.iter().enumerate() {
                for (k, group) in chunk.iter().enumerate() {
                    let g = c * S + k;
                    let x = vreinterpretq_s8_u32(vdupq_n_u32(u32::from_le_bytes(*group)));
                    for (j, sum) in sets[k].iter_mut().enumerate() {
                        let w = vld1q_s8(weights.as_ptr().add(16 * (V * g + j)));
                        *sum = add_products::<DOT>(*sum, w, x);
                    }
                }
            }
            finish(&sets, bias, sums);
        }
    }

    /// Adds to the `totals` of 16 neurons the products of four inputs, repeated
    /// in `x` and at most 127, with the weights of a [`Block`].
    ///
    /// # Safety
    ///
    /// The CPU must have the dot product if `DOT`.
    #[inline(always)]
    unsafe fn add_block<const DOT: bool>(
        totals: &mut [int32x4_t; 4],
        block: &Block,
        x: uint8x16_t,
    ) {
        for (total, weights) in totals.iter_mut().zip(block.0.as_chunks::<16>().0) {
            // SAFETY: the load is of 16 weights, and the rest is the caller's
            // part.
            unsafe {
                let w = vld1q_s8(weights.as_ptr());
                *total = add_products::<DOT>(*total, w, vreinterpretq_s8_u8(x));
            }
        }
    }

    /// See [`super::first_layer`]. The multiplications take signed bytes, so
    /// what an input has above 127, as few have, is multiplied by itself.
    ///
    /// # Safety
    ///
    /// The CPU must have the dot product if `DOT`.
    #[inline(always)]
    unsafe fn sparse_by<const DOT: bool, const H: usize>(
        input: &[u8; H],
        weights: &FirstWeights,
        sums: &mut [i32; 16],
    ) {
        assert!(weights.groups.len() == H / 4 && H <= MOST_UNITS);
        debug_assert!(weights.rests.is_empty());
        let groups = input.as_chunks::<4>().0;
        let (mut used, mut count): (Numbers, usize) = ([0; _], 0);
        let (mut large, mut many): (Numbers, usize) = ([0; _], 0);
        // SAFETY: as in `update`; the caller sees to the dot product. The two
        // loads of 16 input bytes lie in one of `input`'s chunks, whose eight
        // groups follow those of the chunks before; so every number listed is
        // below H / 4, the number of groups and of their blocks. `large`
        // never holds more numbers than there are groups.
        unsafe {
            let bit = vld1q_u16([1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
            for (i, chunk) in input.as_chunks::<32>().0.iter().enumerate() {
                let any = |at: usize| {
                    let bits = vreinterpretq_u32_u8(vld1q_u8(chunk.as_ptr().add(at)));
                    vreinterpretq_u16_u32(vtstq_u32(bits, bits))
                };
                let any = vuzp1q_u16(any(0), any(16));
                let marks = vaddvq_u16(vandq_u16(any, bit)) as u8;
                count = take_eight(i, marks, &mut used, count);
            }
            let most = vdupq_n_u8(127);
            // Two chains of sums take the groups in turn, so that a
            // multiply-add need not wait for the one before.
            let mut sets = [[vdupq_n_s32(0); 4]; 2];
            let mut take = |number: u8| {
                let g = usize::from(number);
                let group = u32::from_le_bytes(*groups.get_unchecked(g));
                *large.get_unchecked_mut(many) = number;
                many += usize::from(group & 0x8080_8080 != 0);
                let x = vminq_u8(vreinterpretq_u8_u32(vdupq_n_u32(group)), most);
                (weights.groups.get_unchecked(g), x)
            };
            let (pairs, last) = used.get_unchecked(..count).as_chunks::<2>();
            for pair in pairs {
                for (totals, &number) in sets.iter_mut().zip(pair) {
                    let (block, x) = take(number);
                    add_block::<DOT>(totals, block, x);
                }
            }
            for &number in last {
                let (block, x) = take(number);
                add_block::<DOT>(&mut sets[0], block, x);
            }
            for &number in large.get_unchecked(..many) {
                let g = usize::from(number);
                let group = u32::from_le_bytes(*groups.get_unchecked(g));
                let x = vqsubq_u8(vreinterpretq_u8_u32(vdupq_n_u32(group)), most);
                add_block::<DOT>(&mut sets[0], weights.groups.get_unchecked(g), x);
            }
            let bias = *sums;
            finish(&sets, &bias, sums);
        }
    }

    /// The sums of every set plus `bias`, into `sums`.
    #[inline(always)]
    fn finish<const V: usize, const S: usize>(
        sets: &[[int32x4_t; V]; S],
        bias: &[i32],
        sums: &mut [i32],
    ) {
        assert!(bias.len() == 4 * V && sums.len() == 4 * V);
        // SAFETY: as in `accumulate`. By the assertion, each 4 biases or sums
        // at 4·j lie inside `bias` or `sums`.
        unsafe {
            for j in 0..V {
                let mut total = vld1q_s32(bias.as_ptr().add(4 * j));
                for set in sets {
                    total = vaddq_s32(total, set[j]);
                }
                vst1q_s32(sums.as_mut_ptr().add(4 * j), total);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::Ordering;

    use ferrook_core::rng::SplitMix64;

    use super::*;
    use crate::nnue::HIDDEN;
    use crate::order;

    thread_local! {
        /// Set while a test takes the CPU for an older one: without AVX2, or
        /// without Arm's dot product. A build for newer CPUs only stays with
        /// its version.
        pub(super) static OLDER: Cell<bool> = const { Cell::new(false) };
    }

    #[test]
    fn a_table_of_scores_starts_at_a_cache_line() {
        let mut table = Scores::new(96, -7);
        assert_eq!(table.len(), 96);
        assert_eq!(table.as_ptr().addr() % 64, 0);
        *table[95].get_mut() = 5;
        table[31].store(6, Ordering::Relaxed);
        let read: Vec<i16> = table.iter().map(|x| x.load(Ordering::Relaxed)).collect();
        let expected = |at| {
            [(31, 6), (95, 5)]
                .iter()
                .find(|x| x.0 == at)
                .map_or(-7, |x| x.1)
        };
        assert!(read.iter().copied().eq((0..96).map(expected)));
    }

    /// `count` rounds of a test, or a fiftieth of them under Miri.
    fn rounds(count: usize) -> usize {
        if cfg!(miri) { count / 50 } else { count }
    }

    /// Runs `check` with each version that the build may choose on this CPU.
    fn with_each_version(check: fn()) {
        check();
        OLDER.set(true);
        check();
        OLDER.set(false);
    }

    /// A layer of values from `values`.
    fn layer<const H: usize>(
        rng: &mut SplitMix64,
        values: impl Fn(&mut SplitMix64) -> i16,
    ) -> Layer<H> {
        let mut layer = Layer([0; H]);
        for slot in &mut layer.0 {
            *slot = values(rng);
        }
        layer
    }

    /// Any 16-bit value.
    fn any(rng: &mut SplitMix64) -> i16 {
        rng.next_u64() as i16
    }

    /// A value around the activation's range, to clamp at both ends.
    fn near_activation(rng: &mut SplitMix64) -> i16 {
        rng.below(2 * QA as u64 + 64) as i16 - QA as i16 / 2 - 32
    }

    /// An output weight the loader allows.
    fn output_weight(rng: &mut SplitMix64) -> i16 {
        rng.below(2 * MAX_OUTPUT_WEIGHT as u64 + 1) as i16 - MAX_OUTPUT_WEIGHT as i16
    }

    #[test]
    fn updates_match_the_portable_version() {
        with_each_version(check_updates_match_the_portable_version::<HIDDEN>);
        with_each_version(check_updates_match_the_portable_version::<MOST_UNITS>);
    }

    fn check_updates_match_the_portable_version<const H: usize>() {
        let mut rng = SplitMix64::new(1);
        for _ in 0..rounds(200) {
            let from = layer(&mut rng, any);
            let columns: Vec<Layer<H>> = (0..4).map(|_| layer(&mut rng, any)).collect();
            for subtracted in 0..=2 {
                for added in 0..=2 {
                    let subtract: Vec<&Layer<H>> = columns[..subtracted].iter().collect();
                    let add: Vec<&Layer<H>> = columns[2..2 + added].iter().collect();
                    let mut expected = Layer([0; H]);
                    portable::update(&mut expected, &from, &subtract, &add);
                    let mut actual = Layer([0; H]);
                    update(&mut actual, &from, &subtract, &add);
                    assert_eq!(actual, expected, "{subtracted} subtracted, {added} added");
                }
            }
        }
    }

    #[test]
    fn threat_sums_match_a_plain_sum() {
        with_each_version(check_threat_sums_match_a_plain_sum::<HIDDEN>);
        with_each_version(check_threat_sums_match_a_plain_sum::<MOST_UNITS>);
    }

    fn check_threat_sums_match_a_plain_sum<const H: usize>() {
        let mut rng = SplitMix64::new(5);
        let columns: Vec<Layer8<H>> = (0..40)
            .map(|_| Layer8(std::array::from_fn(|_| rng.next_u64() as i8)))
            .collect();
        let stored: Vec<Layer8<H>> = columns
            .iter()
            .map(|column| {
                let mut stored = Layer8([0; H]);
                for (unit, &weight) in column.0.iter().enumerate() {
                    stored.0[8 * order::place_of(unit / 8, lanes()) + unit % 8] = weight;
                }
                stored
            })
            .collect();
        for round in 0..rounds(600) {
            let from: [i16; H] = std::array::from_fn(|_| any(&mut rng));
            // Lists of every length up to 20, now and then the same column
            // twice or on both sides, as a move can list it.
            let mut list =
                |length: usize| -> Vec<u32> { (0..length).map(|_| rng.below(40) as u32).collect() };
            let (subtract, add) = (list(round % 21), list(round / 21 % 21));
            let expected: [i16; H] = std::array::from_fn(|i| {
                let mut sum = i64::from(from[i]);
                for &index in &subtract {
                    sum -= i64::from(columns[index as usize].0[i]);
                }
                for &index in &add {
                    sum += i64::from(columns[index as usize].0[i]);
                }
                sum as i16
            });
            let mut actual = [1; H];
            // The number after the last column's stands for none.
            let none = [columns.len() as u32];
            let even = |list: &[u32]| {
                let odd = in_pairs() && !list.len().is_multiple_of(2);
                [list, &none[..usize::from(odd)]].concat()
            };
            accumulate(&mut actual, &from, &stored, &even(&subtract), &even(&add));
            assert_eq!(actual, expected, "{} off, {} on", subtract.len(), add.len());
            let mut portable = [1; H];
            portable::accumulate(&mut portable, &from, &columns, &subtract, &add);
            assert_eq!(portable, expected);
        }
    }

    #[test]
    fn sums_match_the_portable_version() {
        with_each_version(check_sums_match_the_portable_version::<HIDDEN>);
        with_each_version(check_sums_match_the_portable_version::<MOST_UNITS>);
    }

    fn check_sums_match_the_portable_version<const H: usize>() {
        let mut rng = SplitMix64::new(2);
        for round in 0..rounds(2_000) {
            let values = if round % 2 == 0 { any } else { near_activation };
            let layer_: Layer<H> = layer(&mut rng, values);
            let weights: Layer<H> = layer(&mut rng, output_weight);
            assert_eq!(
                dot(&layer_.0, &weights.0),
                portable::dot::<false>(&layer_.0, &[], &weights.0)
            );
        }
    }

    #[test]
    fn shifted_sums_match_a_plain_sum() {
        with_each_version(check_shifted_sums_match_a_plain_sum::<HIDDEN>);
        with_each_version(check_shifted_sums_match_a_plain_sum::<MOST_UNITS>);
    }

    fn check_shifted_sums_match_a_plain_sum<const H: usize>() {
        // Any 16-bit values and shifts, so that many additions saturate, and
        // values and shifts around the activation's range.
        let mut rng = SplitMix64::new(6);
        for round in 0..rounds(1_000) {
            let pick = if round % 2 == 0 { any } else { near_activation };
            let values: Layer<H> = layer(&mut rng, pick);
            let shifts: Layer<H> = layer(&mut rng, pick);
            let weights: Layer<H> = layer(&mut rng, output_weight);
            let expected: i64 = values
                .0
                .iter()
                .zip(&shifts.0)
                .zip(&weights.0)
                .map(|((&value, &shift), &weight)| {
                    let activation = (i64::from(value) + i64::from(shift)).clamp(0, i64::from(QA));
                    activation * activation * i64::from(weight)
                })
                .sum();
            assert_eq!(dot_shifted(&values.0, &shifts.0, &weights.0), expected);
            assert_eq!(
                portable::dot::<true>(&values.0, &shifts.0, &weights.0),
                expected
            );
        }
    }

    #[test]
    fn sums_over_parts_add_up_to_the_whole() {
        with_each_version(check_sums_over_parts_add_up_to_the_whole::<HIDDEN>);
        with_each_version(check_sums_over_parts_add_up_to_the_whole::<MOST_UNITS>);
    }

    fn check_sums_over_parts_add_up_to_the_whole<const H: usize>() {
        let mut rng = SplitMix64::new(4);
        for round in 0..rounds(500) {
            let values = if round % 2 == 0 { any } else { near_activation };
            let layer_: Layer<H> = layer(&mut rng, values);
            let weights: Layer<H> = layer(&mut rng, output_weight);
            let whole = dot(&layer_.0, &weights.0);
            for split in (0..=H).step_by(DOT_STEP) {
                let (head, tail) = layer_.0.split_at(split);
                let (head_weights, tail_weights) = weights.0.split_at(split);
                let parts = dot(head, head_weights) + dot(tail, tail_weights);
                assert_eq!(parts, whole, "split at {split}");
                assert_eq!(
                    portable::dot::<false>(head, &[], head_weights),
                    dot(head, head_weights),
                    "{split}"
                );
            }
        }
    }

    #[test]
    fn pairwise_products_match_the_portable_version() {
        with_each_version(check_pairwise_products_match_the_portable_version::<HIDDEN>);
        with_each_version(check_pairwise_products_match_the_portable_version::<MOST_UNITS>);
    }

    fn check_pairwise_products_match_the_portable_version<const H: usize>() {
        let mut rng = SplitMix64::new(3);
        for round in 0..rounds(2_000) {
            let values = if round % 2 == 0 { any } else { near_activation };
            let layer_: Layer<H> = layer(&mut rng, values);
            let shifts: [i16; H] = std::array::from_fn(|_| values(&mut rng));
            let mut expected = vec![0u8; H / 2];
            portable::pairwise::<false, H>(&layer_, &shifts, &mut expected);
            let mut actual = vec![0u8; H / 2];
            pairwise(&layer_, &mut actual);
            assert_eq!(actual, expected);
            portable::pairwise::<true, H>(&layer_, &shifts, &mut expected);
            pairwise_shifted(&layer_, &shifts, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn pairwise_products_round_to_the_nearest() {
        with_each_version(check_pairwise_products_round_to_the_nearest::<HIDDEN>);
        with_each_version(check_pairwise_products_round_to_the_nearest::<MOST_UNITS>);
    }

    fn check_pairwise_products_round_to_the_nearest<const H: usize>() {
        // Every pair of activations: a in the first half, against each b
        // in the second.
        const { assert!(H / 2 > QA as usize) };
        for a in 0..=QA as i16 {
            let mut layer_ = Layer([0; H]);
            for (i, slot) in layer_.0.iter_mut().enumerate() {
                *slot = if i < H / 2 { a } else { (i - H / 2) as i16 };
            }
            let mut out = vec![0u8; H / 2];
            pairwise(&layer_, &mut out);
            for (b, &byte) in out.iter().enumerate().take(QA as usize + 1) {
                let exact = f64::from(a) * b as f64 / 256.0;
                assert_eq!(f64::from(byte), exact.round(), "{a} times {b}");
            }
        }
    }

    /// A byte that a stack's layer takes: at most `most`, and often 0.
    fn stack_input(rng: &mut SplitMix64, most: u8) -> u8 {
        if rng.below(3) == 0 {
            0
        } else {
            rng.below(u64::from(most) + 1) as u8
        }
    }

    /// What [`first_layer`] should give.
    fn first_by_definition(input: &[u8], weights: &[i8], bias: &[i32; 16]) -> [i32; 16] {
        let mut products = [0; 16];
        portable::dense(input, weights, &[0; 16], &mut products);
        core::array::from_fn(|i| bias[i] + (f64::from(products[i]) / 2.0 + 0.5).floor() as i32)
    }

    fn second_layer_is_portable<const READ: usize>(
        input: &[u8],
        weights: &[i8; 32 * 32],
        bias: &[i32; 32],
    ) {
        let input: &[u8; READ] = input.first_chunk().unwrap();
        let weights = &weights[..32 * READ];
        let mut expected = [0; 32];
        portable::dense(input, weights, bias, &mut expected);
        let sums = second_layer(input, &in_blocks(weights), bias);
        assert_eq!(sums, expected, "{READ}");
    }

    #[test]
    fn dense_layers_match_the_portable_version() {
        with_each_version(check_dense_layers_match_the_portable_version::<HIDDEN>);
        with_each_version(check_dense_layers_match_the_portable_version::<MOST_UNITS>);
    }

    fn check_dense_layers_match_the_portable_version<const H: usize>() {
        let mut rng = SplitMix64::new(4);
        let weight = |rng: &mut SplitMix64| rng.below(256) as u8 as i8;
        let bias = |rng: &mut SplitMix64| rng.below(8_001) as i32 - 3_000;
        for round in 0..rounds(600) {
            // The first layer's inputs go up to 254, those of the second to 127.
            let most = if round % 2 == 0 { 254 } else { 127 };
            let input: [u8; H] = core::array::from_fn(|_| stack_input(&mut rng, most));
            let weights: Vec<i8> = (0..16 * H).map(|_| weight(&mut rng)).collect();
            let biases: [i32; 16] = core::array::from_fn(|_| bias(&mut rng));
            assert_eq!(
                first_layer(&input, &FirstWeights::new(&weights), &biases),
                first_by_definition(&input, &weights, &biases),
                "first, round {round}"
            );
            let input: [u8; H] = core::array::from_fn(|_| stack_input(&mut rng, 127));

            // The first layer gives the second 16 values, or 32 in a network
            // whose second layer reads each neuron twice.
            let weights: [i8; 32 * 32] = core::array::from_fn(|_| weight(&mut rng));
            let biases: [i32; 32] = core::array::from_fn(|_| bias(&mut rng));
            second_layer_is_portable::<16>(&input, &weights, &biases);
            second_layer_is_portable::<32>(&input, &weights, &biases);
        }
        // The extremes: every input 127 or 254, every weight -128 or 127.
        for (input, weight) in [
            (127, i8::MIN),
            (127, i8::MAX),
            (254, i8::MIN),
            (254, i8::MAX),
        ] {
            let weights = vec![weight; 16 * H];
            let sum = i32::from(input) * i32::from(weight) * H as i32 / 2;
            let sums = first_layer(&[input; H], &FirstWeights::new(&weights), &[5; 16]);
            assert_eq!(sums, [sum + 5; 16], "inputs {input}, weights {weight}");
        }
    }

    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    #[test]
    fn groups_in_use_are_listed_in_order() {
        let check = |marks: [u8; MOST_UNITS / 32]| {
            let (mut numbers, mut count) = ([0; _], 0);
            for (i, &marks) in marks.iter().enumerate() {
                // SAFETY: each of the steps before adds at most eight.
                #[allow(unsafe_code)]
                unsafe {
                    count = take_eight(i, marks, &mut numbers, count);
                }
            }
            let marked = |&n: &usize| marks[n / 8] >> (n % 8) & 1 == 1;
            let expected: Vec<usize> = (0..MOST_UNITS / 4).filter(marked).collect();
            let listed: Vec<usize> = numbers[..count].iter().map(|&n| n.into()).collect();
            assert_eq!(listed, expected, "{marks:?}");
        };
        // Every byte in every place, among others that are empty or full.
        let step = if cfg!(miri) { 51 } else { 1 };
        for byte in (0..=u8::MAX).step_by(step) {
            for rest in [0, u8::MAX] {
                for place in 0..MOST_UNITS / 32 {
                    let mut marks = [rest; _];
                    marks[place] = byte;
                    check(marks);
                }
            }
        }
        let mut rng = SplitMix64::new(7);
        for _ in 0..rounds(1000) {
            check(core::array::from_fn(|_| rng.next_u64() as u8));
        }
    }

    #[test]
    fn pairs_of_weights_at_the_edge_are_exact() {
        // The largest inputs on pairs of weights whose products are the last
        // that fit 16 bits together, or the first that do not.
        with_each_version(|| {
            for sum in 127..=132_i16 {
                for one in [sum - 127, sum / 2] {
                    for pair in [[one, sum - one], [-one, one - sum]] {
                        let pair = pair.map(|weight| weight as i8);
                        let weights = [pair; 8 * HIDDEN].concat();
                        let sums =
                            first_layer(&[254; HIDDEN], &FirstWeights::new(&weights), &[7; 16]);
                        let expected = first_by_definition(&[254; HIDDEN], &weights, &[7; 16]);
                        assert_eq!(sums, expected, "{pair:?}");
                    }
                }
            }
        });
    }

    #[test]
    fn sparse_inputs_match_the_portable_version() {
        with_each_version(check_sparse_inputs_match_the_portable_version::<HIDDEN>);
        with_each_version(check_sparse_inputs_match_the_portable_version::<MOST_UNITS>);
    }

    fn check_sparse_inputs_match_the_portable_version<const H: usize>() {
        // Inputs whose groups of four are zero with every probability from
        // none to all, the skipped groups' weights large.
        let mut rng = SplitMix64::new(6);
        for round in 0..rounds(400) {
            let zero_in_8 = round as u64 % 9;
            let mut input = [0u8; H];
            let most = if round % 2 == 0 { 254 } else { 127 };
            for group in input.as_chunks_mut::<4>().0 {
                if rng.below(8) >= zero_in_8 {
                    *group = core::array::from_fn(|_| stack_input(&mut rng, most));
                }
            }
            let weights: Vec<i8> = (0..16 * H).map(|_| (rng.below(9) as i8) - 4).collect();
            let bias: [i32; 16] = core::array::from_fn(|_| rng.below(8_001) as i32 - 3_000);
            assert_eq!(
                first_layer(&input, &FirstWeights::new(&weights), &bias),
                first_by_definition(&input, &weights, &bias),
                "round {round}"
            );
        }
    }

    #[test]
    fn activations_are_exact() {
        // Against their definitions in floating point, for every sum in
        // range and beyond.
        for sum in (-100..=QS + 100).chain([i32::MIN / 2, i32::MAX / 2]) {
            let x = f64::from(sum.clamp(0, QS)) / f64::from(QS);
            assert_eq!(f64::from(clipped(sum)), (x * 127.0).round(), "{sum}");
            assert_eq!(f64::from(squared(sum)), (x * x * 127.0).round(), "{sum}");
        }
    }

    #[test]
    #[ignore = "a timing, run by hand: --release --ignored --nocapture"]
    fn stage_speed() {
        // Each stage of a stack alone, on data that stays in the level-1
        // cache.
        let mut rng = SplitMix64::new(5);
        let layer_: Layer<HIDDEN> = layer(&mut rng, near_activation);
        let input: [u8; HIDDEN] = core::array::from_fn(|_| stack_input(&mut rng, 127));
        let first: Vec<i8> = (0..16 * HIDDEN).map(|_| (rng.below(9) as i8) - 4).collect();
        let first = &FirstWeights::new(&first);
        let second: [i8; 32 * 32] = core::array::from_fn(|_| (rng.below(81) as i8) - 40);
        let second = in_blocks(&second);
        let bias16 = [100i32; 16];
        let bias32 = [100i32; 32];
        let small: [u8; 32] = core::array::from_fn(|_| stack_input(&mut rng, 127));
        let rounds = 2_000_000u32;
        let time = |name: &str, f: &mut dyn FnMut() -> u32| {
            let start = std::time::Instant::now();
            let mut total = 0u32;
            for _ in 0..rounds {
                total = total.wrapping_add(f());
            }
            let each = start.elapsed().as_nanos() as f64 / f64::from(rounds);
            eprintln!("{name}: {each:.1} ns ({total})");
        };
        time("pairwise", &mut || {
            let mut out = [0u8; HIDDEN / 2];
            pairwise(std::hint::black_box(&layer_), &mut out);
            std::hint::black_box(out);
            0
        });
        // Groups zero as often as the shipped networks' accumulators would
        // make them (82-86%).
        let mut sparse = input;
        for group in sparse.as_chunks_mut::<4>().0 {
            if rng.below(100) < 85 {
                *group = [0; 4];
            }
        }
        time("first layer, 85% of groups zero", &mut || {
            std::hint::black_box(first_layer(std::hint::black_box(&sparse), first, &bias16));
            0
        });
        time("first layer", &mut || {
            std::hint::black_box(first_layer(std::hint::black_box(&input), first, &bias16));
            0
        });
        time("second layer on 16 values", &mut || {
            let input: &[u8; 16] = std::hint::black_box(&small).first_chunk().unwrap();
            std::hint::black_box(second_layer(input, &second[..8], &bias32));
            0
        });
        time("second layer on 32 values", &mut || {
            let input = std::hint::black_box(&small);
            std::hint::black_box(second_layer(input, &second, &bias32));
            0
        });
        time("activation of 32 sums", &mut || {
            std::hint::black_box(std::hint::black_box(bias32).map(squared));
            0
        });
        time("output dot (1,024)", &mut || {
            dot(std::hint::black_box(&layer_.0), &layer_.0) as u32
        });
    }

    #[test]
    fn the_extreme_sums_are_exact() {
        with_each_version(check_the_extreme_sums_are_exact::<HIDDEN>);
        with_each_version(check_the_extreme_sums_are_exact::<MOST_UNITS>);
    }

    fn check_the_extreme_sums_are_exact<const H: usize>() {
        let top = Layer([QA as i16; H]);
        for weight in [MAX_OUTPUT_WEIGHT as i16, -(MAX_OUTPUT_WEIGHT as i16)] {
            let weights = Layer([weight; H]);
            let expected = H as i64 * MAX_TERM * i64::from(weight.signum());
            assert_eq!(dot(&top.0, &weights.0), expected);
            assert_eq!(portable::dot::<false>(&top.0, &[], &weights.0), expected);
        }
        // Values above the activation's ceiling or below zero clamp.
        let high = Layer([i16::MAX; H]);
        let low = Layer([i16::MIN; H]);
        let ones = Layer([1; H]);
        assert_eq!(
            dot(&high.0, &ones.0),
            H as i64 * i64::from(QA) * i64::from(QA)
        );
        assert_eq!(dot(&low.0, &ones.0), 0);
    }
}
