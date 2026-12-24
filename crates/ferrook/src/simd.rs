// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Vector arithmetic for the evaluation network ([`crate::nnue`]): a hidden
//! layer updated for a move, the threat sums updated for one, the output's
//! sum of activations times weights, and the stacks' pairwise products and
//! dense layers.
//!
//! Each operation has a portable version and versions for AVX-512, AVX2 and
//! NEON, one of which is chosen when the engine is built, from the target
//! features the build enables (`-C target-cpu` or `-C target-feature`):
//! - AVX-512 needs AVX512BW, and sums the output with VNNI's multiply, add
//!   and accumulate (`vpdpwssd`) when AVX512VNNI is enabled as well;
//! - AVX2 sums with the 256-bit form of the same instruction from AVX-VNNI
//!   when `avxvnni` is enabled;
//! - NEON is part of every 64-bit Arm target.
//!
//! Every version does the same integer arithmetic, with no rounding and no
//! overflow (the bounds that [`crate::nnue`] checks when it loads a network
//! see to that), so every version gives the same results: the tests compare
//! each with the portable one, and the bench node count is the same on
//! every build. The instructions are used as Intel's and Arm's intrinsics
//! references describe them.
//!
//! The update is specialised to the shapes a move produces (one piece off
//! and one on; two off and one on for a capture; two and two for castling),
//! so that its inner loops have fixed lengths. The sums keep [`UNROLL`]
//! accumulators, so that a multiply-add need not wait for the one before.

use crate::nnue::{HIDDEN, Layer, Layer8, MAX_OUTPUT_WEIGHT, QA, QS, THREAT_WIDTH};

/// The largest output term in size: an activation (at most [`QA`]) times an
/// output weight (at most [`MAX_OUTPUT_WEIGHT`] in size), times the
/// activation again.
const MAX_TERM: i64 = QA as i64 * MAX_OUTPUT_WEIGHT as i64 * QA as i64;

/// Hints that a threat input's weights will be read soon (see [`prefetch`]).
#[inline(always)]
pub fn prefetch_column(column: &Layer8) {
    for line in column.0.as_chunks::<64>().0 {
        prefetch(line.as_ptr().cast());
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
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
))]
const UNROLL: usize = 4;

/// `from`, minus each layer of `subtract`, plus each layer of `add`, written
/// to `out`.
///
/// The arithmetic wraps at 16 bits, which changes nothing: the network's
/// bounds keep every value of an accumulator within 16 bits.
#[inline]
pub fn update(out: &mut Layer, from: &Layer, subtract: &[&Layer], add: &[&Layer]) {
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
pub fn update_in_place(layer: &mut Layer, subtract: &[&Layer], add: &[&Layer]) {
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
fn fixed<const S: usize, const A: usize>(
    out: &mut Layer,
    from: &Layer,
    subtract: [&Layer; S],
    add: [&Layer; A],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        avx512::update(out, from, &subtract, &add)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    {
        avx2::update(out, from, &subtract, &add)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::update(out, from, &subtract, &add)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        portable::update(out, from, &subtract, &add)
    }
}

/// `from`, minus the columns of `columns` that `subtract` names, plus those
/// `add` names, written to `out`: one side's threat sums after a move (see
/// [`crate::nnue::ThreatSums::apply_from`]). One pass over the sums, held in
/// registers while the int8 columns are widened onto them one after another;
/// it walks `subtract` and `add` once for every 128 sums.
///
/// The arithmetic wraps at 16 bits, which changes nothing: the loader's
/// bound keeps every threat sum within 16 bits.
#[inline]
pub fn accumulate(
    out: &mut [i16; THREAT_WIDTH],
    from: &[i16; THREAT_WIDTH],
    columns: &[Layer8],
    subtract: impl Iterator<Item = usize> + Clone,
    add: impl Iterator<Item = usize> + Clone,
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        avx512::accumulate(out, from, columns, subtract, add)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    {
        avx2::accumulate(out, from, columns, subtract, add)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::accumulate(out, from, columns, subtract, add)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        portable::accumulate(out, from, columns, subtract, add)
    }
}

/// The lengths [`dot`] takes are multiples of this: the most values any of
/// its vector paths takes in one step (AVX-512's, four vectors of 32).
pub const DOT_STEP: usize = 128;

/// The sum over `values` of `clamp(value, 0, QA)²` times the matching
/// weight, exact. `values` and `weights` have the same length, a multiple of
/// [`DOT_STEP`] and at most [`HIDDEN`]: the evaluation passes a whole side's
/// layer, or its threat block and the rest apart. Checked here, since the
/// vector paths' loads rely on it.
///
/// The network's bounds keep an activation times an output weight within 16
/// bits, so the sum is computed as that product times the activation again:
/// the shape of the multiply-add that vector units do in one step.
#[inline]
pub fn dot(values: &[i16], weights: &[i16]) -> i64 {
    dispatch::<false>(values, &[], weights)
}

/// [`dot`] over `values` with the matching `shifts` added: the threat-fed
/// units with their threat sums (see [`crate::nnue::Accumulator::evaluate_with`]).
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
            && values.len() <= HIDDEN
            && values.len().is_multiple_of(DOT_STEP),
        "a dot product over {} values and {} weights",
        values.len(),
        weights.len()
    );
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        avx512::dot::<SHIFTED>(values, shifts, weights)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    {
        avx2::dot::<SHIFTED>(values, shifts, weights)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::dot::<SHIFTED>(values, shifts, weights)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        portable::dot::<SHIFTED>(values, shifts, weights)
    }
}

/// The bytes a perspective's accumulator gives the stacks: its two halves
/// clamped to [0, QA] and multiplied pairwise, `(a·b + 256) >> 9`, which is
/// the product at 127 per 1.0 rounded to the nearest, at most 127.
#[inline]
pub fn pairwise(layer: &Layer, out: &mut [u8; HIDDEN / 2]) {
    products::<false>(layer, &[0; THREAT_WIDTH], out);
}

/// [`pairwise`] with `shifts` added to the first [`THREAT_WIDTH`] units, the
/// sums stopping at the ends of 16 bits.
#[inline]
pub fn pairwise_shifted(layer: &Layer, shifts: &[i16; THREAT_WIDTH], out: &mut [u8; HIDDEN / 2]) {
    products::<true>(layer, shifts, out);
}

/// [`pairwise`], or [`pairwise_shifted`] if `SHIFTED`, by the best version
/// for the CPU the build is for.
#[inline]
fn products<const SHIFTED: bool>(
    layer: &Layer,
    shifts: &[i16; THREAT_WIDTH],
    out: &mut [u8; HIDDEN / 2],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        avx512::pairwise::<SHIFTED>(layer, shifts, out)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    {
        avx2::pairwise::<SHIFTED>(layer, shifts, out)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::pairwise::<SHIFTED>(layer, shifts, out)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        portable::pairwise::<SHIFTED>(layer, shifts, out)
    }
}

/// The squared clipped ReLU of a stack layer's sum, at [`QS`] per 1.0, as
/// a byte at 127 per 1.0, rounded to the nearest: `clamp(x, 0, QS)²` over
/// [`UNIT`], at most 127. (No square of a clamped sum lies halfway: that
/// would take a square with an odd power of two, 2^11, as a factor.)
#[inline]
pub fn activate(sum: i32) -> u8 {
    let x = sum.clamp(0, QS);
    ((x * x + UNIT / 2) / UNIT) as u8
}

/// What a squared sum is divided by to give a byte at 127 per 1.0:
/// `QS² / 127`, which is `127 << 12`. The vector versions divide in steps
/// of their own: a shift right by 12, then the division by 127 as a
/// multiplication by 16,514 and a shift right by 21, exact for every square
/// of a clamped sum plus `UNIT / 2` (at most 16,192 after the first shift,
/// so the product stays within 31 bits; a test checks every sum).
const UNIT: i32 = QS / 127 * QS;
const _: () = assert!(UNIT == 127 << 12);
const _: () = assert!(((QS * QS + UNIT / 2) >> 12) * 16_514 < i32::MAX);

/// A stack's first layer, of 16 neurons: for each, its bias plus the
/// products of `input`'s bytes with its weights, through [`activate`]. See
/// [`portable::dense`] for the order of `weights`. The vector versions skip
/// the groups of four inputs that are all zero.
#[inline]
pub fn first_layer(
    input: &[u8; HIDDEN],
    weights: &[i8; 16 * HIDDEN],
    bias: &[i32; 16],
) -> [u8; 16] {
    let mut out = [0u8; 16];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    avx512::sparse(input, weights, bias, &mut out);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    avx2::sparse(input, weights, bias, &mut out);
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    neon::sparse(input, weights, bias, &mut out);
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "dotprod")
    )))]
    portable::dense(input, weights, bias, &mut out);
    out
}

/// A stack's second layer, of 32 neurons on the first's 16 bytes: as
/// [`first_layer`].
#[inline]
pub fn second_layer(input: &[u8; 16], weights: &[i8; 32 * 16], bias: &[i32; 32]) -> [u8; 32] {
    let mut out = [0u8; 32];
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    avx512::dense::<2, 1>(input, weights, bias, &mut out);
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    avx2::dense::<4, 1>(input, weights, bias, &mut out);
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    neon::dense::<8, 1>(input, weights, bias, &mut out);
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "dotprod")
    )))]
    portable::dense(input, weights, bias, &mut out);
    out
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
    use super::{HIDDEN, Layer, Layer8, MAX_TERM, QA, THREAT_WIDTH};

    /// How many output terms [`dot`] adds in 32 bits before moving the sum
    /// to 64: 256 terms of at most [`MAX_TERM`], 2,130,739,200, still fit.
    const CHUNK: usize = if HIDDEN < 256 { HIDDEN } else { 256 };
    const _: () = assert!(CHUNK as i64 * MAX_TERM <= i32::MAX as i64);
    const _: () = assert!(HIDDEN.is_multiple_of(CHUNK));

    /// See [`super::update`].
    pub fn update(out: &mut Layer, from: &Layer, subtract: &[&Layer], add: &[&Layer]) {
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
    pub fn accumulate(
        out: &mut [i16; THREAT_WIDTH],
        from: &[i16; THREAT_WIDTH],
        columns: &[Layer8],
        subtract: impl Iterator<Item = usize> + Clone,
        add: impl Iterator<Item = usize> + Clone,
    ) {
        *out = *from;
        for index in subtract {
            for (sum, &weight) in out.iter_mut().zip(&columns[index].0) {
                *sum = sum.wrapping_sub(i16::from(weight));
            }
        }
        for index in add {
            for (sum, &weight) in out.iter_mut().zip(&columns[index].0) {
                *sum = sum.wrapping_add(i16::from(weight));
            }
        }
    }

    /// See [`super::pairwise`].
    pub fn pairwise<const SHIFTED: bool>(
        layer: &Layer,
        shifts: &[i16; THREAT_WIDTH],
        out: &mut [u8; HIDDEN / 2],
    ) {
        let mut layer = *layer;
        if SHIFTED {
            for (value, &shift) in layer.0.iter_mut().zip(shifts) {
                *value = value.saturating_add(shift);
            }
        }
        let (low, high) = layer.0.split_at(HIDDEN / 2);
        for ((slot, &a), &b) in out.iter_mut().zip(low).zip(high) {
            let a = i32::from(a.clamp(0, QA as i16));
            let b = i32::from(b.clamp(0, QA as i16));
            *slot = ((a * b + 256) >> 9) as u8;
        }
    }

    /// See [`super::first_layer`]: for each neuron, its bias plus the
    /// products of `input`'s bytes with its weights, through
    /// [`super::activate`] into `out`. `weights` holds, for each group of
    /// four inputs in turn, the four weights of each neuron in turn, the
    /// order in which a vector takes one group for several neurons at once.
    pub fn dense(input: &[u8], weights: &[i8], bias: &[i32], out: &mut [u8]) {
        let outputs = out.len();
        assert!(outputs <= 64 && bias.len() == outputs);
        assert_eq!(weights.len(), input.len() * outputs);
        let mut sums = [0i32; 64];
        let sums = &mut sums[..outputs];
        sums.copy_from_slice(bias);
        let groups = input.as_chunks::<4>().0;
        for (group, block) in groups.iter().zip(weights.chunks_exact(4 * outputs)) {
            for (sum, neuron) in sums.iter_mut().zip(block.as_chunks::<4>().0) {
                for (&input, &weight) in group.iter().zip(neuron) {
                    *sum += i32::from(input) * i32::from(weight);
                }
            }
        }
        for (out, &sum) in out.iter_mut().zip(&*sums) {
            *out = super::activate(sum);
        }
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

    use super::{HIDDEN, Layer, Layer8, MAX_TERM, QA, QS, THREAT_WIDTH, UNROLL};

    const WIDTH: usize = 32;
    const _: () = assert!(HIDDEN.is_multiple_of(UNROLL * WIDTH));
    const _: () = assert!(super::DOT_STEP.is_multiple_of(UNROLL * WIDTH));
    // Each of the 16 lanes of an accumulator gets two terms per vector it
    // takes.
    const _: () = assert!((HIDDEN / (UNROLL * WIDTH) * 2) as i64 * MAX_TERM <= i32::MAX as i64);

    pub fn update<const S: usize, const A: usize>(
        out: &mut Layer,
        from: &Layer,
        subtract: &[&Layer; S],
        add: &[&Layer; A],
    ) {
        // SAFETY: the intrinsics need AVX-512 (F and BW), which this module
        // is compiled only with, enabled for the whole build; such a build
        // cannot run on a CPU without it anyway (Rust 1.100 still asks for
        // an unsafe block, as in `ferrook_core::magic`). Each load and store
        // covers WIDTH values from offset `i`, a multiple of WIDTH below
        // HIDDEN, so inside the layer's array; the unaligned forms need no
        // alignment, and `out` is a distinct mutable borrow.
        unsafe {
            for i in (0..HIDDEN).step_by(WIDTH) {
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

    pub fn accumulate(
        out: &mut [i16; THREAT_WIDTH],
        from: &[i16; THREAT_WIDTH],
        columns: &[Layer8],
        subtract: impl Iterator<Item = usize> + Clone,
        add: impl Iterator<Item = usize> + Clone,
    ) {
        /// The sums a pass holds in registers: 128 of them.
        const VECTORS: usize = 4;
        const BLOCK: usize = VECTORS * WIDTH;
        const _: () = assert!(THREAT_WIDTH.is_multiple_of(BLOCK));
        // SAFETY: as in `update`: every load and store of sums covers WIDTH
        // values from a multiple of WIDTH below THREAT_WIDTH. `columns[..]`
        // checks each index, and each load of a column takes WIDTH int8
        // values from a multiple of WIDTH below THREAT_WIDTH, its length.
        unsafe {
            for block in (0..THREAT_WIDTH).step_by(BLOCK) {
                let mut sums = [_mm512_setzero_si512(); VECTORS];
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm512_loadu_si512(from.as_ptr().add(block + k * WIDTH).cast());
                }
                for index in subtract.clone() {
                    let column = columns[index].0.as_ptr().add(block);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        let weights = _mm256_loadu_si256(column.add(k * WIDTH).cast());
                        *sum = _mm512_sub_epi16(*sum, _mm512_cvtepi8_epi16(weights));
                    }
                }
                for index in add.clone() {
                    let column = columns[index].0.as_ptr().add(block);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        let weights = _mm256_loadu_si256(column.add(k * WIDTH).cast());
                        *sum = _mm512_add_epi16(*sum, _mm512_cvtepi8_epi16(weights));
                    }
                }
                for (k, &sum) in sums.iter().enumerate() {
                    _mm512_storeu_si512(out.as_mut_ptr().add(block + k * WIDTH).cast(), sum);
                }
            }
        }
    }

    pub fn dot<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
        let mut lanes = [[0i32; 16]; UNROLL];
        // SAFETY: as in `update`; VNNI's instruction is used only when the
        // build enables AVX512VNNI too. `super::dispatch` checked that
        // `values` and `weights` have the same length, a multiple of DOT_STEP
        // and so of UNROLL * WIDTH, and `super::dot_shifted` that `shifts`,
        // read only if SHIFTED, has it too, so each load takes WIDTH values
        // inside them; at most HIDDEN values keep the lanes' sums within 32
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
    pub fn pairwise<const SHIFTED: bool>(
        layer: &Layer,
        shifts: &[i16; THREAT_WIDTH],
        out: &mut [u8; HIDDEN / 2],
    ) {
        const HALF: usize = HIDDEN / 2;
        const _: () = assert!(HALF.is_multiple_of(2 * WIDTH) && THREAT_WIDTH.is_multiple_of(WIDTH));
        // SAFETY: as in `update`. Each load takes WIDTH values from an
        // offset that leaves room for them in the layer's array, or in
        // `shifts` from a multiple of WIDTH below its length, and each
        // store 64 bytes from a multiple of 64 below HALF.
        unsafe {
            let zero = _mm512_setzero_si512();
            let top = _mm512_set1_epi16(QA as i16);
            // The pack takes 128-bit lanes from each source in turn: these
            // put its 64-bit halves of lanes back in order.
            let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
            let clamped = |at: usize| {
                let mut value = _mm512_loadu_si512(layer.0.as_ptr().add(at).cast());
                if SHIFTED && at < THREAT_WIDTH {
                    let shift = _mm512_loadu_si512(shifts.as_ptr().add(at).cast());
                    value = _mm512_adds_epi16(value, shift);
                }
                _mm512_min_epi16(_mm512_max_epi16(value, zero), top)
            };
            for i in (0..HALF).step_by(2 * WIDTH) {
                // The rounding high half of 64a times b, (64ab + 2^14) >> 15,
                // is (ab + 256) >> 9; 64a is at most 16,320.
                let product = |at: usize| {
                    _mm512_mulhrs_epi16(_mm512_slli_epi16::<6>(clamped(at)), clamped(HALF + at))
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
    pub fn dense<const V: usize, const S: usize>(
        input: &[u8],
        weights: &[i8],
        bias: &[i32],
        out: &mut [u8],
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
            finish(&sets, bias, out);
        }
    }

    /// [`super::first_layer`] skipping the groups of four inputs that are
    /// all zero, as most are: the others are found as bits of a mask,
    /// sixteen groups a vector, then taken in turn by two sets of sums.
    pub fn sparse(
        input: &[u8; HIDDEN],
        weights: &[i8; 16 * HIDDEN],
        bias: &[i32; 16],
        out: &mut [u8; 16],
    ) {
        const _: () = assert!(HIDDEN.is_multiple_of(256));
        let mut masks = [0u64; HIDDEN / 256];
        let groups = input.as_chunks::<4>().0;
        // SAFETY: as in `update`; VNNI's instruction is used only when the
        // build enables AVX512VNNI too. In the mask,
        // each load of 64 input bytes is one of `input`'s chunks. A group's bit is
        // set only for one of the HIDDEN / 4 groups, whose 1 vectors of weights,
        // at 64·g + 64·j, lie inside `weights`.
        unsafe {
            let zero = _mm512_setzero_si512();
            // Each word of the mask is built in a register.
            for (mask, quarter) in masks.iter_mut().zip(input.as_chunks::<256>().0) {
                for (i, chunk) in quarter.as_chunks::<64>().0.iter().enumerate() {
                    let bits = _mm512_loadu_si512(chunk.as_ptr().cast());
                    let nonzero = _mm512_test_epi32_mask(bits, bits);
                    *mask |= u64::from(nonzero) << (16 * i);
                }
            }
            #[cfg(not(target_feature = "avx512vnni"))]
            let ones = _mm512_set1_epi16(1);
            let mut sets = [[zero; 1]; 2];
            for (word, &mask) in masks.iter().enumerate() {
                let mut mask = mask;
                'groups: loop {
                    for set in &mut sets {
                        if mask == 0 {
                            break 'groups;
                        }
                        let g = 64 * word + mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let x = _mm512_set1_epi32(i32::from_le_bytes(groups[g]));
                        for (j, sum) in set.iter_mut().enumerate() {
                            let w =
                                _mm512_loadu_si512(weights.as_ptr().add(64 * g + 64 * j).cast());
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
            }
            finish(&sets, bias, out);
        }
    }

    /// The sums of every set plus `bias`, through the squared clipped ReLU
    /// (divided as `super::UNIT` says), into `out`'s bytes.
    #[inline(always)]
    fn finish<const V: usize, const S: usize>(
        sets: &[[__m512i; V]; S],
        bias: &[i32],
        out: &mut [u8],
    ) {
        assert!(V * 16 <= 64 && bias.len() == 16 * V && out.len() == 16 * V);
        let mut activations = [0i32; 64];
        // SAFETY: as in `update`. By the assertion, each 16 biases or
        // activations at 16·j lie inside `bias` or `activations`.
        unsafe {
            let zero = _mm512_setzero_si512();
            let top = _mm512_set1_epi32(QS);
            let half = _mm512_set1_epi32(super::UNIT / 2);
            let magic = _mm512_set1_epi32(16_514);
            for j in 0..V {
                let mut total = _mm512_loadu_si512(bias.as_ptr().add(16 * j).cast());
                for set in sets {
                    total = _mm512_add_epi32(total, set[j]);
                }
                let x = _mm512_min_epi32(_mm512_max_epi32(total, zero), top);
                let square = _mm512_add_epi32(_mm512_mullo_epi32(x, x), half);
                let byte = _mm512_srli_epi32::<21>(_mm512_mullo_epi32(
                    _mm512_srli_epi32::<12>(square),
                    magic,
                ));
                _mm512_storeu_si512(activations.as_mut_ptr().add(16 * j).cast(), byte);
            }
        }
        for (out, &value) in out.iter_mut().zip(&activations) {
            *out = value as u8;
        }
    }
}

/// AVX2: 16 values a vector, sums of 8 lanes.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    not(target_feature = "avx512bw")
))]
#[allow(unsafe_code)]
mod avx2 {
    use core::arch::x86_64::*;

    use super::{HIDDEN, Layer, Layer8, MAX_TERM, QA, QS, THREAT_WIDTH, UNROLL};

    const WIDTH: usize = 16;
    const _: () = assert!(HIDDEN.is_multiple_of(UNROLL * WIDTH));
    const _: () = assert!(super::DOT_STEP.is_multiple_of(UNROLL * WIDTH));
    // Each of the 8 lanes of an accumulator gets two terms per vector it
    // takes.
    const _: () = assert!((HIDDEN / (UNROLL * WIDTH) * 2) as i64 * MAX_TERM <= i32::MAX as i64);

    pub fn update<const S: usize, const A: usize>(
        out: &mut Layer,
        from: &Layer,
        subtract: &[&Layer; S],
        add: &[&Layer; A],
    ) {
        // SAFETY: the intrinsics need AVX2, which this module is compiled
        // only with, enabled for the whole build; such a build cannot run on
        // a CPU without it anyway (Rust 1.100 still asks for an unsafe
        // block, as in `ferrook_core::magic`). Each load and store covers
        // WIDTH values from offset `i`, a multiple of WIDTH below HIDDEN, so
        // inside the layer's array; the unaligned forms need no alignment,
        // and `out` is a distinct mutable borrow.
        unsafe {
            for i in (0..HIDDEN).step_by(WIDTH) {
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

    pub fn accumulate(
        out: &mut [i16; THREAT_WIDTH],
        from: &[i16; THREAT_WIDTH],
        columns: &[Layer8],
        subtract: impl Iterator<Item = usize> + Clone,
        add: impl Iterator<Item = usize> + Clone,
    ) {
        /// The sums a pass holds in registers: 128 of them.
        const VECTORS: usize = 8;
        const BLOCK: usize = VECTORS * WIDTH;
        const _: () = assert!(THREAT_WIDTH.is_multiple_of(BLOCK));
        // SAFETY: as in `update`: every load and store of sums covers WIDTH
        // values from a multiple of WIDTH below THREAT_WIDTH. `columns[..]`
        // checks each index, and each load of a column takes WIDTH int8
        // values from a multiple of WIDTH below THREAT_WIDTH, its length.
        unsafe {
            for block in (0..THREAT_WIDTH).step_by(BLOCK) {
                let mut sums = [_mm256_setzero_si256(); VECTORS];
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm256_loadu_si256(from.as_ptr().add(block + k * WIDTH).cast());
                }
                for index in subtract.clone() {
                    let column = columns[index].0.as_ptr().add(block);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        let weights = _mm_loadu_si128(column.add(k * WIDTH).cast());
                        *sum = _mm256_sub_epi16(*sum, _mm256_cvtepi8_epi16(weights));
                    }
                }
                for index in add.clone() {
                    let column = columns[index].0.as_ptr().add(block);
                    for (k, sum) in sums.iter_mut().enumerate() {
                        let weights = _mm_loadu_si128(column.add(k * WIDTH).cast());
                        *sum = _mm256_add_epi16(*sum, _mm256_cvtepi8_epi16(weights));
                    }
                }
                for (k, &sum) in sums.iter().enumerate() {
                    _mm256_storeu_si256(out.as_mut_ptr().add(block + k * WIDTH).cast(), sum);
                }
            }
        }
    }

    pub fn dot<const SHIFTED: bool>(values: &[i16], shifts: &[i16], weights: &[i16]) -> i64 {
        let mut lanes = [[0i32; 8]; UNROLL];
        // SAFETY: as in `update`; AVX-VNNI's instruction is used only when
        // the build enables `avxvnni` too. `super::dispatch` checked that
        // `values` and `weights` have the same length, a multiple of DOT_STEP
        // and so of UNROLL * WIDTH, and `super::dot_shifted` that `shifts`,
        // read only if SHIFTED, has it too, so each load takes WIDTH values
        // inside them; at most HIDDEN values keep the lanes' sums within 32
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
    pub fn pairwise<const SHIFTED: bool>(
        layer: &Layer,
        shifts: &[i16; THREAT_WIDTH],
        out: &mut [u8; HIDDEN / 2],
    ) {
        const HALF: usize = HIDDEN / 2;
        const _: () = assert!(HALF.is_multiple_of(2 * WIDTH) && THREAT_WIDTH.is_multiple_of(WIDTH));
        // SAFETY: as in `update`. Each load takes WIDTH values from an
        // offset that leaves room for them in the layer's array, or in
        // `shifts` from a multiple of WIDTH below its length, and each
        // store 32 bytes from a multiple of 32 below HALF.
        unsafe {
            let zero = _mm256_setzero_si256();
            let top = _mm256_set1_epi16(QA as i16);
            let clamped = |at: usize| {
                let mut value = _mm256_loadu_si256(layer.0.as_ptr().add(at).cast());
                if SHIFTED && at < THREAT_WIDTH {
                    let shift = _mm256_loadu_si256(shifts.as_ptr().add(at).cast());
                    value = _mm256_adds_epi16(value, shift);
                }
                _mm256_min_epi16(_mm256_max_epi16(value, zero), top)
            };
            for i in (0..HALF).step_by(2 * WIDTH) {
                // The rounding high half of 64a times b, (64ab + 2^14) >> 15,
                // is (ab + 256) >> 9; 64a is at most 16,320.
                let product = |at: usize| {
                    _mm256_mulhrs_epi16(_mm256_slli_epi16::<6>(clamped(at)), clamped(HALF + at))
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
    pub fn dense<const V: usize, const S: usize>(
        input: &[u8],
        weights: &[i8],
        bias: &[i32],
        out: &mut [u8],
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
            finish(&sets, bias, out);
        }
    }

    /// [`super::first_layer`] skipping the groups of four inputs that are
    /// all zero, as most are: the others are found as bits of a mask,
    /// eight groups a vector, then taken in turn by two sets of sums.
    pub fn sparse(
        input: &[u8; HIDDEN],
        weights: &[i8; 16 * HIDDEN],
        bias: &[i32; 16],
        out: &mut [u8; 16],
    ) {
        const _: () = assert!(HIDDEN.is_multiple_of(256));
        let mut masks = [0u64; HIDDEN / 256];
        let groups = input.as_chunks::<4>().0;
        // SAFETY: as in `update`; AVX-VNNI's instruction is used only when
        // the build enables `avxvnni` too. In the mask,
        // each load of 32 input bytes is one of `input`'s chunks. A group's bit is
        // set only for one of the HIDDEN / 4 groups, whose 2 vectors of weights,
        // at 64·g + 32·j, lie inside `weights`.
        unsafe {
            let zero = _mm256_setzero_si256();
            // Each word of the mask is built in a register.
            for (mask, quarter) in masks.iter_mut().zip(input.as_chunks::<256>().0) {
                for (i, chunk) in quarter.as_chunks::<32>().0.iter().enumerate() {
                    let bits = _mm256_loadu_si256(chunk.as_ptr().cast());
                    let empty = _mm256_castsi256_ps(_mm256_cmpeq_epi32(bits, zero));
                    let nonzero = !(_mm256_movemask_ps(empty) as u32) & 0xFF;
                    *mask |= u64::from(nonzero) << (8 * i);
                }
            }
            #[cfg(not(target_feature = "avxvnni"))]
            let ones = _mm256_set1_epi16(1);
            let mut sets = [[zero; 2]; 2];
            for (word, &mask) in masks.iter().enumerate() {
                let mut mask = mask;
                'groups: loop {
                    for set in &mut sets {
                        if mask == 0 {
                            break 'groups;
                        }
                        let g = 64 * word + mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let x = _mm256_set1_epi32(i32::from_le_bytes(groups[g]));
                        for (j, sum) in set.iter_mut().enumerate() {
                            let w =
                                _mm256_loadu_si256(weights.as_ptr().add(64 * g + 32 * j).cast());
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
            }
            finish(&sets, bias, out);
        }
    }

    /// The sums of every set plus `bias`, through the squared clipped ReLU
    /// (divided as `super::UNIT` says), into `out`'s bytes.
    #[inline(always)]
    fn finish<const V: usize, const S: usize>(
        sets: &[[__m256i; V]; S],
        bias: &[i32],
        out: &mut [u8],
    ) {
        assert!(V * 8 <= 64 && bias.len() == 8 * V && out.len() == 8 * V);
        let mut activations = [0i32; 64];
        // SAFETY: as in `update`. By the assertion, each 8 biases or
        // activations at 8·j lie inside `bias` or `activations`.
        unsafe {
            let zero = _mm256_setzero_si256();
            let top = _mm256_set1_epi32(QS);
            let half = _mm256_set1_epi32(super::UNIT / 2);
            let magic = _mm256_set1_epi32(16_514);
            for j in 0..V {
                let mut total = _mm256_loadu_si256(bias.as_ptr().add(8 * j).cast());
                for set in sets {
                    total = _mm256_add_epi32(total, set[j]);
                }
                let x = _mm256_min_epi32(_mm256_max_epi32(total, zero), top);
                let square = _mm256_add_epi32(_mm256_mullo_epi32(x, x), half);
                let byte = _mm256_srli_epi32::<21>(_mm256_mullo_epi32(
                    _mm256_srli_epi32::<12>(square),
                    magic,
                ));
                _mm256_storeu_si256(activations.as_mut_ptr().add(8 * j).cast(), byte);
            }
        }
        for (out, &value) in out.iter_mut().zip(&activations) {
            *out = value as u8;
        }
    }
}

/// NEON: 8 values a vector, sums of two vectors of 4 lanes each.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)]
mod neon {
    use core::arch::aarch64::*;

    use super::{HIDDEN, Layer, Layer8, MAX_TERM, QA, THREAT_WIDTH, UNROLL};

    const WIDTH: usize = 8;
    const _: () = assert!(HIDDEN.is_multiple_of(UNROLL * WIDTH));
    const _: () = assert!(super::DOT_STEP.is_multiple_of(UNROLL * WIDTH));
    // Each of the 8 lanes of an accumulator's pair of vectors gets one term
    // per vector it takes.
    const _: () = assert!((HIDDEN / (UNROLL * WIDTH)) as i64 * MAX_TERM <= i32::MAX as i64);

    pub fn update<const S: usize, const A: usize>(
        out: &mut Layer,
        from: &Layer,
        subtract: &[&Layer; S],
        add: &[&Layer; A],
    ) {
        // SAFETY: the intrinsics need NEON, which every 64-bit Arm target
        // has and this module is compiled only with. Each load and store
        // covers WIDTH values from offset `i`, a multiple of WIDTH below
        // HIDDEN, so inside the layer's array; these forms need only the
        // alignment of an `i16`, and `out` is a distinct mutable borrow.
        unsafe {
            for i in (0..HIDDEN).step_by(WIDTH) {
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

    pub fn accumulate(
        out: &mut [i16; THREAT_WIDTH],
        from: &[i16; THREAT_WIDTH],
        columns: &[Layer8],
        subtract: impl Iterator<Item = usize> + Clone,
        add: impl Iterator<Item = usize> + Clone,
    ) {
        /// The sums a pass holds in registers: 128 of them.
        const VECTORS: usize = 16;
        const BLOCK: usize = VECTORS * WIDTH;
        const _: () = assert!(THREAT_WIDTH.is_multiple_of(BLOCK));
        // SAFETY: as in `update`: every load and store of sums covers WIDTH
        // values from a multiple of WIDTH below THREAT_WIDTH. `columns[..]`
        // checks each index, and each load of a column takes 2 * WIDTH int8
        // values from a multiple of that below THREAT_WIDTH, its length.
        unsafe {
            for block in (0..THREAT_WIDTH).step_by(BLOCK) {
                let mut sums = [vdupq_n_s16(0); VECTORS];
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = vld1q_s16(from.as_ptr().add(block + k * WIDTH));
                }
                for index in subtract.clone() {
                    let column = columns[index].0.as_ptr().add(block);
                    for k in 0..VECTORS / 2 {
                        let weights = vld1q_s8(column.add(2 * k * WIDTH));
                        sums[2 * k] = vsubw_s8(sums[2 * k], vget_low_s8(weights));
                        sums[2 * k + 1] = vsubw_high_s8(sums[2 * k + 1], weights);
                    }
                }
                for index in add.clone() {
                    let column = columns[index].0.as_ptr().add(block);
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
        // most HIDDEN values keep the lanes' sums within 32 bits.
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
    pub fn pairwise<const SHIFTED: bool>(
        layer: &Layer,
        shifts: &[i16; THREAT_WIDTH],
        out: &mut [u8; HIDDEN / 2],
    ) {
        const HALF: usize = HIDDEN / 2;
        const _: () = assert!(HALF.is_multiple_of(2 * WIDTH) && THREAT_WIDTH.is_multiple_of(WIDTH));
        // SAFETY: as in `update`. Each load takes WIDTH values from an
        // offset that leaves room for them in the layer's array, or in
        // `shifts` from a multiple of WIDTH below its length, and each
        // store 16 bytes from a multiple of 16 below HALF.
        unsafe {
            let zero = vdupq_n_s16(0);
            let top = vdupq_n_s16(QA as i16);
            let clamped = |at: usize| {
                let mut value = vld1q_s16(layer.0.as_ptr().add(at));
                if SHIFTED && at < THREAT_WIDTH {
                    value = vqaddq_s16(value, vld1q_s16(shifts.as_ptr().add(at)));
                }
                vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(value, zero), top))
            };
            for i in (0..HALF).step_by(2 * WIDTH) {
                // a·b is below 2^16; the rounding shift adds 256 before
                // shifting by 9, and the result, at most 127, fits a byte.
                let product = |at: usize| {
                    vmovn_u16(vrshrq_n_u16::<9>(vmulq_u16(
                        clamped(at),
                        clamped(HALF + at),
                    )))
                };
                vst1q_u8(
                    out.as_mut_ptr().add(i),
                    vcombine_u8(product(i), product(i + WIDTH)),
                );
            }
        }
    }

    #[cfg(target_feature = "dotprod")]
    /// See [`super::first_layer`], with `V` vectors of 4 neurons and `S`
    /// sets of sums taking the groups of inputs in turn, so that a
    /// multiply-add need not wait for the one before. The inputs, at most
    /// 127, read the same as signed bytes, for the signed dot product.
    pub fn dense<const V: usize, const S: usize>(
        input: &[u8],
        weights: &[i8],
        bias: &[i32],
        out: &mut [u8],
    ) {
        assert!(weights.len() == input.len() * 4 * V && input.len().is_multiple_of(4 * S));
        // SAFETY: as in `update`; the dot product needs `dotprod`, which this
        // function is compiled only with. By the assertion,
        // group `g`'s vector `j` of 16 weights at 16·(V·g + j) lies inside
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
                        *sum = vdotq_s32(*sum, w, x);
                    }
                }
            }
            finish(&sets, bias, out);
        }
    }

    #[cfg(target_feature = "dotprod")]
    /// [`super::first_layer`] skipping the groups of four inputs that are
    /// all zero, as most are: the others are found as bits of a mask,
    /// four groups a vector, then taken in turn by two sets of sums.
    pub fn sparse(
        input: &[u8; HIDDEN],
        weights: &[i8; 16 * HIDDEN],
        bias: &[i32; 16],
        out: &mut [u8; 16],
    ) {
        const _: () = assert!(HIDDEN.is_multiple_of(256));
        let mut masks = [0u64; HIDDEN / 256];
        let groups = input.as_chunks::<4>().0;
        // SAFETY: as in `update`; the dot product needs `dotprod`, which this
        // function is compiled only with. In the mask,
        // each load of 16 input bytes is one of `input`'s chunks, and the
        // bit weights an array of four. A group's bit is
        // set only for one of the HIDDEN / 4 groups, whose 4 vectors of weights,
        // at 64·g + 16·j, lie inside `weights`.
        unsafe {
            let zero = vdupq_n_s32(0);
            let bit = vld1q_u32([1, 2, 4, 8].as_ptr());
            // Each word of the mask is built in a register.
            for (mask, quarter) in masks.iter_mut().zip(input.as_chunks::<256>().0) {
                for (i, chunk) in quarter.as_chunks::<16>().0.iter().enumerate() {
                    let bits = vreinterpretq_u32_u8(vld1q_u8(chunk.as_ptr()));
                    let nonzero = vaddvq_u32(vandq_u32(vtstq_u32(bits, bits), bit));
                    *mask |= u64::from(nonzero) << (4 * i);
                }
            }
            let mut sets = [[zero; 4]; 2];
            for (word, &mask) in masks.iter().enumerate() {
                let mut mask = mask;
                'groups: loop {
                    for set in &mut sets {
                        if mask == 0 {
                            break 'groups;
                        }
                        let g = 64 * word + mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let x = vreinterpretq_s8_u32(vdupq_n_u32(u32::from_le_bytes(groups[g])));
                        for (j, sum) in set.iter_mut().enumerate() {
                            let w = vld1q_s8(weights.as_ptr().add(64 * g + 16 * j));
                            *sum = vdotq_s32(*sum, w, x);
                        }
                    }
                }
            }
            finish(&sets, bias, out);
        }
    }

    #[cfg(target_feature = "dotprod")]
    /// The sums of every set plus `bias`, through the squared clipped ReLU
    /// (divided as `super::UNIT` says), into `out`'s bytes.
    #[inline(always)]
    fn finish<const V: usize, const S: usize>(
        sets: &[[int32x4_t; V]; S],
        bias: &[i32],
        out: &mut [u8],
    ) {
        assert!(V * 4 <= 64 && bias.len() == 4 * V && out.len() == 4 * V);
        let mut activations = [0i32; 64];
        // SAFETY: as in `update`. By the assertion, each 4 biases or
        // activations at 4·j lie inside `bias` or `activations`.
        unsafe {
            let zero = vdupq_n_s32(0);
            let top = vdupq_n_s32(super::QS);
            let half = vdupq_n_s32(super::UNIT / 2);
            let magic = vdupq_n_s32(16_514);
            for j in 0..V {
                let mut total = vld1q_s32(bias.as_ptr().add(4 * j));
                for set in sets {
                    total = vaddq_s32(total, set[j]);
                }
                let x = vminq_s32(vmaxq_s32(total, zero), top);
                let square = vaddq_s32(vmulq_s32(x, x), half);
                let byte = vshrq_n_s32::<21>(vmulq_s32(vshrq_n_s32::<12>(square), magic));
                vst1q_s32(activations.as_mut_ptr().add(4 * j), byte);
            }
        }
        for (out, &value) in out.iter_mut().zip(&activations) {
            *out = value as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use ferrook_core::rng::SplitMix64;

    use super::*;

    /// A layer of values from `values`.
    fn layer(rng: &mut SplitMix64, values: impl Fn(&mut SplitMix64) -> i16) -> Layer {
        let mut layer = Layer([0; HIDDEN]);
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
        let mut rng = SplitMix64::new(1);
        for _ in 0..200 {
            let from = layer(&mut rng, any);
            let columns: Vec<Layer> = (0..4).map(|_| layer(&mut rng, any)).collect();
            for subtracted in 0..=2 {
                for added in 0..=2 {
                    let subtract: Vec<&Layer> = columns[..subtracted].iter().collect();
                    let add: Vec<&Layer> = columns[2..2 + added].iter().collect();
                    let mut expected = Layer([0; HIDDEN]);
                    portable::update(&mut expected, &from, &subtract, &add);
                    let mut actual = Layer([0; HIDDEN]);
                    update(&mut actual, &from, &subtract, &add);
                    assert_eq!(actual, expected, "{subtracted} subtracted, {added} added");
                }
            }
        }
    }

    #[test]
    fn threat_sums_match_a_plain_sum() {
        let mut rng = SplitMix64::new(5);
        let columns: Vec<Layer8> = (0..40)
            .map(|_| Layer8(std::array::from_fn(|_| rng.next_u64() as i8)))
            .collect();
        for round in 0..600 {
            let from: [i16; THREAT_WIDTH] = std::array::from_fn(|_| any(&mut rng));
            // Lists of every length up to 20, now and then the same column
            // twice or on both sides, as a move can list it.
            let mut list = |length: usize| -> Vec<usize> {
                (0..length).map(|_| rng.below(40) as usize).collect()
            };
            let (subtract, add) = (list(round % 21), list(round / 21 % 21));
            let expected: [i16; THREAT_WIDTH] = std::array::from_fn(|i| {
                let mut sum = i64::from(from[i]);
                for &index in &subtract {
                    sum -= i64::from(columns[index].0[i]);
                }
                for &index in &add {
                    sum += i64::from(columns[index].0[i]);
                }
                sum as i16
            });
            let mut actual = [1; THREAT_WIDTH];
            let (off, on) = (subtract.iter().copied(), add.iter().copied());
            accumulate(&mut actual, &from, &columns, off.clone(), on.clone());
            assert_eq!(actual, expected, "{} off, {} on", subtract.len(), add.len());
            let mut portable = [1; THREAT_WIDTH];
            portable::accumulate(&mut portable, &from, &columns, off, on);
            assert_eq!(portable, expected);
        }
    }

    #[test]
    fn sums_match_the_portable_version() {
        let mut rng = SplitMix64::new(2);
        for round in 0..2_000 {
            let values = if round % 2 == 0 { any } else { near_activation };
            let layer_ = layer(&mut rng, values);
            let weights = layer(&mut rng, output_weight);
            assert_eq!(
                dot(&layer_.0, &weights.0),
                portable::dot::<false>(&layer_.0, &[], &weights.0)
            );
        }
    }

    #[test]
    fn shifted_sums_match_a_plain_sum() {
        // Any 16-bit values and shifts, so that many additions saturate, and
        // values and shifts around the activation's range.
        let mut rng = SplitMix64::new(6);
        for round in 0..1_000 {
            let pick = if round % 2 == 0 { any } else { near_activation };
            let values = layer(&mut rng, pick);
            let shifts = layer(&mut rng, pick);
            let weights = layer(&mut rng, output_weight);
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
        let mut rng = SplitMix64::new(4);
        for round in 0..500 {
            let values = if round % 2 == 0 { any } else { near_activation };
            let layer_ = layer(&mut rng, values);
            let weights = layer(&mut rng, output_weight);
            let whole = dot(&layer_.0, &weights.0);
            for split in (0..=HIDDEN).step_by(DOT_STEP) {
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
        let mut rng = SplitMix64::new(3);
        for round in 0..2_000 {
            let values = if round % 2 == 0 { any } else { near_activation };
            let layer_ = layer(&mut rng, values);
            let shifts: [i16; THREAT_WIDTH] = std::array::from_fn(|_| values(&mut rng));
            let mut expected = [0u8; HIDDEN / 2];
            portable::pairwise::<false>(&layer_, &shifts, &mut expected);
            let mut actual = [0u8; HIDDEN / 2];
            pairwise(&layer_, &mut actual);
            assert_eq!(actual, expected);
            portable::pairwise::<true>(&layer_, &shifts, &mut expected);
            pairwise_shifted(&layer_, &shifts, &mut actual);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn pairwise_products_round_to_the_nearest() {
        // Every pair of activations: a in the first half, against each b
        // in the second.
        const _: () = assert!(HIDDEN / 2 > QA as usize);
        for a in 0..=QA as i16 {
            let mut layer_ = Layer([0; HIDDEN]);
            for (i, slot) in layer_.0.iter_mut().enumerate() {
                *slot = if i < HIDDEN / 2 {
                    a
                } else {
                    (i - HIDDEN / 2) as i16
                };
            }
            let mut out = [0u8; HIDDEN / 2];
            pairwise(&layer_, &mut out);
            for (b, &byte) in out.iter().enumerate().take(QA as usize + 1) {
                let exact = f64::from(a) * b as f64 / 512.0;
                assert_eq!(f64::from(byte), exact.round(), "{a} times {b}");
            }
        }
    }

    /// A byte the stacks take: at most 127, and often 0.
    fn stack_input(rng: &mut SplitMix64) -> u8 {
        if rng.below(3) == 0 {
            0
        } else {
            rng.below(128) as u8
        }
    }

    #[test]
    fn dense_layers_match_the_portable_version() {
        // Small weights put many sums inside the activation's range, where
        // a wrong sum shows; full-size ones test the clamps.
        let mut rng = SplitMix64::new(4);
        for round in 0..600 {
            let (first, second) = if round % 3 == 0 { (128, 128) } else { (4, 40) };
            let weight =
                |rng: &mut SplitMix64, size: u64| (rng.below(2 * size) as i64 - size as i64) as i8;
            let input: [u8; HIDDEN] = core::array::from_fn(|_| stack_input(&mut rng));
            let weights: Vec<i8> = (0..16 * HIDDEN).map(|_| weight(&mut rng, first)).collect();
            let weights: &[i8; 16 * HIDDEN] = weights.as_slice().try_into().unwrap();
            let bias: [i32; 16] = core::array::from_fn(|_| rng.below(8_001) as i32 - 3_000);
            let mut expected = [0u8; 16];
            portable::dense(&input, weights, &bias, &mut expected);
            assert_eq!(
                first_layer(&input, weights, &bias),
                expected,
                "first, round {round}"
            );

            let input: [u8; 16] = core::array::from_fn(|_| stack_input(&mut rng));
            let weights: [i8; 32 * 16] = core::array::from_fn(|_| weight(&mut rng, second));
            let bias: [i32; 32] = core::array::from_fn(|_| rng.below(8_001) as i32 - 3_000);
            let mut expected = [0u8; 32];
            portable::dense(&input, &weights, &bias, &mut expected);
            assert_eq!(
                second_layer(&input, &weights, &bias),
                expected,
                "second, round {round}"
            );
        }
        // The extremes: every input 127, every weight -128 or 127.
        let input = [127u8; HIDDEN];
        for (weight, byte) in [(i8::MIN, 0), (i8::MAX, 127)] {
            let weights = vec![weight; 16 * HIDDEN];
            let weights: &[i8; 16 * HIDDEN] = weights.as_slice().try_into().unwrap();
            assert_eq!(first_layer(&input, weights, &[0; 16]), [byte; 16]);
        }
    }

    #[test]
    fn sparse_inputs_match_the_portable_version() {
        // Inputs whose groups of four are zero with every probability from
        // none to all, the skipped groups' weights large.
        let mut rng = SplitMix64::new(6);
        for round in 0..400 {
            let zero_in_8 = round % 9;
            let mut input = [0u8; HIDDEN];
            for group in input.as_chunks_mut::<4>().0 {
                if rng.below(8) >= zero_in_8 {
                    *group = core::array::from_fn(|_| stack_input(&mut rng));
                }
            }
            let weights: Vec<i8> = (0..16 * HIDDEN).map(|_| (rng.below(9) as i8) - 4).collect();
            let weights: &[i8; 16 * HIDDEN] = weights.as_slice().try_into().unwrap();
            let bias: [i32; 16] = core::array::from_fn(|_| rng.below(8_001) as i32 - 3_000);
            let mut expected = [0u8; 16];
            portable::dense(&input, weights, &bias, &mut expected);
            assert_eq!(
                first_layer(&input, weights, &bias),
                expected,
                "round {round}"
            );
        }
    }

    #[test]
    fn activations_are_exact() {
        // Against the definition in floating point, and every vector
        // version against `activate` for every sum in range and beyond, as
        // biases with no weights.
        for sum in -100..=QS + 100 {
            let x = f64::from(sum.clamp(0, QS)) / f64::from(QS);
            assert_eq!(f64::from(activate(sum)), (x * x * 127.0).round(), "{sum}");
        }
        let input = [0u8; HIDDEN];
        let weights = vec![0i8; 16 * HIDDEN];
        let weights: &[i8; 16 * HIDDEN] = weights.as_slice().try_into().unwrap();
        let sums: Vec<i32> = (-64..=QS + 64)
            .chain([i32::MIN / 2, i32::MAX / 2])
            .collect();
        for chunk in sums.chunks(16) {
            let bias: [i32; 16] = core::array::from_fn(|i| chunk[i % chunk.len()]);
            let expected = bias.map(activate);
            assert_eq!(first_layer(&input, weights, &bias), expected, "{bias:?}");
        }
    }

    #[test]
    #[ignore = "a timing, run by hand: --release --ignored --nocapture"]
    fn stage_speed() {
        // Each stage of a stack alone, on data that stays in the level-1
        // cache.
        let mut rng = SplitMix64::new(5);
        let layer_ = layer(&mut rng, near_activation);
        let input: [u8; HIDDEN] = core::array::from_fn(|_| stack_input(&mut rng));
        let first: Vec<i8> = (0..16 * HIDDEN).map(|_| (rng.below(9) as i8) - 4).collect();
        let first: &[i8; 16 * HIDDEN] = first.as_slice().try_into().unwrap();
        let second: [i8; 32 * 16] = core::array::from_fn(|_| (rng.below(81) as i8) - 40);
        let bias16 = [100i32; 16];
        let bias32 = [100i32; 32];
        let small: [u8; 16] = core::array::from_fn(|_| stack_input(&mut rng));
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
        time("second layer", &mut || {
            std::hint::black_box(second_layer(std::hint::black_box(&small), &second, &bias32));
            0
        });
        time("output dot (1,024)", &mut || {
            dot(std::hint::black_box(&layer_.0), &layer_.0) as u32
        });
    }

    #[test]
    fn the_extreme_sums_are_exact() {
        let top = Layer([QA as i16; HIDDEN]);
        for weight in [MAX_OUTPUT_WEIGHT as i16, -(MAX_OUTPUT_WEIGHT as i16)] {
            let weights = Layer([weight; HIDDEN]);
            let expected = HIDDEN as i64 * MAX_TERM * i64::from(weight.signum());
            assert_eq!(dot(&top.0, &weights.0), expected);
            assert_eq!(portable::dot::<false>(&top.0, &[], &weights.0), expected);
        }
        // Values above the activation's ceiling or below zero clamp.
        let high = Layer([i16::MAX; HIDDEN]);
        let low = Layer([i16::MIN; HIDDEN]);
        let ones = Layer([1; HIDDEN]);
        assert_eq!(
            dot(&high.0, &ones.0),
            HIDDEN as i64 * i64::from(QA) * i64::from(QA)
        );
        assert_eq!(dot(&low.0, &ones.0), 0);
    }
}
