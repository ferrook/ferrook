// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Vector arithmetic for the evaluation network ([`crate::nnue`]): a hidden
//! layer updated for a move, and the output's sum of activations times
//! weights.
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

use crate::nnue::{HIDDEN, Layer, MAX_OUTPUT_WEIGHT, QA};

/// The largest output term in size: an activation (at most [`QA`]) times an
/// output weight (at most [`MAX_OUTPUT_WEIGHT`] in size), times the
/// activation again.
const MAX_TERM: i64 = QA as i64 * MAX_OUTPUT_WEIGHT as i64 * QA as i64;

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

/// [`update`] for `S` layers off and `A` on.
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

/// The sum over `layer` of `clamp(value, 0, QA)²` times the weight, exact.
///
/// The network's bounds keep an activation times an output weight within 16
/// bits, so the sum is computed as that product times the activation again:
/// the shape of the multiply-add that vector units do in one step.
#[inline]
pub fn dot(layer: &Layer, weights: &Layer) -> i64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    {
        avx512::dot(layer, weights)
    }
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        not(target_feature = "avx512bw")
    ))]
    {
        avx2::dot(layer, weights)
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        neon::dot(layer, weights)
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    {
        portable::dot(layer, weights)
    }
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
    use super::{HIDDEN, Layer, MAX_TERM, QA};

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

    /// See [`super::dot`]. The terms are added in 32 bits [`CHUNK`] at a
    /// time, and the chunks' sums in 64.
    pub fn dot(layer: &Layer, weights: &Layer) -> i64 {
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
}

/// AVX-512: 32 values a vector, sums of 16 lanes.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
#[allow(unsafe_code)]
mod avx512 {
    use core::arch::x86_64::*;

    use super::{HIDDEN, Layer, MAX_TERM, QA, UNROLL};

    const WIDTH: usize = 32;
    const _: () = assert!(HIDDEN.is_multiple_of(UNROLL * WIDTH));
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

    pub fn dot(layer: &Layer, weights: &Layer) -> i64 {
        let mut lanes = [[0i32; 16]; UNROLL];
        // SAFETY: as in `update`; VNNI's instruction is used only when the
        // build enables AVX512VNNI too. Each final store writes 16 lanes of
        // 32 bits into an array of exactly that.
        unsafe {
            let zero = _mm512_setzero_si512();
            let top = _mm512_set1_epi16(QA as i16);
            let mut sums = [_mm512_setzero_si512(); UNROLL];
            for i in (0..HIDDEN).step_by(UNROLL * WIDTH) {
                for (k, sum) in sums.iter_mut().enumerate() {
                    let at = i + k * WIDTH;
                    let value = _mm512_loadu_si512(layer.0.as_ptr().add(at).cast());
                    let weight = _mm512_loadu_si512(weights.0.as_ptr().add(at).cast());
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

    use super::{HIDDEN, Layer, MAX_TERM, QA, UNROLL};

    const WIDTH: usize = 16;
    const _: () = assert!(HIDDEN.is_multiple_of(UNROLL * WIDTH));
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

    pub fn dot(layer: &Layer, weights: &Layer) -> i64 {
        let mut lanes = [[0i32; 8]; UNROLL];
        // SAFETY: as in `update`; AVX-VNNI's instruction is used only when
        // the build enables `avxvnni` too. Each final store writes 8 lanes
        // of 32 bits into an array of exactly that.
        unsafe {
            let zero = _mm256_setzero_si256();
            let top = _mm256_set1_epi16(QA as i16);
            let mut sums = [_mm256_setzero_si256(); UNROLL];
            for i in (0..HIDDEN).step_by(UNROLL * WIDTH) {
                for (k, sum) in sums.iter_mut().enumerate() {
                    let at = i + k * WIDTH;
                    let value = _mm256_loadu_si256(layer.0.as_ptr().add(at).cast());
                    let weight = _mm256_loadu_si256(weights.0.as_ptr().add(at).cast());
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
}

/// NEON: 8 values a vector, sums of two vectors of 4 lanes each.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[allow(unsafe_code)]
mod neon {
    use core::arch::aarch64::*;

    use super::{HIDDEN, Layer, MAX_TERM, QA, UNROLL};

    const WIDTH: usize = 8;
    const _: () = assert!(HIDDEN.is_multiple_of(UNROLL * WIDTH));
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

    pub fn dot(layer: &Layer, weights: &Layer) -> i64 {
        // SAFETY: as in `update`.
        unsafe {
            let zero = vdupq_n_s16(0);
            let top = vdupq_n_s16(QA as i16);
            let mut low = [vdupq_n_s32(0); UNROLL];
            let mut high = [vdupq_n_s32(0); UNROLL];
            for i in (0..HIDDEN).step_by(UNROLL * WIDTH) {
                for k in 0..UNROLL {
                    let at = i + k * WIDTH;
                    let value = vld1q_s16(layer.0.as_ptr().add(at));
                    let weight = vld1q_s16(weights.0.as_ptr().add(at));
                    let activation = vminq_s16(vmaxq_s16(value, zero), top);
                    let product = vmulq_s16(activation, weight);
                    low[k] = vmlal_s16(low[k], vget_low_s16(product), vget_low_s16(activation));
                    high[k] = vmlal_high_s16(high[k], product, activation);
                }
            }
            low.iter().chain(&high).map(|&sum| vaddlvq_s32(sum)).sum()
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
    fn sums_match_the_portable_version() {
        let mut rng = SplitMix64::new(2);
        for round in 0..2_000 {
            let values = if round % 2 == 0 { any } else { near_activation };
            let layer_ = layer(&mut rng, values);
            let weights = layer(&mut rng, output_weight);
            assert_eq!(dot(&layer_, &weights), portable::dot(&layer_, &weights));
        }
    }

    #[test]
    fn the_extreme_sums_are_exact() {
        let top = Layer([QA as i16; HIDDEN]);
        for weight in [MAX_OUTPUT_WEIGHT as i16, -(MAX_OUTPUT_WEIGHT as i16)] {
            let weights = Layer([weight; HIDDEN]);
            let expected = HIDDEN as i64 * MAX_TERM * i64::from(weight.signum());
            assert_eq!(dot(&top, &weights), expected);
            assert_eq!(portable::dot(&top, &weights), expected);
        }
        // Values above the activation's ceiling or below zero clamp.
        let high = Layer([i16::MAX; HIDDEN]);
        let low = Layer([i16::MIN; HIDDEN]);
        let ones = Layer([1; HIDDEN]);
        assert_eq!(
            dot(&high, &ones),
            HIDDEN as i64 * i64::from(QA) * i64::from(QA)
        );
        assert_eq!(dot(&low, &ones), 0);
    }
}
