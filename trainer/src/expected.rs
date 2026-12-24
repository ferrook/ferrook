// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The result that a score lets a side expect, for positions that come
//! without a game: those of `binpack --tree`, which draws a result with that
//! mean, and those of `train --scored`, which trains on the expectation.
//!
//! Lc0's tools write an expected result q, from -1 to 1, as
//! 660.6 q / (1 - 0.9751875 q^10) centipawns, as the cards of the public data
//! sets say.

/// Twice the points a side can expect (0 to 2) by its score in centipawns,
/// for every score from 0 up: 1 + q, found by halving the interval.
pub fn doubled_points() -> Vec<f64> {
    (0..=i32::from(i16::MAX))
        .map(|score| {
            let (mut low, mut high) = (0.0f64, 1.0);
            for _ in 0..50 {
                let q = (low + high) / 2.0;
                if 660.6 * q / (1.0 - 0.975_187_5 * q.powi(10)) < f64::from(score) {
                    low = q;
                } else {
                    high = q;
                }
            }
            1.0 + (low + high) / 2.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn points_follow_the_formula() {
        let doubled = doubled_points();
        assert!((doubled[0] - 1.0).abs() < 1e-12);
        // 660.6 * 0.5 / (1 - 0.9751875 / 1024) = 330.6 centipawns.
        assert!((doubled[331] - 1.5).abs() < 0.001);
        assert!(doubled.is_sorted() && doubled[i16::MAX as usize] <= 2.0);
    }
}
