// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! One scale for the scores of two Lc0 networks.
//!
//! Many public sets of games and of positions from searches are scored by
//! Lc0's networks BT4 (BT4-tf13tune) or BT6 (BT6-1024x24x32h-swa-7000000),
//! both turned into centipawns by the same formula. Yet where BT6 says 35,
//! BT4 says 88 of the same positions, and 348 where BT6 says 400: BT6 sees
//! more draws near equality, and more wins beyond. A network trained on games
//! scored by one and on searched positions scored by the other would learn to
//! give equally good positions different evaluations. The two rank positions
//! almost alike (the correlation of what they expect is 0.98), so a curve
//! through the scores of equal rank brings BT6's to BT4's scale, as the
//! scores of two tests are equated (Kolen and Brennan, "Test Equating,
//! Scaling, and Linking").

use std::sync::LazyLock;

/// Scores of equal rank among the 9,458,559 positions to train on that both
/// have scored in the first 45 chunks of January 2024's games: (BT6, BT4).
/// The median of BT4's scores where BT6 has the first number is the same
/// within a few hundredths.
const EQUAL: [(i32, i32); 31] = [
    (0, 0),
    (1, 5),
    (2, 10),
    (3, 14),
    (5, 22),
    (8, 31),
    (12, 43),
    (18, 57),
    (25, 71),
    (35, 88),
    (50, 108),
    (70, 130),
    (100, 157),
    (140, 187),
    (200, 227),
    (280, 276),
    (400, 348),
    (560, 432),
    (800, 510),
    (1_100, 574),
    (1_500, 645),
    (2_000, 725),
    (2_700, 832),
    (3_500, 955),
    (5_000, 1_206),
    (7_000, 1_623),
    (10_000, 2_458),
    (15_000, 4_578),
    (20_000, 7_967),
    (25_000, 16_570),
    (32_767, 32_767),
];

/// BT4's score for each of BT6's from 0 on, straight lines between the pairs
/// above.
static CURVE: LazyLock<Vec<i16>> = LazyLock::new(|| {
    let mut curve = vec![0];
    for pair in EQUAL.windows(2) {
        let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
        curve.extend((x0 + 1..=x1).map(|x| {
            let rise = f64::from((x - x0) * (y1 - y0)) / f64::from(x1 - x0);
            (f64::from(y0) + rise).round() as i16
        }));
    }
    curve
});

/// `score`, given by BT6, on BT4's scale.
pub fn bt6_as_bt4(score: i16) -> i16 {
    let size = usize::from(score.unsigned_abs().min(i16::MAX.unsigned_abs()));
    CURVE[size] * score.signum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_curve_rises_and_goes_through_its_points() {
        assert_eq!(CURVE.len(), 1 << 15);
        assert!(CURVE.is_sorted());
        for (bt6, bt4) in EQUAL {
            assert_eq!(bt6_as_bt4(bt6 as i16), bt4 as i16);
            assert_eq!(bt6_as_bt4(-bt6 as i16), -bt4 as i16);
        }
        assert_eq!(bt6_as_bt4(30), 80, "half-way from 71 to 88, rounded");
    }
}
