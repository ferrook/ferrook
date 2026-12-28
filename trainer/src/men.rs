// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Which part of the positions with so many men a training takes (`train
//! --men`). Games and searches hold many positions with few men, which are easy
//! to judge, and fewer from the middlegame, where a network errs most.
//! Stockfish's trainer draws its positions along such a curve, as do
//! PlentyChess's, Halogen's and Alexandria's recipes, bullet's advanced
//! example and the trainers of Caissa and Cinder.

use ferrook_core::rng::SplitMix64;

/// The part taken of the positions with 2 to 5 men, 6 to 9, and so on to 30
/// to 32: the numbers that share a stack of the network.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ByMen(pub [f32; 8]);

impl ByMen {
    /// Eight parts from 0 to 1, with commas between them.
    pub fn parse(words: &str) -> Option<ByMen> {
        let parts: Option<Vec<f32>> = words.split(',').map(|word| word.parse().ok()).collect();
        let parts: [f32; 8] = parts?.try_into().ok()?;
        let whole = parts.iter().all(|part| (0.0..=1.0).contains(part));
        whole.then_some(ByMen(parts))
    }

    /// Whether a position with `men` men is taken, as `rng` decides.
    pub fn takes(self, men: u32, rng: &mut SplitMix64) -> bool {
        let part = self.of(men);
        part >= 1.0 || ((rng.next_u64() >> 40) as f32) < part * (1 << 24) as f32
    }

    /// The part taken of positions that have so many `men`.
    pub fn part(self, men: &[u32]) -> f64 {
        let parts = men.iter().map(|&men| f64::from(self.of(men)));
        parts.sum::<f64>() / men.len().max(1) as f64
    }

    fn of(self, men: u32) -> f32 {
        self.0[(men.saturating_sub(2) as usize / 4).min(7)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_number_of_men_has_its_part() {
        let by_men = ByMen([0.0, 0.25, 0.5, 1.0, 1.0, 1.0, 1.0, 0.75]);
        let mut rng = SplitMix64::new(1);
        for (men, part) in [
            (2, 0.0),
            (5, 0.0),
            (6, 0.25),
            (13, 0.5),
            (14, 1.0),
            (29, 1.0),
            (30, 0.75),
            (32, 0.75),
        ] {
            let taken = (0..100_000).filter(|_| by_men.takes(men, &mut rng)).count();
            assert!((taken as f32 / 1e5 - part).abs() < 0.01, "{men}: {taken}");
        }
        assert_eq!(by_men.part(&[2, 10, 20, 32]), 0.5625);
        assert_eq!(ByMen::parse("0,0.25,0.5,1,1,1,1,0.75"), Some(by_men));
        for wrong in ["1,1,1", "0,0,0,0,0,0,0,2", "a,1,1,1,1,1,1,1", ""] {
            assert_eq!(ByMen::parse(wrong), None, "{wrong}");
        }
    }
}
