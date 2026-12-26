// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Positions drawn from those that a search evaluates.
//!
//! The positions of a game follow good moves only. A search also asks the
//! network about positions after moves nobody would play, and by far most of
//! what it asks about is of that kind, so `ferrook datagen --searched` makes
//! training data of them too. How many a search will evaluate is not known
//! while it runs: a reservoir (Knuth, The Art of Computer Programming,
//! volume 2, section 3.4.2, algorithm R) keeps each with the same chance.

use ferrook_core::Position;
use ferrook_core::rng::SplitMix64;

/// `room` of the positions offered so far, or all while they are fewer, each
/// as likely to be among them as any other.
pub struct Sample {
    room: usize,
    offered: u64,
    rng: SplitMix64,
    kept: Vec<Position>,
}

impl Sample {
    pub fn new(room: usize, seed: u64) -> Sample {
        Sample {
            room,
            offered: 0,
            rng: SplitMix64::new(seed),
            kept: Vec::with_capacity(room),
        }
    }

    #[cold]
    pub fn offer(&mut self, position: &Position) {
        self.offered += 1;
        if self.kept.len() < self.room {
            self.kept.push(position.clone());
            return;
        }
        // The nth position gets one of the places with the chance room/n.
        let place = self.rng.below(self.offered) as usize;
        if let Some(old) = self.kept.get_mut(place) {
            old.clone_from(position);
        }
    }

    pub fn into_kept(self) -> Vec<Position> {
        self.kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_position_is_as_likely_as_any_other() {
        // Twelve positions after one move each, three places.
        let start = Position::startpos();
        let positions: Vec<Position> = start.legal_moves()[..12]
            .iter()
            .map(|&mv| {
                let mut position = start.clone();
                position.play(mv);
                position
            })
            .collect();
        let samples = 20_000;
        let mut kept = [0u32; 12];
        for seed in 0..samples {
            let mut sample = Sample::new(3, seed);
            for position in &positions {
                sample.offer(position);
            }
            let sample = sample.into_kept();
            assert_eq!(sample.len(), 3);
            for (count, position) in kept.iter_mut().zip(&positions) {
                *count += sample.iter().filter(|p| p.key() == position.key()).count() as u32;
            }
        }
        // Each is kept a quarter of the time: 5,000 times, with a standard
        // deviation of 61.
        for count in kept {
            assert!((4_700..5_300).contains(&count), "{kept:?}");
        }
    }

    #[test]
    fn few_positions_are_all_kept() {
        let mut sample = Sample::new(3, 1);
        sample.offer(&Position::startpos());
        assert_eq!(sample.into_kept().len(), 1);
        assert!(Sample::new(3, 1).into_kept().is_empty());
    }
}
