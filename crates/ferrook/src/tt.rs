// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The transposition table: results of earlier searches, keyed by Zobrist
//! key (CPW, "Transposition Table").
//!
//! One 16-byte entry per slot. The slot comes from the key by a
//! multiply-high, which maps keys evenly onto any number of slots, so the
//! table can use all the memory it is given. A new result replaces the slot's
//! entry, except that a shallower result for the same position does not
//! replace a deeper one unless it is exact. Mate scores are stored relative to
//! the node rather than the root, so that they stay right when the same
//! position is reached at another distance from the root.

use ferrook_core::Move;

use crate::search::{MATE_BOUND, MAX_PLY};

/// What a stored score says about the true value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// The true value.
    Exact,
    /// At least this value: the search failed high.
    Lower,
    /// At most this value: the search failed low.
    Upper,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    key: u64,
    best_move: u16,
    score: i16,
    depth: u8,
    /// The bound in the low two bits (0 marks an empty slot), the search
    /// generation in the other six.
    flags: u8,
}

/// A hit: what an earlier search stored for this position.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// The best move found, if any. It may be illegal here after a key
    /// collision, so check it against the legal moves.
    pub best_move: Option<Move>,
    /// The score, relative to the probing node.
    pub score: i32,
    pub depth: u8,
    pub bound: Bound,
}

pub struct TranspositionTable {
    entries: Vec<Entry>,
    generation: u8,
}

impl TranspositionTable {
    /// A table of `megabytes` MiB (at least one entry).
    pub fn new(megabytes: usize) -> TranspositionTable {
        let count = (megabytes.saturating_mul(1 << 20) / size_of::<Entry>()).max(1);
        TranspositionTable {
            entries: vec![Entry::default(); count],
            generation: 0,
        }
    }

    /// Empties the table.
    pub fn clear(&mut self) {
        self.entries.fill(Entry::default());
        self.generation = 0;
    }

    /// Marks the start of a new search, so its entries can be told from
    /// older ones.
    pub fn new_search(&mut self) {
        self.generation = (self.generation + 1) & 63;
    }

    fn slot(&self, key: u64) -> usize {
        ((u128::from(key) * self.entries.len() as u128) >> 64) as usize
    }

    /// The stored result for the position with `key`, probed `ply` plies
    /// from the root.
    pub fn probe(&self, key: u64, ply: usize) -> Option<Hit> {
        let entry = self.entries[self.slot(key)];
        if entry.key != key || entry.flags & 3 == 0 {
            return None;
        }
        let bound = match entry.flags & 3 {
            1 => Bound::Exact,
            2 => Bound::Lower,
            _ => Bound::Upper,
        };
        Some(Hit {
            best_move: (entry.best_move != 0).then(|| Move::from_bits(entry.best_move)),
            score: score_from_table(i32::from(entry.score), ply),
            depth: entry.depth,
            bound,
        })
    }

    /// Stores a search result for the position with `key`, searched `ply`
    /// plies from the root.
    pub fn store(
        &mut self,
        key: u64,
        best_move: Option<Move>,
        score: i32,
        depth: u8,
        bound: Bound,
        ply: usize,
    ) {
        let slot = self.slot(key);
        let old = self.entries[slot];
        if old.key == key && old.flags & 3 != 0 && depth < old.depth && bound != Bound::Exact {
            return;
        }
        let bound_bits = match bound {
            Bound::Exact => 1,
            Bound::Lower => 2,
            Bound::Upper => 3,
        };
        // Keep the old move when this search found none for the position.
        let best_move = match best_move {
            Some(mv) => mv.to_bits(),
            None if old.key == key => old.best_move,
            None => 0,
        };
        self.entries[slot] = Entry {
            key,
            best_move,
            score: score_to_table(score, ply) as i16,
            depth,
            flags: bound_bits | self.generation << 2,
        };
    }

    /// How full the table is, in thousandths, judged from its first
    /// thousand slots: those written during the current search.
    pub fn hashfull(&self) -> usize {
        let sample = &self.entries[..self.entries.len().min(1000)];
        let current = sample
            .iter()
            .filter(|entry| entry.flags & 3 != 0 && entry.flags >> 2 == self.generation)
            .count();
        current * 1000 / sample.len()
    }
}

/// A mate score counts plies from the root; stored, it counts them from the
/// node, so add the node's ply to mates found and subtract it from mates
/// suffered.
fn score_to_table(score: i32, ply: usize) -> i32 {
    let ply = ply as i32;
    if score >= MATE_BOUND {
        score + ply
    } else if score <= -MATE_BOUND {
        score - ply
    } else {
        score
    }
}

fn score_from_table(score: i32, ply: usize) -> i32 {
    let ply = ply as i32;
    if score >= MATE_BOUND {
        score - ply
    } else if score <= -MATE_BOUND {
        score + ply
    } else {
        score
    }
}

const _: () = assert!(size_of::<Entry>() == 16);
const _: () = assert!(MAX_PLY < 256);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::MATE;
    use ferrook_core::Position;

    #[test]
    fn stores_and_finds_a_result() {
        let mut table = TranspositionTable::new(1);
        let position = Position::startpos();
        let mv = position.parse_move("e2e4").unwrap();
        assert!(table.probe(position.key(), 0).is_none());
        table.store(position.key(), Some(mv), 35, 7, Bound::Exact, 0);
        let hit = table.probe(position.key(), 0).unwrap();
        assert_eq!(hit.best_move, Some(mv));
        assert_eq!((hit.score, hit.depth, hit.bound), (35, 7, Bound::Exact));
        assert!(table.probe(position.key() ^ 1, 0).is_none());
        table.clear();
        assert!(table.probe(position.key(), 0).is_none());
    }

    #[test]
    fn mate_scores_move_with_the_node() {
        // Mate in 5 plies from a node at ply 3 is mate in 8 from the root;
        // reached again at ply 1, it is mate in 6.
        let mut table = TranspositionTable::new(1);
        table.store(42, None, MATE - 8, 10, Bound::Exact, 3);
        assert_eq!(table.probe(42, 1).unwrap().score, MATE - 6);
        table.store(43, None, -(MATE - 8), 10, Bound::Exact, 3);
        assert_eq!(table.probe(43, 1).unwrap().score, -(MATE - 6));
        table.store(44, None, 123, 10, Bound::Exact, 3);
        assert_eq!(table.probe(44, 9).unwrap().score, 123);
    }

    #[test]
    fn a_shallower_bound_does_not_replace_a_deeper_result() {
        let mut table = TranspositionTable::new(1);
        table.store(7, None, 50, 9, Bound::Lower, 0);
        table.store(7, None, 10, 3, Bound::Upper, 0);
        assert_eq!(table.probe(7, 0).unwrap().depth, 9);
        table.store(7, None, 20, 3, Bound::Exact, 0);
        assert_eq!(table.probe(7, 0).unwrap().depth, 3);
    }

    #[test]
    fn hashfull_counts_the_current_search() {
        let mut table = TranspositionTable::new(1);
        assert_eq!(table.hashfull(), 0);
        for key in 0..100_000u64 {
            table.store(
                key.wrapping_mul(0x9E37_79B9_7F4A_7C15),
                None,
                0,
                1,
                Bound::Exact,
                0,
            );
        }
        assert!(table.hashfull() > 500);
        table.new_search();
        assert_eq!(table.hashfull(), 0);
    }
}
