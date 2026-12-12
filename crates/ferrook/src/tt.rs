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
//!
//! Several search threads share the table without locks (CPW, "Shared Hash
//! Table", lockless hashing). An entry is two words: the data (move, score,
//! depth and flags) and the key XORed with the data. Two threads writing the
//! same slot at once can leave one's data beside the other's check word;
//! the XOR then matches neither key, and the entry reads as a miss instead
//! of as wrong data. The words are atomics with relaxed ordering, which cost
//! no more than plain loads and stores.

use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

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

/// One slot: the packed entry, and the key XORed with it.
#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

/// An entry, unpacked from a slot's data word.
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

impl Entry {
    fn data(self) -> u64 {
        u64::from(self.best_move)
            | u64::from(self.score as u16) << 16
            | u64::from(self.depth) << 32
            | u64::from(self.flags) << 40
    }

    fn read(slot: &Slot) -> Entry {
        let data = slot.data.load(Relaxed);
        let check = slot.check.load(Relaxed);
        Entry {
            key: check ^ data,
            best_move: data as u16,
            score: (data >> 16) as u16 as i16,
            depth: (data >> 32) as u8,
            flags: (data >> 40) as u8,
        }
    }

    fn write(self, slot: &Slot) {
        let data = self.data();
        slot.data.store(data, Relaxed);
        slot.check.store(self.key ^ data, Relaxed);
    }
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
    slots: Vec<Slot>,
    generation: AtomicU8,
}

impl TranspositionTable {
    /// A table of `megabytes` MiB (at least one entry).
    pub fn new(megabytes: usize) -> TranspositionTable {
        let count = (megabytes.saturating_mul(1 << 20) / size_of::<Slot>()).max(1);
        TranspositionTable {
            slots: std::iter::repeat_with(Slot::default).take(count).collect(),
            generation: AtomicU8::new(0),
        }
    }

    /// Empties the table.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot.check.get_mut() = 0;
            *slot.data.get_mut() = 0;
        }
        *self.generation.get_mut() = 0;
    }

    /// Marks the start of a new search, so its entries can be told from
    /// older ones. Call it once per search, before its threads start.
    pub fn new_search(&self) {
        self.generation
            .store((self.generation.load(Relaxed) + 1) & 63, Relaxed);
    }

    fn slot(&self, key: u64) -> &Slot {
        &self.slots[((u128::from(key) * self.slots.len() as u128) >> 64) as usize]
    }

    /// The stored result for the position with `key`, probed `ply` plies
    /// from the root.
    pub fn probe(&self, key: u64, ply: usize) -> Option<Hit> {
        let entry = Entry::read(self.slot(key));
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
        &self,
        key: u64,
        best_move: Option<Move>,
        score: i32,
        depth: u8,
        bound: Bound,
        ply: usize,
    ) {
        let slot = self.slot(key);
        let old = Entry::read(slot);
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
        Entry {
            key,
            best_move,
            score: score_to_table(score, ply) as i16,
            depth,
            flags: bound_bits | self.generation.load(Relaxed) << 2,
        }
        .write(slot);
    }

    /// How full the table is, in thousandths, judged from its first
    /// thousand slots: those written during the current search.
    pub fn hashfull(&self) -> usize {
        let sample = &self.slots[..self.slots.len().min(1000)];
        let generation = self.generation.load(Relaxed);
        let current = sample
            .iter()
            .map(Entry::read)
            .filter(|entry| entry.flags & 3 != 0 && entry.flags >> 2 == generation)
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

const _: () = assert!(size_of::<Slot>() == 16);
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
        let table = TranspositionTable::new(1);
        table.store(42, None, MATE - 8, 10, Bound::Exact, 3);
        assert_eq!(table.probe(42, 1).unwrap().score, MATE - 6);
        table.store(43, None, -(MATE - 8), 10, Bound::Exact, 3);
        assert_eq!(table.probe(43, 1).unwrap().score, -(MATE - 6));
        table.store(44, None, 123, 10, Bound::Exact, 3);
        assert_eq!(table.probe(44, 9).unwrap().score, 123);
    }

    #[test]
    fn a_shallower_bound_does_not_replace_a_deeper_result() {
        let table = TranspositionTable::new(1);
        table.store(7, None, 50, 9, Bound::Lower, 0);
        table.store(7, None, 10, 3, Bound::Upper, 0);
        assert_eq!(table.probe(7, 0).unwrap().depth, 9);
        table.store(7, None, 20, 3, Bound::Exact, 0);
        assert_eq!(table.probe(7, 0).unwrap().depth, 3);
    }

    #[test]
    fn a_torn_entry_reads_as_a_miss() {
        // One thread's data beside another's check word, as two threads
        // writing the same slot at once can leave it: no key matches.
        let table = TranspositionTable::new(1);
        table.store(5, None, 100, 4, Bound::Exact, 0);
        let slot = table.slot(5);
        let other = Entry {
            key: 6,
            best_move: 0,
            score: -300,
            depth: 9,
            flags: 2,
        };
        slot.data.store(other.data(), Relaxed);
        assert!(table.probe(5, 0).is_none());
        assert!(table.probe(6, 0).is_none());
    }

    #[test]
    fn threads_sharing_the_table_never_read_another_positions_entry() {
        // Each key's score is a function of the key. Four threads store and
        // probe keys that all land in the same few slots: every hit must
        // carry its own key's score, whatever the interleaving.
        let table = TranspositionTable::new(0);
        let score = |key: u64| (key % 2_000) as i32 - 1_000;
        let rounds = if cfg!(debug_assertions) {
            20_000
        } else {
            400_000
        };
        std::thread::scope(|scope| {
            for thread in 0..4u64 {
                let table = &table;
                scope.spawn(move || {
                    let mut x = thread.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    for _ in 0..rounds {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        let key = x % 64 + 1;
                        table.store(key, None, score(key), 3, Bound::Exact, 0);
                        if let Some(hit) = table.probe(key ^ 1, 0) {
                            assert_eq!(hit.score, score(key ^ 1));
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn hashfull_counts_the_current_search() {
        let table = TranspositionTable::new(1);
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
