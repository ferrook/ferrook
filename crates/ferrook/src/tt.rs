// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The transposition table: results of earlier searches, keyed by Zobrist
//! key (CPW, "Transposition Table").
//!
//! One 16-byte entry per slot. The slot comes from the key by a
//! multiply-high, which maps keys evenly onto any number of slots, so the
//! table can use all the memory it is given. A new result replaces the slot's
//! entry, with two exceptions. A much deeper result of the current search for
//! the same position stays, unless the new one is exact; one a few plies
//! deeper goes, as it answered an earlier question, with another window. And
//! a quiescence search's result, at depth 0, replaces no deeper one of the
//! current search, whatever its position: there are many times more of them,
//! and each saves little. Mate scores are stored relative to the node rather
//! than the root, so that they stay right when the same position is reached
//! at another distance from the root. An entry also keeps the position's
//! static evaluation, so that a position met again needs no second one.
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

use crate::memory::Pages;
use crate::search::{MATE, MATE_BOUND, MAX_PLY};
use crate::tune;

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
    /// The bound in the low two bits (0 marks an empty slot), whether the
    /// position has been on the principal variation in the third, the search
    /// generation in the other five.
    flags: u8,
    /// The static evaluation, or [`NO_EVAL`].
    eval: i16,
}

/// Marks an entry without a static evaluation, for a position in check.
const NO_EVAL: i16 = i16::MIN;

impl Entry {
    fn data(self) -> u64 {
        u64::from(self.best_move)
            | u64::from(self.score as u16) << 16
            | u64::from(self.depth) << 32
            | u64::from(self.flags) << 40
            | u64::from(self.eval as u16) << 48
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
            eval: (data >> 48) as u16 as i16,
        }
    }

    fn write(self, slot: &Slot) {
        let data = self.data();
        slot.data.store(data, Relaxed);
        slot.check.store(self.key ^ data, Relaxed);
    }
}

/// What a search found for a position: [`TranspositionTable::store`] takes it
/// and [`TranspositionTable::probe`] gives it back.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// The best move found, if any. From a probe, it may be illegal here after
    /// a key collision, so check it against the legal moves.
    pub best_move: Option<Move>,
    /// The score, relative to the storing or probing node.
    pub score: i32,
    /// The depth searched: 0 for a quiescence search.
    pub depth: u8,
    pub bound: Bound,
    /// The network's evaluation of the position, before any correction, or
    /// `None` if it is in check.
    pub eval: Option<i32>,
    /// Whether the position is on the principal variation, or was in an earlier
    /// search that the table remembers.
    pub was_pv: bool,
}

impl Hit {
    /// Whether a search has given the entry a score, or it holds only the
    /// network's evaluation ([`TranspositionTable::store_eval`]).
    pub fn has_score(&self) -> bool {
        self.score <= MATE
    }

    /// Whether the score settles a search with the window from `alpha` to
    /// `beta`: it fails high or low there. An exact score inside the window
    /// does not count: it would put the node on the principal variation, and
    /// the table does not hold the moves that follow.
    pub fn fails(&self, alpha: i32, beta: i32) -> bool {
        match self.bound {
            Bound::Exact => self.score <= alpha || self.score >= beta,
            Bound::Lower => self.score >= beta,
            Bound::Upper => self.score <= alpha,
        }
    }

    /// The static evaluation `eval`, or the score in its place where a search
    /// knows better: where the score's bound puts the true value beyond
    /// `eval`. A mate score is left out, as pruning margins mean nothing to
    /// it.
    pub fn refine(&self, eval: i32) -> i32 {
        let better = match self.bound {
            Bound::Exact => true,
            Bound::Lower => self.score > eval,
            Bound::Upper => self.score < eval,
        };
        if better && self.score.abs() < MATE_BOUND {
            self.score
        } else {
            eval
        }
    }
}

pub struct TranspositionTable {
    slots: Pages<Slot>,
    generation: AtomicU8,
}

impl TranspositionTable {
    /// A table of `megabytes` MiB (at least one entry).
    pub fn new(megabytes: usize) -> TranspositionTable {
        let count = (megabytes.saturating_mul(1 << 20) / size_of::<Slot>()).max(1);
        TranspositionTable {
            slots: Pages::new(count, Slot::default),
            generation: AtomicU8::new(0),
        }
    }

    /// Empties the table.
    pub fn clear(&mut self) {
        for slot in self.slots.iter_mut() {
            *slot.check.get_mut() = 0;
            *slot.data.get_mut() = 0;
        }
        *self.generation.get_mut() = 0;
    }

    /// Marks the start of a new search, so its entries can be told from
    /// older ones. Call it once per search, before its threads start.
    pub fn new_search(&self) {
        self.generation
            .store((self.generation.load(Relaxed) + 1) & 31, Relaxed);
    }

    fn slot(&self, key: u64) -> &Slot {
        &self.slots[((u128::from(key) * self.slots.len() as u128) >> 64) as usize]
    }

    /// Asks the processor to bring the entry for `key` into its caches, so
    /// that a probe soon after waits less for memory: as Peter Österlund
    /// describes in "Speculative prefetch" (TalkChess, 28 September 2014),
    /// though he asks earlier still, before the move is known to be legal.
    /// Only a hint: no result depends on it.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        crate::simd::prefetch(std::ptr::from_ref(self.slot(key)).cast());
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
            eval: (entry.eval != NO_EVAL).then(|| i32::from(entry.eval)),
            was_pv: entry.flags & 4 != 0,
        })
    }

    /// Stores the network's evaluation of the position with `key`, of which
    /// the table holds nothing, before anything is known about its score: as
    /// an upper bound above every score, which no window fails on and no
    /// evaluation is refined by (see [`Hit::has_score`]).
    pub fn store_eval(&self, key: u64, eval: i32, was_pv: bool) {
        let found = Hit {
            best_move: None,
            score: i32::from(i16::MAX),
            depth: 0,
            bound: Bound::Upper,
            eval: Some(eval),
            was_pv,
        };
        self.store(key, 0, found);
    }

    /// Stores what a search `ply` plies from the root found for the position
    /// with `key`.
    pub fn store(&self, key: u64, ply: usize, found: Hit) {
        let slot = self.slot(key);
        let old = Entry::read(slot);
        let generation = self.generation.load(Relaxed);
        if old.flags & 3 != 0 && found.depth < old.depth {
            let same = old.key == key;
            let current = old.flags >> 3 == generation;
            let keeps = if found.depth == 0 {
                same || current
            } else {
                same && current
                    && found.bound != Bound::Exact
                    && i32::from(found.depth) + tune::table_keep() < i32::from(old.depth)
            };
            if keeps {
                return;
            }
        }
        let bound_bits = match found.bound {
            Bound::Exact => 1,
            Bound::Lower => 2,
            Bound::Upper => 3,
        };
        // Keep the old move when this search found none for the position.
        let best_move = match found.best_move {
            Some(mv) => mv.to_bits(),
            None if old.key == key => old.best_move,
            None => 0,
        };
        Entry {
            key,
            best_move,
            score: score_to_table(found.score, ply) as i16,
            depth: found.depth,
            flags: bound_bits | u8::from(found.was_pv) << 2 | generation << 3,
            eval: found.eval.map_or(NO_EVAL, |eval| eval as i16),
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
            .filter(|entry| entry.flags & 3 != 0 && entry.flags >> 3 == generation)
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
    use ferrook_core::Position;

    fn found(best_move: Option<Move>, score: i32, depth: u8, bound: Bound) -> Hit {
        Hit {
            best_move,
            score,
            depth,
            bound,
            eval: None,
            was_pv: false,
        }
    }

    #[test]
    fn stores_and_finds_a_result() {
        let mut table = TranspositionTable::new(1);
        let position = Position::startpos();
        let mv = position.parse_move("e2e4").unwrap();
        assert!(table.probe(position.key(), 0).is_none());
        table.store(position.key(), 0, found(Some(mv), 35, 7, Bound::Exact));
        let hit = table.probe(position.key(), 0).unwrap();
        assert_eq!(hit.best_move, Some(mv));
        assert_eq!((hit.score, hit.depth, hit.bound), (35, 7, Bound::Exact));
        assert_eq!(hit.eval, None);
        for eval in [0, -1, 1, 31_000, -31_000] {
            let eval = Some(eval);
            let hit = Hit { eval, ..hit };
            table.store(position.key(), 0, hit);
            assert_eq!(table.probe(position.key(), 0).unwrap().eval, eval);
        }
        assert!(table.probe(position.key() ^ 1, 0).is_none());
        table.clear();
        assert!(table.probe(position.key(), 0).is_none());
    }

    #[test]
    fn a_stored_evaluation_says_nothing_about_the_score() {
        let table = TranspositionTable::new(1);
        table.new_search();
        table.store_eval(7, -35, true);
        for ply in [0, MAX_PLY - 1] {
            let hit = table.probe(7, ply).unwrap();
            assert_eq!((hit.eval, hit.best_move), (Some(-35), None));
            assert!(hit.was_pv && !hit.has_score());
            for alpha in [-MATE - 1, -36, 0, MATE] {
                assert!(!hit.fails(alpha, alpha + 1), "{alpha}");
            }
            for eval in [-31_000, -35, 0, 31_000] {
                assert_eq!(hit.refine(eval), eval);
            }
        }
        // Any search of the position takes its place, a quiescence search
        // too; a result of another position in this search does not make way.
        table.store(7, 0, found(None, 12, 0, Bound::Lower));
        let hit = table.probe(7, 0).unwrap();
        assert!(hit.has_score() && hit.fails(11, 12));
        table.store(8, 0, found(None, 50, 1, Bound::Exact));
        let same_slot =
            (0..).find(|key| std::ptr::eq(table.slot(*key), table.slot(8)) && *key != 8);
        table.store_eval(same_slot.unwrap(), 3, false);
        assert_eq!(table.probe(8, 0).unwrap().score, 50);
        // Every score a search can store counts as one.
        for score in [-MATE, -1, 0, MATE] {
            table.store(9, 0, found(None, score, 3, Bound::Exact));
            assert!(table.probe(9, 0).unwrap().has_score(), "{score}");
        }
    }

    #[test]
    fn mate_scores_move_with_the_node() {
        // Mate in 5 plies from a node at ply 3 is mate in 8 from the root;
        // reached again at ply 1, it is mate in 6.
        let table = TranspositionTable::new(1);
        table.store(42, 3, found(None, MATE - 8, 10, Bound::Exact));
        assert_eq!(table.probe(42, 1).unwrap().score, MATE - 6);
        table.store(43, 3, found(None, -(MATE - 8), 10, Bound::Exact));
        assert_eq!(table.probe(43, 1).unwrap().score, -(MATE - 6));
        table.store(44, 3, found(None, 123, 10, Bound::Exact));
        assert_eq!(table.probe(44, 9).unwrap().score, 123);
    }

    #[test]
    fn a_score_refines_an_evaluation_its_bound_puts_aside() {
        let hit = |bound| found(None, 20, 3, bound);
        assert_eq!(
            (hit(Bound::Lower).refine(10), hit(Bound::Lower).refine(30)),
            (20, 30)
        );
        assert_eq!(
            (hit(Bound::Upper).refine(10), hit(Bound::Upper).refine(30)),
            (10, 20)
        );
        assert_eq!(
            (hit(Bound::Exact).refine(10), hit(Bound::Exact).refine(30)),
            (20, 20)
        );
        assert_eq!(found(None, MATE - 8, 3, Bound::Exact).refine(30), 30);
    }

    #[test]
    fn a_much_shallower_bound_does_not_replace_a_result_of_the_same_search() {
        let table = TranspositionTable::new(1);
        table.new_search();
        let near = 20 - tune::table_keep() as u8;
        table.store(7, 0, found(None, 50, 20, Bound::Lower));
        table.store(7, 0, found(None, 10, near - 1, Bound::Upper));
        assert_eq!(table.probe(7, 0).unwrap().depth, 20);
        // One a few plies shallower does, and an exact result.
        table.store(7, 0, found(None, 10, near, Bound::Upper));
        assert_eq!(table.probe(7, 0).unwrap().depth, near);
        table.store(7, 0, found(None, 20, 1, Bound::Exact));
        assert_eq!(table.probe(7, 0).unwrap().depth, 1);
        // The next search's replaces a result however deep.
        table.store(7, 0, found(None, 50, 20, Bound::Lower));
        table.new_search();
        table.store(7, 0, found(None, 10, 1, Bound::Upper));
        assert_eq!(table.probe(7, 0).unwrap().depth, 1);
    }

    #[test]
    fn a_quiescence_result_replaces_no_deeper_one_of_the_same_search() {
        // One slot for every key.
        let table = TranspositionTable::new(0);
        table.new_search();
        table.store(7, 0, found(None, 50, 4, Bound::Lower));
        // Not for the same position, even exact, nor for another one.
        table.store(7, 0, found(None, 10, 0, Bound::Exact));
        assert_eq!(table.probe(7, 0).unwrap().depth, 4);
        table.store(8, 0, found(None, 10, 0, Bound::Exact));
        assert!(table.probe(8, 0).is_none());
        // A later search's replaces another position's, not the same one's.
        table.new_search();
        table.store(7, 0, found(None, 10, 0, Bound::Exact));
        assert_eq!(table.probe(7, 0).unwrap().depth, 4);
        table.store(8, 0, found(None, 10, 0, Bound::Exact));
        assert_eq!(table.probe(8, 0).unwrap().depth, 0);
        // The main search's replaces a quiescence search's, and another
        // position's whatever its depth.
        table.store(7, 0, found(None, 50, 9, Bound::Lower));
        table.store(8, 0, found(None, 10, 1, Bound::Upper));
        assert_eq!(table.probe(8, 0).unwrap().depth, 1);
    }

    #[test]
    fn a_score_settles_only_a_window_it_fails() {
        let hit = |bound| found(None, 20, 3, bound);
        assert!(hit(Bound::Lower).fails(10, 20) && !hit(Bound::Lower).fails(20, 21));
        assert!(hit(Bound::Upper).fails(20, 21) && !hit(Bound::Upper).fails(19, 20));
        assert!(hit(Bound::Exact).fails(20, 30) && hit(Bound::Exact).fails(10, 20));
        assert!(!hit(Bound::Exact).fails(10, 30));
    }

    #[test]
    fn a_torn_entry_reads_as_a_miss() {
        // One thread's data beside another's check word, as two threads
        // writing the same slot at once can leave it: no key matches.
        let table = TranspositionTable::new(1);
        table.store(5, 0, found(None, 100, 4, Bound::Exact));
        let slot = table.slot(5);
        let other = Entry {
            key: 6,
            best_move: 0,
            score: -300,
            depth: 9,
            flags: 2,
            eval: 0,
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
                        table.store(key, 0, found(None, score(key), 3, Bound::Exact));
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
                0,
                found(None, 0, 1, Bound::Exact),
            );
        }
        assert!(table.hashfull() > 500);
        table.new_search();
        assert_eq!(table.hashfull(), 0);
    }
}
