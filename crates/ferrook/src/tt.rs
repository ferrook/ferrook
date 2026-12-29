// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The transposition table: results of earlier searches, keyed by Zobrist
//! key (CPW, "Transposition Table").
//!
//! Six entries of ten bytes share a bucket of 64 bytes, which a processor
//! loads at once (CPW, "Transposition Table", section "Bucket Systems"). The
//! bucket comes from the key's high bits by a multiply-high, which maps keys
//! evenly onto any number of buckets, so the table can use all the memory it
//! is given. Of the key an entry keeps the low 16 bits. So about one probe in
//! ten thousand finds another position's entry, which the search survives: it
//! checks that a move from the table is legal, and one wrong score among so
//! many changes hardly anything.
//!
//! A new result of a position the bucket holds takes that entry's place, with
//! two exceptions. A much deeper result of the current search stays, unless
//! the new one is exact; one a few plies deeper goes, as it answered an
//! earlier question, with another window. And a quiescence search's result, at
//! depth 0, replaces only an entry of few plies or of an earlier search, and
//! none at all if it is exact or a mere evaluation (the depths and the ages as
//! in Stockfish). A position new to the bucket takes the place of the entry
//! worth least, by its depth and by how many searches ago it was written. There
//! are many times more results of the quiescence search than others, so they
//! mostly replace each other. Mate scores are stored relative to the node rather
//! than the root, so that they stay right when the same position is reached at
//! another distance from the root. An entry also keeps the position's static
//! evaluation, so that a position met again needs no second one.
//!
//! Several search threads share the table without locks (CPW, "Shared Hash
//! Table"). An entry's data (move, score, depth, flags and evaluation) is one
//! atomic word, so a thread reads it as another wrote it, never a mixture. Two
//! threads writing the same place at once can leave one's data beside the
//! other's part of the key, but that is far rarer than two keys with the same
//! 16 bits. The atomics' ordering is relaxed, which costs no more than plain
//! loads and stores.

use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU64, Ordering::Relaxed};

use ferrook_core::Move;

use crate::memory::{Backing, Pages, in_parts};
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

/// How many entries share a bucket.
const PLACES: usize = 6;

/// Six entries: their packed data, and the low 16 bits of their keys.
#[derive(Default)]
#[repr(align(64))]
struct Bucket {
    data: [AtomicU64; PLACES],
    keys: [AtomicU16; PLACES],
}

/// An entry's data, unpacked.
#[derive(Clone, Copy, Default)]
struct Entry {
    best_move: u16,
    score: i16,
    depth: u8,
    /// The bound in the low two bits (0 marks an empty place), whether the
    /// position has been on the principal variation in the third, the search
    /// generation in the other five.
    flags: u8,
    /// The static evaluation, or [`NO_EVAL`].
    eval: i16,
}

/// Marks an entry without a static evaluation, for a position in check.
const NO_EVAL: i16 = i16::MIN;

impl Entry {
    fn pack(self) -> u64 {
        u64::from(self.best_move)
            | u64::from(self.score as u16) << 16
            | u64::from(self.depth) << 32
            | u64::from(self.flags) << 40
            | u64::from(self.eval as u16) << 48
    }

    fn unpack(data: u64) -> Entry {
        Entry {
            best_move: data as u16,
            score: (data >> 16) as u16 as i16,
            depth: (data >> 32) as u8,
            flags: (data >> 40) as u8,
            eval: (data >> 48) as u16 as i16,
        }
    }

    fn is_empty(self) -> bool {
        self.flags & 3 == 0
    }

    /// How many searches ago the entry was written, at search `generation`.
    fn age(self, generation: u8) -> u8 {
        generation.wrapping_sub(self.flags >> 3) & 31
    }

    /// What the entry is worth keeping for: the deeper and the newer, the more.
    fn worth(self, generation: u8) -> i32 {
        if self.is_empty() {
            i32::MIN
        } else {
            i32::from(self.depth) - tune::table_age() * i32::from(self.age(generation))
        }
    }
}

impl Bucket {
    /// The place that holds the position with `key`, if any, and its entry.
    #[inline]
    fn find(&self, key: u64) -> Option<(usize, Entry)> {
        (0..PLACES)
            .filter(|&place| self.keys[place].load(Relaxed) == key as u16)
            .map(|place| (place, Entry::unpack(self.data[place].load(Relaxed))))
            .find(|(_, entry)| !entry.is_empty())
    }

    fn entries(&self) -> impl Iterator<Item = Entry> {
        self.data
            .iter()
            .map(|data| Entry::unpack(data.load(Relaxed)))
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

    /// The entry of a position `ply` plies from the root and `clock` plies
    /// after the last capture or pawn move, without its score if that is a mate
    /// which cannot come before the fifty-move rule makes the game a draw. The
    /// table knows nothing of the counter, and claims of far mates can rest on
    /// one another in a circle, each a little farther than the one before (CPW,
    /// "Graph History Interaction"), while the game makes no progress. A mate
    /// with the hundredth ply still counts. The idea is Stockfish's (since
    /// November 2019), which lowers such a score to just below the wins, as
    /// Caissa, Reckless, PlentyChess, Viridithas, Stormphrax and Cinder do,
    /// too.
    pub fn believed(mut self, clock: u16, ply: usize) -> Hit {
        let plies = MATE - self.score.abs() - ply as i32;
        if self.score.abs() >= MATE_BOUND && plies > 100 - i32::from(clock) {
            self.score = i32::from(i16::MAX);
            self.depth = 0;
            self.bound = Bound::Upper;
        }
        self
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
    buckets: Pages<Bucket>,
    generation: AtomicU8,
}

impl TranspositionTable {
    /// A table of `megabytes` MiB (at least one bucket).
    pub fn new(megabytes: usize) -> TranspositionTable {
        TranspositionTable::try_new(megabytes).expect("there is memory for the table")
    }

    /// The same, or `None` if the system has no memory for it.
    pub fn try_new(megabytes: usize) -> Option<TranspositionTable> {
        let count = (megabytes.saturating_mul(1 << 20) / size_of::<Bucket>()).max(1);
        Some(TranspositionTable {
            buckets: Pages::try_new(count, Bucket::default)?,
            generation: AtomicU8::new(0),
        })
    }

    /// See [`Pages::backing`].
    pub fn backing(&self) -> Backing {
        self.buckets.backing()
    }

    /// Empties the table.
    pub fn clear(&mut self) {
        in_parts(&mut self.buckets, |buckets| {
            for data in buckets.iter_mut().flat_map(|bucket| &mut bucket.data) {
                *data.get_mut() = 0;
            }
        });
        *self.generation.get_mut() = 0;
    }

    /// Marks the start of a new search, so its entries can be told from
    /// older ones. Call it once per search, before its threads start.
    pub fn new_search(&self) {
        self.generation
            .store((self.generation.load(Relaxed) + 1) & 31, Relaxed);
    }

    fn bucket(&self, key: u64) -> &Bucket {
        &self.buckets[((u128::from(key) * self.buckets.len() as u128) >> 64) as usize]
    }

    /// Asks the processor to bring the bucket for `key` into its caches, so
    /// that a probe soon after waits less for memory: as Peter Österlund
    /// describes in "Speculative prefetch" (TalkChess, 28 September 2014),
    /// and as Texel, Stockfish and many others do. The search asks before it
    /// makes a move, by the key that the position will most likely have, and
    /// once more when the key is known, as castling, promotions and en passant
    /// change more than the first guess counts. Only a hint: no result depends
    /// on it.
    #[inline]
    pub fn prefetch(&self, key: u64) {
        crate::simd::prefetch(std::ptr::from_ref(self.bucket(key)).cast());
    }

    /// The stored result for the position with `key`, probed `ply` plies
    /// from the root.
    pub fn probe(&self, key: u64, ply: usize) -> Option<Hit> {
        let (_, entry) = self.bucket(key).find(key)?;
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

    /// Makes the entry of the position with `key` a ply shallower.
    pub fn weaken(&self, key: u64) {
        let bucket = self.bucket(key);
        if let Some((place, mut entry)) = bucket.find(key)
            && entry.depth > 1
        {
            entry.depth -= 1;
            bucket.data[place].store(entry.pack(), Relaxed);
        }
    }

    /// Stores what a search `ply` plies from the root found for the position
    /// with `key`.
    pub fn store(&self, key: u64, ply: usize, found: Hit) {
        let bucket = self.bucket(key);
        let generation = self.generation.load(Relaxed);
        let old = bucket.find(key);
        if let Some((_, old)) = old
            && found.depth < old.depth
            && if found.depth == 0 {
                // What gives way of quiescence: exact results, which come from
                // the principal variation and would wipe out its deep entries,
                // what has no score, and all beside an entry of this search that
                // is more than three plies deep.
                found.bound == Bound::Exact
                    || found.score == i32::from(i16::MAX)
                    || old.depth > 3 && old.age(generation) == 0
            } else {
                // Where the node is marked, the old entry must be deeper still.
                let further = tune::table_keep() + 2 * i32::from(found.was_pv);
                old.age(generation) == 0
                    && found.bound != Bound::Exact
                    && i32::from(found.depth) + further < i32::from(old.depth)
            }
        {
            return;
        }
        let bound_bits = match found.bound {
            Bound::Exact => 1,
            Bound::Lower => 2,
            Bound::Upper => 3,
        };
        // Keep the old move when this search found none for the position.
        let best_move = match (found.best_move, old) {
            (Some(mv), _) => mv.to_bits(),
            (None, Some((_, old))) => old.best_move,
            (None, None) => 0,
        };
        let place = old.map_or_else(
            || {
                let worths = bucket.entries().map(|entry| entry.worth(generation));
                let (_, place) = worths.zip(0..).min().expect("a bucket has places");
                place
            },
            |(place, _)| place,
        );
        let entry = Entry {
            best_move,
            score: score_to_table(found.score, ply) as i16,
            depth: found.depth,
            flags: bound_bits | u8::from(found.was_pv) << 2 | generation << 3,
            eval: found.eval.map_or(NO_EVAL, |eval| eval as i16),
        };
        bucket.data[place].store(entry.pack(), Relaxed);
        bucket.keys[place].store(key as u16, Relaxed);
    }

    /// How full the table is, in thousandths, judged from about its first
    /// thousand entries: those written during the current search.
    pub fn hashfull(&self) -> usize {
        let sample = &self.buckets[..self.buckets.len().min(1000 / PLACES)];
        let generation = self.generation.load(Relaxed);
        let current = sample
            .iter()
            .flat_map(Bucket::entries)
            .filter(|entry| !entry.is_empty() && entry.age(generation) == 0)
            .count();
        current * 1000 / (PLACES * sample.len())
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

const _: () = assert!(size_of::<Bucket>() == 64);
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
        // A key that differs in the part an entry keeps, and one that belongs
        // in another bucket.
        assert!(table.probe(position.key() ^ 1, 0).is_none());
        assert!(table.probe(position.key() ^ (1 << 63), 0).is_none());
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
        // Any search of the position takes its place, a quiescence search too.
        table.store(7, 0, found(None, 12, 0, Bound::Lower));
        let hit = table.probe(7, 0).unwrap();
        assert!(hit.has_score() && hit.fails(11, 12));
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
        // A mate 120 plies from a node at ply 8, met again at ply 100, is
        // farther away than the deepest ply, and still no evaluation.
        table.store(45, 8, found(None, MATE - 128, 10, Bound::Lower));
        let hit = table.probe(45, 100).unwrap();
        assert_eq!((hit.score, hit.refine(30)), (MATE - 220, 30));
    }

    #[test]
    fn a_mate_beyond_the_fifty_move_limit_is_not_believed() {
        let table = TranspositionTable::new(1);
        let mv = Position::startpos().parse_move("e2e4").unwrap();
        // 40 plies from a node at ply 6, for either side, met again at ply 2.
        for (key, score) in [(50, MATE - 46), (51, 46 - MATE)] {
            table.store(key, 6, found(Some(mv), score, 10, Bound::Exact));
            let hit = table.probe(key, 2).unwrap();
            // It ends the game with the hundredth ply, or comes too late.
            let kept = hit.believed(60, 2);
            assert_eq!((kept.score.abs(), kept.depth), (MATE - 42, 10));
            let lost = hit.believed(61, 2);
            assert!(!lost.has_score() && lost.depth == 0 && lost.refine(30) == 30);
            assert!(!lost.fails(-MATE, MATE) && lost.best_move == Some(mv));
        }
        // Everything else stays as it is, whatever the counter says.
        for score in [900, -900, MATE - 3] {
            table.store(52, 0, found(None, score, 10, Bound::Lower));
            let hit = table.probe(52, 0).unwrap().believed(97, 0);
            assert_eq!((hit.score, hit.depth), (score, 10));
        }
        table.store_eval(53, 25, false);
        let hit = table.probe(53, 0).unwrap().believed(99, 0);
        assert!(!hit.has_score() && hit.eval == Some(25));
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
    fn a_quiescence_result_replaces_no_deeper_one_of_the_same_position() {
        let table = TranspositionTable::new(1);
        table.new_search();
        table.store(7, 0, found(None, 50, 4, Bound::Lower));
        table.store(7, 0, found(None, 10, 0, Bound::Exact));
        assert_eq!(table.probe(7, 0).unwrap().depth, 4);
        table.new_search();
        table.store(7, 0, found(None, 10, 0, Bound::Exact));
        assert_eq!(table.probe(7, 0).unwrap().depth, 4);
        // The main search's replaces a quiescence search's.
        table.store(8, 0, found(None, 10, 0, Bound::Exact));
        table.store(8, 0, found(None, 10, 1, Bound::Upper));
        assert_eq!(table.probe(8, 0).unwrap().depth, 1);
    }

    #[test]
    fn the_entry_worth_least_gives_way() {
        // One bucket for every key.
        let table = TranspositionTable::new(0);
        table.new_search();
        let depths = |keys: std::ops::Range<u64>| -> Vec<Option<u8>> {
            keys.map(|key| table.probe(key, 0).map(|hit| hit.depth))
                .collect()
        };
        // Empty places first.
        for (key, depth) in (1..).zip([9, 3, 0, 7, 5, 2]) {
            table.store(key, 0, found(None, 0, depth, Bound::Exact));
        }
        assert_eq!(depths(1..7), [9, 3, 0, 7, 5, 2].map(Some));
        // Then the shallowest, however shallow the new result.
        table.store(7, 0, found(None, 0, 0, Bound::Exact));
        assert_eq!(
            depths(1..8),
            [Some(9), Some(3), None, Some(7), Some(5), Some(2), Some(0)]
        );
        table.store(8, 0, found(None, 0, 4, Bound::Exact));
        assert_eq!(depths(7..9), [None, Some(4)]);
        // After more searches an old entry is worth less than a new one of
        // the same depth, and in the end less than any new one.
        table.store(6, 0, found(None, 0, 4, Bound::Exact));
        assert_eq!(depths(1..3), [Some(9), Some(3)]);
        if tune::table_age() == 0 {
            return;
        }
        for _ in 0..9 / tune::table_age() + 1 {
            table.new_search();
        }
        for key in 11..16 {
            table.store(key, 0, found(None, 0, 0, Bound::Exact));
        }
        assert_eq!(depths(11..16), [Some(0); 5]);
        assert_eq!(depths(1..2), [Some(9)]);
        table.store(16, 0, found(None, 0, 0, Bound::Exact));
        assert_eq!(depths(1..2), [None]);
        assert_eq!(depths(11..17), [Some(0); 6]);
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
    fn threads_sharing_the_table_read_whole_entries() {
        // Every score stored goes with one depth and one bound. Four threads
        // store and probe keys of one bucket: a hit may belong to another key,
        // if two threads wrote the same place at once, but its parts must
        // belong together.
        let table = TranspositionTable::new(0);
        let entry = |key: u64| {
            let bound = [Bound::Exact, Bound::Lower, Bound::Upper][key as usize % 3];
            found(None, key as i32 * 100, key as u8, bound)
        };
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
                        table.store(key, 0, entry(key));
                        if let Some(hit) = table.probe(key ^ 1, 0) {
                            let whole = entry(u64::from(hit.depth));
                            assert_eq!((hit.score, hit.bound), (whole.score, whole.bound));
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
