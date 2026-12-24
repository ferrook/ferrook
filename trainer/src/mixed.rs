// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Reads several shuffled files of positions side by side, so that every
//! batch holds each file's share of them and all files end together.
//!
//! bullet's `DirectSequentialDataLoader` reads its files one after another:
//! the network then sees one month of data for millions of positions on end,
//! and is saved under the influence of the last. `interleave` would merge
//! the files into one, but needs as much disk again as they take.
//!
//! The mixture is laid out in [`GROUP`]s. Of its first n positions, file i
//! has given its first ⌊n·bᵢ₊₁/N⌋ − ⌊n·bᵢ/N⌋, where N is the number of
//! positions in all files and bᵢ the number in those before file i. These
//! add up to n, each is within one of the file's share, and at n = N each
//! file has given all it has, once. Then the next pass begins.
//!
//! The games of binpacks (`train --binpack`), decoded on the way, are one
//! more such file, as long as their positions are many (see `unpack.rs`).
//!
//! Positions that no game led to (`train --scored`) have no result of their
//! own: they are marked with the one their score lets expect (see
//! `expected.rs`). Given a share of the mixture for them, their files count
//! as so much longer or shorter than they are, and go on from pass to pass
//! where they stopped.

use std::sync::mpsc::{Receiver, sync_channel};
use std::thread;

use bullet_lib::value::loader::DirectSequentialDataLoader;
use bullet_trainer::reader::DataReader;
use bulletformat::ChessBoard;

use crate::expected;
use crate::unpack::Unpacked;

/// Positions among which each file has its share: a quarter of a batch.
const GROUP: usize = 4096;
/// Positions handed on at a time.
const CHUNK: usize = 64 * GROUP;
/// Positions that a file's thread hands to the mixture at a time (8 MiB). It
/// reads 16 times as many, so that a hundred files take 15 GiB of memory.
const PART: usize = 1 << 18;

/// The points a side can expect by its score (as a `u16`'s bits), as marks
/// from 1 to 255 for 0 to 1 point. A position without a game carries its
/// mark in the first spare byte, which is 0 in a position from a game.
fn marks() -> Vec<u8> {
    let doubled = expected::doubled_points();
    (0..=u16::MAX)
        .map(|bits| {
            let score = bits.cast_signed();
            let size = usize::from(score.unsigned_abs().min(i16::MAX as u16));
            let doubled = if score < 0 {
                2.0 - doubled[size]
            } else {
                doubled[size]
            };
            1 + (127.0 * doubled).round() as u8
        })
        .collect()
}

/// The points that a mark (see [`marks`]) stands for.
pub fn points(mark: u8) -> f32 {
    f32::from(mark - 1) / 254.0
}

/// What a part of the mixture is read from: a file of records, shuffled, or
/// binpacks.
#[derive(Clone)]
enum Source {
    File(String),
    Games(Unpacked),
}

#[derive(Clone)]
pub struct Mixed {
    files: Vec<Source>,
    /// How many positions each file holds.
    sizes: Vec<usize>,
    /// `starts[i]` positions of a pass come from the files before file i;
    /// the last entry counts all.
    starts: Vec<usize>,
    /// How many of the files, the first, hold positions from games.
    played: usize,
}

/// The positions of one file, in the order of the file, over and over.
struct Stream {
    chunks: Receiver<Vec<ChessBoard>>,
    chunk: Vec<ChessBoard>,
    used: usize,
}

impl Stream {
    /// Adds the next `count` positions to `to`.
    fn take(&mut self, mut count: usize, to: &mut Vec<ChessBoard>) {
        while count > 0 {
            if self.used == self.chunk.len() {
                self.chunk = self.chunks.recv().expect("the file's thread runs on");
                self.used = 0;
            }
            let now = count.min(self.chunk.len() - self.used);
            to.extend_from_slice(&self.chunk[self.used..self.used + now]);
            self.used += now;
            count -= now;
        }
    }
}

impl Mixed {
    /// The files must hold bulletformat positions, each file shuffled: `played`
    /// those from games, to which come the games in `packed`, `scored` those
    /// without a result, which make up `share` of the mixture, or as much as
    /// they are of all positions.
    pub fn new(
        played: &[String],
        packed: Option<Unpacked>,
        scored: &[String],
        share: Option<f64>,
    ) -> Result<Self, String> {
        let records = |files: &[String]| files.iter().cloned().map(Source::File).collect();
        let mut files: Vec<Source> = records(played);
        files.extend(packed.map(Source::Games));
        let played = files.len();
        files.extend::<Vec<_>>(records(scored));
        let mut sizes = Vec::new();
        for source in &files {
            let file = match source {
                Source::File(file) => file,
                Source::Games(games) => {
                    sizes.push(games.positions());
                    continue;
                }
            };
            let bytes = std::fs::metadata(file)
                .map_err(|error| format!("{file}: {error}"))?
                .len();
            let bytes = usize::try_from(bytes).expect("a 64-bit machine");
            if bytes == 0 || !bytes.is_multiple_of(size_of::<ChessBoard>()) {
                return Err(format!("{file}: not a whole number of positions"));
            }
            sizes.push(bytes / size_of::<ChessBoard>());
        }
        let from_games: usize = sizes[..played].iter().sum();
        let without: usize = sizes[played..].iter().sum();
        let stretch = share.map_or(1.0, |share| {
            share / (1.0 - share) * from_games as f64 / without as f64
        });
        let mut starts = vec![0];
        let mut held = 0;
        for size in &sizes {
            held += size;
            let stretched = (stretch * held.saturating_sub(from_games) as f64).round();
            starts.push(held.min(from_games) + stretched as usize);
        }
        Ok(Mixed {
            files,
            sizes,
            starts,
            played,
        })
    }

    /// Positions in a pass: those of all files, unless the ones without a
    /// result have a share of their own.
    pub fn positions(&self) -> usize {
        self.starts[self.files.len()]
    }

    /// How many of the mixture's first `count` positions, in the first
    /// pass, come from file `file`.
    fn given(&self, file: usize, count: usize) -> usize {
        let before = |i: usize| {
            let product = count as u128 * self.starts[i] as u128;
            usize::try_from(product / self.positions() as u128).expect("at most count")
        };
        before(file + 1) - before(file)
    }
}

impl DataReader<ChessBoard> for Mixed {
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, skipped: usize, mut take: F) {
        let all = self.positions();
        let marks = marks();
        let marked = |position: &ChessBoard| {
            let mark = marks[usize::from(position.score.cast_unsigned())];
            let extra = [mark, 0, 0];
            ChessBoard { extra, ..*position }
        };
        thread::scope(|scope| {
            // `at` is the place in the current pass. After a skip it is the
            // start of a group, whose first positions are then dropped.
            let mut dropped = skipped % all % GROUP;
            let mut at = skipped % all - dropped;
            let mut streams: Vec<Stream> = (0..self.files.len())
                .map(|i| {
                    let (sender, chunks) = sync_channel(1);
                    // What the passes before this one took of the file, and
                    // this one so far.
                    let earlier = skipped / all * (self.starts[i + 1] - self.starts[i]);
                    let earlier = earlier + self.given(i, at);
                    let marked = &marked;
                    match &self.files[i] {
                        Source::File(file) => {
                            let start = earlier % self.sizes[i];
                            scope.spawn(move || {
                                DirectSequentialDataLoader::new(&[file]).read_chunks(
                                    start,
                                    |chunk| {
                                        chunk.chunks(PART).any(|part| {
                                            let part = if i < self.played {
                                                part.to_vec()
                                            } else {
                                                part.iter().map(marked).collect()
                                            };
                                            sender.send(part).is_err()
                                        })
                                    },
                                );
                            });
                        }
                        Source::Games(games) => {
                            // Each decoding thread's parts, taken in turn.
                            let parts: Vec<_> = (0..games.threads())
                                .map(|thread| {
                                    let (sender, parts) = sync_channel(1);
                                    scope.spawn(move || {
                                        games.read(thread, earlier, PART, |part| {
                                            sender.send(part).is_err()
                                        });
                                    });
                                    parts
                                })
                                .collect();
                            scope.spawn(move || {
                                for parts in parts.iter().cycle() {
                                    let part = parts.recv().expect("the thread decodes on");
                                    if sender.send(part).is_err() {
                                        break;
                                    }
                                }
                            });
                        }
                    }
                    Stream {
                        chunks,
                        chunk: Vec::new(),
                        used: 0,
                    }
                })
                .collect();
            let mut chunk = Vec::with_capacity(CHUNK + GROUP);
            loop {
                // To the end of the group, or of the pass.
                let end = (at / GROUP + 1) * GROUP;
                let end = end.min(all);
                for (i, stream) in streams.iter_mut().enumerate() {
                    stream.take(self.given(i, end) - self.given(i, at), &mut chunk);
                }
                at = end % all;
                if chunk.len() >= CHUNK || at == 0 {
                    if take(&chunk[dropped..]) {
                        break;
                    }
                    dropped = 0;
                    chunk.clear();
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unpack;
    use bulletformat::BulletFormat;

    /// Files of the given numbers of positions, whose scores count up
    /// through all of them.
    fn files(name: &str, sizes: &[usize]) -> (std::path::PathBuf, Vec<String>) {
        let folder = std::env::temp_dir().join(format!("ferrook-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let mut score = 0;
        let paths = sizes
            .iter()
            .enumerate()
            .map(|(i, &size)| {
                let positions: Vec<ChessBoard> = (score..score + size)
                    .map(|n| format!("4k3/8/8/8/8/8/8/4K3 w - - 0 1 | {n} | 0.5"))
                    .map(|line| line.parse().unwrap())
                    .collect();
                score += size;
                let path = folder.join(format!("{i}.data"));
                std::fs::write(&path, ChessBoard::as_bytes_slice(&positions)).unwrap();
                path.to_str().unwrap().to_owned()
            })
            .collect();
        (folder, paths)
    }

    /// `count` positions after the first `skipped`.
    fn records(mixed: &Mixed, skipped: usize, count: usize) -> Vec<ChessBoard> {
        let mut seen = Vec::new();
        mixed.read_chunks(skipped, |chunk| {
            seen.extend_from_slice(chunk);
            seen.len() >= count
        });
        seen.truncate(count);
        seen
    }

    /// Their scores.
    fn read(mixed: &Mixed, skipped: usize, count: usize) -> Vec<usize> {
        let seen = records(mixed, skipped, count);
        seen.iter()
            .map(|position| position.score() as usize)
            .collect()
    }

    #[test]
    fn games_from_binpacks_have_their_share() {
        // 16,384 positions of one file of records, and 120 of binpacks.
        let (folder, paths) = files("mixed-games", &[16_384]);
        let (packs, binpacks) = unpack::tests::binpacks("mixed-packs", &[7, 5]);
        let games = || Some(unpack::tests::with_pool(&binpacks, 1, 0));
        let mixed = Mixed::new(&paths, games(), &[], None).unwrap();
        assert_eq!(mixed.positions(), 16_504);
        let seen = records(&mixed, 0, 2 * 16_504);
        // Their records have pawns, the others none.
        let from_games = |positions: &[ChessBoard]| -> Vec<i16> {
            let pawns =
                |position: &&ChessBoard| position.into_iter().any(|(piece, _)| piece & 7 == 0);
            let games = positions.iter().filter(pawns);
            games.map(|position| position.score).collect()
        };
        for pass in seen.chunks(16_504) {
            let mut scores = from_games(pass);
            scores.sort_unstable();
            assert_eq!(scores, Vec::from_iter(0..120));
        }
        // After a skip the file's positions go on where they were, those of
        // the binpacks from the start of the chunk that they had reached.
        let all_games = from_games(&seen);
        for (skipped, reached) in [(5_000, 30), (16_504 + 9_000, 120 + 60)] {
            let rest = records(&mixed, skipped, 7_000);
            let games = from_games(&rest);
            assert_eq!(games, all_games[reached..reached + games.len()]);
            let same = rest.iter().zip(&seen[skipped..]).filter(|(a, b)| a == b);
            assert!(same.count() >= 7_000 - games.len(), "{skipped} skipped");
        }
        // Without any records, and with positions that no game led to.
        let mixed = Mixed::new(&[], games(), &paths, Some(0.5)).unwrap();
        assert_eq!(mixed.positions(), 240);
        assert_eq!(from_games(&records(&mixed, 0, 240)).len(), 120);
        std::fs::remove_dir_all(folder).unwrap();
        std::fs::remove_dir_all(packs).unwrap();
    }

    #[test]
    fn each_pass_holds_every_position_once_and_each_group_every_files_share() {
        let sizes = [9_000, 1, 20_000, 3_000];
        let all: usize = sizes.iter().sum();
        let (folder, paths) = files("mixed-shares", &sizes);
        let mixed = Mixed::new(&paths, None, &[], None).unwrap();
        assert_eq!(mixed.positions(), all);
        let seen = read(&mixed, 0, 2 * all);
        assert_eq!(seen[..all], seen[all..], "both passes are alike");
        let mut pass = seen[..all].to_vec();
        pass.sort_unstable();
        assert!(pass.into_iter().eq(0..all));
        for group in seen[..all].chunks(GROUP) {
            let mut first = 0;
            for size in sizes {
                let given = group
                    .iter()
                    .filter(|&&n| (first..first + size).contains(&n));
                let share = (group.len() * size) as f64 / all as f64;
                assert!((given.count() as f64 - share).abs() <= 1.0);
                first += size;
            }
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_resumed_run_goes_on_at_the_same_place() {
        let (folder, paths) = files("mixed-resume", &[7_000, 12_345, 4_000]);
        let mixed = Mixed::new(&paths, None, &[], None).unwrap();
        let seen = read(&mixed, 0, 60_000);
        // Within a group too, in the first pass and in the second.
        for skipped in [1, 4096, 10_000, 23_344, 23_345, 30_000] {
            let rest = read(&mixed, skipped, 30_000);
            assert!(rest == seen[skipped..skipped + 30_000], "{skipped} skipped");
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn one_file_is_read_in_its_order() {
        let (folder, paths) = files("mixed-one", &[10_000]);
        let seen = read(&Mixed::new(&paths, None, &[], None).unwrap(), 0, 25_000);
        assert!(seen.into_iter().eq((0..10_000).cycle().take(25_000)));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn marks_stand_for_the_expected_points() {
        let doubled = expected::doubled_points();
        let marks = marks();
        for score in i16::MIN..=i16::MAX {
            let mark = marks[usize::from(score.cast_unsigned())];
            let half = doubled[usize::from(score.unsigned_abs().min(i16::MAX as u16))] / 2.0;
            let expected = if score < 0 { 1.0 - half } else { half };
            assert!(mark > 0, "{score}");
            assert!(
                (f64::from(points(mark)) - expected).abs() <= 0.5 / 254.0 + 1e-6,
                "{score}"
            );
        }
    }

    #[test]
    fn positions_without_a_game_are_marked_with_their_expected_points() {
        let (folder, paths) = files("mixed-scored", &[6_000, 5_000]);
        let mixed = Mixed::new(&paths[..1], None, &paths[1..], None).unwrap();
        let mut seen = [0, 0];
        mixed.read_chunks(0, |chunk| {
            for position in chunk {
                let score = position.score;
                let mark = position.extra[0];
                assert_eq!(mark == 0, score < 6_000, "{score}");
                if mark > 0 {
                    // Beyond 6,000 centipawns the game is as good as won.
                    assert!(points(mark) > 0.99, "{score}");
                }
                seen[usize::from(mark > 0)] += 1;
            }
            true
        });
        assert_eq!(seen, [6_000, 5_000]);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn positions_without_a_game_can_have_a_share_of_their_own() {
        let sizes = [9_000, 7_000, 3_000, 2_000];
        let (folder, paths) = files("mixed-stretched", &sizes);
        for share in [0.1, 0.45, 0.8] {
            let mixed = Mixed::new(&paths[..2], None, &paths[2..], Some(share)).unwrap();
            let seen = read(&mixed, 0, 100_000);
            // Every group holds the share: each file gave its part within one
            // position before the group, and again up to its end.
            let per_file = [
                (1.0 - share) * 9.0 / 16.0,
                (1.0 - share) * 7.0 / 16.0,
                share * 0.6,
                share * 0.4,
            ];
            let mut first = 0;
            for (size, part) in sizes.into_iter().zip(per_file) {
                let of_file = |n: &usize| (first..first + size).contains(n);
                for group in seen[..mixed.positions()].as_chunks::<GROUP>().0 {
                    let given = group.iter().filter(|n| of_file(n)).count();
                    let exact = part * GROUP as f64;
                    assert!(
                        (given as f64 - exact).abs() < 2.0,
                        "{share}: {given}, {exact}"
                    );
                }
                // Each file is read in its order, over and over.
                let read = seen.iter().copied().filter(|n| of_file(n));
                let whole = (first..first + size).cycle();
                assert!(read.zip(whole).all(|(a, b)| a == b), "{share}");
                first += size;
            }
            // A resumed run goes on at the same place, in later passes too.
            let pass = mixed.positions();
            for skipped in [1, 5_000, pass, 47_777, 3 * pass + 9] {
                if skipped < 90_000 {
                    let rest = read(&mixed, skipped, 10_000);
                    assert!(rest == seen[skipped..skipped + 10_000], "{share} {skipped}");
                }
            }
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn files_that_hold_no_positions_are_refused() {
        let (folder, paths) = files("mixed-refused", &[10]);
        assert!(
            Mixed::new(
                &[folder.join("none").to_str().unwrap().to_owned()],
                None,
                &[],
                None
            )
            .is_err()
        );
        std::fs::write(&paths[0], [0; 33]).unwrap();
        assert!(Mixed::new(&paths, None, &[], None).is_err());
        std::fs::write(&paths[0], []).unwrap();
        assert!(Mixed::new(&paths, None, &[], None).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
