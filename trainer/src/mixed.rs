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

use std::sync::mpsc::{Receiver, sync_channel};
use std::thread;

use bullet_lib::value::loader::DirectSequentialDataLoader;
use bullet_trainer::reader::DataReader;
use bulletformat::ChessBoard;

/// Positions among which each file has its share: a quarter of a batch.
const GROUP: usize = 4096;
/// Positions handed on at a time.
const CHUNK: usize = 64 * GROUP;

#[derive(Clone)]
pub struct Mixed {
    files: Vec<String>,
    /// `starts[i]` positions are in the files before file i; the last entry
    /// counts all.
    starts: Vec<usize>,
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
    /// The files must hold bulletformat positions, each file shuffled.
    pub fn new(files: &[String]) -> Result<Self, String> {
        let mut starts = vec![0];
        for file in files {
            let bytes = std::fs::metadata(file)
                .map_err(|error| format!("{file}: {error}"))?
                .len();
            let bytes = usize::try_from(bytes).expect("a 64-bit machine");
            if bytes == 0 || !bytes.is_multiple_of(size_of::<ChessBoard>()) {
                return Err(format!("{file}: not a whole number of positions"));
            }
            starts.push(starts[starts.len() - 1] + bytes / size_of::<ChessBoard>());
        }
        Ok(Mixed {
            files: files.to_vec(),
            starts,
        })
    }

    /// Positions in all files.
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
        thread::scope(|scope| {
            // `at` is the place in the current pass. After a skip it is the
            // start of a group, whose first positions are then dropped.
            let mut dropped = skipped % all % GROUP;
            let mut at = skipped % all - dropped;
            let mut streams: Vec<Stream> = (0..self.files.len())
                .map(|i| {
                    let (sender, chunks) = sync_channel(1);
                    let start = self.given(i, at);
                    scope.spawn(move || {
                        DirectSequentialDataLoader::new(&[&self.files[i]])
                            .read_chunks(start, |chunk| sender.send(chunk.to_vec()).is_err());
                    });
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

    /// The scores of `count` positions after the first `skipped`.
    fn read(mixed: &Mixed, skipped: usize, count: usize) -> Vec<usize> {
        let mut seen = Vec::new();
        mixed.read_chunks(skipped, |chunk| {
            seen.extend(chunk.iter().map(|position| position.score() as usize));
            seen.len() >= count
        });
        seen.truncate(count);
        seen
    }

    #[test]
    fn each_pass_holds_every_position_once_and_each_group_every_files_share() {
        let sizes = [9_000, 1, 20_000, 3_000];
        let all: usize = sizes.iter().sum();
        let (folder, paths) = files("mixed-shares", &sizes);
        let mixed = Mixed::new(&paths).unwrap();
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
        let mixed = Mixed::new(&paths).unwrap();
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
        let seen = read(&Mixed::new(&paths).unwrap(), 0, 25_000);
        assert!(seen.into_iter().eq((0..10_000).cycle().take(25_000)));
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn files_that_hold_no_positions_are_refused() {
        let (folder, paths) = files("mixed-refused", &[10]);
        assert!(Mixed::new(&[folder.join("none").to_str().unwrap().to_owned()]).is_err());
        std::fs::write(&paths[0], [0; 33]).unwrap();
        assert!(Mixed::new(&paths).is_err());
        std::fs::write(&paths[0], []).unwrap();
        assert!(Mixed::new(&paths).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
