// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Replays games while a training reads them: those of Stockfish-format
//! binpacks (`train --binpack`), and those that `ferrook datagen` recorded
//! (`train --games`).
//!
//! A game's positions differ by a move each, and both formats store little
//! more than the moves: 7 GB of filtered Lc0 games hold 1.9 billion positions
//! to train on, which `binpack` turns into 60 GB of records. Decoded on the
//! way, many times as many positions fit a disk, and a training sees each of
//! them less often.
//!
//! What `binpack`, `convert` and `pool` do by shuffling all they have read
//! must happen here as the positions go by. Each pass takes every chunk of
//! all files once (some 3,000 games of a binpack, and 1 MiB, or 1,700 games,
//! of Ferrook's records), in an order of its own drawn at random, and the
//! threads decode them in turn. Each thread holds a pool of positions: one
//! just decoded takes the place of one drawn from the pool, which goes out.
//! With [`POOL`] positions in the pools, the neighbours of a position in its
//! game are spread over thousands of batches.
//!
//! The positions are those that `binpack --clamp --augment` and `convert
//! --augment` keep, made into the same records.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::Arc;
use std::thread;

use bulletformat::ChessBoard;
use ferrook_core::rng::SplitMix64;
use sfbinpack::ChunkReader;

use crate::exchange;
use crate::filter::{DECISIVE, Verdict, is_plain_capture, verdict};
use crate::games::{Counts, Keep, replay};
use crate::men::ByMen;
use crate::packs::{HEADER, payload, random_symmetry, to_chess_board};
use crate::scores::bt6_as_bt4;

/// The positions that wait in the pools of all threads together, 4 GiB.
const POOL: usize = 1 << 27;
/// How many chunks of each binpack, or folder of records, are decoded to see
/// how many positions it has.
const SAMPLES: usize = 4;
/// The length of a chunk of Ferrook's records, up to the end of a game.
const STRETCH: usize = 1 << 20;

/// How a file stores its games.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    /// A Stockfish-format binpack.
    Binpack,
    /// The same with the scores of Lc0's network BT6, which are put on the
    /// scale of BT4's (`scores.rs`).
    ScoredByBt6,
    /// Ferrook's records (`ferrook_core::record`).
    Records,
}

/// A part of a file that can be decoded alone: a binpack's chunk without its
/// header, or a stretch of whole games of a file of records.
#[derive(Clone, Copy)]
struct Chunk {
    file: u32,
    size: u32,
    at: u64,
}

/// Which positions of the games are taken, of those that `filter.rs` keeps and
/// beside them.
#[derive(Clone, Copy, Default)]
pub struct Wanted {
    /// Which part of those with so many men, if not all.
    pub men: Option<ByMen>,
    /// Those too that a game in a binpack went on from with a capture that lost
    /// material (see [`exchange`]).
    pub losing_captures: bool,
}

#[derive(Clone)]
pub struct Unpacked {
    files: Vec<(String, Format)>,
    chunks: Arc<[Chunk]>,
    /// How many positions the files hold, estimated from a few chunks.
    positions: usize,
    threads: usize,
    pool: usize,
    wanted: Wanted,
}

/// Decodes `chunk` of `file`, and hands on every position to train on that is
/// `wanted`.
fn decode(
    chunk: &[u8],
    (file, format): &(String, Format),
    wanted: Wanted,
    rng: &mut SplitMix64,
    mut take: impl FnMut(ChessBoard, &mut SplitMix64),
) {
    let men = wanted.men;
    if *format == Format::Records {
        let rules = Keep {
            max_score: DECISIVE.into(),
            augment: true,
            first: usize::MAX,
        };
        let mut games = chunk;
        let take = |record: ChessBoard, rng: &mut SplitMix64| {
            if men.is_none_or(|men| men.takes(record.occ().count_ones(), rng)) {
                take(record, rng);
            }
        };
        replay(&mut games, file, &rules, rng, &mut Counts::default(), take);
        return;
    }
    let mut reader = ChunkReader::default();
    while reader.has_next(chunk) {
        let mut entry = reader.next(chunk);
        let kept = match verdict(&entry) {
            Verdict::Kept | Verdict::Decisive => true,
            Verdict::Noisy => {
                wanted.losing_captures && is_plain_capture(&entry) && exchange::loses(&entry)
            }
            _ => false,
        };
        if kept && men.is_none_or(|men| men.takes(entry.pos.occupied().count(), rng)) {
            if *format == Format::ScoredByBt6 {
                entry.score = bt6_as_bt4(entry.score);
            }
            let record = to_chess_board(&entry, random_symmetry(&entry, rng));
            take(record, rng);
        }
    }
}

/// The payload of `chunk` in its file, into `bytes`.
fn read(file: &mut File, chunk: Chunk, bytes: &mut Vec<u8>) -> io::Result<()> {
    bytes.resize(chunk.size as usize, 0);
    file.seek(SeekFrom::Start(chunk.at))?;
    file.read_exact(bytes)
}

/// The chunks of the binpack at `path`, as (start, length).
fn packed_chunks(path: &str) -> io::Result<Vec<(u64, u32)>> {
    let mut file = File::open(path)?;
    let end = file.metadata()?.len();
    let (mut chunks, mut at) = (Vec::new(), 0);
    while at < end {
        let mut header = [0; HEADER];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut header)?;
        let size = payload(header)? as u32;
        at += HEADER as u64;
        chunks.push((at, size));
        at += u64::from(size);
    }
    if chunks.is_empty() || at > end {
        let what = "no chunks, or the last cut short";
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, what));
    }
    Ok(chunks)
}

/// The file of records `bytes` cut into stretches of whole games, each of
/// `least` bytes or a little more, as (start, length). What comes after the
/// last whole game, in a file cut short while it was written, is left out.
fn stretches(bytes: &[u8], least: usize) -> Vec<(u64, u32)> {
    let (mut chunks, mut start, mut at) = (Vec::new(), 0, 0);
    // A record: the result, the FEN's length, the FEN, the number of moves
    // in two bytes, and four bytes a move.
    while let Some(&fen) = bytes.get(at + 1) {
        let moves = at + 2 + usize::from(fen);
        let Some(&[low, high]) = bytes.get(moves..moves + 2) else {
            break;
        };
        let next = moves + 2 + 4 * usize::from(u16::from_le_bytes([low, high]));
        if next > bytes.len() {
            break;
        }
        at = next;
        if at - start >= least {
            chunks.push((start as u64, (at - start) as u32));
            start = at;
        }
    }
    if at > start {
        chunks.push((start as u64, (at - start) as u32));
    }
    chunks
}

/// The chunks of `files`, whose first has the number `first`, and how many
/// positions to train on they hold, estimated from [`SAMPLES`] of them.
fn index(files: &[(String, Format)], first: u32, wanted: Wanted) -> io::Result<(Vec<Chunk>, f64)> {
    let mut chunks = Vec::new();
    for (file, (path, format)) in (first..).zip(files) {
        let found = match format {
            Format::Binpack | Format::ScoredByBt6 => packed_chunks(path)?,
            Format::Records => stretches(&std::fs::read(path)?, STRETCH),
        };
        let chunk = |(at, size)| Chunk { file, size, at };
        chunks.extend(found.into_iter().map(chunk));
    }
    let samples = SAMPLES.min(chunks.len());
    let (mut bytes, mut found) = (Vec::new(), 0u32);
    for sample in 0..samples {
        let chunk = chunks[(2 * sample + 1) * chunks.len() / (2 * samples)];
        let file = &files[(chunk.file - first) as usize];
        read(&mut File::open(&file.0)?, chunk, &mut bytes)?;
        decode(&bytes, file, wanted, &mut SplitMix64::new(0), |_, _| {
            found += 1;
        });
    }
    let mean = f64::from(found) / samples.max(1) as f64;
    let positions = mean * chunks.len() as f64;
    Ok((chunks, positions))
}

/// The files of records in `folder`, in the order of their names.
fn records(folder: &str) -> io::Result<Vec<(String, Format)>> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(folder)? {
        let path = entry?.path();
        if path.extension().is_some_and(|name| name == "games") {
            let path = path.to_str().ok_or(io::ErrorKind::InvalidFilename)?;
            files.push((path.to_owned(), Format::Records));
        }
    }
    files.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if files.is_empty() {
        let what = "a folder without .games files";
        return Err(io::Error::new(io::ErrorKind::NotFound, what));
    }
    Ok(files)
}

impl Unpacked {
    /// The games in `binpacks`, in the binpacks `by_bt6` that Lc0's network BT6
    /// has scored and in the folders of records `folders`, decoded by `threads`
    /// threads; of their positions those that are `wanted`.
    pub fn new(
        binpacks: &[String],
        by_bt6: &[String],
        folders: &[String],
        threads: usize,
        wanted: Wanted,
    ) -> Result<Self, String> {
        // The files, and for each binpack and folder which of them it is.
        let mut files: Vec<(String, Format)> = Vec::new();
        let mut sources = Vec::new();
        for (paths, format) in [(binpacks, Format::Binpack), (by_bt6, Format::ScoredByBt6)] {
            for path in paths {
                sources.push((path, files.len()..files.len() + 1));
                files.push((path.clone(), format));
            }
        }
        for path in folders {
            let found = records(path).map_err(|error| format!("{path}: {error}"))?;
            sources.push((path, files.len()..files.len() + found.len()));
            files.extend(found);
        }
        let indexed: Vec<io::Result<(Vec<Chunk>, f64)>> = thread::scope(|scope| {
            let readers: Vec<_> = (sources.iter())
                .map(|(_, its)| (&files[its.clone()], its.start as u32))
                .map(|(its_files, first)| scope.spawn(move || index(its_files, first, wanted)))
                .collect();
            let joined = readers.into_iter().map(|reader| reader.join());
            joined.map(|one| one.expect("no panic")).collect()
        });
        let (mut chunks, mut positions) = (Vec::new(), 0.0);
        for ((path, _), indexed) in sources.iter().zip(indexed) {
            let (its_chunks, its_positions) =
                indexed.map_err(|error| format!("{path}: {error}"))?;
            chunks.extend(its_chunks);
            positions += its_positions;
        }
        if positions < 1.0 {
            return Err("the games hold no positions to train on".into());
        }
        Ok(Unpacked {
            files,
            chunks: chunks.into(),
            positions: positions as usize,
            threads,
            pool: POOL,
            wanted,
        })
    }

    pub fn positions(&self) -> usize {
        self.positions
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// The order in which a pass takes the chunks.
    fn order(&self, pass: usize) -> Vec<u32> {
        let mut rng = SplitMix64::new(pass as u64);
        let mut order: Vec<u32> = (0..self.chunks.len() as u32).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        order
    }

    /// Decodes thread `thread`'s chunks, pass after pass, and hands on their
    /// positions, `part` at a time, until `take` says that it is enough. The
    /// threads' positions taken in turn, part by part, go on about where an
    /// earlier reading had come after `skipped` positions. They depend on
    /// `skipped` and the number of threads, but not on the threads' speeds.
    pub fn read(
        &self,
        thread: usize,
        skipped: usize,
        part: usize,
        mut take: impl FnMut(Vec<ChessBoard>) -> bool,
    ) {
        let per_chunk = self.positions as f64 / self.chunks.len() as f64;
        let first = (skipped as f64 / per_chunk) as usize + thread;
        let mut rng = SplitMix64::new(first as u64);
        // Files of records are many: only the last one read stays open.
        let mut open: Option<(u32, File)> = None;
        let room = self.pool / self.threads;
        let mut pool = Vec::with_capacity(room);
        let mut out = Vec::with_capacity(part);
        let mut bytes = Vec::new();
        let mut order = (usize::MAX, Vec::new());
        let mut enough = false;
        for n in (first..).step_by(self.threads) {
            let (pass, place) = (n / self.chunks.len(), n % self.chunks.len());
            if order.0 != pass {
                order = (pass, self.order(pass));
            }
            let chunk = self.chunks[order.1[place] as usize];
            let games = &self.files[chunk.file as usize];
            let handle = match &mut open {
                Some((number, handle)) if *number == chunk.file => Ok(handle),
                other => {
                    File::open(&games.0).map(|handle| &mut other.insert((chunk.file, handle)).1)
                }
            };
            handle
                .and_then(|handle| read(handle, chunk, &mut bytes))
                .unwrap_or_else(|error| panic!("{}: {error}", games.0));
            decode(&bytes, games, self.wanted, &mut rng, |mut position, rng| {
                if pool.len() < room {
                    pool.push(position);
                    return;
                }
                if room > 0 {
                    let place = rng.below(room as u64) as usize;
                    position = std::mem::replace(&mut pool[place], position);
                }
                out.push(position);
                if out.len() == part {
                    enough |= take(std::mem::replace(&mut out, Vec::with_capacity(part)));
                }
            });
            if enough {
                break;
            }
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use sfbinpack::chess::{coords::Square, r#move::Move, position::Position};
    use sfbinpack::{CompressedTrainingDataEntryWriter, TrainingDataEntry};

    /// The positions to train on in a chunk of [`binpacks`]'s.
    const EACH: usize = 10;

    /// Binpacks of as many chunks as `sizes` says. The positions to train on
    /// have scores that count up through all files; each chunk also holds one
    /// that the filter drops.
    pub fn binpacks(name: &str, sizes: &[usize]) -> (std::path::PathBuf, Vec<String>) {
        let folder = std::env::temp_dir().join(format!("ferrook-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let square = |name| Square::from_string(name).unwrap();
        let mut score = 0;
        let mut files = Vec::new();
        for (number, &size) in sizes.iter().enumerate() {
            let mut file = Vec::new();
            for _ in 0..size {
                let mut writer = CompressedTrainingDataEntryWriter::new_in_memory().unwrap();
                for place in 0..=EACH {
                    let entry = TrainingDataEntry {
                        pos: Position::from_fen("k7/8/8/8/8/8/P7/K6R w - - 0 20").unwrap(),
                        mv: Move::normal(square("h1"), square("h2")),
                        score,
                        ply: if place == 3 { 15 } else { 40 },
                        result: 0,
                    };
                    writer.write_entry(&entry).unwrap();
                    score += i16::from(place != 3);
                }
                file.extend(writer.into_bytes().unwrap());
            }
            let path = folder.join(format!("{number}.binpack"));
            std::fs::write(&path, file).unwrap();
            files.push(path.to_str().unwrap().to_owned());
        }
        (folder, files)
    }

    /// [`Unpacked`] with small pools.
    pub fn with_pool(files: &[String], threads: usize, pool: usize) -> Unpacked {
        let games = Unpacked::new(files, &[], &[], threads, Wanted::default()).unwrap();
        Unpacked { pool, ..games }
    }

    /// The scores of the `count` positions after the first `skipped`, the
    /// threads' parts taken in turn, a chunk's worth each.
    fn scores(games: &Unpacked, skipped: usize, count: usize) -> Vec<usize> {
        let mut parts: Vec<_> = (0..games.threads())
            .map(|thread| {
                let mut parts = Vec::new();
                games.read(thread, skipped, EACH, |part| {
                    parts.push(part);
                    parts.len() * EACH >= count
                });
                parts.into_iter()
            })
            .collect();
        let turns = (0..games.threads()).cycle();
        turns
            .flat_map(|thread| parts[thread].next().unwrap())
            .map(|position| position.score as usize)
            .take(count)
            .collect()
    }

    #[test]
    fn a_pass_takes_the_part_with_so_many_men() {
        let (folder, files) = binpacks("unpack-men", &[160, 120]);
        let of_men = |part| {
            let wanted = Wanted {
                men: Some(ByMen([part, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])),
                ..Wanted::default()
            };
            Unpacked::new(&files, &[], &[], 1, wanted)
        };
        assert!(of_men(0.0).is_err());
        assert_eq!(of_men(1.0).unwrap().positions(), 280 * EACH);
        let games = Unpacked {
            pool: 0,
            ..of_men(0.3).unwrap()
        };
        // The first pass's positions, up to the first one that comes again.
        let mut seen = scores(&games, 0, 280 * EACH);
        let mut before = std::collections::HashSet::new();
        seen.truncate(seen.iter().position(|&n| !before.insert(n)).unwrap());
        let part = seen.len() as f64 / (280 * EACH) as f64;
        assert!((part - 0.3).abs() < 0.05, "{part}");
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn captures_that_lose_material_are_taken_when_wanted() {
        let square = |name| Square::from_string(name).unwrap();
        // A quiet move, a queen given for a pawn, a pawn won, a check answered
        // by a losing capture.
        let moves = [
            ("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 30", "d1", "d2"),
            ("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 30", "d1", "d5"),
            ("4k3/8/8/3p4/8/8/8/3QK3 w - - 0 30", "d1", "d5"),
            ("4k3/8/8/7p/6r1/8/8/3Q2K1 w - - 0 30", "d1", "g4"),
        ];
        let mut writer = CompressedTrainingDataEntryWriter::new_in_memory().unwrap();
        for (score, (fen, from, to)) in (1..).zip(moves) {
            let entry = TrainingDataEntry {
                pos: Position::from_fen(fen).unwrap(),
                mv: Move::normal(square(from), square(to)),
                score,
                ply: 40,
                result: 0,
            };
            writer.write_entry(&entry).unwrap();
        }
        let bytes = writer.into_bytes().unwrap();
        let taken = |losing_captures| {
            let men = None;
            let wanted = Wanted {
                men,
                losing_captures,
            };
            let (mut scores, file) = (Vec::new(), (String::new(), Format::Binpack));
            let mut rng = SplitMix64::new(1);
            decode(&bytes[HEADER..], &file, wanted, &mut rng, |record, _| {
                scores.push(record.score);
            });
            scores
        };
        assert_eq!(taken(false), [1]);
        assert_eq!(taken(true), [1, 2]);
    }

    #[test]
    fn a_pass_takes_every_position_once() {
        let (folder, files) = binpacks("unpack-passes", &[7, 5]);
        for threads in [1, 2, 3, 5] {
            let games = with_pool(&files, threads, 0);
            assert_eq!(games.positions(), 12 * EACH);
            let seen = scores(&games, 0, 360);
            for pass in seen.chunks(120) {
                let mut sorted = pass.to_vec();
                sorted.sort_unstable();
                assert!(sorted == Vec::from_iter(0..120), "{threads} threads");
            }
            assert!(seen[..120] != seen[120..240] && !seen[..120].is_sorted());
            // It goes on where an earlier reading stopped.
            assert!(scores(&games, 250, 110) == seen[250..], "{threads} threads");
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn scores_of_bt6_are_put_on_bt4s_scale() {
        let (folder, files) = binpacks("unpack-bt6", &[7, 5]);
        let both = Unpacked::new(&files[..1], &files[1..], &[], 1, Wanted::default()).unwrap();
        let both = Unpacked { pool: 0, ..both };
        let mut seen = scores(&both, 0, 12 * EACH);
        seen.sort_unstable();
        let first = 7 * EACH as i16;
        let turned = (first..12 * EACH as i16).map(bt6_as_bt4);
        let mut expected: Vec<usize> = (0..first).chain(turned).map(|s| s as usize).collect();
        expected.sort_unstable();
        assert_eq!(seen, expected);
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn pools_mix_the_positions_and_lose_none() {
        let (folder, files) = binpacks("unpack-pools", &[7, 5]);
        for threads in [1, 2, 4] {
            let games = with_pool(&files, threads, 128 * threads);
            let seen = scores(&games, 0, 12_000);
            let mut times = [0; 12 * EACH];
            for &score in &seen {
                times[score] += 1;
            }
            // A hundred passes, but for the few still in the pools.
            assert!(times.iter().all(|n| (88..=105).contains(n)), "{times:?}");
            // Neighbours come from the same chunk hardly more often than by
            // chance, one time in twelve.
            let pairs = seen.windows(2);
            let close = pairs.filter(|pair| pair[0] / EACH == pair[1] / EACH);
            assert!(close.count() < 12_000 / 7, "{threads} threads");
        }
        std::fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn broken_binpacks_are_refused() {
        let (folder, files) = binpacks("unpack-broken", &[3]);
        let whole = std::fs::read(&files[0]).unwrap();
        for broken in [&whole[..0], &whole[..whole.len() - 1], &whole[1..]] {
            std::fs::write(&files[0], broken).unwrap();
            assert!(Unpacked::new(&files, &[], &[], 2, Wanted::default()).is_err());
        }
        assert!(Unpacked::new(&["nowhere".to_owned()], &[], &[], 2, Wanted::default()).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// `count` games in which the kings walk, each score used once from
    /// `score` on, as `ferrook datagen` writes them. The first of a game's
    /// moves is a capture, whose position is left out.
    fn records(count: usize, score: &mut i16) -> Vec<u8> {
        let fen = "7k/8/8/8/8/8/P5r1/K5R1 w - - 0 1";
        let start = ferrook_core::Position::from_fen(fen).unwrap();
        let mut bytes = Vec::new();
        for game in 0..count {
            let mut position = start.clone();
            let mut moves = Vec::new();
            let walk = ["g1g2", "h8h7", "a1b1", "h7h8", "b1a1", "h8h7", "a1b1"];
            for text in &walk[..3 + game % 5] {
                let mv = position.parse_move(text).unwrap();
                position.play(mv);
                moves.push((mv, *score));
                *score += i16::from(!mv.is_capture());
            }
            let result = ferrook_core::record::GameResult::WhiteWins;
            let game = ferrook_core::record::GameRecord {
                start: start.clone(),
                moves,
                result,
            };
            game.write_to(&mut bytes).unwrap();
        }
        bytes
    }

    #[test]
    fn records_are_cut_between_games() {
        let bytes = records(50, &mut 0);
        for least in [1, 60, 100, 1_000, 1 << 20] {
            let cut = stretches(&bytes, least);
            let mut at = 0;
            let mut games = 0;
            for &(start, length) in &cut {
                assert_eq!(start, at);
                at += u64::from(length);
                let mut part = &bytes[start as usize..at as usize];
                let record = ferrook_core::record::GameRecord::read_from;
                while record(&mut part).unwrap().is_some() {
                    games += 1;
                }
            }
            assert_eq!((at as usize, games), (bytes.len(), 50));
            let last = cut.len() - 1;
            assert!(
                cut[..last]
                    .iter()
                    .all(|&(_, length)| length as usize >= least)
            );
        }
        // A file cut short within its last game ends with the one before.
        for missing in [1, 4, 30, 50] {
            let cut = stretches(&bytes[..bytes.len() - missing], 1);
            assert_eq!(cut.len(), 49);
        }
        assert!(stretches(&[], 1).is_empty());
    }

    #[test]
    fn a_pass_replays_every_recorded_game_once() {
        let name = format!("ferrook-unpack-records-{}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&folder).unwrap();
        let mut score = 0;
        for (number, count) in [3, 5, 4].into_iter().enumerate() {
            let bytes = records(count, &mut score);
            std::fs::write(folder.join(format!("{number}.games")), bytes).unwrap();
        }
        std::fs::write(folder.join("1.txt"), "what datagen logs").unwrap();
        let folders = [folder.to_str().unwrap().to_owned()];
        let games = Unpacked::new(&[], &[], &folders, 1, Wanted::default()).unwrap();
        let games = Unpacked { pool: 0, ..games };
        let all = score as usize;
        assert_eq!((games.positions(), games.chunks.len()), (all, 3));
        let mut seen = Vec::new();
        games.read(0, 0, 1, |part| {
            seen.extend(part.iter().map(|position| position.score as usize));
            seen.len() >= 3 * all
        });
        for pass in seen.chunks(all).take(3) {
            let mut sorted = pass.to_vec();
            sorted.sort_unstable();
            assert!(sorted == Vec::from_iter(0..all));
        }
        assert!(Unpacked::new(&[], &[], &["nowhere".to_owned()], 1, Wanted::default()).is_err());
        for number in 0..3 {
            std::fs::remove_file(folder.join(format!("{number}.games"))).unwrap();
        }
        assert!(Unpacked::new(&[], &[], &folders, 1, Wanted::default()).is_err());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
