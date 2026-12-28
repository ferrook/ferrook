// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `pool`: turns any amount of training data into one shuffled bulletformat
//! file: game records, converted as `convert` converts them, and
//! bulletformat files made before.
//!
//! ```text
//! pool --out <file> --dir <folder> [--seed <n>] [--buckets <n>] [--threads <n>]
//!      [--max-score <cp>] [--augment] [--data <bulletformat file>]...
//!      [--list <text file>]... [<games file>...]
//! ```
//!
//! `--list` names a text file of games files, one a line, for more of them
//! than a command line holds; they count as given in its place.
//!
//! `convert` holds everything it shuffles in memory (32 bytes a position),
//! and `interleave` needs each input shuffled, and all of them on disk beside
//! its output. This tool shuffles through the disk instead:
//! 1. Every thread takes inputs in turn (a game file, or a stretch of a
//!    data file) and writes each position to one of `--buckets` files in
//!    `--dir`, chosen at random for that position alone.
//! 2. Each bucket is read back, shuffled in memory (Fisher–Yates), appended
//!    to `--out` and deleted.
//!
//! So memory holds a few buckets at a time, and the disk, beyond the inputs,
//! little more than the output's size.
//!
//! Every order of all the positions is then equally likely. Give each
//! position an independent, uniformly random real number below the number of
//! buckets: its whole part is its bucket, and within a bucket, sorting by
//! the fractional parts gives a uniformly random order, as Fisher–Yates
//! does; sorting everything by the numbers gives a uniformly random order of
//! everything. (The bias of `SplitMix64::below` is at most the number of
//! buckets, or of a bucket's positions, over 2⁶⁴.)
//!
//! The method is C. R. Rao's ("Generation of random permutations of given
//! number of elements using random sampling numbers", Sankhyā A, 1961) and M.
//! Sandelius's ("A simple randomization procedure", J. R. Stat. Soc. B,
//! 1962), who proved it uniform; P. Sanders ("Random permutations on
//! distributed, external and hierarchical memory", Inf. Process. Lett.,
//! 1998) applies it to data larger than memory, as M. Penschuck describes in a
//! paper on shuffling in parallel and in place (arXiv:2302.03317, section 2.2).
//!
//! The output depends only on the inputs, their order and the options, not on
//! the threads: each input has random streams of its own, and a bucket's
//! segments, written as the threads fill them, are put in the order of their
//! inputs before the shuffle.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};

use bulletformat::{BulletFormat, ChessBoard};
use ferrook_core::rng::SplitMix64;

use crate::games::{Counts, Keep};

mod board;
mod games;
mod symmetry;

const USAGE: &str = "usage: pool --out <file> --dir <folder> [--seed <n>] [--buckets <n>] \
     [--threads <n>] [--max-score <cp>] [--augment] [--data <bulletformat file>]... \
     [--list <text file>]... [<games file>...]";

/// The size of one position in bulletformat.
const RECORD: usize = size_of::<ChessBoard>();
const _: () = assert!(RECORD == 32);

/// Positions a thread gathers for one bucket before it writes them.
const SEGMENT: usize = 4_096;

/// The bytes before each segment: its input's number, its own number among
/// that input's segments in the bucket, and its positions, 32 bits each,
/// then 4 unused.
const HEADER: usize = 16;

/// Positions of a data file that a thread takes at a time: 512 MiB.
const STRETCH: u64 = 1 << 24;

/// Buckets shuffled in memory at once, at most.
const TOGETHER: usize = 8;

struct Options {
    out: PathBuf,
    dir: PathBuf,
    seed: u64,
    buckets: usize,
    threads: usize,
    keep: Keep,
    data: Vec<String>,
    games: Vec<String>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: PathBuf::new(),
        dir: PathBuf::new(),
        seed: 1,
        buckets: 128,
        threads: std::thread::available_parallelism().map_or(1, |threads| threads.get()),
        keep: Keep {
            max_score: 3_000,
            augment: false,
            first: usize::MAX,
        },
        data: Vec::new(),
        games: Vec::new(),
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        let mut number = || -> Result<u64, String> {
            value()?
                .parse()
                .map_err(|_| format!("{arg} needs a number"))
        };
        match arg.as_str() {
            "--out" => options.out = value()?.into(),
            "--dir" => options.dir = value()?.into(),
            "--data" => options.data.push(value()?.clone()),
            "--list" => {
                let list = value()?;
                let text = fs::read_to_string(list).map_err(|why| format!("{list}: {why}"))?;
                let paths = text.lines().map(str::trim).filter(|line| !line.is_empty());
                options.games.extend(paths.map(str::to_string));
            }
            "--augment" => options.keep.augment = true,
            "--seed" => options.seed = number()?,
            "--buckets" => options.buckets = number()?.clamp(1, 4_096) as usize,
            "--threads" => options.threads = number()?.clamp(1, 1_024) as usize,
            "--max-score" => {
                options.keep.max_score =
                    value()?.parse().map_err(|_| "--max-score needs a number")?;
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            input => options.games.push(input.to_string()),
        }
    }
    if options.out.as_os_str().is_empty() || options.dir.as_os_str().is_empty() {
        return Err("--out and --dir are required".into());
    }
    if options.data.is_empty() && options.games.is_empty() {
        return Err("at least one games file or --data file is required".into());
    }
    Ok(options)
}

/// One input, as the threads take them.
enum Input {
    Games(String),
    /// The positions from `start` up to `end` of a data file.
    Data {
        path: String,
        start: u64,
        end: u64,
    },
}

impl Input {
    fn path(&self) -> &str {
        match self {
            Input::Games(path) | Input::Data { path, .. } => path,
        }
    }
}

/// The inputs in the order the output depends on: the games files as given,
/// then the data files as given, each cut into stretches.
fn inputs(options: &Options) -> io::Result<Vec<Input>> {
    let mut inputs: Vec<Input> = options.games.iter().cloned().map(Input::Games).collect();
    for path in &options.data {
        let bytes = fs::metadata(path)?.len();
        if bytes % RECORD as u64 != 0 {
            return Err(io::Error::other(format!(
                "{path}: {bytes} bytes, not a whole number of {RECORD}-byte positions"
            )));
        }
        let positions = bytes / RECORD as u64;
        for start in (0..positions).step_by(STRETCH as usize) {
            inputs.push(Input::Data {
                path: path.clone(),
                start,
                end: (start + STRETCH).min(positions),
            });
        }
    }
    Ok(inputs)
}

/// One thread's way of putting positions into the bucket files.
struct Sorter<'a> {
    files: &'a [Mutex<File>],
    /// For each bucket, the segment being gathered, its header left blank.
    segments: Vec<Vec<u8>>,
    /// For each bucket, how many segments of the current input it has got.
    numbers: Vec<u32>,
    input: u32,
    choice: SplitMix64,
    /// The positions put, over every input.
    put: u64,
}

impl<'a> Sorter<'a> {
    fn new(files: &'a [Mutex<File>]) -> Sorter<'a> {
        let blank = || {
            let mut segment = Vec::with_capacity(HEADER + SEGMENT * RECORD);
            segment.resize(HEADER, 0);
            segment
        };
        Sorter {
            files,
            segments: files.iter().map(|_| blank()).collect(),
            numbers: vec![0; files.len()],
            input: 0,
            choice: SplitMix64::new(0),
            put: 0,
        }
    }

    /// Turns to input number `input`, whose positions `choice` sorts.
    fn begin(&mut self, input: usize, choice: SplitMix64) {
        self.input = u32::try_from(input).expect("fewer than 2^32 inputs");
        self.choice = choice;
        self.numbers.fill(0);
    }

    fn put(&mut self, record: &[u8]) -> io::Result<()> {
        debug_assert_eq!(record.len(), RECORD);
        let bucket = self.choice.below(self.files.len() as u64) as usize;
        self.segments[bucket].extend_from_slice(record);
        self.put += 1;
        if self.segments[bucket].len() == HEADER + SEGMENT * RECORD {
            self.flush(bucket)?;
        }
        Ok(())
    }

    fn flush(&mut self, bucket: usize) -> io::Result<()> {
        let segment = &mut self.segments[bucket];
        let records = (segment.len() - HEADER) / RECORD;
        if records == 0 {
            return Ok(());
        }
        segment[0..4].copy_from_slice(&self.input.to_le_bytes());
        segment[4..8].copy_from_slice(&self.numbers[bucket].to_le_bytes());
        segment[8..12].copy_from_slice(&(records as u32).to_le_bytes());
        self.files[bucket]
            .lock()
            .expect("no thread panics while it writes")
            .write_all(segment)?;
        segment.truncate(HEADER);
        self.numbers[bucket] += 1;
        Ok(())
    }

    /// Writes what is left of the current input.
    fn end(&mut self) -> io::Result<()> {
        (0..self.files.len()).try_for_each(|bucket| self.flush(bucket))
    }
}

/// Copies the positions of one stretch of a data file into the buckets.
fn copy(path: &str, start: u64, end: u64, sorter: &mut Sorter) -> io::Result<()> {
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(start * RECORD as u64))?;
    let mut reader = BufReader::with_capacity(1 << 20, file).take((end - start) * RECORD as u64);
    let mut record = [0u8; RECORD];
    for _ in start..end {
        reader.read_exact(&mut record)?;
        sorter.put(&record)?;
    }
    Ok(())
}

/// The first pass: every input's positions into the bucket files, on
/// `threads` threads. Returns the games' counts and the positions put.
fn scatter(
    options: &Options,
    inputs: &[Input],
    files: &[Mutex<File>],
) -> io::Result<(Counts, u64)> {
    // Each input's own streams: one chooses buckets, the other symmetries.
    let mut keys = SplitMix64::new(options.seed);
    let streams: Vec<[u64; 2]> = inputs
        .iter()
        .map(|_| [keys.next_u64(), keys.next_u64()])
        .collect();
    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let failed = AtomicBool::new(false);
    let work = || -> io::Result<(Counts, u64)> {
        let mut sorter = Sorter::new(files);
        let mut counts = Counts::default();
        while !failed.load(Relaxed) {
            let i = next.fetch_add(1, Relaxed);
            let Some(input) = inputs.get(i) else {
                break;
            };
            sorter.begin(i, SplitMix64::new(streams[i][0]));
            let result = match input {
                Input::Games(path) => {
                    let mut turns = SplitMix64::new(streams[i][1]);
                    let mut outcome = Ok(());
                    games::read(path, &options.keep, &mut turns, &mut counts, |board| {
                        if outcome.is_ok() {
                            outcome = sorter
                                .put(ChessBoard::as_bytes_slice(std::slice::from_ref(&board)));
                        }
                    })
                    .and(outcome)
                }
                Input::Data { path, start, end } => copy(path, *start, *end, &mut sorter),
            };
            if let Err(why) = result.and_then(|()| sorter.end()) {
                failed.store(true, Relaxed);
                return Err(io::Error::other(format!("{}: {why}", input.path())));
            }
            let finished = done.fetch_add(1, Relaxed) + 1;
            if finished.is_multiple_of(inputs.len().div_ceil(20)) {
                eprintln!("sorted {finished} of {} inputs", inputs.len());
            }
        }
        Ok((counts, sorter.put))
    };
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..options.threads).map(|_| scope.spawn(work)).collect();
        let mut total = (Counts::default(), 0);
        for worker in workers {
            let (counts, put) = worker.join().expect("a worker does not panic")?;
            total.0.add(&counts);
            total.1 += put;
        }
        Ok(total)
    })
}

/// A bucket's positions in a uniformly random order that `seed` fixes.
fn shuffled(path: &Path, seed: u64) -> io::Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    let damaged = || io::Error::other(format!("{}: damaged", path.display()));
    let field = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    // The segments' places in the file, in the order of their inputs, then
    // of their numbers.
    let mut segments = Vec::new();
    let mut at = 0;
    while at < bytes.len() {
        let (Some(input), Some(number), Some(records)) = (field(at), field(at + 4), field(at + 8))
        else {
            return Err(damaged());
        };
        let start = at + HEADER;
        let end = start + records as usize * RECORD;
        segments.push((input, number, bytes.get(start..end).ok_or_else(damaged)?));
        at = end;
    }
    segments.sort_unstable_by_key(|&(input, number, _)| (input, number));
    let mut records: Vec<[u8; RECORD]> = Vec::with_capacity(bytes.len() / RECORD);
    for (_, _, segment) in segments {
        records.extend_from_slice(segment.as_chunks().0);
    }
    drop(bytes);
    let mut rng = SplitMix64::new(seed);
    for i in (1..records.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        records.swap(i, j);
    }
    Ok(records.into_flattened())
}

/// The second pass: the buckets, shuffled, one after another into the output
/// file, each deleted once written. Returns the positions written.
fn gather(options: &Options, paths: &[PathBuf]) -> io::Result<u64> {
    let mut keys = SplitMix64::new(options.seed ^ 0x6A09_E667_F3BC_C908);
    let seeds: Vec<u64> = paths.iter().map(|_| keys.next_u64()).collect();
    let mut out = BufWriter::with_capacity(16 << 20, File::create(&options.out)?);
    let mut written = 0;
    let buckets: Vec<usize> = (0..paths.len()).collect();
    for group in buckets.chunks(options.threads.min(TOGETHER)) {
        let parts: Vec<io::Result<Vec<u8>>> = std::thread::scope(|scope| {
            let workers: Vec<_> = group
                .iter()
                .map(|&bucket| {
                    let (path, seed) = (&paths[bucket], seeds[bucket]);
                    scope.spawn(move || shuffled(path, seed))
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().expect("a worker does not panic"))
                .collect()
        });
        for (&bucket, part) in group.iter().zip(parts) {
            let part = part?;
            out.write_all(&part)?;
            written += (part.len() / RECORD) as u64;
            fs::remove_file(&paths[bucket])?;
        }
        eprintln!(
            "wrote {} of {} buckets",
            group[group.len() - 1] + 1,
            paths.len()
        );
    }
    out.flush()?;
    Ok(written)
}

fn pool(options: &Options) -> io::Result<()> {
    let inputs = inputs(options)?;
    fs::create_dir_all(&options.dir)?;
    let paths: Vec<PathBuf> = (0..options.buckets)
        .map(|bucket| options.dir.join(format!("bucket-{bucket}.part")))
        .collect();
    // Buckets left from another run would be shuffled into this one's
    // output, so they are never opened.
    let files = paths
        .iter()
        .map(|path| {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path)
                .map(Mutex::new)
                .map_err(|why| io::Error::other(format!("{}: {why}", path.display())))
        })
        .collect::<io::Result<Vec<_>>>()?;
    let (counts, put) = scatter(options, &inputs, &files)?;
    drop(files);
    let written = gather(options, &paths)?;
    // Only what pool made goes; a folder with anything else in it stays.
    let _ = fs::remove_dir(&options.dir);
    let copied = put - counts.kept;
    eprintln!(
        "{}\npooled {written} positions, {copied} of them from {} data files, into {}",
        counts.summary(options.keep.max_score),
        options.data.len(),
        options.out.display()
    );
    if written != put {
        return Err(io::Error::other(format!(
            "{put} positions went into the buckets, {written} came out"
        )));
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = match parse(&args) {
        Ok(options) => options,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match pool(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("pool failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::Position;
    use ferrook_core::record::{GameRecord, GameResult};

    /// A folder of its own for a test, empty at the start.
    fn folder(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("ferrook-pool-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn options(folder: &Path, threads: usize, seed: u64, buckets: usize) -> Options {
        Options {
            out: folder.join(format!("out-{threads}-{seed}-{buckets}.data")),
            dir: folder.join("buckets"),
            seed,
            buckets,
            threads,
            keep: Keep {
                max_score: 3_000,
                augment: false,
                first: usize::MAX,
            },
            data: Vec::new(),
            games: Vec::new(),
        }
    }

    fn records(bytes: &[u8]) -> Vec<[u8; RECORD]> {
        assert!(bytes.len().is_multiple_of(RECORD));
        bytes.as_chunks().0.to_vec()
    }

    fn pooled(options: &Options) -> Vec<[u8; RECORD]> {
        pool(options).unwrap();
        records(&fs::read(&options.out).unwrap())
    }

    /// Data files of numbered positions, 100,003 in all, of several sizes.
    fn numbered(folder: &Path) -> Vec<String> {
        let mut next = 0u64;
        [70_001, 0, 1, 30_001]
            .into_iter()
            .enumerate()
            .map(|(i, count)| {
                let mut bytes = Vec::new();
                for _ in 0..count {
                    let mut record = [0u8; RECORD];
                    record[..8].copy_from_slice(&next.to_le_bytes());
                    bytes.extend_from_slice(&record);
                    next += 1;
                }
                let path = folder.join(format!("numbered-{i}.data"));
                fs::write(&path, bytes).unwrap();
                path.to_str().unwrap().to_string()
            })
            .collect()
    }

    #[test]
    fn a_pool_holds_its_inputs_in_an_order_the_threads_do_not_change() {
        let folder = folder("order");
        let data = numbered(&folder);
        let run = |threads, seed, buckets| {
            let mut options = options(&folder, threads, seed, buckets);
            options.data = data.clone();
            pooled(&options)
        };
        let one = run(1, 7, 16);
        let mut sorted = one.clone();
        sorted.sort_unstable();
        let mut all: Vec<[u8; RECORD]> = data
            .iter()
            .flat_map(|path| records(&fs::read(path).unwrap()))
            .collect();
        assert_eq!(all.len(), 100_003);
        all.sort_unstable();
        assert_eq!(sorted, all, "every position once");
        assert_eq!(run(6, 7, 16), one, "six threads");
        assert_ne!(run(6, 8, 16), one, "another seed");
        assert!(!folder.join("buckets").exists(), "the buckets are gone");
        // In order, positions 0 to 999 would come first: mixed, about 1 in
        // 100 of the first 10,000 are among them (the seed is fixed, so this
        // cannot fail by chance).
        let early = one[..10_000]
            .iter()
            .filter(|record| u64::from_le_bytes(record[..8].try_into().unwrap()) < 1_000)
            .count();
        assert!((50..=150).contains(&early), "{early} of the first thousand");
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn positions_spread_evenly_over_the_buckets() {
        let folder = folder("spread");
        let paths: Vec<PathBuf> = (0..32).map(|b| folder.join(format!("{b}.part"))).collect();
        let files: Vec<Mutex<File>> = paths
            .iter()
            .map(|path| Mutex::new(File::create(path).unwrap()))
            .collect();
        let mut sorter = Sorter::new(&files);
        sorter.begin(0, SplitMix64::new(9));
        for _ in 0..320_000 {
            sorter.put(&[0; RECORD]).unwrap();
        }
        sorter.end().unwrap();
        for path in &paths {
            let count = shuffled(path, 1).unwrap().len() / RECORD;
            // 10,000 on average, with a standard deviation near 98.
            assert!((9_500..=10_500).contains(&count), "{count} in a bucket");
        }
        fs::remove_dir_all(folder).unwrap();
    }

    /// Random games of up to 80 plies, scores up to 200 cp either way.
    fn game(rng: &mut SplitMix64) -> GameRecord {
        let mut position = Position::startpos();
        let mut moves = Vec::new();
        for _ in 0..80 {
            let legal = position.legal_moves();
            if legal.is_empty() {
                break;
            }
            let mv = legal[rng.below(legal.len() as u64) as usize];
            moves.push((mv, rng.below(401) as i16 - 200));
            position.play(mv);
        }
        GameRecord {
            start: Position::startpos(),
            moves,
            result: GameResult::Draw,
        }
    }

    #[test]
    fn games_give_the_positions_convert_keeps() {
        let folder = folder("games");
        let mut rng = SplitMix64::new(11);
        let mut paths = Vec::new();
        for i in 0..5 {
            let path = folder.join(format!("{i}.games"));
            let mut file = BufWriter::new(File::create(&path).unwrap());
            for _ in 0..rng.below(20) + 1 {
                game(&mut rng).write_to(&mut file).unwrap();
            }
            paths.push(path.to_str().unwrap().to_string());
        }
        let mut options = options(&folder, 3, 2, 4);
        options.games = paths.clone();
        let mut actual = pooled(&options);
        actual.sort_unstable();
        let mut expected = Vec::new();
        let mut counts = Counts::default();
        for path in &paths {
            let mut turns = SplitMix64::new(0);
            games::read(path, &options.keep, &mut turns, &mut counts, |board| {
                expected.push(records(ChessBoard::as_bytes_slice(std::slice::from_ref(&board)))[0]);
            })
            .unwrap();
        }
        expected.sort_unstable();
        assert!(expected.len() > 1_000, "{} positions", expected.len());
        assert_eq!(actual, expected);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_list_names_games_files_where_it_stands() {
        let folder = folder("list");
        let list = folder.join("games.txt");
        fs::write(&list, "one.games\r\n\n  two.games \n").unwrap();
        let args = ["--out", "o", "--dir", "d", "zero.games", "--list"]
            .into_iter()
            .chain([list.to_str().unwrap(), "three.games"])
            .map(str::to_string)
            .collect::<Vec<_>>();
        let options = parse(&args).unwrap();
        assert_eq!(
            options.games,
            ["zero.games", "one.games", "two.games", "three.games"]
        );
        assert!(
            parse(&["--out", "o", "--dir", "d", "--list", "no-such-file"].map(String::from))
                .is_err()
        );
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn a_folder_with_buckets_in_it_is_refused() {
        let folder = folder("stale");
        let mut options = options(&folder, 1, 1, 2);
        options.data = numbered(&folder);
        fs::create_dir_all(&options.dir).unwrap();
        fs::write(options.dir.join("bucket-1.part"), b"left over").unwrap();
        let error = pool(&options).unwrap_err().to_string();
        assert!(error.contains("bucket-1.part"), "{error}");
        fs::remove_dir_all(folder).unwrap();
    }
}
