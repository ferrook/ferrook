// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `ferrook datagen`: self-play games that become training data for the
//! evaluation network.
//!
//! Each game starts from the standard position, or from a random position of a
//! book, which may hold positions of Chess960 too, followed by a few uniformly
//! random legal moves, so that games differ. An opening that a short search
//! already scores beyond [`OPENING_MAX_SCORE`] for either side is thrown away.
//! Then the engine plays both sides, searching each move to a soft limit of
//! nodes, after which no new iteration starts, with a hard limit ten times
//! larger. Each move is recorded with the score of the position it was played
//! from, in the format of [`ferrook_core::record`].
//!
//! A game ends by the rules (checkmate, stalemate, threefold repetition, the
//! fifty-move rule, insufficient material) or by adjudication:
//! - a win when the search finds a mate, or when the score stays beyond
//!   [`WIN_SCORE`] for the same side for [`WIN_PLIES`] plies in a row;
//! - a draw once [`DRAW_MIN_PLY`] plies have been played and the score stays
//!   within [`DRAW_SCORE`] of zero for [`DRAW_PLIES`] plies in a row, or
//!   after [`MAX_PLIES`] plies.
//!
//! Positions are not filtered here: the trainer chooses which to keep, for
//! example none in check and none whose move captures.
//!
//! Each thread writes its games to its own file, `<seed>-<thread>.games` in
//! the output directory, and draws its own random numbers from the seed, so
//! the games a thread plays depend only on the options. `<seed>.txt` records
//! the options.
//!
//! With `--searched <dir>`, `--take` of the positions that a move's search
//! evaluated are drawn at random as well (see [`crate::sample`]). Each is
//! searched in its turn, with the same limits but tables of its own, so that
//! the games stay as they are without it, and goes to a file of the same name
//! in that directory as a game of one move, its best one. Nobody played on
//! from there, so the record's result, a draw, means nothing. The trainer
//! takes such positions with `--scored`, but not those whose best move
//! captures or promotes, more than a third: a position is left out as soon as
//! a tenth of the nodes says so.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ferrook_core::record::{GameRecord, GameResult};
use ferrook_core::rng::SplitMix64;
use ferrook_core::{Color, Position};

use crate::eval::{Score, is_insufficient_material};
use crate::nnue::{self, Network};
use crate::sample::Sample;
use crate::search::{Histories, MATE_BOUND, Outcome, Search};
use crate::time::Limits;
use crate::tt::TranspositionTable;

/// An opening scored beyond this, for either side, is thrown away.
pub const OPENING_MAX_SCORE: Score = 400;
/// A score beyond this for one side, held for [`WIN_PLIES`] plies, wins.
pub const WIN_SCORE: Score = 2_000;
pub const WIN_PLIES: u32 = 4;
/// From this ply on, a score within [`DRAW_SCORE`] of zero, held for
/// [`DRAW_PLIES`] plies, draws.
pub const DRAW_MIN_PLY: usize = 80;
pub const DRAW_SCORE: Score = 10;
pub const DRAW_PLIES: u32 = 10;
/// A game this long is a draw.
pub const MAX_PLIES: usize = 1_000;

const USAGE: &str = "usage: ferrook datagen --out <dir> --games <n> [--threads <n>] \
                     [--nodes <n>] [--seed <n>] [--plies <n>] [--hash <MiB>] [--book <file>] [--net <file>] \
                     [--searched <dir>] [--take <n>]";

/// What `ferrook datagen` was asked to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    pub out: PathBuf,
    /// Games to play, over all threads.
    pub games: u64,
    pub threads: usize,
    /// The soft node limit of each move's search.
    pub nodes: u64,
    pub seed: u64,
    /// Random moves played at the start of each game.
    pub plies: usize,
    pub hash_megabytes: usize,
    /// A file of starting positions, one FEN or EPD per line.
    pub book: Option<PathBuf>,
    /// The network to evaluate with, instead of the built-in one. The clean
    /// lineage's data must come from a clean network.
    pub net: Option<PathBuf>,
    /// Where to write positions that the searches evaluated, if anywhere.
    pub searched: Option<PathBuf>,
    /// How many of them each move brings.
    pub take: usize,
}

impl Options {
    /// Reads `--name value` pairs.
    pub fn parse(args: &[&str]) -> Result<Options, String> {
        let mut options = Options {
            out: PathBuf::new(),
            games: 0,
            threads: 1,
            nodes: 5_000,
            seed: 1,
            plies: 8,
            hash_megabytes: 8,
            book: None,
            net: None,
            searched: None,
            take: 8,
        };
        let mut out = None;
        let mut games = None;
        let mut pairs = args.chunks(2);
        for pair in &mut pairs {
            let [name, value] = pair else {
                return Err(format!("{} needs a value", pair[0]));
            };
            let number = || {
                value
                    .parse::<u64>()
                    .map_err(|_| format!("{name} needs a whole number, not {value}"))
            };
            match *name {
                "--out" => out = Some(PathBuf::from(value)),
                "--games" => games = Some(number()?),
                "--threads" => options.threads = number()?.max(1) as usize,
                "--nodes" => options.nodes = number()?.max(1),
                "--seed" => options.seed = number()?,
                "--plies" => options.plies = number()? as usize,
                "--hash" => options.hash_megabytes = number()?.max(1) as usize,
                "--book" => options.book = Some(PathBuf::from(value)),
                "--net" => options.net = Some(PathBuf::from(value)),
                "--searched" => options.searched = Some(PathBuf::from(value)),
                "--take" => options.take = number()?.max(1) as usize,
                _ => return Err(format!("unknown option {name}")),
            }
        }
        options.out = out.ok_or("--out is required")?;
        options.games = games.ok_or("--games is required")?;
        if options.searched.as_ref() == Some(&options.out) {
            return Err("--searched needs a folder of its own".into());
        }
        Ok(options)
    }
}

/// Runs `ferrook datagen` with the arguments after `datagen`.
pub fn run(args: &[&str]) -> ExitCode {
    let options = match Options::parse(args) {
        Ok(options) => options,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match generate(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("datagen failed: {error}");
            ExitCode::FAILURE
        }
    }
}

/// What the threads produced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub games: u64,
    pub positions: u64,
    /// Positions that the games' searches evaluated.
    pub searched: u64,
    /// Games won by White, drawn, won by Black.
    pub results: [u64; 3],
}

impl Totals {
    fn add(&mut self, other: Totals) {
        self.games += other.games;
        self.positions += other.positions;
        self.searched += other.searched;
        for (sum, count) in self.results.iter_mut().zip(other.results) {
            *sum += count;
        }
    }
}

fn generate(options: &Options) -> io::Result<()> {
    fs::create_dir_all(&options.out)?;
    if let Some(folder) = &options.searched {
        fs::create_dir_all(folder)?;
    }
    let book = match &options.book {
        Some(path) => read_book(path)?,
        None => Vec::new(),
    };
    if let Some(path) = &options.net {
        let network = Network::from_file(path)
            .map_err(|why| io::Error::new(io::ErrorKind::InvalidData, why))?;
        nnue::choose(Some(network));
    }
    let network = nnue::current();
    let folders = [Some(&options.out), options.searched.as_ref()];
    let mut logs = folders
        .into_iter()
        .flatten()
        .map(|folder| File::create_new(folder.join(format!("{}.txt", options.seed))))
        .collect::<io::Result<Vec<_>>>()?;
    let mut note = |line: &str| logs.iter_mut().try_for_each(|log| writeln!(log, "{line}"));
    note(&format!(
        "ferrook {} datagen: games {}, threads {}, soft nodes {} (hard {}), seed {}, random plies {}, \
         hash {} MiB, book {} ({} positions), network {} ({:016x}){}",
        env!("CARGO_PKG_VERSION"),
        options.games,
        options.threads,
        options.nodes,
        options.nodes * 10,
        options.seed,
        options.plies,
        options.hash_megabytes,
        options
            .book
            .as_ref()
            .map_or("none".into(), |path| path.display().to_string()),
        book.len(),
        network.name,
        network.hash,
        options.searched.as_ref().map_or(String::new(), |folder| {
            let take = options.take;
            format!(
                "; {take} positions of each move's search in {}",
                folder.display()
            )
        }),
    ))?;

    let next_game = AtomicU64::new(0);
    let positions = AtomicU64::new(0);
    let done = AtomicBool::new(false);
    let start = Instant::now();
    let totals = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..options.threads)
            .map(|thread| {
                let (next_game, positions, book) = (&next_game, &positions, &book);
                scope.spawn(move || worker(options, thread, book, next_game, positions))
            })
            .collect();
        let reporter = scope.spawn(|| report(&next_game, &positions, &done, options.games, start));
        let mut totals = Totals::default();
        let mut failure = None;
        for worker in workers {
            match worker.join().expect("a datagen thread panicked") {
                Ok(part) => totals.add(part),
                Err(error) => failure = Some(error),
            }
        }
        done.store(true, Ordering::Relaxed);
        reporter.thread().unpark();
        reporter.join().expect("the reporting thread panicked");
        failure.map_or(Ok(totals), Err)
    })?;
    let seconds = start.elapsed().as_secs_f64();
    let mut summary = format!(
        "{} games, {} positions in {:.0} s ({:.0} positions/s); White won {}, drew {}, Black won {}",
        totals.games,
        totals.positions,
        seconds,
        totals.positions as f64 / seconds.max(1e-9),
        totals.results[0],
        totals.results[1],
        totals.results[2],
    );
    if options.searched.is_some() {
        summary += &format!("; {} positions of their searches", totals.searched);
    }
    eprintln!("{summary}");
    note(&summary)
}

/// Prints progress every 30 seconds until `done`.
fn report(
    next_game: &AtomicU64,
    positions: &AtomicU64,
    done: &AtomicBool,
    games: u64,
    start: Instant,
) {
    while !done.load(Ordering::Relaxed) {
        std::thread::park_timeout(Duration::from_secs(30));
        let seconds = start.elapsed().as_secs_f64();
        let positions = positions.load(Ordering::Relaxed);
        eprintln!(
            "{} of {games} games started, {positions} positions, {:.0} positions/s",
            next_game.load(Ordering::Relaxed).min(games),
            positions as f64 / seconds.max(1e-9),
        );
    }
}

/// One FEN per line; an EPD line's operations after its four fields are
/// ignored. Blank lines and lines starting with `#` are skipped.
fn read_book(path: &Path) -> io::Result<Vec<Position>> {
    let text = fs::read_to_string(path)?;
    let mut book = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        let fen = if fields.len() >= 6 && fields[4..6].iter().all(|f| f.parse::<u32>().is_ok()) {
            fields[..6].join(" ")
        } else {
            fields[..fields.len().min(4)].join(" ")
        };
        let position = Position::from_chess960_fen(&fen).map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}:{}: {error}", path.display(), number + 1),
            )
        })?;
        book.push(position);
    }
    Ok(book)
}

/// Plays games until `next_game` reaches the total, appending them to this
/// thread's file.
fn worker(
    options: &Options,
    thread: usize,
    book: &[Position],
    next_game: &AtomicU64,
    positions: &AtomicU64,
) -> io::Result<Totals> {
    let create = |folder: &Path| {
        let path = folder.join(format!("{}-{thread}.games", options.seed));
        let file = OpenOptions::new().create_new(true).write(true).open(path)?;
        io::Result::Ok(BufWriter::new(file))
    };
    let mut file = create(&options.out)?;
    let mut searched_file = options.searched.as_deref().map(create).transpose()?;
    let seed = options
        .seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(thread as u64);
    let mut rng = SplitMix64::new(seed);
    let mut table = TranspositionTable::new(options.hash_megabytes);
    let mut searched = searched_file
        .is_some()
        .then(|| Searched::new(options, seed));
    let mut totals = Totals::default();
    while next_game.fetch_add(1, Ordering::Relaxed) < options.games {
        let record = loop {
            if let Some(record) = play_game(&mut rng, &mut table, options, book, &mut searched) {
                break record;
            }
        };
        record.write_to(&mut file)?;
        file.flush()?;
        if let (Some(searched), Some(file)) = (&mut searched, &mut searched_file) {
            totals.searched += searched.records.len() as u64;
            for record in searched.records.drain(..) {
                record.write_to(file)?;
            }
            file.flush()?;
        }
        totals.games += 1;
        totals.positions += record.moves.len() as u64;
        totals.results[match record.result {
            GameResult::WhiteWins => 0,
            GameResult::Draw => 1,
            GameResult::BlackWins => 2,
        }] += 1;
        positions.fetch_add(record.moves.len() as u64, Ordering::Relaxed);
    }
    Ok(totals)
}

/// Searches positions that the searches of a thread's games evaluated.
pub struct Searched {
    take: usize,
    rng: SplitMix64,
    table: TranspositionTable,
    histories: Histories,
    /// The present game's, each as a game of one move.
    records: Vec<GameRecord>,
}

impl Searched {
    fn new(options: &Options, seed: u64) -> Searched {
        Searched {
            take: options.take,
            // Another stream than the games' own.
            rng: SplitMix64::new(!seed),
            table: TranspositionTable::new(options.hash_megabytes),
            histories: Histories::new(),
            records: Vec::new(),
        }
    }

    /// Forgets the last game.
    fn new_game(&mut self) {
        self.table.clear();
        self.histories = Histories::new();
        self.records.clear();
    }

    /// Somewhere to put positions that the next move's search evaluates.
    fn sample(&mut self) -> Box<Sample> {
        Box::new(Sample::new(self.take, self.rng.next_u64()))
    }

    /// Records the quiet ones of `positions`, each with its best move and its
    /// score.
    fn label(&mut self, positions: Vec<Position>, limits: &Limits) {
        // Once for them all: for searches this short it takes a while.
        self.histories.age();
        let short = Limits {
            soft_nodes: limits.soft_nodes.map(|nodes| nodes / 10),
            ..limits.clone()
        };
        for position in positions {
            let mut found = None;
            // The full search goes on from what the short one left in the
            // table. Neither has a best move in mate and stalemate.
            for limits in [&short, limits] {
                let (table, histories) = (&self.table, &self.histories);
                let (outcome, _) = search(&position, &[], table, histories, limits, None);
                found = outcome
                    .best_move
                    .filter(|mv| !mv.is_capture() && mv.promotion().is_none())
                    .map(|mv| (mv, recorded(outcome.score)));
                if found.is_none() {
                    break;
                }
            }
            if let Some(found) = found {
                self.records.push(GameRecord {
                    start: position,
                    moves: vec![found],
                    result: GameResult::Draw,
                });
            }
        }
    }
}

/// A score as a record holds it.
fn recorded(score: Score) -> i16 {
    score.clamp(-32_000, 32_000) as i16
}

/// Searches `position`, which the game reached through the positions `keys`,
/// and fills `sample`, if there is one, from those that the search evaluates.
fn search(
    position: &Position,
    keys: &[u64],
    table: &TranspositionTable,
    histories: &Histories,
    limits: &Limits,
    sample: Option<Box<Sample>>,
) -> (Outcome, Option<Box<Sample>>) {
    let (stop, start) = (AtomicBool::new(false), Instant::now());
    let mut search = Search::new(
        table, histories, &stop, limits, position, keys, start, false,
    );
    search.sample = sample;
    let outcome = search.run(position);
    (outcome, search.sample.take())
}

/// Plays one game, or returns `None` if its random opening is unusable.
/// `searched` gets positions that its searches evaluated.
pub fn play_game(
    rng: &mut SplitMix64,
    table: &mut TranspositionTable,
    options: &Options,
    book: &[Position],
    searched: &mut Option<Searched>,
) -> Option<GameRecord> {
    let mut position = if book.is_empty() {
        Position::startpos()
    } else {
        book[rng.below(book.len() as u64) as usize].clone()
    };
    for _ in 0..options.plies {
        let moves = position.legal_moves();
        if moves.is_empty() {
            return None;
        }
        position.play(moves[rng.below(moves.len() as u64) as usize]);
    }
    if position.legal_moves().is_empty() || is_insufficient_material(&position) {
        return None;
    }

    table.clear();
    let mut histories = Histories::new();
    if let Some(searched) = searched {
        searched.new_game();
    }
    let limits = Limits {
        nodes: Some(options.nodes * 10),
        soft_nodes: Some(options.nodes),
        ..Limits::default()
    };
    histories.age();
    let (opening, _) = search(&position, &[], table, &histories, &limits, None);
    if opening.score.abs() > OPENING_MAX_SCORE {
        return None;
    }

    let start = position.clone();
    let mut keys: Vec<u64> = Vec::new();
    let mut moves = Vec::new();
    let (mut win_streak, mut draw_streak) = (0, 0);
    let mut last_winner: Option<Color> = None;
    let result = loop {
        if position.legal_moves().is_empty() {
            break if position.in_check() {
                GameResult::win_for(!position.side_to_move())
            } else {
                GameResult::Draw
            };
        }
        if position.halfmove_clock() >= 100
            || is_insufficient_material(&position)
            || is_threefold(&keys, &position)
            || moves.len() >= MAX_PLIES
        {
            break GameResult::Draw;
        }
        let sample = searched.as_mut().map(Searched::sample);
        histories.age();
        let (outcome, sample) = search(&position, &keys, table, &histories, &limits, sample);
        if let (Some(searched), Some(sample)) = (searched.as_mut(), sample) {
            searched.label(sample.into_kept(), &limits);
        }
        let mv = outcome
            .best_move
            .expect("a position with legal moves has a best move");
        let score = outcome.score;
        moves.push((mv, recorded(score)));

        let us = position.side_to_move();
        let leader = if score > 0 { us } else { !us };
        if score.abs() >= MATE_BOUND {
            break GameResult::win_for(leader);
        }
        if score.abs() >= WIN_SCORE {
            win_streak = if last_winner == Some(leader) {
                win_streak + 1
            } else {
                1
            };
            last_winner = Some(leader);
        } else {
            win_streak = 0;
            last_winner = None;
        }
        if win_streak >= WIN_PLIES {
            break GameResult::win_for(leader);
        }
        if moves.len() >= DRAW_MIN_PLY && score.abs() <= DRAW_SCORE {
            draw_streak += 1;
        } else {
            draw_streak = 0;
        }
        if draw_streak >= DRAW_PLIES {
            break GameResult::Draw;
        }

        keys.push(position.key());
        position.play(mv);
    };
    Some(GameRecord {
        start,
        moves,
        result,
    })
}

/// Whether `position` occurs for the third time, `keys` holding the game's
/// earlier positions. Only positions since the last capture or pawn move
/// can repeat it.
fn is_threefold(keys: &[u64], position: &Position) -> bool {
    let window = keys.len().min(usize::from(position.halfmove_clock()));
    keys[keys.len() - window..]
        .iter()
        .filter(|&&key| key == position.key())
        .count()
        >= 2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_parse() {
        let options =
            Options::parse(&["--out", "data", "--games", "10", "--threads", "4"]).unwrap();
        assert_eq!(options.out, PathBuf::from("data"));
        assert_eq!(
            (options.games, options.threads, options.nodes),
            (10, 4, 5_000)
        );
        assert!(Options::parse(&["--games", "10"]).is_err());
        assert!(Options::parse(&["--out", "data", "--games"]).is_err());
        assert!(Options::parse(&["--out", "data", "--games", "x"]).is_err());
        assert!(Options::parse(&["--out", "data", "--games", "1", "--colour", "red"]).is_err());
        assert!(Options::parse(&["--out", "x", "--games", "1", "--searched", "x"]).is_err());
        let args = [
            "--out",
            "x",
            "--games",
            "1",
            "--searched",
            "y",
            "--take",
            "3",
        ];
        let options = Options::parse(&args).unwrap();
        assert_eq!((options.searched, options.take), (Some("y".into()), 3));
    }

    #[test]
    fn a_book_may_hold_positions_of_chess960() {
        let path = std::env::temp_dir().join(format!("ferrook-book-{}.epd", std::process::id()));
        let lines = "# A comment, an opening with an operation, and an arrangement\n\n\
            rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - id \"1. e4 e5\";\n\
            bqnbrknr/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKNR w HEhe - 0 1\n";
        fs::write(&path, lines).unwrap();
        let book = read_book(&path);
        fs::remove_file(&path).unwrap();
        let fens: Vec<_> = book.unwrap().iter().map(Position::to_fen).collect();
        assert_eq!(
            fens,
            [
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 1",
                "bqnbrknr/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKNR w KQkq - 0 1",
            ]
        );
    }

    #[test]
    fn threefold_needs_a_third_occurrence_since_the_last_irreversible_move() {
        let mut position = Position::startpos();
        let mut keys = Vec::new();
        let mut occurrences = 1;
        for text in [
            "g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8",
        ] {
            keys.push(position.key());
            position.play(position.parse_move(text).unwrap());
            if position.key() == Position::startpos().key() {
                occurrences += 1;
                assert_eq!(is_threefold(&keys, &position), occurrences >= 3);
            }
        }
        assert_eq!(occurrences, 3);
    }

    #[test]
    fn games_are_legal_and_reproducible() {
        let options = Options {
            out: PathBuf::new(),
            games: 2,
            threads: 1,
            nodes: 200,
            seed: 7,
            plies: 8,
            hash_megabytes: 1,
            book: None,
            net: None,
            searched: None,
            take: 3,
        };
        let mut table = TranspositionTable::new(1);
        let play = |table: &mut TranspositionTable, searched: &mut Option<Searched>| {
            let mut rng = SplitMix64::new(options.seed);
            (0..2)
                .map(|_| {
                    loop {
                        if let Some(record) = play_game(&mut rng, table, &options, &[], searched) {
                            break record;
                        }
                    }
                })
                .collect::<Vec<_>>()
        };
        let first = play(&mut table, &mut None);
        // Positions drawn from the searches leave the games as they are.
        let mut searched = Some(Searched::new(&options, 7));
        assert_eq!(first, play(&mut table, &mut searched));
        let records = searched.unwrap().records;
        // Three were drawn for each move of the last game, some of them noisy.
        let moves = first.last().unwrap().moves.len();
        assert!((moves..3 * moves).contains(&records.len()));
        let mut again = Some(Searched::new(&options, 7));
        play(&mut table, &mut again);
        assert_eq!(records, again.unwrap().records);
        for record in &records {
            let replay = record.positions().expect("the move is legal");
            let [(_, mv, _)] = replay[..] else {
                panic!("{} moves", replay.len());
            };
            assert!(!mv.is_capture() && mv.promotion().is_none());
        }
        for record in &first {
            let replay = record.positions().expect("every move is legal");
            assert!(!replay.is_empty());
            // The game ended where the record says.
            let mut last = replay.last().unwrap().0.clone();
            last.play(replay.last().unwrap().1);
            let mate_or_stalemate = last.legal_moves().is_empty();
            if mate_or_stalemate && last.in_check() {
                assert_eq!(record.result, GameResult::win_for(!last.side_to_move()));
            }
            let mut bytes = Vec::new();
            record.write_to(&mut bytes).unwrap();
            assert_eq!(
                GameRecord::read_from(&mut bytes.as_slice())
                    .unwrap()
                    .as_ref(),
                Some(record)
            );
        }
    }
}
