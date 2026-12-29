// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The UCI protocol, as specified in "Description of the universal chess
//! interface (UCI)" by Rudolf Huber and Stefan Meyer-Kahlen, April 2006.
//!
//! The input thread reads commands and answers them. `go` starts the search
//! on a thread of its own, which prints `info` lines and the `bestmove`;
//! the transposition table moves into that thread and comes back when it
//! ends. `stop` sets a flag that the search reads. `isready` is answered at
//! once, even during a search. A command that changes the engine's state
//! while a search is running stops that search first, so every `go` still
//! gets exactly one `bestmove`. After `go infinite` the `bestmove` waits for
//! `stop`, even when the search has nothing left to do, as the protocol
//! asks.
//!
//! With the Threads option above 1, the search thread starts helpers that
//! search the same position through the shared transposition table (Lazy
//! SMP); it keeps the clock, reports for all of them, stops them when its
//! own search ends, and plays its own move. The threads learn together what
//! moves and evaluations are worth, and what they have learnt is kept from
//! one search to the next. With many threads that goes for those that run
//! near each other, if the option NumaPolicy lets it: see [`crate::numa`].
//!
//! Each `bestmove` names the reply that the search expects, and a GUI that
//! lets the engine ponder has it search the position after that reply with
//! `go ponder` while the opponent thinks. `ponderhit` says that the opponent
//! has played it: from then on the clock counts (see
//! [`Search::pondering`]).
//!
//! The clock that a `go` brings shows less than the last move left by what was
//! lost on the way: [`Delays`] takes a mean of that for the time manager.

use std::io::{self, BufRead};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, LazyLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ferrook_core::{Color, Move, Position};

use crate::memory::Backing;
use crate::numa::{Machine, Places};
use crate::output::say;
use crate::search::Histories;
use crate::threads::{Helpers, Task};
use crate::time::{Limits, MOVE_OVERHEAD};
use crate::tt::TranspositionTable;

const DEFAULT_HASH: usize = 16;
const MAX_HASH: usize = 1 << 20;
const MAX_THREADS: usize = 1024;
/// More than any position has moves (218).
const MAX_MULTI_PV: usize = 256;
const MAX_MOVE_OVERHEAD: u64 = 5_000;
/// The largest Syzygy tables there are, and SyzygyProbeLimit's default.
const MAX_SYZYGY_PIECES: u32 = 7;
/// The largest SyzygyProbeDepth.
const MAX_SYZYGY_DEPTH: u32 = 100;

/// The commands of the protocol. Words before the first of them on a line
/// are skipped, as the protocol asks.
const COMMANDS: [&str; 11] = [
    "uci",
    "debug",
    "isready",
    "setoption",
    "register",
    "ucinewgame",
    "position",
    "go",
    "stop",
    "ponderhit",
    "quit",
];

/// Reads commands from standard input until `quit` or the end of input.
pub fn run() {
    let mut engine = Engine::new();
    let mut input = io::stdin().lock();
    let mut line = Vec::new();
    // Not every GUI writes UTF-8: a path with an umlaut in it may come in the
    // code page of Windows. The engine will not find such a file, and says so.
    while input
        .read_until(b'\n', &mut line)
        .is_ok_and(|read| read > 0)
    {
        if !engine.handle(&String::from_utf8_lossy(&line)) {
            break;
        }
        line.clear();
    }
    engine.stop_search();
}

struct Engine {
    position: Position,
    /// Whether the game began from the usual starting position.
    usual_start: bool,
    /// The keys of the game's positions before the current one, oldest
    /// first.
    history: Vec<u64>,
    /// `None` while a search has it.
    table: Option<TranspositionTable>,
    /// What the game's searches have learnt about moves and evaluations, on
    /// each of the [`Places`] where they ran; `None` while a search has it.
    histories: Option<Vec<Histories>>,
    hash_megabytes: usize,
    /// The Threads option, and all of them but the main search's, which
    /// starts anew every time.
    threads: usize,
    helpers: Helpers,
    /// The machine's groups of cores; none if NumaPolicy says so.
    machine: LazyLock<Machine>,
    /// The Move Overhead option: the milliseconds that a move may lose at most
    /// between the engine and the GUI's clock.
    move_overhead: u64,
    /// The SyzygyProbeLimit, SyzygyProbeDepth and Syzygy50MoveRule options
    /// (SyzygyPath opens the tables at once: see [`crate::tablebase`]).
    syzygy_probe_limit: u32,
    syzygy_probe_depth: u32,
    syzygy_rule50: bool,
    /// The UCI_ShowWDL, MultiPV and UCI_Chess960 options.
    show_wdl: bool,
    multi_pv: usize,
    chess960: bool,
    stop: Arc<AtomicBool>,
    /// Set from `go ponder` until `ponderhit`.
    pondering: Arc<AtomicBool>,
    worker: Option<JoinHandle<Ended>>,
    delays: Delays,
}

/// What a search hands back: the table, the histories, and when it printed its
/// `bestmove`.
type Ended = (TranspositionTable, Vec<Histories>, Option<Instant>);

/// The most that one move counts for in [`Delays`], in milliseconds, unless the
/// Move Overhead option allows for more.
const MAX_DELAY: i64 = 1_000;

/// What the engine's moves lose between its `bestmove` and the GUI's clock, and
/// between that clock and the next `go`.
#[derive(Default)]
struct Delays {
    /// The clock of the last `go`, if it brought one.
    last: Option<Clock>,
    /// When the last search printed its `bestmove`.
    answered: Option<Instant>,
    /// The mean so far, in sixteenths of a millisecond; the last moves count
    /// the most.
    mean: Option<i64>,
}

/// A clock of the side to move.
struct Clock {
    side: Color,
    /// The move's number, as in a FEN.
    number: u16,
    /// What it shows, in milliseconds, and what the move adds to it.
    time: u64,
    increment: u64,
    /// Whether it came with a `go ponder`.
    pondered: bool,
    /// Since when it runs: from `go` or from `ponderhit` on.
    started: Option<Instant>,
}

impl Delays {
    /// A `go` has brought `now`: learns from it what the last move lost, if it
    /// is the clock after that move. `overhead` is the Move Overhead option.
    fn learn(&mut self, now: Option<Clock>, overhead: u64) {
        let (last, answered) = (self.last.take(), self.answered.take());
        if let (Some(now), Some(last), Some(answered)) = (&now, last, answered)
            && let Some(lost) = last.lost(answered, now)
        {
            let overhead = overhead as i64;
            let lost = 16 * lost.min(overhead.max(MAX_DELAY));
            // The first move is the least typical one: if it has lost more than
            // the option allows for, it counts as if the mean had been that.
            let mean = self.mean.unwrap_or(lost.min(16 * overhead));
            self.mean = Some((3 * mean + lost) / 4);
        }
        self.last = now;
    }

    /// What a move loses, in milliseconds, if that is known.
    fn per_move(&self) -> Option<u64> {
        self.mean.map(|mean| (mean.max(0) as u64).div_ceil(16))
    }
}

impl Clock {
    /// The clock of `limits` for the side to move in `position`, which runs
    /// from `start` on unless the engine is to ponder first.
    fn of(limits: &Limits, position: &Position, start: Instant) -> Option<Clock> {
        let side = position.side_to_move();
        let (time, increment) = match side {
            Color::White => (limits.white_time, limits.white_increment),
            Color::Black => (limits.black_time, limits.black_increment),
        };
        Some(Clock {
            side,
            number: position.fullmove_number(),
            time: time?,
            increment,
            pondered: limits.ponder,
            started: (!limits.ponder).then_some(start),
        })
    }

    /// How many milliseconds are missing on `next`, the clock a move later, if
    /// this one stopped when the move was `answered`; fewer than none where a
    /// GUI rounds its clocks, to whole seconds even, which the mean evens out.
    /// `None` if that cannot be told:
    /// - if `next` is not the clock a move later, or one of another kind: for a
    ///   `go ponder` some programs send a clock that they have worked out
    ///   themselves, and what the last move lost is not in it;
    /// - if it shows far more than was left, as a new period has begun then;
    /// - if it shows what this one did, though a move adds to it: on a clock
    ///   with a delay instead of an increment a quick move costs nothing.
    fn lost(&self, answered: Instant, next: &Clock) -> Option<i64> {
        let used = answered.saturating_duration_since(self.started?);
        let left = (self.time + self.increment).saturating_sub(used.as_millis() as u64);
        let follows = next.side == self.side
            && next.number == self.number.saturating_add(1)
            && next.pondered == self.pondered;
        let stands = self.increment > 0 && next.time == self.time;
        let lost = left as i64 - next.time as i64;
        (follows && !stands && lost >= -MAX_DELAY).then_some(lost)
    }
}

impl Engine {
    fn new() -> Engine {
        Engine {
            position: Position::startpos(),
            usual_start: true,
            history: Vec::new(),
            table: Some(TranspositionTable::new(DEFAULT_HASH)),
            histories: Some(vec![Histories::new()]),
            hash_megabytes: DEFAULT_HASH,
            threads: 1,
            helpers: Helpers::default(),
            machine: LazyLock::new(Machine::this),
            move_overhead: MOVE_OVERHEAD,
            syzygy_probe_limit: MAX_SYZYGY_PIECES,
            syzygy_probe_depth: 1,
            syzygy_rule50: true,
            show_wdl: false,
            multi_pv: 1,
            chess960: false,
            stop: Arc::new(AtomicBool::new(false)),
            pondering: Arc::new(AtomicBool::new(false)),
            worker: None,
            delays: Delays::default(),
        }
    }

    /// Handles one line of input, and returns `false` once the engine
    /// should quit.
    fn handle(&mut self, line: &str) -> bool {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(start) = words.iter().position(|word| COMMANDS.contains(word)) else {
            return true;
        };
        let args = &words[start + 1..];
        match words[start] {
            "uci" => identify(),
            "isready" => {
                // The first use of the built-in networks unpacks them: better
                // here than on the first move's clock.
                let _ = (crate::nnue::current(), crate::nnue::for_many());
                say!("readyok");
            }
            "ucinewgame" => {
                self.stop_search();
                self.forget();
                // The way to the GUI stays the same, but not its clock.
                self.delays.last = None;
            }
            "position" => {
                // Without waiting for the helpers of the last search, as the
                // clock may be running already, and only `go` tells from when
                // on to count.
                self.tell_to_stop();
                self.set_position(args);
            }
            "go" => {
                // The clock runs from the moment the command arrives.
                let received = Instant::now();
                self.stop_search();
                self.go(args, received);
            }
            "stop" => self.stop_search(),
            "ponderhit" => {
                if let Some(clock) = &mut self.delays.last {
                    clock.started.get_or_insert_with(Instant::now);
                }
                self.pondering.store(false, Ordering::Relaxed);
                // Wake a search that is holding its bestmove back.
                if let Some(worker) = &self.worker {
                    worker.thread().unpark();
                }
            }
            "setoption" => {
                self.stop_search();
                self.set_option(args);
            }
            "quit" => return false,
            // debug and register need no answer.
            _ => {}
        }
        true
    }

    fn table_mut(&mut self) -> &mut TranspositionTable {
        let megabytes = self.hash_megabytes;
        self.table
            .get_or_insert_with(|| TranspositionTable::new(megabytes))
    }

    /// Forgets everything that earlier searches found.
    fn forget(&mut self) {
        self.table_mut().clear();
        // Where there are several places, each makes its own next time.
        self.histories = Some(match self.places(self.threads).count() {
            1 => vec![Histories::new()],
            _ => Vec::new(),
        });
    }

    /// Where `threads` threads run.
    fn places(&self, threads: usize) -> Places {
        match threads {
            1 => Places::default(),
            _ => self.machine.places(threads),
        }
    }

    /// Tells the running search, if any, to end and to print its `bestmove`.
    fn tell_to_stop(&self) {
        if let Some(worker) = &self.worker {
            self.stop.store(true, Ordering::Relaxed);
            // Wake a search that is holding its bestmove back.
            worker.thread().unpark();
        }
    }

    /// Stops the running search, if any, and waits for it to print its
    /// `bestmove` and hand the table back.
    fn stop_search(&mut self) {
        self.tell_to_stop();
        if let Some(worker) = self.worker.take() {
            let (table, histories, answered) = worker.join().unwrap_or_else(|_| {
                say!(
                    "info string the search thread failed; the hash table and histories were reset"
                );
                (
                    TranspositionTable::new(self.hash_megabytes),
                    vec![Histories::new()],
                    None,
                )
            });
            self.table = Some(table);
            self.histories = Some(histories);
            self.delays.answered = answered;
        }
    }

    fn set_position(&mut self, args: &[&str]) {
        let (mut position, rest) = match args.first() {
            Some(&"startpos") => (Position::startpos(), &args[1..]),
            Some(&"fen") => {
                let end = args
                    .iter()
                    .position(|&word| word == "moves")
                    .unwrap_or(args.len());
                let fen = args[1..end].join(" ");
                let parsed = if self.chess960 {
                    Position::from_chess960_fen(&fen)
                } else {
                    Position::from_fen(&fen)
                };
                match parsed {
                    Ok(position) => (position, &args[end..]),
                    Err(error) => {
                        say!("info string ignoring the position: {error}");
                        return;
                    }
                }
            }
            _ => {
                say!("info string ignoring the position: expected startpos or fen");
                return;
            }
        };
        self.usual_start = position == Position::startpos();
        let mut history = Vec::new();
        if rest.first() == Some(&"moves") {
            for text in &rest[1..] {
                let Some(mv) = position.parse_move(text) else {
                    say!("info string ignoring {text} and the moves after it: not legal here");
                    break;
                };
                history.push(position.key());
                position.play(mv);
            }
        }
        self.position = position;
        self.history = history;
    }

    fn go(&mut self, args: &[&str], start: Instant) {
        let mut limits = parse_go(args);
        limits.move_overhead = self.move_overhead;
        self.delays.learn(
            Clock::of(&limits, &self.position, start),
            self.move_overhead,
        );
        limits.delay = self.delays.per_move();
        limits.syzygy_probe_limit = self.syzygy_probe_limit;
        limits.syzygy_probe_depth = self.syzygy_probe_depth;
        limits.syzygy_rule50 = self.syzygy_rule50;
        limits.show_wdl = self.show_wdl;
        limits.multi_pv = self.multi_pv;
        limits.chess960 = self.chess960;
        limits.rearranged = self.chess960 && !self.usual_start;
        limits.threads = self.threads;
        self.stop.store(false, Ordering::Relaxed);
        self.pondering.store(limits.ponder, Ordering::Relaxed);
        // The main search's thread starts first, and waits for its task: where
        // the system allows few threads, the helpers get what is left.
        let (hand_over, handed) = mpsc::channel();
        let pondering = Arc::clone(&self.pondering);
        self.worker = Some(thread::spawn(move || {
            let (task, helpers, reports) = handed.recv().expect("a task follows");
            search(task, &pondering, helpers, &reports)
        }));
        if let Err(error) = self.helpers.set_count(self.threads - 1) {
            let started = 1 + self.helpers.count();
            say!("info string searching with {started} threads only: {error}");
        }
        let threads = 1 + self.helpers.count();
        let table = self.table.take();
        let task = Arc::new(Task::new(
            self.position.clone(),
            self.history.clone(),
            limits,
            start,
            Arc::clone(&self.stop),
            table.unwrap_or_else(|| TranspositionTable::new(self.hash_megabytes)),
            self.histories.take().unwrap_or_default(),
            threads,
            self.places(threads),
        ));
        let reports = self.helpers.start(&task);
        hand_over
            .send((task, threads - 1, reports))
            .expect("the thread waits for its task");
    }

    fn set_option(&mut self, args: &[&str]) {
        let Some(name_at) = args
            .iter()
            .position(|word| word.eq_ignore_ascii_case("name"))
        else {
            return;
        };
        let value_at = args
            .iter()
            .position(|word| word.eq_ignore_ascii_case("value"));
        let name = args[name_at + 1..value_at.unwrap_or(args.len())].join(" ");
        let value = value_at
            .map(|at| args[at + 1..].join(" "))
            .unwrap_or_default();
        match name.to_ascii_lowercase().as_str() {
            "hash" => match value.parse::<usize>() {
                Ok(megabytes) => {
                    let megabytes = megabytes.clamp(1, MAX_HASH);
                    if megabytes == self.hash_megabytes
                        && let Some(table) = &mut self.table
                    {
                        // A GUI may set the size before every game. The table
                        // stays then: large pages are harder to have again
                        // once the machine's memory is broken up.
                        table.clear();
                    } else {
                        // Free the old table before allocating the new one.
                        self.table = None;
                        self.table = TranspositionTable::try_new(megabytes);
                    }
                    if let Some(table) = &self.table {
                        self.hash_megabytes = megabytes;
                        match table.backing() {
                            Backing::Large => say!(
                                "info string the hash table of {megabytes} MiB lies in large pages"
                            ),
                            Backing::Refused => say!(
                                "info string Windows had no large pages for the hash table of {megabytes} MiB"
                            ),
                            Backing::Unknown => {}
                        }
                    } else {
                        say!("info string ignoring Hash: no memory for {megabytes} MiB");
                        self.table = Some(TranspositionTable::new(self.hash_megabytes));
                    }
                }
                Err(_) => say!("info string ignoring Hash: {value} is not a number"),
            },
            "move overhead" => match value.parse::<u64>() {
                Ok(millis) => self.move_overhead = millis.min(MAX_MOVE_OVERHEAD),
                Err(_) => say!("info string ignoring Move Overhead: {value} is not a number"),
            },
            "threads" => match value.trim().parse::<usize>() {
                Ok(threads) => {
                    self.threads = threads.clamp(1, MAX_THREADS);
                    // They may be bound to places that are no more.
                    self.helpers = Helpers::default();
                }
                Err(_) => say!("info string ignoring Threads: {value} is not a number"),
            },
            "numapolicy" => {
                let machine: fn() -> Machine = match value.trim().to_ascii_lowercase().as_str() {
                    "auto" => Machine::this,
                    "none" => Machine::default,
                    _ => {
                        say!("info string ignoring NumaPolicy: {value} is not auto or none");
                        return;
                    }
                };
                self.machine = LazyLock::new(machine);
                self.helpers = Helpers::default();
            }
            "multipv" => match value.trim().parse::<usize>() {
                Ok(lines) => self.multi_pv = lines.clamp(1, MAX_MULTI_PV),
                Err(_) => say!("info string ignoring MultiPV: {value} is not a number"),
            },
            // The GUI says with it that it may send go ponder.
            "ponder" => {}
            "evalfile" => {
                if value.is_empty() || value == BUILT_IN_NETWORK {
                    crate::nnue::choose(None);
                    self.forget();
                } else {
                    match crate::nnue::choose_file(std::path::Path::new(&value)) {
                        Ok((network, another)) => {
                            say!(
                                "info string using the network {} ({:016x})",
                                network.name,
                                network.hash
                            );
                            // The table's scores are the old network's.
                            if another {
                                self.forget();
                            }
                        }
                        Err(why) => say!("info string ignoring EvalFile: {why}"),
                    }
                }
            }
            "evalfilemany" => {
                if value.is_empty() || value == BUILT_IN_NETWORK || value == NO_NETWORK {
                    crate::nnue::choose_for_many(value != NO_NETWORK);
                    self.forget();
                } else {
                    match crate::nnue::choose_file_for_many(std::path::Path::new(&value)) {
                        Ok((network, another)) => {
                            say!(
                                "info string using the network {} ({:016x}) for many men",
                                network.name,
                                network.hash
                            );
                            if another {
                                self.forget();
                            }
                        }
                        Err(why) => say!("info string ignoring EvalFileMany: {why}"),
                    }
                }
            }
            "syzygypath" => say!("info string {}", crate::tablebase::choose(&value)),
            "syzygyprobelimit" => match value.trim().parse::<u32>() {
                Ok(pieces) => self.syzygy_probe_limit = pieces.min(MAX_SYZYGY_PIECES),
                Err(_) => {
                    say!("info string ignoring SyzygyProbeLimit: {value} is not a number")
                }
            },
            "syzygyprobedepth" => match value.trim().parse::<u32>() {
                Ok(depth) => self.syzygy_probe_depth = depth.clamp(1, MAX_SYZYGY_DEPTH),
                Err(_) => {
                    say!("info string ignoring SyzygyProbeDepth: {value} is not a number")
                }
            },
            "syzygy50moverule" => match value.trim().to_ascii_lowercase().as_str() {
                "true" => self.syzygy_rule50 = true,
                "false" => self.syzygy_rule50 = false,
                _ => {
                    say!("info string ignoring Syzygy50MoveRule: {value} is not true or false")
                }
            },
            "uci_showwdl" => match value.trim().to_ascii_lowercase().as_str() {
                "true" => self.show_wdl = true,
                "false" => self.show_wdl = false,
                _ => say!("info string ignoring UCI_ShowWDL: {value} is not true or false"),
            },
            "uci_chess960" => match value.trim().to_ascii_lowercase().as_str() {
                "true" => self.chess960 = true,
                "false" => self.chess960 = false,
                _ => say!("info string ignoring UCI_Chess960: {value} is not true or false"),
            },
            #[cfg(feature = "tune")]
            other if crate::tune::set(other, &value) => {}
            _ => say!("info string ignoring the unknown option {name}"),
        }
    }
}

/// The value of EvalFile and EvalFileMany that stands for the network built into
/// the engine.
const BUILT_IN_NETWORK: &str = "<built-in>";
/// The value of EvalFileMany by which one network serves all positions.
const NO_NETWORK: &str = "<none>";

/// The main search of `task`, with `helpers` other threads that send a report
/// each once they have let go of it: prints the `bestmove`, and returns the
/// table, the histories and the time of that answer.
fn search(
    task: Arc<Task>,
    pondering: &AtomicBool,
    helpers: usize,
    reports: &Receiver<()>,
) -> Ended {
    let outcome = task
        .search(0)
        .with_helpers(&task.company)
        .pondering(pondering)
        .run(&task.position);
    // No bestmove before stop in these modes, or before ponderhit in the
    // second. Spurious wake-ups just go around the loop.
    while !task.stop.load(Ordering::Relaxed)
        && (task.limits.infinite || pondering.load(Ordering::Relaxed))
    {
        thread::park();
    }
    // The main search is over: stop the helpers, and answer without waiting for
    // them, as the clock is still running.
    task.stop.store(true, Ordering::Relaxed);
    let written = |mv: Move| mv.to_uci(task.limits.chess960);
    match (outcome.best_move, outcome.pv.get(1)) {
        (Some(mv), Some(&reply)) => {
            say!("bestmove {} ponder {}", written(mv), written(reply));
        }
        (Some(mv), None) => say!("bestmove {}", written(mv)),
        (None, _) => say!("bestmove 0000"),
    }
    let answered = Instant::now();
    assert_eq!(reports.iter().count(), helpers, "a helper has failed");
    let task = Arc::into_inner(task).expect("the helpers have let go of the task");
    let (table, histories) = task.end();
    (table, histories, Some(answered))
}

fn identify() {
    say!("id name Ferrook {}", env!("CARGO_PKG_VERSION"));
    say!("id author The Ferrook developers");
    say!("option name Hash type spin default {DEFAULT_HASH} min 1 max {MAX_HASH}");
    say!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
    say!("option name NumaPolicy type combo default auto var auto var none");
    say!(
        "option name Move Overhead type spin default {MOVE_OVERHEAD} min 0 max {MAX_MOVE_OVERHEAD}"
    );
    say!("option name MultiPV type spin default 1 min 1 max {MAX_MULTI_PV}");
    say!("option name Ponder type check default false");
    say!("option name EvalFile type string default {BUILT_IN_NETWORK}");
    say!("option name EvalFileMany type string default {BUILT_IN_NETWORK}");
    say!("option name SyzygyPath type string default <empty>");
    say!(
        "option name SyzygyProbeLimit type spin default {MAX_SYZYGY_PIECES} min 0 max {MAX_SYZYGY_PIECES}"
    );
    say!("option name SyzygyProbeDepth type spin default 1 min 1 max {MAX_SYZYGY_DEPTH}");
    say!("option name Syzygy50MoveRule type check default true");
    say!("option name UCI_ShowWDL type check default false");
    say!("option name UCI_Chess960 type check default false");
    #[cfg(feature = "tune")]
    for &(name, default, min, max) in crate::tune::OPTIONS {
        say!("option name {name} type spin default {default} min {min} max {max}");
    }
    say!("uciok");
}

/// The longest time taken from a `go` command, in milliseconds: more than 30
/// years, and small enough for the time manager's products.
const MAX_TIME: u64 = 1 << 40;

/// The limits of a `go` command. Unknown words are skipped; clock times
/// below zero, which some GUIs send, count as zero.
fn parse_go(args: &[&str]) -> Limits {
    let mut limits = Limits::default();
    let number = |at: usize| -> Option<u64> {
        let word = args.get(at)?;
        word.parse::<u64>()
            .ok()
            .or_else(|| word.parse::<i64>().ok().map(|n| n.max(0) as u64))
    };
    let time = |at: usize| number(at).map(|millis| millis.min(MAX_TIME));
    let mut at = 0;
    while at < args.len() {
        match args[at] {
            "wtime" => limits.white_time = time(at + 1),
            "btime" => limits.black_time = time(at + 1),
            "winc" => limits.white_increment = time(at + 1).unwrap_or(0),
            "binc" => limits.black_increment = time(at + 1).unwrap_or(0),
            "movestogo" => limits.moves_to_go = number(at + 1).filter(|&moves| moves > 0),
            "movetime" => limits.move_time = time(at + 1),
            "depth" => {
                limits.depth = number(at + 1).map(|depth| depth.min(u64::from(u32::MAX)) as u32)
            }
            "nodes" => limits.nodes = number(at + 1),
            "mate" => {
                limits.mate = number(at + 1).map(|moves| moves.min(u64::from(u32::MAX)) as u32)
            }
            "infinite" => limits.infinite = true,
            "ponder" => limits.ponder = true,
            "searchmoves" => {
                while let Some(word) = args.get(at + 1) {
                    if is_go_keyword(word) {
                        break;
                    }
                    limits.search_moves.push((*word).to_string());
                    at += 1;
                }
            }
            _ => {}
        }
        at += 1;
    }
    limits
}

fn is_go_keyword(word: &str) -> bool {
    matches!(
        word,
        "wtime"
            | "btime"
            | "winc"
            | "binc"
            | "movestogo"
            | "movetime"
            | "depth"
            | "nodes"
            | "mate"
            | "infinite"
            | "ponder"
            | "searchmoves"
    )
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn the_next_clock_tells_what_a_move_lost() {
        let start = Instant::now();
        let after = |millis| start + Duration::from_millis(millis);
        let clock = |number, time, started: Option<u64>| Clock {
            side: Color::Black,
            number,
            time,
            increment: 100,
            pondered: false,
            started: started.map(after),
        };
        let first = clock(20, 5_000, Some(0));
        // 5,000 + 100 - 300 = 4,800 ms should be left.
        assert_eq!(first.lost(after(300), &clock(21, 4_760, None)), Some(40));
        assert_eq!(first.lost(after(300), &clock(21, 5_010, None)), Some(-210));
        // Another game, a move taken back, a new period of time, and a search
        // that never got its ponderhit.
        assert_eq!(first.lost(after(300), &clock(30, 4_760, None)), None);
        assert_eq!(first.lost(after(300), &clock(20, 4_760, None)), None);
        assert_eq!(first.lost(after(300), &clock(21, 9_800, None)), None);
        let missed = clock(20, 5_000, None);
        assert_eq!(missed.lost(after(300), &clock(21, 4_760, None)), None);
        let white = Clock {
            side: Color::White,
            ..clock(21, 4_760, None)
        };
        assert_eq!(first.lost(after(300), &white), None);
        // A clock with a delay of 100 ms, after a move of 30 and one of 300.
        assert_eq!(first.lost(after(30), &clock(21, 5_000, None)), None);
        assert_eq!(first.lost(after(300), &clock(21, 4_800, None)), Some(0));

        // The mean of what the moves lose: 40, then (3 · 40 + 80) / 4 = 50 ms.
        let mut delays = Delays::default();
        delays.learn(Some(first), 100);
        assert_eq!(delays.per_move(), None);
        delays.answered = Some(after(300));
        delays.learn(Some(clock(21, 4_760, Some(1_000))), 100);
        assert_eq!(delays.per_move(), Some(40));
        delays.answered = Some(after(1_500));
        delays.learn(Some(clock(22, 4_280, Some(3_000))), 100);
        assert_eq!(delays.per_move(), Some(50));
        // A `go` without a clock says nothing, nor does the one after it.
        delays.answered = Some(after(3_100));
        delays.learn(None, 100);
        delays.answered = Some(after(4_000));
        delays.learn(Some(clock(24, 1_000, Some(5_000))), 100);
        assert_eq!(delays.per_move(), Some(50));

        // A first move that loses three seconds counts in full if the option
        // allows for it, else for a second, and for a quarter of it.
        for (overhead, mean) in [(3_000, 3_000), (0, 250), (100, 325)] {
            let mut delays = Delays::default();
            delays.learn(Some(clock(1, 60_000, Some(0))), overhead);
            delays.answered = Some(after(300));
            delays.learn(Some(clock(2, 56_800, None)), overhead);
            assert_eq!(delays.per_move(), Some(mean));
        }

        // A GUI that shows whole seconds, for moves of 300 ms that lose nothing:
        // the clock is short by 700 ms at times, and has 300 more at others.
        let (mut delays, mut most) = (Delays::default(), 0);
        for number in 1..100 {
            let left = 100_000 - 300 * u64::from(number);
            delays.answered = Some(after(300));
            let shown = Clock {
                increment: 0,
                ..clock(number, left / 1_000 * 1_000, Some(0))
            };
            delays.learn(Some(shown), 5);
            most = most.max(delays.per_move().unwrap_or(0));
        }
        assert!((100..400).contains(&most) && delays.per_move() < Some(250));
    }

    #[test]
    fn a_clock_made_for_pondering_is_no_measure() {
        // Each move takes 300 ms and loses 150, and gets 2,000. A `go ponder`
        // brings the last true clock, less the time that the GUI's own watch
        // shows. After a plain `go` nothing is missing on that one, after a
        // `ponderhit` what the move before had lost.
        let start = Instant::now();
        let after = |millis| start + Duration::from_millis(millis);
        let clock = |number, time, pondered, started: Option<u64>| Clock {
            side: Color::White,
            number,
            time,
            increment: 2_000,
            pondered,
            started: started.map(after),
        };
        let mut delays = Delays::default();
        delays.learn(Some(clock(10, 100_000, false, Some(0))), 200);
        delays.answered = Some(after(300));
        delays.learn(Some(clock(11, 101_700, true, None)), 200);
        assert_eq!(delays.per_move(), None);
        delays.last.as_mut().unwrap().started = Some(after(5_000));
        delays.answered = Some(after(5_300));
        delays.learn(Some(clock(12, 103_250, true, None)), 200);
        assert_eq!(delays.per_move(), Some(150));
    }

    #[test]
    fn a_game_shows_the_delay() {
        let mut engine = Engine::new();
        engine.handle("position startpos");
        engine.handle("go depth 1 wtime 100000 btime 100000");
        engine.handle("position startpos moves e2e4 e7e5");
        // Ten seconds are gone, most of them not the engine's.
        engine.handle("go depth 1 wtime 90000 btime 100000");
        let mean = (3 * engine.move_overhead + MAX_DELAY as u64).div_ceil(4);
        assert_eq!(engine.delays.per_move(), Some(mean));
        // While it ponders, its clock stands still; from `ponderhit` on it runs.
        engine.handle("position startpos moves e2e4 e7e5 g1f3 b8c6");
        engine.handle("go ponder depth 1 wtime 88000 btime 100000");
        assert!(engine.delays.last.as_ref().unwrap().started.is_none());
        engine.handle("ponderhit");
        assert!(engine.delays.last.as_ref().unwrap().started.is_some());
        engine.stop_search();
        assert!(engine.delays.answered.is_some());
        // Another game has another clock.
        engine.handle("ucinewgame");
        assert!(engine.delays.last.is_none());
        assert_eq!(engine.delays.per_move(), Some(mean));
    }

    #[test]
    fn parses_go_commands() {
        let limits = parse_go(
            &"wtime 1000 btime -50 winc 10 binc 20 movestogo 5"
                .split(' ')
                .collect::<Vec<_>>(),
        );
        assert_eq!(limits.white_time, Some(1000));
        assert_eq!(limits.black_time, Some(0));
        assert_eq!((limits.white_increment, limits.black_increment), (10, 20));
        assert_eq!(limits.moves_to_go, Some(5));

        // No clock is long enough to overflow the time manager.
        let most = u64::MAX.to_string();
        let limits = parse_go(&["wtime", &most, "winc", &most, "movestogo", "1"]);
        let budget = limits.budget(ferrook_core::Color::White).unwrap();
        assert!(budget.soft.as_millis() > u128::from(MAX_TIME / 2));
        assert!(budget.soft <= budget.hard);

        let limits = parse_go(
            &"searchmoves e2e4 d2d4 depth 7 nodes 5000 infinite"
                .split(' ')
                .collect::<Vec<_>>(),
        );
        assert_eq!(limits.search_moves, ["e2e4", "d2d4"]);
        assert_eq!(
            (limits.depth, limits.nodes, limits.infinite),
            (Some(7), Some(5000), true)
        );
        assert!(parse_go(&["ponder", "wtime", "100"]).ponder);

        let limits = parse_go(&"movetime x depth".split(' ').collect::<Vec<_>>());
        assert_eq!((limits.move_time, limits.depth), (None, None));
    }

    #[test]
    fn sets_up_positions_with_history() {
        let mut engine = Engine::new();
        engine.set_position(
            &"startpos moves e2e4 e7e5 g1f3"
                .split(' ')
                .collect::<Vec<_>>(),
        );
        assert_eq!(engine.history.len(), 3);
        assert_eq!(
            engine.position.to_fen(),
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2"
        );
        // An illegal move ends the list; the moves before it count.
        engine.set_position(
            &"startpos moves e2e4 e2e4 e7e5"
                .split(' ')
                .collect::<Vec<_>>(),
        );
        assert_eq!(engine.history.len(), 1);
        // A bad FEN leaves the position as it was.
        engine.set_position(&"fen nonsense".split(' ').collect::<Vec<_>>());
        assert_eq!(engine.history.len(), 1);
        let fen = "8/8/8/8/8/8/8/K6k w - - 0 1";
        engine.set_position(
            &format!("fen {fen} moves a1b1")
                .split(' ')
                .collect::<Vec<_>>(),
        );
        assert_eq!(engine.position.to_fen(), "8/8/8/8/8/8/8/1K5k b - - 1 1");
    }

    #[test]
    fn histories_last_until_a_new_game() {
        let mut engine = Engine::new();
        engine.handle("go depth 5");
        while !engine.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            thread::yield_now();
        }
        engine.stop_search();
        let learnt = |engine: &Engine| {
            engine
                .histories
                .as_ref()
                .is_some_and(|sets| sets.iter().any(|histories| !histories.are_new()))
        };
        assert!(learnt(&engine));
        // The next move of the game keeps them; a new game starts afresh.
        engine.handle("position startpos moves e2e4");
        assert!(learnt(&engine));
        engine.handle("ucinewgame");
        assert!(!learnt(&engine));
    }

    #[test]
    fn the_syzygy_options_are_kept_within_bounds() {
        let mut engine = Engine::new();
        engine.set_option(&["name", "SyzygyProbeLimit", "value", "5"]);
        assert_eq!(engine.syzygy_probe_limit, 5);
        engine.set_option(&["name", "SyzygyProbeLimit", "value", "9"]);
        assert_eq!(engine.syzygy_probe_limit, MAX_SYZYGY_PIECES);
        engine.set_option(&["name", "SyzygyProbeDepth", "value", "0"]);
        assert_eq!(engine.syzygy_probe_depth, 1);
        engine.set_option(&["name", "SyzygyProbeDepth", "value", "12"]);
        assert_eq!(engine.syzygy_probe_depth, 12);
        engine.set_option(&["name", "Syzygy50MoveRule", "value", "false"]);
        assert!(!engine.syzygy_rule50);
        engine.set_option(&["name", "Syzygy50MoveRule", "value", "maybe"]);
        assert!(!engine.syzygy_rule50);
        engine.set_option(&["name", "Syzygy50MoveRule", "value", "True"]);
        assert!(engine.syzygy_rule50);
        assert!(!engine.show_wdl);
        engine.set_option(&["name", "UCI_ShowWDL", "value", "true"]);
        assert!(engine.show_wdl);
        engine.set_option(&["name", "UCI_ShowWDL", "value", "1"]);
        assert!(engine.show_wdl);
        engine.set_option(&["name", "UCI_ShowWDL", "value", "false"]);
        assert!(!engine.show_wdl);
    }

    #[test]
    fn threads_at_different_places_learn_apart() {
        let mut engine = Engine::new();
        engine.machine = LazyLock::new(Machine::of_two_groups);
        // Searches, and says of each set of histories whether anything has
        // been learnt in it.
        let search = |engine: &mut Engine| -> Vec<bool> {
            engine.handle("go depth 7");
            while !engine.worker.as_ref().is_some_and(JoinHandle::is_finished) {
                thread::yield_now();
            }
            engine.stop_search();
            let sets = engine.histories.as_ref().unwrap();
            sets.iter().map(|histories| !histories.are_new()).collect()
        };
        assert_eq!(search(&mut engine), [true]);
        // The first place keeps what one thread has learnt.
        engine.handle("setoption name Threads value 12");
        assert_eq!(search(&mut engine), [true; 2]);
        engine.handle("ucinewgame");
        let sets = engine.histories.as_ref().unwrap();
        assert!(sets.iter().all(Histories::are_new));
        assert_eq!(search(&mut engine), [true; 2]);
        engine.handle("setoption name NumaPolicy value none");
        // The helpers were kept at places that no longer count.
        assert_eq!(engine.helpers.count(), 0);
        assert_eq!(search(&mut engine), [true]);
        assert_eq!(engine.helpers.count(), 11);
        engine.handle("setoption name NumaPolicy value some");
        assert_eq!(search(&mut engine), [true]);
    }

    #[test]
    fn the_threads_option_is_kept_within_bounds() {
        let mut engine = Engine::new();
        let threads = |engine: &mut Engine, value: &str| {
            engine.set_option(&["name", "Threads", "value", value]);
            engine.threads
        };
        assert_eq!(threads(&mut engine, "4"), 4);
        assert_eq!(threads(&mut engine, "0"), 1);
        assert_eq!(threads(&mut engine, "9999"), MAX_THREADS);
        assert_eq!(threads(&mut engine, "lots"), MAX_THREADS);
    }

    #[test]
    fn the_multipv_option_is_kept_within_bounds() {
        let mut engine = Engine::new();
        let lines = |engine: &mut Engine, value: &str| {
            engine.set_option(&["name", "MultiPV", "value", value]);
            engine.multi_pv
        };
        assert_eq!(lines(&mut engine, "3"), 3);
        assert_eq!(lines(&mut engine, "0"), 1);
        assert_eq!(lines(&mut engine, "999"), MAX_MULTI_PV);
        assert_eq!(lines(&mut engine, "many"), MAX_MULTI_PV);
    }

    #[test]
    fn options_change_the_table() {
        let mut engine = Engine::new();
        engine.set_option(&"name Hash value 2".split(' ').collect::<Vec<_>>());
        assert_eq!(engine.hash_megabytes, 2);
        engine.set_option(&"name hash value 0".split(' ').collect::<Vec<_>>());
        assert_eq!(engine.hash_megabytes, 1);
        engine.set_option(&"name Hash value lots".split(' ').collect::<Vec<_>>());
        assert_eq!(engine.hash_megabytes, 1);
        engine.set_option(
            &"name Move Overhead value 250"
                .split(' ')
                .collect::<Vec<_>>(),
        );
        assert_eq!(engine.move_overhead, 250);
        engine.set_option(&"name move overhead value -3".split(' ').collect::<Vec<_>>());
        assert_eq!(engine.move_overhead, 250);
        engine.set_option(
            &"name Move Overhead value 99999"
                .split(' ')
                .collect::<Vec<_>>(),
        );
        assert_eq!(engine.move_overhead, MAX_MOVE_OVERHEAD);
    }
}
