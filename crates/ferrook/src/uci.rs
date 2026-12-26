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
//! own search ends, and plays its own move. Each thread keeps its own
//! histories from one search to the next.
//!
//! Each `bestmove` names the reply that the search expects, and a GUI that
//! lets the engine ponder has it search the position after that reply with
//! `go ponder` while the opponent thinks. `ponderhit` says that the opponent
//! has played it: from then on the clock counts (see
//! [`Search::pondering`]).

use std::io::{self, BufRead};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ferrook_core::Position;

use crate::search::{Histories, Search};
use crate::time::{Limits, MOVE_OVERHEAD};
use crate::tt::TranspositionTable;

const DEFAULT_HASH: usize = 16;
const MAX_HASH: usize = 65_536;
const MAX_THREADS: usize = 256;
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
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if !engine.handle(&line) {
            break;
        }
    }
    engine.stop_search();
}

struct Engine {
    position: Position,
    /// The keys of the game's positions before the current one, oldest
    /// first.
    history: Vec<u64>,
    /// `None` while a search has it.
    table: Option<TranspositionTable>,
    /// What the game's searches have learnt about moves and evaluations,
    /// one set per search thread; `None` while a search has them.
    histories: Option<Vec<Histories>>,
    hash_megabytes: usize,
    /// The Threads option.
    threads: usize,
    /// Milliseconds kept back on every move: the Move Overhead option.
    move_overhead: u64,
    /// The SyzygyProbeLimit, SyzygyProbeDepth and Syzygy50MoveRule options
    /// (SyzygyPath opens the tables at once: see [`crate::tablebase`]).
    syzygy_probe_limit: u32,
    syzygy_probe_depth: u32,
    syzygy_rule50: bool,
    /// The UCI_ShowWDL and MultiPV options.
    show_wdl: bool,
    multi_pv: usize,
    stop: Arc<AtomicBool>,
    /// Set from `go ponder` until `ponderhit`.
    pondering: Arc<AtomicBool>,
    worker: Option<JoinHandle<(TranspositionTable, Vec<Histories>)>>,
}

/// Empty histories for `threads` search threads, for a new game.
fn new_histories(threads: usize) -> Vec<Histories> {
    let mut histories = Vec::new();
    Histories::resize(&mut histories, threads);
    histories
}

impl Engine {
    fn new() -> Engine {
        Engine {
            position: Position::startpos(),
            history: Vec::new(),
            table: Some(TranspositionTable::new(DEFAULT_HASH)),
            histories: Some(new_histories(1)),
            hash_megabytes: DEFAULT_HASH,
            threads: 1,
            move_overhead: MOVE_OVERHEAD,
            syzygy_probe_limit: MAX_SYZYGY_PIECES,
            syzygy_probe_depth: 1,
            syzygy_rule50: true,
            show_wdl: false,
            multi_pv: 1,
            stop: Arc::new(AtomicBool::new(false)),
            pondering: Arc::new(AtomicBool::new(false)),
            worker: None,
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
                // The first use of the built-in network unpacks it: better
                // here than on the first move's clock.
                let _ = crate::nnue::current();
                println!("readyok");
            }
            "ucinewgame" => {
                self.stop_search();
                self.forget();
            }
            "position" => {
                self.stop_search();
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
        self.histories = Some(new_histories(self.threads));
    }

    /// Stops the running search, if any, and waits for it to print its
    /// `bestmove` and hand the table back.
    fn stop_search(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.stop.store(true, Ordering::Relaxed);
            // Wake a search that is holding its bestmove back.
            worker.thread().unpark();
            let (table, histories) = worker.join().unwrap_or_else(|_| {
                println!(
                    "info string the search thread failed; the hash table and histories were reset"
                );
                (
                    TranspositionTable::new(self.hash_megabytes),
                    new_histories(self.threads),
                )
            });
            self.table = Some(table);
            self.histories = Some(histories);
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
                match Position::from_fen(&args[1..end].join(" ")) {
                    Ok(position) => (position, &args[end..]),
                    Err(error) => {
                        println!("info string ignoring the position: {error}");
                        return;
                    }
                }
            }
            _ => {
                println!("info string ignoring the position: expected startpos or fen");
                return;
            }
        };
        let mut history = Vec::new();
        if rest.first() == Some(&"moves") {
            for text in &rest[1..] {
                let Some(mv) = position.parse_move(text) else {
                    println!("info string ignoring {text} and the moves after it: not legal here");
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
        limits.syzygy_probe_limit = self.syzygy_probe_limit;
        limits.syzygy_probe_depth = self.syzygy_probe_depth;
        limits.syzygy_rule50 = self.syzygy_rule50;
        limits.show_wdl = self.show_wdl;
        limits.multi_pv = self.multi_pv;
        let table = self
            .table
            .take()
            .unwrap_or_else(|| TranspositionTable::new(self.hash_megabytes));
        let mut histories = self.histories.take().unwrap_or_default();
        // Threads added since the last search start with empty histories, but
        // for the evaluation's corrections, which all threads share.
        Histories::resize(&mut histories, self.threads);
        self.stop.store(false, Ordering::Relaxed);
        self.pondering.store(limits.ponder, Ordering::Relaxed);
        let (stop, pondering) = (Arc::clone(&self.stop), Arc::clone(&self.pondering));
        let position = self.position.clone();
        let history = self.history.clone();
        self.worker = Some(thread::spawn(move || {
            let (table, mut histories) = (table, histories);
            let helper_nodes = AtomicU64::new(0);
            let (main, helpers) = histories
                .split_first_mut()
                .expect("one set of histories per thread, at least one");
            let outcome = thread::scope(|scope| {
                let count = helpers.len();
                for (histories, number) in helpers.iter_mut().zip(1..) {
                    let (table, stop, limits) = (&table, &*stop, &limits);
                    let (position, history, nodes) = (&position, &history, &helper_nodes);
                    scope.spawn(move || {
                        Search::new(
                            table, histories, stop, limits, position, history, start, false,
                        )
                        .helper(number, nodes)
                        .run(position);
                    });
                }
                let outcome = Search::new(
                    &table, main, &stop, &limits, &position, &history, start, true,
                )
                .with_helpers(count, &helper_nodes)
                .pondering(&pondering)
                .run(&position);
                // No bestmove before stop in these modes, or before ponderhit
                // in the second. Spurious wake-ups just go around the loop.
                while !stop.load(Ordering::Relaxed)
                    && (limits.infinite || pondering.load(Ordering::Relaxed))
                {
                    thread::park();
                }
                // The main search is over: stop the helpers.
                stop.store(true, Ordering::Relaxed);
                outcome
            });
            match (outcome.best_move, outcome.pv.get(1)) {
                (Some(mv), Some(reply)) => println!("bestmove {mv} ponder {reply}"),
                (Some(mv), None) => println!("bestmove {mv}"),
                (None, _) => println!("bestmove 0000"),
            }
            (table, histories)
        }));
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
                    self.hash_megabytes = megabytes.clamp(1, MAX_HASH);
                    // Free the old table before allocating the new one.
                    self.table = None;
                    self.table = Some(TranspositionTable::new(self.hash_megabytes));
                }
                Err(_) => println!("info string ignoring Hash: {value} is not a number"),
            },
            "move overhead" => match value.parse::<u64>() {
                Ok(millis) => self.move_overhead = millis.min(MAX_MOVE_OVERHEAD),
                Err(_) => println!("info string ignoring Move Overhead: {value} is not a number"),
            },
            "threads" => match value.trim().parse::<usize>() {
                Ok(threads) => self.threads = threads.clamp(1, MAX_THREADS),
                Err(_) => println!("info string ignoring Threads: {value} is not a number"),
            },
            "multipv" => match value.trim().parse::<usize>() {
                Ok(lines) => self.multi_pv = lines.clamp(1, MAX_MULTI_PV),
                Err(_) => println!("info string ignoring MultiPV: {value} is not a number"),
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
                            println!(
                                "info string using the network {} ({:016x})",
                                network.name, network.hash
                            );
                            // The table's scores are the old network's.
                            if another {
                                self.forget();
                            }
                        }
                        Err(why) => println!("info string ignoring EvalFile: {why}"),
                    }
                }
            }
            "syzygypath" => println!("info string {}", crate::tablebase::choose(&value)),
            "syzygyprobelimit" => match value.trim().parse::<u32>() {
                Ok(pieces) => self.syzygy_probe_limit = pieces.min(MAX_SYZYGY_PIECES),
                Err(_) => {
                    println!("info string ignoring SyzygyProbeLimit: {value} is not a number")
                }
            },
            "syzygyprobedepth" => match value.trim().parse::<u32>() {
                Ok(depth) => self.syzygy_probe_depth = depth.clamp(1, MAX_SYZYGY_DEPTH),
                Err(_) => {
                    println!("info string ignoring SyzygyProbeDepth: {value} is not a number")
                }
            },
            "syzygy50moverule" => match value.trim().to_ascii_lowercase().as_str() {
                "true" => self.syzygy_rule50 = true,
                "false" => self.syzygy_rule50 = false,
                _ => {
                    println!("info string ignoring Syzygy50MoveRule: {value} is not true or false")
                }
            },
            "uci_showwdl" => match value.trim().to_ascii_lowercase().as_str() {
                "true" => self.show_wdl = true,
                "false" => self.show_wdl = false,
                _ => println!("info string ignoring UCI_ShowWDL: {value} is not true or false"),
            },
            #[cfg(feature = "tune")]
            other if crate::tune::set(other, &value) => {}
            _ => println!("info string ignoring the unknown option {name}"),
        }
    }
}

/// The EvalFile value that stands for the network built into the engine.
const BUILT_IN_NETWORK: &str = "<built-in>";

fn identify() {
    println!("id name Ferrook {}", env!("CARGO_PKG_VERSION"));
    println!("id author The Ferrook developers");
    println!("option name Hash type spin default {DEFAULT_HASH} min 1 max {MAX_HASH}");
    println!("option name Threads type spin default 1 min 1 max {MAX_THREADS}");
    println!(
        "option name Move Overhead type spin default {MOVE_OVERHEAD} min 0 max {MAX_MOVE_OVERHEAD}"
    );
    println!("option name MultiPV type spin default 1 min 1 max {MAX_MULTI_PV}");
    println!("option name Ponder type check default false");
    println!("option name EvalFile type string default {BUILT_IN_NETWORK}");
    println!("option name SyzygyPath type string default <empty>");
    println!(
        "option name SyzygyProbeLimit type spin default {MAX_SYZYGY_PIECES} min 0 max {MAX_SYZYGY_PIECES}"
    );
    println!("option name SyzygyProbeDepth type spin default 1 min 1 max {MAX_SYZYGY_DEPTH}");
    println!("option name Syzygy50MoveRule type check default true");
    println!("option name UCI_ShowWDL type check default false");
    #[cfg(feature = "tune")]
    for &(name, default, min, max) in crate::tune::OPTIONS {
        println!("option name {name} type spin default {default} min {min} max {max}");
    }
    println!("uciok");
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
    use super::*;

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
                .unwrap()
                .iter()
                .any(|histories| !histories.are_new())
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
    fn the_threads_option_is_kept_within_bounds() {
        let mut engine = Engine::new();
        let threads = |engine: &mut Engine, value: &str| {
            engine.set_option(&["name", "Threads", "value", value]);
            engine.threads
        };
        assert_eq!(threads(&mut engine, "4"), 4);
        assert_eq!(threads(&mut engine, "0"), 1);
        assert_eq!(threads(&mut engine, "999"), MAX_THREADS);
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
