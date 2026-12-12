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
//! Ferrook does not offer pondering. Should a GUI send `go ponder` anyway,
//! the search runs without a time limit, and `ponderhit` ends it like
//! `stop`, so the move comes at once.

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
const MAX_MOVE_OVERHEAD: u64 = 5_000;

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
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<(TranspositionTable, Vec<Histories>)>>,
}

/// Empty histories for `threads` search threads, for a new game.
fn new_histories(threads: usize) -> Vec<Histories> {
    std::iter::repeat_with(Histories::new)
        .take(threads)
        .collect()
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
            stop: Arc::new(AtomicBool::new(false)),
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
            "isready" => println!("readyok"),
            "ucinewgame" => {
                self.stop_search();
                self.table_mut().clear();
                self.histories = Some(new_histories(self.threads));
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
            "stop" | "ponderhit" => self.stop_search(),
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
        let table = self
            .table
            .take()
            .unwrap_or_else(|| TranspositionTable::new(self.hash_megabytes));
        let mut histories = self.histories.take().unwrap_or_default();
        // Threads added since the last search start with empty histories.
        histories.resize_with(self.threads, Histories::new);
        self.stop.store(false, Ordering::Relaxed);
        let stop = Arc::clone(&self.stop);
        let position = self.position.clone();
        let history = self.history.clone();
        self.worker = Some(thread::spawn(move || {
            let (table, mut histories) = (table, histories);
            let helper_nodes = AtomicU64::new(0);
            let (main, helpers) = histories
                .split_first_mut()
                .expect("one set of histories per thread, at least one");
            let outcome = thread::scope(|scope| {
                for histories in helpers {
                    let (table, stop, limits) = (&table, &*stop, &limits);
                    let (position, history, nodes) = (&position, &history, &helper_nodes);
                    scope.spawn(move || {
                        Search::new(
                            table, histories, stop, limits, position, history, start, false,
                        )
                        .helper(nodes)
                        .run(position);
                    });
                }
                let outcome = Search::new(
                    &table, main, &stop, &limits, &position, &history, start, true,
                )
                .with_helpers(&helper_nodes)
                .run(&position);
                if limits.infinite || limits.ponder {
                    // No bestmove before stop in these modes. Spurious
                    // wake-ups just go around the loop.
                    while !stop.load(Ordering::Relaxed) {
                        thread::park();
                    }
                }
                // The main search is over: stop the helpers.
                stop.store(true, Ordering::Relaxed);
                outcome
            });
            match outcome.best_move {
                Some(mv) => println!("bestmove {mv}"),
                None => println!("bestmove 0000"),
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
            "evalfile" => {
                if value.is_empty() || value == BUILT_IN_NETWORK {
                    crate::nnue::choose(None);
                } else {
                    match crate::nnue::Network::from_file(std::path::Path::new(&value)) {
                        Ok(network) => {
                            println!(
                                "info string using the network {} ({:016x})",
                                network.name, network.hash
                            );
                            crate::nnue::choose(Some(network));
                        }
                        Err(why) => println!("info string ignoring EvalFile: {why}"),
                    }
                }
            }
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
    println!("option name EvalFile type string default {BUILT_IN_NETWORK}");
    #[cfg(feature = "tune")]
    for &(name, default, min, max) in crate::tune::OPTIONS {
        println!("option name {name} type spin default {default} min {min} max {max}");
    }
    println!("uciok");
}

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
    let mut at = 0;
    while at < args.len() {
        match args[at] {
            "wtime" => limits.white_time = number(at + 1),
            "btime" => limits.black_time = number(at + 1),
            "winc" => limits.white_increment = number(at + 1).unwrap_or(0),
            "binc" => limits.black_increment = number(at + 1).unwrap_or(0),
            "movestogo" => limits.moves_to_go = number(at + 1).filter(|&moves| moves > 0),
            "movetime" => limits.move_time = number(at + 1),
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
                .any(|histories| !histories.is_empty())
        };
        assert!(learnt(&engine));
        // The next move of the game keeps them; a new game starts afresh.
        engine.handle("position startpos moves e2e4");
        assert!(learnt(&engine));
        engine.handle("ucinewgame");
        assert!(!learnt(&engine));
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
