// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Talks UCI to the engine binary through pipes, as a GUI does.

use std::io::{BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread;
use std::time::{Duration, Instant};

use ferrook_core::Position;

/// Generous, for slow CI machines and debug builds.
const PATIENCE: Duration = Duration::from_secs(20);

struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Engine {
    fn start() -> Engine {
        let mut child = Command::new(env!("CARGO_BIN_EXE_ferrook"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("the engine starts");
        let stdin = child.stdin.take().expect("a stdin pipe");
        let stdout = child.stdout.take().expect("a stdout pipe");
        let (sender, lines) = mpsc::channel();
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Engine {
            child,
            stdin,
            lines,
        }
    }

    fn send(&mut self, command: &str) {
        self.stdin
            .write_all(command.as_bytes())
            .expect("the engine reads");
        self.stdin.write_all(b"\n").expect("the engine reads");
        self.stdin.flush().expect("the engine reads");
    }

    /// The lines up to and including the first that starts with `prefix`.
    fn until(&self, prefix: &str) -> Vec<String> {
        let deadline = Instant::now() + PATIENCE;
        let mut seen = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    let done = line.starts_with(prefix);
                    seen.push(line);
                    if done {
                        return seen;
                    }
                }
                Err(RecvTimeoutError::Timeout) => panic!("no {prefix:?} line; got {seen:?}"),
                Err(RecvTimeoutError::Disconnected) => panic!("the engine exited; got {seen:?}"),
            }
        }
    }

    /// No line arrives within `wait`.
    fn quiet_for(&self, wait: Duration) {
        if let Ok(line) = self.lines.recv_timeout(wait) {
            panic!("unexpected output: {line}");
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The move a `bestmove` line names.
fn best_move(lines: &[String]) -> &str {
    let last = lines.last().expect("a bestmove line");
    last.split_whitespace()
        .nth(1)
        .expect("a move after bestmove")
}

fn assert_legal(fen_and_moves: &str, mv: &str) {
    let mut words = fen_and_moves.split(" moves ");
    let mut position = Position::from_fen(words.next().unwrap()).unwrap();
    for text in words.next().unwrap_or("").split_whitespace() {
        position.play(position.parse_move(text).unwrap());
    }
    assert!(
        position.parse_move(mv).is_some(),
        "{mv} is not legal after {fen_and_moves}"
    );
}

#[test]
fn identifies_itself_and_its_options() {
    let mut engine = Engine::start();
    engine.send("uci");
    let lines = engine.until("uciok");
    assert!(lines.iter().any(|line| line.starts_with("id name Ferrook")));
    assert!(lines.iter().any(|line| line.starts_with("id author ")));
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("option name Hash type spin"))
    );
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("option name Threads type spin"))
    );
    let numa = "option name NumaPolicy type combo default auto var auto var none";
    assert!(lines.iter().any(|line| line == numa));
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("option name Move Overhead type spin"))
    );
}

#[test]
fn searches_to_a_depth_and_plays_a_legal_move() {
    let mut engine = Engine::start();
    engine.send("position startpos moves e2e4 e7e5");
    engine.send("go depth 4");
    let lines = engine.until("bestmove");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("info depth 4 ") && line.contains(" pv "))
    );
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    assert_legal(&format!("{start} moves e2e4 e7e5"), best_move(&lines));
}

/// The first move of an info line's line of play, and its score.
fn first_move_and_score(line: &str) -> (&str, i32) {
    let after = |word: &str| {
        let mut words = line.split_whitespace();
        words
            .find(|&other| other == word)
            .and_then(|_| words.next())
    };
    let score = after("cp").expect("a score in centipawns");
    (after("pv").expect("a line"), score.parse().unwrap())
}

#[test]
fn several_lines_come_with_the_best_first() {
    let mut engine = Engine::start();
    engine.send("setoption name MultiPV value 3");
    engine.send("position startpos moves e2e4 e7e5");
    engine.send("go depth 7");
    let lines = engine.until("bestmove");
    let last: Vec<&String> = lines
        .iter()
        .filter(|line| line.starts_with("info depth 7 "))
        .collect();
    // More where the search takes seconds: then each is shown at once, and
    // again with the next.
    assert!(last.len() >= 3, "{lines:?}");
    let mut found = Vec::new();
    for (index, line) in last[last.len() - 3..].iter().enumerate() {
        assert!(line.contains(&format!(" multipv {} ", index + 1)), "{line}");
        found.push(first_move_and_score(line));
    }
    assert_eq!(found[0].0, best_move(&lines));
    assert!(found.is_sorted_by(|a, b| a.1 >= b.1), "{found:?}");
    assert!(found[0].0 != found[1].0 && found[0].0 != found[2].0 && found[1].0 != found[2].0);

    // Where there are fewer moves, each has its line.
    engine.send("position fen 7k/8/8/8/8/8/r7/4K3 w - - 0 1");
    engine.send("go depth 3");
    let lines = engine.until("bestmove");
    let count = |lines: &[String], start: &str| {
        let with = lines.iter().filter(|line| line.starts_with(start));
        with.count()
    };
    assert_eq!(count(&lines, "info depth 3 "), 2, "{lines:?}");

    // One line has no number.
    engine.send("setoption name MultiPV value 1");
    engine.send("go depth 3");
    let lines = engine.until("bestmove");
    assert_eq!(count(&lines, "info depth 3 "), 1, "{lines:?}");
    assert!(
        lines.iter().all(|line| !line.contains("multipv")),
        "{lines:?}"
    );
}

#[test]
fn lines_of_the_iteration_before_come_last() {
    // Limits that cut iterations short: the lines still missing are the last
    // iteration's, and come after the new ones however good their scores
    // were, since the first new line has searched their moves again.
    let mut engine = Engine::start();
    engine.send("setoption name MultiPV value 4");
    let mut mixed = 0;
    // An unoptimised engine is some thirty times slower.
    let (steps, step) = if cfg!(debug_assertions) {
        (12, 500)
    } else {
        (24, 5_000)
    };
    for nodes in (1..=steps).map(|n| n * step) {
        engine.send("ucinewgame");
        engine.send("position fen 5rk1/p1p3q1/2Qpb2p/2b1N1p1/2P1p3/2P3BP/Pr3PP1/R4RK1 w - - 0 20");
        engine.send(&format!("go nodes {nodes}"));
        let lines = engine.until("bestmove");
        let block: Vec<&String> = lines
            .iter()
            .filter(|line| line.contains(" multipv "))
            .collect();
        let block = &block[block.len() - 4..];
        let depth = |line: &str| -> u32 { line.split(' ').nth(2).unwrap().parse().unwrap() };
        let depths: Vec<u32> = block.iter().map(|line| depth(line)).collect();
        assert!(depths.is_sorted_by(|a, b| a >= b), "{nodes}: {block:?}");
        assert_eq!(first_move_and_score(block[0]).0, best_move(&lines));
        mixed += u32::from(depths[0] != depths[3]);
    }
    assert!(mixed > 5, "{mixed} iterations were cut short");
}

#[test]
fn finds_and_reports_a_mate() {
    let mut engine = Engine::start();
    engine.send("position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    engine.send("go depth 3");
    let lines = engine.until("bestmove");
    assert!(lines.iter().any(|line| line.contains("score mate 1 ")));
    assert_eq!(best_move(&lines), "d1d8");
}

#[test]
fn answers_isready_while_searching_and_stops_on_request() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go infinite");
    engine.send("isready");
    let before_ready = engine.until("readyok");
    assert!(!before_ready.iter().any(|line| line.starts_with("bestmove")));
    engine.send("stop");
    let lines = engine.until("bestmove");
    assert_legal(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        best_move(&lines),
    );
}

#[test]
fn respects_movetime() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    // On a busy machine the engine's start takes long, too.
    engine.send("isready");
    engine.until("readyok");
    let start = Instant::now();
    engine.send("go movetime 300");
    engine.until("bestmove");
    let elapsed = start.elapsed();
    assert!(elapsed >= Duration::from_millis(200), "{elapsed:?}");
    assert!(elapsed < Duration::from_secs(3), "{elapsed:?}");
}

#[test]
fn tolerates_messy_input() {
    let mut engine = Engine::start();
    // Extra whitespace, a carriage return, and an unknown word before a
    // command are all allowed by the protocol.
    engine.send("  isready \t\r");
    engine.until("readyok");
    engine.send("hello isready");
    engine.until("readyok");
    // A stop without a search is ignored.
    engine.send("stop");
    engine.quiet_for(Duration::from_millis(200));
    // A bad FEN is reported and ignored.
    engine.send("position fen not a position");
    engine.until("info string");
    // An illegal move ends the move list; the moves before it stand.
    engine.send("position startpos moves e2e4 e7e5 e5e4 g1f3");
    engine.until("info string");
    engine.send("go depth 2");
    let lines = engine.until("bestmove");
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    assert_legal(&format!("{start} moves e2e4 e7e5"), best_move(&lines));
}

#[test]
fn goes_on_after_a_line_that_is_not_utf_8() {
    let mut engine = Engine::start();
    // "Jürgen" in the code page of Windows for Western Europe.
    let path = b"setoption name SyzygyPath value C:\\J\xfcrgen\\syzygy\n";
    engine.stdin.write_all(path).expect("the engine reads");
    engine.send("isready");
    let lines = engine.until("readyok");
    assert!(lines.len() > 1, "it says that there are no tables");
    engine.send("go depth 3");
    engine.until("bestmove");
}

#[test]
fn a_new_position_during_a_search_stops_it_first() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go infinite");
    engine.send("position startpos moves d2d4");
    engine.send("go depth 2");
    // Both searches end with a bestmove, the second in the new position.
    engine.until("bestmove");
    let lines = engine.until("bestmove");
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    assert_legal(&format!("{start} moves d2d4"), best_move(&lines));
}

#[test]
fn reports_the_result_and_0000_without_legal_moves() {
    let mut engine = Engine::start();
    engine.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    engine.send("go depth 3");
    let lines = engine.until("bestmove");
    assert!(lines.contains(&"info depth 0 score cp 0".to_string()));
    assert_eq!(best_move(&lines), "0000");
    engine.send("position fen R6k/6pp/8/8/8/8/8/6K1 b - - 0 1");
    engine.send("go depth 3");
    let lines = engine.until("bestmove");
    assert!(lines.contains(&"info depth 0 score mate 0".to_string()));
    assert_eq!(best_move(&lines), "0000");
}

/// Lines that arrive within `wait`, which must not include a bestmove.
fn no_bestmove_for(engine: &Engine, wait: Duration) {
    let deadline = Instant::now() + wait;
    while let Ok(line) = engine
        .lines
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
    {
        assert!(!line.starts_with("bestmove"), "{line} came too early");
    }
}

#[test]
fn holds_an_infinite_search_until_stop() {
    // Bare kings: every iteration is over at once, and the search runs out
    // of depth in no time, but the bestmove must wait for stop.
    let mut engine = Engine::start();
    let fen = "8/8/8/4k3/8/8/8/4K3 w - - 0 1";
    engine.send(&format!("position fen {fen}"));
    engine.send("go infinite");
    no_bestmove_for(&engine, Duration::from_millis(300));
    engine.send("stop");
    assert_legal(fen, best_move(&engine.until("bestmove")));
}

#[test]
fn a_ponder_search_waits_for_the_opponent() {
    // Whether the search has run out of depth, has reached its limit or has
    // none at all, its move comes after ponderhit, or after stop.
    let mut engine = Engine::start();
    let bare_kings = "8/8/8/4k3/8/8/8/4K3 w - - 0 1";
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    for (fen, limits, end) in [
        (bare_kings, "wtime 1000 btime 1000", "ponderhit"),
        (start, "wtime 1000 btime 1000", "ponderhit"),
        (start, "wtime 10 btime 10", "stop"),
        (start, "depth 2", "ponderhit"),
        (start, "movetime 1", "ponderhit"),
        (start, "", "ponderhit"),
        (start, "", "stop"),
    ] {
        engine.send(&format!("position fen {fen}"));
        engine.send(&format!("go ponder {limits}"));
        no_bestmove_for(&engine, Duration::from_millis(150));
        engine.send(end);
        assert_legal(fen, best_move(&engine.until("bestmove")));
    }
}

#[test]
fn a_fixed_time_starts_with_ponderhit() {
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go ponder movetime 300");
    no_bestmove_for(&engine, Duration::from_millis(400));
    let hit = Instant::now();
    engine.send("ponderhit");
    engine.until("bestmove");
    // Less the 5 ms of Move Overhead.
    assert!(hit.elapsed() >= Duration::from_millis(295));
}

#[test]
fn after_ponderhit_the_search_goes_on_by_the_clock() {
    // A second or two are planned for the move: a quarter of a second in,
    // the search has not had enough.
    let mut engine = Engine::start();
    engine.send("position startpos");
    engine.send("go ponder wtime 30000 btime 30000");
    no_bestmove_for(&engine, Duration::from_millis(100));
    engine.send("ponderhit");
    no_bestmove_for(&engine, Duration::from_millis(150));
    engine.until("bestmove");
}

#[test]
fn names_the_reply_to_ponder_on() {
    let mut engine = Engine::start();
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    engine.send(&format!("position fen {start}"));
    engine.send("go depth 5");
    let lines = engine.until("bestmove");
    let words: Vec<&str> = lines[lines.len() - 1].split_whitespace().collect();
    let ["bestmove", mv, "ponder", reply] = words[..] else {
        panic!("{words:?}");
    };
    let mut position = Position::from_fen(start).unwrap();
    position.play(position.parse_move(mv).expect("a legal move"));
    assert!(position.parse_move(reply).is_some(), "{mv} {reply}");
    // A mate leaves no reply.
    engine.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1");
    engine.send("go depth 3");
    assert_eq!(engine.until("bestmove").last().unwrap(), "bestmove a1a8");
}

/// The node count of a search, from the last `info` line before bestmove.
fn nodes(lines: &[String]) -> u64 {
    let info = lines
        .iter()
        .rev()
        .find(|line| line.starts_with("info ") && line.contains(" nodes "))
        .expect("an info line with nodes");
    let mut words = info.split_whitespace();
    words.find(|&word| word == "nodes");
    words.next().unwrap().parse().unwrap()
}

#[test]
fn ucinewgame_resets_the_search() {
    let mut engine = Engine::start();
    let search = |engine: &mut Engine| {
        engine.send("position startpos moves e2e4");
        engine.send("go depth 5");
        nodes(&engine.until("bestmove"))
    };
    engine.send("ucinewgame");
    let fresh = search(&mut engine);
    // The table still holds the first search: the second differs.
    assert_ne!(search(&mut engine), fresh);
    // After ucinewgame the engine searches exactly as it did at first.
    engine.send("ucinewgame");
    assert_eq!(search(&mut engine), fresh);
}

#[test]
fn a_new_network_starts_afresh() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"));
    let network = folder.join("networks/clean.bin");
    if !network.exists() && folder.join("Cargo.toml.orig").exists() {
        return; // The crate that Cargo publishes leaves the file out.
    }
    let choose = format!("setoption name EvalFile value {}", network.display());
    let search = |engine: &mut Engine| {
        engine.send("position startpos moves e2e4");
        engine.send("go depth 7");
        nodes(&engine.until("bestmove"))
    };
    let mut engine = Engine::start();
    engine.send(&choose);
    let fresh = search(&mut engine);
    // What an earlier search found with the other network is forgotten.
    let mut engine = Engine::start();
    assert_ne!(search(&mut engine), fresh);
    engine.send(&choose);
    assert_eq!(search(&mut engine), fresh);
}

#[test]
fn castles_onto_the_rook_in_chess960() {
    let mut engine = Engine::start();
    engine.send("setoption name UCI_Chess960 value true");
    engine.send("position fen 4k3/8/8/8/8/8/8/5KR1 w G - 0 1");
    engine.send("go searchmoves f1g1 depth 3");
    assert_eq!(best_move(&engine.until("bestmove")), "f1g1");
    engine.send("position fen r3k3/8/8/8/8/8/8/R3K2R w HAa - 0 1 moves e1h1");
    engine.send("go searchmoves e8a8 depth 3");
    let lines = engine.until("bestmove");
    assert_eq!(best_move(&lines), "e8a8");
    let line = lines.iter().rfind(|line| line.contains(" pv ")).unwrap();
    assert!(line.contains(" pv e8a8"), "{line}");
    engine.send("setoption name UCI_Chess960 value false");
    engine.send("position fen r3k3/8/8/8/8/8/8/R3K2R w KQq - 0 1 moves e1g1");
    engine.send("go searchmoves e8c8 depth 3");
    assert_eq!(best_move(&engine.until("bestmove")), "e8c8");
    // Without the option, only the standard game's positions are taken.
    engine.send("position fen 4k3/8/8/8/8/8/8/5KR1 w G - 0 1");
    let refused = engine.until("info string ignoring the position");
    assert!(refused.last().unwrap().contains("castling"), "{refused:?}");
}

/// A game from another arrangement of the pieces is evaluated in its own way,
/// one from the usual start is not, though the GUI calls it Chess960.
#[test]
fn evaluates_other_arrangements_in_their_own_way() {
    let score = |engine: &mut Engine, position: &str| {
        engine.send("ucinewgame");
        engine.send(&format!("position {position}"));
        engine.send("go depth 1");
        let lines = engine.until("bestmove");
        let line = lines.iter().rfind(|line| line.contains(" score ")).unwrap();
        let words = line.split(' ').skip_while(|&word| word != "score");
        words.take(3).collect::<Vec<_>>().join(" ")
    };
    let positions = [
        "startpos moves e2e4",
        "fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 moves e2e4",
        "fen bqnbrknr/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKNR w - - 0 1",
    ];
    let mut engine = Engine::start();
    let off = positions.map(|position| score(&mut engine, position));
    engine.send("setoption name UCI_Chess960 value true");
    let on = positions.map(|position| score(&mut engine, position));
    assert_eq!(off[..2], on[..2]);
    assert_ne!(off[2], on[2]);
}

#[test]
fn quits_even_during_a_search() {
    let mut engine = Engine::start();
    engine.send("go infinite");
    engine.send("quit");
    let deadline = Instant::now() + PATIENCE;
    loop {
        if let Some(status) = engine.child.try_wait().expect("the engine's status") {
            assert!(status.success());
            return;
        }
        assert!(Instant::now() < deadline, "the engine did not quit");
        thread::sleep(Duration::from_millis(20));
    }
}

/// Such as when the GUI has crashed: no reason for the engine to crash too.
#[test]
fn ends_quietly_when_nobody_reads_its_output() {
    let mut engine = Command::new(env!("CARGO_BIN_EXE_ferrook"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("the engine starts");
    let mut stdin = engine.stdin.take().expect("a stdin pipe");
    stdin
        .write_all(b"position startpos\ngo infinite\n")
        .expect("the engine reads");
    drop(engine.stdout.take());
    // The next iteration's line finds the pipe closed. The input stays open.
    let ended = engine.wait_with_output().expect("the engine ends");
    drop(stdin);
    assert_eq!(ended.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&ended.stderr), "");
}

#[test]
fn searches_with_several_threads() {
    let mut engine = Engine::start();
    let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    let after = format!("{start} moves e2e4 e7e5");
    engine.send("setoption name Threads value 4");
    engine.send("position startpos moves e2e4 e7e5");
    engine.send("go depth 8");
    assert_legal(&after, best_move(&engine.until("bestmove")));
    // With helpers too, an infinite search holds its move until stop.
    engine.send("go infinite");
    no_bestmove_for(&engine, Duration::from_millis(300));
    engine.send("stop");
    assert_legal(&after, best_move(&engine.until("bestmove")));
    // Fewer threads, then more, and a new game in between.
    engine.send("setoption name Threads value 2");
    engine.send("go depth 6");
    assert_legal(&after, best_move(&engine.until("bestmove")));
    engine.send("setoption name Threads value 3");
    engine.send("ucinewgame");
    engine.send("position startpos");
    engine.send("go movetime 200");
    assert_legal(start, best_move(&engine.until("bestmove")));
    // More threads than CI's machines have processors, wherever they run.
    // (Not many more: on Windows each then waits long for its turn.)
    engine.send("setoption name Threads value 8");
    for policy in ["none", "auto"] {
        engine.send(&format!("setoption name NumaPolicy value {policy}"));
        engine.send("go nodes 100000");
        assert_legal(start, best_move(&engine.until("bestmove")));
    }
}

#[test]
fn quits_during_a_search_with_several_threads() {
    let mut engine = Engine::start();
    engine.send("setoption name Threads value 4");
    engine.send("go infinite");
    engine.send("quit");
    let deadline = Instant::now() + PATIENCE;
    loop {
        if let Some(status) = engine.child.try_wait().expect("the engine's status") {
            assert!(status.success());
            return;
        }
        assert!(Instant::now() < deadline, "the engine did not quit");
        thread::sleep(Duration::from_millis(20));
    }
}

/// The directories of Syzygy tables for the tests that need them, from the
/// environment variable `FERROOK_SYZYGY_PATH` (the 3-4-5-piece set); without
/// it those tests pass without checking anything.
fn syzygy_path() -> Option<String> {
    let path = std::env::var("FERROOK_SYZYGY_PATH").ok();
    if path.is_none() {
        eprintln!("skipped: FERROOK_SYZYGY_PATH is not set");
    }
    path
}

/// The score of the last info line with one, in centipawns.
fn last_centipawns(lines: &[String]) -> Option<i32> {
    lines.iter().rev().find_map(|line| {
        let mut words = line.split_whitespace();
        words.position(|word| word == "cp")?;
        words.next()?.parse().ok()
    })
}

#[test]
fn reports_when_no_tables_are_found() {
    let mut engine = Engine::start();
    engine.send("setoption name SyzygyPath value /nonexistent/ferrook-syzygy");
    engine.send("isready");
    let lines = engine.until("readyok");
    assert!(
        lines
            .iter()
            .any(|line| line == "info string no Syzygy tables found"),
        "{lines:?}"
    );
    engine.send("position startpos");
    engine.send("go depth 4");
    let lines = engine.until("bestmove");
    assert!(
        lines.iter().all(|line| !line.contains("tbhits")),
        "{lines:?}"
    );
}

#[test]
fn the_tablebases_rank_the_root_and_cut_the_search() {
    let Some(path) = syzygy_path() else { return };
    let mut engine = Engine::start();
    engine.send(&format!("setoption name SyzygyPath value {path}"));
    engine.send("isready");
    let lines = engine.until("readyok");
    assert!(
        lines
            .iter()
            .any(|line| line.starts_with("info string found 145 WDL")),
        "{lines:?}"
    );
    // K+Q against K: the tables rank the root's moves, and the search keeps
    // to the best (it says so in tbhits).
    engine.send("position fen 8/8/8/4k3/8/8/8/3QK3 w - - 0 1");
    engine.send("go depth 8");
    let lines = engine.until("bestmove");
    assert!(
        lines.iter().any(|line| line.contains(" tbhits 21 ")),
        "{lines:?}"
    );
    assert_legal("8/8/8/4k3/8/8/8/3QK3 w - - 0 1", best_move(&lines));
    // The info lines report the tables' verdict, a win, rather than the
    // evaluation, unless the search has found a mate for White.
    let last = lines
        .iter()
        .rev()
        .find(|line| line.contains(" score "))
        .unwrap();
    assert!(
        last.contains(" score cp 30000 ") || last.contains(" score mate "),
        "{last}"
    );
    assert!(!last.contains(" score mate -"), "{last}");
    // Six pieces: taking the rook leads into a won five-piece ending, which
    // the search finds in the tables.
    engine.send("position fen 8/5p2/3k4/8/2r2R2/8/3K1P2/8 w - - 0 1");
    engine.send("go depth 8");
    let lines = engine.until("bestmove");
    assert_eq!(best_move(&lines), "f4c4", "{lines:?}");
    assert_eq!(last_centipawns(&lines), Some(30_000), "{lines:?}");
    // With several lines, the only move that wins comes first, and the others
    // are the draws they are.
    engine.send("setoption name MultiPV value 4");
    engine.send("position fen 8/8/8/3k4/8/8/3KP3/8 w - - 0 1");
    engine.send("go depth 6");
    let lines = engine.until("bestmove");
    assert_eq!(best_move(&lines), "d2d3", "{lines:?}");
    let scores: Vec<i32> = lines
        .iter()
        .filter(|line| line.starts_with("info depth 6 "))
        .map(|line| first_move_and_score(line).1)
        .collect();
    assert_eq!(scores, [30_000, 0, 0, 0], "{lines:?}");
}

/// Whatever a tune makes of the search's numbers, the engine plays.
#[cfg(feature = "tune")]
#[test]
fn searches_with_every_number_at_its_limits() {
    let mut engine = Engine::start();
    engine.send("uci");
    let mut numbers = 0;
    for line in engine.until("uciok") {
        let words: Vec<&str> = line.split_whitespace().collect();
        let [
            "option",
            "name",
            name,
            "type",
            "spin",
            "default",
            default,
            "min",
            min,
            "max",
            max,
        ] = words[..]
        else {
            continue;
        };
        if ["Hash", "Threads", "MultiPV"].contains(&name) {
            continue;
        }
        numbers += 1;
        for value in [min, max] {
            engine.send(&format!("setoption name {name} value {value}"));
            for position in [
                "startpos",
                "fen 8/2k2p2/2p3p1/P1P4p/4PP1P/2K3P1/8/8 w - - 0 1",
            ] {
                engine.send("ucinewgame");
                engine.send(&format!("position {position}"));
                engine.send("go depth 7");
                let lines = engine.until("bestmove");
                assert_ne!(best_move(&lines), "0000", "{name} {value}");
            }
        }
        engine.send(&format!("setoption name {name} value {default}"));
    }
    assert!(numbers > 100, "{numbers}");
}
