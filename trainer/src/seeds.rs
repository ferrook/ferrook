// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `seeds`: samples starting positions for self-play from PGN games, such
//! as the Lichess database's monthly files (CC0).
//!
//! ```text
//! zstdcat lichess_db_standard_rated_2026-11.pgn.zst \
//!   | seeds --out seeds.epd --count 1000000 [--min-ply 16] [--max-ply 40] [--seed <n>]
//! ```
//!
//! From each game it takes one position, chosen uniformly among the plies
//! from `--min-ply` to `--max-ply` that the game reaches, and writes its FEN.
//! It skips games a bot played (a `WhiteTitle` or `BlackTitle` of "BOT"),
//! and games whose moves it cannot follow. Only the moves are read:
//! comments, among them the Stockfish evaluations some Lichess games carry,
//! are dropped with variations, move numbers and annotations, so nothing
//! but the human players' moves reaches the training data. It stops after
//! `--count` positions.

use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};
use std::process::ExitCode;

use ferrook_core::rng::SplitMix64;
use ferrook_core::{Move, PieceKind, Position, Square};

const USAGE: &str = "usage: seeds --out <file> --count <n> [--min-ply <n>] [--max-ply <n>] [--seed <n>] < games.pgn";

/// The legal move that the SAN token `san` names in `position`, if exactly
/// one does. Check and annotation marks are ignored; castling may be
/// written with letters O or digits 0.
pub fn parse_san(position: &Position, san: &str) -> Option<Move> {
    let san = san.trim_end_matches(['+', '#', '!', '?']);
    let legal = position.legal_moves();
    let castle = |kingside: bool| {
        legal
            .iter()
            .copied()
            .find(|mv| mv.is_castling() && (mv.to().file() > mv.from().file()) == kingside)
    };
    match san {
        "O-O" | "0-0" => return castle(true),
        "O-O-O" | "0-0-0" => return castle(false),
        _ => {}
    }
    let (body, promotion) = match san.split_once('=') {
        Some((body, piece)) => (body, Some(kind_of(piece.chars().next()?)?)),
        None => (san, None),
    };
    let mut chars: Vec<char> = body.chars().collect();
    let kind = match chars.first() {
        Some(&c) if "NBRQK".contains(c) => {
            chars.remove(0);
            kind_of(c)?
        }
        _ => PieceKind::Pawn,
    };
    if chars.len() < 2 {
        return None;
    }
    let destination: String = chars[chars.len() - 2..].iter().collect();
    let destination = Square::parse(&destination)?;
    let hints: Vec<char> = chars[..chars.len() - 2]
        .iter()
        .copied()
        .filter(|&c| c != 'x')
        .collect();
    let mut found = None;
    for &mv in &legal {
        if mv.is_castling()
            || mv.to() != destination
            || mv.promotion() != promotion
            || position.piece_at(mv.from()).map(|piece| piece.kind()) != Some(kind)
        {
            continue;
        }
        let from = mv.from();
        let fits = hints.iter().all(|&hint| match hint {
            'a'..='h' => from.file() == hint as u8 - b'a',
            '1'..='8' => from.rank() == hint as u8 - b'1',
            _ => false,
        });
        if fits {
            if found.is_some() {
                return None;
            }
            found = Some(mv);
        }
    }
    found
}

fn kind_of(letter: char) -> Option<PieceKind> {
    Some(match letter {
        'N' => PieceKind::Knight,
        'B' => PieceKind::Bishop,
        'R' => PieceKind::Rook,
        'Q' => PieceKind::Queen,
        'K' => PieceKind::King,
        _ => return None,
    })
}

/// The move tokens of a game's movetext: no comments, variations, move
/// numbers, annotations (`$n`) or result.
fn move_tokens(movetext: &str) -> Vec<&str> {
    let mut tokens = Vec::new();
    let mut depth = 0usize; // inside parentheses (variations)
    let mut comment = false;
    let mut start = None;
    for (i, &byte) in movetext.as_bytes().iter().enumerate() {
        let c = byte as char;
        if comment {
            if c == '}' {
                comment = false;
            }
            continue;
        }
        let separator = c.is_whitespace() || c == '{' || c == '(' || c == ')' || c == ';';
        if separator {
            if let Some(s) = start.take()
                && depth == 0
            {
                tokens.push(&movetext[s..i]);
            }
            match c {
                '{' => comment = true,
                '(' => depth += 1,
                ')' => depth = depth.saturating_sub(1),
                _ => {}
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if let Some(s) = start
        && depth == 0
    {
        tokens.push(&movetext[s..]);
    }
    tokens.into_iter().filter_map(clean_token).collect()
}

/// A token without its move number (`12.` or `12...`), or `None` for a
/// bare move number, an annotation or a result.
fn clean_token(token: &str) -> Option<&str> {
    if matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*") || token.starts_with('$') {
        return None;
    }
    if token.starts_with("0-0") {
        return Some(token);
    }
    let digits = token
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(token.len());
    let rest = &token[digits..];
    let token = if digits > 0 && rest.starts_with('.') {
        rest.trim_start_matches('.')
    } else {
        token
    };
    (!token.is_empty()).then_some(token)
}

/// The positions a game passes through, from the start, until its first
/// move that cannot be followed.
fn replay(movetext: &str) -> Option<Vec<Position>> {
    let mut position = Position::startpos();
    let mut positions = vec![position.clone()];
    for token in move_tokens(movetext) {
        let mv = parse_san(&position, token)?;
        position.play(mv);
        positions.push(position.clone());
    }
    Some(positions)
}

struct Options {
    out: String,
    count: u64,
    min_ply: usize,
    max_ply: usize,
    seed: u64,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        out: String::new(),
        count: 0,
        min_ply: 16,
        max_ply: 40,
        seed: 1,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let value = args.next().ok_or(format!("{arg} needs a value"))?;
        let number = || {
            value
                .parse::<u64>()
                .map_err(|_| format!("{arg} needs a number"))
        };
        match arg.as_str() {
            "--out" => options.out = value.clone(),
            "--count" => options.count = number()?,
            "--min-ply" => options.min_ply = number()? as usize,
            "--max-ply" => options.max_ply = number()? as usize,
            "--seed" => options.seed = number()?,
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if options.out.is_empty() || options.count == 0 || options.min_ply > options.max_ply {
        return Err(
            "--out and --count are required, and --min-ply may not exceed --max-ply".into(),
        );
    }
    Ok(options)
}

#[derive(Default)]
struct Counts {
    games: u64,
    bots: u64,
    short: u64,
    unreadable: u64,
    written: u64,
}

fn sample(options: &Options) -> io::Result<Counts> {
    let mut out = BufWriter::new(File::create(&options.out)?);
    let mut rng = SplitMix64::new(options.seed);
    let mut counts = Counts::default();
    let mut bot = false;
    let mut movetext = String::new();
    let mut in_moves = false;
    let stdin = io::stdin();
    let mut finish = |bot: bool,
                      movetext: &str,
                      counts: &mut Counts,
                      out: &mut BufWriter<File>|
     -> io::Result<()> {
        counts.games += 1;
        if bot {
            counts.bots += 1;
            return Ok(());
        }
        let Some(positions) = replay(movetext) else {
            counts.unreadable += 1;
            return Ok(());
        };
        if positions.len() <= options.min_ply {
            counts.short += 1;
            return Ok(());
        }
        let last = options.max_ply.min(positions.len() - 1);
        let ply = options.min_ply + rng.below((last - options.min_ply + 1) as u64) as usize;
        let position = &positions[ply];
        if !position.legal_moves().is_empty() {
            writeln!(out, "{}", position.to_fen())?;
            counts.written += 1;
        }
        Ok(())
    };
    for line in stdin.lock().lines() {
        let line = line?;
        let line = line.trim();
        if line.starts_with('[') {
            if in_moves {
                finish(bot, &movetext, &mut counts, &mut out)?;
                movetext.clear();
                in_moves = false;
                bot = false;
                if counts.written >= options.count {
                    break;
                }
            }
            if line == "[WhiteTitle \"BOT\"]" || line == "[BlackTitle \"BOT\"]" {
                bot = true;
            }
        } else if !line.is_empty() {
            in_moves = true;
            movetext.push(' ');
            movetext.push_str(line);
        }
    }
    if in_moves && counts.written < options.count {
        finish(bot, &movetext, &mut counts, &mut out)?;
    }
    out.flush()?;
    Ok(counts)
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
    match sample(&options) {
        Ok(counts) => {
            eprintln!(
                "{} games: {} positions written, {} played by bots, {} too short, {} unreadable",
                counts.games, counts.written, counts.bots, counts.short, counts.unreadable
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("seeds failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn san_names_the_right_moves() {
        let start = Position::startpos();
        assert_eq!(parse_san(&start, "e4").unwrap().to_string(), "e2e4");
        assert_eq!(parse_san(&start, "Nf3").unwrap().to_string(), "g1f3");
        assert!(parse_san(&start, "e5").is_none());
        assert!(parse_san(&start, "Qh5").is_none());

        // Disambiguation by file and by rank, a capture, castling and
        // promotions.
        let rooks = Position::from_fen("4k3/7p/8/8/8/8/4K3/R6R w - - 0 1").unwrap();
        assert!(parse_san(&rooks, "Rd1").is_none(), "two rooks reach d1");
        assert_eq!(parse_san(&rooks, "Rad1").unwrap().to_string(), "a1d1");
        assert_eq!(parse_san(&rooks, "Rhxh7").unwrap().to_string(), "h1h7");
        assert_eq!(parse_san(&rooks, "Rxh7").unwrap().to_string(), "h1h7");
        let castles = Position::from_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1").unwrap();
        assert_eq!(parse_san(&castles, "O-O-O").unwrap().to_string(), "e1c1");
        assert_eq!(parse_san(&castles, "O-O+").unwrap().to_string(), "e1g1");
        let knights = Position::from_fen("4k3/8/8/2N5/8/2N5/8/4K3 w - - 0 1").unwrap();
        assert_eq!(parse_san(&knights, "N5e4").unwrap().to_string(), "c5e4");
        assert_eq!(parse_san(&knights, "N3e4+").unwrap().to_string(), "c3e4");
        let promote = Position::from_fen("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(parse_san(&promote, "a8=Q").unwrap().to_string(), "a7a8q");
        assert_eq!(parse_san(&promote, "axb8=N").unwrap().to_string(), "a7b8n");
        // En passant.
        let passant = Position::from_fen("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1").unwrap();
        assert_eq!(parse_san(&passant, "exd6").unwrap().to_string(), "e5d6");
    }

    #[test]
    fn movetext_keeps_only_the_moves() {
        let movetext = "1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5 $1 2.Nf3 (2. f4 exf4) 2... Nc6?! \
                        3. Bb5 a6 4. O-O 0-1";
        assert_eq!(
            move_tokens(movetext),
            ["e4", "e5", "Nf3", "Nc6?!", "Bb5", "a6", "O-O"]
        );
        let positions = replay(movetext).unwrap();
        assert_eq!(positions.len(), 8);
        assert_eq!(
            positions[7].to_fen(),
            "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 1 4"
        );
        assert!(replay("1. e4 e5 2. Ke3").is_none());
    }
}
