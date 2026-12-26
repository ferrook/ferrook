// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Game records, the training data that self-play produces: a starting
//! position, each move played with the search's score of the position it
//! was played from, and the game's result.
//!
//! A file holds records one after another, with no header. Each record is,
//! with numbers little-endian:
//! - one byte for the result: 0 if Black won, 1 for a draw, 2 if White won;
//! - one byte `n`, then `n` bytes of the starting position's FEN, which may be
//!   one of Chess960;
//! - a `u16` count of moves;
//! - per move, a `u16` with the move's bits ([`Move::to_bits`]) and an `i16`
//!   with the score, in centipawns from the side to move's point of view.
//!
//! A game of 150 moves takes about 660 bytes: 4.4 bytes a position.

use std::fmt;
use std::io::{self, Read, Write};

use crate::moves::Move;
use crate::piece::Color;
use crate::position::Position;

/// How a game ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameResult {
    BlackWins,
    Draw,
    WhiteWins,
}

impl GameResult {
    /// A win for `color`.
    pub const fn win_for(color: Color) -> GameResult {
        match color {
            Color::White => GameResult::WhiteWins,
            Color::Black => GameResult::BlackWins,
        }
    }

    /// White's score: 0 for a loss, ½ for a draw, 1 for a win.
    pub const fn for_white(self) -> f32 {
        match self {
            GameResult::BlackWins => 0.0,
            GameResult::Draw => 0.5,
            GameResult::WhiteWins => 1.0,
        }
    }

    const fn to_byte(self) -> u8 {
        match self {
            GameResult::BlackWins => 0,
            GameResult::Draw => 1,
            GameResult::WhiteWins => 2,
        }
    }

    const fn from_byte(byte: u8) -> Option<GameResult> {
        match byte {
            0 => Some(GameResult::BlackWins),
            1 => Some(GameResult::Draw),
            2 => Some(GameResult::WhiteWins),
            _ => None,
        }
    }
}

/// A game: where it started, the moves with their scores, and its result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GameRecord {
    pub start: Position,
    /// Each move, with the score of the position it was played from, from
    /// the side to move's point of view.
    pub moves: Vec<(Move, i16)>,
    pub result: GameResult,
}

/// What can be wrong with a record read back from a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecordError {
    /// The result byte is not 0, 1 or 2.
    Result(u8),
    /// The starting position is not a valid FEN.
    Fen(String),
    /// The move at this index is not legal in its position.
    IllegalMove(usize),
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecordError::Result(byte) => write!(f, "bad result byte {byte}"),
            RecordError::Fen(why) => write!(f, "bad starting position: {why}"),
            RecordError::IllegalMove(index) => write!(f, "move {index} is illegal"),
        }
    }
}

impl std::error::Error for RecordError {}

impl GameRecord {
    /// Appends the record to `writer`.
    ///
    /// # Panics
    ///
    /// If the game has more than 65,535 moves.
    pub fn write_to<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        let fen = self.start.to_fen();
        let fen_length = u8::try_from(fen.len()).expect("a FEN is shorter than 256 bytes");
        let count = u16::try_from(self.moves.len()).expect("a game has fewer than 65,536 moves");
        writer.write_all(&[self.result.to_byte(), fen_length])?;
        writer.write_all(fen.as_bytes())?;
        writer.write_all(&count.to_le_bytes())?;
        for &(mv, score) in &self.moves {
            writer.write_all(&mv.to_bits().to_le_bytes())?;
            writer.write_all(&score.to_le_bytes())?;
        }
        Ok(())
    }

    /// Reads the next record from `reader`, or `None` at the end of the
    /// input. The moves are not checked here: [`positions`](Self::positions)
    /// checks them as it replays the game.
    pub fn read_from<R: Read>(reader: &mut R) -> io::Result<Option<GameRecord>> {
        let mut head = [0u8; 2];
        match reader.read_exact(&mut head[..1]) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(error) => return Err(error),
        }
        reader.read_exact(&mut head[1..])?;
        let invalid = |error: RecordError| io::Error::new(io::ErrorKind::InvalidData, error);
        let result = GameResult::from_byte(head[0]).ok_or(invalid(RecordError::Result(head[0])))?;
        let mut fen = vec![0u8; usize::from(head[1])];
        reader.read_exact(&mut fen)?;
        let fen =
            String::from_utf8(fen).map_err(|_| invalid(RecordError::Fen("not UTF-8".into())))?;
        let start = Position::from_chess960_fen(&fen)
            .map_err(|error| invalid(RecordError::Fen(error.to_string())))?;
        let mut count = [0u8; 2];
        reader.read_exact(&mut count)?;
        let count = usize::from(u16::from_le_bytes(count));
        let mut bytes = vec![0u8; 4 * count];
        reader.read_exact(&mut bytes)?;
        let moves = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[a, b, c, d]| {
                let mv = Move::from_bits(u16::from_le_bytes([a, b]));
                (mv, i16::from_le_bytes([c, d]))
            })
            .collect();
        Ok(Some(GameRecord {
            start,
            moves,
            result,
        }))
    }

    /// Replays the game: each position before a move, with that move and
    /// its score. Fails at the first move that is not legal where it was
    /// played.
    pub fn positions(&self) -> Result<Vec<(Position, Move, i16)>, RecordError> {
        let mut position = self.start.clone();
        let mut out = Vec::with_capacity(self.moves.len());
        for (index, &(mv, score)) in self.moves.iter().enumerate() {
            if !position.legal_moves().contains(&mv) {
                return Err(RecordError::IllegalMove(index));
            }
            out.push((position.clone(), mv, score));
            position.play(mv);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(fen: &str, moves: &[(&str, i16)], result: GameResult) -> GameRecord {
        let start = Position::from_chess960_fen(fen).unwrap();
        let mut position = start.clone();
        let moves = moves
            .iter()
            .map(|&(text, score)| {
                let mv = position.parse_move(text).unwrap();
                position.play(mv);
                (mv, score)
            })
            .collect();
        GameRecord {
            start,
            moves,
            result,
        }
    }

    #[test]
    fn records_survive_a_round_trip() {
        let games = [
            game(
                crate::fen::STARTPOS_FEN,
                &[("e2e4", 20), ("e7e5", -15), ("g1f3", 30), ("b8c6", -32_000)],
                GameResult::Draw,
            ),
            // En passant, castling and a promotion with capture.
            game(
                "r3k2r/1P6/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
                &[
                    ("e5d6", 900),
                    ("e8g8", -950),
                    ("b7a8q", 32_000),
                    ("f8a8", -1),
                ],
                GameResult::WhiteWins,
            ),
            game("4k3/8/8/8/8/8/8/4K3 b - - 0 1", &[], GameResult::BlackWins),
            // Chess960: castling with the king on the f-file and with an
            // inner rook.
            game(
                "1r1r2k1/6p1/8/8/8/8/5PP1/1R3KR1 w KQd - 0 1",
                &[("f1g1", 25), ("g8d8", -30), ("b1b8", 40)],
                GameResult::Draw,
            ),
        ];
        let mut bytes = Vec::new();
        for game in &games {
            game.write_to(&mut bytes).unwrap();
        }
        let mut reader = bytes.as_slice();
        for game in &games {
            let read = GameRecord::read_from(&mut reader).unwrap().unwrap();
            assert_eq!(&read, game);
            assert_eq!(read.positions().unwrap().len(), game.moves.len());
        }
        assert!(GameRecord::read_from(&mut reader).unwrap().is_none());
    }

    #[test]
    fn a_record_takes_four_bytes_a_move_plus_its_header() {
        let record = game(
            crate::fen::STARTPOS_FEN,
            &[("d2d4", 10), ("d7d5", 0)],
            GameResult::Draw,
        );
        let mut bytes = Vec::new();
        record.write_to(&mut bytes).unwrap();
        assert_eq!(bytes.len(), 2 + crate::fen::STARTPOS_FEN.len() + 2 + 4 * 2);
    }

    #[test]
    fn bad_input_is_refused() {
        let record = game(
            crate::fen::STARTPOS_FEN,
            &[("e2e4", 0)],
            GameResult::WhiteWins,
        );
        let mut bytes = Vec::new();
        record.write_to(&mut bytes).unwrap();

        // A truncated record is an error, not the end of the input.
        let short = &bytes[..bytes.len() - 1];
        assert!(GameRecord::read_from(&mut &short[..]).is_err());

        // A bad result byte.
        let mut bad = bytes.clone();
        bad[0] = 3;
        assert!(GameRecord::read_from(&mut bad.as_slice()).is_err());

        // A move that is not legal where it stands: e2e5.
        let mut illegal = bytes.clone();
        let at = illegal.len() - 4;
        let e2e5 = (12u16 | 36 << 6).to_le_bytes();
        illegal[at..at + 2].copy_from_slice(&e2e5);
        let read = GameRecord::read_from(&mut illegal.as_slice())
            .unwrap()
            .unwrap();
        assert_eq!(read.positions(), Err(RecordError::IllegalMove(0)));
    }
}
