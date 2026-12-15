// The MIT License (MIT)
//
// Copyright (c) 2013-2018 Ronald de Man
// Copyright (c) 2015 basil00
// Copyright (c) 2016-2025 by Jon Dart
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Probing Syzygy endgame tablebases, Ronald de Man's tables of every
//! position with up to seven pieces.
//!
//! This module is a port to Rust of the probing code of Fathom
//! (<https://github.com/jdart1/Fathom>, `src/tbprobe.c` at commit
//! `c9c6fef`, 23 December 2025), which is under the MIT licence whose
//! notice heads each of its files. Fathom's own move generation
//! (`tbchess.c`) is not ported: positions, legal moves and making moves
//! come from this crate. Nor are DTM tables (`.rtbm`) or Fathom's older
//! root API (`tb_probe_root`).
//!
//! Two kinds of table are probed, one file per material, named like
//! `KQvKR.rtbw`, the side with more or stronger pieces first:
//! - WDL tables (`.rtbw`) tell whether the side to move wins, draws or
//!   loses, also under the fifty-move rule ([`Wdl`]);
//! - DTZ tables (`.rtbz`) tell how many plies the winner needs to reach a
//!   capture or pawn move, which resets the fifty-move counter, without
//!   giving up the win ([`Tablebases::probe_dtz`]).
//!
//! The values assume that the fifty-move counter is 0, that is, that the
//! position was reached by a capture or a pawn move. Positions with
//! castling rights are not in the tables. En passant captures are, as in
//! Fathom, resolved by probing the positions after them.
//!
//! Where this port departs from Fathom:
//! - Files are read with positioned reads, not mapped into memory: no
//!   `unsafe` code and no dependency. A file of up to 1 MiB is read whole
//!   when first probed; from a larger one each probe reads the block it
//!   needs, through the operating system's page cache.
//! - Each table is opened when first probed, behind a [`OnceLock`], so a
//!   [`Tablebases`] can be shared by any number of search threads with no
//!   lock once its tables are open.
//! - Materials are looked up by piece counts packed into a `u64`, where
//!   Fathom sums 64-bit primes.
//! - Probes return `Option` instead of Fathom's success codes; a missing or
//!   unreadable table gives `None`, never a panic.
//! - Fathom's `root_probe_dtz` computes the displayed score of a cursed win
//!   or blessed loss with `max` and `min` macros that lack parentheses, so
//!   it does not give the 1 to 49 centipawns its comment describes (a rank
//!   of 850 scores 450, not 25). [`Tablebases::root_probe_dtz`] uses the
//!   formula the comment describes.

mod encode;
mod file;
mod probe;
mod table;

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::OnceLock;

use crate::moves::Move;
use crate::piece::{Color, PieceKind};
use crate::position::Position;
use encode::Layout;
use table::{Kind, Table};

/// The most pieces, kings included, that a Syzygy table holds.
const MAX_PIECES: usize = 7;

/// The value of a position with best play, from the side to move's point
/// of view, when its fifty-move counter is 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Wdl {
    /// The side to move loses.
    Loss,
    /// The side to move would lose, but can reach a draw by the fifty-move
    /// rule.
    BlessedLoss,
    /// A draw.
    Draw,
    /// The side to move would win, but the fifty-move rule lets the
    /// opponent draw.
    CursedWin,
    /// The side to move wins.
    Win,
}

impl Wdl {
    /// The value as Fathom and python-chess number it: −2 for a loss, −1
    /// for a blessed loss, 0 for a draw, 1 for a cursed win and 2 for a
    /// win.
    pub const fn value(self) -> i32 {
        self as i32 - 2
    }

    const fn from_value(value: i32) -> Option<Wdl> {
        match value {
            -2 => Some(Wdl::Loss),
            -1 => Some(Wdl::BlessedLoss),
            0 => Some(Wdl::Draw),
            1 => Some(Wdl::CursedWin),
            2 => Some(Wdl::Win),
            _ => None,
        }
    }
}

/// A legal move of the root position, as the tablebases rank it.
///
/// Ranks and scores are Fathom's. A rank says how good the move is for the
/// side to move: higher is better, and moves of equal rank are equally
/// good as far as the tables can tell. Scores are in centipawns, with
/// Fathom's scale (its `tbconfig.h`): ±31,744 (32,000 − 255 − 1) for a win
/// or a loss. That is below the mate scores of any search that reaches
/// fewer than 256 plies, such as Ferrook's, whose mate scores are 32,000
/// less at most 128 plies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootMove {
    /// The move.
    pub mv: Move,
    /// The move's rank: see [`Tablebases::root_probe_dtz`] and
    /// [`Tablebases::root_probe_wdl`].
    pub rank: i32,
    /// A score for the move, from the side to move's point of view.
    pub score: i32,
}

/// The score [`Tablebases::root_probe_dtz`] and
/// [`Tablebases::root_probe_wdl`] give a won move, and its negation a lost
/// one; cursed wins, blessed losses and draws score a few centipawns
/// around zero (Fathom's `TB_VALUE_MATE - TB_MAX_MATE_PLY - 1`).
pub const ROOT_WIN: i32 = probe::WIN_SCORE;

/// The Syzygy tables found in a list of directories.
///
/// Opening only lists the files; each is read when a probe first needs it.
/// Probes are safe from any number of threads at once.
///
/// Every probe returns `None` when the position has castling rights or more
/// pieces than the largest table, or when a table it needs is missing or
/// unreadable.
pub struct Tablebases {
    entries: Vec<Entry>,
    /// Each entry's index by its material key, for both colourings.
    by_key: HashMap<u64, usize>,
    max_pieces: usize,
    dtz_files: usize,
    /// Files up to this size are read whole.
    read_whole: u64,
}

/// A material with a WDL table and perhaps a DTZ table: Fathom's
/// `BaseEntry`.
struct Entry {
    /// The material key with the side named first as White.
    key: u64,
    /// Whether both sides have the same pieces.
    symmetric: bool,
    layout: Layout,
    wdl_path: PathBuf,
    dtz_path: Option<PathBuf>,
    /// The tables, read on first use; `None` inside if that failed.
    wdl: OnceLock<Option<Table>>,
    dtz: OnceLock<Option<Table>>,
}

impl Entry {
    /// The table of `kind`, opened now if this is its first use, and read
    /// whole if it has at most `read_whole` bytes.
    fn table(&self, kind: Kind, read_whole: u64) -> Option<&Table> {
        let (cell, path) = match kind {
            Kind::Wdl => (&self.wdl, Some(&self.wdl_path)),
            Kind::Dtz => (&self.dtz, self.dtz_path.as_ref()),
        };
        let path = path?;
        cell.get_or_init(|| Table::open(path, &self.layout, kind, read_whole))
            .as_ref()
    }
}

impl Tablebases {
    /// Finds the tables in `paths`, a list of directories separated by `:`
    /// (`;` on Windows), as the UCI option `SyzygyPath` gives them. An
    /// empty list or `<empty>` names no directory, and missing directories
    /// are ignored. When a file is in several directories, the first copy is
    /// used; if its size shows it incomplete, the table is taken to be
    /// missing, as in Fathom.
    pub fn open(paths: &str) -> Tablebases {
        Tablebases::open_reading_whole(paths, file::READ_WHOLE)
    }

    /// [`open`](Self::open), with files of up to `read_whole` bytes read
    /// whole. Tests use 0 to read every file block by block, as large
    /// files are.
    fn open_reading_whole(paths: &str, read_whole: u64) -> Tablebases {
        let directories = file::directories(paths);
        let mut tables = Tablebases {
            entries: Vec::new(),
            by_key: HashMap::new(),
            max_pieces: 0,
            dtz_files: 0,
            read_whole,
        };
        if directories.is_empty() {
            return tables;
        }
        for name in table_names() {
            let Some(wdl_path) = file::find(&directories, &(name.clone() + Kind::Wdl.suffix()))
            else {
                continue;
            };
            let dtz_path = file::find(&directories, &(name.clone() + Kind::Dtz.suffix()));
            let (first, second) = name.split_at(name.find('v').expect("a table name has a v"));
            let counts = [side_counts(first), side_counts(&second[1..])];
            let key = material_key(&counts);
            let mirrored = material_key(&[counts[1], counts[0]]);
            let num = name.len() - 1;
            tables.by_key.insert(key, tables.entries.len());
            tables.by_key.insert(mirrored, tables.entries.len());
            tables.max_pieces = tables.max_pieces.max(num);
            tables.dtz_files += usize::from(dtz_path.is_some());
            tables.entries.push(Entry {
                key,
                symmetric: key == mirrored,
                layout: layout(&counts, num),
                wdl_path,
                dtz_path,
                wdl: OnceLock::new(),
                dtz: OnceLock::new(),
            });
        }
        tables
    }

    /// The most pieces, kings included, of any table found: positions with
    /// more cannot be probed. 0 if no table was found.
    pub fn max_pieces(&self) -> usize {
        self.max_pieces
    }

    /// The number of WDL files found.
    pub fn wdl_files(&self) -> usize {
        self.entries.len()
    }

    /// The number of DTZ files found. A DTZ file is used only if the WDL
    /// file of the same material was found too.
    pub fn dtz_files(&self) -> usize {
        self.dtz_files
    }

    /// The position's value with best play, assuming its fifty-move counter
    /// is 0 (the counter of `position` is ignored).
    ///
    /// Probes the WDL tables of the position and of the positions reached
    /// by captures.
    pub fn probe_wdl(&self, position: &Position) -> Option<Wdl> {
        if !self.can_probe(position) {
            return None;
        }
        let (wdl, _) = self.probe_wdl_value(position)?;
        Wdl::from_value(wdl)
    }

    /// The distance to zeroing: with best play, how many plies until the
    /// next capture or pawn move, from the side to move's point of view,
    /// assuming the position's fifty-move counter is 0 (the counter of
    /// `position` is ignored). Fathom's and python-chess's convention:
    /// - 0 for a draw;
    /// - from 1 to 100 for a win: the side to move can make a winning
    ///   capture or pawn move within that many plies (1 also when it mates
    ///   at once);
    /// - above 100 for a cursed win, which the fifty-move rule draws;
    /// - from −1 to −100 for a loss: the side to move can delay the
    ///   opponent's capture or pawn move by that many plies (−1 when it is
    ///   mated);
    /// - below −100 for a blessed loss.
    ///
    /// A value `n` may stand for `n + 1` plies, and `−n` for `−(n + 1)`:
    /// some tables store distances in moves to save space. They never do
    /// where the rounding would change the result under the fifty-move
    /// rule, but a side that wastes a ply on top of the rounding may then
    /// throw away a win. [`root_probe_dtz`](Self::root_probe_dtz) ranks
    /// moves with this in mind.
    ///
    /// Needs the WDL tables as well as the DTZ tables.
    pub fn probe_dtz(&self, position: &Position) -> Option<i32> {
        if !self.can_probe(position) {
            return None;
        }
        self.probe_dtz_value(position)
    }

    /// Ranks the legal moves of `position` by the DTZ tables, as a search
    /// at the root does to keep only the moves that preserve the best
    /// result. Fathom's `root_probe_dtz`.
    ///
    /// The position's own fifty-move counter counts: a win that would take
    /// the counter past 100 ranks below the wins that do not. With `v` the
    /// distance to zeroing after the move, counted in plies from the root
    /// and positive when the move wins, and `c` the root's counter, ranks
    /// are:
    /// - 1000 for a win with `v + c` at most 99, unless `has_repeated`;
    /// - `1000 − (v + c)` for other wins: 900 at exactly 100 plies, which
    ///   wins only if the tables' distance is exact, and below 900 for wins
    ///   that the fifty-move rule draws;
    /// - 0 for a draw;
    /// - −1000 for a loss with `2|v| + c` below 100, else `−1000 + (|v| +
    ///   c)`, so that a loss the fifty-move rule may yet turn into a draw
    ///   ranks higher.
    ///
    /// `has_repeated` makes all wins rank by distance, so that a search that
    /// keeps the best-ranked moves makes progress towards zeroing. Fathom
    /// leaves to the caller when to set it; it suits a game in which a
    /// position has occurred twice since the last capture or pawn move.
    ///
    /// The score is ±31,744 for ranks at least `bound` above or below 0,
    /// where `bound` is 900 if `use_rule50`, else 1. Between those, a
    /// positive rank `r` scores `max(3, r − 800) / 2` centipawns, rounded
    /// down: 1 up to rank 803, then up to 49 at rank 899; a negative rank
    /// scores the opposite of its absolute value's score.
    ///
    /// Returns the moves in the order of [`Position::legal_moves`], none if
    /// the position is mate or stalemate.
    pub fn root_probe_dtz(
        &self,
        position: &Position,
        has_repeated: bool,
        use_rule50: bool,
    ) -> Option<Vec<RootMove>> {
        if !self.can_probe(position) {
            return None;
        }
        self.rank_by_dtz(position, has_repeated, use_rule50)
    }

    /// Ranks the legal moves of `position` by the WDL tables alone, for
    /// when DTZ tables are missing. Fathom's `root_probe_wdl`.
    ///
    /// Ranks are 1000 for a win, 899 for a cursed win, 0 for a draw, −899
    /// for a blessed loss and −1000 for a loss, and scores ±31,744 for wins
    /// and losses and ±2 for cursed wins and blessed losses. Unless
    /// `use_rule50`, cursed wins and blessed losses rank and score as wins
    /// and losses.
    pub fn root_probe_wdl(&self, position: &Position, use_rule50: bool) -> Option<Vec<RootMove>> {
        if !self.can_probe(position) {
            return None;
        }
        self.rank_by_wdl(position, use_rule50)
    }

    /// Whether `position` might be in the tables: no castling rights, and
    /// no more pieces than the largest table.
    fn can_probe(&self, position: &Position) -> bool {
        position.castling_rights().is_empty()
            && position.occupied().count() as usize <= self.max_pieces
    }

    /// The entry for the material with key `key`.
    fn entry(&self, key: u64) -> Option<&Entry> {
        self.by_key.get(&key).map(|&index| &self.entries[index])
    }
}

impl fmt::Debug for Tablebases {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tablebases")
            .field("wdl_files", &self.wdl_files())
            .field("dtz_files", &self.dtz_files)
            .field("max_pieces", &self.max_pieces)
            .finish()
    }
}

/// Piece counts by colour (the side named first, or White, then the other)
/// and kind, from pawn to queen; each side also has its king.
type Counts = [[u8; 5]; 2];

/// A number that tells materials apart: the counts, four bits each.
fn material_key(counts: &Counts) -> u64 {
    let mut key = 0;
    for (color, side) in counts.iter().enumerate() {
        for (kind, &count) in side.iter().enumerate() {
            key |= u64::from(count) << (4 * (5 * color + kind));
        }
    }
    key
}

/// The material key of a position, White counted first.
fn position_key(position: &Position) -> u64 {
    let mut counts = [[0; 5]; 2];
    for color in Color::ALL {
        for kind in &PieceKind::ALL[..5] {
            counts[color.index()][kind.index()] = position.pieces(color, *kind).count() as u8;
        }
    }
    material_key(&counts)
}

/// The counts of one side of a table name, such as `KQR`.
fn side_counts(side: &str) -> [u8; 5] {
    let mut counts = [0; 5];
    for letter in side.chars() {
        let kind = PieceKind::from_letter(letter.to_ascii_lowercase())
            .expect("table names use piece letters");
        if kind != PieceKind::King {
            counts[kind.index()] += 1;
        }
    }
    counts
}

/// The encoding layout of the table with these counts and `num` pieces:
/// part of Fathom's `init_tb`.
fn layout(counts: &Counts, num: usize) -> Layout {
    let [white, black] = [usize::from(counts[0][0]), usize::from(counts[1][0])];
    if white + black == 0 {
        // The kings are unique; the kings lead unless another piece is.
        let unique = counts.iter().flatten().filter(|&&count| count == 1).count();
        return Layout {
            num,
            pawns: [0, 0],
            kk_enc: unique == 0,
        };
    }
    let pawns = if black > 0 && (white == 0 || white > black) {
        [black, white]
    } else {
        [white, black]
    };
    Layout {
        num,
        pawns,
        kk_enc: false,
    }
}

/// The names of every table of up to seven pieces, as Fathom's `tb_init`
/// lists them: the side with more pieces first, or on a tie the side whose
/// pieces come first in the order Q, R, B, N, P, which is also the order of
/// each side's pieces.
fn table_names() -> Vec<String> {
    const LETTERS: [char; 5] = ['Q', 'R', 'B', 'N', 'P'];
    /// All choices of `len` pieces, each in nondecreasing order.
    fn choices(len: usize) -> Vec<Vec<usize>> {
        let mut all = vec![Vec::new()];
        for _ in 0..len {
            all = all
                .into_iter()
                .flat_map(|choice: Vec<usize>| {
                    let from = choice.last().copied().unwrap_or(0);
                    (from..LETTERS.len()).map(move |next| {
                        let mut longer = choice.clone();
                        longer.push(next);
                        longer
                    })
                })
                .collect();
        }
        all
    }
    let letters = |choice: &[usize]| -> String { choice.iter().map(|&i| LETTERS[i]).collect() };

    let mut names = Vec::new();
    for others in 1..=MAX_PIECES - 2 {
        for first in others.div_ceil(2)..=others {
            let second = others - first;
            for strong in choices(first) {
                for weak in choices(second) {
                    if first == second && strong > weak {
                        continue;
                    }
                    names.push(format!("K{}vK{}", letters(&strong), letters(&weak)));
                }
            }
        }
    }
    names
}

#[cfg(test)]
mod tests;
