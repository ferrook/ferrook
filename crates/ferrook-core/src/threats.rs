// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Threat and pawn-pair inputs for the evaluation network, as the M7
//! clean-room report describes the form Stockfish, PlentyChess, Reckless,
//! Viridithas, Stormphrax and Caissa use (no engine's code was read).
//!
//! **Threats.** One input per attacker (kind and colour, square) and victim
//! (kind and colour, square), present when the victim stands on a square the
//! attacker attacks with the board's occupancy; defended pieces of one's own
//! count too. Kings are neither attackers nor victims. A threat is left out
//! when the reverse one always holds as well: a pawn on a bishop or a queen,
//! a bishop or a rook on a queen; and a pawn on a pawn is left to the pawn
//! pairs, so a pawn's victims are knights and rooks. Of two pieces of one
//! kind that attack each other, only the threat from the lower square, as
//! the side sees the board, counts.
//!
//! Each side sees the board from its own point of view: ranks flipped and
//! colours swapped for Black, and mirrored left to right when that side's
//! king stands on files e–h, as the network's king buckets do. Inputs come
//! in one block per (attacker kind and colour, victim kind and colour) kept;
//! inside a block, attacker squares in order and, for each, the victim
//! square's place among the squares the attacker reaches on an empty board.
//! A block's size is the attacker's count of empty-board attacks over the
//! squares it can stand on: pawn 84 (ranks 2–7), knight 336, bishop 560, rook
//! 896, queen 1,456. Per attacker colour 4 × 84 + 10 × 336 + 8 × 560 + 8 ×
//! 896 + 10 × 1,456 = 29,904, so [`THREATS`] = 59,808.
//!
//! **Pawn pairs.** Every unordered pair of pawns whose files differ by at most
//! one, by the two pawns' ids (own or opponent's, and one of 48 squares on
//! ranks 2–7, as the side sees them): 96 ids, [`PAIRS`] = 96 × 95 / 2 index
//! slots, of which only pairs on the same or neighbouring files are ever
//! used.

use std::sync::LazyLock;

use crate::attacks;
use crate::{Bitboard, Color, Piece, PieceKind, Position, Square};

/// The number of threat inputs for one side.
pub const THREATS: usize = 59_808;
/// The number of pawn-pair inputs for one side.
pub const PAIRS: usize = 96 * 95 / 2;

/// The kinds that attack and are attacked, kings excluded.
const KINDS: [PieceKind; 5] = [
    PieceKind::Pawn,
    PieceKind::Knight,
    PieceKind::Bishop,
    PieceKind::Rook,
    PieceKind::Queen,
];

/// Whether a threat by an `attacker` on a `victim` is an input: kings never
/// are, and neither are the threats whose reverse always holds (a pawn on a
/// bishop or a queen; a bishop or a rook on a queen) or a pawn on a pawn.
pub const fn kept(attacker: PieceKind, victim: PieceKind) -> bool {
    match (attacker, victim) {
        (PieceKind::King, _) | (_, PieceKind::King) => false,
        (PieceKind::Pawn, victim) => matches!(victim, PieceKind::Knight | PieceKind::Rook),
        (PieceKind::Bishop | PieceKind::Rook, PieceKind::Queen) => false,
        _ => true,
    }
}

/// The shape of an attack, as a side sees it: own pawns attack towards the
/// far side, the opponent's towards the near side; other kinds alike.
fn shape(own: bool, kind: PieceKind) -> usize {
    match kind {
        PieceKind::Pawn => usize::from(!own),
        other => other.index() + 1,
    }
}

/// What a piece of the given shape reaches from `square` on an empty board;
/// nothing where it cannot stand (a pawn on the first or last rank).
fn empty_reach(shape: usize, square: Square) -> Bitboard {
    match shape {
        0 | 1 if square.rank() == 0 || square.rank() == 7 => Bitboard::EMPTY,
        0 => attacks::pawn_attacks(Color::White, square),
        1 => attacks::pawn_attacks(Color::Black, square),
        2 => attacks::knight_attacks(square),
        3 => attacks::bishop_attacks(square, Bitboard::EMPTY),
        4 => attacks::rook_attacks(square, Bitboard::EMPTY),
        _ => attacks::queen_attacks(square, Bitboard::EMPTY),
    }
}

/// What both sides make of a threat between two pieces, wherever they stand.
#[derive(Clone, Copy)]
struct Pair {
    /// Each side's first input for it, White's then Black's, or
    /// [`NO_INPUT`]: a king has none.
    starts: [u32; 2],
    /// The attacker's [`shape`] as each side sees it.
    shapes: [u8; 2],
    /// Whether the two are of one kind, so that only one of the threats
    /// between them is an input.
    alike: bool,
}

/// The index tables: for each attack shape, each square's empty-board reach
/// and the count of reached squares before it; and each block's start.
struct Tables {
    reach: [[Bitboard; 64]; 6],
    before: [[u32; 64]; 6],
    /// By attacker own or not, attacker kind, victim own or not, victim kind
    /// (kinds pawn to queen): the block's first index, or `u32::MAX` when
    /// that threat is no input.
    start: [[[[u32; 5]; 2]; 5]; 2],
    /// By attacker and victim (see [`Piece::index`]), for [`Numbering`].
    pairs: [[Pair; 12]; 12],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let mut reach = [[Bitboard::EMPTY; 64]; 6];
    let mut before = [[0u32; 64]; 6];
    let mut total = [0u32; 6];
    for (shape, (reach, before)) in reach.iter_mut().zip(before.iter_mut()).enumerate() {
        for square in Square::all() {
            reach[square.index()] = empty_reach(shape, square);
            before[square.index()] = total[shape];
            total[shape] += reach[square.index()].count();
        }
    }
    let mut start = [[[[u32::MAX; 5]; 2]; 5]; 2];
    let mut next = 0u32;
    for own in [true, false] {
        for (a, &attacker) in KINDS.iter().enumerate() {
            for victim_own in [true, false] {
                for (v, &victim) in KINDS.iter().enumerate() {
                    if kept(attacker, victim) {
                        start[usize::from(!own)][a][usize::from(!victim_own)][v] = next;
                        next += total[shape(own, attacker)];
                    }
                }
            }
        }
    }
    assert_eq!(next as usize, THREATS);
    let pairs = Piece::ALL.map(|attacker| {
        Piece::ALL.map(|victim| {
            let (kind, victim_kind) = (attacker.kind(), victim.kind());
            let king = kind == PieceKind::King || victim_kind == PieceKind::King;
            let own = Color::ALL.map(|side| (attacker.color() == side, victim.color() == side));
            Pair {
                starts: own.map(|(own, victim_own)| {
                    if king {
                        NO_INPUT
                    } else {
                        start[usize::from(!own)][kind.index()][usize::from(!victim_own)]
                            [victim_kind.index()]
                    }
                }),
                shapes: own.map(|(own, _)| shape(own, kind) as u8),
                alike: kind == victim_kind,
            }
        })
    });
    Tables {
        reach,
        before,
        start,
        pairs,
    }
});

/// Which way a side sees the board left to right with its king on `king`:
/// mirrored (7) when the king stands on files e–h, else not (0).
pub fn mirror_of(king: Square) -> usize {
    if king.file() >= 4 { 7 } else { 0 }
}

/// `square` as `side` sees the board, with `mirror` (see [`mirror_of`]).
fn view(side: Color, mirror: usize, square: Square) -> usize {
    square.relative_to(side).index() ^ mirror
}

/// The index of `side`'s input for the threat of `attacker` on `from`
/// against `victim` on `to` (which `from` attacks), `side` seeing the board
/// with `mirror` (see [`mirror_of`]); `None` when that threat is no input.
pub fn threat_input(
    side: Color,
    mirror: usize,
    attacker: Piece,
    from: Square,
    victim: Piece,
    to: Square,
) -> Option<usize> {
    let (kind, victim_kind) = (attacker.kind(), victim.kind());
    if kind == PieceKind::King || victim_kind == PieceKind::King {
        return None;
    }
    let tables = &*TABLES;
    let own = attacker.color() == side;
    let block = tables.start[usize::from(!own)][kind.index()][usize::from(victim.color() != side)]
        [victim_kind.index()];
    if block == u32::MAX {
        return None;
    }
    let (from, to) = (view(side, mirror, from), view(side, mirror, to));
    // Of two pieces of one kind, which attack each other, the threat from
    // the lower square as this side sees the board: the same one from either
    // side's view of the same game, one input a side.
    if kind == victim_kind && to < from {
        return None;
    }
    let shape = shape(own, kind);
    let below = Bitboard((1u64 << to) - 1);
    let place = (tables.reach[shape][from] & below).count();
    Some((block + tables.before[shape][from] + place) as usize)
}

/// The index of `side`'s input for the pawns `a` and `b` (on files at most
/// one apart), `side` seeing the board with `mirror` (see [`mirror_of`]).
pub fn pair_input(side: Color, mirror: usize, a: (Piece, Square), b: (Piece, Square)) -> usize {
    let id = |(pawn, square): (Piece, Square)| {
        usize::from(pawn.color() != side) * 48 + view(side, mirror, square) - 8
    };
    pair_of(id(a), id(b))
}

/// What [`Numbering`] gives a side for a threat that is no input of its.
pub const NO_INPUT: u32 = u32::MAX;

/// Numbers inputs for both sides at once, as the updates of a move need them
/// (see [`Board::threat_changes`]): White's number, then Black's, the ones
/// [`threat_input`] and [`pair_input`] give each side alone.
#[derive(Clone, Copy)]
pub struct Numbering {
    tables: &'static Tables,
    /// What each side's view of a square is, by exclusive or with its index.
    views: [usize; 2],
}

impl Numbering {
    /// For sides seeing the board with `mirrors`, White's then Black's (see
    /// [`mirror_of`]).
    pub fn new(mirrors: [usize; 2]) -> Numbering {
        Numbering {
            tables: &TABLES,
            views: [mirrors[0], mirrors[1] ^ 56],
        }
    }

    /// Both sides' inputs for the threat of `attacker` on `from` against
    /// `victim` on `to` (which `from` attacks), or [`NO_INPUT`]; none with a
    /// king in it.
    #[inline]
    pub fn threat(self, attacker: Piece, from: Square, victim: Piece, to: Square) -> [u32; 2] {
        let pair = &self.tables.pairs[attacker.index()][victim.index()];
        [0, 1].map(|side| {
            let start = pair.starts[side];
            let shape = usize::from(pair.shapes[side]);
            let from = (from.index() ^ self.views[side]) & 63;
            let to = (to.index() ^ self.views[side]) & 63;
            let below = Bitboard((1u64 << to) - 1);
            let place =
                self.tables.before[shape][from] + (self.tables.reach[shape][from] & below).count();
            if start == NO_INPUT || (pair.alike && to < from) {
                NO_INPUT
            } else {
                start + place
            }
        })
    }

    /// Both sides' inputs for the pawns `a` and `b` (on files at most one
    /// apart).
    #[inline]
    pub fn pair(self, a: (Piece, Square), b: (Piece, Square)) -> [u32; 2] {
        [0, 1].map(|side| {
            let id = |(pawn, square): (Piece, Square)| {
                let own = (pawn.color() == Color::White) == (side == 0);
                usize::from(!own) * 48 + ((square.index() ^ self.views[side]) & 63) - 8
            };
            pair_of(id(a), id(b)) as u32
        })
    }
}

/// The pair input of the pawns with ids `x` and `y` (see [`pair_input`]).
#[inline]
fn pair_of(x: usize, y: usize) -> usize {
    let (i, j) = (x.min(y), x.max(y));
    i * (2 * 96 - i - 1) / 2 + (j - i - 1)
}

/// What `piece` on `square` attacks, with `occupied`.
fn reach(piece: Piece, square: Square, occupied: Bitboard) -> Bitboard {
    match piece.kind() {
        PieceKind::Pawn => attacks::pawn_attacks(piece.color(), square),
        PieceKind::Knight => attacks::knight_attacks(square),
        PieceKind::Bishop => attacks::bishop_attacks(square, occupied),
        PieceKind::Rook => attacks::rook_attacks(square, occupied),
        PieceKind::Queen => attacks::queen_attacks(square, occupied),
        PieceKind::King => attacks::king_attacks(square),
    }
}

/// The board as the inputs need it: the squares of each colour and of each
/// kind, and what stands on each square.
#[derive(Clone, Debug)]
pub struct Board {
    by_color: [Bitboard; 2],
    by_kind: [Bitboard; 6],
    squares: [Option<Piece>; 64],
}

impl Board {
    /// The pieces of `position`.
    pub fn from_position(position: &Position) -> Board {
        Board {
            by_color: position.by_color,
            by_kind: position.by_kind,
            squares: position.board,
        }
    }

    /// A board with these pieces (each colour must have one king).
    pub fn from_pieces(pieces: impl IntoIterator<Item = (Square, Piece)>) -> Board {
        let mut board = Board {
            by_color: [Bitboard::EMPTY; 2],
            by_kind: [Bitboard::EMPTY; 6],
            squares: [None; 64],
        };
        for (square, piece) in pieces {
            board.put(square, piece);
        }
        board
    }

    fn occupied(&self) -> Bitboard {
        self.by_color[0] | self.by_color[1]
    }

    fn kings(&self) -> Bitboard {
        self.by_kind[PieceKind::King.index()]
    }

    fn pawns(&self) -> Bitboard {
        self.by_kind[PieceKind::Pawn.index()]
    }

    /// The piece on `square`, which must hold one.
    fn at(&self, square: Square) -> Piece {
        self.squares[square.index()].expect("a piece on the square")
    }

    /// Puts `piece` on the empty `square`.
    pub fn put(&mut self, square: Square, piece: Piece) {
        debug_assert!(self.squares[square.index()].is_none(), "{square} is taken");
        let (color, kind) = (piece.color().index(), piece.kind().index());
        self.by_color[color] = self.by_color[color].with(square);
        self.by_kind[kind] = self.by_kind[kind].with(square);
        self.squares[square.index()] = Some(piece);
    }

    /// Takes the piece off `square`, which must hold one.
    pub fn take(&mut self, square: Square) -> Piece {
        let piece = self.at(square);
        let (color, kind) = (piece.color().index(), piece.kind().index());
        self.by_color[color] = self.by_color[color].without(square);
        self.by_kind[kind] = self.by_kind[kind].without(square);
        self.squares[square.index()] = None;
        piece
    }

    /// Which way `side` sees the board left to right (see [`mirror_of`]).
    pub fn mirror(&self, side: Color) -> usize {
        let king = (self.by_color[side.index()] & self.kings())
            .first()
            .expect("each side has a king");
        mirror_of(king)
    }

    /// The bishops and queens, and the rooks and queens, of both colours.
    fn sliders(&self) -> (Bitboard, Bitboard) {
        let kind = |kind: PieceKind| self.by_kind[kind.index()];
        let queens = kind(PieceKind::Queen);
        (
            kind(PieceKind::Bishop) | queens,
            kind(PieceKind::Rook) | queens,
        )
    }

    /// The pawns and knights that attack `square`.
    fn leapers(&self, square: Square) -> Bitboard {
        let [white, black] = self.by_color;
        (attacks::pawn_attacks(Color::Black, square) & white & self.pawns())
            | (attacks::pawn_attacks(Color::White, square) & black & self.pawns())
            | (attacks::knight_attacks(square) & self.by_kind[PieceKind::Knight.index()])
    }

    /// Calls `input` with the index of each threat input present for `side`.
    pub fn threats(&self, side: Color, mut input: impl FnMut(usize)) {
        let occupied = self.occupied();
        let mirror = self.mirror(side);
        let victims = occupied & !self.kings();
        for from in victims {
            let attacker = self.at(from);
            for to in reach(attacker, from, occupied) & victims {
                if let Some(index) = threat_input(side, mirror, attacker, from, self.at(to), to) {
                    input(index);
                }
            }
        }
    }

    /// Calls `input` with the index of each pawn-pair input present for
    /// `side`.
    pub fn pairs(&self, side: Color, mut input: impl FnMut(usize)) {
        let mirror = self.mirror(side);
        let pawns = self.pawns();
        for a in pawns {
            for b in pawns {
                if b.index() > a.index() && a.file().abs_diff(b.file()) <= 1 {
                    input(pair_input(side, mirror, (self.at(a), a), (self.at(b), b)));
                }
            }
        }
    }

    /// Calls `change(attacker, from, victim, to, sign)` for each threat that
    /// the piece on `square` takes part in, as attacker or victim, with
    /// `sign`; and for each threat that it blocks, a slider's on the first
    /// piece beyond it, with `-sign`. Call it with 1 just after putting the
    /// piece on `square`, with −1 just before taking it off: the threats it
    /// reports with their signs are then exactly those the step makes and
    /// breaks. Threats with a king in them are left out (no input has one),
    /// but a king blocks like any piece.
    pub fn threat_changes(
        &self,
        square: Square,
        sign: i32,
        mut change: impl FnMut(Piece, Square, Piece, Square, i32),
    ) {
        let occupied = self.occupied();
        let victims = occupied & !self.kings();
        let piece = self.at(square);
        // The square's diagonals and its rank and file, each up to the first
        // piece either way: what a bishop and a rook on it attack, and so
        // the sliders that attack it, which are also those it blocks.
        let diagonals = attacks::bishop_attacks(square, occupied);
        let straights = attacks::rook_attacks(square, occupied);
        let (diagonal, straight) = self.sliders();
        let sliders = (diagonals & diagonal) | (straights & straight);
        let reached = match piece.kind() {
            PieceKind::Pawn => attacks::pawn_attacks(piece.color(), square),
            PieceKind::Knight => attacks::knight_attacks(square),
            PieceKind::Bishop => diagonals,
            PieceKind::Rook => straights,
            PieceKind::Queen => diagonals | straights,
            PieceKind::King => Bitboard::EMPTY,
        };
        for to in reached & victims {
            change(piece, square, self.at(to), to, sign);
        }
        if piece.kind() != PieceKind::King {
            for from in self.leapers(square) | sliders {
                change(self.at(from), from, piece, square, sign);
            }
        }
        // Each slider attacking the square reaches, without the piece, the
        // first piece beyond it on the same line, and only that one more.
        for from in sliders {
            // Squares are numbered monotonically along a line, so the piece
            // past `square` is the lowest occupied square past it when the
            // line runs up from the slider, the highest when it runs down.
            let at = square.bitboard().0;
            let upward = square.index() > from.index();
            let past = if upward { !(at | (at - 1)) } else { at - 1 };
            let ahead = attacks::line(from, square).0 & past & occupied.0;
            if ahead == 0 {
                continue;
            }
            let to = Square::from_index(if upward {
                ahead.trailing_zeros()
            } else {
                63 - ahead.leading_zeros()
            });
            if victims.contains(to) {
                change(self.at(from), from, self.at(to), to, -sign);
            }
        }
    }

    /// Calls `change(a, b, sign)` for each pawn pair the piece on `square`
    /// makes, if it is a pawn: with every other pawn on its file or a
    /// neighbouring one. Signs as for [`Board::threat_changes`].
    pub fn pair_changes(
        &self,
        square: Square,
        sign: i32,
        mut change: impl FnMut((Piece, Square), (Piece, Square), i32),
    ) {
        let piece = self.at(square);
        if piece.kind() != PieceKind::Pawn {
            return;
        }
        let file = square.file();
        let mut near = Bitboard::file(file);
        if file > 0 {
            near |= Bitboard::file(file - 1);
        }
        if file < 7 {
            near |= Bitboard::file(file + 1);
        }
        for other in (self.pawns() & near).without(square) {
            change((piece, square), (self.at(other), other), sign);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn the_blocks_have_the_report_s_sizes() {
        let tables = &*TABLES;
        let totals: Vec<u32> = (0..6)
            .map(|shape| tables.reach[shape].iter().map(|r| r.count()).sum())
            .collect();
        assert_eq!(totals, [84, 84, 336, 560, 896, 1456]);
        assert_eq!(THREATS, 59_808);
        assert_eq!(PAIRS, 4_560);
    }

    #[test]
    fn every_threat_has_an_index_of_its_own() {
        // Every (attacker, square, victim, square) an empty board allows, for
        // the kinds kept: indices from 0 to THREATS, each once.
        let tables = &*TABLES;
        let mut seen = vec![false; THREATS];
        for own in [true, false] {
            for (a, &attacker) in KINDS.iter().enumerate() {
                for victim_own in [true, false] {
                    for (v, &victim) in KINDS.iter().enumerate() {
                        let block = tables.start[usize::from(!own)][a][usize::from(!victim_own)][v];
                        assert_eq!(block == u32::MAX, !kept(attacker, victim));
                        if block == u32::MAX {
                            continue;
                        }
                        let shape = shape(own, attacker);
                        for from in 0..64 {
                            for (place, _) in tables.reach[shape][from].into_iter().enumerate() {
                                let index = (block + tables.before[shape][from]) as usize + place;
                                assert!(!seen[index], "{index} twice");
                                seen[index] = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    fn board(fen: &str) -> Board {
        Board::from_position(&Position::from_fen(fen).unwrap())
    }

    fn inputs(board: &Board, side: Color) -> (Vec<usize>, Vec<usize>) {
        let mut threats = Vec::new();
        board.threats(side, |i| threats.push(i));
        let mut pairs = Vec::new();
        board.pairs(side, |i| pairs.push(i));
        threats.sort_unstable();
        pairs.sort_unstable();
        (threats, pairs)
    }

    /// `fen` with the colours swapped and the ranks flipped: the same game
    /// from the other side.
    fn flipped(fen: &str) -> String {
        let fields: Vec<&str> = fen.split(' ').collect();
        let ranks: Vec<String> = fields[0]
            .split('/')
            .rev()
            .map(|rank| {
                rank.chars()
                    .map(|c| {
                        if c.is_ascii_uppercase() {
                            c.to_ascii_lowercase()
                        } else {
                            c.to_ascii_uppercase()
                        }
                    })
                    .collect()
            })
            .collect();
        let side = if fields[1] == "w" { "b" } else { "w" };
        format!("{} {side} - - 0 1", ranks.join("/"))
    }

    /// `fen` mirrored left to right.
    fn mirrored(fen: &str) -> String {
        let fields: Vec<&str> = fen.split(' ').collect();
        let ranks: Vec<String> = fields[0]
            .split('/')
            .map(|rank| {
                let mut squares = String::new();
                for c in rank.chars() {
                    match c.to_digit(10) {
                        Some(n) => squares.extend(std::iter::repeat_n('1', n as usize)),
                        None => squares.push(c),
                    }
                }
                squares.chars().rev().collect()
            })
            .collect();
        format!("{} {} - - 0 1", ranks.join("/"), fields[1])
    }

    const FENS: &[&str] = &[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w - - 0 1",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/8/8/3q4/8/8/8/2R1K3 b - - 0 1",
    ];

    #[test]
    fn each_side_sees_its_own_view() {
        // White's inputs in a position are Black's in the flipped one, and a
        // position mirrored left to right gives the same inputs (the king's
        // mirror undoes it), for both sides.
        for fen in FENS {
            let original = board(fen);
            let other = board(&flipped(fen));
            assert_eq!(
                inputs(&original, Color::White),
                inputs(&other, Color::Black),
                "{fen}"
            );
            assert_eq!(
                inputs(&original, Color::Black),
                inputs(&other, Color::White),
                "{fen}"
            );
            let mirror = board(&mirrored(fen));
            for side in Color::ALL {
                assert_eq!(
                    inputs(&original, side),
                    inputs(&mirror, side),
                    "{fen} mirrored"
                );
            }
        }
    }

    #[test]
    fn hand_counted_threats() {
        // The start, White's pieces: knights b1→d2 and g1→e2; bishops c1→b2,
        // c1→d2, f1→e2, f1→g2; the queen d1→c1, c2, d2, e2 (not e1, a king);
        // rooks a1→a2, b1 and h1→h2, g1; pawns attack nothing occupied. 14,
        // Black's alike: 28 inputs a side.
        let start = board(FENS[0]);
        let (threats, pairs) = inputs(&start, Color::White);
        assert_eq!(threats.len(), 28);
        // Pawn pairs at the start: of one colour, 7 pairs of neighbouring
        // files a side; across the colours, each pawn with the opponent's on
        // its own and neighbouring files, 2 × 2 + 6 × 3 = 22; 36 in all.
        assert_eq!(pairs.len(), 36);
        // Two knights attacking each other count once.
        let knights = board("4k3/8/8/3n4/8/2N5/8/4K3 w - - 0 1");
        let (threats, _) = inputs(&knights, Color::White);
        assert_eq!(threats.len(), 1);
        // A bishop on a queen is no input; the queen on the bishop is.
        let bq = board("4k3/8/8/3q4/8/5B2/8/4K3 w - - 0 1");
        let (threats, _) = inputs(&bq, Color::White);
        assert_eq!(threats.len(), 1);
    }

    /// Each input of `side` with its count: threats, then pairs after them.
    fn counts(board: &Board, side: Color) -> HashMap<usize, i32> {
        let mut counts = HashMap::new();
        board.threats(side, |i| *counts.entry(i).or_insert(0) += 1);
        board.pairs(side, |i| *counts.entry(THREATS + i).or_insert(0) += 1);
        counts
    }

    #[test]
    fn changes_follow_the_board() {
        // Random games: each move as steps, every piece it moves or captures
        // taken off, then every piece it lands put on. For each side whose
        // king keeps its view, the changes the steps report add up to the
        // inputs after the move less those before. Kings that change view
        // are counted, and castling, captures, en passant and promotions
        // all occur.
        let starts = [
            FENS[0],
            FENS[1],
            FENS[2],
            FENS[3],
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "4k3/1P6/8/2pP4/8/8/6p1/4K3 w - c6 0 1",
        ];
        // Less under Miri and in debug builds, as the other tests here.
        let (games, plies) = if cfg!(miri) {
            (1, 3)
        } else if cfg!(debug_assertions) {
            (4, 100)
        } else {
            (12, 150)
        };
        let mut rng = SplitMix64::new(11);
        let (mut moves, mut views) = (0, 0);
        for start in starts {
            for _ in 0..games {
                let mut position = Position::from_fen(start).unwrap();
                for _ in 0..plies {
                    let legal = position.legal_moves();
                    if legal.is_empty() {
                        break;
                    }
                    let mv = legal[rng.below(legal.len() as u64) as usize];
                    let before = Board::from_position(&position);
                    position.play(mv);
                    let after = Board::from_position(&position);
                    let taken: Vec<Square> = Square::all()
                        .filter(|s| {
                            let was = before.squares[s.index()];
                            was.is_some() && was != after.squares[s.index()]
                        })
                        .collect();
                    let put: Vec<(Square, Piece)> = Square::all()
                        .filter_map(|s| {
                            let now = after.squares[s.index()]?;
                            (before.squares[s.index()] != Some(now)).then_some((s, now))
                        })
                        .collect();
                    let sides: Vec<Color> = Color::ALL
                        .into_iter()
                        .filter(|&side| before.mirror(side) == after.mirror(side))
                        .collect();
                    views += 2 - sides.len();
                    let mut deltas = [HashMap::new(), HashMap::new()];
                    let mut board = before.clone();
                    let mut step = |board: &Board, square: Square, sign: i32| {
                        board.threat_changes(square, sign, |attacker, from, victim, to, s| {
                            for &side in &sides {
                                let mirror = after.mirror(side);
                                if let Some(i) =
                                    threat_input(side, mirror, attacker, from, victim, to)
                                {
                                    *deltas[side.index()].entry(i).or_insert(0) += s;
                                }
                            }
                        });
                        board.pair_changes(square, sign, |a, b, s| {
                            for &side in &sides {
                                let i = THREATS + pair_input(side, after.mirror(side), a, b);
                                *deltas[side.index()].entry(i).or_insert(0) += s;
                            }
                        });
                    };
                    for &square in &taken {
                        step(&board, square, -1);
                        board.take(square);
                    }
                    for &(square, piece) in &put {
                        board.put(square, piece);
                        step(&board, square, 1);
                    }
                    assert_eq!(board.squares, after.squares, "{mv}");
                    for &side in &sides {
                        let mut expected = counts(&after, side);
                        for (i, n) in counts(&before, side) {
                            *expected.entry(i).or_insert(0) -= n;
                        }
                        expected.retain(|_, n| *n != 0);
                        let got = &mut deltas[side.index()];
                        got.retain(|_, n| *n != 0);
                        assert_eq!(*got, expected, "{mv} in {}, {side:?}", position.to_fen());
                    }
                    moves += 1;
                }
            }
        }
        if !cfg!(miri) {
            let least = 7 * games * plies / 4;
            assert!(
                moves > least && views > games * 8,
                "{moves} moves, {views} views changed"
            );
        }
    }

    #[test]
    fn numbering_both_sides_matches_numbering_each() {
        // On random boards, every threat between two pieces other than kings
        // and every pawn pair, numbered for both sides at once and for each
        // side alone, for all four pairs of mirrors.
        let mut rng = SplitMix64::new(76);
        let mut inputs = 0;
        for _ in 0..200 {
            let mut squares: Vec<Square> = Square::all().collect();
            for i in (1..64).rev() {
                squares.swap(i, rng.below(i as u64 + 1) as usize);
            }
            let mut pieces = vec![
                (squares[0], Piece::new(Color::White, PieceKind::King)),
                (squares[1], Piece::new(Color::Black, PieceKind::King)),
            ];
            for &square in &squares[2..2 + rng.below(29) as usize] {
                let color = if rng.below(2) == 0 {
                    Color::White
                } else {
                    Color::Black
                };
                let kind = if (1..=6).contains(&square.rank()) {
                    KINDS[rng.below(5) as usize]
                } else {
                    KINDS[1 + rng.below(4) as usize]
                };
                pieces.push((square, Piece::new(color, kind)));
            }
            let board = Board::from_pieces(pieces);
            let occupied = board.occupied();
            let victims = occupied & !board.kings();
            for mirrors in [[0, 0], [0, 7], [7, 0], [7, 7]] {
                let numbering = Numbering::new(mirrors);
                for from in victims {
                    let attacker = board.at(from);
                    for to in reach(attacker, from, occupied) & victims {
                        let victim = board.at(to);
                        let both = numbering.threat(attacker, from, victim, to);
                        for side in Color::ALL {
                            let alone = threat_input(
                                side,
                                mirrors[side.index()],
                                attacker,
                                from,
                                victim,
                                to,
                            );
                            assert_eq!(
                                both[side.index()],
                                alone.map_or(NO_INPUT, |input| input as u32)
                            );
                            inputs += usize::from(alone.is_some());
                        }
                    }
                }
                let pawns = board.pawns();
                for a in pawns {
                    for b in pawns {
                        if a != b && a.file().abs_diff(b.file()) <= 1 {
                            let (x, y) = ((board.at(a), a), (board.at(b), b));
                            let both = numbering.pair(x, y);
                            for side in Color::ALL {
                                let alone = pair_input(side, mirrors[side.index()], x, y);
                                assert_eq!(both[side.index()] as usize, alone);
                            }
                        }
                    }
                }
            }
        }
        assert!(inputs > 10_000, "{inputs} threat inputs compared");
    }

    #[test]
    fn pair_indices_are_distinct() {
        let mut seen = HashSet::new();
        for i in 0..96 {
            for j in i + 1..96 {
                let index = i * (2 * 96 - i - 1) / 2 + (j - i - 1);
                assert!(index < PAIRS && seen.insert(index));
            }
        }
        assert_eq!(seen.len(), PAIRS);
    }
}
