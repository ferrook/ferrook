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
//!
//! **Updates.** A move changes few of these inputs. [`Board::list_move`]
//! lists what it breaks and what it makes once for both sides, and
//! [`ThreatList::broken`] and [`ThreatList::made`] number the list for a side
//! while its columns are being summed.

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

/// The index tables: for each attack shape, each square's empty-board reach
/// and the count of reached squares before it; and each block's start.
struct Tables {
    reach: [[Bitboard; 64]; 6],
    before: [[u32; 64]; 6],
    /// By attacker own or not, attacker kind, victim own or not, victim kind
    /// (kinds pawn to queen): the block's first index, or `u32::MAX` when
    /// that threat is no input.
    start: [[[[u32; 5]; 2]; 5]; 2],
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
    Tables {
        reach,
        before,
        start,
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

/// The number a [`ThreatList`] gives a threat that is no input of a side's:
/// the one after the last input's. A network has no column for it; where one
/// is needed, to make a list's length even, it counts as zeros.
pub const NO_INPUT: usize = THREATS + PAIRS;

/// The tables of `places` in [`ListTables`], each by the attacker's square
/// and the victim's as the side sees them: first the six attack shapes (see
/// [`shape`]); then the shapes 2 to 5 between two pieces of one kind, where
/// only the threat from the lower square counts; then the pawn pairs, by
/// whether each pawn is the opponent's; and a table without any input.
const ALIKE: usize = 4;
const PAWN_PAIRS: usize = 10;
const NO_PLACES: usize = 14;

/// What listing a move takes, computed once.
struct ListTables {
    /// By side, attacker and victim (see [`Piece::index`], four bits each):
    /// the first input of their block, and above bit 28 which of the tables
    /// in `places` is theirs.
    blocks: [[u32; 256]; 2],
    /// By table, attacker's square and victim's: the input's place in its
    /// block, or `u16::MAX` where there is none.
    places: Box<[u16; 1 << 16]>,
    /// By piece and square: what it attacks on an empty board, a king
    /// nothing.
    reach: [[Bitboard; 64]; 12],
    /// By kind.
    partners: [Partners; 6],
    /// By square: its file and the neighbouring ones, without the square.
    near_files: [Bitboard; 64],
    /// By square: the squares from there to the board's edge, first in the
    /// four directions in which the squares' numbers rise (up a file, along
    /// a rank, along the two diagonals), then in their opposites.
    rays: [[Bitboard; 8]; 64],
}

/// Which pieces a kind has threats with that are inputs (see [`kept`]), as
/// masks: every square, or none.
#[derive(Clone, Copy)]
struct Partners {
    /// It attacks past other pieces, as pawns and knights do.
    leaps: Bitboard,
    /// Its threats on queens, and on pawns and bishops, are no inputs.
    not_on_queens: Bitboard,
    not_on_pawns_or_bishops: Bitboard,
    /// Threats on it are inputs: any, by pawns, and by bishops and rooks.
    attacked: Bitboard,
    by_pawns: Bitboard,
    by_bishops_and_rooks: Bitboard,
    /// It makes pawn pairs.
    pairs: Bitboard,
}

static LIST_TABLES: LazyLock<ListTables> = LazyLock::new(|| {
    let tables = &*TABLES;
    let mut places = Box::new([u16::MAX; 1 << 16]);
    for from in Square::all() {
        for to in Square::all() {
            let at = |table: usize| table << 12 | from.index() << 6 | to.index();
            for shape in 0..6 {
                let reach = tables.reach[shape][from.index()];
                if reach.contains(to) {
                    let below = Bitboard(to.bitboard().0 - 1);
                    let place = tables.before[shape][from.index()] + (reach & below).count();
                    places[at(shape)] = place as u16;
                    if shape >= 2 && from.index() < to.index() {
                        places[at(shape + ALIKE)] = place as u16;
                    }
                }
            }
            let on_pawn_ranks = |square: Square| (8..56).contains(&square.index());
            if from != to && on_pawn_ranks(from) && on_pawn_ranks(to) {
                for owners in 0..4 {
                    let from = (owners >> 1) * 48 + from.index() - 8;
                    let to = (owners & 1) * 48 + to.index() - 8;
                    places[at(PAWN_PAIRS + owners)] = pair_of(from, to) as u16;
                }
            }
        }
    }
    let mut blocks = [[0; 256]; 2];
    for side in Color::ALL {
        for attacker in Piece::ALL {
            for victim in Piece::ALL {
                let (kind, victim_kind) = (attacker.kind(), victim.kind());
                let own = attacker.color() == side;
                let victim_own = victim.color() == side;
                let (start, table) = if kept(kind, victim_kind) {
                    let start = tables.start[usize::from(!own)][kind.index()]
                        [usize::from(!victim_own)][victim_kind.index()];
                    let alike = if kind == victim_kind { ALIKE } else { 0 };
                    (start, shape(own, kind) + alike)
                } else if kind == PieceKind::Pawn && victim_kind == PieceKind::Pawn {
                    let owners = 2 * usize::from(!own) + usize::from(!victim_own);
                    (THREATS as u32, PAWN_PAIRS + owners)
                } else {
                    (0, NO_PLACES)
                };
                blocks[side.index()][attacker.index() << 4 | victim.index()] =
                    start | (table as u32) << 28;
            }
        }
    }
    let squares: [Square; 64] = std::array::from_fn(|index| Square::from_index(index as u32));
    let all_or_none = |all: bool| {
        if all {
            !Bitboard::EMPTY
        } else {
            Bitboard::EMPTY
        }
    };
    ListTables {
        blocks,
        places,
        reach: Piece::ALL.map(|piece| {
            squares.map(|square| match piece.kind() {
                PieceKind::King => Bitboard::EMPTY,
                _ => reach(piece, square, Bitboard::EMPTY),
            })
        }),
        partners: PieceKind::ALL.map(|kind| Partners {
            leaps: all_or_none(matches!(kind, PieceKind::Pawn | PieceKind::Knight)),
            not_on_queens: all_or_none(!kept(kind, PieceKind::Queen)),
            not_on_pawns_or_bishops: all_or_none(!kept(kind, PieceKind::Bishop)),
            attacked: all_or_none(kept(PieceKind::Queen, kind)),
            by_pawns: all_or_none(kept(PieceKind::Pawn, kind)),
            by_bishops_and_rooks: all_or_none(kept(PieceKind::Rook, kind)),
            pairs: all_or_none(kind == PieceKind::Pawn),
        }),
        near_files: squares.map(|square| {
            Square::all()
                .filter(|other| *other != square && other.file().abs_diff(square.file()) <= 1)
                .fold(Bitboard::EMPTY, Bitboard::with)
        }),
        rays: squares.map(|square| {
            let ray = |(ranks, files): (i8, i8)| {
                let mut ray = Bitboard::EMPTY;
                let mut next = square.offset(files, ranks);
                while let Some(square) = next {
                    ray = ray.with(square);
                    next = square.offset(files, ranks);
                }
                ray
            };
            let rising = [(1, 0), (0, 1), (1, 1), (1, -1)];
            let falling = rising.map(|(ranks, files)| (-ranks, -files));
            std::array::from_fn(|i| ray(if i < 4 { rising[i] } else { falling[i - 4] }))
        }),
    }
});

/// The pair input of the pawns with ids `x` and `y` (see [`pair_input`]).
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

    /// Calls `input` with both sides' inputs for each threat on the board,
    /// White's and Black's, or [`NO_INPUT`]: in one pass what
    /// [`Board::threats`] lists for each side alone.
    pub fn threats_of_both(&self, mut input: impl FnMut([usize; 2])) {
        let numberings = self.numberings();
        let occupied = self.occupied();
        // Kind by kind, as the processor foresees the same way through `reach`
        // many times better than one that changes with every piece.
        for kind in KINDS {
            let victims = (KINDS.into_iter())
                .filter(|&victim| kept(kind, victim))
                .fold(Bitboard::EMPTY, |all, victim| {
                    all | self.by_kind[victim.index()]
                });
            for color in Color::ALL {
                let attacker = Piece::new(color, kind);
                for from in self.by_kind[kind.index()] & self.by_color[color.index()] {
                    for to in reach(attacker, from, occupied) & victims {
                        let entry = entry((attacker, from), (self.at(to), to));
                        input(numberings.map(|numbering| numbering.input(entry)));
                    }
                }
            }
        }
    }

    /// The same for the pairs of pawns, of which both sides have an input
    /// each, numbered after the threats.
    pub fn pairs_of_both(&self, mut input: impl FnMut([usize; 2])) {
        let numberings = self.numberings();
        let pawns = self.pawns();
        let mut others = pawns;
        for a in pawns {
            others = others.without(a);
            for b in LIST_TABLES.near_files[a.index()] & others {
                let entry = entry((self.at(a), a), (self.at(b), b));
                input(numberings.map(|numbering| numbering.input(entry)));
            }
        }
    }

    /// How each side numbers this board's threats and pawn pairs.
    fn numberings(&self) -> [Numbering; 2] {
        Color::ALL.map(|side| Numbering::new(&LIST_TABLES, side, self.mirror(side)))
    }

    /// Moves a piece on this board and adds to `list` the threats and pawn
    /// pairs that this breaks and makes: `mover` leaves its square; what it
    /// captures, if anything, disappears from the square it goes to or, en
    /// passant, from the one beside that; and `piece` arrives, the mover or
    /// what it promotes to. For castling see [`Board::list_castling`].
    ///
    /// A piece that leaves breaks its threats and those on it, and one that
    /// arrives makes them. Besides, a slider reaches past a square that a
    /// piece has left to the next piece on its line, and no longer reaches
    /// past one where a piece has arrived. A threat may be listed both as
    /// broken and as made; it then cancels out in the sums.
    pub fn list_move(
        &mut self,
        (mover, from): (Piece, Square),
        captured: Option<(Piece, Square)>,
        (piece, to): (Piece, Square),
        list: &mut ThreatList,
    ) {
        let tables = list.tables;
        let mut broken = Adder::to(&mut list.broken);
        let mut made = Adder::to(&mut list.made);
        let before = self.occupied();
        let lines = self.lines(tables, from, before);
        self.touching(tables, mover, from, lines, before, &mut broken);
        self.blocked(from, lines, before, &mut made);
        let without = before.without(from);
        match captured {
            // The capturing piece blocks what the captured one blocked.
            Some((victim, square)) if square == to => {
                let left = without.without(to);
                let lines = self.lines(tables, to, left);
                self.touching(tables, victim, to, lines, left, &mut broken);
                self.touching(tables, piece, to, lines, left, &mut made);
            }
            Some((victim, square)) => {
                let left = without.without(square);
                let lines = self.lines(tables, square, left);
                self.touching(tables, victim, square, lines, left, &mut broken);
                self.blocked(square, lines, left, &mut made);
                let lines = self.lines(tables, to, left);
                self.touching(tables, piece, to, lines, left, &mut made);
                self.blocked(to, lines, left, &mut broken);
            }
            None => {
                let lines = self.lines(tables, to, without);
                self.touching(tables, piece, to, lines, without, &mut made);
                self.blocked(to, lines, without, &mut broken);
            }
        }
        let (broken, made) = (broken.count, made.count);
        debug_assert!(broken.max(made) + 3 <= LISTED);
        list.broken.count = broken;
        list.made.count = made;
        self.take(from);
        if let Some((_, square)) = captured {
            self.take(square);
        }
        self.put(to, piece);
    }

    /// Castles on this board, and adds to `list` what that breaks and makes, as
    /// [`Board::list_move`] does for other moves. In Chess960 the king or the
    /// rook may land on the other's square, so both leave before either arrives.
    pub fn list_castling(
        &mut self,
        leaving: [(Piece, Square); 2],
        arriving: [(Piece, Square); 2],
        list: &mut ThreatList,
    ) {
        let tables = list.tables;
        let mut broken = Adder::to(&mut list.broken);
        let mut made = Adder::to(&mut list.made);
        for (piece, square) in leaving {
            let occupied = self.occupied();
            let lines = self.lines(tables, square, occupied);
            self.touching(tables, piece, square, lines, occupied, &mut broken);
            self.blocked(square, lines, occupied, &mut made);
            self.take(square);
        }
        for (piece, square) in arriving {
            let occupied = self.occupied();
            let lines = self.lines(tables, square, occupied);
            self.touching(tables, piece, square, lines, occupied, &mut made);
            self.blocked(square, lines, occupied, &mut broken);
            self.put(square, piece);
        }
        let (broken, made) = (broken.count, made.count);
        debug_assert!(broken.max(made) + 3 <= LISTED);
        list.broken.count = broken;
        list.made.count = made;
    }

    /// Which piece stands on `square`, by its index: a number of no piece on
    /// an empty square.
    #[inline(always)]
    fn code(&self, square: u32) -> u32 {
        self.squares[square as usize & 63].map_or(12, |piece| piece.index() as u32)
    }

    /// The pieces of `occupied` that `square`'s lines meet first, one for
    /// each of the eight directions: found by the lowest or the highest bit
    /// of a ray, as the attack tables would push the network's columns out
    /// of the caches.
    #[inline(always)]
    fn lines(&self, tables: &ListTables, square: Square, occupied: Bitboard) -> Lines {
        let [_, _, bishops, rooks, queens, _] = self.by_kind;
        let rays = &tables.rays[square.index()];
        let on = |direction: usize| (rays[direction] & occupied).0;
        let rising = |direction: usize| Bitboard(on(direction).isolate_lowest_one());
        let falling = |direction: usize| Bitboard(on(direction).isolate_highest_one());
        let straights = rising(0) | rising(1) | falling(4) | falling(5);
        let diagonals = rising(2) | rising(3) | falling(6) | falling(7);
        Lines {
            ends: straights | diagonals,
            sliders: (straights & (rooks | queens)) | (diagonals & (bishops | queens)),
        }
    }

    /// Adds the threats of `piece` on `square` and those on it, and its pawn
    /// pairs, all with the pieces of `others`, whose first on its lines are
    /// `lines`.
    #[inline(always)]
    fn touching(
        &self,
        tables: &ListTables,
        piece: Piece,
        square: Square,
        lines: Lines,
        others: Bitboard,
        adder: &mut Adder,
    ) {
        let [pawns, knights, bishops, _, queens, kings] = self.by_kind;
        let [white, black] = self.by_color;
        let partners = &tables.partners[piece.kind().index()];
        let left_out = kings
            | (queens & partners.not_on_queens)
            | ((pawns | bishops) & partners.not_on_pawns_or_bishops);
        let victims = tables.reach[piece.index()][square.index()]
            & (lines.ends | partners.leaps)
            & others
            & !left_out;
        let attacking_pawns = ((attacks::pawn_attacks(Color::Black, square) & white)
            | (attacks::pawn_attacks(Color::White, square) & black))
            & pawns;
        let attackers = ((attacking_pawns & partners.by_pawns & others)
            | (attacks::knight_attacks(square) & knights & others)
            | (lines.sliders & (queens | partners.by_bishops_and_rooks)))
            & partners.attacked;
        let pairs = tables.near_files[square.index()] & pawns & others & partners.pairs;
        let (piece, square) = (piece.index() as u32, square.index() as u32);
        let (attacker, victim) = (piece << 16 | square << 6, piece << 12 | square);
        adder.add::<3>(victims, |to| attacker | self.code(to) << 12 | to);
        adder.add::<2>(attackers, |from| self.code(from) << 16 | from << 6 | victim);
        adder.add::<0>(pairs, |from| self.code(from) << 16 | from << 6 | victim);
    }

    /// Adds the threats that a piece on `square` blocks, or would block: each
    /// slider's of `lines` on the piece at the other end of its line. Those
    /// of a bishop or a rook on a queen are no inputs.
    #[inline(always)]
    fn blocked(&self, square: Square, lines: Lines, others: Bitboard, adder: &mut Adder) {
        let [.., queens, kings] = self.by_kind;
        let ends = lines.ends & others & !kings;
        for slider in lines.sliders {
            let victims = if queens.contains(slider) {
                ends
            } else {
                ends & !queens
            };
            let beyond = victims & attacks::line(slider, square).without(slider);
            let (from, to) = (slider.index() as u32, beyond.0.trailing_zeros() & 63);
            adder.push(
                self.code(from) << 16 | self.code(to) << 12 | from << 6 | to,
                !beyond.is_empty(),
            );
        }
    }
}

/// What a square's lines meet first (see [`Board::lines`]).
#[derive(Clone, Copy)]
struct Lines {
    /// The first piece in every direction.
    ends: Bitboard,
    /// Those that attack the square along the line: what a piece there
    /// blocks.
    sliders: Bitboard,
}

/// The most threats and pawn pairs a list holds, a power of two, so that a
/// masked index stays inside.
///
/// A piece on a square has at most 8 threats of its own, 20 on it (4 by
/// pawns, 8 by knights, 8 by sliders) and 15 pawn pairs, and blocks at most
/// 8 more. A move takes off two pieces and puts on one, or, castling, two
/// each way, so a list ends below 3 × 51 = 153, and an [`Adder`] writes at
/// most three places ahead.
const LISTED: usize = 256;

/// The threats and pawn pairs that moves break and make (see
/// [`Board::list_move`]), for both sides. A search keeps one list and uses it
/// for every move, so that no move pays for clearing it.
pub struct ThreatList {
    tables: &'static ListTables,
    broken: Listed,
    made: Listed,
    /// By side, the inputs broken and those made, as
    /// [`ThreatList::number`] left them.
    inputs: [[Listed; 2]; 2],
}

/// How a side numbers threats and pawn pairs.
#[derive(Clone, Copy)]
struct Numbering {
    blocks: &'static [u32; 256],
    places: &'static [u16; 1 << 16],
    /// How the side sees an entry's two squares: by exclusive or.
    views: u32,
}

impl Numbering {
    /// For `side`, seeing the board with `mirror` (see [`mirror_of`]).
    #[inline(always)]
    fn new(tables: &'static ListTables, side: Color, mirror: usize) -> Numbering {
        // How the side sees the first square, 0: exclusive or with it turns
        // any square into how the side sees that one.
        let view = view(side, mirror, Square::A1);
        Numbering {
            blocks: &tables.blocks[side.index()],
            places: &tables.places,
            views: (view << 6 | view) as u32,
        }
    }

    /// The number of the side's input for `entry` (see [`Listed`]), or
    /// [`NO_INPUT`].
    #[inline(always)]
    fn input(self, entry: u32) -> usize {
        let block = self.blocks[(entry >> 12) as usize & 255];
        let place = self.places[(block >> 16 & 0xf000 | (entry ^ self.views) & 0xfff) as usize];
        ((block & 0xffff) as usize + usize::from(place)).min(NO_INPUT)
    }
}

/// Threats and pawn pairs, each in one number: from the top the attacker and
/// the victim (four bits each, see [`Piece::index`]) and their squares (six
/// bits each); or the numbers of inputs.
struct Listed {
    entries: [u32; LISTED],
    count: usize,
}

/// The entry of a [`Listed`] for the threat of the first piece on the second,
/// or for two pawns.
fn entry((attacker, from): (Piece, Square), (victim, to): (Piece, Square)) -> u32 {
    let pieces = attacker.index() << 4 | victim.index();
    (pieces << 12 | from.index() << 6 | to.index()) as u32
}

impl Listed {
    const EMPTY: Listed = Listed {
        entries: [0; LISTED],
        count: 0,
    };

    #[inline(always)]
    fn as_slice(&self) -> &[u32] {
        &self.entries[..self.count.min(LISTED)]
    }
}

impl ThreatList {
    /// An empty list, on the heap, as it is six kilobytes long.
    pub fn new() -> Box<ThreatList> {
        Box::new(ThreatList {
            tables: &LIST_TABLES,
            broken: Listed::EMPTY,
            made: Listed::EMPTY,
            inputs: [const { [Listed::EMPTY; 2] }; 2],
        })
    }

    /// Empties the list for the next move.
    pub fn clear(&mut self) {
        self.broken.count = 0;
        self.made.count = 0;
    }

    /// Numbers what the listed moves break and make for `side`, which sees
    /// the board with `mirror` (see [`mirror_of`]) before and after them:
    /// threats as [`threat_input`] numbers them, pawn pairs as
    /// [`pair_input`] does, after the threats. [`ThreatList::inputs`] then
    /// gives the numbers, without what is no input.
    ///
    /// `ahead` is called with each number as soon as it is known, and with
    /// [`NO_INPUT`] for what is none, so that a caller can have the inputs'
    /// weights fetched while the rest is numbered.
    #[inline(always)]
    pub fn number(&mut self, side: Color, mirror: usize, ahead: impl Fn(usize)) {
        let numbering = Numbering::new(self.tables, side, mirror);
        let [broken, made] = &mut self.inputs[side.index()];
        for (listed, inputs) in [(&self.broken, broken), (&self.made, made)] {
            let mut count = 0;
            for &entry in listed.as_slice() {
                let input = numbering.input(entry);
                // Always written, but the next one takes its place if it is
                // none: no branch that would be hard to foresee.
                inputs.entries[count & (LISTED - 1)] = input as u32;
                count += usize::from(input != NO_INPUT);
                ahead(input);
            }
            // What makes a list of odd length one of pairs.
            inputs.entries[count & (LISTED - 1)] = NO_INPUT as u32;
            inputs.count = count;
        }
    }

    /// The inputs broken and those made for `side`, as
    /// [`ThreatList::number`] last numbered them; for a caller that takes them
    /// `in_pairs`, a list of odd length ends with [`NO_INPUT`].
    #[inline(always)]
    pub fn inputs(&self, side: Color, in_pairs: bool) -> [&[u32]; 2] {
        self.inputs[side.index()].each_ref().map(|list| {
            let odd = in_pairs && !list.count.is_multiple_of(2);
            &list.entries[..(list.count + usize::from(odd)).min(LISTED)]
        })
    }
}

/// Adds to a list, its count held aside: in a register while a move is
/// listed.
struct Adder<'a> {
    entries: &'a mut [u32; LISTED],
    count: usize,
}

impl Adder<'_> {
    fn to(listed: &mut Listed) -> Adder<'_> {
        Adder {
            entries: &mut listed.entries,
            count: listed.count,
        }
    }

    /// Writes `entry`, and keeps it if it `counts`.
    #[inline(always)]
    fn push(&mut self, entry: u32, counts: bool) {
        self.entries[self.count & (LISTED - 1)] = entry;
        self.count += usize::from(counts);
    }

    /// Adds `entry(square)` for each square of `set`. The first `USUAL` are
    /// written whether there are that many or not: how many there are is
    /// hard to predict, and a wrong guess costs more than a few writes.
    #[inline(always)]
    fn add<const USUAL: usize>(&mut self, set: Bitboard, entry: impl Fn(u32) -> u32) {
        let mut left = set.0;
        let mut at = self.count;
        self.count += set.count() as usize;
        for _ in 0..USUAL {
            self.entries[at & (LISTED - 1)] = entry(left.trailing_zeros() & 63);
            at += 1;
            left &= left.wrapping_sub(1);
        }
        while left != 0 {
            self.entries[at & (LISTED - 1)] = entry(left.trailing_zeros());
            at += 1;
            left &= left - 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Move;
    use crate::rng::SplitMix64;
    use std::cell::Cell;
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

    /// How often each input of `side` comes up on its way from the listed
    /// moves' broken threats and pairs to their made ones, without those that
    /// cancel out.
    fn listed(list: &mut ThreatList, side: Color, mirror: usize) -> HashMap<usize, i32> {
        list.number(side, mirror, |_| {});
        let [broken, made] = list.inputs(side, false);
        for (inputs, pairs) in [broken, made].iter().zip(list.inputs(side, true)) {
            let rest = pairs.strip_prefix(*inputs).unwrap();
            assert_eq!(rest, &[NO_INPUT as u32][..inputs.len() % 2]);
        }
        let mut counts = HashMap::new();
        for (inputs, change) in [(made, 1), (broken, -1)] {
            for &input in inputs {
                assert!((input as usize) < NO_INPUT);
                *counts.entry(input as usize).or_insert(0) += change;
            }
        }
        counts.retain(|_, count| *count != 0);
        counts
    }

    /// Plays `mv` in `position` and on a board, whose listed changes must
    /// lead from the inputs before the move to those after it, for each side
    /// whose king keeps its view. Returns how many sides' did.
    fn follow(position: &mut Position, mv: Move, list: &mut ThreatList) -> usize {
        let before = Board::from_position(position);
        let from_fen = position.to_fen();
        position.play(mv);
        let after = Board::from_position(position);
        let (from, to) = (mv.from(), mv.to());
        let mover = before.at(from);
        let on = |file: u8| Square::from_coords(file, from.rank()).unwrap();
        let mut board = before.clone();
        list.clear();
        if mv.is_castling() {
            let rook = before.at(to);
            let [king_to, rook_to] = mv.castled();
            let arriving = [(mover, king_to), (rook, rook_to)];
            board.list_castling([(mover, from), (rook, to)], arriving, list);
        } else {
            let square = if mv.is_en_passant() {
                on(to.file())
            } else {
                to
            };
            let captured = before.squares[square.index()].map(|piece| (piece, square));
            board.list_move((mover, from), captured, (after.at(to), to), list);
        }
        assert_eq!(board.squares, after.squares, "{mv} in {from_fen}");
        assert_eq!(board.by_kind, after.by_kind, "{mv} in {from_fen}");
        assert_eq!(board.by_color, after.by_color, "{mv} in {from_fen}");
        let mut kept = 0;
        for side in Color::ALL {
            let mirror = after.mirror(side);
            if before.mirror(side) != mirror {
                continue;
            }
            let mut expected = counts(&after, side);
            for (input, count) in counts(&before, side) {
                *expected.entry(input).or_insert(0) -= count;
            }
            expected.retain(|_, count| *count != 0);
            assert_eq!(
                listed(list, side, mirror),
                expected,
                "{mv} in {from_fen}, {side:?}"
            );
            kept += 1;
        }
        kept
    }

    #[test]
    fn changes_follow_the_board() {
        // Positions with castling, captures, promotions and en passant, where
        // the captured pawn opens a rank and a diagonal and the capturing one
        // closes a rank, and one with a queen among eight queens and eight
        // knights: every legal move, then random games.
        let starts = [
            FENS[0],
            FENS[1],
            FENS[2],
            FENS[3],
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "4k3/1P6/8/2pP4/8/8/6p1/4K3 w - c6 0 1",
            "4k3/4n3/r5n1/R1pP2n1/8/B7/8/4K3 w - c6 0 1",
            "4k3/b7/8/8/r1pP2N1/R5N1/5N2/4K3 b - d3 0 1",
            "6rk/6pp/2n1n3/1NQQQN2/2QqQ3/1NQQQN2/2N1N3/7K w - - 0 1",
            // Chess960, where the king or the rook lands on the other's
            // square, or the king stays.
            "1r3kr1/1p1n1ppb/3q4/8/4Q3/8/1P1N1PPB/1R3KR1 w GBgb - 0 1",
            "rk4r1/pp1n1ppb/3q4/8/4Q3/8/PP1N1PPB/RK4R1 w GAga - 0 1",
            "1r4kr/1p3npp/8/8/8/8/1P3NPP/1R4KR w HBhb - 0 1",
        ];
        // Less under Miri and in debug builds, as the other tests here.
        let every = if cfg!(miri) { 12 } else { 1 };
        let mut list = ThreatList::new();
        let mut special = [0; 4];
        for start in starts {
            let position = Position::from_chess960_fen(start).unwrap();
            for &mv in position.legal_moves().iter().step_by(every) {
                follow(&mut position.clone(), mv, &mut list);
                special[0] += usize::from(mv.is_castling());
                special[1] += usize::from(mv.is_capture());
                special[2] += usize::from(mv.is_en_passant());
                special[3] += usize::from(mv.promotion().is_some());
            }
        }
        assert!(
            cfg!(miri) || special.iter().all(|&seen| seen > 1),
            "{special:?}"
        );
        let (games, plies) = if cfg!(miri) {
            (1, 3)
        } else if cfg!(debug_assertions) {
            (4, 100)
        } else {
            (12, 150)
        };
        let mut rng = SplitMix64::new(11);
        let (mut moves, mut changed) = (0, 0);
        for start in starts {
            for _ in 0..games {
                let mut position = Position::from_chess960_fen(start).unwrap();
                for _ in 0..plies {
                    let legal = position.legal_moves();
                    if legal.is_empty() {
                        break;
                    }
                    let mv = legal[rng.below(legal.len() as u64) as usize];
                    changed += 2 - follow(&mut position, mv, &mut list);
                    moves += 1;
                }
            }
        }
        if !cfg!(miri) {
            let least = starts.len() * games * plies / 4;
            assert!(
                moves > least && changed > games * 8,
                "{moves} moves, {changed} views changed"
            );
        }
    }

    #[test]
    fn one_pass_lists_what_each_side_has() {
        let mut rng = SplitMix64::new(12);
        let plies = if cfg!(miri) { 3 } else { 200 };
        let mut listed = 0;
        for start in FENS {
            let mut position = Position::from_fen(start).unwrap();
            for _ in 0..plies {
                let board = Board::from_position(&position);
                let mut both = [Vec::new(), Vec::new()];
                let mut add = |inputs: [usize; 2]| {
                    for (list, input) in both.iter_mut().zip(inputs) {
                        if input != NO_INPUT {
                            list.push(input);
                        }
                    }
                };
                board.threats_of_both(&mut add);
                board.pairs_of_both(&mut add);
                for (side, mut found) in Color::ALL.into_iter().zip(both) {
                    let mut expected = Vec::new();
                    board.threats(side, |input| expected.push(input));
                    board.pairs(side, |input| expected.push(THREATS + input));
                    found.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(found, expected, "{side:?} in {}", position.to_fen());
                    listed += found.len();
                }
                let legal = position.legal_moves();
                if legal.is_empty() {
                    break;
                }
                position.play(legal[rng.below(legal.len() as u64) as usize]);
            }
        }
        assert!(listed > 100, "only {listed} inputs");
    }

    #[test]
    fn lists_number_inputs_as_the_definitions_do() {
        // Every threat of one piece on another that an empty board allows and
        // every pawn pair, as each side sees it with either mirror.
        let mut list = ThreatList::new();
        let mut inputs = 0;
        // Miri takes too long over all of them.
        let step = if cfg!(miri) { 61 } else { 1 };
        for attacker in Piece::ALL {
            for victim in Piece::ALL {
                let pair = [attacker, victim].map(Piece::kind) == [PieceKind::Pawn; 2];
                for from in Square::all().step_by(step) {
                    let reached = if pair {
                        LIST_TABLES.near_files[from.index()]
                    } else {
                        reach(attacker, from, Bitboard::EMPTY)
                    };
                    for to in reached {
                        // Pawns stand on ranks 2 to 7 alone.
                        let stands = |square: Square| (1..=6).contains(&square.rank());
                        if attacker.kind() == PieceKind::Pawn && !stands(from)
                            || pair && !stands(to)
                        {
                            continue;
                        }
                        list.clear();
                        let entry = entry((attacker, from), (victim, to));
                        Adder::to(&mut list.made).push(entry, true);
                        list.made.count = 1;
                        for side in Color::ALL {
                            for mirror in [0, 7] {
                                let expected = if pair {
                                    let pair =
                                        pair_input(side, mirror, (attacker, from), (victim, to));
                                    THREATS + pair
                                } else {
                                    threat_input(side, mirror, attacker, from, victim, to)
                                        .unwrap_or(NO_INPUT)
                                };
                                let ahead = Cell::new(None);
                                list.number(side, mirror, |input| ahead.set(Some(input)));
                                let is_input = expected != NO_INPUT;
                                let kept = [expected as u32];
                                assert_eq!(
                                    (ahead.get(), list.inputs(side, false)),
                                    (Some(expected), [&[][..], &kept[..usize::from(is_input)]]),
                                    "{attacker:?} {from} {victim:?} {to}"
                                );
                                inputs += usize::from(is_input);
                            }
                        }
                    }
                }
            }
        }
        if !cfg!(miri) {
            // For each side and mirror: every threat, but of those between
            // two pieces of one kind, with four pairs of owners, only half;
            // and every pawn pair twice, from either pawn: 22 pairs of files,
            // each with 6 × 6 of ranks, less the 48 of a square with itself.
            let alike = 4 * (336 + 560 + 896 + 1_456) / 2;
            let pairs = 4 * (22 * 36 - 48);
            assert_eq!(inputs, 4 * (THREATS - alike + pairs));
        }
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
