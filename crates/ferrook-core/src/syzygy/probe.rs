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

//! Probing positions: a port of `fill_squares`, `probe_table`, `probe_ab`,
//! `probe_wdl`, `probe_dtz`, `root_probe_dtz` and `root_probe_wdl` in
//! Fathom's `tbprobe.c`, on this crate's positions and legal moves.
//!
//! A table stores a position's value as if no en passant capture were
//! possible, and does not always store the best value of positions where a
//! capture is the best move. So a WDL probe first tries every capture,
//! probing the smaller tables after it, and takes the table's value only if
//! no capture does better; an en passant capture also decides the value
//! when the position would be stalemate without it. A DTZ probe starts from
//! the WDL value: if a capture or pawn move keeps it, the distance is 1 (or
//! 101 for a cursed win); otherwise it is the table's. A DTZ table holds
//! only one side to move, so for the other side the probe searches one
//! ply.

use super::encode::{encode, leading_pawn};
use super::table::{Kind, Table};
use super::{Entry, MAX_PIECES, RootMove, Tablebases, position_key};
use crate::moves::Move;
use crate::piece::{Color, PieceKind};
use crate::position::Position;

/// The distance to zeroing of a position whose best move is a capture or
/// pawn move, by its WDL value from −2 to 2 (Fathom's `WdlToDtz`).
const WDL_TO_DTZ: [i32; 5] = [-1, -101, 0, 101, 1];

/// The root score of a tablebase win (Fathom's `TB_VALUE_MATE −
/// TB_MAX_MATE_PLY − 1`, with `tbconfig.h`'s values).
pub(crate) const WIN_SCORE: i32 = 32_000 - 255 - 1;

/// The value of a pawn in root scores (`TB_VALUE_PAWN`).
const PAWN_SCORE: i32 = 100;

/// What a table holds for a position.
enum Stored {
    /// The value.
    Value(i32),
    /// Nothing: the DTZ table holds the other side to move.
    OtherSide,
}

/// The position after `mv`.
fn after(position: &Position, mv: Move) -> Position {
    let mut next = position.clone();
    next.play(mv);
    next
}

/// Whether `mv` resets the fifty-move counter: a capture or a pawn move.
fn is_zeroing(position: &Position, mv: Move) -> bool {
    mv.is_capture()
        || position.piece_at(mv.from()).map(|piece| piece.kind()) == Some(PieceKind::Pawn)
}

/// Whether the side to move is checkmated.
fn is_mate(position: &Position) -> bool {
    position.in_check() && position.legal_moves().is_empty()
}

/// Puts in `p`, from `i` on, the squares of the pieces of `pieces[i]`'s
/// colour and kind (colours swapped if `flip`), each `^ mirror`, and
/// returns the index after them. Fathom's `fill_squares`. `None` if the
/// position has none of these pieces or too many, which can only happen
/// if the table's header does not match its name.
fn fill_squares(
    position: &Position,
    pieces: &[u8; MAX_PIECES],
    flip: bool,
    mirror: u8,
    p: &mut [u8; MAX_PIECES],
    num: usize,
    mut i: usize,
) -> Option<usize> {
    let code = pieces[i];
    let white = (code & 8 == 0) != flip;
    let color = if white { Color::White } else { Color::Black };
    let kind = PieceKind::ALL[usize::from(code & 7) - 1];
    let start = i;
    for square in position.pieces(color, kind) {
        if i >= num {
            return None;
        }
        p[i] = square.index() as u8 ^ mirror;
        i += 1;
    }
    (i > start).then_some(i)
}

impl Tablebases {
    /// Probes the table of `kind` for `position`; `wdl` is the position's
    /// WDL value, which a DTZ probe needs. Fathom's `probe_table`.
    fn probe_table(&self, position: &Position, wdl: i32, kind: Kind) -> Option<Stored> {
        let key = position_key(position);
        if kind == Kind::Wdl && key == 0 {
            // King against king.
            return Some(Stored::Value(0));
        }
        let entry: &Entry = self.entry(key)?;
        let table: &Table = entry.table(kind, self.read_whole)?;

        // `flip` swaps the colours to match the table's, and `bside` says
        // whether the side to move is the side named second.
        let white_to_move = position.side_to_move() == Color::White;
        let (flip, bside) = if entry.symmetric {
            (!white_to_move, false)
        } else {
            let flip = key != entry.key;
            (flip, white_to_move == flip)
        };
        let side = match kind {
            Kind::Wdl => usize::from(bside),
            Kind::Dtz => 0,
        };
        let stores_other_side =
            |file: usize| (table.dtz_flags(file) & 1 != 0) != bside && !entry.symmetric;

        let layout = &entry.layout;
        let num = layout.num;
        let mut p = [0u8; MAX_PIECES];
        let (part, file) = if !layout.has_pawns() {
            if kind == Kind::Dtz && stores_other_side(0) {
                return Some(Stored::OtherSide);
            }
            let part = table.part(0, side)?;
            let mut i = 0;
            while i < num {
                i = fill_squares(position, &part.enc.pieces, flip, 0, &mut p, num, i)?;
            }
            (part, 0)
        } else {
            // The leading pawns come first in every subtable; where they
            // stand picks the subtable. With colours swapped, the board is
            // mirrored too, so that pawns keep moving up.
            let mirror = if flip { 0x38 } else { 0 };
            let first = table.part(0, 0)?;
            let mut i = fill_squares(position, &first.enc.pieces, flip, mirror, &mut p, num, 0)?;
            let file = leading_pawn(&mut p, layout);
            if kind == Kind::Dtz && stores_other_side(file) {
                return Some(Stored::OtherSide);
            }
            let part = table.part(file, side)?;
            while i < num {
                i = fill_squares(position, &part.enc.pieces, flip, mirror, &mut p, num, i)?;
            }
            (part, file)
        };

        let idx = encode(&mut p, &part.enc, layout)?;
        let value = match kind {
            Kind::Wdl => table.wdl_value(part, idx)?,
            Kind::Dtz => table.dtz_value(part, file, idx, wdl)?,
        };
        Some(Stored::Value(value))
    }

    /// The WDL table's value, which must be a value.
    fn probe_wdl_table(&self, position: &Position) -> Option<i32> {
        match self.probe_table(position, 0, Kind::Wdl)? {
            Stored::Value(value) => Some(value),
            Stored::OtherSide => None,
        }
    }

    /// The WDL value of `position`, which has no en passant square,
    /// within the window `alpha`, `beta`, resolving captures first.
    /// Fathom's `probe_ab`.
    fn probe_ab(&self, position: &Position, mut alpha: i32, beta: i32) -> Option<i32> {
        debug_assert!(position.en_passant().is_none());
        for &mv in position.legal_moves().iter() {
            if !mv.is_capture() {
                continue;
            }
            let v = -self.probe_ab(&after(position, mv), -beta, -alpha)?;
            if v > alpha {
                if v >= beta {
                    return Some(v);
                }
                alpha = v;
            }
        }
        let v = self.probe_wdl_table(position)?;
        Some(alpha.max(v))
    }

    /// The WDL value of `position`, from −2 to 2, and whether a capture
    /// gives it: a winning capture, a capture that keeps a cursed win, or an
    /// en passant capture that does better than the position without en
    /// passant rights. Fathom's `probe_wdl`; the flag is its
    /// `*success == 2`, after which the distance to zeroing needs no DTZ
    /// table.
    pub(super) fn probe_wdl_value(&self, position: &Position) -> Option<(i32, bool)> {
        let moves = position.legal_moves();
        // The best capture that is not en passant, and the best en passant
        // capture if it is better still.
        let mut best_cap = -3;
        let mut best_ep = -3;
        for &mv in moves.iter() {
            if !mv.is_capture() {
                continue;
            }
            let v = -self.probe_ab(&after(position, mv), -2, -best_cap)?;
            if v > best_cap {
                if v == 2 {
                    return Some((2, true));
                }
                if !mv.is_en_passant() {
                    best_cap = v;
                } else if v > best_ep {
                    best_ep = v;
                }
            }
        }

        let v = self.probe_wdl_table(position)?;
        // max(v, best_cap) is the value of the position without en passant
        // rights. Unless that position is stalemate, the value is
        // max(v, best_cap, best_ep).
        if best_ep > best_cap {
            if best_ep > v {
                return Some((best_ep, true));
            }
            best_cap = best_ep;
        }
        if best_cap >= v {
            return Some((best_cap, best_cap > 0));
        }
        // Without en passant rights the position could be stalemate, which
        // the table scores as a draw; then the en passant capture decides.
        if best_ep > -3
            && v == 0
            && moves.iter().all(|mv| mv.is_en_passant())
            && !position.in_check()
        {
            return Some((best_ep, true));
        }
        Some((v, false))
    }

    /// The distance to zeroing of `position` (see
    /// [`Tablebases::probe_dtz`]). Fathom's `probe_dtz`.
    pub(super) fn probe_dtz_value(&self, position: &Position) -> Option<i32> {
        let (wdl, zeroing_best) = self.probe_wdl_value(position)?;
        if wdl == 0 {
            return Some(0);
        }
        let wdl_index = (wdl + 2) as usize;
        if zeroing_best {
            return Some(WDL_TO_DTZ[wdl_index]);
        }

        // A win may come from a pawn move.
        let moves = position.legal_moves();
        if wdl > 0 {
            for &mv in moves.iter() {
                if mv.is_capture() || !is_zeroing(position, mv) {
                    continue;
                }
                let (v, _) = self.probe_wdl_value(&after(position, mv))?;
                if -v == wdl {
                    return Some(WDL_TO_DTZ[wdl_index]);
                }
            }
        }

        // The best move is not an en passant capture, so `wdl` is also the
        // value of the position without en passant rights, which the DTZ
        // table stores.
        match self.probe_table(position, wdl, Kind::Dtz)? {
            Stored::Value(dtz) => {
                let dtz = if wdl > 0 { dtz } else { -dtz };
                Some(WDL_TO_DTZ[wdl_index] + dtz)
            }
            Stored::OtherSide => {
                // Search one ply. Captures and pawn moves were dealt with
                // above if winning; if losing, the first value of `best`
                // stands for them, and for mate.
                let mut best = if wdl > 0 {
                    i32::MAX
                } else {
                    WDL_TO_DTZ[wdl_index]
                };
                for &mv in moves.iter() {
                    if is_zeroing(position, mv) {
                        continue;
                    }
                    let next = after(position, mv);
                    let v = -self.probe_dtz_value(&next)?;
                    if v == 1 && is_mate(&next) {
                        best = 1;
                    } else if wdl > 0 {
                        if v > 0 && v + 1 < best {
                            best = v + 1;
                        }
                    } else if v - 1 < best {
                        best = v - 1;
                    }
                }
                Some(best)
            }
        }
    }

    /// Fathom's `root_probe_dtz`; see [`Tablebases::root_probe_dtz`].
    pub(super) fn rank_by_dtz(
        &self,
        position: &Position,
        has_repeated: bool,
        use_rule50: bool,
    ) -> Option<Vec<RootMove>> {
        let cnt50 = i32::from(position.halfmove_clock());
        // The border between a draw and a win lies at rank 1 or 900,
        // depending on whether the fifty-move rule is used.
        let bound = if use_rule50 { 900 } else { 1 };
        let mut ranked = Vec::new();
        for &mv in position.legal_moves().iter() {
            let next = after(position, mv);
            // The distance to zeroing from the root.
            let mut v = if is_zeroing(position, mv) {
                let (wdl, _) = self.probe_wdl_value(&next)?;
                WDL_TO_DTZ[(2 - wdl) as usize]
            } else {
                let v = -self.probe_dtz_value(&next)?;
                v + v.signum()
            };
            // A mating move gets 1.
            if v == 2 && is_mate(&next) {
                v = 1;
            }

            // Better moves rank higher; wins that are safe from the
            // fifty-move rule rank equally, and so do losses unless a draw
            // by the rule is in sight. A rank of 900 means v + cnt50 = 100,
            // which may not be enough to win since v may be one ply short.
            let rank = if v > 0 {
                if v + cnt50 <= 99 && !has_repeated {
                    1000
                } else {
                    1000 - (v + cnt50)
                }
            } else if v < 0 {
                if -v * 2 + cnt50 < 100 {
                    -1000
                } else {
                    -1000 + (-v + cnt50)
                }
            } else {
                0
            };
            // At least 1 centipawn for a cursed win, growing to 49 as the
            // win comes closer to counting.
            let score = if rank >= bound {
                WIN_SCORE
            } else if rank > 0 {
                (rank - 800).max(3) * PAWN_SCORE / 200
            } else if rank == 0 {
                0
            } else if rank > -bound {
                (rank + 800).min(-3) * PAWN_SCORE / 200
            } else {
                -WIN_SCORE
            };
            ranked.push(RootMove { mv, rank, score });
        }
        Some(ranked)
    }

    /// Fathom's `root_probe_wdl`; see [`Tablebases::root_probe_wdl`].
    pub(super) fn rank_by_wdl(
        &self,
        position: &Position,
        use_rule50: bool,
    ) -> Option<Vec<RootMove>> {
        const WDL_TO_RANK: [i32; 5] = [-1000, -899, 0, 899, 1000];
        const WDL_TO_SCORE: [i32; 5] = [-WIN_SCORE, -2, 0, 2, WIN_SCORE];
        let mut ranked = Vec::new();
        for &mv in position.legal_moves().iter() {
            let (wdl, _) = self.probe_wdl_value(&after(position, mv))?;
            let mut v = -wdl;
            if !use_rule50 {
                v = 2 * v.signum();
            }
            let index = (v + 2) as usize;
            ranked.push(RootMove {
                mv,
                rank: WDL_TO_RANK[index],
                score: WDL_TO_SCORE[index],
            });
        }
        Some(ranked)
    }
}
