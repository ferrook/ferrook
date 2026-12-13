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

//! Index encoding: from the squares of a position's pieces to the place of
//! the position in a table. A port of `init_indices`, `leading_pawn`,
//! `encode`, `subfactor` and `init_enc_info` in Fathom's `tbprobe.c`, with
//! their tables, limited to the two encodings that WDL and DTZ tables use
//! (Fathom's `PIECE_ENC` and `FILE_ENC`; `RANK_ENC` serves only DTM tables).
//!
//! A table holds one value for every placement of its pieces, counted after
//! the board's symmetries have been used to shrink the count:
//! - Without pawns all eight symmetries of the square apply. The encoding
//!   mirrors the board until the first piece stands in the triangle a1–d1–d4
//!   and, while pieces stand on the a1–h8 diagonal, until the first piece
//!   off it stands below it. The first three pieces, which are unique in
//!   their colour and kind, get one combined number (31,332 placements).
//!   When no piece but the kings is unique, the two kings lead instead
//!   (462 placements, adjacent kings left out).
//! - With pawns only the mirror between the d- and e-files applies. One
//!   colour's pawns lead; the leading pawn, the one the `FLAP` table puts
//!   first, picks one of four tables by its file (a or h, b or g, c or f,
//!   d or e), and the leading colour's pawns are numbered together.
//! - Every further group of like pieces (same colour and kind) is numbered
//!   as a combination of the squares the earlier pieces leave free; the
//!   other colour's pawns choose among the 48 squares of ranks 2 to 7.
//!
//! The groups' numbers combine as digits of a mixed-radix number whose
//! digit order (each group's `factor`) the table's header gives.

use super::MAX_PIECES;

/// What the encoding needs to know about a table's material, found from its
/// name (Fathom's `BaseEntry` fields `num`, `kk_enc` and `pawns`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Layout {
    /// The number of pieces, kings included.
    pub num: usize,
    /// In a table with pawns: the number of pawns of the leading colour,
    /// then of the other colour. The leading colour is the one with fewer
    /// pawns, unless it has none; on a tie, the side named first. Zero for a
    /// table without pawns.
    pub pawns: [usize; 2],
    /// In a table without pawns: whether every piece but the two kings has
    /// a twin of the same colour and kind, so that the kings lead.
    pub kk_enc: bool,
}

impl Layout {
    /// Whether the table has pawns.
    pub const fn has_pawns(&self) -> bool {
        self.pawns[0] > 0
    }
}

/// How the pieces of one table are ordered and weighted in its index, read
/// from the table's header: Fathom's `EncInfo` without its `precomp` field.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct EncInfo {
    /// The pieces in encoding order, as Fathom codes them: 1 to 6 for
    /// White's pawn, knight, bishop, rook, queen and king, 9 to 14 for
    /// Black's. Pieces of the same colour and kind are adjacent.
    pub pieces: [u8; MAX_PIECES],
    /// At the first piece of each group encoded together, the group's size;
    /// 0 for the other pieces.
    pub norm: [usize; MAX_PIECES],
    /// At the first piece of each group, the group's weight in the index.
    pub factor: [u64; MAX_PIECES],
}

impl EncInfo {
    /// Reads one table's encoding from its header bytes: the order byte
    /// (two when both colours have pawns), then one byte per piece. A WDL
    /// table usually stores both sides to move, with one encoding each: the
    /// low nibbles (`shift` 0) describe the table with the side named first
    /// to move, the high nibbles (`shift` 4) the other. `file` is the file
    /// group, 0 to 3, of a table with pawns.
    ///
    /// Returns the encoding and the number of positions the table holds, or
    /// `None` if the header does not fit the layout.
    pub fn new(layout: &Layout, header: &[u8], shift: u32, file: usize) -> Option<(EncInfo, u64)> {
        let num = layout.num;
        let more_pawns = layout.has_pawns() && layout.pawns[1] > 0;
        let skip = 1 + usize::from(more_pawns);
        let bytes = header.get(..skip + num)?;
        if !(3..=MAX_PIECES).contains(&num) || file >= 4 {
            return None;
        }
        let mut enc = EncInfo {
            pieces: [0; MAX_PIECES],
            norm: [0; MAX_PIECES],
            factor: [0; MAX_PIECES],
        };
        for (piece, &byte) in enc.pieces.iter_mut().zip(&bytes[skip..]) {
            *piece = (byte >> shift) & 0x0f;
            if !(1..=6).contains(&(*piece & 7)) {
                return None;
            }
        }
        let order = usize::from((bytes[0] >> shift) & 0x0f);
        let order2 = if more_pawns {
            usize::from((bytes[1] >> shift) & 0x0f)
        } else {
            0x0f
        };

        let mut k = if layout.has_pawns() {
            layout.pawns[0]
        } else if layout.kk_enc {
            2
        } else {
            3
        };
        enc.norm[0] = k;
        if more_pawns {
            enc.norm[k] = layout.pawns[1];
            k += layout.pawns[1];
        }
        if k > num {
            return None;
        }
        let mut i = k;
        while i < num {
            let mut j = i;
            while j < num && enc.pieces[j] == enc.pieces[i] {
                j += 1;
            }
            enc.norm[i] = j - i;
            i = j;
        }

        // Each step gives the next digit its weight: the leading group at
        // step `order`, the other colour's pawns at step `order2`, and the
        // remaining groups in turn at the other steps.
        let mut free = 64 - k;
        let mut f: u64 = 1;
        let mut leading_done = false;
        let mut other_done = !more_pawns;
        let mut i = 0;
        while k < num || i == order || i == order2 {
            if i == order {
                enc.factor[0] = f;
                f *= if layout.has_pawns() {
                    PAWN_FACTOR_FILE[enc.norm[0] - 1][file]
                } else if layout.kk_enc {
                    462
                } else {
                    31332
                };
                leading_done = true;
            } else if i == order2 {
                let lead = enc.norm[0];
                enc.factor[lead] = f;
                f *= subfactor(enc.norm[lead], 48 - lead);
                other_done = true;
            } else {
                enc.factor[k] = f;
                f *= subfactor(enc.norm[k], free);
                free -= enc.norm[k];
                k += enc.norm[k];
            }
            i += 1;
        }
        (leading_done && other_done).then_some((enc, f))
    }
}

/// The number of ways to place `k` like pieces on `n` squares: Fathom's
/// `subfactor`, the binomial coefficient `n` choose `k`.
fn subfactor(k: usize, n: usize) -> u64 {
    let (k, n) = (k as u64, n as u64);
    let mut f = n;
    let mut l = 1;
    for i in 1..k {
        f *= n - i;
        l *= i + 1;
    }
    f / l
}

/// Puts the leading pawn, the one that comes first in `FLAP`'s order, in
/// `p[0]`, and returns its file group: 0 for the a- and h-files up to 3 for
/// the d- and e-files. Fathom's `leading_pawn` for `FILE_ENC`.
pub(super) fn leading_pawn(p: &mut [u8; MAX_PIECES], layout: &Layout) -> usize {
    for i in 1..layout.pawns[0] {
        if FLAP[usize::from(p[0])] > FLAP[usize::from(p[i])] {
            p.swap(0, i);
        }
    }
    usize::from(FILE_TO_FILE[usize::from(p[0] & 7)])
}

/// The index of the position whose pieces stand on `p`, in the order of
/// `enc.pieces` (for a table with pawns, after [`leading_pawn`]). Mirrors
/// and reorders `p` on the way. Fathom's `encode` for `PIECE_ENC` and
/// `FILE_ENC`.
///
/// Returns `None` only for adjacent kings leading a table, which no legal
/// position has.
pub(super) fn encode(p: &mut [u8; MAX_PIECES], enc: &EncInfo, layout: &Layout) -> Option<u64> {
    let n = layout.num;
    if p[0] & 0x04 != 0 {
        for square in &mut p[..n] {
            *square ^= 0x07;
        }
    }

    let mut k;
    let mut idx: u64;
    if !layout.has_pawns() {
        if p[0] & 0x20 != 0 {
            for square in &mut p[..n] {
                *square ^= 0x38;
            }
        }
        // The first piece off the a1–h8 diagonal must end up below it, if
        // it is one of the pieces encoded together.
        let lead = if layout.kk_enc { 2 } else { 3 };
        for i in 0..n {
            let side = OFF_DIAG[usize::from(p[i])];
            if side != 0 {
                if side > 0 && i < lead {
                    for square in &mut p[..n] {
                        *square = FLIP_DIAG[usize::from(*square)];
                    }
                }
                break;
            }
        }

        if layout.kk_enc {
            let v = KK_IDX[usize::from(TRIANGLE[usize::from(p[0])])][usize::from(p[1])];
            idx = u64::try_from(v).ok()?;
            k = 2;
        } else {
            // Each piece after the first skips the squares of the pieces
            // before it: `s1` and `s2` count those below it.
            let [p0, p1, p2] = [p[0], p[1], p[2]].map(usize::from);
            let s1 = u64::from(p1 > p0);
            let s2 = u64::from(p2 > p0) + u64::from(p2 > p1);
            let square = |s: usize| s as u64;
            let tri = |s: usize| u64::from(TRIANGLE[s]);
            let diag = |s: usize| u64::from(DIAG[s]);
            let lower = |s: usize| u64::from(LOWER[s]);
            idx = if OFF_DIAG[p0] != 0 {
                tri(p0) * 63 * 62 + (square(p1) - s1) * 62 + (square(p2) - s2)
            } else if OFF_DIAG[p1] != 0 {
                6 * 63 * 62 + diag(p0) * 28 * 62 + lower(p1) * 62 + square(p2) - s2
            } else if OFF_DIAG[p2] != 0 {
                6 * 63 * 62 + 4 * 28 * 62 + diag(p0) * 7 * 28 + (diag(p1) - s1) * 28 + lower(p2)
            } else {
                6 * 63 * 62
                    + 4 * 28 * 62
                    + 4 * 7 * 28
                    + diag(p0) * 7 * 6
                    + (diag(p1) - s1) * 6
                    + (diag(p2) - s2)
            };
            k = 3;
        }
        idx *= enc.factor[0];
    } else {
        // The leading colour's other pawns, in decreasing `PAWN_TWIST`
        // order.
        let lead = layout.pawns[0];
        for i in 1..lead {
            for j in i + 1..lead {
                if PAWN_TWIST[usize::from(p[i])] < PAWN_TWIST[usize::from(p[j])] {
                    p.swap(i, j);
                }
            }
        }
        k = lead;
        idx = PAWN_IDX[k - 1][usize::from(FLAP[usize::from(p[0])])];
        for i in 1..k {
            idx += BINOMIAL[k - i][usize::from(PAWN_TWIST[usize::from(p[i])])];
        }
        idx *= enc.factor[0];

        // The other colour's pawns, on the 48 squares of ranks 2 to 7 less
        // those of the leading pawns.
        if layout.pawns[1] > 0 {
            let t = k + layout.pawns[1];
            p[k..t].sort_unstable();
            let mut s = 0;
            for i in k..t {
                let square = usize::from(p[i]);
                let skips = p[..k].iter().filter(|&&q| usize::from(q) < square).count();
                s += BINOMIAL[i - k + 1][square - skips - 8];
            }
            idx += s * enc.factor[k];
            k = t;
        }
    }

    while k < n {
        let t = k + enc.norm[k];
        p[k..t].sort_unstable();
        let mut s = 0;
        for i in k..t {
            let square = usize::from(p[i]);
            let skips = p[..k].iter().filter(|&&q| usize::from(q) < square).count();
            s += BINOMIAL[i - k + 1][square - skips];
        }
        idx += s * enc.factor[k];
        k = t;
    }
    Some(idx)
}

/// `BINOMIAL[k][n]` is `n` choose `k`, 0 when `n < k`.
static BINOMIAL: [[u64; 64]; 7] = binomials();

/// `PAWN_IDX[k][j]`: how many placements of `k + 1` leading pawns come
/// before those whose leading pawn has `FLAP` value `j`, within its file
/// group.
static PAWN_IDX: [[u64; 24]; 6] = pawn_index_tables().0;

/// `PAWN_FACTOR_FILE[k][f]`: the number of placements of `k + 1` leading
/// pawns with the leading pawn in file group `f`.
static PAWN_FACTOR_FILE: [[u64; 4]; 6] = pawn_index_tables().1;

const fn binomials() -> [[u64; 64]; 7] {
    let mut table = [[0; 64]; 7];
    let mut k = 0;
    while k < 7 {
        let mut n = k;
        while n < 64 {
            let mut f: u64 = 1;
            let mut l: u64 = 1;
            let mut i = 0;
            while i < k {
                f *= (n - i) as u64;
                l *= (i + 1) as u64;
                i += 1;
            }
            table[k][n] = f / l;
            n += 1;
        }
        k += 1;
    }
    table
}

/// Fathom's `init_indices` for the file encoding.
const fn pawn_index_tables() -> ([[u64; 24]; 6], [[u64; 4]; 6]) {
    let binomial = binomials();
    let mut idx = [[0; 24]; 6];
    let mut factor = [[0; 4]; 6];
    let mut i = 0;
    while i < 6 {
        let mut s = 0;
        let mut j = 0;
        while j < 24 {
            idx[i][j] = s;
            s += binomial[i][PAWN_TWIST[(1 + j % 6) * 8 + j / 6] as usize];
            if (j + 1) % 6 == 0 {
                factor[i][j / 6] = s;
                s = 0;
            }
            j += 1;
        }
        i += 1;
    }
    (idx, factor)
}

/// Which side of the a1–h8 diagonal each square is on: 1 above, −1 below,
/// 0 on it.
#[rustfmt::skip]
static OFF_DIAG: [i8; 64] = [
    0, -1, -1, -1, -1, -1, -1, -1,
    1,  0, -1, -1, -1, -1, -1, -1,
    1,  1,  0, -1, -1, -1, -1, -1,
    1,  1,  1,  0, -1, -1, -1, -1,
    1,  1,  1,  1,  0, -1, -1, -1,
    1,  1,  1,  1,  1,  0, -1, -1,
    1,  1,  1,  1,  1,  1,  0, -1,
    1,  1,  1,  1,  1,  1,  1,  0,
];

/// The number of each square of the triangle a1–d1–d4 and its mirror
/// images: 0 to 5 off the diagonal, 6 to 9 on it.
#[rustfmt::skip]
static TRIANGLE: [u8; 64] = [
    6, 0, 1, 2, 2, 1, 0, 6,
    0, 7, 3, 4, 4, 3, 7, 0,
    1, 3, 8, 5, 5, 8, 3, 1,
    2, 4, 5, 9, 9, 5, 4, 2,
    2, 4, 5, 9, 9, 5, 4, 2,
    1, 3, 8, 5, 5, 8, 3, 1,
    0, 7, 3, 4, 4, 3, 7, 0,
    6, 0, 1, 2, 2, 1, 0, 6,
];

/// Each square mirrored in the a1–h8 diagonal.
#[rustfmt::skip]
static FLIP_DIAG: [u8; 64] = [
     0,  8, 16, 24, 32, 40, 48, 56,
     1,  9, 17, 25, 33, 41, 49, 57,
     2, 10, 18, 26, 34, 42, 50, 58,
     3, 11, 19, 27, 35, 43, 51, 59,
     4, 12, 20, 28, 36, 44, 52, 60,
     5, 13, 21, 29, 37, 45, 53, 61,
     6, 14, 22, 30, 38, 46, 54, 62,
     7, 15, 23, 31, 39, 47, 55, 63,
];

/// The number of each square below the a1–h8 diagonal (0 to 27), and of
/// its mirror image above it; the diagonal's squares get 28 to 35.
#[rustfmt::skip]
static LOWER: [u8; 64] = [
    28,  0,  1,  2,  3,  4,  5,  6,
     0, 29,  7,  8,  9, 10, 11, 12,
     1,  7, 30, 13, 14, 15, 16, 17,
     2,  8, 13, 31, 18, 19, 20, 21,
     3,  9, 14, 18, 32, 22, 23, 24,
     4, 10, 15, 19, 22, 33, 25, 26,
     5, 11, 16, 20, 23, 25, 34, 27,
     6, 12, 17, 21, 24, 26, 27, 35,
];

/// The number of each square on the two long diagonals: 0 to 7 from a1 to
/// h8, 8 to 15 from h1 to a8.
#[rustfmt::skip]
static DIAG: [u8; 64] = [
     0,  0,  0,  0,  0,  0,  0,  8,
     0,  1,  0,  0,  0,  0,  9,  0,
     0,  0,  2,  0,  0, 10,  0,  0,
     0,  0,  0,  3, 11,  0,  0,  0,
     0,  0,  0, 12,  4,  0,  0,  0,
     0,  0, 13,  0,  0,  5,  0,  0,
     0, 14,  0,  0,  0,  0,  6,  0,
    15,  0,  0,  0,  0,  0,  0,  7,
];

/// The order in which pawns compete to lead (Fathom's `Flap[0]`): the
/// lowest value leads, file group by file group from the a-file in, and
/// rank by rank within a file group.
#[rustfmt::skip]
static FLAP: [u8; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
     0,  6, 12, 18, 18, 12,  6,  0,
     1,  7, 13, 19, 19, 13,  7,  1,
     2,  8, 14, 20, 20, 14,  8,  2,
     3,  9, 15, 21, 21, 15,  9,  3,
     4, 10, 16, 22, 22, 16, 10,  4,
     5, 11, 17, 23, 23, 17, 11,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
];

/// The order in which the leading colour's other pawns are numbered
/// (Fathom's `PawnTwist[0]`).
#[rustfmt::skip]
const PAWN_TWIST: [u8; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
    47, 35, 23, 11, 10, 22, 34, 46,
    45, 33, 21,  9,  8, 20, 32, 44,
    43, 31, 19,  7,  6, 18, 30, 42,
    41, 29, 17,  5,  4, 16, 28, 40,
    39, 27, 15,  3,  2, 14, 26, 38,
    37, 25, 13,  1,  0, 12, 24, 36,
     0,  0,  0,  0,  0,  0,  0,  0,
];

/// The file group of each file: 0 for a and h up to 3 for d and e.
static FILE_TO_FILE: [u8; 8] = [0, 1, 2, 3, 3, 2, 1, 0];

/// The number of the two kings' placement, by the first king's `TRIANGLE`
/// number and the second king's square; −1 where the kings would touch or
/// share a square, or where the placement mirrors one already counted.
#[rustfmt::skip]
static KK_IDX: [[i16; 64]; 10] = [
    [ -1, -1, -1,  0,  1,  2,  3,  4,
      -1, -1, -1,  5,  6,  7,  8,  9,
      10, 11, 12, 13, 14, 15, 16, 17,
      18, 19, 20, 21, 22, 23, 24, 25,
      26, 27, 28, 29, 30, 31, 32, 33,
      34, 35, 36, 37, 38, 39, 40, 41,
      42, 43, 44, 45, 46, 47, 48, 49,
      50, 51, 52, 53, 54, 55, 56, 57 ],
    [ 58, -1, -1, -1, 59, 60, 61, 62,
      63, -1, -1, -1, 64, 65, 66, 67,
      68, 69, 70, 71, 72, 73, 74, 75,
      76, 77, 78, 79, 80, 81, 82, 83,
      84, 85, 86, 87, 88, 89, 90, 91,
      92, 93, 94, 95, 96, 97, 98, 99,
     100,101,102,103,104,105,106,107,
     108,109,110,111,112,113,114,115 ],
    [116,117, -1, -1, -1,118,119,120,
     121,122, -1, -1, -1,123,124,125,
     126,127,128,129,130,131,132,133,
     134,135,136,137,138,139,140,141,
     142,143,144,145,146,147,148,149,
     150,151,152,153,154,155,156,157,
     158,159,160,161,162,163,164,165,
     166,167,168,169,170,171,172,173 ],
    [174, -1, -1, -1,175,176,177,178,
     179, -1, -1, -1,180,181,182,183,
     184, -1, -1, -1,185,186,187,188,
     189,190,191,192,193,194,195,196,
     197,198,199,200,201,202,203,204,
     205,206,207,208,209,210,211,212,
     213,214,215,216,217,218,219,220,
     221,222,223,224,225,226,227,228 ],
    [229,230, -1, -1, -1,231,232,233,
     234,235, -1, -1, -1,236,237,238,
     239,240, -1, -1, -1,241,242,243,
     244,245,246,247,248,249,250,251,
     252,253,254,255,256,257,258,259,
     260,261,262,263,264,265,266,267,
     268,269,270,271,272,273,274,275,
     276,277,278,279,280,281,282,283 ],
    [284,285,286,287,288,289,290,291,
     292,293, -1, -1, -1,294,295,296,
     297,298, -1, -1, -1,299,300,301,
     302,303, -1, -1, -1,304,305,306,
     307,308,309,310,311,312,313,314,
     315,316,317,318,319,320,321,322,
     323,324,325,326,327,328,329,330,
     331,332,333,334,335,336,337,338 ],
    [ -1, -1,339,340,341,342,343,344,
      -1, -1,345,346,347,348,349,350,
      -1, -1,441,351,352,353,354,355,
      -1, -1, -1,442,356,357,358,359,
      -1, -1, -1, -1,443,360,361,362,
      -1, -1, -1, -1, -1,444,363,364,
      -1, -1, -1, -1, -1, -1,445,365,
      -1, -1, -1, -1, -1, -1, -1,446 ],
    [ -1, -1, -1,366,367,368,369,370,
      -1, -1, -1,371,372,373,374,375,
      -1, -1, -1,376,377,378,379,380,
      -1, -1, -1,447,381,382,383,384,
      -1, -1, -1, -1,448,385,386,387,
      -1, -1, -1, -1, -1,449,388,389,
      -1, -1, -1, -1, -1, -1,450,390,
      -1, -1, -1, -1, -1, -1, -1,451 ],
    [452,391,392,393,394,395,396,397,
      -1, -1, -1, -1,398,399,400,401,
      -1, -1, -1, -1,402,403,404,405,
      -1, -1, -1, -1,406,407,408,409,
      -1, -1, -1, -1,453,410,411,412,
      -1, -1, -1, -1, -1,454,413,414,
      -1, -1, -1, -1, -1, -1,455,415,
      -1, -1, -1, -1, -1, -1, -1,456 ],
    [457,416,417,418,419,420,421,422,
      -1,458,423,424,425,426,427,428,
      -1, -1, -1, -1, -1,429,430,431,
      -1, -1, -1, -1, -1,432,433,434,
      -1, -1, -1, -1, -1,435,436,437,
      -1, -1, -1, -1, -1,459,438,439,
      -1, -1, -1, -1, -1, -1,460,440,
      -1, -1, -1, -1, -1, -1, -1,461 ],
];

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn tables_match_their_definitions() {
        for square in 0..64 {
            let (file, rank) = (square % 8, square / 8);
            assert_eq!(OFF_DIAG[square], (rank as i8 - file as i8).signum());
            assert_eq!(usize::from(FLIP_DIAG[square]), file * 8 + rank);
            let mirrored = (rank.min(7 - rank), file.min(7 - file));
            assert_eq!(
                FLAP[square],
                if (1..7).contains(&rank) {
                    (mirrored.1 * 6 + rank - 1) as u8
                } else {
                    0
                }
            );
        }
        for (k, row) in BINOMIAL.iter().enumerate() {
            for (n, &binomial) in row.iter().enumerate() {
                let exact = if n < k {
                    0
                } else {
                    (0..k).fold(1u128, |product, i| product * (n - i) as u128)
                        / (1..=k).product::<usize>() as u128
                };
                assert_eq!(u128::from(binomial), exact, "{n} choose {k}");
            }
        }
        // One leading pawn has 6 squares in each file group: ranks 2 to 7.
        assert_eq!(PAWN_FACTOR_FILE[0], [6; 4]);
        // The kings' 462 placements are each numbered once.
        let mut numbers: Vec<i16> = KK_IDX
            .iter()
            .flatten()
            .copied()
            .filter(|&v| v >= 0)
            .collect();
        numbers.sort_unstable();
        assert_eq!(numbers, (0..462).collect::<Vec<i16>>());
    }

    /// Square `square` under symmetry `symmetry`, 0 to 7: bit 0 mirrors the
    /// files, bit 1 the ranks, bit 2 the a1–h8 diagonal.
    fn transform(square: u8, symmetry: usize) -> u8 {
        let (mut file, mut rank) = (square & 7, square >> 3);
        if symmetry & 1 != 0 {
            file = 7 - file;
        }
        if symmetry & 2 != 0 {
            rank = 7 - rank;
        }
        if symmetry & 4 != 0 {
            (file, rank) = (rank, file);
        }
        rank * 8 + file
    }

    /// The file group and index of the placement `squares`, given in the
    /// order of the encoding's pieces, checking that the index is below the
    /// table's size.
    fn index_of(layout: &Layout, encodings: &[(EncInfo, u64)], squares: &[u8]) -> (usize, u64) {
        let mut p = [0u8; MAX_PIECES];
        p[..squares.len()].copy_from_slice(squares);
        let file = if layout.has_pawns() {
            leading_pawn(&mut p, layout)
        } else {
            0
        };
        let (enc, size) = &encodings[file];
        let idx = encode(&mut p, enc, layout).expect("a legal placement");
        assert!(idx < *size, "{squares:?}: {idx} of {size}");
        (file, idx)
    }

    /// The smallest image of `squares` under `symmetries`, with each group
    /// of like pieces (given by `groups`, the sizes in order) sorted: one
    /// placement for all those the tables cannot tell apart.
    fn canonical(squares: &[u8], symmetries: &[usize], groups: &[usize]) -> Vec<u8> {
        symmetries
            .iter()
            .map(|&symmetry| {
                let mut image: Vec<u8> = squares.iter().map(|&s| transform(s, symmetry)).collect();
                let mut start = 0;
                for &size in groups {
                    image[start..start + size].sort_unstable();
                    start += size;
                }
                image
            })
            .min()
            .unwrap()
    }

    /// Whether the first `leading` squares all lie on one of the two long
    /// diagonals. Then `encode` does not mirror the board in the diagonal,
    /// since the pieces it encodes together stay where they are, and the
    /// other pieces' placement and its mirror image get different indices,
    /// both in the table.
    fn on_one_long_diagonal(squares: &[u8], leading: usize) -> bool {
        let main = |s: u8| s & 7 == s >> 3;
        let anti = |s: u8| (s & 7) + (s >> 3) == 7;
        squares[..leading].iter().all(|&s| main(s)) || squares[..leading].iter().all(|&s| anti(s))
    }

    /// Checks on placements from `placements` that symmetric placements get
    /// the same index, except as [`on_one_long_diagonal`] says when
    /// `leading` (the number of pieces encoded together, 0 with pawns) is
    /// not 0, and that placements the symmetries do not relate never share
    /// an index. Returns how many placements it checked.
    fn check_encoding(
        layout: &Layout,
        header: &[u8],
        symmetries: &[usize],
        groups: &[usize],
        placements: impl Iterator<Item = Vec<u8>>,
    ) -> usize {
        let leading = match (layout.has_pawns(), layout.kk_enc) {
            (true, _) => 0,
            (false, true) => 2,
            (false, false) => 3,
        };
        let encodings: Vec<(EncInfo, u64)> = (0..if layout.has_pawns() { 4 } else { 1 })
            .map(|file| EncInfo::new(layout, header, 0, file).expect("a valid header"))
            .collect();
        let mut seen: HashMap<(usize, u64), Vec<u8>> = HashMap::new();
        let mut count = 0;
        for squares in placements {
            let index = index_of(layout, &encodings, &squares);
            let exempt = leading > 0 && on_one_long_diagonal(&squares, leading);
            for &symmetry in symmetries {
                let image: Vec<u8> = squares.iter().map(|&s| transform(s, symmetry)).collect();
                let image_index = index_of(layout, &encodings, &image);
                assert!(exempt || image_index == index, "{squares:?} {symmetry}");
            }
            let form = canonical(&squares, symmetries, groups);
            let previous = seen.entry(index).or_insert_with(|| form.clone());
            assert_eq!(*previous, form, "{squares:?} and another share {index:?}");
            count += 1;
        }
        count
    }

    /// `count` random placements of distinct squares: the first `pawns` on
    /// ranks 2 to 7, and the first two (the kings when `kings_first`) not
    /// adjacent.
    fn random_placements(
        seed: u64,
        count: usize,
        pieces: usize,
        pawns: usize,
        kings: [usize; 2],
    ) -> impl Iterator<Item = Vec<u8>> {
        let mut rng = SplitMix64::new(seed);
        std::iter::repeat_with(move || {
            loop {
                let mut squares = Vec::with_capacity(pieces);
                for i in 0..pieces {
                    let square = if i < pawns {
                        8 + rng.below(48) as u8
                    } else {
                        rng.below(64) as u8
                    };
                    squares.push(square);
                }
                let distinct = (0..pieces).all(|i| !squares[..i].contains(&squares[i]));
                let (a, b) = (squares[kings[0]], squares[kings[1]]);
                let apart = (a & 7).abs_diff(b & 7) > 1 || (a >> 3).abs_diff(b >> 3) > 1;
                if distinct && apart {
                    return squares;
                }
            }
        })
        .take(count)
    }

    const ALL: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    const FILES: [usize; 2] = [0, 1];

    #[test]
    fn three_unique_pieces_every_placement() {
        // KQvK: king, queen, king; Fathom's codes 6, 5 and 14.
        let layout = Layout {
            num: 3,
            pawns: [0, 0],
            kk_enc: false,
        };
        let header = [0, 6, 5, 14];
        let (_, size) = EncInfo::new(&layout, &header, 0, 0).unwrap();
        assert_eq!(size, 31332);
        let placements = (0..64u8)
            .flat_map(|a| (0..64u8).flat_map(move |b| (0..64u8).map(move |c| vec![a, b, c])));
        let placements = placements.filter(|s| s[0] != s[1] && s[0] != s[2] && s[1] != s[2]);
        let take = if cfg!(miri) { 20 } else { usize::MAX };
        let count = check_encoding(&layout, &header, &ALL, &[1, 1, 1], placements.take(take));
        assert_eq!(count, if cfg!(miri) { 20 } else { 64 * 63 * 62 });
    }

    #[test]
    fn kings_leading() {
        // KNNvK: the kings lead, then the two knights; codes 6, 14, 2, 2.
        let layout = Layout {
            num: 4,
            pawns: [0, 0],
            kk_enc: true,
        };
        let header = [0, 6, 14, 2, 2];
        let (_, size) = EncInfo::new(&layout, &header, 0, 0).unwrap();
        assert_eq!(size, 462 * 62 * 61 / 2);
        let count = if cfg!(miri) { 20 } else { 100_000 };
        let placements = random_placements(1, count, 4, 0, [0, 1]);
        check_encoding(&layout, &header, &ALL, &[1, 1, 2], placements);
    }

    #[test]
    fn one_pawn_every_placement() {
        // KPvK: the pawn leads; codes 1, 6, 14.
        let layout = Layout {
            num: 3,
            pawns: [1, 0],
            kk_enc: false,
        };
        let header = [0, 1, 6, 14];
        let sizes: Vec<u64> = (0..4)
            .map(|file| EncInfo::new(&layout, &header, 0, file).unwrap().1)
            .collect();
        assert_eq!(sizes, [6 * 63 * 62; 4]);
        let placements = (8..56u8)
            .flat_map(|pawn| (0..64u8).flat_map(move |a| (0..64u8).map(move |b| vec![pawn, a, b])));
        let placements = placements.filter(|s| s[0] != s[1] && s[0] != s[2] && s[1] != s[2]);
        let take = if cfg!(miri) { 20 } else { usize::MAX };
        check_encoding(&layout, &header, &FILES, &[1, 1, 1], placements.take(take));
    }

    #[test]
    fn pawns_of_both_colours() {
        // KPPvKP: Black's pawn leads, then White's two pawns; the second
        // order byte puts White's pawns first in the index.
        let layout = Layout {
            num: 5,
            pawns: [1, 2],
            kk_enc: false,
        };
        let header = [1, 0, 9, 1, 1, 6, 14];
        let count = if cfg!(miri) { 20 } else { 100_000 };
        let placements = random_placements(2, count, 5, 3, [3, 4]);
        check_encoding(&layout, &header, &FILES, &[1, 2, 1, 1], placements);
    }

    #[test]
    fn two_leading_pawns() {
        // KPPvK: White's two pawns lead.
        let layout = Layout {
            num: 4,
            pawns: [2, 0],
            kk_enc: false,
        };
        let header = [0, 1, 1, 6, 14];
        let count = if cfg!(miri) { 20 } else { 100_000 };
        let placements = random_placements(3, count, 4, 2, [2, 3]);
        check_encoding(&layout, &header, &FILES, &[2, 1, 1], placements);
    }

    #[test]
    fn rejects_inconsistent_headers() {
        let layout = Layout {
            num: 3,
            pawns: [0, 0],
            kk_enc: false,
        };
        // Too short, a piece code that is no piece, an order past the last
        // group.
        assert!(EncInfo::new(&layout, &[0, 6, 5], 0, 0).is_none());
        assert!(EncInfo::new(&layout, &[0, 6, 7, 14], 0, 0).is_none());
        assert!(EncInfo::new(&layout, &[3, 6, 5, 14], 0, 0).is_none());
        // The high nibbles describe the other side to move.
        let (enc, _) = EncInfo::new(&layout, &[0x00, 0xE6, 0x65, 0x5E], 4, 0).unwrap();
        assert_eq!(enc.pieces[..3], [14, 6, 5]);
    }
}
