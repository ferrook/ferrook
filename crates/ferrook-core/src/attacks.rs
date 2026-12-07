// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Attack sets: the squares a piece attacks from a given square.
//!
//! Every table is computed at compile time. Bishop and rook attacks, which
//! depend on the occupied squares, come from magic bitboards (see
//! [`crate::magic`]); [`ray_attacks`] is the plain reference they are built
//! from and tested against.

use crate::bitboard::Bitboard;
use crate::piece::Color;
use crate::sliders;
use crate::square::Square;

pub use crate::sliders::{BISHOP_DIRECTIONS, ROOK_DIRECTIONS};

const QUEEN_DIRECTIONS: [(i8, i8); 8] = [
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
];

const KNIGHT_STEPS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];

static KNIGHT: [Bitboard; 64] = leaper_table(&KNIGHT_STEPS);
static KING: [Bitboard; 64] = leaper_table(&QUEEN_DIRECTIONS);
static PAWN: [[Bitboard; 64]; 2] = [
    leaper_table(&[(-1, 1), (1, 1)]),
    leaper_table(&[(-1, -1), (1, -1)]),
];
static BETWEEN: [[Bitboard; 64]; 64] = between_table();
static LINE: [[Bitboard; 64]; 64] = line_table();

/// The squares a knight on `square` attacks.
#[inline]
pub fn knight_attacks(square: Square) -> Bitboard {
    KNIGHT[square.index()]
}

/// The squares a king on `square` attacks.
#[inline]
pub fn king_attacks(square: Square) -> Bitboard {
    KING[square.index()]
}

/// The squares a pawn of `color` on `square` attacks: one step diagonally
/// forward.
#[inline]
pub fn pawn_attacks(color: Color, square: Square) -> Bitboard {
    PAWN[color.index()][square.index()]
}

/// The squares a bishop on `square` attacks when `occupied` holds the
/// occupied squares: each diagonal up to and including the first occupied
/// square.
///
/// Magic bitboards, indexed by PEXT on x86-64 builds with BMI2 (see
/// [`crate::magic`]). Two switches exist for comparing methods, not for
/// use: `--cfg ferrook_sliders="hq"` selects hyperbola quintessence
/// ([`crate::hq`]), and `--cfg ferrook_sliders="magic"` keeps magic
/// multiplication even with BMI2.
#[inline]
pub fn bishop_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    #[cfg(ferrook_sliders = "hq")]
    {
        crate::hq::bishop_attacks(square, occupied)
    }
    #[cfg(not(ferrook_sliders = "hq"))]
    {
        crate::magic::bishop_attacks(square, occupied)
    }
}

/// The squares a rook on `square` attacks when `occupied` holds the
/// occupied squares. The implementation is chosen as for
/// [`bishop_attacks`].
#[inline]
pub fn rook_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    #[cfg(ferrook_sliders = "hq")]
    {
        crate::hq::rook_attacks(square, occupied)
    }
    #[cfg(not(ferrook_sliders = "hq"))]
    {
        crate::magic::rook_attacks(square, occupied)
    }
}

/// The squares a queen on `square` attacks when `occupied` holds the
/// occupied squares.
#[inline]
pub fn queen_attacks(square: Square, occupied: Bitboard) -> Bitboard {
    bishop_attacks(square, occupied) | rook_attacks(square, occupied)
}

/// The squares strictly between `a` and `b` if they share a rank, file or
/// diagonal; otherwise the empty set.
#[inline]
pub fn between(a: Square, b: Square) -> Bitboard {
    BETWEEN[a.index()][b.index()]
}

/// The whole rank, file or diagonal through `a` and `b`, from edge to edge
/// and including both, if they share one; otherwise the empty set.
#[inline]
pub fn line(a: Square, b: Square) -> Bitboard {
    LINE[a.index()][b.index()]
}

/// Sliding attacks found by walking each ray square by square, up to and
/// including the first occupied square: the slow, plainly correct reference
/// for the magic lookups.
pub const fn ray_attacks(
    square: Square,
    occupied: Bitboard,
    directions: &[(i8, i8); 4],
) -> Bitboard {
    Bitboard(sliders::ray_attacks(
        square.index() as u8,
        occupied.0,
        directions,
    ))
}

const fn leaper_table(steps: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut table = [Bitboard::EMPTY; 64];
    let mut index = 0;
    while index < 64 {
        let square = Square::from_index(index as u32);
        let mut i = 0;
        while i < steps.len() {
            if let Some(target) = square.offset(steps[i].0, steps[i].1) {
                table[index] = table[index].with(target);
            }
            i += 1;
        }
        index += 1;
    }
    table
}

const fn between_table() -> [[Bitboard; 64]; 64] {
    let mut table = [[Bitboard::EMPTY; 64]; 64];
    let mut from = 0;
    while from < 64 {
        let mut d = 0;
        while d < 8 {
            let (files, ranks) = QUEEN_DIRECTIONS[d];
            let mut passed = Bitboard::EMPTY;
            let mut current = Square::from_index(from as u32);
            while let Some(next) = current.offset(files, ranks) {
                table[from][next.index()] = passed;
                passed = passed.with(next);
                current = next;
            }
            d += 1;
        }
        from += 1;
    }
    table
}

const fn line_table() -> [[Bitboard; 64]; 64] {
    let mut table = [[Bitboard::EMPTY; 64]; 64];
    let mut from = 0;
    while from < 64 {
        let square = Square::from_index(from as u32);
        let mut d = 0;
        while d < 8 {
            let (files, ranks) = QUEEN_DIRECTIONS[d];
            let index = square.index() as u8;
            let both_ways =
                sliders::ray(index, (files, ranks), 0) | sliders::ray(index, (-files, -ranks), 0);
            let full_line = Bitboard(both_ways).with(square);
            let mut current = square;
            while let Some(next) = current.offset(files, ranks) {
                table[from][next.index()] = full_line;
                current = next;
            }
            d += 1;
        }
        from += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(squares: &[Square]) -> Bitboard {
        squares.iter().copied().collect()
    }

    #[test]
    fn leaper_move_counts() {
        // 168 knight moves and 210 king moves join pairs of squares on an
        // 8×8 board; each is counted once from either end.
        let knight: u32 = Square::all().map(|s| knight_attacks(s).count()).sum();
        let king: u32 = Square::all().map(|s| king_attacks(s).count()).sum();
        assert_eq!(knight, 2 * 168);
        assert_eq!(king, 2 * 210);
        assert_eq!(knight_attacks(Square::A1), set(&[Square::B3, Square::C2]));
        assert_eq!(knight_attacks(Square::D4).count(), 8);
        assert_eq!(
            king_attacks(Square::H8),
            set(&[Square::G8, Square::G7, Square::H7])
        );
    }

    #[test]
    fn pawns_attack_diagonally_forward() {
        assert_eq!(
            pawn_attacks(Color::White, Square::E4),
            set(&[Square::D5, Square::F5])
        );
        assert_eq!(pawn_attacks(Color::White, Square::A2), set(&[Square::B3]));
        assert_eq!(pawn_attacks(Color::White, Square::H7), set(&[Square::G8]));
        assert_eq!(
            pawn_attacks(Color::Black, Square::E5),
            set(&[Square::D4, Square::F4])
        );
        assert_eq!(pawn_attacks(Color::Black, Square::H2), set(&[Square::G1]));
        assert_eq!(pawn_attacks(Color::White, Square::E8), Bitboard::EMPTY);
    }

    #[test]
    fn squares_between() {
        assert_eq!(
            between(Square::A1, Square::D4),
            set(&[Square::B2, Square::C3])
        );
        assert_eq!(
            between(Square::D4, Square::A1),
            between(Square::A1, Square::D4)
        );
        assert_eq!(between(Square::E1, Square::E8).count(), 6);
        assert_eq!(between(Square::A1, Square::A2), Bitboard::EMPTY);
        assert_eq!(between(Square::A1, Square::B3), Bitboard::EMPTY);
        assert_eq!(between(Square::A1, Square::A1), Bitboard::EMPTY);
    }

    #[test]
    fn lines_through_two_squares() {
        let diagonal = set(&[
            Square::A1,
            Square::B2,
            Square::C3,
            Square::D4,
            Square::E5,
            Square::F6,
            Square::G7,
            Square::H8,
        ]);
        assert_eq!(line(Square::C3, Square::E5), diagonal);
        assert_eq!(line(Square::H8, Square::A1), diagonal);
        assert_eq!(line(Square::E2, Square::E7), Bitboard::file(4));
        assert_eq!(line(Square::A1, Square::B3), Bitboard::EMPTY);
        assert_eq!(line(Square::A1, Square::A1), Bitboard::EMPTY);
    }

    #[test]
    fn ray_attacks_stop_at_the_first_blocker() {
        let occupied = set(&[Square::E6, Square::C4, Square::G2]);
        let rook = ray_attacks(Square::E4, occupied, &ROOK_DIRECTIONS);
        assert!(rook.contains(Square::E6));
        assert!(!rook.contains(Square::E7));
        assert!(rook.contains(Square::C4));
        assert!(!rook.contains(Square::B4));
        assert!(rook.contains(Square::E1));
        assert!(rook.contains(Square::H4));
        assert_eq!(rook.count(), 2 + 2 + 3 + 3);
        let bishop = ray_attacks(Square::E4, occupied, &BISHOP_DIRECTIONS);
        assert!(bishop.contains(Square::G2));
        assert!(!bishop.contains(Square::H1));
        assert!(bishop.contains(Square::A8));
        assert_eq!(bishop.count(), 4 + 2 + 3 + 3);
    }
}
