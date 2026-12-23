// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Repetitions that the side to move can bring about with its next move,
//! found without generating a move (Marcel van Kervinck, "A fast
//! software-based method for upcoming cycle detection in search trees",
//! 2013).
//!
//! The Zobrist keys of two positions differ by the keys of what is different
//! in them. If one move by the side to move leads back to an earlier position
//! of the line, then the opponent's pieces stand where they stood in it, so
//! the changes that the opponent's moves since then made to the key cancel
//! out, and what is left is the change of a single move that captures nothing,
//! moves no pawn and does not castle. There are 3,668 such changes, counting a
//! move and its reverse once. The paper keeps them in a cuckoo hash table; here
//! they are in a sorted list, since a lookup is needed only where the
//! opponent's moves have cancelled out, which is rare. The search for such a
//! move follows the paper's completed algorithm (section 3.5).

use std::sync::LazyLock;

use crate::attacks;
use crate::bitboard::Bitboard;
use crate::piece::{Color, Piece, PieceKind};
use crate::position::Position;
use crate::square::Square;
use crate::zobrist;

/// The change each move of a piece makes to a position's key, but for the side
/// to move, with the two squares the piece goes between, sorted by the change.
static MOVES: LazyLock<Vec<(u64, Square, Square)>> = LazyLock::new(|| {
    let mut moves = Vec::with_capacity(3668);
    for color in Color::ALL {
        for kind in PieceKind::ALL {
            let piece = Piece::new(color, kind);
            for from in Square::all() {
                let reach = match kind {
                    PieceKind::Pawn => Bitboard::EMPTY,
                    PieceKind::Knight => attacks::knight_attacks(from),
                    PieceKind::Bishop => attacks::bishop_attacks(from, Bitboard::EMPTY),
                    PieceKind::Rook => attacks::rook_attacks(from, Bitboard::EMPTY),
                    PieceKind::Queen => attacks::queen_attacks(from, Bitboard::EMPTY),
                    PieceKind::King => attacks::king_attacks(from),
                };
                for to in reach {
                    if from.index() < to.index() {
                        let change = zobrist::piece(piece, from) ^ zobrist::piece(piece, to);
                        moves.push((change, from, to));
                    }
                }
            }
        }
    }
    moves.sort_unstable_by_key(|&(change, ..)| change);
    moves
});

/// Whether the side to move in `position` has a move that leads back to an
/// earlier position of the line for which `counts` holds.
///
/// `keys` are the keys of the line's positions, the last one being that of
/// `position`; `counts` is given an index into them. Only the last `reach`
/// moves are looked back over: no more than the halfmove clock, as a capture or
/// a pawn move cannot be undone.
pub fn can_repeat(
    position: &Position,
    keys: &[u64],
    reach: usize,
    mut counts: impl FnMut(usize) -> bool,
) -> bool {
    let last = keys.len() - 1;
    debug_assert_eq!(keys[last], position.key());
    let reach = reach.min(last);
    if reach < 3 {
        return false;
    }
    let side = zobrist::black_to_move();
    // What the opponent's moves changed since the position `back` plies ago.
    let mut opponent = keys[last] ^ keys[last - 1] ^ side;
    for back in (3..=reach).step_by(2) {
        opponent ^= keys[last - back + 1] ^ keys[last - back] ^ side;
        if opponent != 0 {
            continue;
        }
        let change = keys[last] ^ keys[last - back] ^ side;
        if let Ok(found) = MOVES.binary_search_by_key(&change, |&(change, ..)| change)
            && let (_, from, to) = MOVES[found]
            && (attacks::between(from, to) & position.occupied()).is_empty()
            && counts(last - back)
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn every_move_has_a_change_of_its_own() {
        assert_eq!(MOVES.len(), 3668);
        assert!(MOVES.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert!(MOVES.iter().all(|&(change, ..)| change != 0));
    }

    #[test]
    fn finds_the_moves_that_repeat_and_no_others() {
        // Random games with few pawns, so that positions recur often. At
        // each position, the earlier ones that some legal move leads back to
        // must be those that `can_repeat` offers to `counts`.
        let games = if cfg!(miri) {
            1
        } else if cfg!(debug_assertions) {
            60
        } else {
            1500
        };
        let mut rng = SplitMix64::new(2013);
        let (mut found, mut blocked) = (0, 0);
        for fen in [
            "4k3/8/8/8/8/8/8/4K2R w K - 0 1",
            "r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1",
            "3qk3/8/8/8/8/8/8/3QK3 w - - 0 1",
            "1n2kb2/7p/8/8/8/8/P7/1N2KB2 w - - 0 1",
            "k7/8/8/8/3pP3/8/8/K7 b - e3 0 1",
        ] {
            for _ in 0..games {
                let mut position = Position::from_fen(fen).unwrap();
                let mut keys = vec![position.key()];
                for _ in 0..60 {
                    let moves = position.legal_moves();
                    if moves.is_empty() || position.halfmove_clock() >= 100 {
                        break;
                    }
                    let last = keys.len() - 1;
                    let reach = usize::from(position.halfmove_clock());
                    let mut expected = Vec::new();
                    for back in (3..=reach.min(last)).step_by(2) {
                        let leads_back = moves.iter().any(|&mv| {
                            let mut child = position.clone();
                            child.play(mv);
                            child.key() == keys[last - back]
                        });
                        if leads_back {
                            expected.push(last - back);
                        }
                    }
                    let mut offered = Vec::new();
                    let any = can_repeat(&position, &keys, reach, |index| {
                        offered.push(index);
                        false
                    });
                    assert!(!any);
                    assert_eq!(offered, expected, "in {}", position.to_fen());
                    found += expected.len();
                    // Differences that are a move's, but a blocked one's or the
                    // opponent's.
                    blocked += (3..=reach.min(last))
                        .step_by(2)
                        .filter(|&back| {
                            let change = keys[last] ^ keys[last - back] ^ zobrist::black_to_move();
                            MOVES
                                .binary_search_by_key(&change, |&(change, ..)| change)
                                .is_ok()
                        })
                        .count()
                        - expected.len();
                    // Mostly moves that take the last one back, so that
                    // cycles are common.
                    let back = moves.iter().copied().find(|&mv| {
                        let mut child = position.clone();
                        child.play(mv);
                        keys.contains(&child.key())
                    });
                    let mv = match back {
                        Some(mv) if rng.below(3) == 0 => mv,
                        _ => moves[rng.below(moves.len() as u64) as usize],
                    };
                    position.play(mv);
                    keys.push(position.key());
                }
            }
        }
        assert!(found > 0);
        if !cfg!(debug_assertions) && !cfg!(miri) {
            assert!(blocked > 0, "no such move came up");
        }
    }
}
