// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Static exchange evaluation: what a move wins or loses on its destination
//! square once both sides have recaptured there for as long as it pays them
//! (CPW, "Static Exchange Evaluation"; the list of gains follows CPW, "SEE -
//! The Swap Algorithm").
//!
//! Each side recaptures with its least valuable piece, and a piece behind a
//! recapturing one joins in once the line opens. Either side may stop
//! whenever going on would cost it. A king recaptures only if nothing would
//! attack it on the square, and a piece pinned to its king only along the
//! line of the pin. En passant and promotions are counted. The values are
//! plain material, apart from the evaluation's.
//!
//! The search only ever asks whether an exchange reaches some value, which
//! [`reaches`] answers without playing out more of it than that needs.

use ferrook_core::attacks::{between, bishop_attacks, line, rook_attacks};
use ferrook_core::{Bitboard, Color, Move, PieceKind, Position, Square};

use crate::eval::Score;
use crate::tune;

/// The value of each kind of piece in an exchange. A king is never captured
/// in one, so its value does not matter.
#[inline(always)]
pub fn value(kind: PieceKind) -> Score {
    match kind {
        PieceKind::Pawn => 100,
        PieceKind::Knight => tune::see_knight(),
        PieceKind::Bishop => tune::see_bishop(),
        PieceKind::Rook => tune::see_rook(),
        PieceKind::Queen => tune::see_queen(),
        PieceKind::King => 0,
    }
}

/// What a pawn gains by becoming a queen.
#[inline(always)]
fn promotion() -> Score {
    value(PieceKind::Queen) - value(PieceKind::Pawn)
}

/// As [`reaches`], for a quiet move, where the squares that the opponent
/// attacks are known: if neither of the move's two is among them, nothing can
/// take back. (What attacks the destination only once the move has opened a
/// line attacks the square that it leaves.) By the clean-room reports Princhess
/// and Anvil have the same shortcut; Caissa, Renegade, Hobbes, Demolito and
/// Gull ask about the destination alone.
#[inline]
pub fn quiet_reaches(position: &Position, mv: Move, goal: Score, attacked: Bitboard) -> bool {
    debug_assert!(!mv.is_capture() && mv.promotion().is_none());
    if (attacked & (mv.from().bitboard() | mv.to().bitboard())).is_empty() {
        goal <= 0
    } else {
        reaches(position, mv, goal)
    }
}

/// Whether the exchange that `mv` starts on its destination square wins at
/// least `goal` for the side making it (or, if `goal` is negative, loses no
/// more than that).
///
/// `balance` is what the side that captured last has to spare above what it
/// needs, should the exchange stop there. The other side takes back only if
/// that brings it, in turn, more than the balance; as soon as even the piece
/// it would win is not enough, the answer is known.
pub fn reaches(position: &Position, mv: Move, goal: Score) -> bool {
    if mv.is_castling() {
        return goal <= 0;
    }
    let from = mv.from();
    let to = mv.to();
    let mover = position
        .piece_at(from)
        .expect("a move starts on an occupied square");
    let mut occupied = position.occupied() ^ from.bitboard();
    let mut won = if mv.is_en_passant() {
        // The captured pawn stands on the destination's file, on the rank
        // the capturing pawn left.
        occupied ^= Bitboard::file(to.file()) & Bitboard::rank(from.rank());
        value(PieceKind::Pawn)
    } else {
        position.piece_at(to).map_or(0, |piece| value(piece.kind()))
    };
    // The value of the piece that now stands on the square.
    let mut standing = value(mover.kind());
    if let Some(kind) = mv.promotion() {
        won += value(kind) - value(PieceKind::Pawn);
        standing = value(kind);
    }
    let mut balance = won - goal;
    if balance < 0 {
        return false;
    }
    // What a recapture can win besides the piece: on the last ranks, a pawn
    // that takes back becomes a queen.
    let bonus = if to.rank() == 0 || to.rank() == 7 {
        promotion()
    } else {
        0
    };
    if balance >= standing + bonus {
        return true;
    }

    let queens = position.by_kind(PieceKind::Queen);
    let diagonal = position.by_kind(PieceKind::Bishop) | queens;
    let straight = position.by_kind(PieceKind::Rook) | queens;
    let mut attackers = position.attackers_to(to, occupied) & occupied;
    let mut side = !mover.color();
    let mut reached = true;
    loop {
        let own = attackers & position.by_color(side);
        let Some((kind, square)) = least_valuable(position, side, own, to, occupied) else {
            break;
        };
        occupied ^= square.bitboard();
        // The pieces behind the one that takes join in.
        if kind != PieceKind::Knight && kind != PieceKind::Rook {
            attackers |= bishop_attacks(to, occupied) & diagonal;
        }
        if matches!(kind, PieceKind::Rook | PieceKind::Queen | PieceKind::King) {
            attackers |= rook_attacks(to, occupied) & straight;
        }
        attackers &= occupied;
        if kind == PieceKind::King && (attackers & position.by_color(!side)).any() {
            // Recapturing would put the king in check.
            break;
        }
        won = standing;
        standing = value(kind);
        if kind == PieceKind::Pawn && bonus > 0 {
            won += bonus;
            standing = value(PieceKind::Queen);
        }
        balance = won - balance - 1;
        if balance < 0 {
            break;
        }
        reached = !reached;
        if balance >= standing + bonus {
            break;
        }
        side = !side;
    }
    reached
}

/// The material that `mv` wins (or, if negative, loses) once the exchange it
/// starts on its destination square is over, for the side making it: the
/// whole exchange played out, to check [`reaches`] against.
#[cfg(test)]
pub fn see(position: &Position, mv: Move) -> Score {
    if mv.is_castling() {
        return 0;
    }
    let from = mv.from();
    let to = mv.to();
    let mover = position
        .piece_at(from)
        .expect("a move starts on an occupied square");
    let mut occupied = position.occupied() ^ from.bitboard();
    let captured = if mv.is_en_passant() {
        // The captured pawn stands on the destination's file, on the rank
        // the capturing pawn left.
        occupied ^= Bitboard::file(to.file()) & Bitboard::rank(from.rank());
        value(PieceKind::Pawn)
    } else {
        position.piece_at(to).map_or(0, |piece| value(piece.kind()))
    };

    // `gains[i]` is what the side making capture `i` has won, counting the
    // captures before it, if the exchange were to stop after it.
    let mut gains = [0; 32];
    gains[0] = captured;
    // The value of the piece that now stands on the square.
    let mut standing = value(mover.kind());
    if let Some(kind) = mv.promotion() {
        gains[0] += value(kind) - value(PieceKind::Pawn);
        standing = value(kind);
    }
    let mut side = !mover.color();
    let mut count = 1;
    while count < gains.len() {
        let attackers = position.attackers_to(to, occupied) & occupied & position.by_color(side);
        let Some((kind, square)) = least_valuable(position, side, attackers, to, occupied) else {
            break;
        };
        let after = occupied ^ square.bitboard();
        if kind == PieceKind::King
            && (position.attackers_to(to, after) & after & position.by_color(!side)).any()
        {
            // Recapturing would put the king in check.
            break;
        }
        let mut gain = standing;
        standing = value(kind);
        if kind == PieceKind::Pawn && (to.rank() == 0 || to.rank() == 7) {
            let queen = value(PieceKind::Queen);
            gain += queen - value(PieceKind::Pawn);
            standing = queen;
        }
        gains[count] = gain - gains[count - 1];
        count += 1;
        occupied = after;
        side = !side;
    }
    // From the last capture back, each side either stops or goes on,
    // whichever leaves it better off.
    for i in (1..count).rev() {
        gains[i - 1] = -(-gains[i - 1]).max(gains[i]);
    }
    gains[0]
}

/// The least valuable of `pieces`, all of `side`, that may take on `to`, with
/// its square.
#[inline]
fn least_valuable(
    position: &Position,
    side: Color,
    pieces: Bitboard,
    to: Square,
    occupied: Bitboard,
) -> Option<(PieceKind, Square)> {
    if pieces.is_empty() {
        return None;
    }
    PieceKind::ALL.into_iter().find_map(|kind| {
        (pieces & position.by_kind(kind))
            .into_iter()
            .find(|&square| !is_pinned(position, side, square, to, occupied))
            .map(|square| (kind, square))
    })
}

/// Whether the piece of `side` on `square` stays out of an exchange on `to`: a
/// slider still among `occupied` pins it to its king, and `to` does not lie on
/// the line of the pin.
#[inline]
fn is_pinned(
    position: &Position,
    side: Color,
    square: Square,
    to: Square,
    occupied: Bitboard,
) -> bool {
    let king = position.king(side);
    let line = line(king, square);
    if line.is_empty() || line.contains(to) {
        return false;
    }
    let sliders = if king.file() == square.file() || king.rank() == square.rank() {
        PieceKind::Rook
    } else {
        PieceKind::Bishop
    };
    let sliders = position.by_kind(sliders) | position.by_kind(PieceKind::Queen);
    (line & sliders & occupied & position.by_color(!side))
        .into_iter()
        .any(|slider| between(king, slider) & occupied == square.bitboard())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The exchange value of the move `uci` in the position `fen`.
    fn see_of(fen: &str, uci: &str) -> Score {
        let position = Position::from_fen(fen).unwrap();
        let mv = position.parse_move(uci).unwrap();
        see(&position, mv)
    }

    #[test]
    fn reaching_a_goal_agrees_with_the_whole_exchange() {
        // Every legal move of every position of random games from positions
        // with many exchanges and with pawns close to promotion, against
        // goals around the exchange's value and at the usual margins.
        let games = if cfg!(debug_assertions) { 4 } else { 200 };
        let mut rng = ferrook_core::rng::SplitMix64::new(20_261_222);
        let (mut asked, mut reached) = (0, 0);
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
            "8/PPPk4/8/8/8/8/4Kppp/8 w - - 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "3rr1k1/2q2ppp/3b4/3pn3/3P4/2N1B3/1Q3PPP/3RR1K1 w - - 0 1",
        ] {
            for _ in 0..games {
                let mut position = Position::from_fen(fen).unwrap();
                for _ in 0..120 {
                    let moves = position.legal_moves();
                    if moves.is_empty() || position.halfmove_clock() >= 100 {
                        break;
                    }
                    let attacked = position.attacked(!position.side_to_move()).by_any;
                    for &mv in &moves {
                        let value = see(&position, mv);
                        for goal in [value - 1, value, value + 1, 0, 1, -100, -350, 200] {
                            assert_eq!(
                                reaches(&position, mv, goal),
                                value >= goal,
                                "{mv} wins {value} in {}, goal {goal}",
                                position.to_fen()
                            );
                            if !mv.is_capture() && mv.promotion().is_none() {
                                assert_eq!(
                                    quiet_reaches(&position, mv, goal, attacked),
                                    value >= goal,
                                    "{mv} in {}, goal {goal}",
                                    position.to_fen()
                                );
                            }
                            asked += 1;
                            reached += i32::from(value >= goal);
                        }
                    }
                    position.play(moves[rng.below(moves.len() as u64) as usize]);
                }
            }
        }
        assert!(reached > 0 && reached < asked);
    }

    /// The pieces' values, which a tune may change.
    const P: Score = 100;
    fn knight() -> Score {
        value(PieceKind::Knight)
    }
    fn bishop() -> Score {
        value(PieceKind::Bishop)
    }
    fn rook() -> Score {
        value(PieceKind::Rook)
    }
    fn queen() -> Score {
        value(PieceKind::Queen)
    }

    #[test]
    fn captures_win_what_they_take_when_nothing_recaptures() {
        assert_eq!(see_of("4k3/8/8/3p4/8/8/8/3QK3 w - - 0 1", "d1d5"), P);
    }

    #[test]
    fn a_recapture_costs_the_capturing_piece() {
        // Qxd5 exd5 loses the queen for a pawn.
        assert_eq!(
            see_of("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", "d1d5"),
            P - queen()
        );
        // exd5 exd5: a pawn for a pawn.
        assert_eq!(see_of("4k3/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 0);
    }

    #[test]
    fn pieces_behind_join_in() {
        // Doubled rooks on both sides: Rxd5 Rxd5 Rxd5 Rxd5 leaves White a
        // pawn and a rook for two rooks.
        assert_eq!(
            see_of("3r3k/3r4/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"),
            P - rook()
        );
        // exd5 opens the bishop's diagonal, so cxd5 Bxd5 would cost Black a
        // second pawn: Black does better not to recapture.
        assert_eq!(
            see_of("4k3/8/2p5/3n4/4P3/8/6B1/4K3 w - - 0 1", "e4d5"),
            knight()
        );
    }

    #[test]
    fn a_pinned_piece_recaptures_only_along_its_pin() {
        // The rook pins the knight, which cannot take the bishop back.
        assert_eq!(see_of("4k3/8/4n3/2p5/5B2/8/8/4RK2 w - - 0 1", "f4c7"), 0);
        assert_eq!(
            see_of("4k3/8/4n3/2b5/3B4/8/8/4RK2 w - - 0 1", "d4c5"),
            bishop()
        );
        // Without the rook it can, and with the pinning rook gone too.
        assert_eq!(see_of("4k3/8/4n3/2b5/3B4/8/8/5K2 w - - 0 1", "d4c5"), 0);
        // The bishop is pinned on the diagonal it takes back on.
        assert_eq!(
            see_of("k7/1b6/8/3p4/4N3/5B2/8/3RK3 w - - 0 1", "d1d5"),
            P - rook()
        );
        // A second piece on the line: no pin.
        assert_eq!(see_of("4k3/4p3/4n3/2b5/3B4/8/8/4RK2 w - - 0 1", "d4c5"), 0);
    }

    #[test]
    fn a_king_recaptures_only_when_the_square_is_safe() {
        // Qxe2+: the king cannot take back, since the rook behind the queen
        // would then attack e2.
        assert_eq!(see_of("4r1k1/4q3/8/8/8/8/4P3/4K3 b - - 0 1", "e7e2"), P);
        // Without the rook it can.
        assert_eq!(
            see_of("6k1/4q3/8/8/8/8/4P3/4K3 b - - 0 1", "e7e2"),
            P - queen()
        );
    }

    #[test]
    fn en_passant_and_promotions_count() {
        assert_eq!(see_of("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), P);
        // axb8=Q wins a rook and promotes; the king takes the queen back.
        assert_eq!(
            see_of("1rk5/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
            rook() - P
        );
        assert_eq!(
            see_of("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
            rook() + queen() - P
        );
        assert_eq!(
            see_of("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"),
            knight() - P
        );
    }

    #[test]
    fn quiet_moves_lose_what_can_be_taken_for_free() {
        assert_eq!(see_of("4k3/8/8/2p5/8/8/8/3QK3 w - - 0 1", "d1d4"), -queen());
        assert_eq!(see_of("4k3/8/8/2p5/8/8/8/3QK3 w - - 0 1", "d1d3"), 0);
        assert_eq!(see_of("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1", "e1c1"), 0);
    }
}
