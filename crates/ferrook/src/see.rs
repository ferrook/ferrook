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
//! attack it on the square. Pins are ignored; en passant and promotions are
//! counted. The values are plain material, apart from the evaluation's.

use ferrook_core::{Bitboard, Move, PieceKind, Position, Square};

use crate::eval::Score;

/// The value of each kind of piece in an exchange. A king is never captured
/// in one, so its value does not matter.
pub const SEE_VALUE: [Score; 6] = [100, 300, 300, 500, 900, 0];

/// The material that `mv` wins (or, if negative, loses) once the exchange it
/// starts on its destination square is over, for the side making it.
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
        SEE_VALUE[PieceKind::Pawn.index()]
    } else {
        position
            .piece_at(to)
            .map_or(0, |piece| SEE_VALUE[piece.kind().index()])
    };

    // `gains[i]` is what the side making capture `i` has won, counting the
    // captures before it, if the exchange were to stop after it.
    let mut gains = [0; 32];
    gains[0] = captured;
    // The value of the piece that now stands on the square.
    let mut standing = SEE_VALUE[mover.kind().index()];
    if let Some(kind) = mv.promotion() {
        gains[0] += SEE_VALUE[kind.index()] - SEE_VALUE[PieceKind::Pawn.index()];
        standing = SEE_VALUE[kind.index()];
    }
    let mut side = !mover.color();
    let mut count = 1;
    while count < gains.len() {
        let attackers = position.attackers_to(to, occupied) & occupied;
        let Some((kind, square)) = least_valuable(position, attackers & position.by_color(side))
        else {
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
        standing = SEE_VALUE[kind.index()];
        if kind == PieceKind::Pawn && (to.rank() == 0 || to.rank() == 7) {
            let queen = SEE_VALUE[PieceKind::Queen.index()];
            gain += queen - SEE_VALUE[PieceKind::Pawn.index()];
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

/// The least valuable of `pieces`, with its square.
fn least_valuable(position: &Position, pieces: Bitboard) -> Option<(PieceKind, Square)> {
    PieceKind::ALL.into_iter().find_map(|kind| {
        (pieces & position.by_kind(kind))
            .first()
            .map(|square| (kind, square))
    })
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
    fn captures_win_what_they_take_when_nothing_recaptures() {
        assert_eq!(see_of("4k3/8/8/3p4/8/8/8/3QK3 w - - 0 1", "d1d5"), 100);
    }

    #[test]
    fn a_recapture_costs_the_capturing_piece() {
        // Qxd5 exd5 loses the queen for a pawn.
        assert_eq!(see_of("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", "d1d5"), -800);
        // exd5 exd5: a pawn for a pawn.
        assert_eq!(see_of("4k3/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 0);
    }

    #[test]
    fn pieces_behind_join_in() {
        // Doubled rooks on both sides: Rxd5 Rxd5 Rxd5 Rxd5 leaves White a
        // pawn and a rook for two rooks.
        assert_eq!(
            see_of("3r3k/3r4/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"),
            -400
        );
        // exd5 opens the bishop's diagonal, so cxd5 Bxd5 would cost Black a
        // second pawn: Black does better not to recapture.
        assert_eq!(see_of("4k3/8/2p5/3n4/4P3/8/6B1/4K3 w - - 0 1", "e4d5"), 300);
    }

    #[test]
    fn a_king_recaptures_only_when_the_square_is_safe() {
        // Qxe2+: the king cannot take back, since the rook behind the queen
        // would then attack e2.
        assert_eq!(see_of("4r1k1/4q3/8/8/8/8/4P3/4K3 b - - 0 1", "e7e2"), 100);
        // Without the rook it can.
        assert_eq!(see_of("6k1/4q3/8/8/8/8/4P3/4K3 b - - 0 1", "e7e2"), -800);
    }

    #[test]
    fn en_passant_and_promotions_count() {
        assert_eq!(see_of("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), 100);
        // axb8=Q wins a rook and promotes; the king takes the queen back.
        assert_eq!(see_of("1rk5/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"), 400);
        assert_eq!(see_of("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"), 1300);
        assert_eq!(see_of("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"), 200);
    }

    #[test]
    fn quiet_moves_lose_what_can_be_taken_for_free() {
        assert_eq!(see_of("4k3/8/8/2p5/8/8/8/3QK3 w - - 0 1", "d1d4"), -900);
        assert_eq!(see_of("4k3/8/8/2p5/8/8/8/3QK3 w - - 0 1", "d1d3"), 0);
        assert_eq!(see_of("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1", "e1c1"), 0);
    }
}
