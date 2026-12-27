// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What the evaluation shares with the rest of the engine: the score type,
//! and the rule that a position where neither side can mate is a draw. The
//! evaluation itself is the network in [`crate::nnue`].

use ferrook_core::{Color, PieceKind, Position};

/// A score in centipawns, from the side to move's point of view.
pub type Score = i32;

/// Whether neither side can possibly mate: no pawns, rooks or queens, and
/// at most one knight or bishop on the board.
pub fn is_insufficient_material(position: &Position) -> bool {
    let heavy = position.by_kind(PieceKind::Pawn)
        | position.by_kind(PieceKind::Rook)
        | position.by_kind(PieceKind::Queen);
    let minors = position.by_kind(PieceKind::Knight) | position.by_kind(PieceKind::Bishop);
    heavy.is_empty() && !minors.more_than_one()
}

/// The evaluation, for the side to move, where one side has only its king and
/// the other no pawns, but pieces that can force mate. The network knows who
/// wins there, but not the way: it has learned from games, which seldom go on
/// so long, and bishop and knight, for one, can force mate only in the corners
/// of the bishop's colour. So the score rises as the bare king is driven toward
/// the edge and as the other king comes closer (CPW, "Mop-up Evaluation", which
/// names Chess 4.x: Slate and Atkin, 1977), or toward such a corner, by the
/// files and ranks still to go (CPW, "KBNK Endgame", Gerd Isenberg). Its level
/// is about the network's, so that no way into such an ending looks better than
/// it did.
pub fn against_bare_king(position: &Position) -> Option<Score> {
    if position.occupied().count() > 5 {
        return None;
    }
    let bare = [Color::White, Color::Black]
        .into_iter()
        .find(|&side| position.by_color(side).count() == 1)?;
    let count = |kind| position.pieces(!bare, kind).count() as Score;
    let (queens, rooks) = (count(PieceKind::Queen), count(PieceKind::Rook));
    let knights = count(PieceKind::Knight);
    // How many bishops go on squares of each colour: dark, as a1 is, or light.
    let mut bishops = [0; 2];
    for square in position.pieces(!bare, PieceKind::Bishop) {
        bishops[usize::from((square.file() + square.rank()) % 2)] += 1;
    }
    let [dark, light] = bishops;
    let anywhere = queens + rooks > 0 || dark > 0 && light > 0;
    if count(PieceKind::Pawn) > 0 || !anywhere && (knights == 0 || dark + light == 0) {
        return None;
    }
    let place = |side| {
        let king = position.king(side);
        (Score::from(king.file()), Score::from(king.rank()))
    };
    let ((file, rank), (other_file, other_rank)) = (place(bare), place(!bare));
    let close = 14 - (file - other_file).abs() - (rank - other_rank).abs();
    let way = if anywhere {
        // From 0 in the middle to 6 in a corner.
        let driven = ((2 * file - 7).abs() + (2 * rank - 7).abs()) / 2 - 1;
        900 + 40 * driven + 10 * close
    } else {
        // From 0 on the long diagonal between the wrong corners to 7 in a right
        // one. The win can take 33 moves, so the slope is steep: with a third
        // of it more games ended by the fifty-move rule.
        let driven = if dark > 0 {
            (file + rank - 7).abs()
        } else {
            (file - rank).abs()
        };
        320 + 180 * driven + 30 * close
    };
    let pieces = 1_300 * queens + 600 * rooks + 100 * (knights + dark + light);
    let score = way + pieces;
    let losing = position.side_to_move() == bare;
    Some(if losing { -score } else { score })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_king_is_worse_off_where_it_can_be_mated() {
        let score = |fen: &str| against_bare_king(&Position::from_fen(fen).unwrap());
        // Bishop and knight: a light bishop mates at a8 and h1, a dark one at
        // a1 and h8. The other king is as far away in both of a pair.
        for (right, wrong) in [
            (
                "k7/8/8/3K4/8/8/8/5B1N w - - 0 1",
                "7k/8/8/4K3/8/8/8/5B1N w - - 0 1",
            ),
            (
                "7k/8/8/4K3/8/8/8/2B4N w - - 0 1",
                "k7/8/8/3K4/8/8/8/2B4N w - - 0 1",
            ),
        ] {
            assert!(score(right) > score(wrong), "{right} against {wrong}");
        }
        // A rook mates at every edge, and needs its king.
        let (edge, middle) = ("3k4/8/3K4/8/8/8/8/R7", "8/8/8/3k4/8/3K4/8/R7");
        assert!(score(&format!("{edge} w - - 0 1")) > score(&format!("{middle} w - - 0 1")));
        // The bare side sees the same with the other sign, whatever its colour.
        let (white, black) = ("3k4/8/3K4/8/8/8/8/R7 b", "r7/8/8/8/8/3k4/8/3K4 w");
        let seen = score(&format!("{white} - - 0 1"));
        assert!(seen.unwrap() < -1_000);
        assert_eq!(seen, score(&format!("{black} - - 0 1")));
        // Not where there is a pawn, no mate to force, or no bare king.
        for fen in [
            "8/8/8/3k4/8/3K4/3P4/R7 w - - 0 1",
            "8/8/8/3k4/8/3K4/8/1NN5 w - - 0 1",
            "8/8/8/3k4/8/3K4/8/B1B5 w - - 0 1",
            "8/8/8/3kr3/8/3K4/8/Q7 w - - 0 1",
            "8/8/8/3k4/8/3K4/8/B7 w - - 0 1",
        ] {
            assert_eq!(score(fen), None, "{fen}");
        }
    }

    #[test]
    fn bare_kings_and_single_minors_are_draws() {
        for fen in [
            "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
            "4k3/8/8/8/8/8/8/3NK3 w - - 0 1",
            "4k3/8/8/8/8/8/8/3BK3 b - - 0 1",
        ] {
            let position = Position::from_fen(fen).unwrap();
            assert!(is_insufficient_material(&position), "{fen}");
        }
        let two_knights = Position::from_fen("4k3/8/8/8/8/8/8/2NNK3 w - - 0 1").unwrap();
        assert!(!is_insufficient_material(&two_knights));
    }
}
