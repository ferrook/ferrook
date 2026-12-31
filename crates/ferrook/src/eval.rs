// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What the evaluation shares with the rest of the engine: the score type,
//! and the rule that a position where neither side can mate is a draw. The
//! evaluation itself is the network in [`crate::nnue`].

use ferrook_core::{Color, PieceKind, Position, Square};

/// A score in centipawns, from the side to move's point of view.
pub type Score = i32;

/// True for bare kings, and for kings with a single knight or bishop between
/// them: from such a position no line of legal moves ends in mate.
pub fn is_insufficient_material(position: &Position) -> bool {
    let heavy = position.by_kind(PieceKind::Pawn)
        | position.by_kind(PieceKind::Rook)
        | position.by_kind(PieceKind::Queen);
    let minors = position.by_kind(PieceKind::Knight) | position.by_kind(PieceKind::Bishop);
    heavy.is_empty() && !minors.more_than_one()
}

/// The evaluation, for the side to move, of small endings without pawns that
/// are won, where a rule shows the way better than the network does.
pub fn won_ending(position: &Position) -> Option<Score> {
    if position.occupied().count() > 5 {
        return None;
    }
    by_rule(position)
}

#[cold]
fn by_rule(position: &Position) -> Option<Score> {
    if position.by_kind(PieceKind::Pawn).any() {
        return None;
    }
    against_bare_king(position).or_else(|| against_one_piece(position))
}

/// Where one side has only its king and the other pieces that can force mate.
/// The network knows who wins there, but not the way: it has learned from
/// games, which seldom go on so long, and bishop and knight, for one, can force
/// mate only in the corners of the bishop's colour. So the score rises as the
/// bare king is driven toward the edge and as the other king comes closer (CPW,
/// "Mop-up Evaluation", which names Chess 4.x: Slate and Atkin, 1977), or
/// toward such a corner, by the files and ranks still to go (CPW, "KBNK
/// Endgame", Gerd Isenberg). Its level is above the network's for the same
/// pieces and a last pawn against them, so that to take that pawn, or to
/// promote one's own, never looks like a step back.
fn against_bare_king(position: &Position) -> Option<Score> {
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
    if !anywhere && (knights == 0 || dark + light == 0) {
        return None;
    }
    let (file, rank) = place(position.king(bare));
    let (driven, close) = driven_and_close(position, bare);
    let way = if anywhere {
        // Steep, so that the way shows through what the search leaves out: with
        // a sixth of it two bishops needed three moves more.
        3_000 + 240 * driven + 30 * close
    } else {
        // From 0 on the long diagonal between the wrong corners to 7 in a right
        // one. The win can take 33 moves, so the slope is steep: with half of it
        // more games ended by the fifty-move rule. It is no steeper, so that
        // even the end of the way stays below a queen's level: with twice as
        // much a last pawn was given away to be on it.
        let driven = if dark > 0 {
            (file + rank - 7).abs()
        } else {
            (file - rank).abs()
        };
        900 + 360 * driven + 60 * close
    };
    let pieces = 1_300 * queens + 600 * rooks + 100 * (knights + dark + light);
    let score = way + pieces;
    let losing = position.side_to_move() == bare;
    Some(if losing { -score } else { score })
}

/// Where one side has a knight, a bishop or a rook left beside its king, and
/// the other a queen, two rooks or, against a knight or a bishop, a rook and a
/// minor piece. A network that has trained for long says of a queen against a
/// rook how sure it is of the win, and that goes up and down with everything
/// but the way there. The way is the one to a bare king, and here its piece
/// must be driven away from it, too, so that a fork can win it. The level lies
/// between the network's for a last pawn more on the one side and on the other,
/// and a bare king's is higher.
fn against_one_piece(position: &Position) -> Option<Score> {
    let count = |side, kind| position.pieces(side, kind).count() as Score;
    let minors = |side| count(side, PieceKind::Knight) + count(side, PieceKind::Bishop);
    let points = |side| {
        9 * count(side, PieceKind::Queen) + 5 * count(side, PieceKind::Rook) + 3 * minors(side)
    };
    let weak = if points(Color::White) < points(Color::Black) {
        Color::White
    } else {
        Color::Black
    };
    let king = position.king(weak);
    let left = position.by_color(weak).without(king);
    let piece = left.first()?;
    // Four points: a queen for a rook. Rook and bishop, or rook and knight,
    // against a rook are mostly drawn with good play. Two bishops win against a
    // knight, but it can take 66 moves, more than the fifty-move rule allows:
    // the network keeps them.
    let ahead = points(!weak) - points(weak);
    if left.more_than_one() || count(weak, PieceKind::Queen) > 0 || ahead < 4 {
        return None;
    }
    let ((file, rank), (piece_file, piece_rank)) = (place(king), place(piece));
    let apart = (file - piece_file).abs().max((rank - piece_rank).abs());
    let (driven, close) = driven_and_close(position, weak);
    let score = 1_000 + 100 * ahead + 80 * driven + 40 * close + 30 * apart;
    let losing = position.side_to_move() == weak;
    Some(if losing { -score } else { score })
}

/// The file and the rank of a square, from 0 to 7.
fn place(square: Square) -> (Score, Score) {
    (Score::from(square.file()), Score::from(square.rank()))
}

/// How far the king of `side` has been driven from the middle, from 0 to 6 in a
/// corner, and how close the other king is, from 0 to 12, by files and ranks.
fn driven_and_close(position: &Position, side: Color) -> (Score, Score) {
    let ((file, rank), (other_file, other_rank)) =
        (place(position.king(side)), place(position.king(!side)));
    let driven = ((2 * file - 7).abs() + (2 * rank - 7).abs()) / 2 - 1;
    let close = 14 - (file - other_file).abs() - (rank - other_rank).abs();
    (driven, close)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_king_is_worse_off_where_it_can_be_mated() {
        let score = |fen: &str| won_ending(&Position::from_fen(fen).unwrap());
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
        // Not where there is a pawn or no mate to force.
        for fen in [
            "8/8/8/3k4/8/3K4/3P4/R7 w - - 0 1",
            "8/8/8/3k4/8/3K4/8/1NN5 w - - 0 1",
            "8/8/8/3k4/8/3K4/8/B1B5 w - - 0 1",
            "8/8/8/3k4/8/3K4/8/B7 w - - 0 1",
        ] {
            assert_eq!(score(fen), None, "{fen}");
        }
    }

    #[test]
    fn a_king_with_one_piece_is_worse_off_at_the_edge_and_away_from_it() {
        let score = |fen: &str| won_ending(&Position::from_fen(fen).unwrap());
        // The king at the edge or in the middle, the other king as far away and
        // the rook beside its own; then the rook two squares farther away.
        let edge = score("3kr3/8/3K4/8/8/8/8/Q7 w - - 0 1").unwrap();
        assert!(edge > score("8/8/8/3kr3/8/3K4/8/Q7 w - - 0 1").unwrap());
        assert!(score("3k2r1/8/3K4/8/8/8/8/Q7 w - - 0 1").unwrap() > edge);
        // The other side sees the same with the other sign, whatever its colour.
        let seen = score("3kr3/8/3K4/8/8/8/8/Q7 b - - 0 1").unwrap();
        assert_eq!(seen, -edge);
        assert_eq!(score("q7/8/8/8/8/3k4/8/3KR3 w - - 0 1"), Some(seen));
        // To win the piece is always better than to leave it.
        for (with, without) in [
            ("k1K5/8/8/8/8/8/8/1Q5r", "k1K5/8/8/8/8/8/8/1Q6"),
            ("k1K5/8/8/8/8/8/8/1RB4n", "k1K5/8/8/8/8/8/8/1RB5"),
            ("k1K5/8/8/8/8/8/8/1RR4b", "k1K5/8/8/8/8/8/8/1RR5"),
        ] {
            let [with, without] = [with, without].map(|fen| score(&format!("{fen} w - - 0 1")));
            assert!(with.unwrap() < without.unwrap(), "{with:?} {without:?}");
        }
        // Not where the win is in doubt, where a pawn is left, or six men are.
        for fen in [
            "8/8/8/3kq3/8/3K4/8/Q7 w - - 0 1",
            "8/8/8/3kr3/8/3K4/8/RB6 w - - 0 1",
            "8/8/8/3kn3/8/3K4/8/R7 w - - 0 1",
            "8/8/8/3kn3/8/3K4/8/1BB5 w - - 0 1",
            "8/8/8/3krn2/8/3K4/8/Q7 w - - 0 1",
            "8/8/8/3kr3/8/3K4/P7/Q7 w - - 0 1",
            "8/8/8/3kr3/8/3K4/8/QBN5 w - - 0 1",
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
