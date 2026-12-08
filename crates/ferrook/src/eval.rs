// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The handcrafted evaluation: material and piece-square terms, tapered
//! between the middlegame and the endgame.
//!
//! The piece-square terms come from a few simple formulas, not from any
//! published table: pieces gain by standing nearer the centre, pawns by
//! advancing, rooks on the seventh rank, and the king prefers its castled
//! corner in the middlegame and the centre in the endgame. Each term has a
//! middlegame and an endgame value, blended by the material left on the
//! board (CPW, "Tapered Eval"). The values are first guesses, to be tuned on
//! Ferrook's own games and later replaced by a network.

use ferrook_core::{Color, PieceKind, Position};

/// A score in centipawns, from the side to move's point of view.
pub type Score = i32;

/// The phase weight of each piece kind; the sum over the board, capped at
/// [`MAX_PHASE`], measures how much middlegame is left.
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32 = 24;

const MATERIAL_MG: [Score; 6] = [100, 320, 330, 500, 950, 0];
const MATERIAL_EG: [Score; 6] = [110, 300, 320, 520, 950, 0];

const BISHOP_PAIR: (Score, Score) = (30, 50);
const TEMPO: (Score, Score) = (10, 5);

/// `TABLES[kind][square]` holds material plus position, (middlegame,
/// endgame), for a white piece; black pieces use the rank-mirrored square.
static TABLES: [[(Score, Score); 64]; 6] = tables();

/// The position's value for the side to move.
pub fn evaluate(position: &Position) -> Score {
    let mut mg = [0; 2];
    let mut eg = [0; 2];
    let mut phase = 0;
    for color in Color::ALL {
        for kind in PieceKind::ALL {
            let table = &TABLES[kind.index()];
            for square in position.pieces(color, kind) {
                let (m, e) = table[square.relative_to(color).index()];
                mg[color.index()] += m;
                eg[color.index()] += e;
                phase += PHASE[kind.index()];
            }
        }
        if position.pieces(color, PieceKind::Bishop).more_than_one() {
            mg[color.index()] += BISHOP_PAIR.0;
            eg[color.index()] += BISHOP_PAIR.1;
        }
    }
    if is_insufficient_material(position) {
        return 0;
    }
    let us = position.side_to_move().index();
    let them = 1 - us;
    let mg = mg[us] - mg[them] + TEMPO.0;
    let eg = eg[us] - eg[them] + TEMPO.1;
    let phase = phase.min(MAX_PHASE);
    (mg * phase + eg * (MAX_PHASE - phase)) / MAX_PHASE
}

/// Whether neither side can possibly mate: no pawns, rooks or queens, and
/// at most one knight or bishop on the board.
pub fn is_insufficient_material(position: &Position) -> bool {
    let heavy = position.by_kind(PieceKind::Pawn)
        | position.by_kind(PieceKind::Rook)
        | position.by_kind(PieceKind::Queen);
    let minors = position.by_kind(PieceKind::Knight) | position.by_kind(PieceKind::Bishop);
    heavy.is_empty() && !minors.more_than_one()
}

/// 0 on the board's edge, up to 3 on the four central squares.
const fn ring(file: i32, rank: i32) -> i32 {
    let file = if file < 7 - file { file } else { 7 - file };
    let rank = if rank < 7 - rank { rank } else { 7 - rank };
    if file < rank { file } else { rank }
}

/// The positional part, (middlegame, endgame), of a white piece of `kind`
/// on the square at `file` and `rank`.
const fn positional(kind: usize, file: i32, rank: i32) -> (Score, Score) {
    let ring = ring(file, rank) as usize;
    match kind {
        // Pawns: forward is good, more so in the endgame; central pawns
        // control the centre in the middlegame.
        0 => {
            let advance_mg = [0, 0, 5, 10, 20, 35, 60, 0][rank as usize];
            let advance_eg = [0, 0, 10, 20, 35, 60, 100, 0][rank as usize];
            let centre = match file {
                3 | 4 if rank >= 2 && rank <= 4 => 10,
                2 | 5 if rank >= 2 && rank <= 4 => 5,
                _ => 0,
            };
            (advance_mg + centre, advance_eg)
        }
        // Knights reach least from the rim.
        1 => ([-35, -10, 5, 15][ring], [-25, -10, 0, 10][ring]),
        2 => ([-15, 0, 5, 10][ring], [-10, 0, 5, 10][ring]),
        // Rooks: the seventh rank, and the central files at home.
        3 => {
            let seventh = if rank == 6 { (20, 15) } else { (0, 0) };
            let home = if rank == 0 && (file == 3 || file == 4) {
                5
            } else {
                0
            };
            (seventh.0 + home, seventh.1)
        }
        4 => ([-10, 0, 3, 5][ring], [-15, 0, 10, 20][ring]),
        // King: sheltered in a castled corner while the queens and rooks
        // are on, active in the centre once they are gone.
        _ => {
            let mg = match rank {
                0 => [15, 20, 10, 0, 0, 5, 25, 15][file as usize],
                1 => -15,
                _ => -30 - 15 * (rank - 2),
            };
            (mg, [-30, -10, 10, 25][ring])
        }
    }
}

const fn tables() -> [[(Score, Score); 64]; 6] {
    let mut tables = [[(0, 0); 64]; 6];
    let mut kind = 0;
    while kind < 6 {
        let mut square = 0;
        while square < 64 {
            let (mg, eg) = positional(kind, square as i32 % 8, square as i32 / 8);
            tables[kind][square] = (MATERIAL_MG[kind] + mg, MATERIAL_EG[kind] + eg);
            square += 1;
        }
        kind += 1;
    }
    tables
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrook_core::{STARTPOS_FEN, Square};

    /// The (middlegame, endgame) value of a white piece of `kind` on
    /// `square`.
    fn table(kind: PieceKind, square: Square) -> (Score, Score) {
        TABLES[kind.index()][square.index()]
    }

    /// The same position with colours swapped and the board mirrored.
    fn mirrored(fen: &str) -> String {
        let fields: Vec<&str> = fen.split(' ').collect();
        let placement: Vec<String> = fields[0]
            .split('/')
            .rev()
            .map(|row| row.chars().map(swap_case).collect())
            .collect();
        let side = if fields[1] == "w" { "b" } else { "w" };
        let castling: String = if fields[2] == "-" {
            "-".into()
        } else {
            let mut rights: Vec<char> = fields[2].chars().map(swap_case).collect();
            rights.sort_by_key(|c| "KQkq".find(*c));
            rights.into_iter().collect()
        };
        let en_passant = match fields[3] {
            "-" => "-".to_string(),
            square => {
                let mut chars = square.chars();
                let file = chars.next().unwrap();
                let rank = chars.next().unwrap();
                format!("{file}{}", if rank == '3' { '6' } else { '3' })
            }
        };
        format!(
            "{} {side} {castling} {en_passant} {} {}",
            placement.join("/"),
            fields[4],
            fields[5]
        )
    }

    fn swap_case(c: char) -> char {
        if c.is_ascii_uppercase() {
            c.to_ascii_lowercase()
        } else {
            c.to_ascii_uppercase()
        }
    }

    #[test]
    fn mirrored_positions_score_the_same() {
        for fen in [
            STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        ] {
            let position = Position::from_fen(fen).unwrap();
            let mirror = Position::from_fen(&mirrored(fen)).unwrap();
            assert_eq!(evaluate(&position), evaluate(&mirror), "{fen}");
        }
    }

    #[test]
    fn the_start_position_is_level_except_for_the_tempo() {
        let start = Position::startpos();
        assert_eq!(evaluate(&start), TEMPO.0);
    }

    #[test]
    fn material_and_position_point_the_right_way() {
        // A white queen up is good for White and bad for Black.
        let fen = "4k3/8/8/8/8/8/8/3QK3 w - - 0 1";
        assert!(evaluate(&Position::from_fen(fen).unwrap()) > 800);
        let fen = "4k3/8/8/8/8/8/8/3QK3 b - - 0 1";
        assert!(evaluate(&Position::from_fen(fen).unwrap()) < -800);
        // A knight is better in the centre than in the corner.
        assert!(table(PieceKind::Knight, Square::D4).0 > table(PieceKind::Knight, Square::A1).0);
        // A pawn on the seventh is worth more than one at home.
        assert!(table(PieceKind::Pawn, Square::E7).1 > table(PieceKind::Pawn, Square::E2).1);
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
            assert_eq!(evaluate(&position), 0);
        }
        let two_knights = Position::from_fen("4k3/8/8/8/8/8/8/2NNK3 w - - 0 1").unwrap();
        assert!(!is_insufficient_material(&two_knights));
    }
}
