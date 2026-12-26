// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Differential test: Ferrook's move generation against shakmaty's, on
//! positions reached by random play.
//!
//! shakmaty (GPL-3.0-or-later) is an independent implementation of the
//! rules. It is a dev-dependency only; nothing of it is in the engine.
//!
//! A release build checks 1,000,000 positions of the standard game and
//! 300,000 of Chess960; run it with
//! `cargo test --release -p ferrook-core --test shakmaty -- --nocapture` to
//! see how often each special case came up.

use ferrook_core::rng::SplitMix64;
use ferrook_core::{Attacked, Bitboard, Color, FenError, PieceKind, Position, Square};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Position as _};

/// Where the random games start: the standard position, the Chess
/// Programming Wiki's perft positions, and two positions with 218 legal
/// moves from its "Encoding Moves" page.
const STARTS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1",
    "3Q4/1Q4Q1/4Q3/2Q4R/Q4Q2/3Q4/1Q4Rp/1K1BBNNk w - - 0 1",
];

/// A game ends after this many plies if it has not ended before.
const MAX_PLIES: usize = 300;

/// How often the special cases came up among the positions checked.
#[derive(Debug, Default)]
struct Coverage {
    positions: u64,
    games: u64,
    in_check: u64,
    double_check: u64,
    checkmate: u64,
    stalemate: u64,
    en_passant_available: u64,
    castling_available: u64,
    /// Castling moves after which the king stands where it stood, or where
    /// the rook did, or the rook where the king did.
    king_stays: u64,
    king_on_rooks_square: u64,
    rook_on_kings_square: u64,
    promotion_available: u64,
}

/// How many positions to check. Under Miri most of the time goes to
/// interpreting shakmaty, so only a few.
fn target(in_release: u64) -> u64 {
    if cfg!(miri) {
        10
    } else if cfg!(debug_assertions) {
        20_000
    } else {
        in_release
    }
}

/// Plays random games from the positions of `starts` until `target` of their
/// positions are checked.
fn compare_games(
    target: u64,
    mode: CastlingMode,
    rng: &mut SplitMix64,
    mut starts: impl FnMut(&mut SplitMix64, u64) -> String,
) -> Coverage {
    let mut coverage = Coverage::default();
    while coverage.positions < target {
        let fen = starts(rng, coverage.games);
        coverage.games += 1;
        let mut ours = parse(&fen, mode).expect("a valid FEN");
        let mut theirs: Chess = fen
            .parse::<Fen>()
            .expect("shakmaty parses the FEN")
            .into_position(mode)
            .expect("shakmaty accepts the position");
        for _ in 0..MAX_PLIES {
            let moves = compare(&ours, &theirs, mode, &mut coverage);
            if moves.is_empty() || coverage.positions >= target {
                break;
            }
            let chosen = &moves[rng.below(moves.len() as u64) as usize];
            ours.play(ours.parse_move(chosen).expect("our own move"));
            let uci: UciMove = chosen.parse().expect("UCI notation");
            theirs.play_unchecked(uci.to_move(&theirs).expect("a legal move for shakmaty"));
        }
    }
    println!("{mode:?}: {coverage:#?}");
    coverage
}

fn parse(fen: &str, mode: CastlingMode) -> Result<Position, FenError> {
    match mode {
        CastlingMode::Standard => Position::from_fen(fen),
        CastlingMode::Chess960 => Position::from_chess960_fen(fen),
    }
}

#[test]
fn legal_moves_agree_on_random_games() {
    let target = target(1_000_000);
    let mut rng = SplitMix64::new(0xD1FF);
    let coverage = compare_games(target, CastlingMode::Standard, &mut rng, |_, game| {
        STARTS[(game % STARTS.len() as u64) as usize].to_string()
    });
    if target >= 1_000_000 {
        // With this many positions, every special case should have come up.
        assert!(coverage.double_check > 0 && coverage.checkmate > 0 && coverage.stalemate > 0);
        assert!(coverage.en_passant_available > 0 && coverage.castling_available > 0);
        assert!(coverage.promotion_available > 0);
    }
}

/// A back rank of Chess960, in lower case, and the files of its rooks: the
/// king between them, the bishops on squares of both colours. Of the other
/// pieces about half are left out, or few games would come to castling.
fn back_rank(rng: &mut SplitMix64) -> (String, [usize; 2]) {
    let mut pick = |from: &mut Vec<usize>| from.remove(rng.below(from.len() as u64) as usize);
    let mut rank = ['1'; 8];
    let mut free: Vec<usize> = (0..8).collect();
    for colour in 0..2 {
        let bishop = pick(&mut (colour..8).step_by(2).collect());
        rank[bishop] = 'b';
        free.retain(|&file| file != bishop);
    }
    for piece in ['q', 'n', 'n'] {
        rank[pick(&mut free)] = piece;
    }
    let [queenside, king, kingside] = free[..] else {
        unreachable!("three files are left")
    };
    for piece in &mut rank {
        if rng.below(2) == 0 {
            *piece = '1';
        }
    }
    (rank[queenside], rank[king], rank[kingside]) = ('r', 'k', 'r');
    (rank.iter().collect(), [queenside, kingside])
}

#[test]
fn legal_moves_agree_on_random_games_of_chess960() {
    let target = target(300_000);
    let mut rng = SplitMix64::new(0x0960);
    let coverage = compare_games(target, CastlingMode::Chess960, &mut rng, |rng, game| {
        loop {
            // The two sides may stand differently ("double" Chess960). Every
            // other game has no pawns on the first files, for checks along
            // files and ranks; there Black can be in check from the start.
            let (white, white_rooks) = back_rank(rng);
            let (black, black_rooks) = back_rank(rng);
            let files = |rooks: [usize; 2]| -> String {
                let files = rooks.map(|file| char::from(b'a' + file as u8));
                files.iter().collect()
            };
            let pawns = ["pppppppp", "3ppppp"][game as usize % 2];
            let fen = format!(
                "{black}/{pawns}/8/8/8/8/{}/{} w {}{} - 0 1",
                pawns.to_uppercase(),
                white.to_uppercase(),
                files(white_rooks).to_uppercase(),
                files(black_rooks),
            );
            let in_check = FenError::IllegalPosition("the side not to move is in check");
            if Position::from_chess960_fen(&fen) != Err(in_check) {
                return fen;
            }
        }
    });
    if target >= 300_000 {
        assert!(coverage.castling_available > 5_000);
        assert!(coverage.king_stays > 0);
        assert!(coverage.king_on_rooks_square > 0 && coverage.rook_on_kings_square > 0);
    }
}

/// Checks one position against shakmaty and against Ferrook's own
/// invariants, and returns its legal moves in UCI notation, sorted.
fn compare(
    ours: &Position,
    theirs: &Chess,
    mode: CastlingMode,
    coverage: &mut Coverage,
) -> Vec<String> {
    let fen = ours.to_fen();
    let legal = ours.legal_moves();
    let mut our_moves: Vec<String> = legal
        .iter()
        .map(|mv| mv.to_uci(mode == CastlingMode::Chess960))
        .collect();
    let mut their_moves: Vec<String> = theirs
        .legal_moves()
        .iter()
        .map(|mv| mv.to_uci(mode).to_string())
        .collect();
    our_moves.sort_unstable();
    their_moves.sort_unstable();
    assert_eq!(our_moves, their_moves, "legal moves differ in {fen}");
    assert_eq!(ours.in_check(), theirs.is_check(), "check differs in {fen}");
    // Ferrook records the en passant square only when the capture is legal,
    // as shakmaty's legal mode does.
    let their_fen = Fen::from_position(theirs, EnPassantMode::Legal).to_string();
    assert_eq!(fen, their_fen, "the FEN differs");
    assert_eq!(ours.check_invariants(), Ok(()), "in {fen}");
    for by in Color::ALL {
        let attacked_with = |kinds: &[PieceKind]| -> Bitboard {
            let attackers = kinds.iter().map(|&kind| ours.pieces(by, kind));
            let attackers = attackers.fold(Bitboard::EMPTY, |all, pieces| all | pieces);
            Square::all()
                .filter(|&square| (ours.attackers_to(square, ours.occupied()) & attackers).any())
                .collect()
        };
        use PieceKind::{Bishop, King, Knight, Pawn, Queen, Rook};
        let expected = Attacked {
            by_pawns: attacked_with(&[Pawn]),
            by_minors: attacked_with(&[Pawn, Knight, Bishop]),
            by_rooks: attacked_with(&[Pawn, Knight, Bishop, Rook]),
            by_any: attacked_with(&[Pawn, Knight, Bishop, Rook, Queen, King]),
        };
        assert_eq!(ours.attacked(by), expected, "{by:?}'s attacks in {fen}");
    }
    for &mv in &legal {
        let mut child = ours.clone();
        child.play(mv);
        assert_eq!(ours.gives_check(mv), child.in_check(), "{mv} in {fen}");
        // The key foretold is the child's, but for the moves that change more
        // than pieces' squares.
        if !mv.is_castling()
            && !mv.is_en_passant()
            && mv.promotion().is_none()
            && ours.castling_rights() == child.castling_rights()
            && (ours.en_passant(), child.en_passant()) == (None, None)
        {
            assert_eq!(ours.likely_key_after(mv), child.key(), "{mv} in {fen}");
        }
    }
    assert_eq!(
        parse(&fen, mode).as_ref(),
        Ok(ours),
        "{fen} does not round-trip"
    );

    coverage.positions += 1;
    if ours.in_check() {
        coverage.in_check += 1;
        if ours.checkers().more_than_one() {
            coverage.double_check += 1;
        }
        if legal.is_empty() {
            coverage.checkmate += 1;
        }
    } else if legal.is_empty() {
        coverage.stalemate += 1;
    }
    if legal.iter().any(|mv| mv.is_en_passant()) {
        coverage.en_passant_available += 1;
    }
    if legal.iter().any(|mv| mv.is_castling()) {
        coverage.castling_available += 1;
    }
    for mv in legal.iter().filter(|mv| mv.is_castling()) {
        let [king, rook] = mv.castled();
        coverage.king_stays += u64::from(king == mv.from());
        coverage.king_on_rooks_square += u64::from(king == mv.to());
        coverage.rook_on_kings_square += u64::from(rook == mv.from());
    }
    if legal.iter().any(|mv| mv.promotion().is_some()) {
        coverage.promotion_available += 1;
    }
    our_moves
}
