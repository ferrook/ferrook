// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The Syzygy tablebases the search consults, chosen with the UCI option
//! SyzygyPath, and the scores their results become.
//!
//! A position the tables know is won, drawn or lost. A win scores [`WIN`],
//! above any evaluation and below every mate score, so the search prefers
//! a mate it can see to a tablebase win, and a tablebase win to anything
//! else. With the fifty-move rule (the Syzygy50MoveRule option, on by
//! default), a cursed win or a blessed loss is a draw, nudged one
//! centipawn towards the side that would win without the rule.

use std::sync::{Arc, RwLock};

use ferrook_core::syzygy::{Tablebases, Wdl};

use crate::eval::Score;
use crate::search::MATE_BOUND;

/// The score of a tablebase win, from the winner's point of view.
pub const WIN: Score = 30_000;
const _: () = assert!(WIN < MATE_BOUND);

/// The tables later searches consult, if any were found.
static CHOSEN: RwLock<Option<Arc<Tablebases>>> = RwLock::new(None);

/// The tables a search starts with; it keeps them to its end.
pub fn current() -> Option<Arc<Tablebases>> {
    CHOSEN
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Opens the tables in `paths` (the SyzygyPath option: directories
/// separated by `:`, or by `;` on Windows; empty or `<empty>` for none) for
/// later searches, and says what was found.
pub fn choose(paths: &str) -> String {
    let tablebases = Tablebases::open(paths);
    let found = tablebases.wdl_files();
    let message = if found == 0 {
        "no Syzygy tables found".to_string()
    } else {
        format!(
            "found {found} WDL and {} DTZ Syzygy tables, up to {} pieces",
            tablebases.dtz_files(),
            tablebases.max_pieces()
        )
    };
    *CHOSEN
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) =
        (found > 0).then(|| Arc::new(tablebases));
    message
}

/// A root move's score from the tables' ranking (see
/// [`ferrook_core::syzygy::RootMove`]) as Ferrook reports it: a win or a
/// loss as [`WIN`] or its negation, a cursed win, a blessed loss or a draw
/// as the few centipawns the ranking gives it.
pub fn root_score(tables: i32) -> Score {
    if tables >= ferrook_core::syzygy::ROOT_WIN {
        WIN
    } else if tables <= -ferrook_core::syzygy::ROOT_WIN {
        -WIN
    } else {
        tables as Score
    }
}

/// The score of `wdl`, for the side to move, with or without the fifty-move
/// rule.
pub fn score(wdl: Wdl, rule50: bool) -> Score {
    match wdl {
        Wdl::Win => WIN,
        Wdl::Loss => -WIN,
        Wdl::CursedWin if rule50 => 1,
        Wdl::CursedWin => WIN,
        Wdl::BlessedLoss if rule50 => -1,
        Wdl::BlessedLoss => -WIN,
        Wdl::Draw => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_follow_the_fifty_move_rule() {
        assert_eq!(score(Wdl::Win, true), WIN);
        assert_eq!(score(Wdl::Loss, false), -WIN);
        assert_eq!(score(Wdl::CursedWin, true), 1);
        assert_eq!(score(Wdl::CursedWin, false), WIN);
        assert_eq!(score(Wdl::BlessedLoss, true), -1);
        assert_eq!(score(Wdl::BlessedLoss, false), -WIN);
        assert_eq!(score(Wdl::Draw, true), 0);
    }
}
