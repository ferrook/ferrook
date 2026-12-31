// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Tests of Syzygy probing.
//!
//! Those that need table files run only when the environment variable
//! `FERROOK_SYZYGY_PATH` names directories that hold them, in the form of
//! the UCI option `SyzygyPath`; CI has no tables, so there they pass
//! without checking anything. The comparison with python-chess also needs
//! `FERROOK_SYZYGY_EXPECTED`: a file of lines `fen;wdl;dtz;tag` that
//! python-chess's `probe_wdl` and `probe_dtz` produced (the scripts that
//! write it are kept with the tables, outside the repository). The DTZ field
//! is `-` where a table that its value needs was missing: then only the WDL
//! value counts. Lines tagged `root` are followed by `child` lines for the
//! position after each legal move, from which the expected root ranks follow.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::{env, fs, thread};

use super::*;
use crate::moves::Move;

/// The tables in `FERROOK_SYZYGY_PATH`, if it is set.
fn tables() -> Option<Tablebases> {
    let Ok(paths) = env::var("FERROOK_SYZYGY_PATH") else {
        eprintln!("skipped: FERROOK_SYZYGY_PATH is not set");
        return None;
    };
    let tables = Tablebases::open(&paths);
    assert!(
        tables.max_pieces() >= 3,
        "FERROOK_SYZYGY_PATH={paths} holds no tables"
    );
    Some(tables)
}

fn position(fen: &str) -> Position {
    Position::from_fen(fen).unwrap_or_else(|error| panic!("{fen}: {error}"))
}

fn after(position: &Position, mv: Move) -> Position {
    let mut next = position.clone();
    next.play(mv);
    next
}

/// The table name of a position's material, such as `KQvKR`, the side
/// with more or stronger pieces first, as the tables are named; `names`
/// holds every table name.
fn material_name(position: &Position, names: &HashSet<String>) -> String {
    let side = |color: Color| -> String {
        let mut name = String::from("K");
        for kind in [
            PieceKind::Queen,
            PieceKind::Rook,
            PieceKind::Bishop,
            PieceKind::Knight,
            PieceKind::Pawn,
        ] {
            for _ in 0..position.pieces(color, kind).count() {
                name.push(kind.letter().to_ascii_uppercase());
            }
        }
        name
    };
    let (white, black) = (side(Color::White), side(Color::Black));
    let white_first = format!("{white}v{black}");
    if names.contains(&white_first) {
        white_first
    } else {
        format!("{black}v{white}")
    }
}

#[test]
fn tablebases_can_be_shared_between_threads() {
    fn shareable<T: Send + Sync>() {}
    shareable::<Tablebases>();
}

#[test]
fn wdl_values_are_fathoms() {
    let all = [
        Wdl::Loss,
        Wdl::BlessedLoss,
        Wdl::Draw,
        Wdl::CursedWin,
        Wdl::Win,
    ];
    assert_eq!(all.map(Wdl::value), [-2, -1, 0, 1, 2]);
    for wdl in all {
        assert_eq!(Wdl::from_value(wdl.value()), Some(wdl));
    }
    assert!(all.is_sorted());
    assert_eq!(Wdl::from_value(3), None);
}

#[test]
fn table_names_are_fathoms() {
    let names = table_names();
    let count = |pieces: usize| names.iter().filter(|name| name.len() - 1 == pieces).count();
    assert_eq!([3, 4, 5, 6, 7].map(count), [5, 30, 110, 365, 1001]);
    for name in [
        "KQvK", "KPvKP", "KQRvKR", "KRPvKR", "KBNNvKQ", "KPPPvKPP", "KQRBNvK",
    ] {
        assert!(names.iter().any(|n| n == name), "{name}");
    }
    for name in ["KvKQ", "KRvKQ", "KRQvK", "KPvKPP"] {
        assert!(!names.iter().any(|n| n == name), "{name}");
    }
    // Each material appears once, whichever side has the pieces.
    let mut seen = HashSet::new();
    for name in &names {
        let (first, second) = name.split_at(name.find('v').unwrap());
        let counts = [side_counts(first), side_counts(&second[1..])];
        assert!(seen.insert(material_key(&counts)), "{name}");
        let mirrored = material_key(&[counts[1], counts[0]]);
        assert!(
            mirrored == material_key(&counts) || seen.insert(mirrored),
            "{name}"
        );
    }
}

#[test]
fn layouts_follow_fathom() {
    let layout_of = |name: &str| {
        let (first, second) = name.split_at(name.find('v').unwrap());
        layout(
            &[side_counts(first), side_counts(&second[1..])],
            name.len() - 1,
        )
    };
    let pieces = |num, kk_enc| Layout {
        num,
        pawns: [0, 0],
        kk_enc,
    };
    let pawns = |num, pawns| Layout {
        num,
        pawns,
        kk_enc: false,
    };
    assert_eq!(layout_of("KQvK"), pieces(3, false));
    assert_eq!(layout_of("KQQvK"), pieces(4, true));
    assert_eq!(layout_of("KRRvKBB"), pieces(6, true));
    assert_eq!(layout_of("KRRvKB"), pieces(5, false));
    assert_eq!(layout_of("KPvK"), pawns(3, [1, 0]));
    assert_eq!(layout_of("KQvKP"), pawns(4, [1, 0]));
    assert_eq!(layout_of("KPvKP"), pawns(4, [1, 1]));
    assert_eq!(layout_of("KPPvKP"), pawns(5, [1, 2]));
    assert_eq!(layout_of("KPvKPP"), pawns(5, [1, 2]));
}

#[test]
fn no_directory_means_no_tables() {
    let mut lists = vec!["", "<empty>"];
    if !cfg!(miri) {
        lists.push("/nonexistent/ferrook/syzygy");
    }
    let queen = position("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    for paths in lists {
        let tables = Tablebases::open(paths);
        assert_eq!(
            (tables.max_pieces(), tables.wdl_files(), tables.dtz_files()),
            (0, 0, 0)
        );
        assert_eq!(tables.probe_wdl(&queen), None);
        assert_eq!(tables.probe_dtz(&queen), None);
        assert_eq!(tables.root_probe_dtz(&queen, false, true), None);
        assert_eq!(tables.root_probe_wdl(&queen, true), None);
    }
}

#[test]
fn known_positions() {
    let Some(tables) = tables() else { return };
    // Values from python-chess 2.0.0.
    for (fen, wdl, dtz) in [
        ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", Wdl::Win, 15),
        ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", Wdl::Win, 9),
        ("8/8/8/3k4/8/8/2B5/1KN5 w - - 0 1", Wdl::Win, 58),
        ("8/8/8/8/8/8/1Q6/k1K5 b - - 0 1", Wdl::Loss, -1),
        ("8/8/4k3/8/8/8/4PP2/4K3 b - - 0 1", Wdl::Loss, -2),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", Wdl::Draw, 0),
        // Mate in one by a piece that does not capture.
        ("k7/8/1K6/8/8/8/8/6Q1 w - - 0 1", Wdl::Win, 1),
        ("k7/8/1K6/8/8/8/8/7R w - - 0 1", Wdl::Win, 1),
        ("7k/8/6K1/8/8/8/8/R7 w - - 0 1", Wdl::Win, 1),
    ] {
        let position = position(fen);
        assert_eq!(tables.probe_wdl(&position), Some(wdl), "{fen}");
        assert_eq!(tables.probe_dtz(&position), Some(dtz), "{fen}");
    }
}

#[test]
fn positions_outside_the_tables_give_none() {
    let Some(tables) = tables() else { return };
    let with_castling = position("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1");
    assert_eq!(tables.probe_wdl(&with_castling), None);
    assert_eq!(tables.probe_dtz(&with_castling), None);
    assert_eq!(tables.root_probe_dtz(&with_castling, false, true), None);
    assert_eq!(tables.root_probe_wdl(&with_castling, true), None);
    let without = position("4k3/8/8/8/8/8/8/R3K3 w - - 0 1");
    assert_eq!(tables.probe_wdl(&without), Some(Wdl::Win));

    let crowded = Position::startpos();
    assert_eq!(tables.probe_wdl(&crowded), None);
    assert_eq!(tables.probe_dtz(&crowded), None);
    assert_eq!(tables.root_probe_dtz(&crowded, false, true), None);
    assert_eq!(tables.root_probe_wdl(&crowded, true), None);
}

/// A directory with only the files named, copied from the tables in
/// `FERROOK_SYZYGY_PATH`.
fn directory_with(tables: &str, files: &[&str], tag: &str) -> std::path::PathBuf {
    let directory = env::temp_dir().join(format!("ferrook-syzygy-{}-{tag}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    for name in files {
        let source = file::find(&file::directories(tables), name).expect(name);
        fs::copy(source, directory.join(name)).unwrap();
    }
    directory
}

#[test]
fn missing_tables_give_none() {
    let Ok(paths) = env::var("FERROOK_SYZYGY_PATH") else {
        eprintln!("skipped: FERROOK_SYZYGY_PATH is not set");
        return;
    };
    let directory = directory_with(&paths, &["KQvK.rtbw", "KRvK.rtbw", "KRvK.rtbz"], "missing");
    let tables = Tablebases::open(directory.to_str().unwrap());
    assert_eq!(
        (tables.max_pieces(), tables.wdl_files(), tables.dtz_files()),
        (3, 2, 1)
    );
    // KQvK has no DTZ table; KBvK has none at all.
    let queen = position("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    assert_eq!(tables.probe_wdl(&queen), Some(Wdl::Win));
    assert_eq!(tables.probe_dtz(&queen), None);
    assert_eq!(tables.root_probe_dtz(&queen, false, true), None);
    assert!(tables.root_probe_wdl(&queen, true).is_some());
    let rook = position("4k3/8/8/8/8/8/8/3RK3 w - - 0 1");
    // python-chess 2.0.0 gives 23.
    assert_eq!(tables.probe_dtz(&rook), Some(23));
    let bishop = position("4k3/8/8/8/8/8/8/3BK3 w - - 0 1");
    assert_eq!(tables.probe_wdl(&bishop), None);
    // The black king can take the queen, which leaves king against king,
    // a draw that needs no table.
    let capture = position("8/8/8/8/8/8/3Q4/3k1K2 b - - 0 1");
    assert_eq!(tables.probe_wdl(&capture), Some(Wdl::Draw));
    // A table that is not a table file is not used, the first time or
    // later.
    fs::write(directory.join("KRvK.rtbw"), [0u8; 80]).unwrap();
    let broken = Tablebases::open(directory.to_str().unwrap());
    assert_eq!(broken.wdl_files(), 2);
    assert_eq!(broken.probe_wdl(&rook), None);
    assert_eq!(broken.probe_wdl(&rook), None);
    drop((tables, broken));
    fs::remove_dir_all(directory).unwrap();
}

#[test]
fn every_table_found_opens() {
    let Some(tables) = tables() else { return };
    let paths = env::var("FERROOK_SYZYGY_PATH").unwrap();
    for read_whole in [file::READ_WHOLE, 0] {
        let tables = Tablebases::open_reading_whole(&paths, read_whole);
        for entry in &tables.entries {
            let wdl = entry.table(Kind::Wdl, read_whole);
            assert!(wdl.is_some(), "{:?}", entry.wdl_path);
            if let Some(path) = &entry.dtz_path {
                assert!(entry.table(Kind::Dtz, read_whole).is_some(), "{path:?}");
            }
        }
    }
    println!(
        "opened {} WDL and {} DTZ files",
        tables.wdl_files(),
        tables.dtz_files()
    );
}

#[test]
fn probes_agree_across_threads() {
    let Some(reference) = tables() else { return };
    let paths = env::var("FERROOK_SYZYGY_PATH").unwrap();
    let fens = [
        "4k3/8/8/8/8/8/8/3QK3 w - - 0 1",
        "8/8/8/3k4/8/8/2B5/1KN5 w - - 0 1",
        "8/8/4k3/8/8/8/4PP2/4K3 b - - 0 1",
        "8/2k5/8/3pP3/8/8/8/6K1 w - d6 0 1",
        "8/8/1k6/8/8/1K6/1P6/8 w - - 0 1",
        "7k/8/8/8/2r5/8/1K1q4/8 w - - 0 1",
        "8/8/8/8/3kp3/8/8/R3K3 w - - 0 1",
    ];
    let positions: Vec<Position> = fens.iter().map(|fen| position(fen)).collect();
    let expected: Vec<_> = positions
        .iter()
        .map(|p| (reference.probe_wdl(p), reference.probe_dtz(p)))
        .collect();
    // A fresh set, so that the threads race to open each table, reading
    // the files block by block at the same time.
    let fresh = Tablebases::open_reading_whole(&paths, 0);
    thread::scope(|scope| {
        for offset in 0..8 {
            let (fresh, positions, expected) = (&fresh, &positions, &expected);
            scope.spawn(move || {
                for round in 0..positions.len() {
                    let i = (round + offset) % positions.len();
                    let p = &positions[i];
                    assert_eq!((fresh.probe_wdl(p), fresh.probe_dtz(p)), expected[i]);
                }
            });
        }
    });
}

/// One line of the file of expected values.
struct Expected {
    fen: String,
    wdl: i32,
    dtz: Option<i32>,
    tag: String,
}

/// The lines of `FERROOK_SYZYGY_EXPECTED`, if it is set.
fn expected() -> Option<Vec<Expected>> {
    let Ok(path) = env::var("FERROOK_SYZYGY_EXPECTED") else {
        eprintln!("skipped: FERROOK_SYZYGY_EXPECTED is not set");
        return None;
    };
    let text = fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"));
    let lines = text
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
        .map(|line| {
            let fields: Vec<&str> = line.split(';').collect();
            assert_eq!(fields.len(), 4, "{line}");
            Expected {
                fen: fields[0].to_string(),
                wdl: fields[1].parse().expect(line),
                dtz: (fields[2] != "-").then(|| fields[2].parse().expect(line)),
                tag: fields[3].to_string(),
            }
        })
        .collect();
    Some(lines)
}

/// The first four fields of a FEN: what a position is, without its
/// counters.
fn without_counters(fen: &str) -> String {
    fen.split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

/// Compares the probes of `tables` with python-chess's values on every
/// `step`th line of `expected`, prints the counts per material, and returns
/// the mismatches.
fn compare(tables: &Tablebases, expected: &[Expected], step: usize) -> Vec<String> {
    // Per material: positions, WDL mismatches, DTZ mismatches.
    let mut counts: BTreeMap<String, [usize; 3]> = BTreeMap::new();
    let mut by_tag: BTreeMap<&str, usize> = BTreeMap::new();
    let mut mismatches = Vec::new();
    let names: HashSet<String> = table_names().into_iter().collect();
    for line in expected.iter().step_by(step) {
        let position = position(&line.fen);
        let wdl = tables.probe_wdl(&position).map(Wdl::value);
        let dtz = tables.probe_dtz(&position);
        let count = counts.entry(material_name(&position, &names)).or_default();
        count[0] += 1;
        *by_tag.entry(&line.tag).or_default() += 1;
        if wdl != Some(line.wdl) {
            count[1] += 1;
        }
        let dtz_differs = line.dtz.is_some() && dtz != line.dtz;
        if dtz_differs {
            count[2] += 1;
        }
        if wdl != Some(line.wdl) || dtz_differs {
            mismatches.push(format!(
                "{} ({}): WDL {:?}, DTZ {:?}; python-chess {}, {:?}",
                line.fen, line.tag, wdl, dtz, line.wdl, line.dtz
            ));
        }
    }
    println!("material   positions  WDL mismatches  DTZ mismatches");
    for (name, [positions, wdl, dtz]) in &counts {
        println!("{name:10} {positions:9} {wdl:15} {dtz:15}");
    }
    println!("by tag: {by_tag:?}");
    let total: usize = counts.values().map(|count| count[0]).sum();
    println!("{total} positions, {} with a mismatch", mismatches.len());
    mismatches
}

#[test]
fn agrees_with_python_chess() {
    let Some(tables) = tables() else { return };
    let Some(expected) = expected() else { return };
    let paths = env::var("FERROOK_SYZYGY_PATH").unwrap();
    // Debug builds check one line in ten (the root positions' children
    // included); `--release` checks all.
    let step = if cfg!(debug_assertions) { 10 } else { 1 };
    println!("Files read whole:");
    let mut mismatches = compare(&tables, &expected, step);
    // Files of more than 1 MiB, such as most of the 5-piece ones, are read
    // block by block: read the small ones that way too.
    println!("Files read block by block:");
    let by_blocks = Tablebases::open_reading_whole(&paths, 0);
    mismatches.extend(compare(&by_blocks, &expected, step));
    assert!(
        mismatches.is_empty(),
        "{} mismatches:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

/// The ranks and scores `root_probe_dtz` should give, from python-chess's
/// values of the positions after each move, by the rules in its
/// documentation.
fn expected_dtz_ranks(
    root: &Position,
    children: &HashMap<String, (i32, i32)>,
    has_repeated: bool,
    use_rule50: bool,
) -> Vec<(Move, i32, i32)> {
    let cnt50 = i32::from(root.halfmove_clock());
    let bound = if use_rule50 { 900 } else { 1 };
    let mut ranks = Vec::new();
    for &mv in root.legal_moves().iter() {
        let next = after(root, mv);
        let (wdl, dtz) = children[&without_counters(&next.to_fen())];
        let pawn = root.piece_at(mv.from()).unwrap().kind() == PieceKind::Pawn;
        let mut v = if mv.is_capture() || pawn {
            [1, 101, 0, -101, -1][(wdl + 2) as usize]
        } else {
            -dtz + (-dtz).signum()
        };
        if v == 2 && next.in_check() && next.legal_moves().is_empty() {
            v = 1;
        }
        let rank = match v {
            v if v > 0 && v + cnt50 <= 99 && !has_repeated => 1000,
            v if v > 0 => 1000 - (v + cnt50),
            v if v < 0 && -2 * v + cnt50 < 100 => -1000,
            v if v < 0 => -1000 + (-v + cnt50),
            _ => 0,
        };
        let score = if rank >= bound {
            31_744
        } else if rank > 0 {
            (rank - 800).max(3) / 2
        } else if rank == 0 {
            0
        } else if rank > -bound {
            (rank + 800).min(-3) / 2
        } else {
            -31_744
        };
        ranks.push((mv, rank, score));
    }
    ranks
}

#[test]
fn root_ranks_agree_with_python_chess() {
    let Some(tables) = tables() else { return };
    let Some(expected) = expected() else { return };
    let values: HashMap<String, (i32, i32)> = expected
        .iter()
        .filter_map(|line| Some((without_counters(&line.fen), (line.wdl, line.dtz?))))
        .collect();
    let roots: Vec<&Expected> = expected.iter().filter(|line| line.tag == "root").collect();
    // Debug builds check one root in eight.
    let step = if cfg!(debug_assertions) { 8 } else { 1 };
    let mut checked = 0;
    for root in roots.into_iter().step_by(step) {
        // The counter changes the ranks but not python-chess's values.
        for cnt50 in [0, 30, 60, 95] {
            let fields: Vec<&str> = root.fen.split_whitespace().collect();
            let fen = format!("{} {cnt50} {}", fields[..4].join(" "), fields[5]);
            let root_position = position(&fen);
            for (has_repeated, use_rule50) in [(false, true), (true, true), (false, false)] {
                let ranked = tables
                    .root_probe_dtz(&root_position, has_repeated, use_rule50)
                    .unwrap_or_else(|| panic!("{fen}: no DTZ ranking"));
                let got: Vec<_> = ranked.iter().map(|m| (m.mv, m.rank, m.score)).collect();
                let want = expected_dtz_ranks(&root_position, &values, has_repeated, use_rule50);
                assert_eq!(
                    got, want,
                    "{fen}, repeated {has_repeated}, rule50 {use_rule50}"
                );
            }
            for use_rule50 in [true, false] {
                let ranked = tables
                    .root_probe_wdl(&root_position, use_rule50)
                    .unwrap_or_else(|| panic!("{fen}: no WDL ranking"));
                for m in ranked {
                    let (wdl, _) = values[&without_counters(&after(&root_position, m.mv).to_fen())];
                    let mut v = -wdl;
                    if !use_rule50 {
                        v = 2 * v.signum();
                    }
                    let index = (v + 2) as usize;
                    let want = (
                        [-1000, -899, 0, 899, 1000][index],
                        [-31_744, -2, 0, 2, 31_744][index],
                    );
                    assert_eq!((m.rank, m.score), want, "{fen} {}", m.mv);
                }
            }
            checked += 1;
        }
    }
    println!("checked the root ranks of {checked} positions");
    assert!(checked > 0);
}
