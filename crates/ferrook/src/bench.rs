// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `ferrook bench`: a deterministic node count that identifies the search.
//!
//! The last line printed has the form `<nodes> nodes <nps> nps`, which is
//! what OpenBench parses. The node count must be identical on every machine;
//! CI checks that x86-64 and arm64 agree. The speed varies and is not
//! compared.
//!
//! Placeholder: there is no search yet, so the benchmark searches nothing and
//! reports zero nodes.

/// Runs the benchmark and prints its signature line.
pub fn run() {
    let nodes: u64 = 0;
    let nps: u64 = 0;
    println!("{nodes} nodes {nps} nps");
}
