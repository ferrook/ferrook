// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The order in which a column, the weights of one threat or pawn-pair input,
//! lies in memory. With AVX2 and AVX-512 `simd::accumulate` interleaves the
//! bytes of two columns, which the processor does within each 16-byte lane of
//! a register. In this order the sums come out in the order of the units.
//!
//! Network files have the units' own order, and `nnue.rs` changes it. But the
//! build script stores the built-in network in the order for the CPUs that the
//! engine will most likely run on, so that engines can share it (see
//! `shared.rs`).

/// How many columns a network with threat inputs has.
pub const COLUMNS: usize = 64_368;
/// The header byte that says for how many lanes the columns are ordered: 0,
/// in every file, stands for 1, the units' own order.
pub const LANES: usize = 62;

/// Where in a column the weights of the eight units from `8 * eight` on lie,
/// counted in eights, too, for registers of so many `lanes`.
pub const fn place_of(eight: usize, lanes: usize) -> usize {
    let (register, eight) = (eight / (2 * lanes), eight % (2 * lanes));
    2 * (lanes * register + eight % lanes) + eight / lanes
}

/// Orders the columns of `network`, a network file as `nnue.rs` describes it,
/// for so many `lanes`, if they feed all hidden units. (Those that feed only the
/// first ones are copied in any case.)
pub fn reorder(network: &mut [u8], lanes: usize) {
    if network.len() < 64 || !network.starts_with(b"FRKN") || lanes == 1 {
        return;
    }
    let word = |at: usize| usize::from(u16::from_le_bytes([network[at], network[at + 1]]));
    let (buckets, threats, hidden, fed) = (word(6), network[41], word(42), word(56));
    if threats == 0 || fed != 0 || network[LANES] != 0 || !hidden.is_multiple_of(16 * lanes) {
        return;
    }
    network[LANES] = lanes as u8;
    let columns = &mut network[64 + 2 * 768 * buckets * hidden..];
    for column in columns.chunks_exact_mut(hidden).take(COLUMNS) {
        let own = column.to_vec();
        let places = column.as_chunks_mut::<8>().0;
        for (eight, &weights) in own.as_chunks::<8>().0.iter().enumerate() {
            places[place_of(eight, lanes)] = weights;
        }
    }
}
