// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The rules of chess for the Ferrook engine.
//!
//! This crate is to hold the board: bitboards and attack tables, legal move
//! generation, make and unmake, Zobrist keys, FEN and perft, with no
//! allocation on hot paths. None of it is written yet.
