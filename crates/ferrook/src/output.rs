// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Printing for whoever runs the engine.

use std::fmt::Arguments;
use std::io::{ErrorKind, Write, stdout};

/// Prints a line as `println!` does, but ends the program quietly once
/// nobody reads its output any more: a GUI that has gone wants no crash
/// report from the engine it left behind in the middle of a search.
macro_rules! say {
    ($($text:tt)*) => {
        $crate::output::line(format_args!($($text)*))
    };
}
pub(crate) use say;

pub(crate) fn line(text: Arguments) {
    match writeln!(stdout().lock(), "{text}") {
        Err(error) if error.kind() == ErrorKind::BrokenPipe => std::process::exit(0),
        printed => printed.expect("the standard output takes what is printed"),
    }
}
