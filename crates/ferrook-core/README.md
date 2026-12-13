# ferrook-core

The chess rules of [Ferrook](https://github.com/ferrook/ferrook), a UCI chess engine written in Rust: bitboards, sliding-piece attacks by magic bitboards (and PEXT on CPUs with BMI2), FEN, Zobrist keys, legal move generation with copy-make, perft, the record format of Ferrook's self-play games, and probing of Syzygy endgame tablebases (a port of Fathom, MIT licence).

Move generation matches all 44 counts of the Chess Programming Wiki's perft suite, agrees with an independent implementation over a million random positions, and its slider lookups are proved equal to ray-walking for every square and occupancy with Kani.

Licensed under the GNU General Public License, version 3 or later.
