<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="Ferrook logo" width="120">
  </picture>
</p>

<h1 align="center">Ferrook</h1>

<p align="center">A UCI chess engine, written in Rust.</p>

The name joins *ferrum*, Latin for iron, and *rook*.

Status: version 0.4.2. Ferrook plays chess over UCI. It evaluates positions with a neural network of the NNUE kind: 768 inputs per side in four king buckets (each side's king picks a set of inputs by its square, the board mirrored when it stands on files e–h), 512 hidden units per side, the first 128 of which also take threat inputs (one for each piece that attacks another, by the two pieces and their squares) and inputs for pairs of pawns on the same or neighbouring files, and eight output buckets chosen by the number of pieces. It searches with a principal-variation search that uses null-move pruning, late-move reductions, singular extensions, ProbCut and other pruning techniques, orders moves by histories of what has worked elsewhere, has its parameters tuned by SPSA, and runs on as many threads as it is given (Lazy SMP). Given Syzygy endgame tablebases (the WDL and DTZ files), it keeps the result they give in the endgames they cover, under the fifty-move rule; this is tested with the 3-, 4- and 5-piece tables. Each of these refinements, and each new network, was kept only after a test of games found that it made the engine stronger.

## Networks

Ferrook trains its networks itself, with [bullet](https://github.com/jw1912/bullet), in two lineages:
- The **fast lineage** learns from public Leela Chess Zero training data. The network built into the engine is one of these. It contains information from the Leela Chess Zero training data, which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
- The **clean lineage** learns only from Ferrook's own games and searches, played from random openings and from positions of public-domain Lichess games. Its latest network is `crates/ferrook/networks/clean.bin`, which `EvalFile` loads.

[crates/ferrook/networks/README.md](crates/ferrook/networks/README.md) records each network's data, training and test results; [trainer/README.md](trainer/README.md) describes how the data is made and the networks are trained.

## Downloads

Each [release](https://github.com/ferrook/ferrook/releases) has ready-made engines for Windows and Linux on x86-64, at several CPU levels, and for 64-bit Arm on Linux and macOS; its notes say which build suits which CPU. `cargo install ferrook` builds the engine from [crates.io](https://crates.io/crates/ferrook) instead, downloading its network from the release on the way (with `curl` or `wget`; to build offline, give the full path of the release's `ferrook-<version>-default.bin` in the environment variable `FERROOK_NETWORK`); add `RUSTFLAGS="-C target-cpu=native"` for your CPU's full speed.

## Building

Ferrook builds with the Rust toolchain pinned in `rust-toolchain.toml`:

```
cargo build --release
```

The engine is `target/release/ferrook`; point a UCI chess GUI at it. Its UCI options are `Hash` (MiB, default 16), `Threads` (1–256), `Move Overhead` (milliseconds kept back on each move, default 5), `EvalFile` (another network file), and for Syzygy tablebases `SyzygyPath` (their directories, separated by `:`, or `;` on Windows), `SyzygyProbeLimit` (the most pieces to probe, default 7), `SyzygyProbeDepth` (the least depth to probe at that limit, default 1) and `Syzygy50MoveRule` (whether the fifty-move rule counts, default true). A score of 1.00 means that the side to move wins every second game from there, by Ferrook's own games; `UCI_ShowWDL` (default false) adds how many games of a thousand it wins, draws and loses. A few commands help development:
- `ferrook bench` searches a fixed set of positions and prints the node count, which identifies the search and the network, and the speed.
- `ferrook perft <depth> [<fen>]` counts the legal move sequences of a given length from a position.
- `ferrook eval [<fen>]` prints the network's evaluation of a position, for the side to move.
- `ferrook datagen` plays the engine against itself to make training data (see `trainer/README.md`).

## Testing changes

A change that alters how the engine plays is kept only if it passes a test of games: `tools/sprt.py` plays two commits against each other with fastchess until a sequential probability ratio test decides. `tools/spsa.py` tunes the search's parameters. `tools/README.md` explains both.

## Credits

Ferrook's code is written from published descriptions, mostly the pages of the [Chess Programming Wiki](https://www.chessprogramming.org/) and the papers they cite. The commit that adds a technique names where its idea came from. One part is ported instead: the Syzygy tablebase probing in `crates/ferrook-core/src/syzygy/` is a port to Rust of [Fathom](https://github.com/jdart1/Fathom) (MIT licence; by Ronald de Man, basil00 and Jon Dart), whose notice those files keep. The search's use of the tables follows the usual form, best known from Stockfish (Viridithas and Reckless have it too): a win or a loss from the tables bounds the node's score, the result is stored six plies deeper than the node, a position with exactly the probe limit's number of pieces is probed only from the probe depth on, and the options take Stockfish's names, defaults and ranges, as GUIs expect. When the tables have ranked the root's moves, Ferrook also stops probing in the search and reports the tables' score for the root instead of the search's unless the search has found a mate, as Stockfish does (Reckless does both too).

Some ideas came from other programs, through reports written in prose by a reader who studied their source, so that Ferrook's code was never written from theirs. The programs were the engines Stockfish, Ethereal, Weiss, Reckless, Viridithas, Stormphrax, Carp, PlentyChess and Caissa, the move-generation library cozy-chess, Stockfish's trainer nnue-pytorch, and the testing tools OpenBench and fastchess. The threat inputs began in Monty, the pawn-pair inputs in Pawnocchio and, as far as we know, sets of inputs by the enemy's queen in Starzix; the correction history began in Caissa, and its tables for the pieces other than pawns in Starzix, as the Chess Programming Wiki records. One commit does not say so: ProbCut's modern form, with a quiescence search before the shallower search and a check of the transposition table, came from the report on Stockfish, Ethereal, Weiss, Reckless and Viridithas, though its commit credits only the Chess Programming Wiki and Buro. Its depths, and the depth at which aspiration windows start, match earlier versions of Stockfish.

Ferrook relies on others' tools as well: [bullet](https://github.com/jw1912/bullet) trains its networks, [shakmaty](https://github.com/niklasf/shakmaty) checks its move generation in the tests, and [fastchess](https://github.com/Disservin/fastchess) plays its test matches. The trainer follows bullet's examples (MIT licence; by Jamie Whiting), the advanced one, Pawnocchio's recipe, for the threat inputs' int8 weights, and its filter of binpack positions keeps the conditions of bullet's simple example; the engine reads king and output buckets as bullet defines them, its layer stacks compute with Stockfish's integer scales, and its accumulator cache is the "Finny tables" of Cosmo Bobak's article.

## License

Ferrook is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE) for the full text.

The Linux engines of a release also contain the [GNU C Library](https://sourceware.org/glibc/), linked statically, which is free software under the GNU Lesser General Public License, version 2.1 or later.
