<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="Ferrook logo" width="120">
  </picture>
</p>

<h1 align="center">Ferrook</h1>

<p align="center">A UCI chess engine, written in Rust.</p>

The name joins *ferrum*, Latin for iron, and *rook*.

Status: version 0.5.1. Ferrook plays chess over UCI, Chess960 (Fischer random chess) included.

- **Evaluation.** A neural network of the NNUE kind evaluates positions. Each side sees the pieces from its own point of view, through one of 96 sets of 768 inputs that its king's square and the opponent's heaviest piece pick, with the board mirrored when the king stands on files e–h. These inputs feed 512 hidden units per side, and so do threat inputs, one for each piece that attacks another, and inputs for pairs of pawns on the same or neighbouring files. The products of paired units go through one of eight stacks of small layers, chosen by the number of pieces. Games of Chess960 have eight stacks of their own, which learned from such games.
- **Search.** A principal-variation search uses null-move pruning, late-move reductions, singular extensions, ProbCut and other pruning techniques. It orders moves by histories of what has worked elsewhere, and corrects its evaluations by what searches found in similar positions. Its parameters are set by what they gain in games against itself. It runs on as many threads as it is given (Lazy SMP).
- **Endgames.** Given Syzygy endgame tablebases (the WDL and DTZ files), Ferrook keeps the result they give in the endgames they cover, under the fifty-move rule. This is tested with the 3-, 4- and 5-piece tables.

A change to the search or a new network is kept only after games have shown the engine to be stronger with it. Small changes are tested together, in groups.

## Networks

Ferrook trains its networks itself, with [bullet](https://github.com/jw1912/bullet), in two lineages:
- The **fast lineage** learns from public Leela Chess Zero training data. The network built into the engine is one of these. It contains information from the Leela Chess Zero training data, which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
- The **clean lineage** learns only from Ferrook's own games and searches, played from random openings and from positions of public-domain Lichess games. Its latest network is `crates/ferrook/networks/clean.bin`, which `EvalFile` loads.

[crates/ferrook/networks/README.md](crates/ferrook/networks/README.md) records each network's data, training and test results; [trainer/README.md](trainer/README.md) describes how the data is made and the networks are trained.

## Downloads

Each [release](https://github.com/ferrook/ferrook/releases) has ready-made engines for Windows and Linux on x86-64, at four CPU levels, and for 64-bit Arm on Linux and macOS:

| Name ends in | For |
|---|---|
| `bmi2` | Intel Core and Xeon CPUs since Haswell (2013) and AMD CPUs since Zen 3 (2020): the usual choice |
| `avx2` | AMD CPUs before Zen 3, which have AVX2, but a slow PEXT instruction |
| `avx512` | CPUs with AVX-512, such as AMD's since Zen 4 (2022); little faster there than `bmi2`, which runs there, too |
| `v2` | every x86-64 CPU since about 2009; it uses AVX2 for the network where the CPU has it, so it is a safe choice |
| `arm64` | 64-bit Arm CPUs, with the dot product of bytes where they have it |

All of them search the same positions to the same depth. `cargo install ferrook` builds the engine from [crates.io](https://crates.io/crates/ferrook) instead, downloading its network from the release on the way (with `curl` or `wget`; to build offline, give the full path of the release's `ferrook-<version>-default.bin` in the environment variable `FERROOK_NETWORK`); add `RUSTFLAGS="-C target-cpu=native"` for your CPU's full speed.

## Building

Ferrook builds with the Rust toolchain pinned in `rust-toolchain.toml`:

```
cargo build --release
```

The engine is `target/release/ferrook`; point a UCI chess GUI at it. Its UCI options are `Hash` (MiB, default 16; on Windows in large pages, which make a search with a large table faster, if the account has the right "Lock pages in memory" and Windows has such pages to spare: the engine says so when `Hash` is set; an administrator may have to run the GUI as administrator for it), `Threads` (1–1024), `NumaPolicy` (on Linux and Windows machines whose cores share a cache of the third level only in groups, `auto`, the default, divides a search that needs more than one group and at least half of all cores evenly among the groups (small neighbouring ones taken together, very large ones in parts) and keeps each thread in its own; `none` leaves them to the system, which is better if other programs keep some of the cores busy), `Move Overhead` (the milliseconds that a move may lose at most on its way to the GUI, default 5; what the moves do lose the engine sees from its clock), `MultiPV` (how many of the best moves get a line of their own, default 1), `Ponder` (whether the GUI lets the engine think while the opponent does, default false), `EvalFile` (another network file), and for Syzygy tablebases `SyzygyPath` (their directories, separated by `:`, or `;` on Windows), `SyzygyProbeLimit` (the most pieces to probe, default 7), `SyzygyProbeDepth` (the least depth to probe at that limit, default 1) and `Syzygy50MoveRule` (whether the fifty-move rule counts, default true). A score of 1.00 means that the side to move wins every second game from there, by Ferrook's own games; `UCI_ShowWDL` (default false) adds how many games of a thousand it wins, draws and loses. `UCI_Chess960` (default false) switches to Chess960's castling, in FEN (X-FEN or Shredder-FEN) and in moves. A few commands help development:
- `ferrook bench` searches a fixed set of positions and prints the node count, which identifies the search and the network, and the speed.
- `ferrook perft <depth> [<fen>]` counts the legal move sequences of a given length from a position.
- `ferrook eval [<fen>]` prints the network's evaluation of a position, for the side to move.
- `ferrook datagen` plays the engine against itself to make training data (see `trainer/README.md`).

## Testing changes

A change that alters how the engine plays is kept only if it passes a test of games: `tools/sprt.py` plays two commits against each other with fastchess until a sequential probability ratio test decides. `tools/spsa.py` tunes the search's parameters. `tools/README.md` explains both.

## Credits

Ferrook's code is written from published descriptions, mostly the pages of the [Chess Programming Wiki](https://www.chessprogramming.org/) and the papers they cite. The commit that adds a technique names where its idea came from. One part is ported instead: the Syzygy tablebase probing in `crates/ferrook-core/src/syzygy/` is a port to Rust of [Fathom](https://github.com/jdart1/Fathom) (MIT licence; by Ronald de Man, basil00 and Jon Dart), whose notice those files keep. The search's use of the tables follows the usual form, best known from Stockfish (Viridithas and Reckless have it too): a win or a loss from the tables bounds the node's score, the result is stored six plies deeper than the node, a position with exactly the probe limit's number of pieces is probed only from the probe depth on, and the options take Stockfish's names, defaults and ranges, as GUIs expect. When the tables have ranked the root's moves, Ferrook also stops probing in the search and reports the tables' score for the root instead of the search's unless the search has found a mate, as Stockfish does (Reckless does both too).

Some ideas came from other programs, through reports written in prose by a reader who studied their source, so that Ferrook's code was never written from theirs. The programs were the engines Stockfish, Ethereal, Weiss, Reckless, Viridithas, Stormphrax, Carp, PlentyChess, Caissa, Hobbes, Integral, Halogen, Berserk, Igel, Quanticade, Simbelmyne, Serendipity, Sirius, Renegade, Tarnished, Pawnocchio, Cinder, Obsidian, Stash, Icarus, Cfish, Cosette, Demolito, Gull, Laser, Minic, Molybdenum, Potential, Princhess, ShashChess, Anvil, Texel, Alexandria, Black Marlin, Calvin, Midnight, Rodent, RubiChess, Smallbrain, Tucano, Monty, GaiaChess, Coda, Incipit, Leorik and Cadence, the move-generation library cozy-chess, Stockfish's trainer nnue-pytorch, and the testing tools OpenBench and fastchess. The threat inputs began in Monty, the pawn-pair inputs in Pawnocchio and, as far as we know, sets of inputs by the enemy's queen in Starzix; the correction history began in Caissa, and its tables for the pieces other than pawns in Starzix, as the Chess Programming Wiki records. One commit does not say so: ProbCut's modern form, with a quiescence search before the shallower search and a check of the transposition table, came from the report on Stockfish, Ethereal, Weiss, Reckless and Viridithas, though its commit credits only the Chess Programming Wiki and Buro. Its depths, and the depth at which aspiration windows start, match earlier versions of Stockfish. Another names the wrong engine: that the first quiet move of a shallow node gains nothing in the histories came from Ethereal, not from Viridithas.

Ferrook relies on others' tools as well: [bullet](https://github.com/jw1912/bullet) trains its networks, [shakmaty](https://github.com/niklasf/shakmaty) checks its move generation in the tests, and [fastchess](https://github.com/Disservin/fastchess) plays its test matches. The trainer follows bullet's examples (MIT licence; by Jamie Whiting), the advanced one, Pawnocchio's recipe, for the threat inputs' int8 weights, and its filter of binpack positions keeps the conditions of bullet's simple example; the engine reads king and output buckets as bullet defines them, its layer stacks began with the integer scales that Stockfish had until May 2026 (since 0.5.1 the products of the hidden layer and the threat weights have steps half as large), and its accumulator cache is the "Finny tables" of Cosmo Bobak's article.

## License

Ferrook is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE) for the full text.

The Linux engines of a release also contain the [GNU C Library](https://sourceware.org/glibc/), linked statically, which is free software under the GNU Lesser General Public License, version 2.1 or later.
