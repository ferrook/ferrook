<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="Ferrook logo" width="120">
  </picture>
</p>

<h1 align="center">Ferrook</h1>

<p align="center">A UCI chess engine, written in Rust.</p>

The name joins *ferrum*, Latin for iron, and *rook*.

Status: version 0.6.0. Ferrook plays chess over UCI, Chess960 (Fischer random chess) included.

- **Evaluation.** Two neural networks of the NNUE kind evaluate positions: one with 512 hidden units per side, and one with 1,024, which judges better but takes longer, for searches that start with at least 12 men on the board. Each side sees the pieces from its own point of view, through one of 96 sets of 768 inputs that its king's square and the opponent's heaviest piece pick, with the board mirrored when the king stands on files e–h. These inputs feed the hidden units, and so do threat inputs, one for each piece that attacks another, and inputs for pairs of pawns on the same or neighbouring files. The products of paired units go through one of eight stacks of small layers, chosen by the number of pieces. Games of Chess960 have eight stacks of their own, which learned from such games.
- **Search.** A principal-variation search uses null-move pruning, late-move reductions, singular extensions, ProbCut and other pruning techniques. It orders moves by histories of what has worked elsewhere, and corrects its evaluations by what searches found in similar positions. It follows the search of Stockfish 19 (see [CREDITS.md](https://github.com/ferrook/ferrook/blob/main/CREDITS.md)), in code of its own; most of its parameters are tuned in games against itself. It runs on as many threads as it is given (Lazy SMP).
- **Endgames.** Given Syzygy endgame tablebases (the WDL and DTZ files), Ferrook keeps the result they give in the endgames they cover, under the fifty-move rule. This is tested with all tables of 3, 4 and 5 pieces and with 62 of the 365 that have 6.

A change to the search or a new network is kept only after games have shown the engine to be stronger with it. Small changes are tested together, in groups.

## Networks

Ferrook trains its networks itself, with [bullet](https://github.com/jw1912/bullet), in two lineages:
- The **fast lineage** learns from public Leela Chess Zero training data. Both networks built into the engine are of this kind. They contain information from the Leela Chess Zero training data, which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
- The **clean lineage** learns only from Ferrook's own games and searches, played from random openings and from positions of public-domain Lichess games. Its latest network is `crates/ferrook/networks/clean.bin`, which `EvalFile` loads.

[crates/ferrook/networks/README.md](https://github.com/ferrook/ferrook/blob/main/crates/ferrook/networks/README.md) records each network's data, training and test results; [trainer/README.md](https://github.com/ferrook/ferrook/blob/main/trainer/README.md) describes how the data is made and the networks are trained.

## Downloads

Each [release](https://github.com/ferrook/ferrook/releases) has ready-made engines for Windows and Linux on x86-64, at four CPU levels, and for 64-bit Arm on Linux and macOS:

| Name ends in | For |
|---|---|
| `bmi2` | Intel Core and Xeon CPUs since Haswell (2013) and AMD CPUs since Zen 3 (2020): the usual choice |
| `avx2` | AMD CPUs before Zen 3, which have AVX2, but a slow PEXT instruction |
| `avx512` | CPUs with AVX-512, such as AMD's since Zen 4 (2022); little faster there than `bmi2`, which runs there, too |
| `v2` | every x86-64 CPU since about 2009; it uses AVX2 for the network where the CPU has it, so it is a safe choice |
| `arm64` | 64-bit Arm CPUs, with the dot product of bytes where they have it |

All of them search the same positions to the same depth. `cargo install ferrook` builds the engine from [crates.io](https://crates.io/crates/ferrook) instead, downloading its two networks on the way (some 200 MB, with `curl` or `wget`; to build offline, give the full paths of the release's `ferrook-<version>-default.bin` and `ferrook-<version>-many.bin` in the environment variables `FERROOK_NETWORK` and `FERROOK_NETWORK_MANY`); add `RUSTFLAGS="-C target-cpu=native"` for your CPU's full speed.

## Building

Ferrook builds with the Rust toolchain pinned in `rust-toolchain.toml`:

```
cargo build --release
```

The repository does not hold the larger of the engine's two networks (some 130 MB), as GitHub takes no file so large. The build downloads it with `curl` or `wget`, once for each profile and set of features; `tools/networks.sh` downloads it once for all builds.

The engine is `target/release/ferrook`; point a UCI chess GUI at it. Its UCI options are `Hash` (MiB, default 16; on Windows in large pages, which make a search with a large table faster, if the account has the right "Lock pages in memory" and Windows has such pages to spare: the engine says so when `Hash` is set; an administrator may have to run the GUI as administrator for it), `Threads` (1–1024), `NumaPolicy` (on Linux and Windows machines whose cores share a cache of the third level only in groups, `auto`, the default, divides a search that needs more than one group and at least half of all cores evenly among the groups (small neighbouring ones taken together, very large ones in parts) and keeps each thread in its own; `none` leaves them to the system, which is better if other programs keep some of the cores busy), `Move Overhead` (the milliseconds that a move may lose at most on its way to the GUI, default 5; what the moves do lose the engine sees from its clock), `MultiPV` (how many of the best moves get a line of their own, default 1), `Ponder` (whether the GUI lets the engine think while the opponent does, default false), `EvalFile` (another network file, for all positions), `EvalFileMany` (another network file for positions with many men, or `<none>` for one network everywhere), and for Syzygy tablebases `SyzygyPath` (their directories, separated by `:`, or `;` on Windows), `SyzygyProbeLimit` (the most pieces to probe, default 7), `SyzygyProbeDepth` (the least depth to probe at that limit, default 1) and `Syzygy50MoveRule` (whether the fifty-move rule counts, default true). A score of 1.00 means that the side to move wins every second game from there, by Ferrook's own games; `UCI_ShowWDL` (default false) adds how many games of a thousand it wins, draws and loses. `UCI_Chess960` (default false) switches to Chess960's castling, in FEN (X-FEN or Shredder-FEN) and in moves. A few commands help development:
- `ferrook bench` searches a fixed set of positions and prints the node count, which identifies the search and the network, and the speed.
- `ferrook perft <depth> [<fen>]` counts the legal move sequences of a given length from a position.
- `ferrook eval [<fen>]` prints the network's evaluation of a position, for the side to move.
- `ferrook datagen` plays the engine against itself to make training data (see `trainer/README.md`).

## Testing changes

A change that alters how the engine plays is kept only if it passes a test of games: `tools/sprt.py` plays two commits against each other with fastchess until a sequential probability ratio test decides. `tools/spsa.py` tunes the search's parameters. `tools/README.md` explains both.

## License

Ferrook is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE) for the full text.

[CREDITS.md](https://github.com/ferrook/ferrook/blob/main/CREDITS.md) names the publications, programs and tools to which Ferrook owes ideas or code.

The Linux engines of a release also contain the [GNU C Library](https://sourceware.org/glibc/), linked statically, which is free software under the GNU Lesser General Public License, version 2.1 or later.
