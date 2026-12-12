<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="Ferrook logo" width="120">
  </picture>
</p>

<h1 align="center">Ferrook</h1>

<p align="center">A UCI chess engine, written in Rust.</p>

The name joins *ferrum*, Latin for iron, and *rook*.

Status: early development, with no release yet. Ferrook plays chess over UCI. It evaluates positions with a neural network of the NNUE kind, 768 inputs and 512 hidden units per side, and searches with a principal-variation search that uses null-move pruning, late-move reductions, singular extensions, ProbCut and other pruning techniques, orders moves by killers and histories, and has its parameters tuned by SPSA. Each of these refinements, and each new network, was kept only after a test of games found that it made the engine stronger.

## Networks

Ferrook trains its networks itself, with [bullet](https://github.com/jw1912/bullet), in two lineages:
- The **fast lineage** learns from public Leela Chess Zero training data. The network built into the engine is one of these. It contains information from the Leela Chess Zero training data, which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/).
- The **clean lineage** learns only from Ferrook's own games and searches, played from random openings and from positions of public-domain Lichess games. Its latest network is `crates/ferrook/networks/clean.bin`, which `EvalFile` loads.

[crates/ferrook/networks/README.md](crates/ferrook/networks/README.md) records each network's data, training and test results; [trainer/README.md](trainer/README.md) describes how the data is made and the networks are trained.

## Building

Ferrook builds with the Rust toolchain pinned in `rust-toolchain.toml`:

```
cargo build --release
```

The engine is `target/release/ferrook`; point a UCI chess GUI at it. The UCI option `EvalFile` loads another network file. A few commands help development:
- `ferrook bench` searches a fixed set of positions and prints the node count, which identifies the search and the network, and the speed.
- `ferrook perft <depth> [<fen>]` counts the legal move sequences of a given length from a position.
- `ferrook eval [<fen>]` prints the network's evaluation of a position, for the side to move.
- `ferrook datagen` plays the engine against itself to make training data (see `trainer/README.md`).

## Testing changes

A change that alters how the engine plays is kept only if it passes a test of games: `tools/sprt.py` plays two commits against each other with fastchess until a sequential probability ratio test decides. `tools/spsa.py` tunes the search's parameters. `tools/README.md` explains both.

## License

Ferrook is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE) for the full text.
