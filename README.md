<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="Ferrook logo" width="120">
  </picture>
</p>

<h1 align="center">Ferrook</h1>

<p align="center">A UCI chess engine, written in Rust.</p>

The name joins *ferrum*, Latin for iron, and *rook*.

Status: early development, with no release yet. Ferrook plays chess over UCI with a simple handcrafted evaluation and a principal-variation search that uses null-move pruning, late-move reductions, singular extensions, ProbCut and other pruning techniques, orders moves by killers and histories, and has its parameters tuned by SPSA. Each of these refinements was kept only after a test of games found that it made the engine stronger.

## Building

Ferrook builds with the Rust toolchain pinned in `rust-toolchain.toml`:

```
cargo build --release
```

The engine is `target/release/ferrook`; point a UCI chess GUI at it. Two commands help development:
- `ferrook bench` searches a fixed set of positions and prints the node count, which identifies the search, and the speed.
- `ferrook perft <depth> [<fen>]` counts the legal move sequences of a given length from a position.

## Testing changes

A change that alters how the engine plays is kept only if it passes a test of games: `tools/sprt.py` plays two commits against each other with fastchess until a sequential probability ratio test decides. `tools/spsa.py` tunes the search's parameters. `tools/README.md` explains both.

## License

Ferrook is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE) for the full text.
