<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="Ferrook logo" width="120">
  </picture>
</p>

<h1 align="center">Ferrook</h1>

<p align="center">A UCI chess engine, written in Rust.</p>

The name joins *ferrum*, Latin for iron, and *rook*.

Status: early development. Ferrook plays legal chess over UCI with a plain alpha-beta search and a simple handcrafted evaluation. It is not yet strong, and there is no release.

## Building

Ferrook builds with the Rust toolchain pinned in `rust-toolchain.toml`:

```
cargo build --release
```

The engine is `target/release/ferrook`; point a UCI chess GUI at it. Two commands help development:
- `ferrook bench` searches a fixed set of positions and prints the node count, which identifies the search, and the speed.
- `ferrook perft <depth> [<fen>]` counts the legal move sequences of a given length from a position.

## License

Ferrook is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. See [LICENSE](LICENSE) for the full text.
