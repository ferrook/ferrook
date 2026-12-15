# Ferrook's trainer

Tools to turn self-play games into training data and to train Ferrook's evaluation network with [bullet](https://github.com/jw1912/bullet) (MIT licence). The trainer is a Cargo workspace of its own, so the engine's build never depends on bullet.

## The pipeline

1. **Self-play.** `ferrook datagen --out <dir> --games <n> --threads <n>` plays the engine against itself and writes game records, one file per thread (see `crates/ferrook/src/datagen.rs` and the format in `crates/ferrook-core/src/record.rs`). `--net <file>` picks the network that evaluates; the default is the built-in one. `--book <file>` starts games from a file of positions, such as the output of `seeds`, before the random moves.
   - `seeds --out <file> --count <n>` reads PGN on standard input and writes one position per game, from plies 16 to 40, skipping games played by bots. Only the moves are read, so the Stockfish evaluations in some Lichess games never reach the data. For example: `curl -s https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst | zstdcat | seeds --out seeds.epd --count 2000000`.
2. **Conversion.** `convert --out <file> <games files>...` replays every game, keeps the quiet positions (not in check, not followed by a capture or promotion, score within 3,000 centipawns), shuffles them, and writes bullet's 32-byte `ChessBoard` records.
3. **Training.** `train --id <name> --out <dir> --data <file>` trains a `(768 -> 512)x2 -> 1` network on a GPU and writes checkpoints (`--hidden` sets the width; the engine reads only networks of its own width, `HIDDEN` in `crates/ferrook/src/nnue.rs`). It fits `wdl × result + (1 − wdl) × sigmoid(score / 400)`, with `--wdl 0.4` by default: in the clean lineage 0.4 beat 0.75 by SPRT on the same data, and in the fast lineage it brought fast-004's gain, where more data alone had brought none (`crates/ferrook/networks/README.md`). `--buckets kb4` gives the inputs four king buckets, mirrored left to right, as bullet's `ChessBucketsMirrored` defines them, with a factoriser shared by the buckets (`netfile.rs` holds the layouts). `--outputs 8` (or 2 or 4) gives the output layer buckets chosen by the number of pieces on the board, as bullet's `MaterialCount` does, so that positions with few pieces have output weights of their own. The engine's network is `<dir>/<name>-<superbatch>/<name>.nnue`, the final checkpoint's `quantised.bin` after a header that names the layout; `pack --buckets <layout> <quantised.bin> <out>` packs any other checkpoint, or a network saved before the header existed (`--buckets none`). `--binpack <file>` trains on Stockfish-format binpacks instead, such as the Lc0 data below, but bullet's binpack loader decodes on about two cores and leaves the GPU waiting.
   - `binpack --out <file> [--sample <fraction>] <binpack>...` decodes binpacks on every core, keeps the positions `train --binpack` would (and of those, the `--sample` fraction), shuffles them and writes bulletformat for `train --data`. On an Intel i9-13900K it read the January 2025 Lc0 file (733 M positions) in 8 s, and training then runs at the GPU's pace, about 20 M positions a second instead of 0.6–1.1 M.
4. **Checking.** `train --check <checkpoint dir> --fens <file>` prints bullet's floating-point evaluation of each FEN; `ferrook eval <fen>` prints the engine's integer evaluation of the same network, which should agree to within the rounding of the quantised weights: so far within 18 centipawns on ten test positions, and once 27 in a crowded middlegame.
5. **Testing.** A network replaces the current one only after an SPRT against it passes (`tools/sprt.py`).

Building: `cargo build --release --bin convert` needs nothing special. `train` needs a GPU backend: `cargo build --release --features cuda` (NVIDIA, with `CUDA_PATH` set) or `--features metal` (Apple). On Windows, build from a Visual Studio developer prompt.

## Two lineages

Ferrook trains two families of networks, and every released network names its lineage and data sources.

- **Clean lineage:** only Ferrook's own labels. Positions come from random openings and from CC0 Lichess games; scores and results come from Ferrook's own search and games. Its data is never generated with a fast-lineage network: run `datagen --net` with a clean network, and keep the log `datagen` writes (`<seed>.txt`), which names the network and its hash.
- **Fast lineage:** public Lc0-derived data, chosen by strength and size, such as the T80 binpacks at [xushawn/t80-binpacks-raw-old](https://huggingface.co/datasets/xushawn/t80-binpacks-raw-old). Sets of Stockfish games or Stockfish scores are never used.

## The Open Database License

The Lc0 training data is "made available under the Open Database License", with individual contents under the Database Contents License (see the licence file beside the data at storage.lczero.org). A fast-lineage network built from it carries:

- the notice: "Contains information from the Leela Chess Zero training data, which is made available here under the Open Database License (ODbL)", with a link to the licence;
- the processing method: this trainer's source, including the position filter in `train.rs`, published with the network;
- Ferrook's own data kept in separate files, never merged into a modified copy of Lc0 data.
