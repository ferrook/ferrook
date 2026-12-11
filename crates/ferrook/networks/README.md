# Ferrook's networks

`default.bin` is the network built into the engine (`crates/ferrook/src/nnue.rs` reads it; the UCI option `EvalFile` loads another). Every network Ferrook ships records here its lineage, its data and how it was trained. The trainer and the two lineages are described in `trainer/README.md`.

## Current: fast-006

- **Lineage:** fast.
- **Architecture:** `(768 -> 512)x2 -> 1`, squared clipped ReLU, quantised to `i16` (hidden layer ×255, output weights ×64). The engine reads only networks of this width (`HIDDEN` in `crates/ferrook/src/nnue.rs`).
- **File:** `default.bin`, 789,568 bytes, SHA-256 `c81a9ee5715e4f77b52ce546f820270d3c9a49b1bf840a9ae345d49f32fa8368`.
- **Data:** the Leela Chess Zero training data of January and February 2025 from its test80 run, as Stockfish-format binpacks from [xushawn/t80-binpacks-raw-old](https://huggingface.co/datasets/xushawn/t80-binpacks-raw-old):
  - `test80-2025-01-jan-69gb6p.binpack`, 12,823,506,230 bytes, SHA-256 `c6c817da57a28384e59030d6307632abc8e28f0dd6a2134f7da386edb152c124`;
  - `test80-2025-02-feb-69gb6p.binpack`, 52,759,373,994 bytes, SHA-256 `fd00bf5a08af0efd55bc89283e3d840e3d85709caf049fe5dcaae0fb4b902abd`.

  `binpack --out t80-janfeb-s055.data --sample 0.55 --threads 30 --seed 1 <january> <february>` kept the positions from ply 16 on, not in check, with a score within 3,000 centipawns and followed by a quiet move, and of those a random 55%: 1,136,884,269 positions, shuffled.
- **Training:** `train --id fast-006 --data t80-janfeb-s055.data --superbatches 40 --hidden 512 --wdl 0.4 --threads 4`: 40 superbatches of 100 million positions (about 3.5 passes over the data), AdamW, learning rate 0.001 cut tenfold every 18 superbatches, target 0.4 × result + 0.6 × sigmoid(score / 400). bullet at commit d8a6bee, on an RTX 4090, 7.1 s a superbatch.
- **Tested:** it replaced fast-004 after an SPRT at 8+0.08: Elo +56.45 ± 11.46 over 1,428 games.
- **Licence of the data:** Contains information from the Leela Chess Zero training data, which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/); individual contents are under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/). The processing method is the source of `trainer/`.

## Earlier networks

Networks 256 wide no longer load in the engine since fast-006.

- **fast-004** (fast lineage, `(768 -> 256)x2 -> 1`), built in after fast-001 until fast-006. SHA-256 `8b5f84275f8827fbbb24111393575c0a69d7b02ca327e1dabc945f715264e18f`. The same data as fast-006; `train --id fast-004 --data t80-janfeb-s055.data --superbatches 40 --hidden 256 --wdl 0.4 --threads 4`, 5.3 s a superbatch. It replaced fast-001 after an SPRT: Elo +8.82 ± 4.38 over 9,336 games.
- **fast-001** (fast lineage, `(768 -> 256)x2 -> 1`), built in from the first network until fast-004. SHA-256 `f80249c60183c460f284b8bf9ddb23bb92bceb76e97e1f9ea1debab314d4281a`. Data: the January 2025 binpack alone, filtered as above (402,739,522 positions). Training: `train --id fast-001 --binpack test80-2025-01-jan-69gb6p.binpack --superbatches 40 --hidden 256 --threads 16`, so 4 billion samples, about ten passes, with the target 0.75 × result + 0.25 × sigmoid(score / 400), in 106 minutes.
