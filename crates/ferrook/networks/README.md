# Ferrook's networks

`default.bin` is the network built into the engine (`crates/ferrook/src/nnue.rs` reads it; the UCI option `EvalFile` loads another). Every network Ferrook ships records here its lineage, its data and how it was trained. The trainer and the two lineages are described in `trainer/README.md`.

## Current: fast-001

- **Lineage:** fast.
- **Architecture:** `(768 -> 256)x2 -> 1`, squared clipped ReLU, quantised to `i16` (hidden layer ×255, output weights ×64).
- **Data:** the Leela Chess Zero training data of January 2025 from its test80 run, as Stockfish-format binpacks: `test80-2025-01-jan-69gb6p.binpack` from [xushawn/t80-binpacks-raw-old](https://huggingface.co/datasets/xushawn/t80-binpacks-raw-old) (12.82 GB). Positions from ply 16 on, not in check, with a score within 3,000 centipawns, and followed by a quiet move (the filter in `trainer/src/train.rs`).
- **Training:** `train --id fast-001 --binpack test80-2025-01-jan-69gb6p.binpack --superbatches 40 --threads 16`: 40 superbatches of 100 million positions, AdamW, learning rate 0.001 cut tenfold every 18 superbatches, target 0.75 × result + 0.25 × sigmoid(score / 400). bullet at commit d8a6bee, on an RTX 4090.
- **Licence of the data:** Contains information from the Leela Chess Zero training data, which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/); individual contents are under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/). The processing method is the source of `trainer/`.
