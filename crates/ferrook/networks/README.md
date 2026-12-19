# Ferrook's networks

`default.bin` is the network built into the engine (`crates/ferrook/src/nnue.rs` reads it; the UCI option `EvalFile` loads another). `clean.bin` is the clean lineage's latest network, for `EvalFile`. Every network Ferrook ships records here its lineage, its data and how it was trained. The trainer and the two lineages are described in `trainer/README.md`.

A network file is a 64-byte header (the magic `FRKN`, the format version, the input buckets and their layout, mirroring, the widths and the quantisation; `trainer/src/netfile.rs` describes it and `nnue.rs` checks it) followed by the weights exactly as bullet saves them. Each entry gives the file's checksum and the weights' own (bullet's `quantised.bin`); the hash the engine logs for a network (FNV-1a) covers only the weights. Networks trained before the header existed were repacked with `pack --buckets none`, their weights unchanged.

## Current: fast-kb4-ob8-thr-k128-sb320

- **Lineage:** fast.
- **Architecture:** `(768 × 4 + threats -> 512)x2 -> 1 × 8`: fast-kb4-ob8-sb320's (four king buckets, mirrored left to right; eight output buckets chosen by the number of pieces; squared clipped ReLU, quantised to `i16`, hidden layer ×255 and output weights ×64), with threat and pawn-pair inputs (`ferrook_core::threats`: 59,808 threat inputs and 4,560 pawn-pair slots per side) that feed only the first 128 of each side's 512 hidden units. Their weights are `i8`, at most 64 in size, so that their sums stay exact in 16 bits; the header marks them (byte 41 = 2, bytes 56–57 = 128). The engine reads only networks 512 wide whose threat inputs, if any, feed 128 units (`HIDDEN` and `THREAT_WIDTH` in `crates/ferrook/src/nnue.rs`).
- **File:** `default.bin`, 11,402,368 bytes, SHA-256 `f600d25844ad9df1a031f859dba4e9abba1ea6f1ef91334ef46957b347e1f777`; its weights SHA-256 `05648d74d5f8c8dbce2137ffc41eb1ab040309b9a25499f6bfca221601780424`, logged as `b84f3a51581ea139`.
- **Data:** the Leela Chess Zero training data of January and February 2025 from its test80 run, as Stockfish-format binpacks from [xushawn/t80-binpacks-raw-old](https://huggingface.co/datasets/xushawn/t80-binpacks-raw-old):
  - `test80-2025-01-jan-69gb6p.binpack`, 12,823,506,230 bytes, SHA-256 `c6c817da57a28384e59030d6307632abc8e28f0dd6a2134f7da386edb152c124`;
  - `test80-2025-02-feb-69gb6p.binpack`, 52,759,373,994 bytes, SHA-256 `fd00bf5a08af0efd55bc89283e3d840e3d85709caf049fe5dcaae0fb4b902abd`.

  `binpack --out t80-janfeb-c055.data --clamp --augment --sample 0.55 --threads 30 --seed 1 <january> <february>` kept the positions from ply 16 on, not in check and followed by a quiet move, those scored beyond 3,000 centipawns too with the score clamped (nearly bare endings are scored that high), turned each one without pawns or castling rights by one of the board's eight symmetries at random (so that bare endings' rare king squares reach every king bucket), and of those a random 55%: 1,291,235,899 positions, shuffled.
- **Training:** `train --id fast-kb4-ob8-thr-k128-sb320 --data t80-janfeb-c055.data --superbatches 320 --lr-step 144 --hidden 512 --wdl 0.4 --threads 4 --buckets kb4 --outputs 8 --threats --threat-width 128 --threat-clip 64`: fast-kb4-ob8-sb320's recipe (below) with the threat inputs. bullet at commit d8a6bee, on an RTX 4090, about 52 s a superbatch. Final running loss 0.011801, against 0.013399 for fast-kb4-ob8-sb320.
- **Tested:** against fast-kb4-ob8-sb320, 0.3.1's built-in network, each built into 0.3.1's code: SPRTs accepted the gain at 8+0.08, Elo +22.39 ± 7.03 over 3,326 games, and at 40+0.4, Elo +39.16 ± 8.90 over 1,782 games. A network whose threat inputs fed all 512 units, trained 40 superbatches (clean-kb4-ob8-thr-002), had lost at 8+0.08 against the same network without them (Elo −73.43 ± 13.13), the engine then being about 2.8 times slower with threat inputs.
- **Licence of the data:** Contains information from the Leela Chess Zero training data, which is made available here under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/); individual contents are under the [Database Contents License](https://opendatacommons.org/licenses/dbcl/1-0/). The processing method is the source of `trainer/`.

## Clean lineage: clean-kb4-ob8-r1r10-sb320

- **Lineage:** clean. It learned only from Ferrook's own games and searches: no other engine's evaluations and no results of human games.
- **Architecture:** `(768 × 4 -> 512)x2 -> 1 × 8`: four king buckets, mirrored left to right (`train --buckets kb4`: each side's king picks one of four sets of inputs by its square, and a side whose king stands on files e–h sees the board mirrored), and eight output buckets chosen by the number of pieces (`--outputs 8`); squared clipped ReLU, quantised to `i16` as the built-in network.
- **File:** `clean.bin`, 3,163,264 bytes, SHA-256 `f6fe80dedb1bf6855a661c12b028298ae7b30193fbb7a80446d21bddf80f8038`; its weights SHA-256 `e4e0cda62eec2d914d694b5e2cf0f63a64de2e2253aad5a2d4783aa2bd76706d`, logged as `4a1aff54829c7dea`. The engine does not build it in: load it with the UCI option `EvalFile`.
- **Data:** 29,714,729 games the engine played against itself with `ferrook datagen` at 5,000 nodes a move (`crates/ferrook/src/datagen.rs` describes the openings and when a game is adjudicated). Each round was played with the best clean evaluation of its time, so no fast-lineage network ever generated this data:
  - round 1, with the handcrafted evaluation (commit `5bb7740`): about 82 million positions;
  - round 2, with clean-001: about 259 million;
  - round 3, with clean-002: about 120 million;
  - round 4, with clean-005: about 730 million;
  - round 5, with clean-005: about 13 million;
  - round 6, with clean-006: about 776 million;
  - round 7, with clean-006: about 18 million;
  - round 8, with clean-007, as far as it had gone on 14 December at about 11:50: about 522 million;
  - round 9, with clean-008: about 25 million;
  - round 10, with clean-kb4-ob8-001: about 1,255 million.

  Round 1 started every game with 8 random plies. Later rounds started about half to two thirds of their games from one of 2,000,000 positions of public-domain (CC0) Lichess games followed by 2 random plies, and the rest with 8 random plies. The Lichess positions come from the rated games of November 2026, one per game, between plies 16 and 40, with bots' games left out and only the moves read (`seeds --count 2000000 --seed 20261211`). `convert --seed 1` kept the quiet positions, not in check, not followed by a capture or promotion and scored within 3,000 centipawns, rounds 1–8 together (1,892,903,391 of 2,520,008,933) and rounds 9–10 apart (962,465,896 of 1,280,009,581), each shuffled; `interleave --seed 1217` merged the two into one shuffled file of 2,855,369,287 positions (`trainer/README.md` explains why: one shuffle in memory would not fit).
- **Training:** `train --id clean-kb4-ob8-r1r10-sb320 --data r1r10-1217.data --superbatches 320 --lr-step 144 --hidden 512 --wdl 0.4 --threads 4 --buckets kb4 --outputs 8`, with a factoriser shared by the four buckets and those weights clipped to ±0.99: 320 superbatches of 100 million positions (about 11.2 passes over the data), AdamW, learning rate 0.001 cut tenfold every 144 superbatches, target 0.4 × result + 0.6 × sigmoid(score / 400). bullet at commit d8a6bee, on an RTX 4090, about 7.1 s a superbatch.
- **Tested:** each clean network passed an SPRT at 8+0.08 against the one before it:

  | Network | Against | What changed | Elo | Games |
  |---|---|---|---|---|
  | clean-001 | the handcrafted evaluation | first network, 256 wide, round 1 (57 million positions kept) | +390.38 ± 44.17 | 544 |
  | clean-002 | clean-001 | rounds 1–2 (176 million) | +304.39 ± 31.05 | 582 |
  | clean-003 | clean-002 | result weight 0.4 instead of 0.75, same data | +55.38 ± 11.92 | 1,550 |
  | clean-005 | clean-003 | 512 wide, more of round 2 (253 million) | +21.09 ± 7.19 | 3,942 |
  | clean-006 | clean-005 | rounds 1–4 (875 million) | +103.09 ± 14.60 | 940 |
  | clean-007 | clean-006 | rounds 1–6 (1,486 million) | +19.78 ± 6.66 | 3,850 |
  | clean-008 | clean-007 | rounds 1–8 (1,893 million) | +6.42 ± 3.59 | 12,928 |
  | clean-kb4-ob8-001 | clean-008 | king and output buckets, same data | +23.50 ± 7.15 | 3,110 |
  | clean-kb4-ob8-sb160 | clean-kb4-ob8-001 | trained four times longer (160 superbatches), same data | +33.44 ± 8.66 | 2,230 |
  | clean-kb4-ob8-r1r10-sb320 | clean-kb4-ob8-sb160 | rounds 1–10 (2,855 million), trained twice as long (320 superbatches) | +17.72 ± 6.25 | 4,278 |

  clean-004, 512 wide with result weight 0.75, was trained beside clean-005 and not tested.

## Earlier networks

- **fast-kb4-ob8-sb320** (fast lineage, the architecture above without threat inputs), built in for 0.3.1. File SHA-256 `681eb08586be8d8db00b7862a97a140ab2af311906c46b6b12daf2a9f494b9b3` (3,163,264 bytes), weights SHA-256 `468d97f121aba02c267535dd1a63be7bf5ebe25ae292f00d44aa04c18841c3c8` (logged as `92c07a40a51c4733`). The data above; `train --id fast-kb4-ob8-sb320 --data t80-janfeb-c055.data --superbatches 320 --lr-step 144 --hidden 512 --wdl 0.4 --threads 4 --buckets kb4 --outputs 8`, with a factoriser shared by the four buckets and those weights clipped to ±0.99: 320 superbatches of 100 million positions (about 24.8 passes over the data), AdamW, learning rate 0.001 cut tenfold every 144 superbatches, target 0.4 × result + 0.6 × sigmoid(score / 400). bullet at commit d8a6bee, on an RTX 4090, about 7.8 s a superbatch. fast-kb4-ob8-sb160's recipe trained twice as long. Tested against fast-kb4-ob8-sb160, 0.3.0's built-in network, each built in on 0.3.0's code: an SPRT at 8+0.08 accepted the gain, Elo +11.65 ± 4.96 over 6,442 games; one at 40+0.4 stopped undecided at its cap of 2,000 games, Elo +9.38 ± 7.88, an interval clear of zero.
- **fast-kb4-ob8-sb160** (fast lineage, the architecture above), built in for 0.3.0. File SHA-256 `4b08f43daa42982b41ccf6db3282145041cc95981b9a972a4dd4d6bd495ba742` (3,163,264 bytes), weights SHA-256 `b8505a3fba04c5022b96443c634705a23c7bef1d4742a24acc5c74af192d6a28` (logged as `60794aef399161b0`). The data above, 160 superbatches (learning rate cut tenfold every 72; about 12.4 passes), about 8.8 s a superbatch. Built in, against 0.2.1 (fast-006 built in): Elo +82.16 ± 12.97 at 8+0.08 over 1,094 games and +74.53 ± 11.25 at 40+0.4 over 1,098 games; the same recipe at 40 superbatches (fast-kb4-ob8-003) had passed an SPRT against fast-006, Elo +49.42 ± 10.41.
- **clean-kb4-ob8-sb160** (clean lineage, the architecture above), the clean network of 0.3.0. File SHA-256 `62af2ad65aa2a22ed5db7a783d151478582dd00721430c9d84874099bc1a1fdb`, weights SHA-256 `fabe6780107704d33ca3833c44a9fda552ca6d1a1224973ebb07956f266916d5` (logged as `f0fa1b1ce658a94b`; it generated the first runs of round 11). Rounds 1–8 (1,892,903,391 positions kept), 160 superbatches (learning rate cut tenfold every 72; about 8.5 passes), about 7.9 s a superbatch.
- **fast-006** (fast lineage, `(768 -> 512)x2 -> 1`), built in from 0.1.0 to 0.2.1. File SHA-256 `1e3df2e2dee7ef61e08a231692ea9275d830a561f7ea776b3496b64b4f8d9038` (789,632 bytes, repacked with a header), weights SHA-256 `c81a9ee5715e4f77b52ce546f820270d3c9a49b1bf840a9ae345d49f32fa8368`. The January and February binpacks above, `binpack --out t80-janfeb-s055.data --sample 0.55 --threads 30 --seed 1` without clamping or augmenting (1,136,884,269 positions); `train --id fast-006 --data t80-janfeb-s055.data --superbatches 40 --hidden 512 --wdl 0.4 --threads 4` (40 superbatches, about 3.5 passes; learning rate cut tenfold every 18), 7.1 s a superbatch. It replaced fast-004 after an SPRT at 8+0.08: Elo +56.45 ± 11.46 over 1,428 games.
- **clean-kb4-ob8-001** (clean lineage, the architecture above), committed as the clean network on 15 December 2026 and replaced before any release. Weights SHA-256 `f17bd35d474f7b979c7e53da7eb84b846e1e31508bae31826f510a55d3187571` (logged as `41b5dc8b709fa569`; it generated round 10). The clean data above, trained 40 superbatches (learning rate cut tenfold every 18).
- **clean-008** (clean lineage, `(768 -> 512)x2 -> 1`), committed as the clean network on 15 December 2026 and replaced the same day, before any release. Weights SHA-256 `189e3153d1a92e5158ccea59929a9762155dc5a21bb1702be538b32ef3597fcb` (logged as `c2f9be34dae1b84c`; it generated round 9). Rounds 1–8, trained as clean-kb4-ob8-001 but without buckets.
- **clean-007** (clean lineage, `(768 -> 512)x2 -> 1`), the clean network from 0.1.0 to 0.2.1. Weights SHA-256 `208ff72b0b662bf2e09d7c71712243c52e93dbc92ea6204ee1a7c15aca833d8c` (logged as `465c4c7abef776c4`). Rounds 1–6 (1,485,690,797 positions kept of 1,979,901,141), trained as clean-008 was.

Networks 256 wide no longer load in the engine since fast-006.

- **fast-004** (fast lineage, `(768 -> 256)x2 -> 1`), built in after fast-001 until fast-006. SHA-256 `8b5f84275f8827fbbb24111393575c0a69d7b02ca327e1dabc945f715264e18f`. The same data as fast-006; `train --id fast-004 --data t80-janfeb-s055.data --superbatches 40 --hidden 256 --wdl 0.4 --threads 4`, 5.3 s a superbatch. It replaced fast-001 after an SPRT: Elo +8.82 ± 4.38 over 9,336 games.
- **fast-001** (fast lineage, `(768 -> 256)x2 -> 1`), built in from the first network until fast-004. SHA-256 `f80249c60183c460f284b8bf9ddb23bb92bceb76e97e1f9ea1debab314d4281a`. Data: the January 2025 binpack alone, filtered as above (402,739,522 positions). Training: `train --id fast-001 --binpack test80-2025-01-jan-69gb6p.binpack --superbatches 40 --hidden 256 --wdl 0.75 --threads 16`, so 4 billion samples, about ten passes, with the target 0.75 × result + 0.25 × sigmoid(score / 400), in 106 minutes.
