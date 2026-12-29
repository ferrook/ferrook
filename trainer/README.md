# Ferrook's trainer

Tools to turn self-play games into training data and to train Ferrook's evaluation network with [bullet](https://github.com/jw1912/bullet) (MIT licence). The trainer is a Cargo workspace of its own, so the engine's build never depends on bullet.

## The pipeline

1. **Self-play.** `ferrook datagen --out <dir> --games <n> --threads <n>` plays the engine against itself and writes game records, one file per thread (see `crates/ferrook/src/datagen.rs` and the format in `crates/ferrook-core/src/record.rs`). `--net <file>` picks the network that evaluates; the default is the built-in one. `--book <file>` starts games from a file of positions, such as the output of `seeds`, before the random moves.
   - `--searched <dir>` also writes positions that the games' searches evaluated, `--take 8` for every move, each searched like a position of the game, but for those whose best move captures or promotes. They follow moves nobody would play, as most of what a search asks the network about does. `convert --max-score 32000 --out <file> <dir>/*.games` turns them into a file for `train --scored`.
   - `--chess960 yes` plays games of Chess960, from random arrangements if there is no book: in one game of two Black has another than White. `--late <n>` searches only `--late-nodes` (400) a move from a game's ply `n` on: what follows is played for the result alone, and `convert --first <n>` leaves it out.
   - `seeds --out <file> --count <n>` reads PGN on standard input and writes one position per game, from plies 16 to 40, skipping games played by bots. Only the moves are read, so the Stockfish evaluations in some Lichess games never reach the data. For example: `curl -s https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst | zstdcat | seeds --out seeds.epd --count 2000000`.
2. **Conversion.** `convert --out <file> <games files>...` replays every game, keeps the quiet positions (not in check, not followed by a capture or promotion, score within 3,000 centipawns), shuffles them, and writes bullet's 32-byte `ChessBoard` records. `--augment` turns each kept position without pawns or castling rights by one of the board's eight symmetries, at random, so that the rare king squares of bare endings are spread over the king buckets (pawnless chess is the same game mirrored or flipped).
   - `interleave --out <file> [--seed <n>] <data file>...` merges shuffled bulletformat files into one shuffled file, streaming: each next position comes from a file chosen with probability proportional to the positions it has left, which keeps the result uniformly shuffled (the proof is in `src/interleave.rs`). `convert` and `binpack` hold everything they keep in memory to shuffle it, 32 bytes a position, so data larger than memory is converted in parts (a round of games, a month of Lc0 data) and the parts are interleaved, as bullet's documentation recommends (shuffle each converted file, then interleave the shuffled files). For training alone this is not needed: `train` mixes the files it is given.
   - `pool --out <file> --dir <folder> [--threads <n>] [--data <data file>]... [--list <text file>] [<games files>...]` makes one shuffled file of any size: it converts game records on every core, takes in data files made before, and shuffles through bucket files on disk, each position in a random bucket and each bucket shuffled in memory (the proof is in `src/pool.rs`). It needs little more disk than its output beyond the inputs, where `convert` holds all it shuffles in memory and `interleave` needs its shuffled inputs beside its output. The output depends only on the inputs, their order and the options, not on the threads.
   - `binpack --out <file> <binpack>...` turns Stockfish-format binpacks, such as the Lc0 data below, into the same records, on every core. `train` can also decode binpacks itself (`--binpack`). It keeps the quiet positions from ply 16 on. On an Intel i9-13900K it read the January 2025 Lc0 file (733 million positions) in 8 s. Its options:
     - `--sample <fraction>` keeps only that part of them.
     - `--part 1/2` (then `2/2`) converts every second chunk, for a month too large to shuffle in memory at once. `train` mixes the parts.
     - `--noisy` keeps the other positions out of check instead: those played on with a capture, a promotion, castling or en passant.
     - `--tree` reads positions that a search met instead of a game, and keeps all but those in check. They have no result, so `train` takes them as `--scored`.
     - `--clamp` also keeps the positions dropped only for a score beyond 3,000 centipawns, with the score clamped: nearly bare endings are scored that high.
     - `--augment` works as in `convert`.
     - `--stats` writes nothing, but counts the positions by the number of pieces and by why they would be dropped.
     - `-` as the input reads a binpack from a pipe, so that a month can be converted while it is downloaded.
3. **Training.** `train --id <name> --out <dir> --data <file>...` trains a network on a GPU and writes checkpoints. The last checkpoint also becomes the engine's network, `<dir>/<name>-<superbatch>/<name>.nnue`: its `quantised.bin` after a header that names the layout. `pack --buckets <layout> [--outputs <n>] [--stacks <a>x<b>] <quantised.bin> <out>` packs any other checkpoint, or a network saved before the header existed (`--buckets none`). `pack --small <network> <out>` arranges a network as the engine's source holds the built-in one, `networks/default.bin`, which gzip makes about a sixth smaller; the build unpacks it, and nothing is lost. The options are described [below](#what-train-can-do).
4. **Finishing.** `finish --positions <file> [--coarse 0.04] [--per-stack 44000] [--scale <n> | --like <network>] <network> <checkpoint>... <out>` makes the network that ships from the last checkpoints of a training with stacks and threat inputs. `<network>` is the one that `train` wrote at the end, for its header, and `<file>` holds some million positions like those that searches meet, shuffled (`binpack --tree`). It takes the mean of the checkpoints' weights and rounds them for the engine, the threat inputs' in steps half as large as those that `train` writes. With `--coarse`, it rounds the weights of rare threat inputs to coarser steps, so that the file compresses better: with 0.04 one network was 11.5 MB instead of 13.8 MB, with 0.1 it was 9.6 MB. But how it ordered nearly equal positions, against a stronger judgement, suffered measurably from 0.1 and hardly from 0.04, and a network trained four times as long lost 2 to 3 Elo with 0.04, by an estimate from quiet positions. The built-in network does not even get smaller that way any more, as `pack --small` arranges it. It rounds each stack as a whole, so that the evaluations and not the single weights come out right, and puts the hidden units in an order that lets the engine skip more of the stacks' inputs. `--like` sets the scale at which the evaluations are on average as large as another network's, so that the search's margins keep their meaning. On a network 512 wide with 256 units for the threats, the stacks' errors fell from 4 to 10 centipawns to 3 to 7, and the groups of four inputs that the engine cannot skip from 46% to 35%. That took six minutes on an Apple M4 and about 1.3 GB of memory. A network trained with `--rounded` to its end has learned to do with rounded stacks: give `--per-stack 0`, which leaves them as they are. `src/finish.rs` describes each step.
   - **Stacks for Chess960.** `stacks <network> <out.nnue> <out.bin> <data file>:<weight>:<share>...` learns the stacks of a finished network once more, from positions of Chess960, for games of Chess960 alone. The hidden layer stays as it is, and so do the stacks for standard chess, which therefore loses nothing. This takes some minutes on a processor. `src/stacks.rs` describes the options, and `crates/ferrook/networks/README.md` how `default-chess960.bin` was made.
5. **Checking.** `train --check <checkpoint dir> --fens <file>` prints bullet's floating-point evaluation of each FEN; `ferrook eval <fen>` prints the engine's integer evaluation of the same network, which should agree to within the rounding of the quantised weights: so far within 18 centipawns on ten test positions, and once 27 in a crowded middlegame.
6. **Testing.** A network replaces the current one only after an SPRT against it passes (`tools/sprt.py`).

Building: `cargo build --release --bin convert` needs nothing special. `train` needs a GPU backend: `cargo build --release --features cuda` (NVIDIA, with `CUDA_PATH` set) or `--features metal` (Apple). On Windows, build from a Visual Studio developer prompt.

## What `train` can do

**The network.** With nothing else given it is `(768 -> 512)x2 -> 1`. The engine reads only networks of its own shape (see `crates/ferrook/src/nnue.rs`).

| Option | What it does |
|---|---|
| `--hidden 512` | The units of each side's hidden layer. |
| `--buckets none` | `kb4` gives the inputs four king buckets, mirrored left to right, as bullet's `ChessBucketsMirrored` defines them, with a factoriser that the buckets share. `kb8`, `kb12` and `kb32` split them further (`src/netfile.rs` holds the layouts), and `kb12q` has the twelve of `kb12` twice, the second time for a side whose opponent has a queen, as Stockfish tells such positions apart. `kb32h` has the 32 of `kb32` three times: for a side whose opponent has neither queen nor rook left, a rook, but no queen, or a queen. The third set is an idea of Stockfish's (SFNNv19), which keeps its lowest one for positions where neither side has a queen or a rook. |
| `--outputs 1` | 2, 4 or 8 output layers, chosen by the number of pieces on the board, as bullet's `MaterialCount` does: positions with few pieces then have weights of their own. |
| `--stacks 16x32` | With `--outputs 8`, a stack of two small layers (16 and 32 neurons) and an output in each output layer's place, on the pairwise products of each side's hidden units, as in bullet's `examples/progression/4_multi_layer.rs`. |
| `--dual` | The second small layer reads each neuron of the first twice: its value and its square, both clipped. Without it, only the square of the clipped value. |
| `--skip` | The output reads what the second small layer reads, too. |
| `--shared-stacks` | Adds to each of these layers a part that all stacks share, merged into each when the network is saved. The stacks of few pieces, whose positions are rare, then start from what the others learn. |
| `--threats` | With king buckets, adds the threat and pawn-pair inputs of `ferrook_core::threats`: one for each attacker and victim, and one for each pair of pawns on files at most one apart. They have weights of their own, saved in 8 bits, as in bullet's `examples/advanced`. |
| `--threat-width <n>` | These inputs feed only the first `n` units of each side's hidden layer, a multiple of 64. |
| `--threat-clip 127` | The bound of their weights. |

**What it learns from.** The target is `wdl × result + (1 − wdl) × sigmoid(score / 400)`.

| Option | What it does |
|---|---|
| `--data <file>...` | Files that `convert`, `binpack`, `pool` or `interleave` wrote, each shuffled. Several are mixed: every batch holds its share of each, and all end together (`src/mixed.rs`). |
| `--binpack <file>...` | Stockfish-format binpacks of games, decoded on the way into what `binpack --clamp --augment` makes of them, and mixed with the other files. A position to train on takes about 4 bytes there, and 32 as a record, so many times as many fit a disk (`src/unpack.rs`). |
| `--binpack-bt6 <file>...` | The same for games that Lc0's network BT6 has scored, such as those of [xushawn/train-binpacks-bt6](https://huggingface.co/datasets/xushawn/train-binpacks-bt6). BT6 and BT4 rank positions almost alike, but on different scales: the scores are put on BT4's, which [xushawn/test80-bt4-relabel](https://huggingface.co/datasets/xushawn/test80-bt4-relabel) and [xushawn/sf-searchtree-bt4](https://huggingface.co/datasets/xushawn/sf-searchtree-bt4) have (`src/scores.rs`). |
| `--games <folder>...` | Folders of the games that `ferrook datagen` recorded, replayed on the way into what `convert --augment` makes of them, and mixed with the other files. They take 6 bytes a position to train on. |
| `--decoders 4` | The processor threads that decode them. |
| `--scored <file>...` | Positions that no game led to (`binpack --tree`), trained on the result that their score lets expect. Needs `--threats`. |
| `--scored-share <x>` | The share of the samples they make up. Without it, that is their share of all positions. |
| `--men <8 parts>` | Reads only a part of all these positions, another one for each output bucket: eight numbers from 0 to 1, from the fewest men to the most. Games hold many positions with few men, which are easy to judge, and a network errs most in the middlegame: `--men 0.1,0.3,0.7,1,1,1,1,0.7` (`src/men.rs`). |
| `--losing-captures` | Reads those positions of binpacks, too, that a game went on from with a capture that lost material by exchange; without it no position before a capture is read. Stockfish's trainings of 2024 and PlentyChess's read them. |
| `--wdl 0.4` | The weight of the game's result. In the clean lineage 0.4 beat 0.75 by SPRT on the same data, and in the fast lineage it brought fast-004's gain, where more data alone had brought none (`crates/ferrook/networks/README.md`). |
| `--wdl-end <x>` | Moves that weight linearly to `x` by the last superbatch. |

**How it learns.**

| Option | What it does |
|---|---|
| `--superbatches 40` | The length, in units of 100 million positions. |
| `--lr 0.001`, `--lr-step 18` | The learning rate, and after how many superbatches it falls to a tenth. |
| `--lr-end <x>` | Lets the learning rate fall along a cosine to `x` instead. |
| `--lr-geometric` | With `--lr-end`, by the same factor every superbatch instead of along a cosine: a training that goes on from a finished network keeps more of what it had learned. |
| `--lr-last <n>` | The superbatch at which the rate reaches `--lr-end`, if not this run's last: for a long training in several runs whose data change in between. |
| `--lr-first <n>` | The superbatch at which the rate is `--lr`, if not the first: so a run that goes on from a checkpoint begins a new fall from a rate of its own (a warm restart: Loshchilov and Hutter, ICLR 2017, https://arxiv.org/abs/1608.03983). |
| `--batch 16384` | The positions of a batch, a divisor of a superbatch's 100 million. Larger batches train faster, as each moves every weight once; four times larger ones go with twice the learning rate, `--beta1 0.6` and `--beta2 0.996` (the scaling rule of Malladi and others, NeurIPS 2022, https://arxiv.org/abs/2205.10287). |
| `--beta1 0.9`, `--beta2 0.999` | How much of each of AdamW's two averages, of the gradients and of their squares, stays from one batch to the next. |
| `--power 2` | The loss is the distance to the target, to this power. |
| `--above 1` | What the loss weighs where the network expects more than the target, against 1 where it expects less. |
| `--sparsity <x>` | Adds `x` times the mean of the stacks' inputs to the loss. More of them are then zero, and the engine skips the groups of four that are. bullet's `examples/advanced` takes 0.005. |
| `--rounded` | Computes with the numbers that the engine will have, in its steps, while the exact weights go on moving (the straight-through gradient of Bengio, Léonard and Courville, https://arxiv.org/abs/1308.3432). For the last part of a long training with stacks: the longer it is, the more the rounding costs otherwise. |
| `--own-kernels` | Computes the first layer and its gradient with kernels of the trainer's own on an NVIDIA card (`src/first.rs`), for networks with `--rounded`, king buckets, and `--threats` that feed all hidden units. They give the same numbers up to the rounding of sums; the program needs `--features cuda`. |
| `--threads 4` | The processor threads that prepare batches. |
| `--save-every 10` | How many superbatches apart checkpoints are. |
| `--resume <checkpoint>` | Goes on after that checkpoint; with the same files, at the same place in the data. The network's shape must be the same. |

On an RTX 4090, a network 512 wide trains on 12 million positions a second; with threat inputs for 128 of its units, on 7 million; and with stacks and threat inputs for 256 units, on 5.2 million.

## Two lineages

Ferrook trains two families of networks, and every released network names its lineage and data sources.

- **Clean lineage:** only Ferrook's own labels. Positions come from random openings and from CC0 Lichess games; scores and results come from Ferrook's own search and games. Its data is never generated with a fast-lineage network: run `datagen --net` with a clean network, and keep the log `datagen` writes (`<seed>.txt`), which names the network and its hash.
- **Fast lineage:** public Lc0-derived data, chosen by strength and size, such as the T80 binpacks at [xushawn/t80-binpacks-raw-old](https://huggingface.co/datasets/xushawn/t80-binpacks-raw-old). Stockfish's scores are never used. The sets of searched positions hold positions that Stockfish's searches met while it played against itself, but their scores are those of Leela Chess Zero's networks.

## The Open Database License

The Lc0 training data is "made available under the Open Database License", with individual contents under the Database Contents License (see the licence file beside the data at storage.lczero.org). A fast-lineage network built from it carries:

- the notice: "Contains information from the Leela Chess Zero training data, which is made available here under the Open Database License (ODbL)", with a link to the licence;
- the processing method: this trainer's source, including the position filter in `filter.rs`, published with the network;
- Ferrook's own data kept in separate files, never merged into a modified copy of Lc0 data.
