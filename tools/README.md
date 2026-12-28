# Testing tools

## `sprt.py`: does a change gain strength?

Every change to the search or the evaluation is tested by playing it against the commit it changes. `sprt.py` builds both commits and plays them against each other with [fastchess](https://github.com/Disservin/fastchess) until a sequential probability ratio test (SPRT) decides.

```
tools/sprt.py --base main --test my-change --book UHO_Lichess_4852_v1.epd
```

**Defaults:**
- time control 8+0.08, one thread and 16 MiB of hash per engine;
- game pairs with colours swapped, from the [UHO_Lichess_4852_v1](https://github.com/official-stockfish/books) book, whose positions are unbalanced so that fewer games are drawn;
- openings in random order, with a seed derived from the two commits, so that a rerun plays the same openings;
- the SPRT is on normalized Elo with bounds [0, 3], α = β = 0.05, and pentanomial statistics. H1 accepted means the change gains.

For a simplification, which only has to show that it loses nothing, use `--elo0 -3 --elo1 0`. `--games N` plays a fixed number of games instead of an SPRT.

**Decided games:** games are played to the end unless `--adjudicate` is given. Then a game counts as won once both engines have seen the same side at least 3.00 ahead for three moves each, and as drawn once neither has seen a side more than 0.10 ahead for eight moves each, from move 34 on; `--adjudicate 400` asks for 4.00. (The rules are those of Stockfish's test framework, the scores our own.) Applied afterwards to 3,000 finished games at 8+0.08, these rules would have saved 17% of the time and changed 0.1% of the results. The engines must show scores in which 1.00 wins every second game, as Ferrook does since version 0.5.0: before, a score meant less the fewer pieces were left. With 0.4.2's network the rules would have changed more, 0.7% of the results of another 3,000 games. Let a change that matters most in won or drawn endings play its games out.

**What it checks:** each binary's `bench` node count must match the last `Bench: <nodes>` line of its commit message, when there is one; otherwise the test does not start.

**Results:** they go into `~/ferrook-sprt/results/<date>-<time>-<base>-<test>/` (`--workdir` moves them):
- the games (`games.pgn`), fastchess's output and log;
- its state, for `--resume`;
- `summary.json` with the commits, settings, machine and result.

The last line printed is the result in one line, for the commit message of the change. For example, from the first run of the pipeline check below, in which the test side had twice the time and lost one game on time:

```
SPRT [0.00, 3.00] nElo at 8+0.08 vs 4+0.04: H1 accepted after 1144 games, LLR 2.94; Elo +98.53 ± 17.80, nElo +117.63 ± 20.13; Ptnml [35, 50, 206, 126, 155]; test lost 1 on time, crashed 0; test e73853d0, base e73853d0
```

Each ± is the half-width of a 95% interval. Ptnml counts the game pairs in which the test side scored 0, ½, 1, 1½ and 2 points. A side that lost on time or crashed is named before the commits.

**On a shared machine:** `--idle-cores N` plays one game per core on the N least busy cores, pinned, and `--avoid` keeps cores out of the choice:

```
tools/sprt.py --base main --test my-change --book UHO_Lichess_4852_v1.epd \
    --idle-cores 32 --avoid 64-95,100 --workdir /data/ferrook-sprt
```

`--idle-cores` reads Linux's `/proc/stat`. Elsewhere, name the cores with `--cores`, one game per core. On Windows, the scripts also keep the machine awake while they run.

**Requirements:**
- Python 3 with only its standard library (tested with 3.12, 3.13 and 3.15), git, rustup and fastchess (tested with 1.8.3-alpha), on Linux, macOS or Windows;
- the book, unzipped. Check its SHA-384 against `books.json` in the books repository.

## `spsa.py`: tuning the search's parameters

`spsa.py` tunes numeric parameters of the search by simultaneous perturbation stochastic approximation (SPSA; Spall 1992, IEEE Transactions on Automatic Control; CPW, "SPSA"), in the form OpenBench's tuner uses. It builds one engine with the `tune` feature, which makes every parameter in `crates/ferrook/src/tune.rs` a UCI option, and plays it against itself:

1. Each iteration gives every parameter a random sign. One engine plays with every value moved by +c in its sign's direction, the other by −c. Integer values are rounded up or down at random, so that their mean stays where it was.
2. After a batch of game pairs (8 by default), every value moves by r · c · (wins − losses) · sign, counting the first engine's wins and losses.
3. c shrinks with the iteration k as k^−0.101, and the step a = r · c² as (A + k)^−0.602, with A a tenth of the iterations (Spall's exponents). Each parameter's c and r are set so that they end at its c_end and r_end.

The parameter file takes one line per parameter, as OpenBench does:

```
# name, int, start, min, max, c_end, r_end
RfpMargin, int, 80, 20, 200, 8, 0.002
```

```
tools/spsa.py --commit my-branch --params tune.txt --book UHO_Lichess_4852_v1.epd \
    --iterations 2000 --idle-cores 64 --batch-cores 8
```

Batches run side by side, one per group of `--batch-cores` cores. Each starts from the values current when it starts, and its result is applied when it ends, so no batch waits for another. The run directory, under `<workdir>/spsa/`, holds `state.json`, rewritten after each batch (`--resume` continues from it), and `log.csv`, the values after each batch. The tuner prints the final values in the parameter file's format. `--adjudicate` ends decided games early, as it does for `sprt.py`.

A tuned value is only a candidate: it is kept if an SPRT of the tuned engine against the untuned one passes. The `tune` build with every option at its default searches as the normal build does; CI checks that their bench counts agree.

## `large-pages.ps1`: large memory pages on Windows

Windows gives large memory pages only to accounts that have the right "Lock pages in memory". The CI runs this script on its Windows machine: it adds an account, gives it the right, and runs the memory's tests and the engine as that account. It is not meant for a machine that somebody uses, as it changes the machine's accounts and rights.

## Checking the pipeline itself

Before relying on it, the pipeline was run on questions whose answers are known. Every run used one build of the same commit on both sides, so the only difference was the one put there on purpose.

| Test | Expected | Result |
|---|---|---|
| Test side 8+0.08, base side 4+0.04, SPRT [0, 3] | H1: more time is stronger | H1 accepted after 1,144 games, LLR 2.94. Elo +98.5 ± 17.8, nElo +117.6 ± 20.1; Ptnml [35, 50, 206, 126, 155] |
| Test side 4+0.04, base side 8+0.08, SPRT [0, 3] | H0 | H0 accepted after 1,050 games, LLR −2.95. Elo −102.5 ± 18.2, nElo −125.6 ± 21.0; Ptnml [143, 114, 193, 51, 24] |
| Both sides 8+0.08, 20,000 games | a 95% interval containing 0: no bias between the two engine slots | 20,000 games played. Elo −0.2 ± 1.9, nElo −0.6 ± 4.8; Ptnml [225, 647, 8282, 608, 238] |

They ran on 8 December 2026 on an AMD EPYC Milan test machine, with fastchess 1.8.3-alpha and one game per core, pinned: the two controls on 32 cores with commit `e73853d`, the A/A run on 28 cores with commit `ce6c9e9`.

The A/A run needed that later commit. A first attempt on `e73853d` was stopped after 167 games, two of which had been lost on time; the positive control had lost one on time too. The engine was at fault: it started iterations it could not finish. `ce6c9e9` fixed that and passed its own SPRT (H1 after 2,346 games, Elo +42.7 ± 11.4). None of the A/A run's 20,000 games was lost on time.

The A/A interval rules out a bias between the two engine slots of more than about 2 Elo (5 nElo). It does not rule out one as small as the SPRT bounds: 3 nElo is about 1.2 Elo in these games.
