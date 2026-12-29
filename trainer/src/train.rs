// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `train`: trains an evaluation network with bullet, on a GPU.
//!
//! ```text
//! train --id <name> --out <dir>
//!       (--data <file> | --binpack <file> | --binpack-bt6 <file> | --games <folder>)...
//!       [--decoders 4]
//!       [--scored <file>... [--scored-share <x>]]
//!       [--buckets none] [--outputs 1] [--stacks <a>x<b>] [--dual] [--skip] [--shared-stacks]
//!       [--sparsity 0] [--hidden 512]
//!       [--superbatches 40] [--wdl 0.4] [--wdl-end <x>] [--power 2] [--above 1]
//!       [--men <8 parts>] [--losing-captures]
//!       [--lr 0.001] [--lr-step 18 | --lr-end <x> [--lr-geometric]
//!       [--lr-first <n>] [--lr-last <n>]]
//!       [--batch 16384] [--beta1 0.9] [--beta2 0.999] [--threads 4]
//!       [--threats] [--threat-width <n>] [--threat-clip 127]
//!       [--save-every 10] [--resume <checkpoint>]
//! ```
//!
//! The network is a perspective network, `(768 -> hidden)x2 -> 1`, as
//! bullet's documentation describes ("NNUE Basics"): the inputs are piece
//! and square from each side's point of view, one hidden layer per side
//! with the same weights, activated by the squared clipped ReLU, and the
//! output reads the side to move's half first.
//!
//! `--buckets kb4` gives the inputs king buckets, as bullet's
//! `ChessBucketsMirrored` defines them: each side's king square picks one
//! of four sets of 768 inputs (or of eight with `kb8`, twelve with `kb12`,
//! 32 with `kb32`; see `netfile.rs` for the layouts), and a side whose king
//! stands on files e–h sees the board mirrored left to right. `kb12q` has
//! the twelve sets of `kb12` twice, the second time for a side whose
//! opponent has a queen, as the M7 clean-room report on networks found in
//! Stockfish: what a king's square is worth depends on it. `kb32h` has the
//! 32 of `kb32` three times: for a side whose opponent has neither queen nor
//! rook left, a rook, but no queen, or a queen. (A third set is an idea of
//! Stockfish's, SFNNv19, which wants neither side to have a queen or a rook
//! for its lowest.)
//! As in bullet's `examples/progression/3_input_buckets.rs`, a factoriser,
//! 768 columns shared by every bucket, trains alongside the buckets and is
//! added into each when the network is saved, so that rare king squares
//! still learn what the common ones share; the hidden weights and the
//! factoriser are clipped to ±0.99, so their sum stays within ±1.98.
//!
//! `--outputs 8` gives the output layer eight buckets, chosen by the number
//! of pieces on the board as bullet's `MaterialCount` does (two to five
//! pieces, kings included, use the first, and so on by fours), as in
//! bullet's `examples/progression/2_output_buckets.rs`: positions with few
//! pieces get output weights of their own. `--outputs 2` and `4` split the
//! pieces the same way into fewer, wider ranges (by 16 and by 8).
//!
//! `--stacks 16x32` (with `--outputs 8`) puts a stack of small dense layers
//! in each output bucket's place, as in bullet's
//! `examples/progression/4_multi_layer.rs`: each side's hidden layer is
//! activated by the clipped ReLU, its two halves are multiplied pairwise,
//! and the two sides' products (side to move first) feed a layer of 16
//! neurons, then one of 32, both activated by the squared clipped ReLU, then
//! the output, each layer's weights picked by the output bucket. The engine
//! computes those layers in integers (`Stacks` in `nnue.rs`), so they are
//! saved as it reads them: weights as rounded `i8` times 64, one row per
//! neuron, and biases as `i32` times 64 × 127, after the hidden layer's
//! `i16`s, in format 2 of the network file.
//!
//! `--dual` lets the layer of 32 read each of the 16 neurons twice, its value
//! and its square, both clipped: a neuron then tells more, and one below zero
//! something, too. `--skip` lets the output read what the layer of 32 reads,
//! beside that layer. The M7 clean-room report found the first in Stockfish,
//! Stormphrax and PlentyChess, and both together in Stockfish and PlentyChess.
//!
//! `--shared-stacks` trains each stack's layers as a part shared by every
//! stack plus the stack's own, as the M7 clean-room report describes
//! nnue-pytorch (a zero-initialised factor shared by all stacks, on the
//! first layer) and Viridithas (a per-bucket part plus a part shared by all
//! buckets on its later layers, merged at export): the shared parts start
//! at zero, each part is clipped to ±0.99, and the shared parts are added
//! into every stack when the network is saved, which gives the same network
//! (each layer is linear before its activation). The stacks of few pieces,
//! whose positions are rare, then start from what the others learn.
//!
//! `--sparsity <x>` adds `x` times the mean of the products to the loss, as
//! bullet's `examples/advanced` does with 0.005: more of them are zero then,
//! and the engine skips the groups of four that are.
//!
//! `--rounded`, for networks with stacks, trains with the numbers that the
//! engine calculates with, so that the network learns to do with them: the
//! first layer's weights in steps of 1/255, those of the threat inputs in
//! steps of 1/510, as `finish` writes them, the products in steps of 1/254,
//! what the small layers pass on in steps of 1/127, and their weights in
//! steps of 1/64. The gradient goes through each rounding as if it were not
//! there ("straight through": Bengio, Léonard and Courville, "Estimating or
//! propagating gradients through stochastic neurons for conditional
//! computation", arXiv:1308.3432, 2013), by bullet's `faux_quantise`, so the
//! exact weights go on moving. The trainers of Stockfish (nnue-pytorch),
//! Caissa and Cinder do so for all or nearly all of a training, as the
//! clean-room reports say. Here it is meant for the last part of a long one:
//! the longer that is, the more finely the weights balance each other, and
//! the more their rounding costs.
//!
//! `--own-kernels` computes the first layer of such a network, and its
//! gradient, with kernels of the trainer's own on an NVIDIA card (`first.rs`):
//! the same numbers up to the rounding of sums, in well under half the time
//! of a whole training step. It needs king buckets and threats that feed all
//! of the hidden units.
//!
//! `--threats`, with king buckets, adds the threat and pawn-pair inputs of
//! `ferrook_core::threats`. They are an input of their own, with lists and
//! weights beside the piece squares' (`threat_inputs.rs`), and feed the
//! first `--threat-width` units of each side's hidden layer, all of them if
//! that is not given. Listing them takes far longer than the piece squares,
//! so `batches.rs` prepares whole batches side by side on `--threads`
//! threads, where bullet's loader splits each batch among them.
//!
//! The network is trained on
//! `wdl * result + (1 - wdl) * sigmoid(score / 400)`, with `wdl` 0.4
//! unless `--wdl` says otherwise (in the clean lineage it beat 0.75 by
//! SPRT on the same data); `--wdl-end` moves it linearly to another value
//! by the last superbatch (for example to 1.0, the game result alone, as
//! engines whose labels come from shallow searches do at the end of
//! training, by the M7 clean-room report). The loss is the square of the
//! distance to that target, or with `--power` another power of it. With
//! `--above 1.2` it weighs so many times as much where the network expects
//! more than the target, as in Stockfish's trainer and in PlentyChess's. The
//! network is saved quantised: the hidden layer's weights and biases times
//! [`QA`], the output weights times [`QB`], the output bias times
//! `QA * QB`, all as rounded `i16`. The engine reads that layout in
//! `crates/ferrook/src/nnue.rs`.
//!
//! The setup follows bullet's `examples/simple.rs` (MIT licence, Jamie
//! Whiting): 16,384 positions a batch, 6,104 batches a superbatch (100
//! million positions), AdamW, and a learning rate cut tenfold every
//! `--lr-step` superbatches. With `--lr-end` it falls along a cosine instead,
//! from `--lr` to that value over the whole run, as in bullet's
//! `examples/progression`; with `--lr-geometric` too, by the same factor every
//! superbatch, so that it stays between 4e-6 and 2e-6 for as long as between
//! 4e-4 and 2e-4, where a cosine is above half its start for half the run. A
//! long training whose data change on the way is several runs, each resumed
//! from the one before with other files: `--lr-last` then names the
//! superbatch at which the rate will have come down to `--lr-end`, after the
//! last of them. Such a run can also begin a new fall from a rate of its own,
//! `--lr`: `--lr-first` names its first superbatch (a warm restart: Loshchilov
//! and Hutter, "SGDR", ICLR 2017, arXiv:1608.03983; Caissa's trainer can do
//! it, too).
//!
//! With larger batches (`--batch`) the same positions take less time, as each
//! batch moves every weight once. By the scaling rule of Malladi, Lyu,
//! Panigrahi and Arora ("On the SDEs and Scaling Rules for Adaptive Gradient
//! Algorithms", NeurIPS 2022), batches n times larger want a learning rate
//! the square root of n times higher, and 1 - `--beta1` and 1 - `--beta2`
//! n times larger. (The paper also divides Adam's epsilon by the square root
//! of n; bullet's, 1e-8, stays as it is.)
//!
//! With `--check <checkpoint dir> --fens <file>`, it trains nothing: it
//! loads the checkpoint and prints bullet's own evaluation of each FEN in
//! the file, in centipawns, computed in floating point, to compare with the
//! engine's integer evaluation of the quantised network.
//!
//! Data comes from `convert` or `binpack`, already shuffled (`--data`), from
//! Stockfish-format binpacks of games such as the Lc0 data of the fast
//! lineage (`--binpack`), and from folders of the games that `ferrook
//! datagen` records (`--games`); `--decoders` threads replay the games of the
//! last two on the way (see `unpack.rs`). `--binpack-bt6` takes a binpack
//! whose scores come from Lc0's network BT6 and puts them on the scale of
//! those of its network BT4 (`scores.rs`).
//! All are mixed in proportion to their positions (see `mixed.rs`). Files of
//! positions that no game led to, but a search (`binpack --tree`), go into
//! the same mixture as `--scored`: `result` is then what their score lets
//! expect, and `--scored-share` sets how much of the samples they are. With
//! `--men` only a part of all these positions is read, another one for each
//! output bucket: eight numbers up to 1, from the fewest men to the most, such
//! as `--men 0.1,0.3,0.7,1,1,1,1,0.7` (see `men.rs`). With
//! `--losing-captures` the positions of binpacks are read, too, that a game
//! went on from with a capture that lost material (`exchange.rs`), as in
//! trainings of Stockfish in 2024 and of PlentyChess: no search plays such a
//! capture first, so the network has to judge these positions as they stand.
//! Checkpoints go to
//! `<out>/<id>-<superbatch>/`, every ten superbatches, or every
//! `--save-every`, and at the end. `--resume <checkpoint>`, with the options
//! of the training that wrote it, goes on after that checkpoint, at the same
//! place in the data. The final checkpoint is also packed into the engine's network file,
//! `<id>.nnue` beside its `quantised.bin`: the same weights after a header
//! that names the layout (`netfile.rs`; `pack` does it for any other
//! checkpoint).

mod batches;
mod board;
mod checkpoints;
mod exchange;
mod expected;
mod filter;
mod first;
mod games;
mod men;
mod mixed;
mod netfile;
mod packs;
mod scores;
mod symmetry;
mod threat_inputs;
mod unpack;

use std::cell::RefCell;
use std::process::ExitCode;
use std::sync::OnceLock;

use bullet_compiler::tensor::TValue;
use bullet_lib::{
    game::{
        inputs::{Chess768, ChessBucketsMirrored, SparseInputType},
        outputs::{MaterialCount, OutputBuckets},
    },
    nn::{
        ExecutionContext, InitSettings, ModelNode, Shape,
        optimiser::{AdamW, AdamWOptimiser, AdamWParams, Optimiser},
    },
    trainer::{
        save::SavedFormat,
        schedule::{
            TrainingSchedule, TrainingSteps,
            lr::{self, LrScheduler},
            wdl::{self, WdlScheduler},
        },
        settings::LocalSettings,
    },
    value::{NoOutputBuckets, ValueTrainerBuilder},
};
use bullet_trainer::{
    model::{Affine, ModelBuilder, ModelEvaluator, ModelInputs, ModelInputsMapper},
    reader::DataReader,
    run::{self, HostPool, Step},
};
use bulletformat::{BulletFormat, ChessBoard};

use batches::Batches;
use checkpoints::Checkpoints;
use men::ByMen;
use mixed::Mixed;
use netfile::{Layout, QA, QB, SCALE, Stacks, set_against};
use unpack::{Unpacked, Wanted};

/// The positions of a superbatch: 6,104 batches of 16,384.
const POSITIONS: usize = 6_104 * 16_384;

/// The clipping of the hidden weights and the factoriser in a bucketed
/// network, as in bullet's input-bucket example.
const FACTORISED_CLIP: f32 = 0.99;
/// The default bound of the threat weights, in int8 at the accumulator's
/// scale (QA): the whole int8 range, so that they are saved as int8 (header
/// byte 41 is `netfile::THREATS_INT8`). `--threat-clip` lowers it.
const THREAT_CLIP: usize = 127;
/// The scale of the stack layers' weights (int8): 64 per 1.0, as in
/// bullet's multi-layer example.
const QW: i16 = 64;
/// The scale of the stack layers' sums and biases (int32): QW times the
/// byte inputs' 127 per 1.0, as the engine computes them.
const QS: i32 = 127 * QW as i32;

const USAGE: &str = "usage: train --id <name> --out <dir> (--data <file> | --binpack <file> | --binpack-bt6 <file> | --games <folder>)... [--decoders <n>] [--scored <file>... [--scored-share <x>]] \
                     [--buckets <none|kb4|kb8|kb12|kb12q|kb32|kb32h>] [--outputs <1|2|4|8>] [--stacks <a>x<b>] [--dual] [--skip] [--shared-stacks] [--sparsity <x>] [--rounded] [--own-kernels] [--threats] [--threat-width <n>] [--threat-clip <n>] [--hidden <n>] [--superbatches <n>] [--wdl <x>] [--wdl-end <x>] [--power <x>] [--above <x>] [--men <8 parts>] [--losing-captures] [--lr <x>] \
                     [--lr-step <n> | --lr-end <x> [--lr-geometric] [--lr-first <n>] [--lr-last <n>]] [--batch <n>] [--beta1 <x>] [--beta2 <x>] [--threads <n>] [--save-every <n>] [--resume <checkpoint>]";

struct Options {
    id: String,
    out: String,
    data: Vec<String>,
    /// Files of positions that no game led to, trained on the result their
    /// score lets expect (`--scored`; needs `--threats`).
    scored: Vec<String>,
    /// Their share of the samples, if not what they are of all positions.
    scored_share: Option<f64>,
    /// Binpacks (`--binpack`) and folders of records (`--games`) whose games
    /// are decoded on the way, and by how many threads.
    binpacks: Vec<String>,
    /// Binpacks with the scores of Lc0's network BT6 (`--binpack-bt6`).
    by_bt6: Vec<String>,
    games: Vec<String>,
    decoders: usize,
    layout: Layout,
    outputs: usize,
    /// The widths of the two dense layers of each output bucket's stack, if
    /// the network has stacks (`--stacks 16x32`), and what they read
    /// (`--dual`, `--skip`).
    stacks: Option<Stacks>,
    /// Whether each stack's layers train as a part shared by every stack
    /// plus the stack's own (`--shared-stacks`), merged when saved.
    shared_stacks: bool,
    /// What the mean of the stacks' inputs weighs in the loss.
    sparsity: f32,
    /// Whether the training computes with the numbers that the engine will
    /// have (`--rounded`).
    rounded: bool,
    /// Whether the first layer has kernels of the trainer's own instead of
    /// bullet's (`--own-kernels`, see `first.rs`): the same numbers, sooner.
    own_kernels: bool,
    /// Whether the network has the threat and pawn-pair inputs
    /// (`--threats`; needs king buckets).
    threats: bool,
    /// The hidden units the threat inputs feed, the first of each side's
    /// layer (`--threat-width`; all of them if not given).
    threat_width: Option<usize>,
    /// The threat weights' bound in int8 at the accumulator's scale
    /// (`--threat-clip`, from 1 to 127).
    threat_clip: usize,
    hidden: usize,
    superbatches: usize,
    wdl: f32,
    /// The result weight at the last superbatch, if it should move
    /// linearly from `wdl` to it over the run.
    wdl_end: Option<f32>,
    /// The loss is the distance to the target to this power.
    power: f32,
    /// What the loss weighs where the network expects more than the target.
    above: f32,
    /// Which part of the positions with so many men is read, if not all.
    men: Option<ByMen>,
    /// Those too before a capture that lost material.
    losing_captures: bool,
    lr: f32,
    lr_step: usize,
    /// The learning rate at the last superbatch, if it should fall along a
    /// cosine from `lr` to it instead of in steps.
    lr_end: Option<f32>,
    /// By the same factor every superbatch instead of along a cosine.
    lr_geometric: bool,
    /// The superbatch at which it gets there, if later runs go on from this
    /// one's last; otherwise the last superbatch.
    lr_last: Option<usize>,
    /// The superbatch at which the rate is `lr`: the first, or the one with
    /// which a resumed training begins a new fall.
    lr_first: usize,
    /// The positions of a batch, and how much of each of AdamW's two
    /// averages stays from one batch to the next.
    batch: usize,
    beta1: f32,
    beta2: f32,
    threads: usize,
    /// How many superbatches apart checkpoints are.
    save_every: usize,
    /// A checkpoint of the same training to go on from, if it was cut short,
    /// and its superbatch.
    resume: Option<(String, usize)>,
    check: Option<String>,
    fens: Option<String>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        id: String::new(),
        out: String::new(),
        data: Vec::new(),
        scored: Vec::new(),
        scored_share: None,
        binpacks: Vec::new(),
        by_bt6: Vec::new(),
        games: Vec::new(),
        decoders: 4,
        layout: Layout::NONE,
        outputs: 1,
        stacks: None,
        shared_stacks: false,
        sparsity: 0.0,
        rounded: false,
        own_kernels: false,
        threats: false,
        threat_width: None,
        threat_clip: THREAT_CLIP,
        hidden: 512,
        superbatches: 40,
        wdl: 0.4,
        wdl_end: None,
        power: 2.0,
        above: 1.0,
        men: None,
        losing_captures: false,
        lr: 0.001,
        lr_step: 18,
        lr_end: None,
        lr_geometric: false,
        lr_last: None,
        lr_first: 1,
        batch: 16_384,
        beta1: 0.9,
        beta2: 0.999,
        threads: 4,
        save_every: 10,
        resume: None,
        check: None,
        fens: None,
    };
    let (mut dual, mut skip) = (false, false);
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--dual" {
            dual = true;
            continue;
        }
        if arg == "--skip" {
            skip = true;
            continue;
        }
        if arg == "--shared-stacks" {
            options.shared_stacks = true;
            continue;
        }
        if arg == "--rounded" {
            options.rounded = true;
            continue;
        }
        if arg == "--own-kernels" {
            options.own_kernels = true;
            continue;
        }
        if arg == "--threats" {
            options.threats = true;
            continue;
        }
        if arg == "--losing-captures" {
            options.losing_captures = true;
            continue;
        }
        if arg == "--lr-geometric" {
            options.lr_geometric = true;
            continue;
        }
        let value = args.next().ok_or(format!("{arg} needs a value"))?;
        let bad = || format!("{arg} cannot be {value}");
        match arg.as_str() {
            "--id" => options.id = value.clone(),
            "--out" => options.out = value.clone(),
            "--data" => options.data.push(value.clone()),
            "--scored" => options.scored.push(value.clone()),
            "--scored-share" => options.scored_share = Some(value.parse().map_err(|_| bad())?),
            "--binpack" => options.binpacks.push(value.clone()),
            "--binpack-bt6" => options.by_bt6.push(value.clone()),
            "--games" => options.games.push(value.clone()),
            "--decoders" => options.decoders = value.parse().map_err(|_| bad())?,
            "--buckets" => options.layout = Layout::by_name(value).ok_or_else(bad)?,
            "--outputs" => options.outputs = value.parse().map_err(|_| bad())?,
            "--stacks" => options.stacks = Some(netfile::parse_stacks(value)?),
            "--sparsity" => options.sparsity = value.parse().map_err(|_| bad())?,
            "--hidden" => options.hidden = value.parse().map_err(|_| bad())?,
            "--threat-width" => options.threat_width = Some(value.parse().map_err(|_| bad())?),
            "--threat-clip" => options.threat_clip = value.parse().map_err(|_| bad())?,
            "--superbatches" => options.superbatches = value.parse().map_err(|_| bad())?,
            "--wdl" => options.wdl = value.parse().map_err(|_| bad())?,
            "--wdl-end" => options.wdl_end = Some(value.parse().map_err(|_| bad())?),
            "--power" => options.power = value.parse().map_err(|_| bad())?,
            "--above" => options.above = value.parse().map_err(|_| bad())?,
            "--men" => options.men = Some(ByMen::parse(value).ok_or_else(bad)?),
            "--lr" => options.lr = value.parse().map_err(|_| bad())?,
            "--lr-step" => options.lr_step = value.parse().map_err(|_| bad())?,
            "--lr-end" => options.lr_end = Some(value.parse().map_err(|_| bad())?),
            "--lr-first" => options.lr_first = value.parse().map_err(|_| bad())?,
            "--lr-last" => options.lr_last = Some(value.parse().map_err(|_| bad())?),
            "--batch" => options.batch = value.parse().map_err(|_| bad())?,
            "--beta1" => options.beta1 = value.parse().map_err(|_| bad())?,
            "--beta2" => options.beta2 = value.parse().map_err(|_| bad())?,
            "--threads" => options.threads = value.parse().map_err(|_| bad())?,
            "--save-every" => options.save_every = value.parse().map_err(|_| bad())?,
            "--resume" => options.resume = Some((value.clone(), superbatch_of(value)?)),
            "--check" => options.check = Some(value.clone()),
            "--fens" => options.fens = Some(value.clone()),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if let Some(stacks) = &mut options.stacks {
        *stacks = Stacks {
            dual,
            skip,
            ..*stacks
        };
    } else if dual || skip {
        return Err("--dual and --skip need --stacks".into());
    }
    if !options.threats && (options.threat_width.is_some() || options.threat_clip != THREAT_CLIP) {
        return Err("--threat-width and --threat-clip need --threats".into());
    }
    if let Some(width) = options.threat_width
        && (width == 0 || width > options.hidden || !width.is_multiple_of(64))
    {
        return Err(format!(
            "--threat-width must be a multiple of 64 up to the hidden width ({}), not {width}",
            options.hidden
        ));
    }
    if options.sparsity.is_nan()
        || options.sparsity < 0.0
        || options.sparsity > 0.0 && options.stacks.is_none()
    {
        return Err("--sparsity needs --stacks, and cannot be negative".into());
    }
    if options.rounded && options.stacks.is_none() {
        return Err("--rounded needs --stacks".into());
    }
    if !(1..=127).contains(&options.threat_clip) {
        return Err(format!(
            "--threat-clip must be from 1 to 127, not {}",
            options.threat_clip
        ));
    }
    if options.own_kernels {
        first_layer_fits(&options)?;
    }
    if !(1.0..=4.0).contains(&options.power) {
        return Err(format!(
            "--power must be from 1 to 4, not {}",
            options.power
        ));
    }
    if !(0.1..=10.0).contains(&options.above) {
        return Err(format!(
            "--above must be from 0.1 to 10, not {}",
            options.above
        ));
    }
    if options.save_every == 0 {
        return Err("--save-every must be at least 1".into());
    }
    if let Some(last) = options.lr_last
        && (last < options.superbatches || options.lr_end.is_none())
    {
        return Err("--lr-last needs --lr-end, and cannot come before --superbatches".into());
    }
    // A run that has not come so far would train before its first rate.
    let begins = options.resume.as_ref().map_or(1, |(_, done)| done + 1);
    let last = options.lr_last.unwrap_or(options.superbatches);
    if !(1..=begins.min(last)).contains(&options.lr_first)
        || (options.lr_first > 1 && options.lr_end.is_none())
    {
        return Err(format!(
            "--lr-first needs --lr-end and a checkpoint of the superbatch before, or a later one; this run begins with {begins}"
        ));
    }
    if options.lr_geometric
        && !options
            .lr_end
            .is_some_and(|end| end > 0.0 && options.lr > 0.0)
    {
        return Err("--lr-geometric needs --lr-end, above 0 like --lr".into());
    }
    if options.losing_captures && options.binpacks.is_empty() && options.by_bt6.is_empty() {
        return Err("--losing-captures needs --binpack or --binpack-bt6".into());
    }
    if options.batch == 0 || !POSITIONS.is_multiple_of(options.batch) {
        return Err(format!(
            "--batch {} does not divide a superbatch, {POSITIONS} positions",
            options.batch
        ));
    }
    if ![options.beta1, options.beta2]
        .iter()
        .all(|beta| (0.0..1.0).contains(beta))
    {
        return Err("--beta1 and --beta2 must be at least 0 and below 1".into());
    }
    if let Some((checkpoint, done)) = &options.resume
        && *done >= options.superbatches
    {
        return Err(format!(
            "{checkpoint} has all {} superbatches",
            options.superbatches
        ));
    }
    if options.check.is_some() != options.fens.is_some() {
        return Err("--check and --fens go together".into());
    }
    if options.check.is_some() {
        return Ok(options);
    }
    if options.id.is_empty() || options.out.is_empty() {
        return Err("--id and --out are required".into());
    }
    let packed = [&options.binpacks, &options.by_bt6, &options.games];
    if options.data.is_empty() && packed.iter().all(|files| files.is_empty()) {
        return Err("give --data or --binpack files, or --games folders".into());
    }
    if options.decoders == 0 {
        return Err("--decoders must be at least 1".into());
    }
    if !options.scored.is_empty() && !options.threats {
        return Err("--scored needs --threats".into());
    }
    if let Some(share) = options.scored_share
        && (options.scored.is_empty() || !(share > 0.0 && share < 1.0))
    {
        return Err(format!(
            "--scored-share needs --scored, and lies between 0 and 1, not {share}"
        ));
    }
    Ok(options)
}

/// Whether the kernels of `first.rs` know the first layer that `options`
/// describe, and this trainer runs where they do.
fn first_layer_fits(options: &Options) -> Result<(), String> {
    let hidden = options.hidden;
    let all_fed = options.threats && options.threat_width.is_none_or(|width| width == hidden);
    let shape = hidden.is_multiple_of(64) && (64..=4096).contains(&hidden);
    if !(options.rounded && all_fed && shape && options.layout.buckets > 1) {
        return Err(
            "--own-kernels needs --rounded, king buckets, and --threats that feed all of the hidden units, 64 to 4096 in steps of 64".into(),
        );
    }
    if 2 * options.threat_clip > first::MOST_THREAT {
        return Err(format!(
            "--own-kernels needs a --threat-clip of at most {}",
            first::MOST_THREAT / 2
        ));
    }
    if !cfg!(any(feature = "cuda", test)) {
        return Err("--own-kernels needs a trainer built with --features cuda".into());
    }
    Ok(())
}

/// The superbatch after which a checkpoint was saved, the number that ends its
/// folder's name.
fn superbatch_of(checkpoint: &str) -> Result<usize, String> {
    checkpoint
        .trim_end_matches(['/', '\\'])
        .rsplit_once('-')
        .and_then(|(_, number)| number.parse().ok())
        .ok_or_else(|| format!("{checkpoint} does not end in a superbatch's number"))
}

/// The loss's power (`--power`), set before the network is built: bullet takes
/// the loss as a plain function, which can hold no value of its own.
static POWER: OnceLock<f32> = OnceLock::new();
/// What the loss weighs where the network expects more than the target
/// (`--above`), if not 1, set alike.
static ABOVE: OnceLock<f32> = OnceLock::new();

/// The distance between the result the network expects, the sigmoid of its
/// `output`, and `target`, to the power [`POWER`], and [`ABOVE`] times that
/// where the network expects more.
fn loss<'a>(output: ModelNode<'a>, target: ModelNode<'a>) -> ModelNode<'a> {
    let mut output = output.sigmoid();
    if let Some(&above) = ABOVE.get() {
        // A distance this much longer has a power `above` times as high.
        let longer = above.powf(1.0 / POWER.get().copied().unwrap_or(2.0));
        output = output + (output - target).relu() * (longer - 1.0);
    }
    match POWER.get() {
        Some(&power) if power != 2.0 => output.power_error(target, power),
        _ => output.squared_error(target),
    }
}

impl Options {
    fn steps(&self) -> TrainingSteps {
        TrainingSteps {
            batch_size: self.batch,
            batches_per_superbatch: POSITIONS / self.batch,
            start_superbatch: self.resume.as_ref().map_or(1, |(_, done)| done + 1),
            end_superbatch: self.superbatches,
        }
    }

    /// The folder of the checkpoint after `superbatch`.
    fn checkpoint(&self, superbatch: usize) -> String {
        format!("{}/{}-{superbatch}", self.out, self.id)
    }

    /// The part of the target that is the game's result. Constant unless
    /// --wdl-end is given: from start to end, the same value when they are
    /// equal.
    fn wdl(&self) -> wdl::LinearWDL {
        wdl::LinearWDL {
            start: self.wdl,
            end: self.wdl_end.unwrap_or(self.wdl),
        }
    }
}

/// How the learning rate falls over the run.
#[derive(Clone, Debug)]
struct Rate {
    /// The superbatches before this fall.
    before: usize,
    fall: Fall,
}

#[derive(Clone, Debug)]
enum Fall {
    /// Tenfold, every so many superbatches.
    Steps(lr::StepLR),
    /// Along a cosine to the last superbatch, or to a later run's.
    Cosine(lr::CosineDecayLR),
    /// By the same factor every superbatch, as far.
    Geometric(lr::ExponentialDecayLR),
}

impl Rate {
    fn new(options: &Options) -> Rate {
        let before = options.lr_first - 1;
        let last = options.lr_last.unwrap_or(options.superbatches) - before;
        let fall = match options.lr_end {
            Some(end) if options.lr_geometric => Fall::Geometric(lr::ExponentialDecayLR {
                initial_lr: options.lr,
                final_lr: end,
                final_superbatch: last,
            }),
            Some(end) => Fall::Cosine(lr::CosineDecayLR {
                initial_lr: options.lr,
                final_lr: end,
                final_superbatch: last,
            }),
            None => Fall::Steps(lr::StepLR {
                start: options.lr,
                gamma: 0.1,
                step: options.lr_step,
            }),
        };
        Rate { before, fall }
    }
}

impl LrScheduler for Rate {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let superbatch = superbatch.saturating_sub(self.before).max(1);
        match &self.fall {
            Fall::Steps(rate) => rate.lr(batch, superbatch),
            Fall::Cosine(rate) => rate.lr(batch, superbatch),
            Fall::Geometric(rate) => rate.lr(batch, superbatch),
        }
    }

    fn colourful(&self) -> String {
        let fall = match &self.fall {
            Fall::Steps(rate) => rate.colourful(),
            Fall::Cosine(rate) => rate.colourful(),
            Fall::Geometric(rate) => rate.colourful(),
        };
        match self.before {
            0 => fall,
            before => format!("{fall}, counted from superbatch {}", before + 1),
        }
    }
}

/// `values` (bullet's weights or biases of every stack, column by column,
/// `rows` neurons a stack) with `shared` (one stack's worth, also column by
/// column) added to every stack's rows of each column.
fn merge_shared(shared: &[f32], rows: usize, mut values: Vec<f32>) -> Vec<f32> {
    let columns = shared.len() / rows;
    let stacked = values.len() / columns;
    for (column, values) in values.chunks_mut(stacked).enumerate() {
        for (row, value) in values.iter_mut().enumerate() {
            *value += shared[column * rows + row % rows];
        }
    }
    values
}

/// The names of the threat inputs' lists, the side to move's first.
const THREAT_LISTS: [&str; 2] = ["stm_threats", "nstm_threats"];

/// `weights` in the steps of 1/`scale` in which the engine has them, for the
/// forward pass alone: the gradient moves them as they are (`--rounded`).
fn as_stored(weights: ModelNode, scale: i16) -> ModelNode {
    weights.faux_quantise(f32::from(scale), true)
}

/// What a small layer passes on, from 0 to 1, in the steps of 1/127 of the
/// engine's bytes, if the training is `rounded`.
fn passed_on(values: ModelNode, rounded: bool) -> ModelNode {
    if rounded {
        values.faux_quantise(127.0, true)
    } else {
        values
    }
}

/// The first layer: each side's hidden units from its piece-square inputs,
/// and the first of them from its threat inputs too, if there are any.
#[derive(Clone, Copy)]
struct Hidden<'a> {
    squares: Affine<'a>,
    /// The threat inputs' weights, and both sides' lists of them.
    threats: Option<(ModelNode<'a>, [ModelNode<'a>; 2])>,
    /// The hidden units a side.
    units: usize,
    /// How many of them the threat inputs feed.
    low: usize,
    /// Whether the numbers are those that the engine will have.
    rounded: bool,
}

impl<'a> Hidden<'a> {
    fn new(builder: &'a ModelBuilder, options: &Options) -> Hidden<'a> {
        let units = options.hidden;
        let low = options.threat_width.unwrap_or(units);
        let columns = 768 * options.layout.buckets;
        let mut squares = builder.new_affine("l0", columns, units);
        if options.stacks.is_some() {
            // As bullet's multi-layer example starts it: a product of two
            // units needs both to be away from zero.
            squares.init_with_effective_input_size(32);
        }
        if options.layout.buckets > 1 {
            let shared = builder.new_weights("l0f", Shape::new(units, 768), InitSettings::Zeroed);
            squares.weights = squares.weights + shared.repeat(options.layout.buckets);
        }
        if options.rounded {
            squares.weights = as_stored(squares.weights, QA);
            squares.bias = as_stored(squares.bias, QA);
        }
        let threats = options.threats.then(|| {
            // Started at the scale of the piece squares' weights.
            let init = InitSettings::Normal {
                mean: 0.0,
                stdev: (2.0 / columns as f32).sqrt(),
            };
            let shape = Shape::new(low, threat_inputs::INPUTS);
            let lists = THREAT_LISTS.map(|name| {
                let shape = Shape::new(threat_inputs::INPUTS, 1);
                builder.new_sparse_input(name, shape, threat_inputs::ROOM)
            });
            let mut weights = builder.new_weights("l0t", shape, init);
            if options.rounded {
                weights = as_stored(weights, 2 * QA);
            }
            (weights, lists)
        });
        Hidden {
            squares,
            threats,
            units,
            low,
            rounded: options.rounded,
        }
    }

    /// The hidden units, activated, of the side to move (0) or the other (1),
    /// whose piece squares are `squares`.
    fn forward(self, side: usize, squares: ModelNode<'a>) -> ModelNode<'a> {
        let Some((weights, lists)) = self.threats else {
            return self.squares.forward(squares).screlu();
        };
        // The units with threats and those without are two layers, one after
        // the other, so that neither carries weights it does not use.
        let low = self.squares.slice(0, self.low).forward(squares) + weights.matmul(lists[side]);
        if self.low == self.units {
            return low.screlu();
        }
        let others = self.squares.slice(self.low, self.units);
        low.screlu().concat(others.forward(squares).screlu())
    }

    /// Hidden units `start` to `end`, not activated, of the side to move (0)
    /// or the other (1), whose piece squares are `squares`.
    fn sums(self, side: usize, squares: ModelNode<'a>, start: usize, end: usize) -> ModelNode<'a> {
        let plain = |start, end| self.squares.slice(start, end).forward(squares);
        match self.threats {
            Some((weights, lists)) if start < self.low => {
                let fed = end.min(self.low);
                let weights = if fed - start == self.low {
                    weights
                } else {
                    weights.slice_rows(start, fed)
                };
                let low = plain(start, fed) + weights.matmul(lists[side]);
                if fed == end {
                    low
                } else {
                    low.concat(plain(fed, end))
                }
            }
            _ => plain(start, end),
        }
    }

    /// A side's input of the stacks: the first half of its hidden units,
    /// each clipped to [0, 1] and multiplied by its counterpart in the
    /// second half, clipped too.
    fn pairwise(self, side: usize, squares: ModelNode<'a>) -> ModelNode<'a> {
        let half = self.units / 2;
        let first = self.sums(side, squares, 0, half).crelu();
        let products = first * self.sums(side, squares, half, self.units).crelu();
        if self.rounded {
            // The engine multiplies units of up to 2 * QA with units of up to
            // QA, takes the nearest multiple of 512, and reads the result, up
            // to 254, as 1.
            products.faux_quantise(f32::from(QA).powi(2) / 256.0, true)
        } else {
            products
        }
    }
}

/// Both sides' lists of one kind of input for a position, filled in pairs.
struct Lists<'a> {
    sides: [&'a mut [i32]; 2],
    count: usize,
}

impl<'a> Lists<'a> {
    fn new(stm: &'a mut [i32], ntm: &'a mut [i32]) -> Lists<'a> {
        Lists {
            sides: [stm, ntm],
            count: 0,
        }
    }

    fn push(&mut self, stm: usize, ntm: usize) {
        self.sides[0][self.count] = stm as i32;
        self.sides[1][self.count] = ntm as i32;
        self.count += 1;
    }

    /// Ends lists that are not full with -1, where bullet stops reading.
    fn end(self) {
        for side in self.sides {
            if let Some(next) = side.get_mut(self.count) {
                *next = -1;
            }
        }
    }
}

/// What turns positions into batches for a network with threat inputs: what
/// bullet's value trainer does for one with piece squares alone, and the
/// threat inputs' lists besides, each as long as it needs to be.
fn threat_batches<I, O>(options: &Options, squares: I, output: O) -> ModelInputsMapper<ChessBoard>
where
    I: SparseInputType<RequiredDataType = ChessBoard>,
    O: OutputBuckets<ChessBoard>,
{
    let columns = Shape::new(squares.num_inputs(), 1);
    let threats = Shape::new(threat_inputs::INPUTS, 1);
    let inputs = ModelInputs::default()
        .add_sparse("stm", columns, squares.max_active())
        .add_sparse("nstm", columns, squares.max_active())
        .add_sparse(THREAT_LISTS[0], threats, threat_inputs::ROOM)
        .add_sparse(THREAT_LISTS[1], threats, threat_inputs::ROOM)
        .add_sparse("buckets", Shape::new(O::BUCKETS, 1), 1)
        .add_dense("targets", Shape::new(1, 1));
    let wdl = options.wdl();
    ModelInputsMapper::build(&inputs, move |position: &ChessBoard, step: Step, lists| {
        let (((((stm, ntm), stm_threats), ntm_threats), bucket), target) = lists;
        let mut lists = Lists::new(stm, ntm);
        squares.map_features(position, |ours, theirs| lists.push(ours, theirs));
        lists.end();
        let mut lists = Lists::new(stm_threats, ntm_threats);
        threat_inputs::list(position, |ours, theirs| lists.push(ours, theirs));
        lists.end();
        bucket[0] = i32::from(output.bucket(position));
        let expected = 1.0 / (1.0 + (-f32::from(position.score()) / SCALE as f32).exp());
        let part = wdl.blend(step.batch(), step.superbatch(), step.final_superbatch());
        // A position that no game led to has a mark instead of a result.
        let result = match position.extra[0] {
            0 => position.result(),
            mark => mixed::points(mark),
        };
        target[0] = part * result + (1.0 - part) * expected;
    })
}

/// Trains a network with threat inputs on the positions of `reader`. The loop
/// is bullet's, which its value trainer uses too; what to keep of the
/// training is decided in `checkpoints.rs`.
fn train_with_threats(
    options: &Options,
    optimiser: &mut Optimiser<ExecutionContext, AdamWOptimiser>,
    batches: ModelInputsMapper<ChessBoard>,
    reader: impl DataReader<ChessBoard>,
    format: &[SavedFormat],
) -> Result<(), String> {
    std::fs::create_dir_all(&options.out).map_err(|error| format!("{}: {error}", options.out))?;
    let folder = |superbatch| options.checkpoint(superbatch);
    let checkpoints = RefCell::new(Checkpoints::new(&folder, options.save_every, format));
    let batches = Batches {
        reader,
        mapper: batches,
        threads: options.threads,
    };
    let schedule = run::TrainingSchedule {
        steps: options.steps(),
        lr_schedule: Rate::new(options).boxed(),
        log_rate: 128,
        track_grad_norms: false,
    };
    run::train(
        optimiser,
        schedule,
        batches,
        |_, step, loss| checkpoints.borrow_mut().batch_done(step, loss),
        |optimiser, step| checkpoints.borrow().superbatch_done(optimiser, step),
    )
    .map_err(|error| format!("{error:?}"))
}

/// The evaluation of `fen` by a network with threat inputs, as bullet
/// computes it.
fn evaluate_with_threats(
    optimiser: &Optimiser<ExecutionContext, AdamWOptimiser>,
    batches: &ModelInputsMapper<ChessBoard>,
    fen: &str,
) -> Result<f32, String> {
    let position: ChessBoard = format!("{fen} | 0 | 0.0")
        .parse()
        .map_err(|error| format!("{fen}: {error}"))?;
    let failed = |error| format!("{fen}: {error:?}");
    let device = optimiser.device();
    let pool = HostPool::new(device.clone());
    let batch = batches.map(&pool, &[position], Step::default(), 1);
    let batch = batch.and_then(|batch| batch.to_device(&device));
    let mut evaluator =
        ModelEvaluator::new(optimiser.definition(), device.clone()).map_err(failed)?;
    evaluator
        .load_device_weights(optimiser.weights())
        .map_err(failed)?;
    let batch = batch.map_err(failed)?;
    let outputs = evaluator.evaluate(&batch).map_err(failed)?;
    match outputs["output"].to_host().map_err(failed)? {
        TValue::F32(values) => Ok(values[0]),
        other => Err(format!("{fen}: an output of type {:?}", other.dtype())),
    }
}

fn train(options: &Options) -> Result<(), String> {
    POWER.get_or_init(|| options.power);
    if options.above != 1.0 {
        ABOVE.get_or_init(|| options.above);
    }
    if options.threats && options.layout == Layout::NONE {
        return Err(
            "--threats needs king buckets (--buckets kb4, kb8, kb12, kb12q, kb32 or kb32h)".into(),
        );
    }
    if options.layout == Layout::NONE {
        return run(options, Chess768);
    }
    let kings = ChessBucketsMirrored::new(options.layout.squares);
    match options.layout.sets {
        1 => run(options, kings),
        sets => run(options, InSets(kings, sets)),
    }
}

/// King buckets in several sets, by what the opponent has left (see
/// [`Layout::sets`]): each set's columns follow the ones of the set before.
#[derive(Clone, Copy, Debug)]
struct InSets(ChessBucketsMirrored, usize);

impl InSets {
    /// The sets that the side to move and the other side use.
    fn of(&self, position: &ChessBoard) -> [usize; 2] {
        // bulletformat's pieces: the kind in the low three bits, 8 for the
        // side that is not to move.
        let kinds = position
            .into_iter()
            .fold(0u16, |kinds, (piece, _)| kinds | 1 << piece);
        let against = |side: u16| {
            let has = |kind: u16| kinds >> (kind + side) & 1 != 0;
            set_against(self.1, has(4), has(3))
        };
        [against(8), against(0)]
    }
}

impl SparseInputType for InSets {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        self.1 * self.0.num_inputs()
    }

    fn max_active(&self) -> usize {
        self.0.max_active()
    }

    fn map_features<F: FnMut(usize, usize)>(&self, position: &ChessBoard, mut add: F) {
        let [ours, theirs] = self.of(position).map(|set| set * self.0.num_inputs());
        self.0
            .map_features(position, |stm, ntm| add(stm + ours, ntm + theirs));
    }

    fn shorthand(&self) -> String {
        format!("{} in {} sets", self.0.shorthand(), self.1)
    }

    fn description(&self) -> String {
        "King buckets in sets by what the opponent has left".to_string()
    }
}

fn run<I>(options: &Options, inputs: I) -> Result<(), String>
where
    I: SparseInputType<RequiredDataType = ChessBoard> + Copy,
{
    let hidden = options.hidden;
    let buckets = options.layout.buckets;
    let outputs = options.outputs;
    let factorised = buckets > 1;
    let threats = options.threats;
    // The engine sees plain bucketed weights, `hidden` values an input: the
    // factoriser is added into every bucket's columns.
    let hidden_weights = SavedFormat::id("l0w").transform(move |store, mut weights| {
        if factorised {
            // The bucketed weights are `buckets` blocks the size of the
            // factoriser, each of which gets the factoriser added.
            let shared = store.get("l0f").values.f32();
            for block in weights.chunks_mut(shared.len()) {
                for (weight, add) in block.iter_mut().zip(shared.iter()) {
                    *weight += add;
                }
            }
        }
        weights
    });
    // bullet keeps the output weights input by input; the engine reads
    // them bucket by bucket, as bullet's output-bucket example saves them.
    let output_weights = SavedFormat::id("l1w").round().quantise::<i16>(QB);
    let output_weights = if outputs > 1 {
        output_weights.transpose()
    } else {
        output_weights
    };
    // The threat weights, clipped to the int8 range at the accumulator's
    // scale, are saved as int8 after the bucketed weights.
    let threat_weights = threats.then(|| SavedFormat::id("l0t").round().quantise::<i8>(QA));
    let mut save: Vec<SavedFormat> = if options.stacks.is_some() {
        // bullet's multi-layer example, with every later layer quantised as
        // the engine computes it: int8 weights at QW, transposed to one row
        // per neuron, and int32 biases at QS.
        // With --shared-stacks, each layer's shared part is added into every
        // stack's first.
        let Stacks { first, second, .. } = options.stacks.unwrap_or_default();
        let shared = options.shared_stacks;
        let merged = move |id: &'static str, rows: usize| {
            let format = SavedFormat::id(id);
            if shared {
                let part = format!("{}f{}", &id[..2], &id[2..]);
                format.transform(move |store, values| {
                    merge_shared(store.get(&part).values.f32(), rows, values)
                })
            } else {
                format
            }
        };
        let dense = |id, rows| merged(id, rows).transpose().round().quantise::<i8>(QW);
        let bias = |id, rows| merged(id, rows).round().quantise::<i32>(QS);
        vec![
            hidden_weights.round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            dense("l1w", first),
            bias("l1b", first),
            dense("l2w", second),
            bias("l2b", second),
            dense("l3w", 1),
            bias("l3b", 1),
        ]
    } else {
        vec![
            hidden_weights.round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            output_weights,
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ]
    };
    if let Some(format) = threat_weights {
        save.insert(1, format);
    }

    // What every trainer does once built: clipping, then checking or
    // training, then packing the final checkpoint.
    macro_rules! train_with {
        ($trainer:ident, $output:expr) => {{
            let batches = threats.then(|| threat_batches(options, inputs, $output));
            let plain = AdamWParams {
                beta1: options.beta1,
                beta2: options.beta2,
                ..Default::default()
            };
            $trainer.optimiser.set_params(plain);
            if factorised {
                let clipped = AdamWParams {
                    max_weight: FACTORISED_CLIP,
                    min_weight: -FACTORISED_CLIP,
                    ..plain
                };
                $trainer.optimiser.set_params_for_weight("l0w", clipped);
                $trainer.optimiser.set_params_for_weight("l0f", clipped);
            }
            if threats {
                let bound = options.threat_clip as f32 / QA as f32;
                let clipped = AdamWParams {
                    max_weight: bound,
                    min_weight: -bound,
                    ..plain
                };
                $trainer.optimiser.set_params_for_weight("l0t", clipped);
            }
            if options.shared_stacks {
                // Each part within ±0.99, so that their sum, saved as int8
                // times 64, stays within ±127.
                let clipped = AdamWParams {
                    max_weight: FACTORISED_CLIP,
                    min_weight: -FACTORISED_CLIP,
                    ..plain
                };
                for id in ["l1w", "l1fw", "l2w", "l2fw", "l3w", "l3fw"] {
                    $trainer.optimiser.set_params_for_weight(id, clipped);
                }
            }
            if let (Some(checkpoint), Some(fens)) = (&options.check, &options.fens) {
                $trainer.load_from_checkpoint(checkpoint);
                let text =
                    std::fs::read_to_string(fens).map_err(|error| format!("{fens}: {error}"))?;
                for fen in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
                    let output = match &batches {
                        Some(batches) => evaluate_with_threats(&$trainer.optimiser, batches, fen)?,
                        None => $trainer.eval(fen),
                    };
                    println!("{fen} | {:.2}", output * SCALE as f32);
                }
                return Ok(());
            }
            if let Some((checkpoint, done)) = &options.resume {
                $trainer.load_from_checkpoint(checkpoint);
                println!("going on from superbatch {done}, {checkpoint}");
            }
            let schedule = TrainingSchedule {
                net_id: options.id.clone(),
                eval_scale: SCALE as f32,
                steps: options.steps(),
                wdl_scheduler: options.wdl(),
                lr_scheduler: Rate::new(options),
                save_rate: options.save_every,
            };
            let settings = LocalSettings {
                threads: options.threads,
                test_set: None,
                output_directory: &options.out,
                batch_queue_size: 64,
            };
            let (binpacks, folders) = (&options.binpacks, &options.games);
            let by_bt6 = &options.by_bt6;
            let packed = if binpacks.is_empty() && by_bt6.is_empty() && folders.is_empty() {
                None
            } else {
                Some(Unpacked::new(
                    binpacks,
                    by_bt6,
                    folders,
                    options.decoders,
                    Wanted {
                        men: options.men,
                        losing_captures: options.losing_captures,
                    },
                )?)
            };
            if let Some(games) = &packed {
                println!("about {} positions in games to replay", games.positions());
            }
            let share = options.scored_share;
            let data = Mixed::new(&options.data, packed, &options.scored, share, options.men)?;
            println!("{} positions of data", data.positions());
            match batches {
                Some(batches) => {
                    train_with_threats(options, &mut $trainer.optimiser, batches, data, &save)?
                }
                None => $trainer.run(&schedule, &settings, &data),
            }
            pack_final(options)
        }};
    }

    // A trainer whose output layer has `$n` buckets, chosen by material.
    macro_rules! bucketed_output {
        ($n:literal) => {{
            let mut trainer = ValueTrainerBuilder::default()
                .dual_perspective()
                .optimiser(AdamW)
                .inputs(inputs)
                .output_buckets(MaterialCount::<$n>)
                .save_format(&save)
                .loss_fn(loss)
                .build(move |builder, stm_inputs, ntm_inputs, output_buckets| {
                    let l0 = Hidden::new(builder, options);
                    let l1 = builder.new_affine("l1", 2 * hidden, $n);
                    let stm_hidden = l0.forward(0, stm_inputs);
                    let ntm_hidden = l0.forward(1, ntm_inputs);
                    l1.forward(stm_hidden.concat(ntm_hidden))
                        .select(output_buckets)
                });
            train_with!(trainer, MaterialCount::<$n>)
        }};
    }

    // A trainer whose output buckets each hold a stack, as in bullet's
    // multi-layer example: the accumulator's halves clipped and multiplied
    // pairwise, then `first` and `second` neurons with the squared clipped
    // ReLU, then the output.
    macro_rules! stacked_output {
        ($n:literal, $stacks:expr) => {{
            let stacks: Stacks = $stacks;
            let shared = options.shared_stacks;
            let sparsity = options.sparsity;
            let (rounded, own_kernels) = (options.rounded, options.own_kernels);
            let mut trainer = ValueTrainerBuilder::default()
                .dual_perspective()
                .optimiser(AdamW)
                .inputs(inputs)
                .output_buckets(MaterialCount::<$n>)
                .save_format(&save)
                .build_custom(
                    move |builder, (stm_inputs, ntm_inputs, output_buckets), target| {
                        let l0 = Hidden::new(builder, options);
                        // A layer of the position's stack, as what it makes of what
                        // it reads: an affine holds every bucket's neurons, and
                        // the position's bucket picks its own. With
                        // --shared-stacks comes a part that every stack shares,
                        // which starts at zero (a linear sum, so merged into every
                        // stack when saved, it gives the same network).
                        let layer = |id: &str, inputs: usize, rows: usize| {
                            let mut own = builder.new_affine(id, inputs, $n * rows);
                            let mut part = shared.then(|| {
                                let zeros = |name: String, inputs: usize| {
                                    let shape = Shape::new(rows, inputs);
                                    builder.new_weights(name, shape, InitSettings::Zeroed)
                                };
                                (
                                    zeros(format!("{id}fw"), inputs),
                                    zeros(format!("{id}fb"), 1),
                                )
                            });
                            if rounded {
                                // As the engine has them: a matrix a stack.
                                if let Some((weights, bias)) = part.take() {
                                    own.weights = own.weights + weights.broadcast_across_rows($n);
                                    own.bias = own.bias + bias.broadcast_across_rows($n);
                                }
                                own.weights = as_stored(own.weights, QW);
                            }
                            move |read| {
                                let sums = own.forward(read).select(output_buckets);
                                match part {
                                    Some((weights, bias)) => sums + (weights.matmul(read) + bias),
                                    None => sums,
                                }
                            }
                        };
                        let first = layer("l1", hidden, stacks.first);
                        let second = layer("l2", stacks.second_inputs(), stacks.second);
                        let output = layer("l3", stacks.output_inputs(), 1);
                        let products = if own_kernels {
                            first::products(builder, hidden)
                        } else {
                            l0.pairwise(0, stm_inputs)
                                .concat(l0.pairwise(1, ntm_inputs))
                        };
                        let sums = first(products);
                        let read = if stacks.dual {
                            sums.crelu().concat(sums.abs_pow(2.0).crelu())
                        } else {
                            sums.screlu()
                        };
                        let read = passed_on(read, rounded);
                        let deeper = passed_on(second(read).screlu(), rounded);
                        let signal = output(if stacks.skip {
                            deeper.concat(read)
                        } else {
                            deeper
                        });
                        let mut loss = loss(signal, target);
                        if sparsity > 0.0 {
                            loss = loss + sparsity * products.reduce_sum_rows() / hidden as f32;
                        }
                        if own_kernels {
                            first::put_in(builder);
                        }
                        (signal, loss)
                    },
                );
            train_with!(trainer, MaterialCount::<$n>)
        }};
    }

    if let Some(stacks) = options.stacks {
        return match outputs {
            8 => stacked_output!(8, stacks),
            other => Err(format!("--stacks needs --outputs 8, not {other}")),
        };
    }

    match outputs {
        1 => {
            let mut trainer = ValueTrainerBuilder::default()
                .dual_perspective()
                .optimiser(AdamW)
                .inputs(inputs)
                .save_format(&save)
                .loss_fn(loss)
                .build(move |builder, stm_inputs, ntm_inputs| {
                    let l0 = Hidden::new(builder, options);
                    let l1 = builder.new_affine("l1", 2 * hidden, 1);
                    let stm_hidden = l0.forward(0, stm_inputs);
                    let ntm_hidden = l0.forward(1, ntm_inputs);
                    l1.forward(stm_hidden.concat(ntm_hidden))
                });
            train_with!(trainer, NoOutputBuckets)
        }
        2 => bucketed_output!(2),
        4 => bucketed_output!(4),
        8 => bucketed_output!(8),
        other => Err(format!("{other} output buckets: train knows 1, 2, 4 and 8")),
    }
}

/// Packs the final checkpoint into the engine's network file.
fn pack_final(options: &Options) -> Result<(), String> {
    let last = options.checkpoint(options.superbatches);
    let weights = format!("{last}/quantised.bin");
    let bytes = std::fs::read(&weights).map_err(|error| format!("{weights}: {error}"))?;
    let file = netfile::pack(
        &options.layout,
        options.hidden,
        options.outputs,
        options.stacks,
        options
            .threats
            .then_some(options.threat_width.unwrap_or(options.hidden)),
        &bytes,
    )?;
    let packed = format!("{last}/{}.nnue", options.id);
    std::fs::write(&packed, &file).map_err(|error| format!("{packed}: {error}"))?;
    println!(
        "packed {packed}: {} layout, {} output buckets, {} bytes",
        options.layout.name,
        options.outputs,
        file.len()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse(&args) {
        Ok(options) => match train(&options) {
            Ok(()) => ExitCode::SUCCESS,
            Err(why) => {
                eprintln!("{why}");
                ExitCode::FAILURE
            }
        },
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ChessBoard, ChessBucketsMirrored, InSets, Layout, LrScheduler, POSITIONS, Rate,
        SparseInputType, merge_shared, parse, superbatch_of,
    };

    #[test]
    fn a_queen_picks_the_other_sides_columns() {
        // White's queen counts for Black's side, Black's for White's. The
        // side to move comes first.
        let kings = ChessBucketsMirrored::new(Layout::KB12Q.squares);
        let columns = 768 * 12;
        assert_eq!(kings.num_inputs(), columns);
        let by_queen = InSets(kings, Layout::KB12Q.sets);
        assert_eq!(by_queen.num_inputs(), 768 * Layout::KB12Q.buckets);
        for (fen, stm, ntm) in [
            ("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", 0, 0),
            ("3qk3/8/8/8/8/8/4P3/4K3 w - - 0 1", columns, 0),
            ("3qk3/8/8/8/8/8/4P3/4K3 b - - 0 1", 0, columns),
            ("4k3/8/8/8/8/8/4P3/3QK3 w - - 0 1", 0, columns),
            ("4k3/8/8/8/8/8/4P3/3QK3 b - - 0 1", columns, 0),
            ("3qk3/8/8/8/8/2Q5/4P3/3QK3 b - - 0 1", columns, columns),
            ("r3k3/8/8/8/8/8/4P3/R3K3 b - - 0 1", 0, 0),
        ] {
            let board: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
            let mut plain = Vec::new();
            kings.map_features(&board, |a, b| plain.push((a + stm, b + ntm)));
            let mut found = Vec::new();
            by_queen.map_features(&board, |a, b| found.push((a, b)));
            assert_eq!(found, plain, "{fen}");
            assert!(plain.len() >= 3);
        }
    }

    #[test]
    fn the_heaviest_piece_picks_the_other_sides_columns() {
        let kings = ChessBucketsMirrored::new(Layout::KB32H.squares);
        let in_three = InSets(kings, Layout::KB32H.sets);
        assert_eq!(in_three.num_inputs(), 768 * Layout::KB32H.buckets);
        // The sets of the side to move, then of the other one.
        for (fen, sets) in [
            ("4k3/8/8/8/8/8/4P3/2B1K3 w - - 0 1", [0, 0]),
            ("r3k3/8/8/8/8/8/4P3/4K3 w - - 0 1", [1, 0]),
            ("r3k3/8/8/8/8/8/4P3/4K3 b - - 0 1", [0, 1]),
            ("r2qk3/8/8/8/8/8/4P3/R3K3 w - - 0 1", [2, 1]),
            ("3qk3/8/8/8/8/8/4P3/3QK3 w - - 0 1", [2, 2]),
        ] {
            let board: ChessBoard = format!("{fen} | 0 | 0.5").parse().unwrap();
            assert_eq!(in_three.of(&board), sets, "{fen}");
            let mut plain = Vec::new();
            let columns = kings.num_inputs();
            kings.map_features(&board, |a, b| {
                plain.push((a + sets[0] * columns, b + sets[1] * columns));
            });
            let mut found = Vec::new();
            in_three.map_features(&board, |a, b| found.push((a, b)));
            assert_eq!(found, plain, "{fen}");
        }
    }

    #[test]
    fn checkpoints_say_their_superbatch() {
        for (folder, superbatch) in [
            ("nets/fast-001/fast-001-40", Some(40)),
            (r"C:\nets\a-b\a-b-320\", Some(320)),
            ("nets/fast-001/latest", None),
            ("latest", None),
        ] {
            assert_eq!(superbatch_of(folder).ok(), superbatch, "{folder}");
        }
    }

    #[test]
    fn a_falling_rate_goes_on_in_the_next_run() {
        let rates = |arguments: &str| {
            let all = format!("--id x --out y --data z --lr-end 0.00001 {arguments}");
            let words: Vec<String> = all.split(' ').map(str::to_string).collect();
            let rate = Rate::new(&parse(&words).unwrap());
            (1..=90).map(|n| rate.lr(0, n)).collect::<Vec<_>>()
        };
        let whole = rates("--superbatches 90");
        assert_eq!(rates("--superbatches 30 --lr-last 90"), whole);
        assert!(whole.is_sorted_by(|a, b| a > b));
        assert!((whole[89] - 0.00001).abs() < 1e-9 && whole[0] > 0.00099);
        assert_ne!(rates("--superbatches 30"), whole);
        // By equal factors: from 1e-3 to 1e-5 in 89 steps.
        let even = rates("--superbatches 90 --lr-geometric");
        assert_eq!(rates("--superbatches 30 --lr-last 90 --lr-geometric"), even);
        assert!((even[0] - 0.001).abs() < 1e-9 && (even[89] - 0.00001).abs() < 1e-9);
        let factor = 0.01f32.powf(1.0 / 89.0);
        assert!(
            even.windows(2)
                .all(|two| (two[1] / two[0] - factor).abs() < 1e-5)
        );
        // A second fall, after 90 superbatches, is the first one again.
        let again = "--superbatches 180 --lr-geometric --lr-first 91 --resume y/x-90";
        let all = format!("--id x --out y --data z --lr-end 0.00001 {again}");
        let words: Vec<String> = all.split(' ').map(str::to_string).collect();
        let rate = Rate::new(&parse(&words).unwrap());
        let second: Vec<f32> = (91..=180).map(|n| rate.lr(0, n)).collect();
        assert_eq!(second, even);
        for refused in [
            "--losing-captures",
            "--lr-end 0.1 --superbatches 9 --lr-first 0",
            "--lr-end 0.1 --superbatches 9 --lr-first 4",
            "--lr-end 0.1 --superbatches 9 --lr-first 4 --resume y/x-2",
            "--superbatches 9 --lr-first 4 --resume y/x-3",
            "--lr-end 0.1 --superbatches 9 --lr-last 8",
            "--superbatches 9 --lr-geometric",
            "--superbatches 9 --lr-geometric --lr-end 0",
            "--batch 30000",
            "--beta1 1",
        ] {
            let words: Vec<String> = format!("--id x --out y --data z {refused}")
                .split(' ')
                .map(str::to_string)
                .collect();
            assert!(parse(&words).is_err(), "{refused}");
        }
    }

    #[test]
    fn a_superbatch_has_the_same_positions_in_larger_batches() {
        for batch in [16_384, 32_768, 65_536, 131_072] {
            let words = format!("--id x --out y --data z --batch {batch}");
            let words: Vec<String> = words.split(' ').map(str::to_string).collect();
            let steps = parse(&words).unwrap().steps();
            assert_eq!(steps.batch_size, batch);
            assert_eq!(steps.batch_size * steps.batches_per_superbatch, POSITIONS);
        }
    }

    #[test]
    fn shared_parts_reach_every_stack() {
        // Two stacks of two neurons on three inputs, column by column as
        // bullet keeps them: neuron r of stack b on input c at 2b + r + 4c.
        let values: Vec<f32> = (0..12).map(|i| 100.0 * i as f32).collect();
        // One stack's worth: neuron r on input c at r + 2c.
        let shared: Vec<f32> = (0..6).map(|i| i as f32).collect();
        let merged = merge_shared(&shared, 2, values.clone());
        for c in 0..3 {
            for b in 0..2 {
                for r in 0..2 {
                    let at = 2 * b + r + 4 * c;
                    assert_eq!(merged[at], values[at] + shared[r + 2 * c], "{b} {r} {c}");
                }
            }
        }
        // Biases are one column.
        let merged = merge_shared(&[1.0, 2.0], 2, vec![10.0, 20.0, 30.0, 40.0]);
        assert_eq!(merged, [11.0, 22.0, 31.0, 42.0]);
        // The output layer's single neuron per stack.
        let merged = merge_shared(&[0.5], 1, vec![1.0, 2.0, 3.0]);
        assert_eq!(merged, [1.5, 2.5, 3.5]);
    }
}
