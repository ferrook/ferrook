// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `train`: trains an evaluation network with bullet, on a GPU.
//!
//! ```text
//! train --id <name> --out <dir> (--data <file>... | --binpack <file>...)
//!       [--buckets none] [--outputs 1] [--stacks <a>x<b>] [--shared-stacks] [--hidden 512]
//!       [--superbatches 40] [--wdl 0.4] [--wdl-end <x>]
//!       [--lr 0.001] [--lr-step 18] [--threads 4]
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
//! of four sets of 768 inputs (see `netfile.rs` for the layout), and a side
//! whose king stands on files e–h sees the board mirrored left to right.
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
//! The network is trained on
//! `wdl * result + (1 - wdl) * sigmoid(score / 400)`, with `wdl` 0.4
//! unless `--wdl` says otherwise (in the clean lineage it beat 0.75 by
//! SPRT on the same data); `--wdl-end` moves it linearly to another value
//! by the last superbatch (for example to 1.0, the game result alone, as
//! engines whose labels come from shallow searches do at the end of
//! training, by the M7 clean-room report), and saved quantised: the hidden layer's
//! weights and biases times [`QA`], the output weights times [`QB`], the
//! output bias times `QA * QB`, all as rounded `i16`. The engine reads
//! that layout in `crates/ferrook/src/nnue.rs`.
//!
//! The setup follows bullet's `examples/simple.rs` (MIT licence, Jamie
//! Whiting): 16,384 positions a batch, 6,104 batches a superbatch (100
//! million positions), AdamW, and a learning rate cut tenfold every
//! `--lr-step` superbatches.
//!
//! With `--check <checkpoint dir> --fens <file>`, it trains nothing: it
//! loads the checkpoint and prints bullet's own evaluation of each FEN in
//! the file, in centipawns, computed in floating point, to compare with the
//! engine's integer evaluation of the quantised network.
//!
//! Data comes either from `convert`, already shuffled (`--data`), or from
//! Stockfish-format binpacks such as the Lc0 data of the fast lineage
//! (`--binpack`), filtered as [`binpack_filter`] says. Checkpoints go to
//! `<out>/<id>-<superbatch>/`, every ten superbatches and at the end. The
//! final one is also packed into the engine's network file,
//! `<id>.nnue` beside its `quantised.bin`: the same weights after a header
//! that names the layout (`netfile.rs`; `pack` does it for any other
//! checkpoint).

mod filter;
mod netfile;
mod threat_inputs;

use std::process::ExitCode;

use bullet_lib::{
    game::{
        inputs::{Chess768, ChessBucketsMirrored, SparseInputType},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader},
};
use bulletformat::ChessBoard;

use netfile::{Layout, QA, QB, SCALE};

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

const USAGE: &str = "usage: train --id <name> --out <dir> (--data <file>... | --binpack <file>...) \
                     [--buckets <none|kb4>] [--outputs <1|2|4|8>] [--stacks <a>x<b>] [--shared-stacks] [--threats] [--threat-width <n>] [--threat-clip <n>] [--hidden <n>] [--superbatches <n>] [--wdl <x>] [--wdl-end <x>] [--lr <x>] \
                     [--lr-step <n>] [--threads <n>]";

struct Options {
    id: String,
    out: String,
    data: Vec<String>,
    binpacks: Vec<String>,
    layout: Layout,
    outputs: usize,
    /// The widths of the two dense layers of each output bucket's stack, if
    /// the network has stacks (`--stacks 16x32`).
    stacks: Option<(usize, usize)>,
    /// Whether each stack's layers train as a part shared by every stack
    /// plus the stack's own (`--shared-stacks`), merged when saved.
    shared_stacks: bool,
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
    lr: f32,
    lr_step: usize,
    threads: usize,
    check: Option<String>,
    fens: Option<String>,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options {
        id: String::new(),
        out: String::new(),
        data: Vec::new(),
        binpacks: Vec::new(),
        layout: Layout::NONE,
        outputs: 1,
        stacks: None,
        shared_stacks: false,
        threats: false,
        threat_width: None,
        threat_clip: THREAT_CLIP,
        hidden: 512,
        superbatches: 40,
        wdl: 0.4,
        wdl_end: None,
        lr: 0.001,
        lr_step: 18,
        threads: 4,
        check: None,
        fens: None,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--shared-stacks" {
            options.shared_stacks = true;
            continue;
        }
        if arg == "--threats" {
            options.threats = true;
            continue;
        }
        let value = args.next().ok_or(format!("{arg} needs a value"))?;
        let bad = || format!("{arg} cannot be {value}");
        match arg.as_str() {
            "--id" => options.id = value.clone(),
            "--out" => options.out = value.clone(),
            "--data" => options.data.push(value.clone()),
            "--binpack" => options.binpacks.push(value.clone()),
            "--buckets" => options.layout = Layout::by_name(value).ok_or_else(bad)?,
            "--outputs" => options.outputs = value.parse().map_err(|_| bad())?,
            "--stacks" => options.stacks = Some(netfile::parse_stacks(value)?),
            "--hidden" => options.hidden = value.parse().map_err(|_| bad())?,
            "--threat-width" => options.threat_width = Some(value.parse().map_err(|_| bad())?),
            "--threat-clip" => options.threat_clip = value.parse().map_err(|_| bad())?,
            "--superbatches" => options.superbatches = value.parse().map_err(|_| bad())?,
            "--wdl" => options.wdl = value.parse().map_err(|_| bad())?,
            "--wdl-end" => options.wdl_end = Some(value.parse().map_err(|_| bad())?),
            "--lr" => options.lr = value.parse().map_err(|_| bad())?,
            "--lr-step" => options.lr_step = value.parse().map_err(|_| bad())?,
            "--threads" => options.threads = value.parse().map_err(|_| bad())?,
            "--check" => options.check = Some(value.clone()),
            "--fens" => options.fens = Some(value.clone()),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    if options.threats && options.stacks.is_some() {
        return Err("--threats does not go with --stacks yet".into());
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
    if !(1..=127).contains(&options.threat_clip) {
        return Err(format!(
            "--threat-clip must be from 1 to 127, not {}",
            options.threat_clip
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
    if options.data.is_empty() == options.binpacks.is_empty() {
        return Err("give either --data or --binpack files".into());
    }
    Ok(options)
}

/// Which binpack positions to train on: those `binpack` keeps (see
/// `filter.rs`).
fn binpack_filter(entry: &loader::sfbinpack::TrainingDataEntry) -> bool {
    filter::verdict(entry) == filter::Verdict::Kept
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

fn train(options: &Options) -> Result<(), String> {
    if options.threats {
        if options.layout == Layout::NONE {
            return Err("--threats needs king buckets (--buckets kb4)".into());
        }
        let buckets = ChessBucketsMirrored::new(options.layout.squares);
        run(options, threat_inputs::Threats::new(buckets))
    } else if options.layout == Layout::NONE {
        run(options, Chess768)
    } else {
        run(options, ChessBucketsMirrored::new(options.layout.squares))
    }
}

fn run<I>(options: &Options, inputs: I) -> Result<(), String>
where
    I: SparseInputType<RequiredDataType = ChessBoard>,
{
    let hidden = options.hidden;
    let buckets = options.layout.buckets;
    let outputs = options.outputs;
    let factorised = buckets > 1;
    let threats = options.threats;
    // The inputs after the bucketed ones: the threat and pawn-pair inputs,
    // with weights of their own (`l0t`).
    let bucketed = 768 * buckets;
    let threat_columns = inputs.num_inputs() - bucketed;
    // The hidden units the threat inputs feed: the first `low` of each
    // side's layer. When that is not all of them, the layer is two affine
    // layers on the same inputs, `l0` (the first `low` units, with the
    // threat columns) and `l0h` (the others, whose threat columns `l0hz`
    // are held at zero), their outputs one after the other: bullet joins
    // vectors, not matrices row by row.
    let low = if threats {
        options.threat_width.unwrap_or(hidden)
    } else {
        hidden
    };
    let narrow = low < hidden;
    // The engine sees plain bucketed weights, `hidden` values an input: the
    // factoriser is added into every bucket's columns, and the two parts of
    // a narrow layer are joined input by input.
    let hidden_weights = SavedFormat::id("l0w").transform(move |store, weights| {
        // The bucketed weights are `buckets` blocks the size of the
        // factoriser, each of which gets the factoriser added.
        let with_factoriser = |mut weights: Vec<f32>, id: &str| -> Vec<f32> {
            if factorised {
                let shared = store.get(id).values.f32();
                for block in weights.chunks_mut(shared.len()) {
                    for (weight, add) in block.iter_mut().zip(shared.iter()) {
                        *weight += add;
                    }
                }
            }
            weights
        };
        let first = with_factoriser(weights, "l0f");
        if !narrow {
            return first;
        }
        let others = with_factoriser(store.get("l0hw").values.f32().to_vec(), "l0hf");
        first
            .chunks(low)
            .zip(others.chunks(hidden - low))
            .flat_map(|(first, others)| first.iter().chain(others).copied())
            .collect()
    });
    let hidden_biases = SavedFormat::id("l0b").transform(move |store, biases| {
        if narrow {
            let others = store.get("l0hb").values.f32().to_vec();
            biases.into_iter().chain(others).collect()
        } else {
            biases
        }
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
        let (first, second) = options.stacks.unwrap_or_default();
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
            hidden_biases.round().quantise::<i16>(QA),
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
            hidden_biases.round().quantise::<i16>(QA),
            output_weights,
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ]
    };
    if let Some(format) = threat_weights {
        save.insert(1, format);
    }

    // The hidden layer, with the factoriser when there are buckets: `l0`,
    // and `l0h` when the threat inputs feed only the first `low` units.
    macro_rules! hidden_layer {
        ($builder:ident) => {{
            let mut l0 = $builder.new_affine("l0", bucketed, low);
            if factorised {
                let shared =
                    $builder.new_weights("l0f", Shape::new(low, 768), InitSettings::Zeroed);
                l0.weights = l0.weights + shared.repeat(buckets);
            }
            let mut l0h = None;
            if threats {
                // The threat columns follow the bucketed ones. bullet keeps a
                // weight matrix column by column (an input's `hidden` values
                // together), so the two matrices side by side are their
                // buffers one after the other: flattened, concatenated, and
                // read back as one matrix. Started at the bucketed columns'
                // scale.
                let init = InitSettings::Normal {
                    mean: 0.0,
                    stdev: (2.0 / bucketed as f32).sqrt(),
                };
                let extra = $builder.new_weights("l0t", Shape::new(low, threat_columns), init);
                l0.weights = l0
                    .weights
                    .reshape(Shape::new(low * bucketed, 1))
                    .concat(extra.reshape(Shape::new(low * threat_columns, 1)))
                    .reshape(Shape::new(low, bucketed + threat_columns));
                if narrow {
                    let others = hidden - low;
                    let mut high = $builder.new_affine("l0h", bucketed, others);
                    if factorised {
                        let shared = $builder.new_weights(
                            "l0hf",
                            Shape::new(others, 768),
                            InitSettings::Zeroed,
                        );
                        high.weights = high.weights + shared.repeat(buckets);
                    }
                    let zeros = $builder.new_weights(
                        "l0hz",
                        Shape::new(others, threat_columns),
                        InitSettings::Zeroed,
                    );
                    high.weights = high
                        .weights
                        .reshape(Shape::new(others * bucketed, 1))
                        .concat(zeros.reshape(Shape::new(others * threat_columns, 1)))
                        .reshape(Shape::new(others, bucketed + threat_columns));
                    l0h = Some(high);
                }
            }
            (l0, l0h)
        }};
    }

    // The hidden layer's output for one side's inputs: with a narrow threat
    // block, the two parts' outputs one after the other.
    macro_rules! hidden_forward {
        ($l0:ident, $l0h:ident, $inputs:expr) => {{
            let inputs = $inputs;
            match $l0h {
                Some(high) => $l0.forward(inputs).concat(high.forward(inputs)),
                None => $l0.forward(inputs),
            }
        }};
    }

    // What every trainer does once built: clipping, then checking or
    // training, then packing the final checkpoint.
    macro_rules! train_with {
        ($trainer:ident) => {{
            if factorised {
                let clipped = AdamWParams {
                    max_weight: FACTORISED_CLIP,
                    min_weight: -FACTORISED_CLIP,
                    ..Default::default()
                };
                $trainer.optimiser.set_params_for_weight("l0w", clipped);
                $trainer.optimiser.set_params_for_weight("l0f", clipped);
                if narrow {
                    $trainer.optimiser.set_params_for_weight("l0hw", clipped);
                    $trainer.optimiser.set_params_for_weight("l0hf", clipped);
                }
            }
            if threats {
                let bound = options.threat_clip as f32 / QA as f32;
                let clipped = AdamWParams {
                    max_weight: bound,
                    min_weight: -bound,
                    ..Default::default()
                };
                $trainer.optimiser.set_params_for_weight("l0t", clipped);
            }
            if narrow {
                // The second part's threat columns stay zero.
                let zero = AdamWParams {
                    max_weight: 0.0,
                    min_weight: 0.0,
                    ..Default::default()
                };
                $trainer.optimiser.set_params_for_weight("l0hz", zero);
            }
            if options.shared_stacks {
                // Each part within ±0.99, so that their sum, saved as int8
                // times 64, stays within ±127.
                let clipped = AdamWParams {
                    max_weight: FACTORISED_CLIP,
                    min_weight: -FACTORISED_CLIP,
                    ..Default::default()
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
                    println!("{fen} | {:.2}", $trainer.eval(fen) * SCALE as f32);
                }
                return Ok(());
            }
            let schedule = TrainingSchedule {
                net_id: options.id.clone(),
                eval_scale: SCALE as f32,
                steps: TrainingSteps {
                    batch_size: 16_384,
                    batches_per_superbatch: 6_104,
                    start_superbatch: 1,
                    end_superbatch: options.superbatches,
                },
                // Constant unless --wdl-end is given: from start to end, the
                // same value when they are equal.
                wdl_scheduler: wdl::LinearWDL {
                    start: options.wdl,
                    end: options.wdl_end.unwrap_or(options.wdl),
                },
                lr_scheduler: lr::StepLR {
                    start: options.lr,
                    gamma: 0.1,
                    step: options.lr_step,
                },
                save_rate: 10,
            };
            let settings = LocalSettings {
                threads: options.threads,
                test_set: None,
                output_directory: &options.out,
                batch_queue_size: 64,
            };
            if options.binpacks.is_empty() {
                let files: Vec<&str> = options.data.iter().map(String::as_str).collect();
                let data = loader::DirectSequentialDataLoader::new(&files);
                $trainer.run(&schedule, &settings, &data);
            } else {
                let files: Vec<&str> = options.binpacks.iter().map(String::as_str).collect();
                let data = loader::SfBinpackLoader::new_concat_multiple(
                    &files,
                    1024,
                    options.threads,
                    binpack_filter,
                );
                $trainer.run(&schedule, &settings, &data);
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
                .loss_fn(|output, target| output.sigmoid().squared_error(target))
                .build(move |builder, stm_inputs, ntm_inputs, output_buckets| {
                    let (l0, l0h) = hidden_layer!(builder);
                    let l1 = builder.new_affine("l1", 2 * hidden, $n);
                    let stm_hidden = hidden_forward!(l0, l0h, stm_inputs).screlu();
                    let ntm_hidden = hidden_forward!(l0, l0h, ntm_inputs).screlu();
                    l1.forward(stm_hidden.concat(ntm_hidden))
                        .select(output_buckets)
                });
            train_with!(trainer)
        }};
    }

    // A trainer whose output buckets each hold a stack, as in bullet's
    // multi-layer example: the accumulator's halves clipped and multiplied
    // pairwise, then `first` and `second` neurons with the squared clipped
    // ReLU, then the output.
    macro_rules! stacked_output {
        ($n:literal, $first:expr, $second:expr) => {{
            let (first, second) = ($first, $second);
            let shared = options.shared_stacks;
            let mut trainer = ValueTrainerBuilder::default()
                .dual_perspective()
                .optimiser(AdamW)
                .inputs(inputs)
                .output_buckets(MaterialCount::<$n>)
                .save_format(&save)
                .loss_fn(|output, target| output.sigmoid().squared_error(target))
                .build(move |builder, stm_inputs, ntm_inputs, output_buckets| {
                    let mut l0 = builder.new_affine("l0", bucketed, hidden);
                    l0.init_with_effective_input_size(32);
                    if factorised {
                        let shared = builder.new_weights(
                            "l0f",
                            Shape::new(hidden, 768),
                            InitSettings::Zeroed,
                        );
                        l0.weights = l0.weights + shared.repeat(buckets);
                    }
                    // The stacks, layer by layer: an affine holding every
                    // bucket's weights, its name, and one bucket's input and
                    // output widths.
                    let layers = [
                        ("l1", hidden, first),
                        ("l2", first, second),
                        ("l3", second, 1),
                    ]
                    .map(|(id, inputs, rows)| {
                        (builder.new_affine(id, inputs, $n * rows), id, inputs, rows)
                    });
                    // A side's accumulator, clipped, its first half times its
                    // second: the input of the stacks, both sides one after
                    // the other.
                    let pairwise = |input| {
                        let [low, high] = [(0, hidden / 2), (hidden / 2, hidden)]
                            .map(|(start, end)| l0.slice(start, end).forward(input).crelu());
                        low * high
                    };
                    // Each layer: the stack's own neurons, plus, with
                    // --shared-stacks, a part every stack shares, which starts
                    // at zero (a linear sum, so merged into every stack when
                    // saved, it gives the same network).
                    let shared_part = |id: &str, inputs: usize, rows: usize, input| {
                        let weights = builder.new_weights(
                            format!("{id}fw"),
                            Shape::new(rows, inputs),
                            InitSettings::Zeroed,
                        );
                        let bias = builder.new_weights(
                            format!("{id}fb"),
                            Shape::new(rows, 1),
                            InitSettings::Zeroed,
                        );
                        weights.matmul(input) + bias
                    };
                    // Through the bucket's stack, each layer but the first on
                    // the squared clipped activation of the last.
                    let mut signal = pairwise(stm_inputs).concat(pairwise(ntm_inputs));
                    for (depth, (layer, id, inputs, rows)) in layers.into_iter().enumerate() {
                        if depth > 0 {
                            signal = signal.screlu();
                        }
                        let mut out = layer.forward(signal).select(output_buckets);
                        if shared {
                            out = out + shared_part(id, inputs, rows, signal);
                        }
                        signal = out;
                    }
                    signal
                });
            train_with!(trainer)
        }};
    }

    if let Some((first, second)) = options.stacks {
        return match outputs {
            8 => stacked_output!(8, first, second),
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
                .loss_fn(|output, target| output.sigmoid().squared_error(target))
                .build(move |builder, stm_inputs, ntm_inputs| {
                    let (l0, l0h) = hidden_layer!(builder);
                    let l1 = builder.new_affine("l1", 2 * hidden, 1);
                    let stm_hidden = hidden_forward!(l0, l0h, stm_inputs).screlu();
                    let ntm_hidden = hidden_forward!(l0, l0h, ntm_inputs).screlu();
                    l1.forward(stm_hidden.concat(ntm_hidden))
                });
            train_with!(trainer)
        }
        2 => bucketed_output!(2),
        4 => bucketed_output!(4),
        8 => bucketed_output!(8),
        other => Err(format!("{other} output buckets: train knows 1, 2, 4 and 8")),
    }
}

/// Packs the final checkpoint into the engine's network file.
fn pack_final(options: &Options) -> Result<(), String> {
    let last = format!("{}/{}-{}", options.out, options.id, options.superbatches);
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
    use super::merge_shared;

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
