// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `finish`: makes the network that ships from a training's checkpoints.
//!
//! ```text
//! finish --positions <data file> [--coarse <c>] [--per-stack 44000] [--scale <n> | --like <network>]
//!        <network> <checkpoint>... <out>
//! ```
//!
//! For networks with stacks and threat inputs. `<network>` is the one that
//! `train` wrote at the end, for its header; a `<checkpoint>` is a folder
//! that `train` wrote, whose `optimiser_state/weights.bin` holds the weights
//! before rounding; and `--positions` names a file of positions like those
//! that searches meet, some million of them, in an order that says nothing
//! of them (`binpack --tree` makes such files). The steps:
//!
//! 1. The mean of the checkpoints' weights, which is better than each alone
//!    (stochastic weight averaging, Izmailov and others, UAI 2018).
//! 2. The rounding: the threat weights in steps of 1/510, half as large as
//!    those that `train` writes. With `--coarse`, coarser steps for the
//!    weights of rare threat inputs, which make the file smaller once
//!    compressed. Rounding an input's weights in steps of s adds an error of
//!    variance s²/12 to the sum of every position that has it. Of all choices
//!    with the same error in total, steps in proportion to 1/√p, where p is
//!    the share of the views with that input, save the most bits: c/√p, taken
//!    down to one of [`STEPS`]. Inputs that no position has become 0.
//! 3. The stacks rounded as a whole (`fit.rs`).
//! 4. The hidden units in an order that lets the engine skip more
//!    (`order.rs`); the evaluations stay the same.
//! 5. The scale in the header: a given one, or with `--like` the one at
//!    which evaluations are on average as large as another network's.

mod fit;
#[allow(dead_code)]
mod netfile;
mod network;
mod order;

use std::process::ExitCode;

use bulletformat::{ChessBoard, DataLoader};

use netfile::THREAT_COLUMNS;
use network::{Exact, Network, UNIT, list_threats};
use order::Activity;

const USAGE: &str = "usage: finish --positions <data file> [--coarse <c>] [--per-stack <n>] \
                     [--scale <n> | --like <network>] <network> <checkpoint>... <out>";

/// The steps that a threat input's weights may have, in 1/510.
const STEPS: [i32; 16] = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64];

/// How many positions tell how the units are active together, and how large
/// the evaluations are.
const SAMPLE: usize = 40_000;

/// Evaluations beyond this many centipawns do not count for the scale: how
/// large those of decided positions are matters little to the search.
const DECIDED: f64 = 1_200.0;

struct Options {
    positions: String,
    coarse: Option<f64>,
    per_stack: usize,
    scale: Option<u16>,
    like: Option<String>,
    network: String,
    checkpoints: Vec<String>,
    out: String,
}

fn parse(args: &[String]) -> Result<Options, String> {
    let (mut positions, mut coarse, mut per_stack) = (None, None, 44_000);
    let (mut scale, mut like, mut files) = (None, None, Vec::new());
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or(format!("{arg} needs a value"));
        fn number<T: std::str::FromStr>(name: &str, value: &str) -> Result<T, String> {
            let number = value.parse();
            number.map_err(|_| format!("{name} cannot be {value}"))
        }
        match arg.as_str() {
            "--positions" => positions = Some(value()?.clone()),
            "--coarse" => coarse = Some(number(arg, value()?)?),
            "--per-stack" => per_stack = number(arg, value()?)?,
            "--scale" => scale = Some(number(arg, value()?)?),
            "--like" => like = Some(value()?.clone()),
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            file => files.push(file.to_string()),
        }
    }
    if scale.is_some() && like.is_some() {
        return Err("give --scale or --like, not both".into());
    }
    if coarse.is_some_and(|c: f64| !(c >= 0.0 && c.is_finite())) {
        return Err("--coarse must not be negative".into());
    }
    let out = files.pop();
    match (positions, out) {
        (Some(positions), Some(out)) if files.len() >= 2 => Ok(Options {
            positions,
            coarse,
            per_stack,
            scale,
            like,
            network: files.remove(0),
            checkpoints: files,
            out,
        }),
        (None, _) => Err("--positions is required".into()),
        _ => Err("give the network, its checkpoints and the output file".into()),
    }
}

/// Calls `take` with the positions of `file`, many at a time.
fn read_positions(file: &str, take: impl FnMut(&[ChessBoard])) -> Result<(), String> {
    let loader = DataLoader::new(file, 64).map_err(|error| format!("{file}: {error}"))?;
    if loader.is_empty() {
        return Err(format!("{file} has no positions"));
    }
    loader.map_batches(1 << 16, take);
    Ok(())
}

/// In how many views each threat input is active, and the number of views,
/// two a position.
fn count_threats(file: &str) -> Result<(Vec<u64>, u64), String> {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut counts = vec![vec![0u64; THREAT_COLUMNS]; threads];
    let mut views = 0;
    read_positions(file, |positions| {
        views += 2 * positions.len() as u64;
        let parts = positions.chunks(positions.len().div_ceil(threads));
        fit::on_every_core(parts.zip(&mut counts), |(positions, counts)| {
            for position in positions {
                list_threats(position, |_, input| counts[input] += 1);
            }
        });
    })?;
    let sum = |input: usize| counts.iter().map(|counts| counts[input]).sum();
    Ok(((0..THREAT_COLUMNS).map(sum).collect(), views))
}

/// The step for the weights of a threat input that `count` of `views` views
/// have.
fn step_of(c: f64, count: u64, views: u64) -> i32 {
    // An input that was never seen is not impossible: a quarter of a view.
    let share = (count as f64 + 0.25) / views as f64;
    let most = c / share.sqrt();
    let mut fitting = STEPS.into_iter().filter(|&step| f64::from(step) <= most);
    fitting.next_back().unwrap_or(1)
}

/// Rounds the threat weights again, those of rare inputs in coarser steps.
fn coarsen(network: &mut Network, c: f64, counts: &[u64], views: u64) {
    let (mut unseen, mut zeros) = (0, 0);
    let rows = network.threats.chunks_exact_mut(network.shape.width);
    for (row, &count) in rows.zip(counts) {
        let step = step_of(c, count, views);
        for weight in row.iter_mut() {
            let steps = (f64::from(*weight) / f64::from(step)).round_ties_even() as i32;
            let rounded = if count == 0 { 0 } else { steps * step };
            *weight = rounded.clamp(-127, 127) as i8;
        }
        unseen += usize::from(count == 0);
        zeros += row.iter().filter(|&&weight| weight == 0).count();
    }
    println!(
        "threat weights: {unseen} inputs in none of {views} views; {:.0}% are 0",
        100.0 * zeros as f64 / network.threats.len() as f64
    );
}

/// Rounds each stack as a whole over up to `most` positions of its own.
fn fit_stacks(network: &mut Network, exact: &Exact, file: &str, most: usize) -> Result<(), String> {
    let mut inputs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); network.shape.outputs];
    read_positions(file, |positions| {
        for positions in positions.chunks(4_096) {
            let shape = &network.shape;
            let mut wanted: Vec<usize> = inputs.iter().map(|inputs| most - inputs.len()).collect();
            let chosen: Vec<&ChessBoard> = positions
                .iter()
                .filter(|position| {
                    let wanted = &mut wanted[shape.stack_of(position)];
                    let take = *wanted > 0;
                    *wanted -= usize::from(take);
                    take
                })
                .collect();
            let made = fit::map(&chosen, |position| network.stack_inputs(position));
            for (position, made) in chosen.iter().zip(made) {
                inputs[shape.stack_of(position)].push(made);
            }
        }
    })?;
    let trained = exact.stacks(&network.shape)?;
    for (number, inputs) in inputs.iter().enumerate() {
        if inputs.len() < fit::LEAST {
            println!(
                "stack {number}: only {} positions, left as it is",
                inputs.len()
            );
            continue;
        }
        let inputs: Vec<&[u8]> = inputs.iter().map(|inputs| &inputs[..]).collect();
        let (trained, stack) = (&trained[number], &mut network.stacks[number]);
        let fitted = fit::fit(trained, stack, &inputs, network.shape.stacks);
        let [before, after] = fitted.errors.map(|error| 400.0 * error);
        *stack = fitted.stack;
        println!(
            "stack {number}: {} positions; error {before:.2} centipawns, now {after:.2}",
            inputs.len()
        );
    }
    Ok(())
}

/// Puts the hidden units in a better order, judged by `positions`.
fn order_units(network: &mut Network, positions: &[ChessBoard]) {
    let half = network.shape.hidden / 2;
    let mut activity = Activity::new(half);
    for inputs in fit::map(positions, |position| network.stack_inputs(position)) {
        inputs
            .chunks_exact(half)
            .for_each(|side| activity.add(side));
    }
    // Threats that feed only the first units set a border among the pairs,
    // and both units of a pair must stay on their side of it. (There is none
    // if they feed half of the units, or all.)
    let order = activity.order(network.shape.width % half);
    let now: Vec<usize> = (0..half).collect();
    println!(
        "groups of four inputs that are not all zero: {:.1}%, now {:.1}%",
        100.0 * activity.active_groups(&now),
        100.0 * activity.active_groups(&order)
    );
    network.reorder(&order);
}

/// The mean size of the evaluations of `positions` that are not decided, in
/// centipawns at 400 a unit.
fn mean_size(network: &Network, positions: &[ChessBoard]) -> f64 {
    let sizes = fit::map(positions, |position| {
        400.0 * f64::from(network.evaluate(position).abs()) / f64::from(UNIT)
    });
    let open: Vec<f64> = sizes.into_iter().filter(|&size| size < DECIDED).collect();
    open.iter().sum::<f64>() / open.len() as f64
}

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|error| format!("{path}: {error}"))
}

fn run(options: &Options) -> Result<(), String> {
    let header = read(&options.network)?;
    let checkpoints = options.checkpoints.iter().map(|folder| {
        let path = format!("{folder}/optimiser_state/weights.bin");
        Exact::read(&read(&path)?).map_err(|why| format!("{path}: {why}"))
    });
    let exact = Exact::mean(&checkpoints.collect::<Result<Vec<_>, String>>()?)?;
    let mut network = Network::rounded(&header, &exact)?;
    println!("the mean of {} checkpoints", options.checkpoints.len());

    if let Some(c) = options.coarse {
        let (counts, views) = count_threats(&options.positions)?;
        coarsen(&mut network, c, &counts, views);
    }
    fit_stacks(&mut network, &exact, &options.positions, options.per_stack)?;

    let mut sample: Vec<ChessBoard> = Vec::new();
    read_positions(&options.positions, |positions| {
        let more = positions.len().min(SAMPLE - sample.len());
        sample.extend(&positions[..more]);
    })?;
    order_units(&mut network, &sample);

    if let Some(path) = &options.like {
        let other = Network::from_bytes(&read(path)?).map_err(|why| format!("{path}: {why}"))?;
        let ratio = mean_size(&other, &sample) / mean_size(&network, &sample);
        network.set_scale((f64::from(other.scale()) * ratio).round() as u16);
    } else if let Some(scale) = options.scale {
        network.set_scale(scale);
    }
    let bytes = network.to_bytes();
    std::fs::write(&options.out, &bytes).map_err(|error| format!("{}: {error}", options.out))?;
    println!(
        "{}: {} bytes, scale {}",
        options.out,
        bytes.len(),
        network.scale()
    );
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = match parse(&args) {
        Ok(options) => options,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(why) => {
            eprintln!("{why}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::tests::{positions, random_network};

    fn words(text: &str) -> Vec<String> {
        text.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn options_are_read() {
        let options = parse(&words(
            "--positions p.data --coarse 0.05 n.nnue a-40 a-80 --scale 300 out.nnue",
        ))
        .unwrap();
        assert_eq!(options.network, "n.nnue");
        assert_eq!(options.checkpoints, ["a-40", "a-80"]);
        assert_eq!(options.out, "out.nnue");
        assert_eq!((options.coarse, options.scale), (Some(0.05), Some(300)));
        for wrong in [
            "n.nnue a-40 out.nnue",
            "--positions p.data n.nnue out.nnue",
            "--positions p.data --coarse -1 n.nnue a-40 out.nnue",
            "--positions p.data --scale 300 --like b.nnue n.nnue a-40 out.nnue",
            "--positions p.data --better n.nnue a-40 out.nnue",
        ] {
            assert!(parse(&words(wrong)).is_err(), "{wrong}");
        }
    }

    #[test]
    fn rare_inputs_get_coarser_steps() {
        // 0.05/√p: 5 for one view in 10,000, below 1 for one in 100.
        assert_eq!(step_of(0.05, 100, 1_000_000), 4);
        assert_eq!(step_of(0.05, 99, 1_000_000), 5);
        assert_eq!(step_of(0.05, 10_000, 1_000_000), 1);
        assert_eq!(step_of(0.05, 0, 100_000_000), 64);
        assert_eq!(step_of(0.0, 0, 1_000_000), 1);

        let mut network = random_network(16, 8, 9);
        let before = network.clone();
        let mut counts = vec![10_000; THREAT_COLUMNS];
        (counts[1], counts[2]) = (99, 0);
        coarsen(&mut network, 0.05, &counts, 1_000_000);
        assert_eq!(network.threats[..8], before.threats[..8]);
        assert!(network.threats[8..16].iter().all(|weight| weight % 5 == 0));
        assert!(network.threats[16..24].iter().all(|&weight| weight == 0));
        assert_eq!(network.threats[24..], before.threats[24..]);
    }

    #[test]
    fn a_scale_carries_the_size_of_the_evaluations() {
        // Twice the biases and weights of the outputs, and the evaluations
        // are twice as large.
        let mut network = random_network(16, 8, 10);
        for stack in &mut network.stacks {
            stack.weights[2].iter_mut().for_each(|weight| *weight /= 4);
            stack.biases[2].iter_mut().for_each(|bias| *bias /= 4);
        }
        let mut larger = network.clone();
        for stack in &mut larger.stacks {
            stack.weights[2].iter_mut().for_each(|weight| *weight *= 2);
            stack.biases[2].iter_mut().for_each(|bias| *bias *= 2);
        }
        let sizes = [&network, &larger].map(|network| mean_size(network, &positions()));
        assert!((sizes[1] / sizes[0] - 2.0).abs() < 1e-6, "{sizes:?}");
    }
}
