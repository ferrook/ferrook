// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! `stacks`: learns a network's stacks once more, for games of Chess960.
//!
//! ```text
//! stacks [--passes 18] [--rate 0.003] [--scale <n>]
//!        <network> <out.nnue> <out.bin> <source>...
//! ```
//!
//! A network that has learned from standard chess misjudges the positions of
//! Chess960 in the same ways again and again. To mend that it need not learn
//! everything anew: its hidden layer stays as it is, and only the stacks
//! behind it, the small dense layers, get a second set of weights, which the
//! engine uses in games of Chess960 alone. So standard chess loses nothing,
//! and the second set is a thousandth of the network's size. (That the layers
//! behind a hidden layer can learn on alone was seen in Caissa, which did it
//! for standard chess in September 2026; Stockfish has tuned them alone, by
//! games, since 2020.)
//!
//! A `<source>` is `<data file>:<weight>:<share>`: positions as `convert`
//! writes them, how much each of them counts, and which share of the target
//! its game's result has, from 0 to 1. The score has the rest: the result
//! that it lets one expect, read as the network's own, as `datagen` with that
//! network records it, or at `--scale` centipawns a unit.
//!
//! The error is the square of the distance between the result that the stacks
//! let one expect and the target. Adam lowers it (Kingma and Ba, ICLR 2015)
//! in steps over a part of the positions at a time, in another order each
//! pass, at a rate that falls in a straight line to a fiftieth of `--rate`.
//! Each step reads the weights as the engine stores them, in steps of 1/64,
//! and moves the exact ones by the slopes found there (the straight-through
//! estimator: Bengio, Léonard and Courville, arXiv 1308.3432), so that
//! rounding them at the end changes nothing. A stack that gets no better on
//! the tenth of the positions that is kept apart stays as it was.
//!
//! `<out.nnue>` is the network with both sets, for the engine's option
//! `EvalFile`; `<out.bin>` the second set alone, as the engine's source holds
//! it (`crates/ferrook/src/chess960.rs`).

#[path = "../../crates/ferrook/src/chess960.rs"]
mod chess960;
#[allow(dead_code)]
mod fit;
#[allow(dead_code)]
mod netfile;
#[allow(dead_code)]
mod network;

use std::process::ExitCode;

use bulletformat::{BulletFormat, ChessBoard, DataLoader};
use ferrook_core::rng::SplitMix64;

use netfile::{HEADER, QB, Stacks};
use network::{Network, PRODUCT, Stack, UNIT};

const USAGE: &str = "usage: stacks [--passes <n>] [--rate <x>] [--scale <n>] \
                     <network> <out.nnue> <out.bin> <data file>:<weight>:<share>...";

/// How many positions a step looks at, and how many of them one core takes at
/// a time.
const BATCH: usize = 16_384;
const PART: usize = 512;
/// The steps in which the rate rises to its height.
const FIRST_STEPS: f32 = 50.0;
/// One of so many positions is kept apart, to see what the learning is worth.
const APART: usize = 10;

/// A file to learn from.
#[derive(Debug, PartialEq)]
struct Source {
    file: String,
    /// How much each of its positions counts.
    weight: f32,
    /// The share of the target that the games' results have.
    share: f32,
}

struct Options {
    passes: f64,
    rate: f32,
    scale: Option<f32>,
    network: String,
    both: String,
    second: String,
    sources: Vec<Source>,
}

fn parse_source(text: &str) -> Result<Source, String> {
    // From the end, as a path may hold colons, too.
    let mut parts = text.rsplitn(3, ':');
    let mut number = || parts.next().and_then(|part| part.parse::<f32>().ok());
    let (share, weight) = (number(), number());
    match (parts.next(), weight, share) {
        (Some(file), Some(weight), Some(share))
            if weight > 0.0 && weight.is_finite() && (0.0..=1.0).contains(&share) =>
        {
            Ok(Source {
                file: file.to_string(),
                weight,
                share,
            })
        }
        _ => Err(format!("{text} is not <data file>:<weight>:<0 to 1>")),
    }
}

fn parse(args: &[String]) -> Result<Options, String> {
    let (mut passes, mut rate, mut scale, mut files) = (18.0, 0.003, None, Vec::new());
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut number = || {
            let value = args.next().ok_or(format!("{arg} needs a value"))?;
            let number = value.parse().ok().filter(|&x: &f64| x > 0.0 && x < 1e6);
            number.ok_or(format!("{arg} cannot be {value}"))
        };
        match arg.as_str() {
            "--passes" => passes = number()?,
            "--rate" => rate = number()? as f32,
            "--scale" => scale = Some(number()? as f32),
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            file => files.push(file.to_string()),
        }
    }
    let [network, both, second, sources @ ..] = files.as_slice() else {
        return Err("give the network, the two files to write and what to learn from".into());
    };
    if sources.is_empty() {
        return Err("give at least one file to learn from".into());
    }
    let sources = sources.iter().map(|text| parse_source(text));
    Ok(Options {
        passes,
        rate,
        scale,
        network: network.clone(),
        both: both.clone(),
        second: second.clone(),
        sources: sources.collect::<Result<_, _>>()?,
    })
}

/// Positions of one stack.
#[derive(Default)]
struct Positions {
    /// What feeds the stack at each, one after the other.
    inputs: Vec<u8>,
    /// The result that the stack should expect there.
    targets: Vec<f32>,
    /// How much each counts.
    weights: Vec<f32>,
}

/// The result to expect at an evaluation of so many units.
fn expected(units: f32) -> f32 {
    1.0 / (1.0 + (-units).exp())
}

/// The positions of stack `number`: those to learn from, and those kept apart.
fn gather(network: &Network, options: &Options, number: usize) -> Result<[Positions; 2], String> {
    let scale = options.scale.unwrap_or(f32::from(network.scale()));
    let mut gathered = [Positions::default(), Positions::default()];
    for source in &options.sources {
        let file = &source.file;
        let loader = DataLoader::new(file, 64).map_err(|error| format!("{file}: {error}"))?;
        let mut seen = 0;
        let look = |position: &&ChessBoard| {
            let score = expected(f32::from(position.score()) / scale);
            let target = (1.0 - source.share) * score + source.share * position.result();
            (network.stack_inputs(position), target)
        };
        loader.map_batches(1 << 16, |positions: &[ChessBoard]| {
            let own = positions
                .iter()
                .filter(|p| network.shape.stack_of(p) == number);
            for (inputs, target) in fit::map(&own.collect::<Vec<_>>(), look) {
                seen += 1;
                let part = &mut gathered[usize::from(seen % APART == 0)];
                part.inputs.extend(inputs);
                part.targets.push(target);
                part.weights.push(source.weight);
            }
        });
    }
    Ok(gathered)
}

/// The sum of the products of two rows, in as many partial sums as let the
/// compiler use vectors.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let mut sums = [0f32; 16];
    for (a, b) in a.iter().zip(b) {
        for i in 0..16 {
            sums[i] += a[i] * b[i];
        }
    }
    let rest = a_rest.iter().zip(b_rest).map(|(a, b)| a * b);
    sums.iter().sum::<f32>() + rest.sum::<f32>()
}

/// Adds `factor` times `row` to `sums`.
fn add(sums: &mut [f32], factor: f32, row: &[f32]) {
    for (sum, value) in sums.iter_mut().zip(row) {
        *sum += factor * value;
    }
}

/// The sums of a layer's neurons for `inputs`.
fn sums(stack: &Stack<f32>, layer: usize, inputs: &[f32]) -> Vec<f32> {
    let rows = stack.weights[layer].chunks_exact(inputs.len());
    let sum = |(row, bias): (&[f32], &f32)| bias + dot(row, inputs);
    rows.zip(&stack.biases[layer]).map(sum).collect()
}

fn clip(sum: f32) -> f32 {
    sum.clamp(0.0, 1.0)
}

/// How the square of a clipped sum changes with the sum.
fn slope_of_square(sum: f32) -> f32 {
    if sum < 1.0 { 2.0 * clip(sum) } else { 0.0 }
}

/// A stack of zeros of the same shape.
fn zeros(stack: &Stack<f32>) -> Stack<f32> {
    let zeros = |tables: &[Vec<f32>; 3]| tables.each_ref().map(|table| vec![0.0; table.len()]);
    Stack {
        weights: zeros(&stack.weights),
        biases: zeros(&stack.biases),
    }
}

/// How the error of `stack` at the `chosen` of `positions`, summed by their
/// weights, changes with each of its weights and biases.
fn slopes(
    stack: &Stack<f32>,
    stacks: Stacks,
    positions: &Positions,
    chosen: &[usize],
) -> Stack<f32> {
    let mut slopes = zeros(stack);
    let hidden = stack.weights[0].len() / stack.biases[0].len();
    let mut inputs = vec![0.0; hidden];
    for &place in chosen {
        let bytes = &positions.inputs[place * hidden..][..hidden];
        for (input, &byte) in inputs.iter_mut().zip(bytes) {
            *input = f32::from(byte) / PRODUCT as f32;
        }
        let first = sums(stack, 0, &inputs);
        let read: Vec<f32> = if stacks.dual {
            let values = first.iter().map(|&sum| clip(sum));
            let squares = first.iter().map(|&sum| (sum * sum).min(1.0));
            values.chain(squares).collect()
        } else {
            first.iter().map(|&sum| clip(sum).powi(2)).collect()
        };
        let second = sums(stack, 1, &read);
        let mut last: Vec<f32> = second.iter().map(|&sum| clip(sum).powi(2)).collect();
        if stacks.skip {
            last.extend(&read);
        }
        let result = expected(sums(stack, 2, &last)[0]);

        // Now back: how the error changes with the output, with what the
        // output reads, and with the sums of the layers before it.
        let error = positions.weights[place] * (result - positions.targets[place]);
        let of_output = 2.0 * error * result * (1.0 - result);
        let of_last: Vec<f32> = stack.weights[2].iter().map(|w| of_output * w).collect();
        let (of_second, of_skipped) = of_last.split_at(stacks.second);
        let of_second: Vec<f32> = of_second
            .iter()
            .zip(&second)
            .map(|(slope, &sum)| slope * slope_of_square(sum))
            .collect();
        let mut of_read = of_skipped.to_vec();
        of_read.resize(read.len(), 0.0);
        let rows = stack.weights[1].chunks_exact(read.len());
        rows.zip(&of_second)
            .for_each(|(row, &slope)| add(&mut of_read, slope, row));
        let of_first: Vec<f32> = first
            .iter()
            .enumerate()
            .map(|(neuron, &sum)| {
                if !stacks.dual {
                    return of_read[neuron] * slope_of_square(sum);
                }
                let of_value = if clip(sum) == sum {
                    of_read[neuron]
                } else {
                    0.0
                };
                let of_square = of_read[stacks.first + neuron];
                let squares = if sum.abs() < 1.0 { 2.0 * sum } else { 0.0 };
                of_value + of_square * squares
            })
            .collect();
        let layers = [
            (of_first.as_slice(), &inputs),
            (&of_second, &read),
            (&[of_output], &last),
        ];
        for (layer, (of_sums, inputs)) in layers.into_iter().enumerate() {
            let rows = slopes.weights[layer].chunks_exact_mut(inputs.len());
            for ((row, bias), &slope) in rows.zip(&mut slopes.biases[layer]).zip(of_sums) {
                if slope != 0.0 {
                    add(row, slope, inputs);
                    *bias += slope;
                }
            }
        }
    }
    slopes
}

/// The weights, then the biases, layer by layer.
fn tables(stack: &Stack<f32>) -> impl Iterator<Item = &Vec<f32>> {
    stack.weights.iter().chain(&stack.biases)
}

fn tables_mut(stack: &mut Stack<f32>) -> impl Iterator<Item = &mut Vec<f32>> {
    stack.weights.iter_mut().chain(&mut stack.biases)
}

/// Adam's memory: the running means of the slopes and of their squares.
struct Adam {
    means: Stack<f32>,
    squares: Stack<f32>,
    steps: i32,
}

impl Adam {
    /// Moves `stack` against `slopes`, with the constants of Adam's authors.
    fn step(&mut self, stack: &mut Stack<f32>, slopes: &Stack<f32>, rate: f32) {
        self.steps += 1;
        let (keep, keep_squares) = (0.9f32, 0.999f32);
        let mean_of = 1.0 - keep.powi(self.steps);
        let square_of = 1.0 - keep_squares.powi(self.steps);
        let memory = tables_mut(&mut self.means).zip(tables_mut(&mut self.squares));
        for ((values, slopes), (means, squares)) in
            tables_mut(stack).zip(tables(slopes)).zip(memory)
        {
            let memory = means.iter_mut().zip(squares);
            for ((value, slope), (mean, square)) in values.iter_mut().zip(slopes).zip(memory) {
                *mean = keep * *mean + (1.0 - keep) * slope;
                *square = keep_squares * *square + (1.0 - keep_squares) * slope * slope;
                *value -= rate * (*mean / mean_of) / ((*square / square_of).sqrt() + 1e-8);
            }
        }
    }
}

/// The stack in the steps in which the engine stores it.
fn stored(exact: &Stack<f32>) -> Stack<i32> {
    let steps = |table: &Vec<f32>, unit: i32| -> Vec<i32> {
        let steps = table.iter().map(|value| (value * unit as f32).round());
        steps.map(|step| step as i32).collect()
    };
    Stack {
        weights: exact
            .weights
            .each_ref()
            .map(|table| steps(table, QB.into())),
        biases: exact.biases.each_ref().map(|table| steps(table, UNIT)),
    }
}

/// The values of a stored stack.
fn exact(stored: &Stack<i32>) -> Stack<f32> {
    let values = |table: &Vec<i32>, unit: i32| -> Vec<f32> {
        table.iter().map(|&w| w as f32 / unit as f32).collect()
    };
    Stack {
        weights: stored
            .weights
            .each_ref()
            .map(|table| values(table, QB.into())),
        biases: stored.biases.each_ref().map(|table| values(table, UNIT)),
    }
}

/// Learns `start` once more from `positions`.
fn learn(
    start: &Stack<i32>,
    stacks: Stacks,
    positions: &Positions,
    options: &Options,
    seed: u64,
) -> Stack<i32> {
    let mut rng = SplitMix64::new(seed);
    let mut stack = exact(start);
    let mut adam = Adam {
        means: zeros(&stack),
        squares: zeros(&stack),
        steps: 0,
    };
    let mut order: Vec<usize> = (0..positions.targets.len()).collect();
    let batch = BATCH.min(order.len());
    let steps = (options.passes * order.len() as f64 / batch as f64).ceil() as usize;
    let mut next = order.len();
    let most = f32::from(i8::MAX) / f32::from(QB);
    for step in 0..steps {
        if next + batch > order.len() {
            for i in (1..order.len()).rev() {
                order.swap(i, rng.below(i as u64 + 1) as usize);
            }
            next = 0;
        }
        let chosen = &order[next..next + batch];
        next += batch;

        // Added up in the order of the parts, whichever core was first, so
        // that every run gives the same.
        let read = Stack {
            biases: stack.biases.clone(),
            ..exact(&stored(&stack))
        };
        let mut parts = vec![None; chosen.len().div_ceil(PART)];
        fit::on_every_core(chosen.chunks(PART).zip(&mut parts), |(chosen, part)| {
            *part = Some(slopes(&read, stacks, positions, chosen));
        });
        let weight: f32 = chosen.iter().map(|&place| positions.weights[place]).sum();
        let mut mean = zeros(&stack);
        for part in parts.iter().flatten() {
            for (sums, part) in tables_mut(&mut mean).zip(tables(part)) {
                add(sums, 1.0 / weight, part);
            }
        }
        let falling = 1.0 - 0.98 * step as f32 / steps as f32;
        let rising = ((step + 1) as f32 / FIRST_STEPS).min(1.0);
        adam.step(&mut stack, &mean, options.rate * falling * rising);
        for weight in stack.weights.iter_mut().flatten() {
            *weight = weight.clamp(-most, most);
        }
    }
    stored(&stack)
}

/// The mean error of `stack` on `positions`, in the engine's arithmetic.
fn error(stack: &Stack<i32>, stacks: Stacks, positions: &Positions) -> f64 {
    let hidden = positions.inputs.len() / positions.targets.len();
    let places: Vec<usize> = (0..positions.targets.len()).collect();
    let errors = fit::map(&places, |&place| {
        let inputs = &positions.inputs[place * hidden..][..hidden];
        let output = stack.read(inputs, stacks).output as f32 / UNIT as f32;
        f64::from(expected(output) - positions.targets[place]).powi(2)
    });
    let weights = positions.weights.iter().map(|&weight| f64::from(weight));
    let sum: f64 = errors.iter().zip(weights.clone()).map(|(e, w)| e * w).sum();
    sum / weights.sum::<f64>()
}

/// The second set of `network`'s stacks.
fn second_set(network: &Network, options: &Options) -> Result<Vec<Stack<i32>>, String> {
    let stacks = network.shape.stacks;
    let mut second = Vec::new();
    for (number, stack) in network.stacks.iter().enumerate() {
        let [positions, apart] = gather(network, options, number)?;
        let count = positions.targets.len() + apart.targets.len();
        if count < fit::LEAST {
            println!("stack {number}: only {count} positions, left as it is");
            second.push(stack.clone());
            continue;
        }
        let learned = learn(stack, stacks, &positions, options, number as u64 + 1);
        let [before, after] = [stack, &learned].map(|stack| error(stack, stacks, &apart));
        let better = after < before;
        println!(
            "stack {number}: {count} positions; error {before:.6}, now {after:.6}{}",
            if better { "" } else { ": left as it is" }
        );
        second.push(if better { learned } else { stack.clone() });
    }
    Ok(second)
}

fn run(options: &Options) -> Result<(), String> {
    let path = &options.network;
    let mut file = std::fs::read(path).map_err(|error| format!("{path}: {error}"))?;
    let mut network = Network::from_bytes(&file).map_err(|why| format!("{path}: {why}"))?;
    network.stacks = second_set(&network, options)?;
    let learned_with = chess960::fnv1a(&file[HEADER..]);
    let second = chess960::file(&network.stack_bytes(), learned_with);
    chess960::join(&mut file, &second)?;
    for (path, bytes) in [(&options.both, &file), (&options.second, &second)] {
        std::fs::write(path, bytes).map_err(|error| format!("{path}: {error}"))?;
        println!("{path}: {} bytes", bytes.len());
    }
    println!("learned with the network {learned_with:016x}");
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

    fn options(sources: &str) -> Result<Options, String> {
        let text = format!("--passes 2 --rate 0.01 in.nnue both.nnue second.bin {sources}");
        parse(
            &text
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn options_are_read() {
        let options = options("games.data:3:0.3 C:\\searched.data:1:0").unwrap();
        assert_eq!((options.passes, options.rate), (2.0, 0.01));
        assert_eq!(options.second, "second.bin");
        let source = |file: &str, weight, share| Source {
            file: file.into(),
            weight,
            share,
        };
        let expected = [
            source("games.data", 3.0, 0.3),
            source("C:\\searched.data", 1.0, 0.0),
        ];
        assert_eq!(options.sources, expected);
    }

    #[test]
    fn wrong_options_are_refused() {
        for wrong in ["", "a.data", "a.data:1", "a:1:2", "a:0:1", "a:x:0", "--x"] {
            assert!(options(wrong).is_err(), "{wrong}");
        }
        assert!(parse(&["--rate".into(), "0".into()]).is_err());
    }

    /// Made-up positions: what feeds the stack at random, a little of it not
    /// 0, with the results that `wanted` expects there.
    fn made_up(wanted: &Stack<i32>, stacks: Stacks, hidden: usize, count: usize) -> Positions {
        let mut rng = SplitMix64::new(5);
        let mut made = Positions::default();
        for _ in 0..count {
            let mut input = || (rng.below(509) as i32 - 254).max(0) as u8;
            let inputs: Vec<u8> = (0..hidden).map(|_| input()).collect();
            let output = wanted.read(&inputs, stacks).output as f32 / UNIT as f32;
            made.targets.push(expected(output));
            made.weights.push(1.0 + (made.targets.len() % 3) as f32);
            made.inputs.extend(inputs);
        }
        made
    }

    #[test]
    fn slopes_are_those_of_the_error() {
        let network = random_network(16, 8, 3);
        let positions = made_up(&network.stacks[1], network.shape.stacks, 16, 30);
        let all: Vec<usize> = (0..30).collect();
        for (dual, skip) in [(true, true), (true, false), (false, true), (false, false)] {
            let stacks = Stacks {
                dual,
                skip,
                ..network.shape.stacks
            };
            // The later layers read less: their first inputs' weights serve.
            let mut stack = exact(&network.stacks[2]);
            let widths = [16, stacks.second_inputs(), stacks.output_inputs()];
            for (layer, width) in widths.into_iter().enumerate() {
                let length = stack.weights[layer].len() / stack.biases[layer].len();
                let rows = stack.weights[layer].chunks(length);
                stack.weights[layer] = rows.flat_map(|row| &row[..width]).copied().collect();
            }
            // `fit` evaluates a stack in its own way, and exactly enough for
            // a difference.
            let error = |stack: &Stack<f32>, layer: usize, bias: bool, at: usize, by: f64| {
                let wide = |tables: &[Vec<f32>; 3]| {
                    let wide = |table: &Vec<f32>| table.iter().map(|&x| f64::from(x)).collect();
                    tables.each_ref().map(wide)
                };
                let mut stack = Stack::<f64> {
                    weights: wide(&stack.weights),
                    biases: wide(&stack.biases),
                };
                let tables = if bias {
                    &mut stack.biases
                } else {
                    &mut stack.weights
                };
                tables[layer][at] += by;
                let of = |place: usize| {
                    let inputs = &positions.inputs[16 * place..][..16];
                    let output = fit::read_exactly(&stack, inputs, stacks).output;
                    let result = 1.0 / (1.0 + (-output).exp());
                    let error = result - f64::from(positions.targets[place]);
                    f64::from(positions.weights[place]) * error * error
                };
                all.iter().map(|&place| of(place)).sum::<f64>()
            };
            let found = slopes(&stack, stacks, &positions, &all);
            for layer in 0..3 {
                for (bias, table) in [(false, &found.weights), (true, &found.biases)] {
                    for (at, &slope) in table[layer].iter().enumerate() {
                        let by = |by: f64| error(&stack, layer, bias, at, by);
                        let measured = (by(1e-6) - by(-1e-6)) / 2e-6;
                        let near =
                            (f64::from(slope) - measured).abs() < 1e-4 * (1.0 + measured.abs());
                        assert!(near, "layer {layer}, {bias}, {at}: {slope} {measured}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_stack_learns_what_another_says() {
        let network = random_network(16, 8, 4);
        let (stacks, [start, wanted]) = (network.shape.stacks, [0, 5].map(|i| &network.stacks[i]));
        let positions = made_up(wanted, stacks, 16, 6_000);
        let mut options = options("a:1:0").unwrap();
        (options.passes, options.rate) = (300.0, 0.02);
        let learned = learn(start, stacks, &positions, &options, 1);
        let [before, after] = [start, &learned].map(|stack| error(stack, stacks, &positions));
        assert!(after < before / 20.0, "{before} {after}");
        // The engine stores weights in a byte.
        let weights = learned.weights.iter().flatten();
        assert!(weights.clone().all(|weight| weight.abs() <= 127));
        assert_eq!(learned, learn(start, stacks, &positions, &options, 1));
    }

    #[test]
    fn the_first_set_stays_and_the_second_goes_behind_it() {
        let folder = std::env::temp_dir().join(format!("ferrook-stacks-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = |name: &str| folder.join(name).display().to_string();
        let network = random_network(32, 16, 6);
        let file = network.to_bytes();
        std::fs::write(path("in.nnue"), &file).unwrap();
        // Enough of the same few positions for their stacks.
        let boards: Vec<ChessBoard> = positions().into_iter().cycle().take(40_000).collect();
        let mut data = std::io::BufWriter::new(std::fs::File::create(path("a.data")).unwrap());
        ChessBoard::write_to_bin(&mut data, &boards).unwrap();
        drop(data);
        let [net, both, second, data] = ["in.nnue", "both.nnue", "second.bin", "a.data"].map(path);
        let args = [net, both.clone(), second.clone(), format!("{data}:1:0.5")];
        run(&parse(&args).unwrap()).unwrap();

        let (both, second) = (std::fs::read(both).unwrap(), std::fs::read(second).unwrap());
        assert_eq!((both[63], &both[64..file.len()]), (1, &file[64..]));
        assert_eq!(both[file.len()..][..second.len() - 16], second[16..]);
        assert_ne!(second[16..], network.stack_bytes());
        // Read as one of standard chess, it is the network that it was.
        let read = Network::from_bytes(&both).unwrap();
        assert_eq!(read.stacks, network.stacks);
        std::fs::remove_dir_all(folder).unwrap();
    }
}
