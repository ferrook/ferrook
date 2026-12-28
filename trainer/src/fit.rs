// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Rounds the layers of a stack so that its evaluations come out right,
//! rather than each weight for itself.
//!
//! The engine stores these weights in steps of 1/64 and reads values in
//! steps of 1/254 and 1/127, so every evaluation is a little off, and rounding each
//! weight to the nearest step does not make that error least. To first
//! order, a step more in one weight adds a known amount to the evaluation of
//! each position. So the best steps for all weights of a stack together are
//! those with the least sum of squared errors over many positions, a
//! quadratic function of whole numbers. Nagel and others ("Up or down?
//! Adaptive rounding for post-training quantization", ICML 2020) choose
//! between rounding a weight up and down in this way, layer by layer; here a
//! weight may go further, and the three layers are rounded together, for one
//! error at the end. The biases are stored finely enough to take up what
//! they can of it.
//!
//! A tabu search looks for the steps (Glover, "Tabu search, part I", ORSA
//! Journal on Computing, 1989): it always takes the step that lowers the
//! error most, or raises it least, and then leaves that weight alone for a
//! while, so that it climbs out of the dips on its way. An error counts by
//! the slope of the expected result at that evaluation, as in training.

use std::sync::Mutex;

use ferrook_core::rng::SplitMix64;

use crate::netfile::{QB, Stacks};
use crate::network::{PRODUCT, Stack, UNIT};

/// With fewer positions than this, a stack stays as it is: they say too
/// little about thousands of weights.
pub const LEAST: usize = 5_000;
/// The rounds over all weights of a stack, each from what the last one left.
const ROUNDS: usize = 2;
/// How many weights of the first layer a turn changes, which bounds the
/// memory: the search needs the square of that many numbers of 4 bytes.
const AT_ONCE: usize = 8_192;
/// How many whole steps a weight may go from its exact value, either way.
const REACH: f64 = 2.0;
/// The moves of a search, and how many without a new best end it.
const MOVES: u64 = 60_000;
const PATIENCE: u64 = 4_000;
/// How many moves a weight stays as it is after a step: less than this, and
/// at least an eighth of it.
const TABU: u64 = 80;
/// How many positions are added up at once.
const BATCH: usize = 1_024;

/// Calls `work` with every item, on every core.
pub fn on_every_core<T: Send>(items: impl Iterator<Item = T> + Send, work: impl Fn(T) + Sync) {
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let items = Mutex::new(items);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let item = items.lock().expect("no thread panicked").next();
                    let Some(item) = item else { break };
                    work(item);
                }
            });
        }
    });
}

/// What the exact stack makes of one position.
pub struct Exactly {
    pub output: f64,
    /// How much a neuron's sum adds to the output, to first order, for the
    /// first two layers.
    slopes: [Vec<f64>; 2],
}

/// Evaluates `stack` on what [`Network::stack_inputs`] gives, in floating
/// point.
///
/// [`Network::stack_inputs`]: crate::network::Network::stack_inputs
pub fn read_exactly(stack: &Stack<f64>, inputs: &[u8], stacks: Stacks) -> Exactly {
    let inputs: Vec<f64> = inputs
        .iter()
        .map(|&x| f64::from(x) / f64::from(PRODUCT))
        .collect();
    let sums = |layer: usize, inputs: &[f64]| -> Vec<f64> {
        let rows = stack.weights[layer].chunks_exact(inputs.len());
        let sum = |(row, &bias): (&[f64], &f64)| {
            bias + row.iter().zip(inputs).map(|(&w, &x)| w * x).sum::<f64>()
        };
        rows.zip(&stack.biases[layer]).map(sum).collect()
    };
    // The value and the slope of a clipped sum, and of its square.
    let clipped = |x: f64| (x.clamp(0.0, 1.0), f64::from(u8::from(x > 0.0 && x < 1.0)));
    let squared = |x: f64| (x.clamp(0.0, 1.0).powi(2), 2.0 * x * clipped(x).1);
    let first = sums(0, &inputs);
    let (second, by_first): (Vec<f64>, Vec<f64>) = if stacks.dual {
        let squares = first
            .iter()
            .map(|&x| (squared(x.abs()).0, squared(x.abs()).1 * x.signum()));
        first.iter().map(|&x| clipped(x)).chain(squares).unzip()
    } else {
        first.iter().map(|&x| squared(x)).unzip()
    };
    let (mut last, by_second): (Vec<f64>, Vec<f64>) =
        sums(1, &second).into_iter().map(squared).unzip();
    if stacks.skip {
        last.extend(&second);
    }
    let output = sums(2, &last)[0];
    // Back from the output to each sum.
    let (direct, skipping) = stack.weights[2].split_at(by_second.len());
    let by_second: Vec<f64> = by_second.iter().zip(direct).map(|(s, w)| s * w).collect();
    let mut by_read = vec![0.0; second.len()];
    for (row, slope) in stack.weights[1].chunks_exact(second.len()).zip(&by_second) {
        by_read
            .iter_mut()
            .zip(row)
            .for_each(|(sum, w)| *sum += slope * w);
    }
    by_read
        .iter_mut()
        .zip(skipping)
        .for_each(|(sum, w)| *sum += w);
    let mut slopes = vec![0.0; first.len()];
    for (i, (read, slope)) in by_read.iter().zip(&by_first).enumerate() {
        slopes[i % first.len()] += read * slope;
    }
    Exactly {
        output,
        slopes: [slopes, by_second],
    }
}

/// The positions of one stack, with what the exact stack makes of them.
struct Task<'a> {
    stacks: Stacks,
    inputs: Vec<&'a [u8]>,
    exact: Vec<Exactly>,
    /// The slope of the expected result at the exact evaluation, 1 at 0.
    weights: Vec<f64>,
}

impl<'a> Task<'a> {
    fn new(trained: &Stack<f64>, inputs: Vec<&'a [u8]>, stacks: Stacks) -> Task<'a> {
        let exact = map(&inputs, |inputs| read_exactly(trained, inputs, stacks));
        let slope = |exact: &Exactly| {
            let expected = 1.0 / (1.0 + (-exact.output).exp());
            4.0 * expected * (1.0 - expected)
        };
        Task {
            stacks,
            weights: exact.iter().map(slope).collect(),
            inputs,
            exact,
        }
    }

    /// The weighted mean square of `stack`'s errors, in units of the output.
    fn error(&self, stack: &Stack<i32>) -> f64 {
        let outputs = map(&self.inputs, |inputs| {
            stack.read(inputs, self.stacks).output
        });
        let (mut sum, mut weights) = (0.0, 0.0);
        for ((output, exact), weight) in outputs.iter().zip(&self.exact).zip(&self.weights) {
            let error = f64::from(*output) / f64::from(UNIT) - exact.output;
            sum += (weight * error).powi(2);
            weights += weight.powi(2);
        }
        sum / weights
    }
}

/// `work` of each item, on every core.
pub fn map<T: Sync, U: Send>(items: &[T], work: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let mut results: Vec<Option<U>> = items.iter().map(|_| None).collect();
    let chunks = items.chunks(64).zip(results.chunks_mut(64));
    on_every_core(chunks, |(items, results)| {
        for (item, result) in items.iter().zip(results) {
            *result = Some(work(item));
        }
    });
    results
        .into_iter()
        .map(|result| result.expect("every item is done"))
        .collect()
}

/// A stack rounded as a whole.
pub struct Fitted {
    pub stack: Stack<i32>,
    /// The root of the weighted mean square of the evaluations' errors, on
    /// the positions kept apart, in units of the output: of each weight
    /// rounded for itself, and of [`Fitted::stack`].
    pub errors: [f64; 2],
}

/// Rounds `trained` as a whole, from `rounded`, its weights each to the
/// nearest step. `inputs` holds what feeds the stack at each position, and
/// each tenth is kept apart: the result stands only if it is better there.
pub fn fit(trained: &Stack<f64>, rounded: &Stack<i32>, inputs: &[&[u8]], stacks: Stacks) -> Fitted {
    let part = |apart: bool| {
        let positions = inputs.iter().enumerate();
        let chosen = positions.filter(|(i, _)| (i % 10 == 9) == apart);
        Task::new(trained, chosen.map(|(_, &inputs)| inputs).collect(), stacks)
    };
    let (task, apart) = (part(false), part(true));
    let hidden = inputs[0].len();
    let neurons: Vec<usize> = (0..stacks.first).collect();
    let mut stack = rounded.clone();
    let mut least = task.error(&stack);
    let mut turn = 0;
    for _ in 0..ROUNDS {
        for neurons in neurons.chunks((AT_ONCE / hidden).max(1)) {
            turn += 1;
            let next = improved(trained, &stack, &task, neurons, turn);
            let error = task.error(&next);
            if error < least {
                (stack, least) = (next, error);
            }
        }
    }
    let errors = [rounded, &stack].map(|stack| apart.error(stack).sqrt());
    if errors[1] < errors[0] {
        return Fitted { stack, errors };
    }
    Fitted {
        stack: rounded.clone(),
        errors: [errors[0]; 2],
    }
}

/// `stack` with better steps for the weights of the first layer's `neurons`
/// and for all of the later layers'.
fn improved(
    trained: &Stack<f64>,
    stack: &Stack<i32>,
    task: &Task,
    neurons: &[usize],
    seed: u64,
) -> Stack<i32> {
    // The weights that may change: the layer, and the place in it.
    let hidden = task.inputs[0].len();
    let first = neurons.iter().flat_map(|a| a * hidden..(a + 1) * hidden);
    let later = (1..3).flat_map(|layer| (0..stack.weights[layer].len()).map(move |i| (layer, i)));
    let places: Vec<(usize, usize)> = first.map(|i| (0, i)).chain(later).collect();
    let (squares, biases) = normal_equations(stack, task, &places);
    let ranges = places.iter().map(|&(layer, i)| {
        let (now, exact) = (
            stack.weights[layer][i],
            trained.weights[layer][i] * f64::from(QB),
        );
        let low = ((exact - REACH).ceil() as i32).min(now).max(-127);
        let high = ((exact + REACH).floor() as i32).max(now).min(127);
        (low - now, high - now)
    });
    let steps = search(&squares, &ranges.collect::<Vec<_>>(), seed);
    let mut next = stack.clone();
    for (&(layer, i), &step) in places.iter().zip(&steps) {
        next.weights[layer][i] += step;
    }
    // The biases that fit these steps best.
    let mut shifts = biases.iter().map(|bias| {
        let taken = bias
            .iter()
            .zip(&steps)
            .map(|(b, &step)| b * f64::from(step));
        let shift = -taken.sum::<f64>() - bias[steps.len()];
        (shift * f64::from(UNIT)).round() as i32
    });
    for bias in next.biases.iter_mut().flatten() {
        *bias += shifts.next().expect("a shift for each bias");
    }
    next
}

/// The error as a function of the steps: that of no step, how each step
/// changes it, and how each two do together.
struct Squares {
    error: f64,
    /// Half the slope of the error by each step.
    slopes: Vec<f64>,
    /// For each step a row with its products with all others.
    products: Vec<f32>,
}

/// The least-squares problem of the steps at `places`, once the biases have
/// taken up what they can; and for each bias what it takes up of each step,
/// and of the errors as they are.
fn normal_equations(
    stack: &Stack<i32>,
    task: &Task,
    places: &[(usize, usize)],
) -> (Squares, Vec<Vec<f64>>) {
    // To first order, what a step of a weight adds to the output is the
    // product of what the weight reads and of the slope of its neuron's sum;
    // a bias reads 1. A column holds this for one weight at each position.
    // So a column is the product of one row of `slopes` and one of `reads`:
    // the neurons of all layers, then the errors as they are; and the inputs
    // of all layers, then 1.
    let widths = [0, 1, 2].map(|layer| stack.biases[layer].len());
    let inputs = [0, 1, 2].map(|layer| stack.weights[layer].len() / widths[layer]);
    let (slopes, reads) = (
        widths.iter().sum::<usize>() + 1,
        inputs.iter().sum::<usize>() + 1,
    );
    let mut columns: Vec<(usize, usize)> = places
        .iter()
        .map(|&(layer, i)| {
            let (neuron, input) = (i / inputs[layer], i % inputs[layer]);
            let before = |sizes: &[usize; 3]| sizes[..layer].iter().sum::<usize>();
            (before(&widths) + neuron, before(&inputs) + input)
        })
        .collect();
    let steps = columns.len();
    columns.extend((0..slopes).map(|i| (i, reads - 1)));
    let size = columns.len();
    let mut products = vec![0f32; size * size];
    let positions: Vec<usize> = (0..task.inputs.len()).collect();
    let total: f64 = task.weights.iter().map(|w| w * w).sum();
    for batch in positions.chunks(BATCH) {
        let factors = map(batch, |&at| {
            let reading = stack.read(task.inputs[at], task.stacks);
            let exact = &task.exact[at];
            let weight = task.weights[at] / total.sqrt();
            let error = f64::from(reading.output) / f64::from(UNIT) - exact.output;
            let [first, second] = &exact.slopes;
            let slopes = first.iter().chain(second).chain([&1.0, &error]);
            // What a step of 1/64 of a weight adds to its neuron's sum.
            let step = (PRODUCT * i32::from(QB)) as f32;
            let first = task.inputs[at].iter().map(|&x| f32::from(x) / step);
            let later = reading.second.into_iter().chain(reading.last);
            let reads = first.chain(later.map(|x| x as f32 / UNIT as f32));
            (
                slopes.map(|s| (weight * s) as f32).collect::<Vec<_>>(),
                reads.chain([1.0]).collect::<Vec<_>>(),
            )
        });
        let slope_rows = turned(factors.iter().map(|f| &f.0[..]), slopes);
        let read_rows = turned(factors.iter().map(|f| &f.1[..]), reads);
        let mut table = vec![0f32; size * BATCH];
        let rows = table.chunks_mut(BATCH).zip(&columns);
        on_every_core(rows, |(row, &(slope, read))| {
            let slopes = &slope_rows[slope * BATCH..][..BATCH];
            let reads = &read_rows[read * BATCH..][..BATCH];
            for ((value, s), r) in row.iter_mut().zip(slopes).zip(reads) {
                *value = s * r;
            }
        });
        add_products(&mut products, &table, size);
    }

    // The best biases follow from the steps by linear equations, which take
    // them out of the problem.
    let free = steps..size - 1;
    let at = |i: usize, j: usize| f64::from(products[i.max(j) * size + i.min(j)]);
    let mut inner: Vec<Vec<f64>> = free
        .clone()
        .map(|i| free.clone().map(|j| at(i, j)).collect())
        .collect();
    let with: Vec<Vec<f64>> = free
        .clone()
        .map(|f| (0..steps).chain([size - 1]).map(|i| at(f, i)).collect())
        .collect();
    let mut taken = with.clone();
    solve(&mut inner, &mut taken);
    let left = |i: usize, j: usize, value: f64| {
        let taken = with
            .iter()
            .zip(&taken)
            .map(|(with, taken)| with[i] * taken[j]);
        value - taken.sum::<f64>()
    };
    let error = left(steps, steps, at(size - 1, size - 1));
    let slopes = (0..steps)
        .map(|i| left(i, steps, at(i, size - 1)))
        .collect();
    let mut kept = vec![0f32; steps * steps];
    on_every_core(kept.chunks_mut(steps).enumerate(), |(i, row)| {
        for (j, value) in row.iter_mut().enumerate() {
            *value = products[i.max(j) * size + i.min(j)];
        }
        for (with, taken) in with.iter().zip(&taken) {
            let with = with[i] as f32;
            for (value, &taken) in row.iter_mut().zip(taken) {
                *value -= with * taken as f32;
            }
        }
    });
    let squares = Squares {
        error,
        slopes,
        products: kept,
    };
    (squares, taken)
}

/// The rows of `positions`, `width` numbers each, as columns: for each
/// number a row of [`BATCH`], with zeros for positions that are missing.
fn turned<'a>(positions: impl Iterator<Item = &'a [f32]>, width: usize) -> Vec<f32> {
    let mut rows = vec![0f32; width * BATCH];
    for (at, position) in positions.enumerate() {
        for (row, &value) in rows.as_chunks_mut::<BATCH>().0.iter_mut().zip(position) {
            row[at] = value;
        }
    }
    rows
}

/// Adds to `products`, `size` rows of `size`, the products of each two rows
/// of `table`, [`BATCH`] numbers each; only up to the diagonal.
fn add_products(products: &mut [f32], table: &[f32], size: usize) {
    /// So many rows are taken at once, as fit into a core's cache.
    const ROWS: usize = 32;
    let row_of = |i: usize| &table[i * BATCH..][..BATCH];
    let blocks = products.chunks_mut(ROWS * size).enumerate();
    // The longest rows first, so that no core ends up with one alone.
    on_every_core(blocks.rev(), |(block, rows)| {
        let first = block * ROWS;
        for j in 0..(first + ROWS).min(size) {
            let other = row_of(j);
            let from = j.saturating_sub(first);
            for (i, row) in rows.chunks_exact_mut(size).enumerate().skip(from) {
                row[j] += dot(row_of(first + i), other);
            }
        }
    });
}

/// The sum of the products of two rows, in as many partial sums as let the
/// compiler use vectors.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const SUMS: usize = 32;
    let mut sums = [0f32; SUMS];
    for (a, b) in a.as_chunks::<SUMS>().0.iter().zip(b.as_chunks::<SUMS>().0) {
        for i in 0..SUMS {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum()
}

/// Solves the linear equations `matrix` x = `right` for every column of
/// `right` at once, which then holds the solutions, by Gauss's elimination.
/// The matrix is symmetric and not negative; a little on its diagonal keeps
/// a neuron that never moves from dividing by zero.
fn solve(matrix: &mut [Vec<f64>], right: &mut [Vec<f64>]) {
    let largest = (0..matrix.len()).map(|i| matrix[i][i]).fold(0.0, f64::max);
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] += 1e-9 * largest;
    }
    for pivot in 0..matrix.len() {
        let scale = 1.0 / matrix[pivot][pivot];
        for table in [&mut *matrix, &mut *right] {
            table[pivot].iter_mut().for_each(|value| *value *= scale);
        }
        for other in (0..matrix.len()).filter(|&other| other != pivot) {
            let factor = matrix[other][pivot];
            for table in [&mut *matrix, &mut *right] {
                let [row, pivot] = table.get_disjoint_mut([other, pivot]).expect("two rows");
                row.iter_mut()
                    .zip(pivot)
                    .for_each(|(value, p)| *value -= factor * *p);
            }
        }
    }
}

/// Looks for the steps, each within its range, that make the error least.
fn search(squares: &Squares, ranges: &[(i32, i32)], seed: u64) -> Vec<i32> {
    let count = ranges.len();
    let mut slopes = squares.slopes.clone();
    let alone: Vec<f64> = (0..count)
        .map(|i| f64::from(squares.products[i * (count + 1)]))
        .collect();
    let mut steps = vec![0; count];
    let mut free_from = vec![0; count];
    let mut error = squares.error;
    let (mut best, mut least, mut found) = (steps.clone(), error, 0);
    let mut rng = SplitMix64::new(seed);
    for now in 0..MOVES {
        // The error that counts as a new best one: without a margin, the
        // rounding of these numbers would let the search step back to the
        // best place at once, again and again.
        let goal = least * (1.0 - 1e-6);
        // The step that lowers the error most, or raises it least.
        let mut choice = (f64::INFINITY, 0, 0);
        for i in 0..count {
            let down = if slopes[i] > 0.0 { -1 } else { 1 };
            let inside = |step: i32| (ranges[i].0..=ranges[i].1).contains(&(steps[i] + step));
            let step = if inside(down) { down } else { -down };
            let change = alone[i] + 2.0 * f64::from(step) * slopes[i];
            let allowed = free_from[i] <= now || error + change < goal;
            // A weight that nothing reads has no say.
            if change < choice.0 && alone[i] > 0.0 && allowed && inside(step) {
                choice = (change, i, step);
            }
        }
        let (change, i, step) = choice;
        if step != 0 {
            steps[i] += step;
            error += change;
            let most = TABU.min(count as u64);
            free_from[i] = now + 1 + most / 8 + rng.below(most - most / 8);
            let products = &squares.products[i * count..][..count];
            for (slope, &product) in slopes.iter_mut().zip(products) {
                *slope += f64::from(step) * f64::from(product);
            }
        }
        if error < goal {
            (least, found) = (error, now);
            best.copy_from_slice(&steps);
        } else if now - found > PATIENCE {
            break;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::Shape;
    use crate::network::tests::random;

    /// A stack that reads 16 inputs a position, in floating point and
    /// rounded, and inputs at random, many of them 0.
    fn example(positions: usize) -> (Stack<f64>, Stack<i32>, Vec<Vec<u8>>, Stacks) {
        let (header, exact) = random(16, 8, 7);
        let shape = Shape::of(&header).unwrap();
        let network = crate::network::Network::rounded(&header, &exact).unwrap();
        let trained = exact.stacks(&shape).unwrap().swap_remove(2);
        let mut rng = SplitMix64::new(8);
        let mut input = || 2 * (rng.below(255) as u8).saturating_sub(127);
        let inputs = (0..positions).map(|_| (0..16).map(|_| input()).collect());
        (
            trained,
            network.stacks[2].clone(),
            inputs.collect(),
            shape.stacks,
        )
    }

    #[test]
    fn slopes_are_those_of_the_exact_stack() {
        let (trained, _, inputs, plain) = example(40);
        for (dual, skip) in [(true, true), (true, false), (false, true), (false, false)] {
            let stacks = Stacks {
                dual,
                skip,
                ..plain
            };
            // The later layers read less: their first inputs' weights serve.
            let mut stack = trained.clone();
            let widths = [16, stacks.second_inputs(), stacks.output_inputs()];
            for (layer, width) in widths.into_iter().enumerate() {
                let rows = trained.weights[layer]
                    .chunks(trained.weights[layer].len() / trained.biases[layer].len());
                stack.weights[layer] = rows.flat_map(|row| &row[..width]).copied().collect();
            }
            for inputs in &inputs {
                let before = read_exactly(&stack, inputs, stacks);
                for layer in 0..2 {
                    for (neuron, slope) in before.slopes[layer].iter().enumerate() {
                        let output = |shift: f64| {
                            let mut moved = stack.clone();
                            moved.biases[layer][neuron] += shift;
                            read_exactly(&moved, inputs, stacks).output
                        };
                        let measured = (output(1e-6) - output(-1e-6)) / 2e-6;
                        assert!((slope - measured).abs() < 1e-4, "{slope} {measured}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_search_finds_the_least_error_of_a_small_problem() {
        // Six steps of -1, 0 or 1 each: all 729 choices can be tried.
        let mut rng = SplitMix64::new(3);
        for _ in 0..20 {
            let mut number = || rng.below(2_001) as f64 / 1_000.0 - 1.0;
            let rows: Vec<[f64; 7]> = (0..10).map(|_| std::array::from_fn(|_| number())).collect();
            let sum = |i: usize, j: usize| rows.iter().map(|row| row[i] * row[j]).sum::<f64>();
            let squares = Squares {
                error: sum(6, 6),
                slopes: (0..6).map(|i| sum(i, 6)).collect(),
                products: (0..36).map(|at| sum(at / 6, at % 6) as f32).collect(),
            };
            let error = |steps: &[i32]| -> f64 {
                let rest = |row: &[f64; 7]| {
                    row[6]
                        + steps
                            .iter()
                            .zip(row)
                            .map(|(&s, x)| f64::from(s) * x)
                            .sum::<f64>()
                };
                rows.iter().map(|row| rest(row).powi(2)).sum()
            };
            let all = (0..729).map(|n| [1, 3, 9, 27, 81, 243].map(|power| n / power % 3 - 1));
            let least = all.map(|steps| error(&steps)).fold(f64::INFINITY, f64::min);
            let found = search(&squares, &[(-1, 1); 6], 1);
            assert!(error(&found) <= least + 1e-5, "{} {least}", error(&found));
            assert!(error(&[0; 6]) >= least);
        }
    }

    #[test]
    fn a_stack_rounded_as_a_whole_is_nearer_to_the_exact_one() {
        let (trained, rounded, inputs, stacks) = example(6_000);
        let inputs: Vec<&[u8]> = inputs.iter().map(|inputs| &inputs[..]).collect();
        let fitted = fit(&trained, &rounded, &inputs, stacks);
        assert!(
            fitted.errors[1] < 0.7 * fitted.errors[0],
            "{:?}",
            fitted.errors
        );
        // No weight went further than it may.
        for layer in 0..3 {
            for (&step, &exact) in fitted.stack.weights[layer]
                .iter()
                .zip(&trained.weights[layer])
            {
                assert!((f64::from(step) - 64.0 * exact).abs() <= REACH + 1e-9);
            }
        }
    }

    #[test]
    fn linear_equations_are_solved() {
        let matrix = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.0],
            vec![0.5, 0.0, 2.0],
        ];
        let mut right = vec![vec![1.0, 0.0], vec![2.0, 1.0], vec![3.0, -1.0]];
        let before = right.clone();
        solve(&mut matrix.clone(), &mut right);
        for (row, wanted) in matrix.iter().zip(&before) {
            for column in 0..2 {
                let sum: f64 = row.iter().zip(&right).map(|(m, x)| m * x[column]).sum();
                assert!((sum - wanted[column]).abs() < 1e-6);
            }
        }
    }
}
