// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! What a training with threat inputs leaves on the disk: a checkpoint every
//! so many superbatches and one at the end, each with the losses so far.
//!
//! The folders hold the same files as those of a training without such
//! inputs, which bullet writes itself, so `--resume`, `--check` and `pack`
//! read both kinds alike.

use bullet_lib::{
    nn::{
        ExecutionContext,
        optimiser::{AdamWOptimiser, Optimiser},
    },
    trainer::save::SavedFormat,
    value::save,
};
use bullet_trainer::run::Step;

/// How many batches a line of a checkpoint's `log.txt` sums up.
const STRETCH: usize = 32;

/// The losses of a training, as the mean of each stretch of batches.
#[derive(Default)]
struct Losses {
    /// The superbatch and the batch that ended a stretch, and its mean loss:
    /// the lines of `log.txt`.
    lines: Vec<(usize, usize, f32)>,
    /// What the batches since then have lost.
    open: Vec<f32>,
}

impl Losses {
    fn add(&mut self, step: Step, loss: f32) {
        self.open.push(loss);
        if ends_stretch(step) {
            let mean = self.open.iter().sum::<f32>() / self.open.len() as f32;
            self.lines.push((step.superbatch(), step.batch(), mean));
            self.open.clear();
        }
    }
}

/// Whether a stretch ends with the batch at `step`: with every
/// [`STRETCH`]th, counted from a superbatch's first, and with its last, so
/// that no stretch reaches over two superbatches.
fn ends_stretch(step: Step) -> bool {
    let last = step.batches_per_superbatch() - 1;
    step.batch() == last || step.batch().is_multiple_of(STRETCH)
}

/// Keeps a training's losses and writes its checkpoints.
pub struct Checkpoints<'a> {
    /// The folder of the checkpoint after a superbatch.
    folder: &'a dyn Fn(usize) -> String,
    /// How many superbatches apart they are.
    every: usize,
    /// What a checkpoint's network file holds.
    format: &'a [SavedFormat],
    losses: Losses,
}

impl<'a> Checkpoints<'a> {
    pub fn new(
        folder: &'a dyn Fn(usize) -> String,
        every: usize,
        format: &'a [SavedFormat],
    ) -> Checkpoints<'a> {
        Checkpoints {
            folder,
            every,
            format,
            losses: Losses::default(),
        }
    }

    /// Takes in the loss of the batch at `step`.
    pub fn batch_done(&mut self, step: Step, loss: f32) {
        self.losses.add(step, loss);
    }

    /// Writes a checkpoint if the superbatch that ends at `step` is one of
    /// those that get one.
    pub fn superbatch_done(
        &self,
        optimiser: &Optimiser<ExecutionContext, AdamWOptimiser>,
        step: Step,
    ) {
        if !self.is_due(step) {
            return;
        }
        let folder = (self.folder)(step.superbatch());
        save::save_to_checkpoint(optimiser, self.format, &folder);
        // The log comes last: a checkpoint that has one is whole.
        save::write_losses(&format!("{folder}/log.txt"), &self.losses.lines);
        println!("saved {folder}");
    }

    fn is_due(&self, step: Step) -> bool {
        step.superbatch() == step.final_superbatch() || step.superbatch().is_multiple_of(self.every)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every step of superbatches `from` to `to`, `batches` batches each.
    fn steps(from: usize, to: usize, batches: usize) -> impl Iterator<Item = Step> {
        (from..=to).flat_map(move |superbatch| {
            (0..batches).map(move |batch| Step::new(superbatch, batch, to, batches))
        })
    }

    #[test]
    fn losses_are_means_over_stretches() {
        let mut losses = Losses::default();
        for step in steps(4, 5, 70) {
            losses.add(step, (100 * step.superbatch() + step.batch()) as f32);
        }
        // The mean of batches 1 to 32 is that of 1 and 32, and so on.
        assert_eq!(
            losses.lines,
            [
                (4, 0, 400.0),
                (4, 32, 416.5),
                (4, 64, 448.5),
                (4, 69, 467.0),
                (5, 0, 500.0),
                (5, 32, 516.5),
                (5, 64, 548.5),
                (5, 69, 567.0),
            ]
        );
        assert!(losses.open.is_empty());
    }

    #[test]
    fn superbatches_of_one_batch_have_a_line_each() {
        let mut losses = Losses::default();
        for step in steps(1, 3, 1) {
            losses.add(step, 0.5);
        }
        assert_eq!(losses.lines, [(1, 0, 0.5), (2, 0, 0.5), (3, 0, 0.5)]);
    }

    #[test]
    fn checkpoints_come_at_every_so_many_superbatches_and_at_the_end() {
        let folder = |superbatch: usize| format!("nets/test-{superbatch}");
        let checkpoints = Checkpoints::new(&folder, 3, &[]);
        let due = |from, to| {
            steps(from, to, 1)
                .filter(|&step| checkpoints.is_due(step))
                .map(|step| folder(step.superbatch()))
                .collect::<Vec<_>>()
        };
        assert_eq!(due(1, 7), ["nets/test-3", "nets/test-6", "nets/test-7"]);
        // Going on from a checkpoint changes nothing about the rest.
        assert_eq!(due(5, 6), ["nets/test-6"]);
        assert_eq!(due(1, 2), ["nets/test-2"]);
    }
}
