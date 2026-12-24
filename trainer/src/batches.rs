// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Prepares the training's batches on several threads, each thread a whole
//! batch at a time, and hands them over in order.
//!
//! bullet's own loader splits every batch among its threads and begins the
//! next one when the slowest has finished. That suits short lists of inputs
//! and equal threads; with threat inputs, which take ten times as long to
//! list, on cores of different speeds or shared with other work, most of
//! the threads' time went into waiting.

use std::sync::Arc;
use std::sync::mpsc::{SyncSender, sync_channel};
use std::thread;

use bullet_gpu::runtime::Gpu;
use bullet_trainer::{
    model::ModelInputsMapper,
    reader::DataReader,
    run::{DataLoader, DataLoadingError, HostPool, PreparedBatchHost, Step},
};
use bulletformat::ChessBoard;

/// The positions of `reader`, turned into batches by `mapper` on `threads`
/// threads.
pub struct Batches<R> {
    pub reader: R,
    pub mapper: ModelInputsMapper<ChessBoard>,
    pub threads: usize,
}

/// Hands full batches to the threads in turn.
struct Cutter {
    batch: Vec<ChessBoard>,
    size: usize,
    step: Step,
    threads: Vec<SyncSender<(Vec<ChessBoard>, Step)>>,
    next: usize,
}

impl Cutter {
    /// Takes the next positions of the data. True once no more are needed.
    fn take(&mut self, mut positions: &[ChessBoard]) -> bool {
        while !positions.is_empty() && !self.step.finished() {
            let room = self.size - self.batch.len();
            let (now, later) = positions.split_at(room.min(positions.len()));
            self.batch.extend_from_slice(now);
            positions = later;
            if self.batch.len() == self.size {
                let full = std::mem::replace(&mut self.batch, Vec::with_capacity(self.size));
                if self.threads[self.next].send((full, self.step)).is_err() {
                    return true;
                }
                self.next = (self.next + 1) % self.threads.len();
                self.step.step();
            }
        }
        self.step.finished()
    }
}

impl<R: DataReader<ChessBoard>> DataLoader for Batches<R> {
    fn map_batches<G: Gpu, F: FnMut(PreparedBatchHost<G>) -> bool>(
        self,
        pool: &Arc<HostPool<G>>,
        start: Step,
        batch_size: usize,
        mut take: F,
    ) -> Result<(), DataLoadingError> {
        let Batches {
            reader,
            mapper,
            threads,
        } = self;
        thread::scope(|scope| {
            // Thread n prepares the batches n, n + threads, n + 2 threads and
            // so on, and keeps at most one ready, so that taking them from
            // each in turn gives them in order.
            let (work, ready): (Vec<_>, Vec<_>) = (0..threads.max(1))
                .map(|_| {
                    let (work, batches) = sync_channel::<(Vec<ChessBoard>, Step)>(1);
                    let (done, ready) = sync_channel(1);
                    let mapper = &mapper;
                    scope.spawn(move || {
                        for (positions, step) in batches {
                            let batch = mapper
                                .map(pool, &positions, step, 1)
                                .map_err(|error| DataLoadingError::Message(format!("{error:?}")));
                            if done.send(batch).is_err() {
                                break;
                            }
                        }
                    });
                    (work, ready)
                })
                .unzip();
            let mut cutter = Cutter {
                batch: Vec::with_capacity(batch_size),
                size: batch_size,
                step: start,
                threads: work,
                next: 0,
            };
            let skipped = batch_size * start.total_batches();
            scope.spawn(move || reader.read_chunks(skipped, |positions| cutter.take(positions)));
            for ready in ready.iter().cycle() {
                match ready.recv() {
                    Ok(Ok(batch)) => {
                        if take(batch) {
                            break;
                        }
                    }
                    Ok(Err(error)) => return Err(error),
                    // The data has ended.
                    Err(_) => break,
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bullet_gpu::runtime::{Device, mock::MockGpu};
    use bullet_trainer::model::ModelInputs;
    use bulletformat::BulletFormat;

    /// Positions whose scores count up from the first, given in pieces of 70
    /// that no batch fits.
    #[derive(Clone)]
    struct Counting;

    impl DataReader<ChessBoard> for Counting {
        fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, skipped: usize, mut take: F) {
            for first in (skipped..).step_by(70) {
                let piece: Vec<ChessBoard> = (first..first + 70)
                    .map(|n| format!("4k3/8/8/8/8/8/8/4K3 w - - 0 1 | {n} | 0.5"))
                    .map(|line| line.parse().unwrap())
                    .collect();
                if take(&piece) {
                    break;
                }
            }
        }
    }

    /// The scores in each batch, and the batch's number as the mapper sees
    /// it, of a run of 4 superbatches of 5 batches of 32, from superbatch
    /// `first` on; the training stops after `wanted` batches.
    fn run(threads: usize, first: usize, wanted: usize) -> Vec<(Vec<f32>, f32)> {
        let inputs = ModelInputs::default()
            .add_dense("scores", (1, 1))
            .add_dense("batch", (1, 1));
        let mapper = ModelInputsMapper::build(
            &inputs,
            |position: &ChessBoard, step: Step, (score, batch): (&mut [f32], &mut [f32])| {
                score[0] = f32::from(position.score());
                batch[0] = step.total_batches() as f32;
            },
        );
        let batches = Batches {
            reader: Counting,
            mapper,
            threads,
        };
        let pool = HostPool::new(Device::<MockGpu>::new(0).unwrap());
        let mut seen = Vec::new();
        batches
            .map_batches(&pool, Step::new(first, 0, 4, 5), 32, |mut batch| {
                let mut values = |name: &str| {
                    let buffer = batch.inputs.get_mut(name).unwrap();
                    buffer.as_mut_slice::<f32>().unwrap().to_vec()
                };
                let (scores, number) = (values("scores"), values("batch"));
                assert!(number.iter().all(|&n| n == number[0]));
                seen.push((scores, number[0]));
                seen.len() == wanted
            })
            .unwrap();
        seen
    }

    #[test]
    fn batches_come_complete_and_in_order() {
        for threads in [1, 2, 3, 7, 40] {
            for (first, wanted) in [(1, usize::MAX), (1, 3), (3, usize::MAX)] {
                let seen = run(threads, first, wanted);
                let skipped = (first - 1) * 5;
                assert_eq!(seen.len(), wanted.min(20 - skipped), "{threads} threads");
                for (number, (scores, step)) in (skipped..).zip(&seen) {
                    assert_eq!(*step, number as f32, "{threads} threads");
                    let expected: Vec<f32> =
                        (32 * number..32 * (number + 1)).map(|n| n as f32).collect();
                    assert_eq!(scores, &expected, "{threads} threads, batch {number}");
                }
            }
        }
    }
}
