// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The threads that search together (Lazy SMP).
//!
//! The helpers of the main search last from one search to the next and wait
//! in between: with a hundred threads, starting and ending them took tens of
//! milliseconds of every move's time. Everything that the threads of one
//! search share is in its [`Task`].

use std::io;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, Receiver, SendError, Sender};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::Instant;

use ferrook_core::Position;

use crate::numa::Places;
use crate::search::{Company, Histories, Search};
use crate::time::Limits;
use crate::tt::TranspositionTable;

/// One search, and what its threads share.
pub struct Task {
    pub position: Position,
    /// The keys of the game's positions before that one, oldest first.
    history: Vec<u64>,
    pub limits: Limits,
    start: Instant,
    pub stop: Arc<AtomicBool>,
    table: TranspositionTable,
    /// For each of the [`Places`].
    learnt: Vec<Learnt>,
    places: Places,
    pub company: Company,
}

/// The histories that the threads at one place learn into. The first thread
/// that asks for them readies them, so that they lie in the memory next to
/// it: old ones get older, and missing ones are made.
struct Learnt {
    old: Mutex<Option<Histories>>,
    ready: OnceLock<Histories>,
}

impl Learnt {
    fn get(&self) -> &Histories {
        self.ready.get_or_init(|| {
            let mut old = self.old.lock().unwrap_or_else(PoisonError::into_inner);
            match old.take() {
                Some(mut histories) => {
                    histories.age();
                    histories
                }
                None => Histories::new(),
            }
        })
    }
}

impl Task {
    /// A search of `position`, which the game reached through the positions
    /// `history`, within `limits`, on a clock that has run since `start`, by
    /// `threads` threads at `places`, into `table` and `histories`.
    // Two arguments more than Clippy's default limit, all of them needed.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        position: Position,
        history: Vec<u64>,
        limits: Limits,
        start: Instant,
        stop: Arc<AtomicBool>,
        table: TranspositionTable,
        histories: Vec<Histories>,
        threads: usize,
        places: Places,
    ) -> Task {
        let mut histories = histories.into_iter();
        let learnt = |_| Learnt {
            old: Mutex::new(histories.next()),
            ready: OnceLock::new(),
        };
        Task {
            position,
            history,
            limits,
            start,
            stop,
            table,
            learnt: (0..places.count()).map(learnt).collect(),
            places,
            company: Company::new(threads),
        }
    }

    /// The search of the calling thread, whose number is `number`: 0 for the
    /// main one, which alone prints. The thread goes to its place first, so
    /// that the search's memory is there too.
    pub fn search(&self, number: usize) -> Search<'_> {
        let place = self.places.of(number);
        self.places.stay_at(place);
        Search::new(
            &self.table,
            self.learnt[place].get(),
            &self.stop,
            &self.limits,
            &self.position,
            &self.history,
            self.start,
            number == 0,
        )
    }

    /// The table and the histories, for the next search.
    pub fn end(self) -> (TranspositionTable, Vec<Histories>) {
        let ready = self.learnt.into_iter().map(|learnt| learnt.ready);
        (self.table, ready.filter_map(OnceLock::into_inner).collect())
    }
}

/// The threads that help the main one, numbered from 1 on.
#[derive(Default)]
pub struct Helpers {
    orders: Vec<Sender<Order>>,
}

/// A search to help with, and where to report when the thread is done with
/// it.
type Order = (Sender<()>, Arc<Task>);

impl Helpers {
    /// Makes them `count`, or as many as the system lets this process start.
    /// New ones may run where the calling thread may; those that are too many
    /// end by themselves.
    pub fn set_count(&mut self, count: usize) -> io::Result<()> {
        self.orders.truncate(count);
        while self.orders.len() < count {
            self.orders.push(helper(self.orders.len() + 1)?);
        }
        Ok(())
    }

    pub fn count(&self) -> usize {
        self.orders.len()
    }

    /// Lets all of them help with `task`. Each reports once it has let go of
    /// the task; who has fallen silent without a report has failed.
    pub fn start(&mut self, task: &Arc<Task>) -> Receiver<()> {
        let (done, reports) = mpsc::channel();
        for (orders, number) in self.orders.iter_mut().zip(1..) {
            let order = (done.clone(), Arc::clone(task));
            // One that failed in an earlier search has ended.
            if let Err(SendError(order)) = orders.send(order)
                && let Ok(new) = helper(number)
            {
                let _ = new.send(order);
                *orders = new;
            }
        }
        reports
    }
}

/// Starts the helper `number`, which waits for searches until the sender that
/// is returned has gone.
fn helper(number: usize) -> io::Result<Sender<Order>> {
    let (sender, orders) = mpsc::channel::<Order>();
    thread::Builder::new().spawn(move || {
        for (done, task) in orders {
            let mut search = task.search(number).helper(number, &task.company);
            search.run(&task.position);
            drop(search);
            drop(task);
            let _ = done.send(());
        }
    })?;
    Ok(sender)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    /// A search of the starting position to `depth` by `threads` threads.
    fn task(depth: u32, threads: usize) -> Arc<Task> {
        let limits = Limits {
            depth: Some(depth),
            ..Limits::default()
        };
        Arc::new(Task::new(
            Position::startpos(),
            Vec::new(),
            limits,
            Instant::now(),
            Arc::new(AtomicBool::new(false)),
            TranspositionTable::new(1),
            Vec::new(),
            threads,
            Places::default(),
        ))
    }

    #[test]
    fn helpers_wait_for_one_search_after_the_other() {
        let mut helpers = Helpers::default();
        for count in [3, 1, 0, 2] {
            helpers.set_count(count).unwrap();
            assert_eq!(helpers.count(), count);
            for _ in 0..3 {
                let task = task(6, 1 + count);
                let reports = helpers.start(&task);
                task.search(0)
                    .with_helpers(&task.company)
                    .run(&task.position);
                task.stop.store(true, Ordering::Relaxed);
                assert_eq!(reports.iter().count(), count);
                // The table and the histories come back, and hold something.
                let (table, histories) = Arc::into_inner(task).unwrap().end();
                assert!(table.probe(Position::startpos().key(), 0).is_some());
                assert_eq!(histories.len(), 1);
                assert!(!histories[0].are_new());
            }
        }
    }

    #[test]
    fn a_helper_that_failed_is_replaced() {
        let mut helpers = Helpers::default();
        helpers.set_count(2).unwrap();
        // The first one's thread is gone.
        helpers.orders[0] = mpsc::channel().0;
        for _ in 0..2 {
            let task = task(4, 3);
            let reports = helpers.start(&task);
            task.stop.store(true, Ordering::Relaxed);
            assert_eq!(reports.iter().count(), 2);
            assert!(Arc::into_inner(task).is_some());
        }
    }
}
