// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Memory in large pages, for tables that are read at random.
//!
//! A processor keeps the addresses of only so many memory pages at hand, so
//! with pages of 4 KiB nearly every read of a large table waits for its
//! page's address as well as for its data. Linux can back memory with pages
//! of 2 MiB instead (its documentation, "Transparent Hugepage Support"), by
//! default only where a program asks for them, which [`Pages`] does. Windows
//! gives large pages only to accounts with a special right, and macOS on
//! Apple silicon has none to ask for; there the memory is as any other.

use std::ops::{Deref, DerefMut};
use std::sync::Mutex;
use std::thread;

/// The size of a large page on x86-64, and on arm64 with pages of 4 KiB.
const LARGE_PAGE: usize = 2 << 20;

/// A slice whose memory the system is asked to back with large pages, if it
/// is large enough to fill one.
pub struct Pages<T> {
    /// The slice's items, after `start` unused ones that bring them to a
    /// large page's boundary.
    memory: Vec<T>,
    start: usize,
}

impl<T: Send> Pages<T> {
    /// `count` items made by `item`.
    pub fn new(count: usize, item: impl Fn() -> T + Sync) -> Pages<T> {
        Pages::try_new(count, item).expect("there is memory")
    }

    /// The same, or `None` if the system has no memory for so many.
    #[allow(unsafe_code)]
    pub fn try_new(count: usize, item: impl Fn() -> T + Sync) -> Option<Pages<T>> {
        let large = cfg!(target_os = "linux") && count * size_of::<T>() >= LARGE_PAGE;
        // Room to start at a boundary, and to fill the last page.
        let slack = if large {
            2 * LARGE_PAGE.div_ceil(size_of::<T>())
        } else {
            0
        };
        let mut memory: Vec<T> = Vec::new();
        memory.try_reserve_exact(count + slack).ok()?;
        let mut start = 0;
        if large {
            let address = memory.as_ptr().addr();
            start = (address.next_multiple_of(LARGE_PAGE) - address).div_ceil(size_of::<T>());
            ask_for_large_pages(memory.spare_capacity_mut());
        }
        let end = start + count;
        in_parts(&mut memory.spare_capacity_mut()[..end], |slots| {
            for slot in slots {
                slot.write(item());
            }
        });
        // SAFETY: the vector was empty, it has room for `end` items, and all
        // of them have just been written.
        unsafe { memory.set_len(end) };
        Some(Pages { memory, start })
    }
}

/// Does `work` on all `items`, and where they fill many megabytes, on several
/// parts of them at once: one thread takes many seconds to write to a large
/// table. On a machine with several memories (see [`crate::numa`]) this also
/// spreads new items over them, as each page goes to the memory next to the
/// thread that writes to it first.
pub fn in_parts<T: Send>(items: &mut [T], work: impl Fn(&mut [T]) + Sync) {
    /// What a thread should have to do, in bytes.
    const PART: usize = 64 << 20;

    let parts = size_of_val(items) / PART;
    let threads = if parts > 1 {
        thread::available_parallelism().map_or(1, |most| parts.min(most.get()))
    } else {
        1
    };
    if threads == 1 {
        return work(items);
    }
    // The threads fetch part after part, the calling one too. So if the system
    // lets no more of them start, as where a container limits their number,
    // those that run do all the work.
    let parts = Mutex::new(items.chunks_mut(items.len().div_ceil(threads)));
    let next = || parts.lock().expect("no thread fails here").next();
    let work_on = || {
        while let Some(part) = next() {
            work(part);
        }
    };
    thread::scope(|scope| {
        for _ in 1..threads {
            if thread::Builder::new().spawn_scoped(scope, work_on).is_err() {
                break;
            }
        }
        work_on();
    });
}

impl<T: Copy + Send + Sync> Pages<T> {
    /// A copy of `items`.
    pub fn copy_of(items: &[T]) -> Pages<T> {
        let mut pages = match items.first() {
            Some(&first) => Pages::new(items.len(), || first),
            None => Pages {
                memory: Vec::new(),
                start: 0,
            },
        };
        pages.copy_from_slice(items);
        pages
    }
}

impl<T> Deref for Pages<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.memory[self.start..]
    }
}

impl<T> DerefMut for Pages<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.memory[self.start..]
    }
}

/// Rows of weights: a copy of its own in large pages, or rows that lie in the
/// program itself.
///
/// The system loads what lies in a program once for all processes that run
/// it, so engines that play at the same time share such rows, in the
/// processor's caches too. But they lie in pages of the usual size.
pub enum Rows<T: 'static> {
    Own(Pages<T>),
    InProgram(&'static [T]),
}

impl<T> Deref for Rows<T> {
    type Target = [T];

    #[inline(always)]
    fn deref(&self) -> &[T] {
        match self {
            Rows::Own(pages) => pages,
            Rows::InProgram(rows) => rows,
        }
    }
}

/// Asks Linux to back `memory`, not written yet, with large pages. If it
/// refuses, or has none to spare, the memory works as before.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn ask_for_large_pages<T>(memory: &mut [std::mem::MaybeUninit<T>]) {
    use std::ffi::{c_int, c_void};

    /// The same number on every architecture this engine supports
    /// (`asm-generic/mman-common.h`).
    const MADV_HUGEPAGE: c_int = 14;
    /// `madvise` takes only whole pages, which are at most this large.
    const PAGE: usize = 64 << 10;

    // SAFETY: this is the C library's `madvise`, with its documented types.
    unsafe extern "C" {
        fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
    }

    let bytes = size_of_val(memory);
    let address = memory.as_mut_ptr().cast::<c_void>();
    let skipped = address.addr().next_multiple_of(PAGE) - address.addr();
    let length = bytes.saturating_sub(skipped) / PAGE * PAGE;
    if length > 0 {
        // SAFETY: the range lies within `memory`, which is borrowed mutably.
        // The advice changes only which pages back it, not its contents nor
        // whether it may be used, and a failure changes nothing.
        unsafe { madvise(address.wrapping_byte_add(skipped), length, MADV_HUGEPAGE) };
    }
}

#[cfg(not(target_os = "linux"))]
fn ask_for_large_pages<T>(_memory: &mut [std::mem::MaybeUninit<T>]) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_its_items_whatever_their_size() {
        // Below, at and above a large page, for items of 16 bytes.
        for count in [0, 1, 1000, LARGE_PAGE / 16, 3 * LARGE_PAGE / 16 + 5] {
            let mut pages = Pages::new(count, || 7u128);
            assert_eq!(pages.len(), count);
            assert!(pages.iter().all(|&item| item == 7));
            for (item, i) in pages.iter_mut().zip(0..) {
                *item = i;
            }
            let copy = Pages::copy_of(&pages);
            assert_eq!(copy.len(), count);
            assert!(copy.iter().zip(0u128..).all(|(&item, i)| item == i));
        }
    }

    #[test]
    fn says_if_there_is_no_memory() {
        // More bytes than any machine has.
        assert!(Pages::try_new(usize::MAX / 8, || 0u32).is_none());
    }

    #[test]
    fn works_on_every_item_once_however_many_there_are() {
        // Some of these take more than one thread, if there are any.
        for count in [0, 5, (64 << 20) / 8, (200 << 20) / 8 + 3] {
            let mut pages = Pages::new(count, || 1u64);
            in_parts(&mut pages, |part| {
                part.iter_mut().for_each(|item| *item += 1)
            });
            assert_eq!(pages.len(), count);
            assert!(pages.iter().all(|&item| item == 2));
        }
    }

    #[test]
    fn a_large_slice_starts_at_a_large_pages_boundary_on_linux() {
        let pages = Pages::new(LARGE_PAGE, || 0u32);
        if cfg!(target_os = "linux") {
            assert_eq!(pages.as_ptr().addr() % LARGE_PAGE, 0);
            assert!(pages.memory.capacity() - pages.memory.len() >= LARGE_PAGE / 4);
        }
    }
}
