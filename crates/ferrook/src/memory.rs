// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Memory in large pages, for tables that are read at random.
//!
//! A processor keeps the addresses of only so many memory pages at hand, so
//! with pages of 4 KiB most reads of a large table need their page's address
//! looked up first. Linux can back memory with pages of 2 MiB instead (its
//! documentation, "Transparent Hugepage Support"), by default only where a
//! program asks for them, which [`Pages`] does. Windows gives large pages
//! only to accounts that have the right "Lock pages in memory" (its
//! documentation, "Large-Page Support"), as Cfish, Texel and Stockfish have
//! long asked it to; without that right, and on macOS, which has none to ask
//! for on Apple silicon, the memory is as any other.

use std::mem::{ManuallyDrop, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Mutex;
use std::thread;

/// The size of a large page on x86-64, and on arm64 with pages of 4 KiB.
const LARGE_PAGE: usize = 2 << 20;

/// A slice whose memory the system is asked to back with large pages, if it
/// is large enough to fill one.
pub struct Pages<T> {
    items: NonNull<T>,
    count: usize,
    origin: Origin,
}

/// Where a slice's memory comes from, and so how it goes back.
#[derive(Clone, Copy)]
enum Origin {
    /// The program's allocator, as a vector's with room for `room` items. The
    /// slice begins after `unused` of them, at a large page's boundary.
    Allocator { unused: usize, room: usize },
    /// Windows, in large pages.
    #[cfg(windows)]
    Windows,
}

// SAFETY: a slice of this kind alone holds its items, as a vector does.
#[allow(unsafe_code)]
unsafe impl<T: Send> Send for Pages<T> {}
// SAFETY: as above.
#[allow(unsafe_code)]
unsafe impl<T: Sync> Sync for Pages<T> {}

impl<T: Send> Pages<T> {
    /// `count` items made by `item`.
    pub fn new(count: usize, item: impl Fn() -> T + Sync) -> Pages<T> {
        Pages::try_new(count, item).expect("there is memory")
    }

    /// The same, or `None` if the system has no memory for so many.
    #[allow(unsafe_code)]
    pub fn try_new(count: usize, item: impl Fn() -> T + Sync) -> Option<Pages<T>> {
        let large = count.checked_mul(size_of::<T>())? >= LARGE_PAGE;
        #[cfg(windows)]
        if large && let Some(memory) = windows::large_pages(count * size_of::<T>()) {
            // SAFETY: the memory is new, has room for the items, and starts at
            // a page's boundary, which suits any of them.
            return Some(unsafe { Pages::filled(memory.cast(), count, Origin::Windows, item) });
        }
        let large = large && cfg!(target_os = "linux");
        // Room to start at a boundary, and to fill the last page.
        let slack = if large {
            2 * LARGE_PAGE.div_ceil(size_of::<T>())
        } else {
            0
        };
        let mut memory: Vec<T> = Vec::new();
        memory.try_reserve_exact(count + slack).ok()?;
        let mut unused = 0;
        if large {
            let address = memory.as_ptr().addr();
            unused = (address.next_multiple_of(LARGE_PAGE) - address).div_ceil(size_of::<T>());
            ask_for_large_pages(memory.spare_capacity_mut());
        }
        // From here on the slice gives the vector's memory back.
        let mut memory = ManuallyDrop::new(memory);
        let room = memory.capacity();
        let origin = Origin::Allocator { unused, room };
        let first = NonNull::new(memory.as_mut_ptr()).expect("a vector's pointer is never null");
        // SAFETY: the vector has room for `unused + count` items.
        Some(unsafe { Pages::filled(first.add(unused), count, origin, item) })
    }

    /// The `count` items from `items` on, each made by `item`.
    ///
    /// # Safety
    ///
    /// There is memory for them that nobody else uses, and that goes back as
    /// `origin` says.
    #[allow(unsafe_code)]
    unsafe fn filled(
        items: NonNull<T>,
        count: usize,
        origin: Origin,
        item: impl Fn() -> T + Sync,
    ) -> Pages<T> {
        // SAFETY: the caller's word, and nothing need be written yet where an
        // item may be missing.
        let slots =
            unsafe { slice::from_raw_parts_mut(items.as_ptr().cast::<MaybeUninit<T>>(), count) };
        in_parts(slots, |slots| {
            for slot in slots {
                slot.write(item());
            }
        });
        Pages {
            items,
            count,
            origin,
        }
    }
}

impl<T> Pages<T> {
    /// What is known of the pages that the memory lies in.
    pub fn backing(&self) -> Backing {
        match self.origin {
            #[cfg(windows)]
            Origin::Windows => Backing::Large,
            #[cfg(windows)]
            _ if size_of_val(&**self) >= LARGE_PAGE && windows::may_have_large_pages() => {
                Backing::Refused
            }
            Origin::Allocator { .. } => Backing::Unknown,
        }
    }
}

/// See [`Pages::backing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Large ones: Windows gave them.
    #[cfg_attr(not(windows), allow(dead_code))]
    Large,
    /// Small ones, though the account has the right to large ones: Windows had
    /// none to spare, as when its memory is broken up.
    #[cfg_attr(not(windows), allow(dead_code))]
    Refused,
    /// Linux does not tell, and elsewhere they are small.
    Unknown,
}

impl<T> Drop for Pages<T> {
    #[allow(unsafe_code)]
    fn drop(&mut self) {
        // SAFETY: the items are whole and nobody uses them any more, and the
        // memory goes back once, to where it came from.
        unsafe {
            ptr::drop_in_place(&raw mut **self);
            match self.origin {
                Origin::Allocator { unused, room } => {
                    drop(Vec::from_raw_parts(
                        self.items.sub(unused).as_ptr(),
                        0,
                        room,
                    ));
                }
                #[cfg(windows)]
                Origin::Windows => windows::give_back(self.items.cast()),
            }
        }
    }
}

/// Does `work` on all `items`, and where they fill many megabytes, on several
/// parts of them at once: one thread takes many seconds to write to a large
/// table. On a machine with several memories (see [`crate::numa`]) this also
/// spreads new items over them, as each page goes to the memory next to the
/// thread that writes to it first. (Not so Windows's large pages, which are
/// all given when a program asks for them.)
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

impl<T> Deref for Pages<T> {
    type Target = [T];

    #[inline(always)]
    #[allow(unsafe_code)]
    fn deref(&self) -> &[T] {
        // SAFETY: `filled` has written all of the items, which nobody else
        // changes while the slice is borrowed.
        unsafe { slice::from_raw_parts(self.items.as_ptr(), self.count) }
    }
}

impl<T> DerefMut for Pages<T> {
    #[inline(always)]
    #[allow(unsafe_code)]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, and the slice is borrowed mutably.
        unsafe { slice::from_raw_parts_mut(self.items.as_ptr(), self.count) }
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
fn ask_for_large_pages<T>(memory: &mut [MaybeUninit<T>]) {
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
fn ask_for_large_pages<T>(_memory: &mut [MaybeUninit<T>]) {}

/// Windows's large pages (its documentation, "Large-Page Support"). A program
/// must ask for them when it asks for the memory, and may have them only if
/// the account that runs it has the right "Lock pages in memory", as Windows
/// never moves them out of the machine's memory. The program must switch this
/// right on first.
#[cfg(windows)]
#[allow(unsafe_code)]
mod windows {
    use std::ffi::c_void;
    use std::io;
    use std::num::NonZero;
    use std::ptr::{self, NonNull};
    use std::sync::LazyLock;

    /// `TOKEN_PRIVILEGES` for one right: the number of rights, the right's
    /// number (a `LUID`), and what to do with it.
    #[repr(C)]
    struct Rights {
        count: u32,
        right: [u32; 2],
        attributes: u32,
    }

    // SAFETY: these are functions of Windows, with their documented types.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CloseHandle(object: *mut c_void) -> i32;
        fn GetLargePageMinimum() -> usize;
        fn VirtualAlloc(
            address: *mut c_void,
            size: usize,
            kind: u32,
            protection: u32,
        ) -> *mut c_void;
        fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
    }

    // SAFETY: as above.
    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn OpenProcessToken(process: *mut c_void, access: u32, token: *mut *mut c_void) -> i32;
        fn LookupPrivilegeValueW(system: *const u16, name: *const u16, right: *mut [u32; 2])
        -> i32;
        fn AdjustTokenPrivileges(
            token: *mut c_void,
            disable_all: i32,
            new: *const Rights,
            size: u32,
            old: *mut Rights,
            old_size: *mut u32,
        ) -> i32;
    }

    /// The rights of this program, open to be changed until it is dropped.
    struct Token(*mut c_void);

    impl Token {
        fn open() -> Option<Token> {
            const TOKEN_ADJUST_PRIVILEGES: u32 = 0x20;

            let mut token = ptr::null_mut();
            // SAFETY: the process is the calling one, and the token is there
            // to be written to.
            let opened = unsafe {
                OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &mut token)
            };
            (opened != 0).then(|| Token(token))
        }

        /// Switches a right on, or returns `None` if the account lacks it.
        fn switch_on(&self, right: &str) -> Option<()> {
            const SE_PRIVILEGE_ENABLED: u32 = 2;

            let name: Vec<u16> = right.encode_utf16().chain([0]).collect();
            let mut rights = Rights {
                count: 1,
                right: [0; 2],
                attributes: SE_PRIVILEGE_ENABLED,
            };
            // SAFETY: the name ends with a zero, and the right's number is
            // there to be written to.
            let known =
                unsafe { LookupPrivilegeValueW(ptr::null(), name.as_ptr(), &mut rights.right) };
            if known == 0 {
                return None;
            }
            // SAFETY: the token is open for this, and the rights are only
            // read.
            let done = unsafe {
                AdjustTokenPrivileges(self.0, 0, &rights, 0, ptr::null_mut(), ptr::null_mut())
            };
            // Windows reports success also where the account lacks the right,
            // and tells the difference by the last error.
            let error = io::Error::last_os_error().raw_os_error();
            (done != 0 && error == Some(0)).then_some(())
        }
    }

    impl Drop for Token {
        fn drop(&mut self) {
            // SAFETY: `open` has opened it, and it is closed once.
            unsafe { CloseHandle(self.0) };
        }
    }

    /// The size of a large page, or `None` if this program may have none.
    static PAGE: LazyLock<Option<NonZero<usize>>> = LazyLock::new(|| {
        Token::open()?.switch_on("SeLockMemoryPrivilege")?;
        // SAFETY: the function takes nothing.
        NonZero::new(unsafe { GetLargePageMinimum() })
    });

    /// Whether this program may ask for large pages.
    pub fn may_have_large_pages() -> bool {
        PAGE.is_some()
    }

    /// Room for `bytes` bytes in large pages, or `None` if this program may
    /// have none, or if Windows has none to spare.
    pub fn large_pages(bytes: usize) -> Option<NonNull<c_void>> {
        const MEM_LARGE_PAGES: u32 = 0x2000_0000;

        room(bytes, (*PAGE)?.get(), MEM_LARGE_PAGES)
    }

    /// The same in pages of `page` bytes and of this kind, 0 for Windows's
    /// usual ones.
    pub(super) fn room(bytes: usize, page: usize, kind: u32) -> Option<NonNull<c_void>> {
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const PAGE_READWRITE: u32 = 4;

        let size = bytes.checked_next_multiple_of(page)?;
        let kind = MEM_RESERVE | MEM_COMMIT | kind;
        // SAFETY: Windows chooses the place, so this changes no memory in use.
        NonNull::new(unsafe { VirtualAlloc(ptr::null_mut(), size, kind, PAGE_READWRITE) })
    }

    /// Gives the memory back that [`room`] gave.
    ///
    /// # Safety
    ///
    /// It has not been given back yet, and nobody uses it any more.
    pub unsafe fn give_back(memory: NonNull<c_void>) {
        const MEM_RELEASE: u32 = 0x8000;

        // SAFETY: the caller's word; the size 0 stands for all of it.
        unsafe { VirtualFree(memory.as_ptr(), 0, MEM_RELEASE) };
    }
}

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
            assert!(pages.iter().zip(0u128..).all(|(&item, i)| item == i));
        }
    }

    #[test]
    fn drops_its_items_once() {
        use std::sync::Arc;

        for count in [0, 5, 3 * LARGE_PAGE / 16 + 5] {
            let shared = Arc::new(());
            let pages = Pages::new(count, || (Arc::clone(&shared), 7u64));
            assert_eq!(Arc::strong_count(&shared), count + 1);
            drop(pages);
            assert_eq!(Arc::strong_count(&shared), 1);
        }
    }

    /// The accounts that run the tests may have no right to large pages, but
    /// all else is the same with others.
    #[cfg(windows)]
    #[allow(unsafe_code)]
    #[test]
    fn memory_from_windows_holds_its_items() {
        let count = 3 * LARGE_PAGE / 16 + 5;
        let memory = windows::room(16 * count, 4096, 0).unwrap();
        // SAFETY: the memory is new, and has room for the items.
        let mut pages = unsafe { Pages::filled(memory.cast(), count, Origin::Windows, || 7u128) };
        pages[count - 1] = 8;
        assert_eq!(pages.iter().sum::<u128>(), 7 * count as u128 + 1);
        assert_eq!(pages.backing(), Backing::Large);
        assert!(windows::room(usize::MAX / 2, 4096, 0).is_none());
    }

    /// The CI runs this as an account that has the right.
    #[cfg(windows)]
    #[test]
    #[ignore = "needs an account that may lock pages in memory"]
    fn an_account_that_may_lock_pages_gets_large_ones() {
        let mut pages = Pages::new(3 * LARGE_PAGE / 16 + 5, || 7u128);
        assert_eq!(pages.backing(), Backing::Large);
        pages[0] = 8;
        assert_eq!(pages.iter().sum::<u128>(), 7 * pages.len() as u128 + 1);
        // What does not fill one is as any other memory.
        assert_eq!(Pages::new(1000, || 7u128).backing(), Backing::Unknown);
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
            #[allow(irrefutable_let_patterns)] // Windows has large pages, too.
            if let Origin::Allocator { unused, room } = pages.origin {
                assert!(room - unused - pages.len() >= LARGE_PAGE / 4);
            }
        }
    }
}
