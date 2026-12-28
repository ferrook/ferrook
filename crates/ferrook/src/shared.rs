// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The built-in networks, once in memory for all engines of a user.
//!
//! What lies in a program the system loads once for all processes that run
//! it, and on Windows and macOS the engine uses the networks there. On Linux
//! this would cost it the large pages (see [`crate::memory`]), and a copy in
//! each process's own memory costs space, and time once many engines run at
//! once: their copies push each other out of the processor's caches.
//!
//! So on Linux the first engine puts a network into large pages of shared
//! memory (`MADV_COLLAPSE`, since Linux 6.1), and those that start while it is
//! there use it, too. That memory is a file without a name in any folder,
//! which lasts as long as some process has it open (`memfd_create`): nothing
//! is left behind, however the engines end. The others find it among the open
//! files of this user's processes (`/proc/<process>/fd`), sealed against any
//! change. Where a machine's memory is divided into nodes, an engine uses the
//! copy of the node that it starts on.
//!
//! That engines can share a network was probably Monty's idea. Viridithas,
//! Stockfish, Coda and others do so, and GaiaChess and Incipit by nearly the
//! same means, as the clean-room reader of M7 found.

/// `bytes` of the program where all engines of this user share them, for as
/// long as this process runs; or `None` where the system cannot do so without
/// a loss, and an engine is better off with a copy of its own. `key` tells
/// these bytes from all others.
pub fn copy(bytes: &'static [u8], key: u64) -> Option<&'static [u8]> {
    system::copy(bytes, key)
}

#[cfg(not(target_os = "linux"))]
mod system {
    pub fn copy(bytes: &'static [u8], _key: u64) -> Option<&'static [u8]> {
        Some(bytes)
    }
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod system {
    use std::ffi::{CString, c_char, c_int, c_uint, c_void};
    use std::fs::{self, File, OpenOptions};
    use std::io;
    use std::mem::ManuallyDrop;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::linux::fs::MetadataExt;
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::os::unix::net::{SocketAddr, UnixListener};
    use std::path::Path;
    use std::time::{Duration, Instant};
    use std::{ptr, slice, thread};

    use crate::memory::LARGE_PAGE;
    use crate::numa;

    /// How long an engine waits for others to make the copy, which takes some
    /// tenths of a second.
    const PATIENCE: Duration = Duration::from_secs(3);
    /// How long it waits before it asks again whether they have finished.
    const PAUSE: Duration = Duration::from_millis(10);

    // The system's numbers, the same on x86-64 and arm64 (`linux/memfd.h`,
    // `linux/fcntl.h`, `asm-generic/fcntl.h`, `asm-generic/resource.h`,
    // `asm-generic/mman-common.h`).
    const MFD_CLOEXEC: c_uint = 1;
    const MFD_ALLOW_SEALING: c_uint = 2;
    /// Not to be run as a program, which can be said since Linux 6.3.
    const MFD_NOEXEC_SEAL: c_uint = 8;
    const F_ADD_SEALS: c_int = 1033;
    const F_GET_SEALS: c_int = 1034;
    /// Neither the seals nor the length nor the contents can be changed.
    const SEALS: c_int = 1 | 2 | 4 | 8;
    const O_NONBLOCK: c_int = 0o4000;
    const RLIMIT_FSIZE: c_int = 1;
    const PROT_NONE: c_int = 0;
    const PROT_READ: c_int = 1;
    const MAP_SHARED: c_int = 1;
    const MAP_PRIVATE: c_int = 2;
    const MAP_FIXED: c_int = 0x10;
    const MAP_ANONYMOUS: c_int = 0x20;
    const MADV_COLLAPSE: c_int = 25;

    // SAFETY: these are functions of the C library, with their documented
    // types.
    unsafe extern "C" {
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn fcntl(file: c_int, command: c_int, ...) -> c_int;
        fn getrlimit(what: c_int, limits: *mut [u64; 2]) -> c_int;
        fn mmap(
            address: *mut c_void,
            length: usize,
            protection: c_int,
            flags: c_int,
            file: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(address: *mut c_void, length: usize) -> c_int;
        fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
    }

    /// See [`super::copy`].
    pub fn copy(bytes: &[u8], key: u64) -> Option<&'static [u8]> {
        let user = fs::metadata("/proc/self").ok()?.st_uid();
        named(bytes, user, || {
            format!("ferrook-{user}-{key:016x}-{}", numa::node())
        })
    }

    /// The copy that has the name `name` gives. That one may change, as this
    /// thread may move to another memory node.
    fn named(bytes: &[u8], user: u32, name: impl Fn() -> String) -> Option<&'static [u8]> {
        // SAFETY: this only asks whether the system knows of the advice.
        if cfg!(miri) || unsafe { madvise(ptr::null_mut(), 0, MADV_COLLAPSE) } != 0 {
            return None;
        }
        let size = bytes.len().next_multiple_of(LARGE_PAGE);
        let start = Instant::now();
        // More than one round takes an engine that ends while others wait for
        // its copy, or a thread that moves while it makes one.
        for _ in 0..8 {
            let now = name();
            if let Some(copy) = find(&now, size, user) {
                return Some(&copy[..bytes.len()]);
            }
            // Only one engine at a time makes the copy: the one that has this
            // address. The system takes it back when the process ends.
            let address = SocketAddr::from_abstract_name(&now).ok()?;
            match UnixListener::bind_addr(&address) {
                Ok(_turn) => {
                    // Another one may have had its turn since the look above.
                    let copy = find(&now, size, user)
                        .or_else(|| make(bytes, size, &now, || name() == now));
                    if copy.is_some() || name() == now {
                        return copy.map(|copy| &copy[..bytes.len()]);
                    }
                }
                // To look for the copy already now would take time from the
                // engine that makes it, where they have to share a processor.
                Err(error) if error.kind() == io::ErrorKind::AddrInUse => {
                    while UnixListener::bind_addr(&address).is_err() {
                        if start.elapsed() > PATIENCE {
                            return None;
                        }
                        thread::sleep(PAUSE);
                    }
                }
                Err(_) => return None,
            }
        }
        None
    }

    /// The copy that a process of this user has made already.
    fn find(name: &str, size: usize, user: u32) -> Option<&'static [u8]> {
        let link = format!("/memfd:{name} (deleted)");
        let is_copy = |file: &fs::DirEntry| {
            fs::read_link(file.path()).is_ok_and(|to| to.as_path() == Path::new(&link))
        };
        // It is sealed last, so what is sealed is whole.
        let is_whole = |file: &File| {
            // SAFETY: the file is open, and the command takes no argument.
            let seals = unsafe { fcntl(file.as_raw_fd(), F_GET_SEALS) };
            let about = file.metadata();
            seals != -1
                && seals & SEALS == SEALS
                && about.is_ok_and(|about| about.len() == size as u64 && about.st_uid() == user)
        };
        // Its process may have closed the file since and opened another one,
        // which must not keep this one waiting.
        let mut open = OpenOptions::new();
        open.read(true).custom_flags(O_NONBLOCK);
        let processes = fs::read_dir("/proc").ok()?.flatten();
        processes
            .filter(|process| process.file_name().as_encoded_bytes()[0].is_ascii_digit())
            // The system shows the files of other users' processes to nobody
            // but its administrator.
            .filter_map(|process| fs::read_dir(process.path().join("fd")).ok())
            .flat_map(|files| files.flatten().filter(is_copy))
            .filter_map(|file| open.open(file.path()).ok())
            .filter(is_whole)
            .find_map(|file| Mapped::new(file, size))
            // SAFETY: the file's seals keep its contents as they are.
            .map(|file| unsafe { file.keep() })
    }

    /// Makes the copy, unless the system refuses something, or `stays` says
    /// that this thread is no longer on the memory node it began on, where the
    /// others look for this copy.
    fn make(
        bytes: &[u8],
        size: usize,
        name: &str,
        stays: impl Fn() -> bool,
    ) -> Option<&'static [u8]> {
        // The system ends a process that makes a file longer than it may.
        let mut limits = [0; 2];
        // SAFETY: the system writes two numbers of at most 64 bits.
        let known = unsafe { getrlimit(RLIMIT_FSIZE, &mut limits) } == 0;
        if !known || limits[0] < size as u64 {
            return None;
        }
        let name = CString::new(name).ok()?;
        let number = [MFD_NOEXEC_SEAL, 0]
            .into_iter()
            // SAFETY: the name ends with a zero byte, and is read only now.
            .map(|more| unsafe {
                memfd_create(name.as_ptr(), MFD_CLOEXEC | MFD_ALLOW_SEALING | more)
            })
            .find(|&number| number >= 0)?;
        // SAFETY: the system has just opened this file, for nobody else.
        let file = unsafe { File::from_raw_fd(number) };
        file.set_len(size as u64).ok()?;
        // The system makes a large page only where the file has something, and
        // this is quicker than to let it gather small ones that are full.
        for start in (0..size).step_by(LARGE_PAGE) {
            file.write_all_at(&bytes[start..=start], start as u64)
                .ok()?;
        }
        // The memory lies where this thread was a moment ago.
        if !stays() {
            return None;
        }
        // Mapped as opened once more, for reading only: older systems let no
        // other file that is sealed be mapped for several processes.
        let reader = File::open(format!("/proc/self/fd/{number}")).ok()?;
        let copy = Mapped::new(reader, size)?;
        file.write_all_at(bytes, 0).ok()?;
        // SAFETY: the file is open, and the command takes one whole number.
        // Should it fail, the copy serves this process alone.
        unsafe { fcntl(number, F_ADD_SEALS, SEALS) };
        // SAFETY: nobody writes to the file any more.
        Some(unsafe { copy.keep() })
    }

    /// A file that can be read where it is mapped, in large pages.
    struct Mapped {
        _file: File,
        room: *mut c_void,
        start: *mut c_void,
        size: usize,
    }

    impl Mapped {
        /// Maps the first `size` bytes of `file`, unless the system does not
        /// allow large pages for them, and the caller is better off without
        /// all this. (It may also lack some, which does no harm.)
        fn new(file: File, size: usize) -> Option<Mapped> {
            let given = |address: *mut c_void| (address.addr() != usize::MAX).then_some(address);
            let (nothing, number) = (ptr::null_mut(), file.as_raw_fd());
            // Large pages start at their boundaries.
            let room = size + LARGE_PAGE;
            // SAFETY: the system chooses addresses that nobody uses, and
            // nothing can be read or written there yet.
            let room = given(unsafe {
                mmap(nothing, room, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
            })?;
            let start = room.map_addr(|address| address.next_multiple_of(LARGE_PAGE));
            let mapped = Mapped {
                _file: file,
                room,
                start,
                size,
            };
            // SAFETY: the file takes the place of a part of this room, which
            // nobody else knows of.
            given(unsafe { mmap(start, size, PROT_READ, MAP_SHARED | MAP_FIXED, number, 0) })?;
            // SAFETY: the range has just been mapped, and the advice does not
            // change what lies there.
            let done = unsafe { madvise(start, size, MADV_COLLAPSE) } == 0;
            let refused = || io::Error::last_os_error().kind() == io::ErrorKind::InvalidInput;
            (done || !refused()).then_some(mapped)
        }

        /// The bytes, to be read for as long as this process runs. The file
        /// stays open as long, so that others find it.
        ///
        /// # Safety
        ///
        /// The file has `size` bytes, and they do not change any more.
        unsafe fn keep(self) -> &'static [u8] {
            let kept = ManuallyDrop::new(self);
            // SAFETY: the bytes stay mapped, and the caller vouches for them.
            unsafe { slice::from_raw_parts(kept.start.cast_const().cast(), kept.size) }
        }
    }

    impl Drop for Mapped {
        fn drop(&mut self) {
            // SAFETY: this range was mapped for this value alone, which nobody
            // has read from.
            unsafe { munmap(self.room, self.size + LARGE_PAGE) };
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::cell::Cell;

        #[test]
        fn one_copy_serves_whoever_asks_for_it() {
            let bytes: Vec<u8> = (0..LARGE_PAGE + 12_345).map(|i| (i % 251) as u8).collect();
            let others = vec![0; bytes.len()];
            let user = fs::metadata("/proc/self").unwrap().st_uid();
            let name = |what: &str| format!("ferrook-test-{}-{what}", std::process::id());
            let Some(first) = named(&bytes, user, || name("one")) else {
                // Linux before 6.1, or a container that forbids it.
                return;
            };
            assert_eq!(first, bytes);
            assert_eq!(first.as_ptr().addr() % LARGE_PAGE, 0);
            let second = named(&others, user, || name("one"));
            assert_eq!(second, Some(&bytes[..]), "the copy can be found");
            // Several that ask at once get one, too.
            thread::scope(|scope| {
                for i in 0..8 {
                    let bytes = if i == 0 { &others } else { &bytes };
                    scope.spawn(|| assert!(named(bytes, user, || name("two")).is_some()));
                }
            });
            let two = [&bytes, &others].map(|bytes| named(bytes, user, || name("two")));
            assert_eq!(two[0], two[1], "one of them has made it for all");
            // And another name has nothing to do with it.
            let three = named(&[1, 2, 3], user, || name("three"));
            assert_eq!(three, Some(&[1, 2, 3][..]));
        }

        #[test]
        fn a_thread_that_moves_makes_the_copy_where_it_comes_to_rest() {
            let bytes = [7; 100];
            let user = fs::metadata("/proc/self").unwrap().st_uid();
            let name = |node: usize| format!("ferrook-test-{}-on-{node}", std::process::id());
            let asked = Cell::new(0);
            let moving = || {
                asked.set(asked.get() + 1);
                name(asked.get().min(3))
            };
            let Some(copy) = named(&bytes, user, moving) else {
                return;
            };
            assert_eq!(copy, bytes);
            let copies = [1, 2, 3].map(|node| find(&name(node), LARGE_PAGE, user).is_some());
            assert_eq!(copies, [false, false, true]);
        }
    }
}
