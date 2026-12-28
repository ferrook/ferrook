// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Where a search's threads run on a machine with many cores.
//!
//! The cores of a large processor share a cache of the third level only in
//! groups, and the memory of a machine with many of them is divided into
//! nodes (NUMA, "non-uniform memory access"). A core reads fast what lies in
//! the cache of its own group, and slowly what a core of another group has
//! written. So threads that all learn into the same histories hold each
//! other up when they are spread over several groups, and more so as the
//! system moves them from one to another. On a machine with eight groups of
//! 16 processors, 112 threads searched about twice as many positions a second
//! when each stayed in one group and learnt only together with that group's
//! others.
//!
//! So a search with more threads than a group has cores, and with at least
//! half as many as the machine has, is divided among [`Places`]: these
//! groups, parts of those that are very large, or several that are small.
//! Each thread stays at its place, though on none of its cores in
//! particular. All groups get their share, so that several engines that run
//! at once do not crowd into the same ones. A smaller search runs where the
//! system likes.
//!
//! Stockfish keeps its threads on memory nodes too, on Windows since 2016
//! (0d9a9f5e, after Texel) and on Linux since a169c78b (May 2024). It has had
//! a set of shared histories for each node since 1a67ccc7 (23 December 2025),
//! as Cfish had a table of them in 2016, and one for each cache, or for
//! several small ones, since b4d4eecf (January 2026). The ideas are from the
//! messages of a169c78b and b4d4eecf, and so is the name of the option
//! NumaPolicy.
//!
//! Linux tells of its processors in the files that it describes in
//! `Documentation/ABI/stable/sysfs-devices-node` and
//! `Documentation/ABI/testing/sysfs-devices-system-cpu`, Windows through
//! `GetLogicalProcessorInformationEx`. Other systems are not asked.

/// The most threads that share a place, and learn together there. (The number
/// is from the message of Stockfish's b4d4eecf, which takes neighbouring
/// caches together while they serve no more than 32 processors, and leaves a
/// larger one whole.)
const TOGETHER: usize = 32;

/// The fewest threads that learn by themselves. Neighbouring groups share a
/// place until it has so many: some processors have a cache for every three
/// or four cores. (Our guess. Near two caches, eight threads that learnt as
/// two times four searched only 9% faster than eight that learnt together,
/// but 12 as two times six 21%.)
const APART: usize = 6;

/// The machine's cores, in groups that share a cache of the third level. A
/// core is one or more processors: what the system calls so is what runs one
/// thread, and a core that runs two at once has two of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    groups: Vec<Vec<Vec<usize>>>,
    /// If the system keeps a thread only among processors of the same block
    /// of so many numbers, their count: no place reaches into two blocks.
    block: Option<usize>,
}

impl Machine {
    /// This machine, with no groups where the system does not tell of any.
    pub fn this() -> Machine {
        Machine {
            groups: system::groups(),
            block: system::BLOCK,
        }
    }

    /// A machine with two groups, whose processors this process may use (each
    /// of them stands for two cores): for tests, on any machine.
    #[cfg(test)]
    pub fn of_two_groups() -> Machine {
        let usable = system::usable().unwrap_or(vec![0, 1]);
        let group = |processor: usize| vec![vec![processor]; 2];
        Machine {
            groups: vec![group(usable[0]), group(usable[usable.len() - 1])],
            block: None,
        }
    }

    /// Where `threads` threads of a search should run, on those processors
    /// that the calling thread may use.
    pub fn places(&self, threads: usize) -> Places {
        let usable = system::usable();
        self.places_on(threads, |processor| {
            usable
                .as_ref()
                .is_none_or(|usable| usable.contains(&processor))
        })
    }

    /// Where `threads` threads should run on the processors that are `usable`.
    fn places_on(&self, threads: usize, usable: impl Fn(usize) -> bool) -> Places {
        // Each group's cores, with their usable processors.
        let mut groups = self.groups.clone();
        for group in &mut groups {
            for core in group.iter_mut() {
                core.retain(|&processor| usable(processor));
            }
            group.retain(|core| !core.is_empty());
        }
        groups.retain(|group| !group.is_empty());
        let largest = groups.iter().map(Vec::len).max().unwrap_or(0);
        let all: usize = groups.iter().map(Vec::len).sum();
        // A cache for every single core: so virtual machines often say, and
        // it tells nothing of where their processors are.
        if largest < 2 || threads <= largest.min(TOGETHER) || 2 * threads < all {
            return Places::default();
        }
        // The threads by the groups' cores. Those with neighbouring numbers
        // stay together: how a thread searches depends on its number, so
        // each place gets threads of every kind.
        let mut places = Places::default();
        let mut so_far = 0;
        let block_of = |group: &[Vec<usize>]| self.block.map(|size| group[0][0] / size);
        for block in groups.chunk_by(|one, next| block_of(one) == block_of(next)) {
            let size: usize = block.iter().map(Vec::len).sum();
            let end = threads * (so_far + size) / all;
            let mut cores = Vec::new();
            for (group, left) in block.iter().zip((0..block.len()).rev()) {
                so_far += group.len();
                cores.extend_from_slice(group);
                let placed = places.place_of.len();
                let here = threads * so_far / all - placed;
                if left > 0 && (here < APART || end < placed + here + APART) {
                    continue;
                }
                let parts = here.div_ceil(TOGETHER).min(cores.len());
                for part in 0..parts {
                    let share = |of: usize| of * part / parts..of * (part + 1) / parts;
                    places
                        .place_of
                        .extend(share(here).map(|_| places.processors.len()));
                    places.processors.push(cores[share(cores.len())].concat());
                }
                cores.clear();
            }
        }
        if places.count() == 1 {
            return Places::default();
        }
        places
    }
}

/// Where the threads of a search run.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Places {
    /// The processors of each place; none if there is only one, and the
    /// system may run the threads anywhere.
    processors: Vec<Vec<usize>>,
    /// Each thread's place, likewise.
    place_of: Vec<usize>,
}

impl Places {
    /// How many there are.
    pub fn count(&self) -> usize {
        self.processors.len().max(1)
    }

    /// The place of the thread with the number `thread`.
    pub fn of(&self, thread: usize) -> usize {
        self.place_of.get(thread).copied().unwrap_or(0)
    }

    /// Keeps the calling thread at `place`. If the system refuses, the thread
    /// runs where it may, only slower.
    pub fn stay_at(&self, place: usize) {
        if let Some(processors) = self.processors.get(place) {
            system::stay_on(processors);
        }
    }
}

#[cfg(target_os = "linux")]
pub use system::node;

/// What Linux says about the processors, and which of them a thread may use.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod system {
    use std::ffi::{c_int, c_ulong};
    use std::fs;

    /// The machine's cores by the cache that they share: see
    /// [`super::Machine`].
    pub fn groups() -> Vec<Vec<Vec<usize>>> {
        let list = |path: &str| fs::read_to_string(path).map_or(Vec::new(), |text| numbers(&text));
        let mut groups = Vec::new();
        // Memory node by memory node, so that neighbouring groups are near.
        for node in list("/sys/devices/system/node/online") {
            let node = list(&format!("/sys/devices/system/node/node{node}/cpulist"));
            // The node's groups, each with the processors at its cache.
            let mut caches: Vec<(Vec<usize>, Vec<Vec<usize>>)> = Vec::new();
            for &processor in &node {
                let about =
                    |what: &str| list(&format!("/sys/devices/system/cpu/cpu{processor}/{what}"));
                let at = caches
                    .iter()
                    .position(|(cache, _)| cache.contains(&processor));
                let at = at.unwrap_or_else(|| {
                    let cache = about("cache/index3/shared_cpu_list");
                    // Without such a cache the whole node is a group.
                    let cache = if cache.is_empty() {
                        node.clone()
                    } else {
                        cache
                    };
                    caches.push((cache, Vec::new()));
                    caches.len() - 1
                });
                let cores = &mut caches[at].1;
                let siblings = about("topology/thread_siblings_list");
                match cores.iter_mut().find(|core| siblings.contains(&core[0])) {
                    Some(core) => core.push(processor),
                    None => cores.push(vec![processor]),
                }
            }
            groups.extend(caches.into_iter().map(|(_, cores)| cores));
        }
        groups
    }

    /// The memory node of the processor that the calling thread runs on now.
    pub fn node() -> usize {
        // SAFETY: this is the C library's `sched_getcpu`, with its documented
        // type.
        unsafe extern "C" {
            safe fn sched_getcpu() -> c_int;
        }
        let processor = usize::try_from(sched_getcpu()).unwrap_or_default();
        let processors = |node: usize| {
            let list = format!("/sys/devices/system/node/node{node}/cpulist");
            fs::read_to_string(list).ok().map(|list| numbers(&list))
        };
        (0..)
            .map_while(processors)
            .position(|processors| processors.contains(&processor))
            .unwrap_or_default()
    }

    /// The numbers in one of the kernel's lists, such as "0-3,8,10-11".
    pub fn numbers(list: &str) -> Vec<usize> {
        let mut numbers = Vec::new();
        for range in list.trim().split(',') {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            if let (Ok(first), Ok(last)) = (first.parse::<usize>(), last.parse()) {
                numbers.extend(first..=last);
            }
        }
        numbers
    }

    /// See [`super::Machine`].
    pub const BLOCK: Option<usize> = None;

    const BITS: usize = c_ulong::BITS as usize;
    /// One bit for each processor, for as many as Linux can have (8,192).
    type Mask = [c_ulong; 8192 / BITS];

    // SAFETY: these are the C library's functions with their documented
    // types: `cpu_set_t` is an array of `unsigned long`, of any length where
    // its size in bytes is given (sched_setaffinity(2), CPU_SET(3)).
    unsafe extern "C" {
        fn sched_getaffinity(thread: c_int, size: usize, mask: *mut c_ulong) -> c_int;
        fn sched_setaffinity(thread: c_int, size: usize, mask: *const c_ulong) -> c_int;
    }

    /// The processors that the calling thread may run on, if the system says.
    pub fn usable() -> Option<Vec<usize>> {
        let mut mask: Mask = [0; 8192 / BITS];
        // SAFETY: the mask is as large as the size says. Thread 0 is the
        // calling one.
        let failed = unsafe { sched_getaffinity(0, size_of::<Mask>(), mask.as_mut_ptr()) };
        let allowed = |&processor: &usize| mask[processor / BITS] >> (processor % BITS) & 1 == 1;
        (failed == 0).then(|| (0..8192).filter(allowed).collect())
    }

    /// Lets the calling thread, and those that it starts from now on, run on
    /// `processors` alone.
    pub fn stay_on(processors: &[usize]) {
        let mut mask: Mask = [0; 8192 / BITS];
        for &processor in processors {
            mask[processor / BITS] |= 1 << (processor % BITS);
        }
        // SAFETY: as above; the mask is only read. A failure changes nothing.
        unsafe { sched_setaffinity(0, size_of::<Mask>(), mask.as_ptr()) };
    }
}

/// What Windows says about the processors, and which of them a thread may
/// use. It numbers them within groups of its own, of up to 64: here a
/// processor's number is that number and 64 for each such group before.
#[cfg(windows)]
#[allow(unsafe_code)]
mod system {
    use std::ffi::c_void;
    use std::ptr;

    /// See [`super::Machine`]: a block is one of Windows's groups.
    pub const BLOCK: Option<usize> = Some(64);

    /// `GROUP_AFFINITY`: some processors of one of Windows's groups, a bit
    /// for each.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Affinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }

    /// `RelationProcessorCore` and `RelationCache`, and where in the records
    /// about them stand the number of their affinities and these themselves
    /// (`PROCESSOR_RELATIONSHIP`, `CACHE_RELATIONSHIP`).
    const CORES: (i32, usize, usize) = (0, 22, 24);
    const CACHES: (i32, usize, usize) = (2, 30, 32);

    // SAFETY: these are functions of Windows, from version 7 on, with their
    // documented types ("processthreadsapi.h", "processtopologyapi.h",
    // "sysinfoapi.h", "winbase.h").
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn GetActiveProcessorGroupCount() -> u16;
        fn GetLogicalProcessorInformationEx(what: i32, buffer: *mut u64, size: *mut u32) -> i32;
        fn GetThreadGroupAffinity(thread: *mut c_void, affinity: *mut Affinity) -> i32;
        fn SetThreadGroupAffinity(
            thread: *mut c_void,
            affinity: *const Affinity,
            previous: *mut Affinity,
        ) -> i32;
    }

    /// The machine's cores by the cache that they share: see
    /// [`super::Machine`].
    pub fn groups() -> Vec<Vec<Vec<usize>>> {
        let cores: Vec<Vec<usize>> = about(CORES).into_iter().map(|(_, core)| core).collect();
        let mut groups = Vec::new();
        for (record, cache) in about(CACHES) {
            // The first byte is the cache's level.
            if record[0] == 3 {
                let at_cache = |core: &&Vec<usize>| cache.contains(&core[0]);
                groups.push(cores.iter().filter(at_cache).cloned().collect());
            }
        }
        groups
    }

    /// All records of one kind, each with the processors that it is about,
    /// and once for each of Windows's groups that these are in.
    fn about((what, count, affinities): (i32, usize, usize)) -> Vec<(Vec<u8>, Vec<usize>)> {
        let mut size = 0;
        // SAFETY: without room for an answer Windows only says how much it
        // needs.
        unsafe { GetLogicalProcessorInformationEx(what, ptr::null_mut(), &mut size) };
        let mut buffer = vec![0u64; (size as usize).div_ceil(8)];
        // SAFETY: the buffer has room for `size` bytes.
        if unsafe { GetLogicalProcessorInformationEx(what, buffer.as_mut_ptr(), &mut size) } == 0 {
            return Vec::new();
        }
        let bytes: Vec<u8> = buffer.iter().flat_map(|word| word.to_ne_bytes()).collect();
        let mut rest = &bytes[..size as usize];
        let mut found = Vec::new();
        // A record's kind and size come before it, in four bytes each.
        while let Some(size) = rest.get(4..8) {
            let size = u32::from_ne_bytes(size.try_into().unwrap()) as usize;
            let Some(record) = rest.get(8..size) else {
                break;
            };
            // Older versions leave the number of affinities at 0 for one.
            let count = u16::from_ne_bytes(record[count..count + 2].try_into().unwrap()).max(1);
            let (affinities, _) = record[affinities..].as_chunks::<16>();
            for affinity in affinities.iter().take(count.into()) {
                let mask = u64::from_ne_bytes(affinity[..8].try_into().unwrap());
                let group = u16::from_ne_bytes(affinity[8..10].try_into().unwrap());
                found.push((record.to_vec(), processors(mask, group)));
            }
            rest = &rest[size..];
        }
        found
    }

    /// The numbers of the processors of Windows's group `group` in `mask`.
    fn processors(mask: u64, group: u16) -> Vec<usize> {
        let set = (0..64).filter(|bit| mask >> bit & 1 == 1);
        set.map(|bit| 64 * usize::from(group) + bit).collect()
    }

    /// The processors that the calling thread may run on, if the system says.
    pub fn usable() -> Option<Vec<usize>> {
        let mut affinity = Affinity::default();
        // SAFETY: the thread is the calling one, and the affinity is there to
        // be written to.
        let known = unsafe { GetThreadGroupAffinity(GetCurrentThread(), &mut affinity) } != 0;
        // Where Windows has several groups a thread starts in one of them,
        // but may be put in any other.
        // SAFETY: the function takes nothing.
        let alone = unsafe { GetActiveProcessorGroupCount() } == 1;
        (known && alone).then(|| processors(affinity.mask as u64, affinity.group))
    }

    /// Lets the calling thread run on `processors` alone, which are all in
    /// one of Windows's groups.
    pub fn stay_on(processors: &[usize]) {
        let affinity = Affinity {
            mask: processors
                .iter()
                .map(|processor| 1 << (processor % 64))
                .sum(),
            group: (processors[0] / 64) as u16,
            ..Affinity::default()
        };
        // SAFETY: the thread is the calling one, and the affinity is only
        // read. A failure changes nothing.
        unsafe { SetThreadGroupAffinity(GetCurrentThread(), &affinity, ptr::null_mut()) };
    }
}

/// Other systems are not asked.
#[cfg(not(any(target_os = "linux", windows)))]
mod system {
    pub const BLOCK: Option<usize> = None;

    pub fn groups() -> Vec<Vec<Vec<usize>>> {
        Vec::new()
    }

    pub fn usable() -> Option<Vec<usize>> {
        None
    }

    pub fn stay_on(_processors: &[usize]) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A machine whose groups have these numbers of cores, each of which runs
    /// `at_once` threads. As in Linux, the cores' first processors come
    /// before all the second ones.
    fn machine(cores: &[usize], at_once: usize) -> Machine {
        let all: usize = cores.iter().sum();
        let mut next = 0..all;
        let mut core = || -> Vec<usize> {
            let first = next.next().unwrap();
            (0..at_once).map(|time| first + time * all).collect()
        };
        Machine {
            groups: cores
                .iter()
                .map(|&cores| (0..cores).map(|_| core()).collect())
                .collect(),
            block: None,
        }
    }

    /// The same as Windows sees it: a core's processors have neighbouring
    /// numbers, a thread stays among 64 of them, and a cache that serves more
    /// than these counts as several.
    fn in_blocks(cores: &[usize], at_once: usize) -> Machine {
        let mut machine = machine(cores, 1);
        for core in machine.groups.iter_mut().flatten() {
            let first = core[0] * at_once;
            *core = (first..first + at_once).collect();
        }
        let near = |one: &Vec<usize>, next: &Vec<usize>| one[0] / 64 == next[0] / 64;
        let parts = machine.groups.iter().flat_map(|group| group.chunk_by(near));
        Machine {
            groups: parts.map(<[_]>::to_vec).collect(),
            block: Some(64),
        }
    }

    /// How many threads each place gets.
    fn shares(places: &Places) -> Vec<usize> {
        let mut shares = vec![0; places.processors.len()];
        for &place in &places.place_of {
            shares[place] += 1;
        }
        shares
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn reads_the_kernels_lists() {
        use system::numbers;
        assert_eq!(numbers("0-3,8,10-11\n"), [0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(numbers("5"), [5]);
        assert_eq!(numbers("\n"), []);
        assert_eq!(numbers("1,x,3-y,4"), [1, 4]);
    }

    #[test]
    fn divides_only_searches_that_a_group_is_too_small_for() {
        // Two chips with eight cores each, which run two threads at once.
        let two = machine(&[8, 8], 2);
        for threads in [1, 7, 8] {
            assert_eq!(two.places_on(threads, |_| true), Places::default());
        }
        assert_eq!(shares(&two.places_on(13, |_| true)), [6, 7]);
        assert_eq!(shares(&two.places_on(16, |_| true)), [8, 8]);
        assert_eq!(shares(&two.places_on(32, |_| true)), [16, 16]);
        // One group, or none that the system tells of.
        assert_eq!(machine(&[8], 2).places_on(16, |_| true), Places::default());
        assert_eq!(Machine::default().places(64), Places::default());
        assert_eq!(Places::default().count(), 1);
        assert_eq!(Places::default().of(63), 0);
    }

    #[test]
    fn divides_only_searches_that_need_half_of_the_machine() {
        let eight = machine(&[16; 8], 1);
        for threads in [1, 16, 17, 63] {
            assert_eq!(eight.places_on(threads, |_| true), Places::default());
        }
        for each in [8, 13, 16, 32] {
            let places = eight.places_on(8 * each, |_| true);
            assert_eq!(shares(&places), [each; 8]);
        }
        assert_eq!(shares(&eight.places_on(68, |_| true)), [8, 9].repeat(4));
    }

    #[test]
    fn keeps_small_groups_together() {
        // Four caches for four cores each, as many processors of 2019 have.
        let small = machine(&[4; 4], 2);
        assert_eq!(small.places_on(8, |_| true), Places::default());
        let places = small.places_on(16, |_| true);
        assert_eq!(shares(&places), [8, 8]);
        let cores = (8..16).flat_map(|core| [core, core + 16]);
        assert_eq!(places.processors[1], cores.collect::<Vec<_>>());
        assert_eq!(shares(&small.places_on(32, |_| true)), [8; 4]);
        // What is left over goes with the last ones.
        let five = machine(&[4; 5], 1);
        assert_eq!(shares(&five.places_on(20, |_| true)), [8, 12]);
        // Two threads would be alone near the second cache.
        let uneven = machine(&[16, 2], 1);
        assert_eq!(uneven.places_on(18, |_| true), Places::default());
        assert_eq!(
            machine(&[2, 2], 1).places_on(4, |_| true),
            Places::default()
        );
    }

    #[test]
    fn a_place_does_not_reach_into_two_blocks() {
        let small = in_blocks(&[4; 16], 2);
        assert_eq!(shares(&small.places_on(32, |_| true)), [6, 10, 6, 10]);
        let across = Machine {
            block: None,
            ..small
        };
        assert_eq!(shares(&across.places_on(32, |_| true)), [6, 6, 6, 6, 8]);
        let three = in_blocks(&[8; 12], 2);
        assert_eq!(
            shares(&three.places_on(64, |_| true)),
            [10, 11, 11, 10, 6, 10, 6]
        );
        // The second block has less than its share would need.
        let places = in_blocks(&[32, 3], 2).places_on(35, |_| true);
        assert_eq!(shares(&places), [32, 3]);
    }

    #[test]
    fn a_cache_for_every_core_tells_nothing() {
        assert_eq!(
            machine(&[1; 16], 1).places_on(16, |_| true),
            Places::default()
        );
    }

    #[test]
    fn every_thread_has_a_place() {
        let sizes: [&[usize]; 9] = [
            &[8, 8],
            &[6, 6],
            &[4; 16],
            &[3; 8],
            &[8; 12],
            &[2; 40],
            &[16, 2],
            &[60, 60],
            &[2, 1, 1, 1, 1, 1, 1],
        ];
        for cores in sizes {
            for machine in [machine(cores, 2), in_blocks(cores, 2)] {
                let all = machine.groups.concat().concat().len();
                for threads in 1..=300 {
                    let places = machine.places_on(threads, |_| true);
                    if places == Places::default() {
                        continue;
                    }
                    assert_eq!(places.place_of.len(), threads);
                    assert!(places.place_of.is_sorted());
                    // No processor is in two places, and none is left out.
                    let mut processors = places.processors.concat();
                    processors.sort_unstable();
                    assert_eq!(processors, (0..all).collect::<Vec<_>>());
                    let block = |processor: &usize| machine.block.map(|size| processor / size);
                    for (place, here) in places.processors.iter().zip(shares(&places)) {
                        assert!(place.iter().all(|other| block(other) == block(&place[0])));
                        // Only a single core has more than its share.
                        assert!((1..=TOGETHER).contains(&here) || place.len() == 2);
                    }
                }
            }
        }
    }

    #[test]
    fn divides_groups_with_very_many_threads() {
        let one = machine(&[96], 2);
        assert_eq!(one.places_on(32, |_| true), Places::default());
        let places = one.places_on(96, |_| true);
        assert_eq!(shares(&places), [32; 3]);
        // The second place's cores: the second third, with both processors.
        let second = (32..64).flat_map(|core| [core, 96 + core]);
        assert_eq!(places.processors[1], second.collect::<Vec<_>>());
        assert_eq!((places.of(31), places.of(32)), (0, 1));
        assert_eq!(shares(&one.places_on(192, |_| true)), [32; 6]);
        let two = machine(&[64, 64], 1);
        assert_eq!(shares(&two.places_on(64, |_| true)), [32; 2]);
        let places = two.places_on(70, |_| true);
        assert_eq!(shares(&places), [17, 18, 17, 18]);
        assert_eq!(places.processors[1], (32..64).collect::<Vec<_>>());
        assert_eq!(shares(&two.places_on(128, |_| true)), [32; 4]);
        // Never more places than cores.
        assert_eq!(shares(&machine(&[2], 2).places_on(100, |_| true)), [50; 2]);
    }

    #[test]
    fn counts_cores_and_not_the_threads_that_they_run_at_once() {
        let two = machine(&[4, 4], 2);
        let places = two.places_on(13, |_| true);
        assert_eq!(shares(&places), [6, 7]);
        // A thread may use every processor of its place.
        assert_eq!(places.processors[1], [4, 12, 5, 13, 6, 14, 7, 15]);
        assert_eq!(places.count(), 2);
        assert_eq!((places.of(5), places.of(6)), (0, 1));
    }

    #[test]
    fn keeps_to_the_processors_that_it_may_use() {
        let eight = machine(&[16; 8], 1);
        // Six cores of the second group, all of the third and two of the last.
        let usable = |processor| matches!(processor, 26..48 | 126..128);
        assert_eq!(eight.places_on(16, usable), Places::default());
        let places = eight.places_on(24, usable);
        assert_eq!(shares(&places), [6, 18]);
        assert_eq!(places.processors[0], (26..32).collect::<Vec<_>>());
        assert_eq!(
            places.processors[1],
            (32..48).chain(126..128).collect::<Vec<_>>()
        );
        // None of them.
        assert_eq!(eight.places_on(40, |_| false), Places::default());
    }

    #[test]
    fn a_thread_stays_where_it_is_told_to() {
        let Some(usable) = system::usable() else {
            return;
        };
        let &last = usable.last().unwrap();
        let places = Places {
            processors: vec![usable.clone(), vec![last]],
            place_of: vec![0, 1],
        };
        let there = std::thread::scope(|scope| {
            let thread = scope.spawn(|| {
                places.stay_at(places.of(1));
                system::usable()
            });
            thread.join().unwrap()
        });
        assert_eq!(there, Some(vec![last]));
        // Other threads are not moved.
        assert_eq!(system::usable(), Some(usable));
    }

    #[test]
    fn this_machines_processors_belong_to_one_core_of_one_group() {
        let mut processors: Vec<usize> = Machine::this().groups.concat().concat();
        let count = processors.len();
        processors.sort_unstable();
        processors.dedup();
        assert_eq!(processors.len(), count);
        if cfg!(target_os = "linux") {
            assert!(count > 0);
        }
    }
}
