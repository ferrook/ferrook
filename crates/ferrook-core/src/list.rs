// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! A list of bounded length, held where it is declared.
//!
//! The search makes several lists at every node and fills a small part of
//! each, so a new list leaves its places as they are instead of clearing
//! them. That takes the only unsafe code here, in the two views of a list as
//! a slice.

use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};

/// Up to `N` values, held without allocating.
#[derive(Clone)]
pub struct List<T: Copy, const N: usize> {
    /// The first `len` places hold values; what the others hold is unknown.
    places: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> List<T, N> {
    /// An empty list.
    #[inline]
    pub const fn new() -> List<T, N> {
        List {
            places: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    /// Adds a value at the end. Panics if the list is full.
    #[inline]
    pub fn push(&mut self, value: T) {
        self.places[self.len].write(value);
        self.len += 1;
    }
}

/// Adds values at the end, one after the other. Panics if the list is full.
impl<T: Copy, const N: usize> Extend<T> for List<T, N> {
    #[inline]
    fn extend<I: IntoIterator<Item = T>>(&mut self, values: I) {
        for value in values {
            self.push(value);
        }
    }
}

impl<T: Copy, const N: usize> Default for List<T, N> {
    fn default() -> List<T, N> {
        List::new()
    }
}

#[allow(unsafe_code)]
impl<T: Copy, const N: usize> Deref for List<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        // SAFETY: only `push` changes `len`, by one, after it has written the
        // place at `len`, so the first `len` places all hold values.
        unsafe { self.places[..self.len].assume_init_ref() }
    }
}

/// The values can be changed and reordered in place, as move ordering does.
#[allow(unsafe_code)]
impl<T: Copy, const N: usize> DerefMut for List<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as in `deref`, the first `len` places all hold values, and
        // nothing can be written through the slice but values.
        unsafe { self.places[..self.len].assume_init_mut() }
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a List<T, N> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T: Copy + fmt::Debug, const N: usize> fmt::Debug for List<T, N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_list_holds_what_was_pushed() {
        let mut list: List<u32, 4> = List::new();
        assert!(list.is_empty());
        list.push(7);
        list.push(5);
        list.push(6);
        assert_eq!(*list, [7, 5, 6]);
        list.swap(0, 2);
        list[1] = 9;
        assert_eq!(list.clone().iter().sum::<u32>(), 22);
        assert_eq!(format!("{list:?}"), "[6, 9, 7]");
    }

    #[test]
    #[should_panic(expected = "index out of bounds")]
    fn a_full_list_takes_no_more() {
        let mut list: List<u32, 2> = List::default();
        for value in 0..3 {
            list.push(value);
        }
    }
}
