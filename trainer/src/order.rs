// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Finds an order of a network's hidden units that makes it faster.
//!
//! The stacks' first layer takes its inputs four at a time and skips a group
//! that is all zero. An input is the product of two hidden units, and most
//! are zero at any one position. So the more often the four of a group are
//! active together, the more groups are zero. (That such an order pays is
//! from Caissa, Viridithas and nnue-pytorch, by the M7 clean-room report on
//! networks; Halogen, too, exchanges two units as long as that helps.)

/// The inputs of a group.
const GROUP: usize = 4;

/// Which inputs are active in which views, a view being what one side sees
/// of a position: for each input a bit a view.
pub struct Activity {
    views: usize,
    bits: Vec<Vec<u64>>,
}

impl Activity {
    /// Of no view, for `inputs` inputs a side.
    pub fn new(inputs: usize) -> Activity {
        Activity {
            views: 0,
            bits: vec![Vec::new(); inputs],
        }
    }

    /// Takes in what one side's inputs are in one more view.
    pub fn add(&mut self, inputs: &[u8]) {
        let bit = self.views % 64;
        for (bits, &input) in self.bits.iter_mut().zip(inputs) {
            if bit == 0 {
                bits.push(0);
            }
            *bits.last_mut().expect("pushed") |= u64::from(input > 0) << bit;
        }
        self.views += 1;
    }

    /// The share of the groups that are not all zero, over all views, with
    /// the inputs in the order `order`.
    pub fn active_groups(&self, order: &[usize]) -> f64 {
        let groups = order.chunks(GROUP);
        let active: u32 = groups.clone().map(|group| self.active(group)).sum();
        f64::from(active) / (groups.len() * self.views) as f64
    }

    /// In how many views a group is not all zero.
    fn active(&self, group: &[usize]) -> u32 {
        let words = 0..self.bits[0].len();
        let any = |word: usize| group.iter().fold(0, |any, &i| any | self.bits[i][word]);
        words.map(|word| any(word).count_ones()).sum()
    }

    /// An order of the inputs with few active groups. An input stays on its
    /// side of `border`, which must not split a group.
    pub fn order(&self, border: usize) -> Vec<usize> {
        let (below, above) = (0..border, border..self.bits.len());
        let classes = [below, above].into_iter();
        classes
            .flat_map(|class| self.order_class(class.collect()))
            .collect()
    }

    fn order_class(&self, mut left: Vec<usize>) -> Vec<usize> {
        // Fill one group after the other, each around the most active input
        // left, with those that make it active the least more often for what
        // they are active themselves.
        let mut order = Vec::with_capacity(left.len());
        left.sort_by_key(|&i| std::cmp::Reverse(self.active(&[i])));
        while !left.is_empty() {
            let mut group = vec![left.remove(0)];
            while group.len() < GROUP {
                let cost = |i: usize| {
                    let more = self.active(&[&group[..], &[i]].concat()) - self.active(&group);
                    f64::from(more) - 0.55 * f64::from(self.active(&[i]))
                };
                let costs = left.iter().map(|&i| cost(i));
                let least = costs.enumerate().min_by(|a, b| a.1.total_cmp(&b.1));
                group.push(left.remove(least.expect("whole groups").0));
            }
            order.extend(group);
        }
        // Then exchange two inputs of different groups as long as that helps.
        let mut helped = true;
        while std::mem::take(&mut helped) {
            for a in 0..order.len() {
                for b in (a / GROUP + 1) * GROUP..order.len() {
                    let groups = [a, b].map(|i| i / GROUP * GROUP..(i / GROUP + 1) * GROUP);
                    let active = |order: &[usize]| -> u32 {
                        let groups = groups.iter().cloned();
                        groups.map(|group| self.active(&order[group])).sum()
                    };
                    let before = active(&order);
                    order.swap(a, b);
                    if active(&order) < before {
                        helped = true;
                    } else {
                        order.swap(a, b);
                    }
                }
            }
        }
        order
    }
}

#[cfg(test)]
mod tests {
    use ferrook_core::rng::SplitMix64;

    use super::*;

    #[test]
    fn inputs_active_together_end_up_in_groups() {
        // Sixteen inputs in two classes of eight. Each class has two sets of
        // four, scattered, and a view makes one set active.
        let sets = [[0, 3, 5, 6], [1, 2, 4, 7], [8, 11, 12, 15], [9, 10, 13, 14]];
        let mut activity = Activity::new(16);
        let mut rng = SplitMix64::new(1);
        for _ in 0..200 {
            let set = sets[rng.below(4) as usize];
            activity.add(&std::array::from_fn::<_, 16, _>(|i| {
                u8::from(set.contains(&i))
            }));
        }
        let before: Vec<usize> = (0..16).collect();
        assert_eq!(activity.active_groups(&before), 0.5);
        let order = activity.order(8);
        assert_eq!(activity.active_groups(&order), 0.25);
        for group in order.chunks(4) {
            let mut group = group.to_vec();
            group.sort_unstable();
            assert!(sets.iter().any(|set| group == set));
        }
        assert!(order[..8].iter().all(|&i| i < 8));
    }

    #[test]
    fn exchanges_never_make_it_worse() {
        // Inputs at random, some more active than others: the order found is
        // no worse than sorting them by how active they are.
        let mut activity = Activity::new(32);
        let mut rng = SplitMix64::new(2);
        for _ in 0..500 {
            activity.add(&std::array::from_fn::<_, 32, _>(|i| {
                u8::from(rng.below(40) < i as u64)
            }));
        }
        let sorted: Vec<usize> = (0..32).rev().collect();
        let order = activity.order(0);
        let mut all = order.clone();
        all.sort_unstable();
        assert!(all.into_iter().eq(0..32));
        assert!(activity.active_groups(&order) <= activity.active_groups(&sorted));
    }
}
