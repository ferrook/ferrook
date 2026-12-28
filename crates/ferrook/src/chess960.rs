// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The stacks that the built-in network uses in games of Chess960, as the
//! repository holds them: in a small file of their own, so that the network's
//! file, which is a thousand times as large, need not change with them. The
//! trainer's `stacks` writes the small file, and the engine's build script
//! puts the stacks behind the network (see `Network::from_bytes` in
//! `nnue.rs`). (Igel, too, can use another network for Chess960 than for
//! standard chess, since September 2026; there one chooses it when building
//! the program.)
//!
//! The file, all numbers little-endian: the magic `FRKC`, the format version 1
//! (`u32`), the hash of the network whose hidden layer the stacks were learned
//! with (`u64`, its weights' [`fnv1a`]), and the stacks as a network file holds
//! them.

/// The length of a network file's header.
const HEADER: usize = 64;
/// The header byte that says whether a network file ends with a second set of
/// stacks.
const SECOND_SET: usize = 63;
/// How the small file begins.
const MAGIC: [u8; 8] = *b"FRKC\x01\0\0\0";

/// The 64-bit FNV-1a hash of `bytes` (Fowler, Noll and Vo).
pub fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// The small file for `stacks`, learned with the network of the hash `network`.
pub fn file(stacks: &[u8], network: u64) -> Vec<u8> {
    [&MAGIC, &network.to_le_bytes(), stacks].concat()
}

/// Puts the stacks of `file` behind `network`, a whole network file. Fails if
/// they were learned with another network.
pub fn join(network: &mut Vec<u8>, file: &[u8]) -> Result<(), String> {
    let parts = file
        .strip_prefix(&MAGIC)
        .and_then(<[u8]>::split_first_chunk);
    let Some((&learned_with, stacks)) = parts else {
        return Err("not a file of stacks for Chess960".into());
    };
    if network.len() < HEADER || network[SECOND_SET] != 0 {
        return Err("not a network file with one set of stacks".into());
    }
    let (learned_with, hash) = (u64::from_le_bytes(learned_with), fnv1a(&network[HEADER..]));
    if learned_with != hash {
        return Err(format!(
            "stacks learned with the network {learned_with:016x}, not with {hash:016x}"
        ));
    }
    network[SECOND_SET] = 1;
    network.extend_from_slice(stacks);
    network.resize(network.len().next_multiple_of(HEADER), 0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stacks_go_behind_the_network_they_belong_to() {
        let network: Vec<u8> = (0..192).map(|i| if i < 64 { 0 } else { i }).collect();
        let small = file(&[7; 70], fnv1a(&network[64..]));
        let mut joined = network.clone();
        join(&mut joined, &small).unwrap();
        assert_eq!(joined.len(), 192 + 128);
        assert_eq!((joined[..63].to_vec(), joined[63]), (vec![0; 63], 1));
        assert_eq!(joined[64..192], network[64..]);
        assert_eq!(joined[192..], [[7; 70].as_slice(), &[0; 58]].concat());
        assert!(join(&mut joined, &small).is_err(), "a third set");
    }

    #[test]
    fn stacks_of_another_network_are_refused() {
        let mut network = vec![0; 128];
        let hash = fnv1a(&network[64..]);
        let why = join(&mut network, &file(&[1; 64], hash + 1)).unwrap_err();
        assert!(why.contains(&format!("{hash:016x}")), "{why}");
        let mut other = file(&[1; 64], hash);
        other[4] = 2;
        assert!(join(&mut network, &other).is_err(), "format 2");
        assert!(join(&mut network, &other[..12]).is_err(), "cut short");
        assert_eq!(network, vec![0; 128]);
    }
}
