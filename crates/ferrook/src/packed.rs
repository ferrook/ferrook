// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The form in which the repository and the crate hold the built-in network:
//! a network file (see `nnue.rs`) arranged so that gzip makes it smaller, as
//! crates.io limits a crate's size. The trainer's `pack --small` makes it,
//! the engine's build script unpacks it, and no bit is lost on the way.
//!
//! The header stays as it is, but for byte 60, which is 1 here. After it
//! come, all numbers little-endian:
//! 1. the piece-square weights, one byte each, -128 for those beyond ±127;
//! 2. how many those are (`u32`), and their values (`i16`), in order;
//! 3. how many threat inputs there are (`u32`), and for each the greatest
//!    common divisor of its weights, 0 if all are 0 (`u8`);
//! 4. their weights divided by it, input by input in the order of the
//!    divisors, without the inputs whose weights are all 0;
//! 5. the rest as it is.
//!
//! The divisors are there because the weights of rarely active inputs are
//! rounded in coarse steps (see `networks/README.md`). Quotients take few
//! values, and gzip profits most where inputs of the same step are together.

/// The length of a network file's header.
const HEADER: usize = 64;
/// The header byte that says whether the file is packed.
const PACKED: usize = 60;
/// Stands for a piece-square weight that does not fit one byte.
const LARGE: i8 = i8::MIN;

/// How many piece-square weights the network of this header has, and how many
/// weights each threat input.
fn sizes(header: &[u8]) -> (usize, usize) {
    let word = |at: usize| usize::from(u16::from_le_bytes([header[at], header[at + 1]]));
    let (buckets, hidden, fed) = (word(6), word(42), word(56));
    (768 * buckets * hidden, if fed == 0 { hidden } else { fed })
}

/// The threat inputs whose weights are not all 0, in the order of their
/// divisors.
fn by_divisor(divisors: &[u8]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..divisors.len()).filter(|&i| divisors[i] > 0).collect();
    order.sort_by_key(|&input| divisors[input]);
    order
}

/// Whether `file` is a packed network.
pub fn is_packed(file: &[u8]) -> bool {
    file.len() >= HEADER && file.starts_with(b"FRKN") && file[PACKED] == 1
}

/// Packs `file`, a network file with a header and `threat_inputs` threat
/// inputs. `None` if it is packed already, has no header, or is too short.
pub fn pack(file: &[u8], threat_inputs: usize) -> Option<Vec<u8>> {
    if !file.starts_with(b"FRKN") || is_packed(file) {
        return None;
    }
    let (header, weights) = file.split_at_checked(HEADER)?;
    let (squares, fed) = sizes(header);
    let (squares, weights) = weights.split_at_checked(2 * squares)?;
    let (threats, rest) = weights.split_at_checked(threat_inputs * fed)?;

    let mut out = header.to_vec();
    out[PACKED] = 1;
    let mut large = Vec::new();
    for &pair in squares.as_chunks::<2>().0 {
        let small = i8::try_from(i16::from_le_bytes(pair)).unwrap_or(LARGE);
        out.push(small as u8);
        if small == LARGE {
            large.push(pair);
        }
    }
    out.extend_from_slice(&(large.len() as u32).to_le_bytes());
    out.extend_from_slice(large.as_flattened());

    let inputs: Vec<&[u8]> = threats.chunks(fed).collect();
    let size = |&weight: &u8| (weight as i8).unsigned_abs();
    let divisors: Vec<u8> = inputs
        .iter()
        .map(|weights| weights.iter().map(size).fold(0, common_divisor))
        .collect();
    out.extend_from_slice(&(inputs.len() as u32).to_le_bytes());
    out.extend_from_slice(&divisors);
    for input in by_divisor(&divisors) {
        let divisor = i16::from(divisors[input]);
        let quotients = inputs[input]
            .iter()
            .map(|&weight| i16::from(weight as i8) / divisor);
        out.extend(quotients.map(|quotient| quotient as u8));
    }
    out.extend_from_slice(rest);
    Some(out)
}

/// The network file that was packed as `file`; `None` if one of the first four
/// parts is not whole. The last is taken as it comes, as only the network's
/// loader knows how long it must be.
pub fn unpack(file: &[u8]) -> Option<Vec<u8>> {
    let (header, mut left) = file.split_at_checked(HEADER)?;
    let mut take = |length: usize| {
        let (taken, rest) = left.split_at_checked(length)?;
        left = rest;
        Some(taken)
    };
    let count = |bytes: &[u8]| Some(u32::from_le_bytes(bytes.try_into().ok()?) as usize);
    let (squares, fed) = sizes(header);
    let small = take(squares)?;
    let large = count(take(4)?)?;
    let mut large = take(2 * large)?.as_chunks::<2>().0.iter();
    let threat_inputs = count(take(4)?)?;
    let divisors = take(threat_inputs)?;

    let mut out = header.to_vec();
    out[PACKED] = 0;
    for &byte in small {
        let weight = byte as i8;
        let pair = match weight {
            LARGE => *large.next()?,
            _ => i16::from(weight).to_le_bytes(),
        };
        out.extend_from_slice(&pair);
    }
    let start = out.len();
    out.resize(start + threat_inputs * fed, 0);
    for input in by_divisor(divisors) {
        let weights = &mut out[start + input * fed..][..fed];
        for (weight, quotient) in weights.iter_mut().zip(take(fed)?) {
            // The product is the weight, which fits one byte.
            *weight = quotient.wrapping_mul(divisors[input]);
        }
    }
    out.extend_from_slice(left);
    Some(out)
}

/// The greatest common divisor by Euclid's algorithm; that of 0 and `b` is
/// `b`.
fn common_divisor(mut a: u8, mut b: u8) -> u8 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A network file of 1 input bucket and 4 hidden units of which 2 are
    /// fed by 5 threat inputs, `extreme` its first piece-square weights.
    fn file(extreme: &[i16], threats: [[i8; 2]; 5]) -> Vec<u8> {
        let mut file = vec![0; HEADER];
        file[..4].copy_from_slice(b"FRKN");
        (file[6], file[42], file[56]) = (1, 4, 2);
        for index in 0..768 * 4 {
            let weight = extreme
                .get(index)
                .copied()
                .unwrap_or(index as i16 % 100 - 50);
            file.extend_from_slice(&weight.to_le_bytes());
        }
        file.extend(threats.as_flattened().iter().map(|&weight| weight as u8));
        file.extend_from_slice(b"the rest");
        file
    }

    #[test]
    fn unpacking_undoes_packing() {
        let extreme = [i16::MIN, -505, -129, -128, -127, 0, 127, 128, 505, i16::MAX];
        let plain = file(
            &extreme,
            [[12, -18], [1, 0], [0, 0], [-128, 64], [-127, 127]],
        );
        let packed = pack(&plain, 5).unwrap();
        assert!(is_packed(&packed) && !is_packed(&plain));
        assert_eq!(unpack(&packed).unwrap(), plain);
        // Seven weights beyond ±127, then the threats: divisors 6, 1, 0, 64
        // and 127, and the quotients in the order of the divisors.
        let after = &packed[HEADER + 768 * 4..];
        assert_eq!(after[..6], [7, 0, 0, 0, 0, 128]);
        let threats = &after[4 + 2 * 7..];
        assert_eq!(threats[..9], [5, 0, 0, 0, 6, 1, 0, 64, 127]);
        assert_eq!(
            threats[9..17],
            [1, 0, 2, -3, -2, 1, -1, 1].map(|q: i8| q as u8)
        );
        assert_eq!(&threats[17..], b"the rest");
        // Once is enough, and a file without a header is none of ours.
        assert_eq!(pack(&packed, 5), None);
        assert_eq!(pack(&plain[HEADER..], 5), None);
    }

    #[test]
    fn networks_without_threat_inputs_pack_too() {
        let mut plain = file(&[], [[0; 2]; 5]);
        plain[56] = 0;
        let packed = pack(&plain, 0).unwrap();
        assert_eq!(unpack(&packed).unwrap(), plain);
    }

    #[test]
    fn a_file_cut_short_does_not_unpack() {
        let plain = file(&[300, -300], [[2, 4], [3, 9], [0, 0], [5, 5], [7, 0]]);
        let packed = pack(&plain, 5).unwrap();
        let rest = packed.len() - b"the rest".len();
        for length in (0..rest).rev().take(40).chain([0, HEADER, HEADER + 100]) {
            assert_eq!(unpack(&packed[..length]), None, "{length}");
        }
        assert!(unpack(&packed[..rest]).is_some());
        assert_eq!(pack(&plain[..HEADER + 100], 5), None);
        assert_eq!(pack(&plain[..HEADER + 2 * 768 * 4 + 9], 5), None);
    }
}
