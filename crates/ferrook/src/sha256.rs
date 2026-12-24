// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! SHA-256 (NIST, FIPS 180-4), with which the build script checks that a
//! network it did not find beside it is the right one.

/// The square roots of the first 8 primes, their first 32 bits after the
/// point: the state before the first block.
const START: [u32; 8] = fractions(2);
/// The same of the cube roots of the first 64 primes: one number per round.
const ROUNDS: [u32; 64] = fractions(3);

/// The first 32 bits after the point of the `degree`-th roots of the first
/// `N` primes.
const fn fractions<const N: usize>(degree: u32) -> [u32; N] {
    let mut fractions = [0; N];
    let (mut number, mut found) = (2, 0);
    while found < N {
        let mut divisor = 2;
        while number % divisor != 0 {
            divisor += 1;
        }
        if divisor == number {
            fractions[found] = root(number << (32 * degree), degree) as u32;
            found += 1;
        }
        number += 1;
    }
    fractions
}

/// The `degree`-th root of `number`, rounded down, if it is below 2^40.
const fn root(number: u128, degree: u32) -> u128 {
    let (mut root, mut bit) = (0, 1 << 39);
    while bit > 0 {
        let larger: u128 = root | bit;
        if larger.pow(degree) <= number {
            root = larger;
        }
        bit >>= 1;
    }
    root
}

/// The SHA-256 of `data`, in hexadecimal.
pub fn sha256(data: &[u8]) -> String {
    let mut padded = data.to_vec();
    padded.push(0x80);
    padded.resize(padded.len().next_multiple_of(64), 0);
    if padded.len() - data.len() < 9 {
        padded.resize(padded.len() + 64, 0);
    }
    let end = padded.len() - 8;
    padded[end..].copy_from_slice(&(8 * data.len() as u64).to_be_bytes());

    let mut state = START;
    for block in padded.as_chunks::<64>().0 {
        let mut words = [0; 64];
        for (word, &bytes) in words.iter_mut().zip(block.as_chunks::<4>().0) {
            *word = u32::from_be_bytes(bytes);
        }
        for t in 16..64 {
            let (early, late) = (words[t - 15], words[t - 2]);
            words[t] = u32::wrapping_add(words[t - 16], words[t - 7])
                .wrapping_add(early.rotate_right(7) ^ early.rotate_right(18) ^ (early >> 3))
                .wrapping_add(late.rotate_right(17) ^ late.rotate_right(19) ^ (late >> 10));
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for (word, round) in words.into_iter().zip(ROUNDS) {
            let first = h
                .wrapping_add(e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25))
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add(round)
                .wrapping_add(word);
            let second = (a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22))
                .wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (e, f, g, h) = (d.wrapping_add(first), e, f, g);
            (a, b, c, d) = (first.wrapping_add(second), a, b, c);
        }
        for (old, new) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *old = old.wrapping_add(new);
        }
    }
    state.iter().map(|word| format!("{word:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_build_script_expects_the_right_network() {
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("networks");
        // The crate that Cargo publishes comes without the network.
        if let Ok(network) = std::fs::read(folder.join("default.bin")) {
            let expected = std::fs::read_to_string(folder.join("default.sha256")).unwrap();
            assert_eq!(expected, format!("{}  default.bin\n", sha256(&network)));
        }
    }

    #[test]
    fn the_standards_examples_agree() {
        // The messages of one and of two blocks are the examples that NIST
        // publishes with the standard; the others were hashed with coreutils.
        for (data, hash) in [
            (
                &b"abc"[..],
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
        ] {
            assert_eq!(sha256(data), hash);
        }
    }

    #[test]
    fn every_length_of_the_last_block_is_padded_right() {
        // The hash of the hashes of up to 130 letters, by Python's hashlib.
        let hashes: String = (0..=130)
            .map(|length| sha256(&vec![b'a'; length]))
            .collect();
        assert_eq!(
            sha256(hashes.as_bytes()),
            "5eee4c50e1b5ec4f1a47f34c25ca988850b49da7904f5ab1b3abc5cc0ae66ef9"
        );
    }
}
