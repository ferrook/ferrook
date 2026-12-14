// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! The engine's network file: a 64-byte header, then the weights exactly as
//! bullet saves them in `quantised.bin`. The engine reads it in
//! `crates/ferrook/src/nnue.rs`, which checks every field.
//!
//! The header, all numbers little-endian:
//!
//! | bytes | field |
//! |---|---|
//! | 0–3 | the magic `FRKN` |
//! | 4–5 | the format version, [`VERSION`] |
//! | 6–7 | the number of input buckets |
//! | 8–39 | the bucket layout: a bucket per king square on files a–d, rank 1 first |
//! | 40 | 1 if a side's view is mirrored left to right when its king stands on files e–h |
//! | 41 | reserved, 0 |
//! | 42–43 | the hidden layer's width |
//! | 44–45 | the number of output buckets |
//! | 46–47 | QA |
//! | 48–49 | QB |
//! | 50–51 | SCALE |
//! | 52–63 | reserved, 0 |

/// The format version this trainer writes.
pub const VERSION: u16 = 1;
/// The quantisation of the hidden layer.
pub const QA: i16 = 255;
/// The quantisation of the output weights.
pub const QB: i16 = 64;
/// Centipawns per unit of the network's output, before the sigmoid.
pub const SCALE: i32 = 400;
/// The header's length.
pub const HEADER: usize = 64;

/// The inputs' king buckets: which bucket each king square of files a–d
/// selects (rank 1 first), and whether a side's view is mirrored when its
/// king stands on files e–h. Mirrored layouts are bullet's
/// `ChessBucketsMirrored`; [`Layout::NONE`] is plain `Chess768`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub name: &'static str,
    pub buckets: usize,
    pub squares: [usize; 32],
    pub mirrored: bool,
}

impl Layout {
    /// No buckets: the 768 inputs of every network before 0.3.0.
    pub const NONE: Layout = Layout {
        name: "none",
        buckets: 1,
        squares: [0; 32],
        mirrored: false,
    };

    /// Four buckets for the king on its own first rank, on the a- and
    /// b-files or the c- and d-files, on its second rank, and further up;
    /// files e–h are mirrored onto a–d.
    #[rustfmt::skip]
    pub const KB4: Layout = Layout {
        name: "kb4",
        buckets: 4,
        squares: [
            0, 0, 1, 1,
            2, 2, 2, 2,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
        ],
        mirrored: true,
    };

    pub fn by_name(name: &str) -> Option<Layout> {
        [Layout::NONE, Layout::KB4]
            .into_iter()
            .find(|layout| layout.name == name)
    }

    /// The length of bullet's `quantised.bin` for this layout, a hidden
    /// layer of `hidden` and `outputs` output buckets: every `i16`, padded
    /// to a multiple of 64 bytes.
    pub fn weights_length(&self, hidden: usize, outputs: usize) -> usize {
        let values = 768 * self.buckets * hidden + hidden + outputs * (2 * hidden + 1);
        (2 * values).next_multiple_of(64)
    }

    /// The header for this layout, a hidden layer of `hidden` and `outputs`
    /// output buckets.
    pub fn header(&self, hidden: usize, outputs: usize) -> [u8; HEADER] {
        let mut header = [0u8; HEADER];
        header[0..4].copy_from_slice(b"FRKN");
        header[4..6].copy_from_slice(&VERSION.to_le_bytes());
        header[6..8].copy_from_slice(&(self.buckets as u16).to_le_bytes());
        for (slot, &bucket) in header[8..40].iter_mut().zip(&self.squares) {
            *slot = bucket as u8;
        }
        header[40] = u8::from(self.mirrored);
        header[42..44].copy_from_slice(&(hidden as u16).to_le_bytes());
        header[44..46].copy_from_slice(&(outputs as u16).to_le_bytes());
        header[46..48].copy_from_slice(&(QA as u16).to_le_bytes());
        header[48..50].copy_from_slice(&(QB as u16).to_le_bytes());
        header[50..52].copy_from_slice(&(SCALE as u16).to_le_bytes());
        header
    }
}

/// The engine's network: `weights`, bullet's `quantised.bin`, after the
/// header. Refuses weights of the wrong length for the layout and width.
pub fn pack(
    layout: &Layout,
    hidden: usize,
    outputs: usize,
    weights: &[u8],
) -> Result<Vec<u8>, String> {
    let length = layout.weights_length(hidden, outputs);
    if weights.len() != length {
        return Err(format!(
            "weights of {} bytes, but the {} layout with {hidden} hidden and {outputs} outputs needs {length}",
            weights.len(),
            layout.name
        ));
    }
    let mut file = layout.header(hidden, outputs).to_vec();
    file.extend_from_slice(weights);
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layouts_are_consistent() {
        for layout in [Layout::NONE, Layout::KB4] {
            let used = layout.squares.iter().max().unwrap() + 1;
            assert_eq!(used, layout.buckets, "{}", layout.name);
            for bucket in 0..layout.buckets {
                assert!(layout.squares.contains(&bucket), "{}", layout.name);
            }
        }
    }

    #[test]
    fn the_header_holds_every_field() {
        let header = Layout::KB4.header(512, 8);
        assert_eq!(&header[0..4], b"FRKN");
        assert_eq!(u16::from_le_bytes([header[4], header[5]]), VERSION);
        assert_eq!(u16::from_le_bytes([header[6], header[7]]), 4);
        assert_eq!(&header[8..12], &[0, 0, 1, 1]);
        assert_eq!(&header[12..16], &[2, 2, 2, 2]);
        assert!(header[16..40].iter().all(|&bucket| bucket == 3));
        assert_eq!(header[40], 1);
        assert_eq!(u16::from_le_bytes([header[42], header[43]]), 512);
        assert_eq!(u16::from_le_bytes([header[44], header[45]]), 8);
        assert_eq!(u16::from_le_bytes([header[46], header[47]]), 255);
        assert_eq!(u16::from_le_bytes([header[48], header[49]]), 64);
        assert_eq!(u16::from_le_bytes([header[50], header[51]]), 400);
        assert!(header[52..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn packing_checks_the_length() {
        // The 0.1 networks: 768 x 512, 789,568 bytes with bullet's padding.
        assert_eq!(Layout::NONE.weights_length(512, 1), 789_568);
        let weights = vec![0u8; Layout::NONE.weights_length(512, 1)];
        let file = pack(&Layout::NONE, 512, 1, &weights).unwrap();
        assert_eq!(file.len(), HEADER + weights.len());
        assert!(pack(&Layout::KB4, 512, 1, &weights).is_err());
        assert!(pack(&Layout::NONE, 512, 8, &weights).is_err());
        // fast-kb4-001: four buckets, one output, 3,148,928 bytes packed.
        assert_eq!(HEADER + Layout::KB4.weights_length(512, 1), 3_148_928);
    }
}
