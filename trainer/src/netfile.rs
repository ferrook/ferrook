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
//! | 41 | [`THREATS_INT8`] if threat and pawn-pair inputs follow the bucketed ones; 0 otherwise |
//! | 42–43 | the hidden layer's width |
//! | 44–45 | the number of output buckets |
//! | 46–47 | QA |
//! | 48–49 | QB |
//! | 50–51 | SCALE |
//! | 52–55 | in format 2, the widths of each stack's two dense layers; 0 otherwise |
//! | 56–57 | the hidden units a side's threat inputs feed, the first of its layer, when fewer than all; 0 otherwise |
//! | 58 | what each stack's layers read: 1 for [`Stacks::dual`], plus 2 for [`Stacks::skip`]; 0 otherwise |
//! | 59 | how many more sets of the buckets there are than one: see [`Layout::sets`] |
//! | 60 | 1 in the form in which the engine's source holds the built-in network (`pack --small`, `crates/ferrook/src/packed.rs`), 0 in a network file |
//! | 61 | 1 if the threat and pawn-pair weights stand at twice QA, as `finish` writes those of networks with stacks; 0 if at QA |
//! | 62–63 | reserved, 0 |

/// The threat and pawn-pair inputs' columns, after the bucketed ones, in a
/// network that has them (`train --threats`; header byte 41 is
/// [`THREATS_INT8`]): int8, one byte a weight.
pub const THREAT_COLUMNS: usize = ferrook_core::threats::THREATS + ferrook_core::threats::PAIRS;

/// Header byte 41 of a network with threat inputs whose columns are int8.
pub const THREATS_INT8: u8 = 2;

/// The format version this trainer writes for networks with one output
/// layer per output bucket.
pub const VERSION: u16 = 1;
/// The format version for networks with a stack of dense layers per output
/// bucket (`--stacks`), described at bytes 52–55 and 58 of the header.
pub const VERSION_STACKS: u16 = 2;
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
    /// How many sets the buckets come in, one after the other; `squares`
    /// names the first one's. What a side's opponent has left tells which of
    /// them the side uses. Of two, the second is for a side whose opponent has
    /// a queen; of three, the first is for a side whose opponent has neither
    /// queen nor rook, the second for one whose opponent has a rook, but no
    /// queen, and the third for one whose opponent has a queen.
    pub sets: usize,
}

/// Which of a layout's `sets` a side uses whose opponent has a queen left, or
/// a rook (see [`Layout::sets`]).
#[allow(dead_code)] // `pack` never asks.
pub fn set_against(sets: usize, queen: bool, rook: bool) -> usize {
    match sets {
        1 => 0,
        2 => usize::from(queen),
        _ if queen => 2,
        _ => usize::from(rook),
    }
}

impl Layout {
    /// No buckets: the 768 inputs of every network before 0.3.0.
    pub const NONE: Layout = Layout {
        name: "none",
        buckets: 1,
        squares: [0; 32],
        mirrored: false,
        sets: 1,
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
        sets: 1,
    };

    /// Eight buckets, by how often kings stand where (in Lc0's games of
    /// early 2025, mirrored: 32% on b1, 4 to 11% on each other square of the
    /// first rank, 21% on the second, 11% on the third, 16% further up).
    #[rustfmt::skip]
    pub const KB8: Layout = Layout {
        name: "kb8",
        buckets: 8,
        squares: [
            0, 1, 2, 3,
            4, 4, 5, 5,
            6, 6, 6, 6,
            7, 7, 7, 7,
            7, 7, 7, 7,
            7, 7, 7, 7,
            7, 7, 7, 7,
            7, 7, 7, 7,
        ],
        mirrored: true,
        sets: 1,
    };

    /// Twelve buckets, in PlentyChess's layout (the M7 clean-room report on
    /// networks): every square of the first two ranks has its own.
    #[rustfmt::skip]
    pub const KB12: Layout = Layout {
        name: "kb12",
        buckets: 12,
        squares: [
             0,  1,  2,  3,
             4,  5,  6,  7,
             8,  8,  9,  9,
            10, 10, 10, 10,
            11, 11, 11, 11,
            11, 11, 11, 11,
            11, 11, 11, 11,
            11, 11, 11, 11,
        ],
        mirrored: true,
        sets: 1,
    };

    /// Thirty-two buckets: every square has its own.
    #[rustfmt::skip]
    pub const KB32: Layout = Layout {
        name: "kb32",
        buckets: 32,
        squares: [
             0,  1,  2,  3,
             4,  5,  6,  7,
             8,  9, 10, 11,
            12, 13, 14, 15,
            16, 17, 18, 19,
            20, 21, 22, 23,
            24, 25, 26, 27,
            28, 29, 30, 31,
        ],
        mirrored: true,
        sets: 1,
    };

    /// The twelve of [`Layout::KB12`] twice: for a side whose opponent has
    /// no queen, and for one whose opponent has (as in Stockfish, by the M7
    /// clean-room report on networks).
    pub const KB12Q: Layout = Layout {
        name: "kb12q",
        buckets: 24,
        sets: 2,
        ..Layout::KB12
    };

    /// The thirty-two of [`Layout::KB32`] three times, by the heaviest piece
    /// that the opponent has left. A third set is Stockfish's idea (SFNNv19,
    /// commit ff7cee42); its lowest one asks that neither side has a queen or
    /// a rook left, this one only that the opponent has none.
    pub const KB32H: Layout = Layout {
        name: "kb32h",
        buckets: 96,
        sets: 3,
        ..Layout::KB32
    };

    /// Every layout, for the command line.
    pub const ALL: [Layout; 7] = [
        Layout::NONE,
        Layout::KB4,
        Layout::KB8,
        Layout::KB12,
        Layout::KB32,
        Layout::KB12Q,
        Layout::KB32H,
    ];

    pub fn by_name(name: &str) -> Option<Layout> {
        Layout::ALL.into_iter().find(|layout| layout.name == name)
    }

    /// The length of bullet's `quantised.bin` for this layout, a hidden
    /// layer of `hidden`, `outputs` output buckets, if given such `stacks`,
    /// and if given threat inputs feeding that many hidden units: the accumulator's `i16`s (and int8 threat weights), then
    /// either the output layers' `i16`s or the stacks' int8 weights and
    /// int32 biases, padded to a multiple of 64 bytes.
    pub fn weights_length(
        &self,
        hidden: usize,
        outputs: usize,
        stacks: Option<Stacks>,
        threats: Option<usize>,
    ) -> usize {
        let threat_bytes = threats.map_or(0, |width| THREAT_COLUMNS * width);
        let accumulator = 2 * (768 * self.buckets * hidden + hidden) + threat_bytes;
        let rest = match stacks {
            None => 2 * outputs * (2 * hidden + 1),
            Some(stacks) => {
                let layers = [
                    (hidden, stacks.first),
                    (stacks.second_inputs(), stacks.second),
                    (stacks.output_inputs(), 1),
                ];
                // An int8 weight for each input and an int32 bias.
                let bytes = layers.map(|(inputs, neurons)| neurons * (inputs + 4));
                outputs * bytes.iter().sum::<usize>()
            }
        };
        (accumulator + rest).next_multiple_of(64)
    }

    /// The header for this layout, a hidden layer of `hidden`, `outputs`
    /// output buckets, if given such `stacks`, and if given threat inputs
    /// feeding that many hidden units.
    pub fn header(
        &self,
        hidden: usize,
        outputs: usize,
        stacks: Option<Stacks>,
        threats: Option<usize>,
    ) -> [u8; HEADER] {
        let mut header = [0u8; HEADER];
        header[0..4].copy_from_slice(b"FRKN");
        let version = if stacks.is_some() {
            VERSION_STACKS
        } else {
            VERSION
        };
        header[4..6].copy_from_slice(&version.to_le_bytes());
        if let Some(stacks) = stacks {
            header[52..54].copy_from_slice(&(stacks.first as u16).to_le_bytes());
            header[54..56].copy_from_slice(&(stacks.second as u16).to_le_bytes());
            header[58] = u8::from(stacks.dual) + 2 * u8::from(stacks.skip);
        }
        header[6..8].copy_from_slice(&(self.buckets as u16).to_le_bytes());
        for (slot, &bucket) in header[8..40].iter_mut().zip(&self.squares) {
            *slot = bucket as u8;
        }
        header[40] = u8::from(self.mirrored);
        header[59] = self.sets as u8 - 1;
        header[41] = if threats.is_some() { THREATS_INT8 } else { 0 };
        if let Some(width) = threats
            && width < hidden
        {
            header[56..58].copy_from_slice(&(width as u16).to_le_bytes());
        }
        header[42..44].copy_from_slice(&(hidden as u16).to_le_bytes());
        header[44..46].copy_from_slice(&(outputs as u16).to_le_bytes());
        header[46..48].copy_from_slice(&(QA as u16).to_le_bytes());
        header[48..50].copy_from_slice(&(QB as u16).to_le_bytes());
        header[50..52].copy_from_slice(&(SCALE as u16).to_le_bytes());
        header
    }
}

/// The small dense layers after the hidden layer, a stack of them for each
/// output bucket: how many neurons the two have, and what each layer reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Stacks {
    pub first: usize,
    pub second: usize,
    /// Whether the second layer reads each neuron of the first twice, its
    /// value and its square, both clipped to [0, 1], instead of the square
    /// of its clipped value (`--dual`).
    pub dual: bool,
    /// Whether the output reads what the second layer reads, too (`--skip`).
    pub skip: bool,
}

impl Stacks {
    /// How many values the second layer reads.
    pub fn second_inputs(self) -> usize {
        self.first << usize::from(self.dual)
    }

    /// How many values the output reads.
    pub fn output_inputs(self) -> usize {
        let skipping = if self.skip { self.second_inputs() } else { 0 };
        self.second + skipping
    }
}

/// The widths of a network's stacks, written `<first>x<second>` as in
/// `--stacks 16x32`: each from 1 to 64, the engine's limits.
pub fn parse_stacks(value: &str) -> Result<Stacks, String> {
    let bad = || format!("--stacks cannot be {value}: give two widths from 1 to 64, as 16x32");
    let (first, second) = value.split_once('x').ok_or_else(bad)?;
    let width = |text: &str| text.parse::<usize>().ok().filter(|w| (1..=64).contains(w));
    Ok(Stacks {
        first: width(first).ok_or_else(bad)?,
        second: width(second).ok_or_else(bad)?,
        ..Stacks::default()
    })
}

/// The engine's network: `weights`, bullet's `quantised.bin`, after the
/// header. Refuses weights of the wrong length for the layout and width.
pub fn pack(
    layout: &Layout,
    hidden: usize,
    outputs: usize,
    stacks: Option<Stacks>,
    threats: Option<usize>,
    weights: &[u8],
) -> Result<Vec<u8>, String> {
    let length = layout.weights_length(hidden, outputs, stacks, threats);
    if weights.len() != length {
        return Err(format!(
            "weights of {} bytes, but the {} layout with {hidden} hidden and {outputs} outputs needs {length}",
            weights.len(),
            layout.name
        ));
    }
    let mut file = layout.header(hidden, outputs, stacks, threats).to_vec();
    file.extend_from_slice(weights);
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threat_weights_take_one_byte_each() {
        // 4 buckets, 512 wide, 8 output buckets: two bytes for each bucketed
        // weight and bias and each output value, one for each threat weight;
        // the header marks the int8 threat columns.
        let length = Layout::KB4.weights_length(512, 8, None, Some(512));
        let bytes = 2 * (3072 * 512 + 512) + THREAT_COLUMNS * 512 + 2 * 8 * (2 * 512 + 1);
        assert_eq!(length, bytes.next_multiple_of(64));
        assert_eq!(
            Layout::KB4.header(512, 8, None, Some(512))[41],
            THREATS_INT8
        );
        assert_eq!(Layout::KB4.header(512, 8, None, None)[41], 0);
    }

    #[test]
    fn a_narrow_threat_block_is_in_the_header() {
        // Threats feeding the first 128 of 512 units: 128 int8 weights a
        // threat column, and the width at bytes 56-57; a block of full width
        // leaves them 0, as in every earlier file.
        let length = Layout::KB4.weights_length(512, 8, None, Some(128));
        let bytes = 2 * (3072 * 512 + 512) + THREAT_COLUMNS * 128 + 2 * 8 * (2 * 512 + 1);
        assert_eq!(length, bytes.next_multiple_of(64));
        let header = Layout::KB4.header(512, 8, None, Some(128));
        assert_eq!(header[41], THREATS_INT8);
        assert_eq!(&header[56..58], &[128, 0]);
        assert_eq!(
            &Layout::KB4.header(512, 8, None, Some(512))[56..58],
            &[0, 0]
        );
    }

    #[test]
    fn the_layouts_are_consistent() {
        for layout in Layout::ALL {
            let used = layout.squares.iter().max().unwrap() + 1;
            assert_eq!(layout.sets * used, layout.buckets, "{}", layout.name);
            assert!((1..=3).contains(&layout.sets), "{}", layout.name);
            for bucket in 0..used {
                assert!(layout.squares.contains(&bucket), "{}", layout.name);
            }
        }
    }

    #[test]
    fn the_header_holds_every_field() {
        let header = Layout::KB4.header(512, 8, None, None);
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
        assert_eq!(Layout::NONE.weights_length(512, 1, None, None), 789_568);
        let weights = vec![0u8; Layout::NONE.weights_length(512, 1, None, None)];
        let file = pack(&Layout::NONE, 512, 1, None, None, &weights).unwrap();
        assert_eq!(file.len(), HEADER + weights.len());
        assert!(pack(&Layout::KB4, 512, 1, None, None, &weights).is_err());
        assert!(pack(&Layout::NONE, 512, 8, None, None, &weights).is_err());
        // fast-kb4-001: four buckets, one output, 3,148,928 bytes packed.
        assert_eq!(
            HEADER + Layout::KB4.weights_length(512, 1, None, None),
            3_148_928
        );
        // A stacks header: format 2 and the two widths.
        let plain = parse_stacks("16x32").unwrap();
        let stacked = Layout::KB4.header(512, 8, Some(plain), None);
        assert_eq!(u16::from_le_bytes([stacked[4], stacked[5]]), VERSION_STACKS);
        assert_eq!(&stacked[52..59], &[16, 0, 32, 0, 0, 0, 0]);
        // What the later layers read: two more bytes of weights a neuron of
        // the first layer, for each of the second's, and one or two for the
        // output.
        let length = |dual, skip| {
            let stacks = Stacks {
                dual,
                skip,
                ..plain
            };
            let header = Layout::KB4.header(512, 8, Some(stacks), None);
            assert_eq!(header[58], u8::from(dual) + 2 * u8::from(skip));
            Layout::KB4.weights_length(512, 8, Some(stacks), None)
        };
        let least = length(false, false);
        assert_eq!(length(true, false), least + 8 * 16 * 32);
        assert_eq!(length(false, true), least + 8 * 16);
        assert_eq!(length(true, true), least + 8 * (16 * 32 + 32));
        assert!(parse_stacks("16").is_err() && parse_stacks("0x32").is_err());
        assert!(parse_stacks("16x65").is_err() && parse_stacks("ax32").is_err());
    }
}
