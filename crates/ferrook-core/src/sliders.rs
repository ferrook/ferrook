// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

// Slider geometry and the magic numbers, on plain integers (square numbers
// 0..64, occupancies as u64). Shared with build.rs, which includes this file
// to build the magic attack table; so no `crate::` paths and no inner
// attributes here.

/// The directions a rook moves in, as (files, ranks) per step.
pub const ROOK_DIRECTIONS: [(i8, i8); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];

/// The directions a bishop moves in, as (files, ranks) per step.
pub const BISHOP_DIRECTIONS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, -1), (-1, 1)];

/// The rook magic numbers, found by `magic::find_magics(magic::SEED)`.
#[rustfmt::skip]
pub const ROOK_MAGICS: [u64; 64] = [
    0x0080_0020_8040_0013, 0x0140_2000_9000_4001, 0x1100_1102_2000_4009, 0x8200_0410_0A00_4020,
    0x0280_0208_0004_0080, 0x0500_080A_0400_1300, 0x0880_2200_0900_0080, 0x4600_0401_8440_210A,
    0x0201_8000_4001_6085, 0x8004_4008_4020_1000, 0x0008_8020_0210_0086, 0x0009_0020_0810_0100,
    0x0005_0010_4408_0100, 0x49A6_8004_001E_0080, 0x0102_800A_0080_0100, 0x0002_0008_4081_0412,
    0x8180_0240_0020_0140, 0x0310_0040_4010_2000, 0x0203_1300_2001_0044, 0x0809_0B00_2100_9000,
    0x2040_8080_0400_0800, 0x000C_8080_0200_0400, 0x0006_0400_0802_0110, 0x080C_0200_0849_0084,
    0x0840_0048_8008_8020, 0x000C_2082_0042_0100, 0x0000_2000_8080_1000, 0x2240_0800_8010_0081,
    0x1100_0400_8080_0800, 0x8154_0080_8002_0004, 0x4028_1004_0001_8208, 0x1801_0402_0000_8041,
    0x0181_2040_1380_0185, 0x0000_8020_0080_4000, 0x3210_0024_0020_0800, 0x0000_5000_8280_0804,
    0x0308_8004_0080_0800, 0x0034_0200_8080_0400, 0x2004_0201_0400_0890, 0x6400_0904_8200_0A4C,
    0x8080_0020_0040_4001, 0x4040_0080_2000_8040, 0x4009_0020_0011_0040, 0x00C1_0410_0009_0020,
    0x0441_0088_0205_0010, 0x0000_0400_0200_8080, 0x0000_0102_0804_0090, 0x0000_3308_8342_0004,
    0x0049_4000_6680_0080, 0x0420_0040_1000_20C0, 0x2040_1000_2000_8880, 0x0205_9120_0842_0200,
    0x04F9_0800_D005_0100, 0x0006_0054_1008_1200, 0x00C2_2708_0A10_5400, 0x0308_0044_0081_0200,
    0x6482_0010_2642_8502, 0x4100_201A_0041_0082, 0x8624_4108_9020_0101, 0x9002_0060_4013_0A1A,
    0xC101_0002_0410_0801, 0x0902_0018_2304_100A, 0x0024_1008_8801_5204, 0x4008_0100_2400_5082,
];

/// The bishop magic numbers, found by `magic::find_magics(magic::SEED)`.
#[rustfmt::skip]
pub const BISHOP_MAGICS: [u64; 64] = [
    0x1420_6C04_1284_0010, 0x0090_4400_8082_0000, 0x0008_0800_5090_0006, 0xB214_4100_2040_2000,
    0x106E_0A10_0C01_2241, 0x0102_0242_2084_0001, 0x0081_0088_200A_8018, 0x0000_8448_1090_0800,
    0x0142_4030_0202_5241, 0x1000_0208_2104_0088, 0x0608_2208_0040_8048, 0x2000_0444_0088_0054,
    0x0904_0202_1001_0000, 0x0080_0828_0410_1480, 0x001B_108C_1008_0520, 0x1000_0108_4822_0814,
    0x000A_2240_0808_0080, 0x0A02_9020_4802_0080, 0x4038_0C01_0801_0010, 0x0062_0090_4012_4000,
    0x0080_885C_00A0_0100, 0x8001_0406_0041_0408, 0x0060_4400_8208_2040, 0x0041_8069_4078_0801,
    0xA008_0589_4820_0804, 0x1012_2040_1808_1090, 0xD042_1200_2104_0400, 0x0001_0040_2400_4200,
    0x2001_0010_8500_4001, 0x5810_0082_4108_0104, 0x6004_0300_040C_8200, 0x0012_1082_2A00_4101,
    0x0002_2020_C891_0200, 0x0001_0802_0009_1008, 0x8106_0650_0001_0100, 0x1229_2008_0009_0104,
    0x0440_0102_0001_0808, 0x0108_1001_4101_8800, 0x0004_0086_2600_8808, 0x7002_0210_4102_0440,
    0x0004_1002_1282_8800, 0x0000_8090_9800_3048, 0x0200_9018_0408_4800, 0x4000_0202_1200_2402,
    0x0080_2004_1400_1844, 0x0020_4230_4200_4041, 0x0084_0408_1205_0042, 0x0C84_0082_0840_8200,
    0x4104_00E8_0848_0000, 0x0000_4400_A808_0204, 0xA020_8100_8864_0424, 0x2000_0040_8404_0004,
    0x0000_2010_2028_8000, 0x2260_4184_0860_8000, 0x0AC0_4264_4102_0000, 0x0008_0208_120A_2201,
    0x1101_3208_0422_1851, 0x4000_8041_0401_2042, 0x0100_0012_8408_8800, 0x00C0_0000_2042_0220,
    0x8010_0800_04A0_8200, 0x0100_1188_02A8_8200, 0x1020_4202_0802_0084, 0x0008_0150_0091_0500,
];

/// The square one step of `(files, ranks)` away from `square`, or `None`
/// off the board.
pub const fn offset(square: u8, (files, ranks): (i8, i8)) -> Option<u8> {
    let file = (square & 7) as i8 + files;
    let rank = (square >> 3) as i8 + ranks;
    // A negative value becomes at least 128 as a u8, so one comparison
    // checks both bounds.
    if (file as u8) < 8 && (rank as u8) < 8 {
        Some((rank * 8 + file) as u8)
    } else {
        None
    }
}

/// The squares reached from `square` by repeating one step, up to the edge
/// or the first square in `occupied`, whichever comes first; the stopping
/// square is included.
pub const fn ray(square: u8, step: (i8, i8), occupied: u64) -> u64 {
    let mut reached = 0;
    let mut current = square;
    while let Some(next) = offset(current, step) {
        reached |= 1 << next;
        if occupied & (1 << next) != 0 {
            break;
        }
        current = next;
    }
    reached
}

/// A slider's attacks found by walking each ray square by square: the slow,
/// plainly correct reference for the magic lookups.
pub const fn ray_attacks(square: u8, occupied: u64, directions: &[(i8, i8); 4]) -> u64 {
    let mut attacks = 0;
    let mut i = 0;
    while i < 4 {
        attacks |= ray(square, directions[i], occupied);
        i += 1;
    }
    attacks
}

/// The squares whose occupancy decides a slider's attacks from `square`:
/// its empty-board rays, each without its last square, since a piece there
/// hides nothing behind it.
pub const fn relevant_mask(square: u8, directions: &[(i8, i8); 4]) -> u64 {
    let mut mask = 0;
    let mut i = 0;
    while i < 4 {
        let mut current = square;
        while let Some(next) = offset(current, directions[i]) {
            if offset(next, directions[i]).is_none() {
                break;
            }
            mask |= 1 << next;
            current = next;
        }
        i += 1;
    }
    mask
}

/// Where one square's attacks live in the shared table: its relevant mask,
/// magic number, shift and the start of its slice.
#[derive(Clone, Copy)]
pub struct MagicEntry {
    pub mask: u64,
    pub magic: u64,
    pub shift: u32,
    pub offset: usize,
}

impl MagicEntry {
    /// The table index of the attacks for `occupied`, by magic
    /// multiplication.
    // Used by build.rs and the tests, and by the library unless BMI2 is on.
    #[allow(dead_code)]
    pub const fn index(&self, occupied: u64) -> usize {
        let hash = (occupied & self.mask).wrapping_mul(self.magic) >> self.shift;
        self.offset + hash as usize
    }

    /// The table index of the attacks for `occupied` in the table laid out
    /// for PEXT, computed here in software.
    // Used by build.rs and the tests; the library uses the instruction.
    #[allow(dead_code)]
    pub const fn pext_index(&self, occupied: u64) -> usize {
        self.offset + pext(occupied, self.mask) as usize
    }
}

/// Parallel bit extract, as the BMI2 instruction PEXT does it: the bits of
/// `value` at the positions of `mask`'s set bits, packed into the low bits in
/// the same order. On a mask's subsets it is a bijection onto
/// `0..2^popcount(mask)`, so a table indexed by it has no collisions (CPW,
/// "BMI2").
// Used by build.rs and the tests; the library uses the instruction.
#[allow(dead_code)]
pub const fn pext(value: u64, mask: u64) -> u64 {
    let mut packed = 0;
    let mut next_bit = 1;
    let mut remaining = mask;
    while remaining != 0 {
        let lowest = remaining.isolate_lowest_one();
        if value & lowest != 0 {
            packed |= next_bit;
        }
        next_bit <<= 1;
        remaining &= remaining - 1;
    }
    packed
}

/// The squares' entries, with slices laid out one after another from
/// `start`, each as long as its mask has subsets.
pub const fn magic_entries(
    directions: &[(i8, i8); 4],
    magics: &[u64; 64],
    start: usize,
) -> [MagicEntry; 64] {
    let unused = MagicEntry {
        mask: 0,
        magic: 0,
        shift: 0,
        offset: 0,
    };
    let mut entries = [unused; 64];
    let mut offset = start;
    let mut square = 0;
    while square < 64 {
        let mask = relevant_mask(square as u8, directions);
        entries[square] = MagicEntry {
            mask,
            magic: magics[square],
            shift: 64 - mask.count_ones(),
            offset,
        };
        offset += 1 << mask.count_ones();
        square += 1;
    }
    entries
}

/// The number of table entries for one kind of slider.
pub const fn table_size(directions: &[(i8, i8); 4]) -> usize {
    let mut size = 0;
    let mut square = 0;
    while square < 64 {
        size += 1 << relevant_mask(square, directions).count_ones();
        square += 1;
    }
    size
}

pub const ROOK_TABLE_SIZE: usize = table_size(&ROOK_DIRECTIONS);
pub const BISHOP_TABLE_SIZE: usize = table_size(&BISHOP_DIRECTIONS);
/// Rooks first, then bishops.
pub const TABLE_SIZE: usize = ROOK_TABLE_SIZE + BISHOP_TABLE_SIZE;
pub const ROOK_ENTRIES: [MagicEntry; 64] = magic_entries(&ROOK_DIRECTIONS, &ROOK_MAGICS, 0);
pub const BISHOP_ENTRIES: [MagicEntry; 64] =
    magic_entries(&BISHOP_DIRECTIONS, &BISHOP_MAGICS, ROOK_TABLE_SIZE);
