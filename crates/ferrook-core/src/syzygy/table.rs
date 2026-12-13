// The MIT License (MIT)
//
// Copyright (c) 2013-2018 Ronald de Man
// Copyright (c) 2015 basil00
// Copyright (c) 2016-2025 by Jon Dart
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Table files: reading their headers, and decompressing the value stored
//! for one index. A port of `init_table`, `setup_pairs`, `calc_symLen` and
//! `decompress_pairs` in Fathom's `tbprobe.c`, and of the part of
//! `probe_table` that turns a stored DTZ value into plies.
//!
//! A file holds one subtable per side to move that it stores (a WDL file
//! usually both, a DTZ file one) and, with pawns, per file group of the
//! leading pawn. Each subtable's values are compressed by pairing: the
//! values are rewritten as symbols, each standing for one value or for a
//! pair of earlier symbols, and the symbols are coded with a canonical
//! Huffman code in blocks of `2^block_size` bytes. The header gives, per
//! subtable:
//! - the encoding of the pieces (see [`super::encode`]);
//! - the code: its shortest and longest lengths, and for each length the
//!   first symbol (`offsets`), from which `base` is computed;
//! - the symbols: three bytes each, two 12-bit numbers that are either a
//!   value and the marker 0xFFF, or the two symbols of a pair.
//!
//! Then come, per subtable, an index table (a 6-byte entry every
//! `2^idx_bits` positions: a block, and an offset into it), a size table
//! (per block, the number of values it holds, less one), and the blocks.

use std::path::Path;

use super::encode::{EncInfo, Layout};
use super::file::Source;

/// The kind of a table file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// Win, draw or loss: `.rtbw`.
    Wdl,
    /// Distance to zeroing the fifty-move counter: `.rtbz`.
    Dtz,
}

impl Kind {
    /// The file name's extension.
    pub const fn suffix(self) -> &'static str {
        match self {
            Kind::Wdl => ".rtbw",
            Kind::Dtz => ".rtbz",
        }
    }

    /// The first four bytes of every file of this kind.
    const fn magic(self) -> u32 {
        match self {
            Kind::Wdl => 0x5d23_e871,
            Kind::Dtz => 0xa50c_66d7,
        }
    }
}

/// The DTZ map to use for each WDL value, from −2 to 2 (Fathom's
/// `WdlToMap`).
const WDL_TO_MAP: [usize; 5] = [1, 3, 0, 2, 0];

/// The flag that says a DTZ table stores wins (4) or losses (8) in plies
/// rather than in moves, for each WDL value (Fathom's `PAFlags`).
const PA_FLAGS: [u8; 5] = [8, 0, 0, 0, 4];

/// Blocks up to this size, with the 8 bytes the decoder may read past
/// them, are decompressed in a buffer on the stack. Every 3- and 4-piece
/// file has blocks of at most 1,024 bytes.
const STACK_BLOCK: usize = 1024 + 8;

/// How many entries of the size table one read fetches.
const SIZE_WINDOW: usize = 32;

/// One table file, ready to probe.
pub(super) struct Table {
    source: Source,
    /// The subtables, at `file + files * side`.
    parts: Vec<Part>,
    /// 1 without pawns, 4 (file groups) with pawns.
    files: usize,
    /// Whether the file stores both sides to move (a WDL file, usually).
    split: bool,
    /// For a DTZ file, per file group (Fathom's `dtzFlags`): bit 0 is the
    /// side to move stored (0 for the side named first), bit 1 says that
    /// stored values go through a map, bits 2 and 3 that wins and losses
    /// are stored in plies rather than moves, bit 4 that the map has 16-bit
    /// entries.
    dtz_flags: [u8; 4],
    /// For a DTZ file, the maps from stored values to distances.
    dtz_map: Box<[u8]>,
    /// For a DTZ file, per file group and map, where the map starts in
    /// `dtz_map`: in bytes for 8-bit maps, in 2-byte units for 16-bit maps.
    dtz_map_idx: [[usize; 4]; 4],
}

/// One subtable: how its index is computed, and its compressed values.
pub(super) struct Part {
    pub enc: EncInfo,
    pairs: Pairs,
}

/// A subtable's compressed values (Fathom's `PairsData`).
enum Pairs {
    /// Every position has the same value, given here as the two bytes a
    /// symbol would hold.
    Constant([u8; 2]),
    /// Values coded in blocks.
    Coded(Box<Coded>),
}

/// The code and the data of a subtable whose values vary.
struct Coded {
    /// Blocks have `2^block_size` bytes.
    block_size: u32,
    /// The index table has an entry every `2^idx_bits` positions.
    idx_bits: u32,
    /// The shortest code length.
    min_len: usize,
    /// For each code length from `min_len` on, its first symbol.
    offsets: Box<[u16]>,
    /// For each code length from `min_len` on, the smallest code of that
    /// length, left-aligned in 64 bits; codes compare as numbers.
    base: Box<[u64]>,
    /// For each symbol, the number of values it stands for, less one.
    sym_len: Box<[u32]>,
    /// For each symbol, its three bytes.
    sym_pat: Box<[u8]>,
    /// The number of entries in the size table.
    num_blocks: u64,
    /// Where the index table, the size table and the blocks start.
    index_table: u64,
    size_table: u64,
    data: u64,
}

/// The sizes, in bytes, of a subtable's index table, size table and
/// blocks.
#[derive(Clone, Copy, Default)]
struct Sizes {
    index: u64,
    size: u64,
    data: u64,
}

impl Table {
    /// Opens the table file at `path` and reads its header, or the whole
    /// file if it has at most `read_whole` bytes. Fathom's `init_table`.
    /// Returns `None` if the file cannot be read or does not look like a
    /// table of this layout and kind.
    pub fn open(path: &Path, layout: &Layout, kind: Kind, read_whole: u64) -> Option<Table> {
        let source = Source::open(path, read_whole).ok()?;
        let mut header = Header {
            source: &source,
            bytes: Vec::new(),
        };
        if header.u32(0)? != kind.magic() {
            return None;
        }
        let split = kind == Kind::Wdl && header.u8(4)? & 0x01 != 0;
        let files = if layout.has_pawns() { 4 } else { 1 };
        let sides = if split { 2 } else { 1 };

        // The encodings: per file group, the order byte or bytes and one
        // byte per piece.
        let mut pos = 5;
        let entry_len = layout.num + 1 + usize::from(layout.has_pawns() && layout.pawns[1] > 0);
        let mut encodings = Vec::with_capacity(files * sides);
        for file in 0..files {
            let bytes = header.get(pos, entry_len)?.to_vec();
            for side in 0..sides {
                encodings.push(EncInfo::new(layout, &bytes, 4 * side as u32, file)?);
            }
            pos += entry_len;
        }
        pos += pos & 1;

        // The codes, per file group and side.
        let mut pairs = Vec::with_capacity(files * sides);
        let mut dtz_flags = [0; 4];
        for file in 0..files {
            for side in 0..sides {
                let (_, positions) = encodings[file * sides + side];
                let (part, sizes, flags) = Pairs::read(&mut header, &mut pos, positions, kind)?;
                if kind == Kind::Dtz {
                    dtz_flags[file] = flags;
                }
                pairs.push((part, sizes));
            }
        }

        // The DTZ maps.
        let mut dtz_map = Box::default();
        let mut dtz_map_idx = [[0; 4]; 4];
        if kind == Kind::Dtz {
            let start = pos;
            for file in 0..files {
                if dtz_flags[file] & 2 == 0 {
                    continue;
                }
                if dtz_flags[file] & 16 == 0 {
                    for map in &mut dtz_map_idx[file] {
                        *map = pos + 1 - start;
                        pos += 1 + usize::from(header.u8(pos)?);
                    }
                } else {
                    pos += pos & 1;
                    for map in &mut dtz_map_idx[file] {
                        *map = (pos + 2 - start) / 2;
                        pos += 2 + 2 * usize::from(header.u16(pos)?);
                    }
                }
            }
            pos += pos & 1;
            dtz_map = header.get(start, pos - start)?.into();
        }

        // Then the index tables, the size tables and the blocks, each in
        // the order of the codes; each subtable's blocks start on a
        // multiple of 64 bytes.
        let mut pos = pos as u64;
        for (part, sizes) in &mut pairs {
            if let Pairs::Coded(coded) = part {
                coded.index_table = pos;
            }
            pos += sizes.index;
        }
        for (part, sizes) in &mut pairs {
            if let Pairs::Coded(coded) = part {
                coded.size_table = pos;
            }
            pos += sizes.size;
        }
        for (part, sizes) in &mut pairs {
            pos = (pos + 0x3f) & !0x3f;
            if let Pairs::Coded(coded) = part {
                coded.data = pos;
            }
            pos += sizes.data;
        }
        if pos > source.len() {
            return None;
        }

        let parts = encodings
            .into_iter()
            .zip(pairs)
            .map(|((enc, _), (pairs, _))| Part { enc, pairs })
            .collect();
        // `parts` is ordered by file group, then side; `part` looks it up.
        Some(Table {
            source,
            parts,
            files,
            split,
            dtz_flags,
            dtz_map,
            dtz_map_idx,
        })
    }

    /// The subtable for file group `file` (0 without pawns) and side to
    /// move `side` (0 for the side named first; always 0 for a DTZ table),
    /// if the file has it.
    pub fn part(&self, file: usize, side: usize) -> Option<&Part> {
        if file >= self.files || side > usize::from(self.split) {
            return None;
        }
        let sides = if self.split { 2 } else { 1 };
        self.parts.get(file * sides + side)
    }

    /// For a DTZ table, the flags of file group `file`.
    pub fn dtz_flags(&self, file: usize) -> u8 {
        self.dtz_flags[file]
    }

    /// The WDL value, from −2 to 2, stored at `idx` in `part`.
    pub fn wdl_value(&self, part: &Part, idx: u64) -> Option<i32> {
        let symbol = part.pairs.decompress(&self.source, idx)?;
        Some(i32::from(symbol[0]) - 2)
    }

    /// The DTZ value stored at `idx` in `part` of file group `file`, for a
    /// position whose WDL value is `wdl`, in plies (rounded, see
    /// [`super::Tablebases::probe_dtz`]). The end of Fathom's
    /// `probe_table`.
    pub fn dtz_value(&self, part: &Part, file: usize, idx: u64, wdl: i32) -> Option<i32> {
        let symbol = part.pairs.decompress(&self.source, idx)?;
        let mut value = usize::from(symbol[0]) + (usize::from(symbol[1] & 0x0f) << 8);
        let wdl_index = usize::try_from(wdl + 2).ok().filter(|&i| i < 5)?;
        let flags = self.dtz_flags[file];
        if flags & 2 != 0 {
            let at = self.dtz_map_idx[file][WDL_TO_MAP[wdl_index]] + value;
            value = if flags & 16 == 0 {
                usize::from(*self.dtz_map.get(at)?)
            } else {
                let bytes = self.dtz_map.get(2 * at..2 * at + 2)?;
                usize::from(u16::from_le_bytes([bytes[0], bytes[1]]))
            };
        }
        let mut value = value as i32;
        if flags & PA_FLAGS[wdl_index] == 0 || wdl & 1 != 0 {
            value *= 2;
        }
        Some(value)
    }
}

/// The start of a file, read as far as parsing its header needs.
struct Header<'a> {
    source: &'a Source,
    bytes: Vec<u8>,
}

impl Header<'_> {
    /// The `len` bytes at `at`, or `None` past the end of the file.
    fn get(&mut self, at: usize, len: usize) -> Option<&[u8]> {
        let end = at.checked_add(len)?;
        if end > self.bytes.len() {
            let file_len = usize::try_from(self.source.len()).unwrap_or(usize::MAX);
            let want = end.max(2 * self.bytes.len()).max(4096).min(file_len);
            if want < end {
                return None;
            }
            let old = self.bytes.len();
            self.bytes.resize(want, 0);
            self.source
                .read_exact_at(&mut self.bytes[old..], old as u64)
                .ok()?;
        }
        Some(&self.bytes[at..end])
    }

    fn u8(&mut self, at: usize) -> Option<u8> {
        Some(self.get(at, 1)?[0])
    }

    fn u16(&mut self, at: usize) -> Option<u16> {
        let bytes = self.get(at, 2)?;
        Some(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn u32(&mut self, at: usize) -> Option<u32> {
        let bytes = self.get(at, 4)?;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }
}

impl Pairs {
    /// Reads the code of a subtable of `positions` positions at `*pos`, and
    /// moves `*pos` past it. Returns the code, the sizes of the subtable's
    /// index table, size table and blocks, and the code's flags byte (for a
    /// DTZ table, its `dtz_flags`). Fathom's `setup_pairs`.
    fn read(
        header: &mut Header,
        pos: &mut usize,
        positions: u64,
        kind: Kind,
    ) -> Option<(Pairs, Sizes, u8)> {
        let at = *pos;
        let flags = header.u8(at)?;
        if flags & 0x80 != 0 {
            let value = match kind {
                Kind::Wdl => header.u8(at + 1)?,
                Kind::Dtz => 0,
            };
            *pos = at + 2;
            return Some((Pairs::Constant([value, 0]), Sizes::default(), flags));
        }

        let head = header.get(at, 10)?;
        let block_size = u32::from(head[1]);
        let idx_bits = u32::from(head[2]);
        let extra_blocks = u64::from(head[3]);
        let real_num_blocks = u64::from(u32::from_le_bytes([head[4], head[5], head[6], head[7]]));
        let max_len = usize::from(head[8]);
        let min_len = usize::from(head[9]);
        // The decoder shifts by up to the longest code length within 64
        // bits and refills 32 bits at a time, so codes may not be longer
        // than 32 bits; blocks are bounded to keep the buffer reasonable.
        if !(1..=max_len).contains(&min_len)
            || max_len > 32
            || !(1..=40).contains(&idx_bits)
            || block_size > 20
        {
            return None;
        }
        let lengths = max_len - min_len + 1;
        let offsets: Box<[u16]> = header
            .get(at + 10, 2 * lengths)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect();
        let num_syms = usize::from(header.u16(at + 10 + 2 * lengths)?);
        if num_syms >= 4096 {
            return None;
        }
        let sym_pat: Box<[u8]> = header.get(at + 12 + 2 * lengths, 3 * num_syms)?.into();
        *pos = at + 12 + 2 * lengths + 3 * num_syms + (num_syms & 1);

        let sym_len = symbol_lengths(&sym_pat)?;
        let mut base = vec![0u64; lengths];
        for i in (0..lengths - 1).rev() {
            base[i] = base[i + 1]
                .wrapping_add(u64::from(offsets[i]))
                .wrapping_sub(u64::from(offsets[i + 1]))
                / 2;
        }
        for (i, base) in base.iter_mut().enumerate() {
            *base <<= 64 - (min_len + i);
        }

        let num_indices = (positions + (1 << idx_bits) - 1) >> idx_bits;
        let num_blocks = real_num_blocks + extra_blocks;
        let sizes = Sizes {
            index: 6 * num_indices,
            size: 2 * num_blocks,
            data: real_num_blocks << block_size,
        };
        let coded = Coded {
            block_size,
            idx_bits,
            min_len,
            offsets,
            base: base.into(),
            sym_len,
            sym_pat,
            num_blocks,
            index_table: 0,
            size_table: 0,
            data: 0,
        };
        Some((Pairs::Coded(Box::new(coded)), sizes, flags))
    }

    /// The two bytes of the symbol stored at `idx`: for WDL the value plus
    /// 2 in the first, for DTZ a 12-bit value in the first byte and the low
    /// nibble of the second. Fathom's `decompress_pairs`.
    fn decompress(&self, source: &Source, idx: u64) -> Option<[u8; 2]> {
        let coded = match self {
            Pairs::Constant(value) => return Some(*value),
            Pairs::Coded(coded) => coded,
        };

        // The index table's entry nearest `idx` names a block and how far
        // into it the middle of the entry's range lies; from there, the
        // size table leads to the block that holds `idx`.
        let main_idx = idx >> coded.idx_bits;
        let mut lit_idx = (idx & ((1 << coded.idx_bits) - 1)) as i64 - (1 << (coded.idx_bits - 1));
        let mut entry = [0u8; 6];
        source
            .read_exact_at(&mut entry, coded.index_table + 6 * main_idx)
            .ok()?;
        let mut block = u64::from(u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]));
        lit_idx += i64::from(u16::from_le_bytes([entry[4], entry[5]]));

        let mut window = [0u8; 2 * SIZE_WINDOW];
        let size_at = |window: &[u8], i: usize| {
            i64::from(u16::from_le_bytes([window[2 * i], window[2 * i + 1]]))
        };
        if lit_idx < 0 {
            'back: loop {
                let start = block.checked_sub(1)?.saturating_sub(SIZE_WINDOW as u64 - 1);
                let count = (block - start) as usize;
                source
                    .read_exact_at(&mut window[..2 * count], coded.size_table + 2 * start)
                    .ok()?;
                for i in (0..count).rev() {
                    lit_idx += size_at(&window, i) + 1;
                    if lit_idx >= 0 {
                        block = start + i as u64;
                        break 'back;
                    }
                }
                block = start;
            }
        } else {
            'forward: loop {
                if block >= coded.num_blocks {
                    return None;
                }
                let end = (block + SIZE_WINDOW as u64).min(coded.num_blocks);
                let count = (end - block) as usize;
                source
                    .read_exact_at(&mut window[..2 * count], coded.size_table + 2 * block)
                    .ok()?;
                for i in 0..count {
                    let size = size_at(&window, i);
                    if lit_idx <= size {
                        block += i as u64;
                        break 'forward;
                    }
                    lit_idx -= size + 1;
                }
                block = end;
            }
        }

        // Decode the block's symbols until the one that covers `lit_idx`.
        // The decoder reads 64 bits ahead and then 32 at a time, so up to 8
        // bytes past the block, which the buffer holds (zeros past the end
        // of the file); those bits never decide a symbol of this block.
        let len = (1usize << coded.block_size) + 8;
        let mut on_stack = [0u8; STACK_BLOCK];
        let mut on_heap = Vec::new();
        let buf: &mut [u8] = if len <= STACK_BLOCK {
            &mut on_stack[..len]
        } else {
            on_heap.resize(len, 0);
            &mut on_heap
        };
        source
            .read_padded_at(buf, coded.data + (block << coded.block_size))
            .ok()?;

        let min_len = coded.min_len;
        let mut code = u64::from_be_bytes(buf[..8].try_into().ok()?);
        let mut next = 8;
        let mut bit_cnt = 0; // bits used up since the last refill
        let mut sym;
        loop {
            let mut l = 0;
            while code < *coded.base.get(l)? {
                l += 1;
            }
            let length = min_len + l;
            sym =
                usize::from(coded.offsets[l]) + ((code - coded.base[l]) >> (64 - length)) as usize;
            let covered = i64::from(*coded.sym_len.get(sym)?) + 1;
            if lit_idx < covered {
                break;
            }
            lit_idx -= covered;
            code <<= length;
            bit_cnt += length;
            if bit_cnt >= 32 {
                bit_cnt -= 32;
                let bytes = buf.get(next..next + 4)?;
                next += 4;
                code |= u64::from(u32::from_be_bytes(bytes.try_into().ok()?)) << bit_cnt;
            }
        }

        // Expand pairs down to the value at `lit_idx`. `symbol_lengths`
        // has checked that every pair's symbols exist.
        while coded.sym_len[sym] != 0 {
            let (left, right) = pair(&coded.sym_pat, sym)?;
            let covered = i64::from(coded.sym_len[left]) + 1;
            if lit_idx < covered {
                sym = left;
            } else {
                lit_idx -= covered;
                sym = right;
            }
        }
        Some([coded.sym_pat[3 * sym], coded.sym_pat[3 * sym + 1]])
    }
}

/// The two symbols of the pair `sym`, or `None` if `sym` stands for a
/// value.
fn pair(sym_pat: &[u8], sym: usize) -> Option<(usize, usize)> {
    let w = &sym_pat[3 * sym..3 * sym + 3];
    let right = (usize::from(w[2]) << 4) | (usize::from(w[1]) >> 4);
    if right == 0x0fff {
        return None;
    }
    let left = (usize::from(w[1] & 0x0f) << 8) | usize::from(w[0]);
    Some((left, right))
}

/// For each symbol, the number of values it stands for, less one; or
/// `None` if a pair names a symbol that does not exist, or the pairs loop.
/// Fathom's `calc_symLen`, with an explicit stack instead of recursion.
fn symbol_lengths(sym_pat: &[u8]) -> Option<Box<[u32]>> {
    const UNKNOWN: u32 = u32::MAX;
    let num_syms = sym_pat.len() / 3;
    let mut lengths = vec![UNKNOWN; num_syms];
    let mut stack = Vec::new();
    for start in 0..num_syms {
        if lengths[start] != UNKNOWN {
            continue;
        }
        stack.push(start);
        while let Some(&sym) = stack.last() {
            let Some((left, right)) = pair(sym_pat, sym) else {
                lengths[sym] = 0;
                stack.pop();
                continue;
            };
            if left >= num_syms || right >= num_syms || stack.len() > num_syms {
                return None;
            }
            if lengths[left] == UNKNOWN {
                stack.push(left);
            } else if lengths[right] == UNKNOWN {
                stack.push(right);
            } else {
                lengths[sym] = lengths[left].checked_add(lengths[right])?.checked_add(1)?;
                stack.pop();
            }
        }
    }
    Some(lengths.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three bytes of a symbol that stands for `value`.
    fn value(value: u16) -> [u8; 3] {
        [value as u8, (value >> 8) as u8 | 0xf0, 0xff]
    }

    /// The three bytes of a symbol that stands for the pair `left`,
    /// `right`.
    fn pair_of(left: u16, right: u16) -> [u8; 3] {
        [
            left as u8,
            (left >> 8) as u8 | (right as u8 & 0x0f) << 4,
            (right >> 4) as u8,
        ]
    }

    #[test]
    fn symbols_decode() {
        assert_eq!(pair(&value(0x123), 0), None);
        assert_eq!(pair(&pair_of(0x123, 0xabc), 0), Some((0x123, 0xabc)));
    }

    #[test]
    fn symbol_lengths_count_values() {
        // Symbol 4 names symbol 5, which comes after it.
        let symbols = [
            value(7),
            value(9),
            pair_of(0, 1),
            pair_of(2, 2),
            pair_of(5, 0),
            pair_of(2, 1),
        ];
        let sym_pat: Vec<u8> = symbols.concat();
        assert_eq!(*symbol_lengths(&sym_pat).unwrap(), [0, 0, 1, 3, 3, 2]);
        // A loop, and a pair naming a symbol that does not exist.
        assert_eq!(
            symbol_lengths(&[pair_of(1, 0), pair_of(0, 1)].concat()),
            None
        );
        assert_eq!(symbol_lengths(&[value(1), pair_of(0, 2)].concat()), None);
    }
}
