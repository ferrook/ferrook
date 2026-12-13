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

//! Finding table files and reading them: the path handling of Fathom's
//! `tb_init` and its `test_tb`, with positioned reads where Fathom maps
//! whole files into memory.
//!
//! Positioned reads (`pread` on Unix, `ReadFile` at an offset on Windows)
//! need no `unsafe` and no dependency, take no address space for files of
//! many gigabytes, and let several threads read one file at once. The
//! operating system's page cache keeps the blocks in use in memory. Small
//! files are read whole instead, so that probing the 3- and 4-piece tables
//! makes no system calls.

use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// The separator between directories in a list of paths: `;` on Windows,
/// `:` elsewhere, as in the UCI option `SyzygyPath`.
pub(super) const SEPARATOR: char = if cfg!(windows) { ';' } else { ':' };

/// Files up to this size are read into memory when first probed; larger
/// ones are read block by block. All 3- and 4-piece files are smaller (the
/// largest, KBNvK.rtbz, has 461,840 bytes).
pub(super) const READ_WHOLE: u64 = 1 << 20;

/// The directories in a list of paths. An empty list, or `<empty>` (the
/// UCI default of `SyzygyPath`), names none.
pub(super) fn directories(paths: &str) -> Vec<PathBuf> {
    if paths == "<empty>" {
        return Vec::new();
    }
    paths
        .split(SEPARATOR)
        .filter(|directory| !directory.is_empty())
        .map(PathBuf::from)
        .collect()
}

/// The first file named `name` in `directories`, if its size is that of a
/// complete table file: 16 bytes more than a multiple of 64. Fathom's
/// `test_tb`. A file with any other size is taken to be incomplete, and
/// the table to be missing, without looking further.
pub(super) fn find(directories: &[PathBuf], name: &str) -> Option<PathBuf> {
    for directory in directories {
        let path = directory.join(name);
        let Ok(file) = File::open(&path) else {
            continue;
        };
        let Ok(metadata) = file.metadata() else {
            continue;
        };
        if !metadata.is_file() {
            continue;
        }
        return (metadata.len() % 64 == 16).then_some(path);
    }
    None
}

/// An open table file.
pub(super) enum Source {
    /// A small file, read whole.
    Memory(Box<[u8]>),
    /// A large file, read where needed.
    File { file: File, len: u64 },
}

impl Source {
    /// Opens the file at `path`, reading it whole if it has at most
    /// `read_whole` bytes.
    pub fn open(path: &Path, read_whole: u64) -> io::Result<Source> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len > read_whole {
            return Ok(Source::File { file, len });
        }
        let mut bytes = Vec::with_capacity(len as usize);
        (&file).read_to_end(&mut bytes)?;
        if bytes.len() as u64 != len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "the file changed while it was read",
            ));
        }
        Ok(Source::Memory(bytes.into_boxed_slice()))
    }

    /// The file's size in bytes.
    pub fn len(&self) -> u64 {
        match self {
            Source::Memory(bytes) => bytes.len() as u64,
            Source::File { len, .. } => *len,
        }
    }

    /// Fills `buf` with the bytes at `offset`, which must all lie in the
    /// file.
    pub fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        match self {
            Source::Memory(bytes) => {
                let bytes = usize::try_from(offset)
                    .ok()
                    .and_then(|start| bytes.get(start..start.checked_add(buf.len())?))
                    .ok_or(io::ErrorKind::UnexpectedEof)?;
                buf.copy_from_slice(bytes);
                Ok(())
            }
            Source::File { file, .. } => read_exact_at(file, buf, offset),
        }
    }

    /// Fills `buf` with the bytes at `offset`, and with zeros where it
    /// reaches past the end of the file.
    pub fn read_padded_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        let available = self.len().saturating_sub(offset).min(buf.len() as u64) as usize;
        let (head, tail) = buf.split_at_mut(available);
        tail.fill(0);
        if head.is_empty() {
            return Ok(());
        }
        self.read_exact_at(head, offset)
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    // `seek_read` reads at the given offset whatever the file's cursor; it
    // also moves the cursor, which nothing here uses.
    while !buf.is_empty() {
        match file.seek_read(buf, offset) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::Write;

    use super::*;

    #[test]
    fn path_lists_split_on_the_platform_separator() {
        assert!(directories("").is_empty());
        assert!(directories("<empty>").is_empty());
        let list = format!("a{SEPARATOR}{SEPARATOR}b/c{SEPARATOR}");
        assert_eq!(
            directories(&list),
            [PathBuf::from("a"), PathBuf::from("b/c")]
        );
    }

    /// Writes `len` bytes counting up from 0 (mod 256) into a fresh file
    /// in the temporary directory.
    fn scratch_file(name: &str, len: usize) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("ferrook-syzygy-test-{}-{name}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let path = directory.join(name);
        let bytes: Vec<u8> = (0..len).map(|i| i as u8).collect();
        fs::File::create(&path).unwrap().write_all(&bytes).unwrap();
        path
    }

    #[test]
    #[cfg_attr(miri, ignore = "Miri isolates the file system")]
    fn reads_small_and_large_files_alike() {
        for (name, len) in [("small.rtbw", 80), ("large.rtbw", 1 << 21)] {
            let path = scratch_file(name, len);
            let source = Source::open(&path, READ_WHOLE).unwrap();
            assert_eq!(matches!(source, Source::Memory(_)), len == 80, "{name}");
            assert_eq!(source.len(), len as u64);

            let mut buf = [0u8; 6];
            source.read_exact_at(&mut buf, 70).unwrap();
            assert_eq!(buf, [70, 71, 72, 73, 74, 75]);
            assert!(source.read_exact_at(&mut buf, len as u64 - 3).is_err());

            let mut buf = [0xAA; 8];
            source.read_padded_at(&mut buf, len as u64 - 3).unwrap();
            let last = (len - 3) as u8;
            assert_eq!(
                buf,
                [
                    last,
                    last.wrapping_add(1),
                    last.wrapping_add(2),
                    0,
                    0,
                    0,
                    0,
                    0
                ]
            );
            source.read_padded_at(&mut buf, len as u64 + 100).unwrap();
            assert_eq!(buf, [0; 8]);
            // Windows does not delete open files.
            drop(source);
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "Miri isolates the file system")]
    fn finds_only_complete_files() {
        let good = scratch_file("KQvK.rtbw", 80);
        let bad = scratch_file("KRvK.rtbw", 81);
        let directories = vec![
            PathBuf::from("/nonexistent/ferrook"),
            good.parent().unwrap().to_path_buf(),
            bad.parent().unwrap().to_path_buf(),
        ];
        assert_eq!(find(&directories, "KQvK.rtbw"), Some(good.clone()));
        assert_eq!(find(&directories, "KRvK.rtbw"), None);
        assert_eq!(find(&directories, "KBvK.rtbw"), None);
        fs::remove_dir_all(good.parent().unwrap()).unwrap();
        fs::remove_dir_all(bad.parent().unwrap()).unwrap();
    }
}
