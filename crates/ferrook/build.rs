// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Writes the built-in network to `$OUT_DIR/default.nnue`, which `src/nnue.rs`
//! includes: unpacked if it is packed (see `src/packed.rs`), as it is if it is
//! a plain network file.
//!
//! The repository holds the network as `networks/default.bin`. The crate on
//! crates.io, which limits a crate's size, may come without it. Then the
//! script takes the file that the environment variable `FERROOK_NETWORK`
//! names (by its full path, as Cargo runs the script in the crate's folder)
//! or, if that is not set, downloads the network from the release of the
//! crate's version on GitHub with `curl` or `wget`. Such a file must have the
//! SHA-256 that `networks/default.sha256` gives.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

#[allow(dead_code)] // Packing is the trainer's part.
#[path = "src/packed.rs"]
mod packed;
#[path = "src/sha256.rs"]
mod sha256;

const NETWORK: &str = "networks/default.bin";
const HASH: &str = "networks/default.sha256";

fn main() {
    for file in ["build.rs", "src/packed.rs", "src/sha256.rs", HASH] {
        println!("cargo::rerun-if-changed={file}");
    }
    println!("cargo::rerun-if-env-changed=FERROOK_NETWORK");
    let out_dir = env::var_os("OUT_DIR").expect("cargo sets OUT_DIR for build scripts");
    let out_dir = Path::new(&out_dir);
    let mut network = if Path::new(NETWORK).exists() {
        println!("cargo::rerun-if-changed={NETWORK}");
        fs::read(NETWORK).expect("read the built-in network")
    } else if env::var_os("DOCS_RS").is_some() {
        // docs.rs builds without a connection, and documents need no network.
        Vec::new()
    } else {
        fetched(out_dir)
    };
    if packed::is_packed(&network) {
        network = packed::unpack(&network).expect("the built-in network is whole");
    }
    fs::write(out_dir.join("default.nnue"), network).expect("write the network");
}

/// The network from outside the crate, once its hash is right.
fn fetched(out_dir: &Path) -> Vec<u8> {
    let expected = fs::read_to_string(HASH).expect("read the network's hash");
    let expected = expected.split_whitespace().next().unwrap_or_default();
    let version = env!("CARGO_PKG_VERSION");
    let url = format!(
        "{}/releases/download/v{version}/ferrook-{version}-default.bin",
        env!("CARGO_PKG_REPOSITORY")
    );
    let named = env::var_os("FERROOK_NETWORK").map(PathBuf::from);
    let file = named.unwrap_or_else(|| {
        let file = out_dir.join("default.bin");
        if let Err(reasons) = download(&url, &file) {
            panic!(
                "this crate comes without its network, and downloading that from {url} \
                 failed ({reasons}); download it yourself and give its full path in FERROOK_NETWORK"
            );
        }
        file
    });
    let network = fs::read(&file)
        .unwrap_or_else(|error| panic!("read the network {}: {error}", file.display()));
    let found = sha256::sha256(&network);
    assert!(
        found == expected,
        "{} is not Ferrook {version}'s network: its SHA-256 is {found}, not {expected}; \
         the right one is at {url}",
        file.display()
    );
    network
}

/// Downloads `url` to `file` with the first of `curl` and `wget` that can.
/// Fails with what each of them said.
fn download(url: &str, file: &Path) -> Result<(), String> {
    let tools: [(&str, &[&str]); 2] = [
        ("curl", &["-fsSL", "--retry", "3", "-o"]),
        ("wget", &["-nv", "-O"]),
    ];
    let mut reasons = Vec::new();
    for (tool, options) in tools {
        match Command::new(tool).args(options).arg(file).arg(url).output() {
            Ok(output) if output.status.success() => return Ok(()),
            Ok(output) => {
                let said = String::from_utf8_lossy(&output.stderr);
                reasons.push(format!("{tool}: {}", said.trim()));
            }
            Err(error) => reasons.push(format!("{tool}: {error}")),
        }
    }
    Err(reasons.join("; "))
}
