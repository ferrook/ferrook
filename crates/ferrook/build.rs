// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Writes the built-in network to `$OUT_DIR/default.nnue`, which `src/nnue.rs`
//! includes: unpacked if it is packed (see `src/packed.rs`), and with its
//! threat inputs' weights in the order that suits the CPUs the engine is built
//! for (see `src/order.rs`). `$OUT_DIR/default.hash` is the hash that logs know
//! it by: working that out would hold up every start of the engine.
//! `$OUT_DIR/default.key` is a hash of what the engine includes, by which
//! engines that run at once know each other's (see `src/shared.rs`).
//!
//! The repository holds the network as `networks/default.bin`. The crate on
//! crates.io, which limits a crate's size, may come without it. Then the
//! script takes the file that the environment variable `FERROOK_NETWORK`
//! names (by its full path, as Cargo runs the script in the crate's folder)
//! or, if that is not set, downloads the network from the release of the
//! crate's version on GitHub with `curl` or `wget`. Such a file must have the
//! SHA-256 that `networks/default.sha256` gives.
//! `networks/default-chess960.bin` holds what the network uses in games of
//! Chess960 alone (see `src/chess960.rs`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

#[allow(dead_code)] // Writing the file is the trainer's part.
#[path = "src/chess960.rs"]
mod chess960;
#[path = "src/order.rs"]
mod order;
#[allow(dead_code)] // Packing is the trainer's part.
#[path = "src/packed.rs"]
mod packed;
#[path = "src/sha256.rs"]
mod sha256;

const NETWORK: &str = "networks/default.bin";
const HASH: &str = "networks/default.sha256";
const CHESS960: &str = "networks/default-chess960.bin";

fn main() {
    let sources = ["chess960", "order", "packed", "sha256"].map(|name| format!("src/{name}.rs"));
    let files = sources.iter().map(String::as_str);
    for file in files.chain(["build.rs", HASH, CHESS960]) {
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
    if !network.is_empty() {
        let stacks = fs::read(CHESS960).expect("read the stacks for Chess960");
        if let Err(why) = chess960::join(&mut network, &stacks) {
            panic!("{CHESS960}: {why}");
        }
    }
    let hash = chess960::fnv1a(network.get(64..).unwrap_or_default());
    fs::write(out_dir.join("default.hash"), hash.to_string()).expect("write the hash");
    order::reorder(&mut network, lanes());
    let key = chess960::fnv1a(&network);
    fs::write(out_dir.join("default.key"), key.to_string()).expect("write the key");
    fs::write(out_dir.join("default.nnue"), network).expect("write the network");
}

/// How many 16-byte lanes the registers have in which the engine adds up threat
/// columns: `simd::lanes`, as far as the build decides it.
fn lanes() -> usize {
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |name: &str| features.split(',').any(|feature| feature == name);
    if has("avx512bw") {
        4
    } else if has("avx2") {
        2
    } else {
        1
    }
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
