// Ferrook, a UCI chess engine.
// Copyright (C) 2026 The Ferrook developers
// SPDX-License-Identifier: GPL-3.0-or-later

//! Writes the built-in networks to `$OUT_DIR`, where `src/nnue.rs` includes
//! them: `default.nnue`, and `many.nnue` for searches from positions with many
//! men. Each is unpacked if it is packed (see `src/packed.rs`), and its threat
//! inputs' weights get the order that suits the CPUs the engine is built for
//! (see `src/order.rs`). `default.hash` and `many.hash` are the hashes that
//! logs know them by: working these out would hold up every start of the
//! engine. `default.key` and `many.key` are hashes of what the engine includes,
//! by which engines that run at once know each other's (see `src/shared.rs`).
//!
//! `networks/<name>.sha256` says which file a network is. The script takes
//! `networks/<name>.bin`, if it is there and has that hash: the crate comes
//! without these files, as crates.io limits a crate's size, and the repository
//! without the large one, as GitHub takes no file of more than 100 MiB. Then the
//! script takes the file that an environment variable (see [`NETWORKS`]) names
//! (by its full path, as Cargo runs the script in the crate's folder) or, if
//! that is not set, downloads the network with `curl` or `wget` from the release
//! on GitHub that holds every network by its hash (see [`PLACE`]).
//! `networks/<name>-chess960.bin` holds the stacks that the network uses in games
//! of Chess960 alone (see `src/chess960.rs`).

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

/// A built-in network.
struct BuiltIn {
    /// The name of its files.
    name: &'static str,
    /// The environment variable that may name a file with it.
    variable: &'static str,
    /// Whether it has stacks of its own for games of Chess960.
    chess960: bool,
}

const NETWORKS: [BuiltIn; 2] = [
    BuiltIn {
        name: "default",
        variable: "FERROOK_NETWORK",
        chess960: true,
    },
    BuiltIn {
        name: "many",
        variable: "FERROOK_NETWORK_MANY",
        chess960: true,
    },
];

/// Where the networks can be downloaded, each as `<its SHA-256>.bin`.
const PLACE: &str = concat!(env!("CARGO_PKG_REPOSITORY"), "/releases/download/networks");

fn main() {
    let sources = ["chess960", "order", "packed", "sha256"].map(|name| format!("src/{name}.rs"));
    for file in sources.iter().map(String::as_str).chain(["build.rs"]) {
        println!("cargo::rerun-if-changed={file}");
    }
    let out_dir = env::var_os("OUT_DIR").expect("cargo sets OUT_DIR for build scripts");
    let out_dir = Path::new(&out_dir);
    for built_in in &NETWORKS {
        println!("cargo::rerun-if-changed={}", built_in.hash_file());
        println!("cargo::rerun-if-env-changed={}", built_in.variable);
        built_in.write(out_dir);
    }
}

impl BuiltIn {
    /// Where the crate gives the network's SHA-256.
    fn hash_file(&self) -> String {
        format!("networks/{}.sha256", self.name)
    }

    /// Writes the network and its hash, as the engine includes them.
    fn write(&self, out_dir: &Path) {
        // docs.rs builds without a connection, and documents need no network.
        let mut network = if env::var_os("DOCS_RS").is_some() {
            Vec::new()
        } else {
            self.read(out_dir)
        };
        if packed::is_packed(&network) {
            network = packed::unpack(&network).expect("the built-in network is whole");
        }
        if self.chess960 && !network.is_empty() {
            let stacks = format!("networks/{}-chess960.bin", self.name);
            println!("cargo::rerun-if-changed={stacks}");
            let own = fs::read(&stacks).unwrap_or_else(|error| panic!("read {stacks}: {error}"));
            if let Err(why) = chess960::join(&mut network, &own) {
                panic!("{stacks}: {why}");
            }
        }
        let hash = chess960::fnv1a(network.get(64..).unwrap_or_default());
        let file = |kind: &str| out_dir.join(format!("{}.{kind}", self.name));
        fs::write(file("hash"), hash.to_string()).expect("write the hash");
        order::reorder(&mut network, lanes());
        fs::write(file("key"), chess960::fnv1a(&network).to_string()).expect("write the key");
        fs::write(file("nnue"), network).expect("write the network");
    }

    /// The network's file, which must have the right hash: the one here, or
    /// the one that the variable names, or a download. A file here that another
    /// version used is passed over.
    fn read(&self, out_dir: &Path) -> Vec<u8> {
        let hash = fs::read_to_string(self.hash_file()).expect("read the network's hash");
        let hash = hash.split_whitespace().next().unwrap_or_default();
        let here = format!("networks/{}.bin", self.name);
        if let Ok(network) = fs::read(&here) {
            println!("cargo::rerun-if-changed={here}");
            if sha256::sha256(&network) == hash {
                return network;
            }
            println!("cargo::warning={here} is not this version's network, so it is not used");
        }
        let file = if let Some(named) = env::var_os(self.variable) {
            PathBuf::from(named)
        } else {
            let url = format!("{PLACE}/{hash}.bin");
            let file = out_dir.join(format!("{}.bin", self.name));
            let there = fs::read(&file).is_ok_and(|network| sha256::sha256(&network) == hash);
            if !there && let Err(reasons) = download(&url, &file) {
                panic!(
                    "the network {} is not here, and downloading it from {url} failed \
                     ({reasons}); download it yourself and give its full path in {}",
                    self.name, self.variable
                );
            }
            file
        };
        let network = fs::read(&file)
            .unwrap_or_else(|error| panic!("read the network {}: {error}", file.display()));
        let found = sha256::sha256(&network);
        assert!(
            found == hash,
            "{} is not the network {}: its SHA-256 is {found}, not {hash}; \
             the right file is {PLACE}/{hash}.bin",
            file.display(),
            self.name
        );
        network
    }
}

/// How many 16-byte lanes the registers have in which the engine adds up threat
/// columns: `simd::lanes`. A build for x86-64 CPUs of any age takes AVX2's two,
/// as nearly every CPU that it meets today has AVX2; on one without it the
/// engine changes the order when it starts.
fn lanes() -> usize {
    let features = env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |name: &str| features.split(',').any(|feature| feature == name);
    if has("avx512bw") {
        4
    } else if env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|arch| arch == "x86_64") {
        2
    } else {
        1
    }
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
