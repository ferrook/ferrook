#!/usr/bin/env bash
# Ferrook, a UCI chess engine.
# Copyright (C) 2026 The Ferrook developers
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Downloads the networks that the repository names but does not hold into
# crates/ferrook/networks, so that builds need no connection and each kind of
# build does not download them again (see crates/ferrook/build.rs). A network
# there with another hash than the repository gives it, such as one that an
# earlier version used, is downloaded anew.
set -euo pipefail
cd "$(dirname "$0")/../crates/ferrook/networks"
place=https://github.com/ferrook/ferrook/releases/download/networks
sum() {
  if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d ' ' -f 1
}
for file in *.sha256; do
  read -r hash name < "$file"
  if [[ -e $name && $(sum "$name") == "$hash" ]]; then
    echo "$name: here"
    continue
  fi
  curl -fsSL --retry 3 -o "$name.part" "$place/$hash.bin"
  if [[ $(sum "$name.part") != "$hash" ]]; then
    echo "$name: the download does not have the hash $hash" >&2
    rm "$name.part"
    exit 1
  fi
  mv "$name.part" "$name"
  echo "$name: downloaded"
done
