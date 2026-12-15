#!/bin/sh
# Build two independent release libraries and alternate them on identical inputs.
set -eu
cd "$(dirname "$0")/.."
rev=$(git rev-parse --verify "${1:-HEAD}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$rev" Cargo.toml README.md src benches tests | tar -x -C "$tmp"
echo "Baseline $rev, candidate working tree" >&2
rustc -Vv >&2
cargo rustc --manifest-path "$tmp/Cargo.toml" --target-dir "$tmp/old" --lib --release -- -C metadata=baseline
cargo build --target-dir "$tmp/new" --lib --release
rustc --edition=2024 -O --cfg bench_pair benches/expressions.rs \
    --extern baseline="$tmp/old/release/librastermath.rlib" \
    --extern rastermath="$tmp/new/release/librastermath.rlib" -o "$tmp/paired"
"$tmp/paired"
