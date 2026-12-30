#!/usr/bin/env bash
# Compile a standalone validation or timing driver against the same embedded
# module and exact dependency graph as the release command-line program.
set -euo pipefail
cd "$(dirname "$0")/.."
out="${3:-${CARGO_TARGET_DIR:-$PWD/target/cuda}/release}"
if [[ $# -lt 2 || $# -gt 3 || ! -e "$out/librusty_md.rlib" ]]; then
    echo "Build first with tools/cuda-oxide.sh build --release" >&2
    echo "Usage: $0 DRIVER.rs OUTPUT [RELEASE_DIRECTORY]" >&2
    exit 1
fi
exec rustc +1.99.1 --edition 2024 -O --cfg 'feature="cuda"' -C debuginfo=line-tables-only -Dwarnings \
    -L "dependency=$out/deps" --extern "rusty_md=$out/librusty_md.rlib" "$1" -o "$2"
