#!/bin/sh
# Use the same drivers for every measured revision, without editing its Cargo manifest.
set -eu
out=${1:-target/release}
for driver in protocol_api protocol_work rdf_bench; do
    rustc --edition 2024 -C opt-level=3 -C debuginfo=line-tables-only \
        --extern rusty_md="$out/librusty_md.rlib" "tools/$driver.rs" -o "$out/$(echo "$driver" | tr _ -)"
done
