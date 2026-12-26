#!/bin/sh
# Optional reproduction of the x86-64 Linux sanitizer checks. Instrument
# only project code and use installed toolchains and their prebuilt std.
set -eu
arch=x86_64-unknown-linux-gnu
nightly=nightly-2025-05-01
rustup toolchain list | grep -q "^$nightly-$arch" || {
    echo "Expected a preinstalled $nightly for the ThreadSanitizer check." >&2
    exit 1
}
RUSTC_BOOTSTRAP=1 RUSTFLAGS=-Zsanitizer=address CARGO_TARGET_DIR=target/asan \
    cargo test --offline --target "$arch" --lib --tests

mkdir -p target/team-tsan
rustc "+$nightly" --edition=2024 -Zsanitizer=thread -Copt-level=1 -Cdebuginfo=1 \
    -o target/team-tsan/stress tools/team_stress.rs
target/team-tsan/stress

# This nightly predates stabilization of the two x86 feature gates in
# Rust 1.89. Only this diagnostic build opts in to them explicitly.
CARGO_TARGET_DIR=target/tsan-nightly \
RUSTFLAGS='-Zsanitizer=thread -Zcrate-attr=feature(stdarch_x86_avx512,avx512_target_feature)' \
    cargo "+$nightly" build --offline --ignore-rust-version --release --target "$arch" --bin rmd-bench
if test -n "${RMD_SUPPLIED:-}"; then
    metal=FeC_set_3
else
    export RMD_INPUTS=tests/fixtures/synthetic
    metal=FeC
fi
for backend in ${BACKENDS:-portable avx512}; do
    for case in lj:triclinic/Ar_108 morse:orthorhombic/Ar_108 "nep:$metal" nep:YC; do
        for ensemble in nve nhc svr; do
            target/tsan-nightly/"$arch"/release/rmd-bench "$case" "$backend" \
                5 15 1 1 "$ensemble" 0.1 full:5 >/dev/null
        done
    done
done
