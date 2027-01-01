#!/usr/bin/env bash
# Required path. Any missing kernel, selected ordinal, peer, test binary
# or nonzero result terminates this command. No CPU fallback.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 || -z "$1" ]]; then
    echo "Usage: $0 DEVICE[,DEVICE...]" >&2
    exit 1
fi
export RMD_CUDA_REQUIRED=$1
export RMD_WRAP_SWEEP=1 RMD_IMAGE_SWEEP=1 RMD_REVERSAL_SWEEP=1
bin="${CARGO_TARGET_DIR:-$PWD/target/cuda}/release/rusty-md"
python3 -B tools/test_cuda_binary.py
python3 -B tools/test_cuda_package.py
tools/cuda-oxide.sh build --release
python3 -B tools/check_cuda_binary.py "$bin" "${bin%/*}/rmd-bench" \
    --arch "${CUDA_OXIDE_DEVICE_ARCH:-sm_80}"
"$bin" --backend cuda --devices "$1" --check examples/fixed.rmd
"$bin" --backend cuda --devices "$1" examples/fixed.rmd | awk '
    {print}
    $1 == 200 && $3 == 108 {complete = 1}
    END {exit !complete}'
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if [[ -z "${RMD_EXACT_INPUT:-}" ]]; then
    export RMD_EXACT_INPUT="$work/exact.bin"
    python3 -B tools/check_exact.py --cases 6000 --translations 3000 --grids 3000 --bonds 6000 \
        --screens 6000 --tilted-screens 6000 --write "$RMD_EXACT_INPUT"
fi
# Unless supplied with additional fitted controls, generate public
# 3/10/18-element inputs and exact per-pair image sets from scratch.
if [[ -z "${RMD_CUTOFF_IMAGES:-}" ]]; then
    export RMD_CUTOFF_IMAGES="$work/controls"
    python3 -B tools/cutoff_cases.py "$RMD_CUTOFF_IMAGES" \
        tests/fixtures/synthetic/nep/{NiBN,FeCH,YC} --wide
    python3 -B tools/check_cutoffs.py "$RMD_CUTOFF_IMAGES" --images-only
fi
# Include lib diagnostics and every integration target. Explicit hardware
# tests assert the selected rank count and verify independent device draws.
targets=(--lib)
for path in tests/*.rs; do
    target=${path##*/}
    targets+=(--test "${target%.rs}")
done
tools/cuda-oxide.sh test --release "${targets[@]}" --no-fail-fast -- --test-threads="${RMD_TEST_THREADS:-2}"
python3 tools/check_images.py --devices "$1"
python3 tools/check_rdf.py "$bin" --backend cuda --devices "$1"
python3 tools/check_rdf.py "$bin" --backend cuda --devices "$1" --packets
rustc +1.99.1 --edition 2024 -Dwarnings -O tools/check_observations.rs -o "$work/check-observations"
"$work/check-observations" "$bin" "$work/stress" 1000 --backend cuda --devices "$1"
# A new destination requests the additional mandatory CUPTI launch audit.
if [[ -n "${RMD_CUDA_COVERAGE:-}" ]]; then
    tools/cuda-oxide.sh build --release --examples
    python3 -B tools/cuda_coverage.py "$RMD_CUDA_COVERAGE" --devices "$1"
fi
