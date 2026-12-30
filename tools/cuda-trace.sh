#!/usr/bin/env bash
# CUPTI activity collection on Linux. Use a fresh CSV for each invocation.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
lib="$root/target/cuda-tools"
kit="${CUDA_TOOLKIT_PATH:-${CUDA_HOME:-/usr/local/cuda}}"
mkdir -p "$lib"
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 TRACE.csv EXECUTABLE [ARGS...]" >&2
    exit 1
fi
if [[ ! -e "$lib/inject.so" || "$root/tools/cuda_trace.cpp" -nt "$lib/inject.so" ]]; then
    "${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -O2 -fPIC -shared \
        -I"$kit/include" "$root/tools/cuda_trace.cpp" -L"$kit/lib64" -lcupti \
        "-Wl,-rpath,$kit/lib64" -o "$lib/inject.$$.so"
    mv "$lib/inject.$$.so" "$lib/inject.so"
fi
trace=$1
shift
[[ ! -e "$trace" ]] || { echo "Trace already exists at $trace" >&2; exit 1; }
RMD_CUDA_TRACE="$trace" CUDA_INJECTION64_PATH="$lib/inject.so" "$@"
grep -q '^kernel,' "$trace" || { echo "No CUDA kernels in $trace" >&2; exit 1; }
