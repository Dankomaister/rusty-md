#!/bin/sh
# Run from the repository root with a local, standalone NEP_CPU checkout.
set -eu
nep=${1:-target/reference/NEP_CPU}
rev=9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa
test "$(git -C "$nep" rev-parse HEAD)" = "$rev" || {
    echo "Expected NEP_CPU at $rev" >&2
    exit 1
}
mkdir -p target/reference
exe=target/reference/nep_reference
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -I"$nep/src" tools/nep_reference.cpp \
    "$nep/src/nep.cpp" "$nep/src/ewald_nep.cpp" "$nep/src/neighbor_nep.cpp" -o "$exe"
write_reference() {
    echo "$1"
    "$exe" "$1/nep.txt" "$1/model.xyz" "$2/$(basename "$1").ref"
}
mkdir -p tests/fixtures/nep tests/fixtures/synthetic/refs
write_reference tests/fixtures/angular tests/fixtures/nep
if test -n "${RMD_SUPPLIED:-}"; then
    for dir in assets/nep/*; do
        write_reference "$dir" tests/fixtures/nep
    done
else
    for dir in tests/fixtures/synthetic/nep/*; do
        write_reference "$dir" tests/fixtures/synthetic/refs
    done
fi

python3 tools/trajectory_reference.py "$exe"
