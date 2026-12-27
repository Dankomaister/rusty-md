#!/bin/sh
# Run from the repository root with builds of the starting, spatial and final versions.
# Supply four physical CPUs from one L3. Each directory needs its own release lib and binaries.
set -eu
before=${1:?original release directory}
spatial=${2:?first spatial release directory}
after=${3:?current release directory}
cpus=${4:?comma-separated CPU IDs}
out=${5:?new local output directory}
mkdir "$out"
sh tools/build_drivers.sh "$before"
sh tools/build_drivers.sh "$after"
for cpu in portable avx512; do
    python3 tools/compare_binaries.py "$before/rmd-bench" "$after/rmd-bench" \
        --backend "$cpu" --workers 1 4 --cpus "$cpus" --repeats 7 \
        --case lj:orthorhombic/Ar_500 3500 --case morse:triclinic/Ar_500 2500 \
        --case nep:C 300 --case nep:YC 650 --case nep:NiBN 400 --case nep:ReC 300 \
        --case nep:FeCH 160 --case lj:triclinic/Ar_cluster_923 1800 \
        > "$out/$cpu-nve.csv" 2> "$out/$cpu-nve.txt"
done
python3 tools/rdf_compare.py "$before" "$after" --models assets/nep --cpus "$cpus" \
    --backend portable avx512 --workers 1 4 --repeats 7 --raw "$out/rdf-raw.csv" > "$out/rdf.csv"
taskset -c "${cpus%%,*}" python3 tools/compare_observables.py "$before/librusty_md.rlib" \
    "$after/librusty_md.rlib" --raw "$out/reductions-raw.csv" > "$out/reductions.csv"
python3 tools/compare_spatial.py "$spatial/librusty_md.rlib" "$after/librusty_md.rlib" \
    --cpus "$cpus" --workers 1 4 --repeats 7 --raw "$out/spatial-raw.csv" > "$out/spatial.csv"
python3 tools/protocol_bench.py "$after" --before "$before" --models assets/nep \
    --backend portable avx512 --cpus "$cpus" --cases carbon sparse --steps 1000 \
    --repeats 5 --compare-msd --raw "$out/complete-raw.csv" > "$out/complete.csv"
python3 tools/native_summary.py "$out" > "$out/summary.csv"
for flag in '' '--packets'; do
    python3 tools/check_rdf.py "$after/rusty-md" --backend portable avx512 $flag
done
