# Fixed-count performance with protocols and particle edits

With four workers, the updated Portable build took 1.91% less time per step on dense carbon and 0.61% less on sparse FeCH. The updated AVX-512 build took 0.82% and 1.11% longer on those systems. These changes are medians of paired runs. The [regression checks](#regression-checks) examine how they depend on worker count, CPU placement and the layout of the executable.

Carbon has 216 atoms and ended with 70,272 directed buffered entries in the four-worker run, about 325 per atom. FeCH has 2,418 atoms and ended with 44,974 entries, about 19 per atom. The 400-atom Fe/C rings exercise much sparser environments with frequent rebuilds, 274 in 1,100 steps. YC uses the 89-element ZBL model on 81 atoms. The 175-atom NiBN case was held out of tuning.

## Four workers

Each row uses 15 interleaved before and after pairs. Times show median ± MAD.

| Backend | System | Steps | Before µs/step | After µs/step | Before µs/day | After µs/day | Paired Δ time ± MAD (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portable | C | 1000 | 663.089 ± 2.972 | 649.586 ± 2.321 | 0.13030 | 0.13301 | -1.91% ± 0.19 |
| Portable | FeCH | 350 | 1595.220 ± 6.107 | 1583.217 ± 7.598 | 0.05416 | 0.05457 | -0.61% ± 0.21 |
| Portable | Fe/C rings | 1100 | 223.374 ± 0.777 | 222.509 ± 0.909 | 0.38680 | 0.38830 | -0.31% ± 0.13 |
| Portable | YC | 1500 | 100.520 ± 0.206 | 99.748 ± 0.374 | 0.85953 | 0.86619 | -0.77% ± 0.15 |
| Portable | NiBN | 900 | 176.853 ± 0.757 | 175.255 ± 1.018 | 0.48854 | 0.49300 | -0.68% ± 0.16 |
| AVX-512 | C | 1000 | 119.136 ± 0.544 | 120.485 ± 0.536 | 0.72522 | 0.71710 | +0.82% ± 0.42 |
| AVX-512 | FeCH | 350 | 312.579 ± 0.633 | 316.354 ± 1.058 | 0.27641 | 0.27311 | +1.11% ± 0.32 |
| AVX-512 | Fe/C rings | 1100 | 59.106 ± 0.149 | 58.595 ± 0.090 | 1.46177 | 1.47454 | -0.88% ± 0.26 |
| AVX-512 | YC | 1500 | 23.449 ± 0.045 | 23.484 ± 0.046 | 3.68461 | 3.67910 | +0.04% ± 0.15 |
| AVX-512 | NiBN | 900 | 42.235 ± 0.076 | 42.234 ± 0.224 | 2.04568 | 2.04573 | -0.06% ± 0.12 |

## One worker

Each row uses 7 interleaved before and after pairs. Times show median ± MAD.

| Backend | System | Steps | Before µs/step | After µs/step | Before µs/day | After µs/day | Paired Δ time ± MAD (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portable | C | 240 | 2682.636 ± 8.474 | 2636.042 ± 3.262 | 0.03221 | 0.03278 | -1.51% ± 0.33 |
| Portable | FeCH | 90 | 5405.190 ± 7.961 | 5299.886 ± 14.185 | 0.01598 | 0.01630 | -2.23% ± 0.32 |
| Portable | YC | 400 | 384.298 ± 1.060 | 379.028 ± 0.609 | 0.22483 | 0.22795 | -1.40% ± 0.13 |
| Portable | NiBN | 240 | 678.396 ± 0.674 | 671.744 ± 1.564 | 0.12736 | 0.12862 | -0.84% ± 0.12 |
| AVX-512 | C | 240 | 454.492 ± 1.157 | 456.885 ± 3.777 | 0.19010 | 0.18911 | -0.02% ± 0.55 |
| AVX-512 | FeCH | 90 | 1577.311 ± 3.115 | 1579.952 ± 3.403 | 0.05478 | 0.05469 | +0.11% ± 0.32 |
| AVX-512 | YC | 400 | 82.896 ± 0.257 | 83.578 ± 0.423 | 1.04227 | 1.03377 | +0.62% ± 1.01 |
| AVX-512 | NiBN | 240 | 156.885 ± 0.282 | 156.527 ± 0.240 | 0.55072 | 0.55198 | -0.07% ± 0.35 |

## Regression checks

The first protocol build (`a997e11`) took 1.91% longer on AVX-512 C and 0.99% longer on AVX-512 FeCH in seven pairs. Repeating across four linker layouts kept the carbon slowdown between 1.36% and 2.63%. Inspection with `nm -CS` and `objdump -Cd` showed that the common AVX-512 force-only `Wide::run` body had grown from 19,039 to 22,468 bytes. The compiler had inlined optional work including scalar ZBL evaluation. Keeping that work, contact repair and packet merging in separate functions brought the body down to 20,030 bytes. The next four layouts put C within 0.30% and FeCH within 0.37% of baseline. A subsequent Portable YC slowdown of 1.52% led to filtering on the ZBL outer radius before entering the scalar function. Portable YC subsequently improved in all four layouts.

The two main AVX-512 cases were close to baseline with one worker (−0.02% for C, +0.11% for FeCH). With four workers, the +1.11% FeCH result repeated on another group of cores (+1.15%). It disappeared in each of four alternate layouts of the same code. For C, three of the four alternate layouts also took longer, by up to 1.03%. A small AVX-512 cost remains possible even though this work adds no per-step checks for edits or script commands. The held-out NiBN case was within 0.1% on AVX-512 in the main comparison.

The first results column shows 11 four-worker pairs on CPUs 4–7, which share a different L3 cache. The next four columns each use a different linker seed, with seven pairs on CPUs 8–11. Values are median paired changes in time per step, with MAD in percentage points.

| Backend and system | CPUs 4–7 | Layout 1 | Layout 2 | Layout 3 | Layout 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portable C | -1.73% ± 0.33 | -1.03% ± 0.24 | +0.40% ± 0.14 | +0.59% ± 0.11 | -0.42% ± 0.26 |
| Portable FeCH | -0.61% ± 0.62 | -0.56% ± 0.16 | +0.19% ± 0.38 | +0.53% ± 0.48 | +0.08% ± 0.53 |
| Portable Fe/C rings | -0.23% ± 0.08 | -0.37% ± 0.06 | -0.22% ± 0.06 | +0.96% ± 0.07 | +0.52% ± 0.07 |
| Portable YC | -0.56% ± 0.15 | -2.26% ± 0.27 | -1.11% ± 0.07 | -1.55% ± 0.18 | -1.41% ± 0.13 |
| Portable NiBN | -0.75% ± 0.23 | -1.01% ± 0.21 | -0.44% ± 0.23 | +0.45% ± 0.27 | +0.04% ± 0.12 |
| AVX-512 C | +0.44% ± 0.92 | +0.67% ± 0.25 | +0.52% ± 0.32 | +1.03% ± 1.08 | -0.03% ± 0.75 |
| AVX-512 FeCH | +1.15% ± 0.39 | -0.02% ± 0.25 | -1.00% ± 0.42 | -0.23% ± 0.24 | -0.01% ± 0.36 |
| AVX-512 Fe/C rings | -0.47% ± 0.24 | -0.59% ± 0.17 | -0.60% ± 0.20 | -0.77% ± 0.06 | -0.21% ± 0.06 |
| AVX-512 YC | -0.05% ± 0.21 | +0.21% ± 0.65 | -0.05% ± 0.89 | -0.48% ± 1.15 | +0.63% ± 0.18 |
| AVX-512 NiBN | -0.11% ± 0.14 | -0.23% ± 0.18 | -0.49% ± 0.13 | -0.06% ± 0.33 | +0.48% ± 0.26 |

To check code placement, rebuild both revisions with `cargo rustc --release --locked --offline --bin rmd-bench -- "-Clink-arg=-Wl,--shuffle-sections=.text.*=$seed"` using LLD and seeds 1 through 4. Use the same seed for both binaries. Compare four workers on CPUs 8–11 with `--case nep:C 450 --case nep:FeCH 180 --case nep:YC 1500 --case extra:ring_FeC_set_5 700 --case nep:NiBN 600 --repeats 7`.

A separate single-core counter check isolates the computational work from helper spin. Median retired instructions on AVX-512 changed by −0.01% for C and +0.70% for FeCH, with cycles changing by +2.13% and +0.32%. The corresponding Portable changes were −0.01% and −0.53% for instructions and −1.39% and −1.68% for cycles. The counters alone do not explain the four-worker changes.

Two earlier experiments moved edit metadata behind other model fields or kept group lookup out of line. Each helped a small case but cost about 1.9% on AVX-512 FeCH in the default layout. Neither is included. There is no system-specific dispatch or tuning.

## Method

The [raw rows](protocol-steps.csv) compare `a3d6435` (before) with `c729f4a` (after) on a Ryzen 9 9955HX under Linux, using Rust 1.100.1, the release profile and no profiling features or global CPU flags. Both backends ran natively. Four physical cores shared an L3 cache, with one thread pinned to each of logical CPUs 8, 9, 10 and 11. The single-worker check used CPU 8. Both builds used the same compiler, flags, model files, configurations and worker budget for each pair.

[The benchmark](../tools/bench.rs) measures calls to the Rust trajectory API. It times complete velocity Verlet steps including list rebuilds, synchronization, reductions and integration. It excludes setup, initial force, 50 warmup steps and printing the results. All cases use NVE, a 1 fs timestep, a 0.6 Å skin, 300 K Maxwell initialization with seed 4815 and energy every 100 absolute steps. There are no edits, analysis commands or trajectory writes during timing. This comparison measures the impact of adding those capabilities to fixed-population MD.

[The comparison tool](../tools/compare_binaries.py) shuffles cases and revision order within each repetition. It checks active worker count, rebuilds, last buffered entry count and reported final kinetic energy for equality across all repeats of both revisions. Every check passed. The two backends are compared to their own baselines. Both executables came from isolated source archives under equal-length directory names. Compiling from a different directory can change code addresses even with the same source, compiler and flags. As a control, I compared the isolated and workspace builds of `c729f4a` with the same four-worker AVX-512 settings for C and FeCH. The text section moved 64 bytes. Across 15 pairs, the changes were −0.20% (MAD 0.64 pp) and less than 0.01% (MAD 0.34 pp), respectively.

For a time t in µs/step, throughput at 1 fs is 86.4 / t µs/day. Times and throughputs are medians. The spread after ± is the median absolute deviation (MAD). Paired change is the median of 100 × (after / before − 1) within each pair, with MAD in percentage points. A negative change is faster. A ratio of separate medians can differ from the median paired change.

## Reproduce

From the repository root, build isolated binaries and generate the optional sparse ring configuration with the existing standard-library Python helper. The first call advances the seeded generator to the same point used by `tools/cluster_gas.py`. Use available physical CPU IDs on the same cache when adapting the commands to another machine.

```sh
set -eu
for revision in a3d6435 c729f4a; do
    mkdir -p "target/paired-$revision"
    git archive "$revision" Cargo.toml Cargo.lock build.rs src tools/bench.rs tools/bench_trace.rs |
        tar -x -C "target/paired-$revision"
    (cd "target/paired-$revision" && cargo build --release --locked --offline --bin rmd-bench)
done
PYTHONPATH=tools python3 - <<'PY'
from cluster_gas import Random, rings
rng = Random(1148)
rings(rng, "nep/NiBN", ["Ni", "B", "N", "B", "N"], 2.18)
rings(rng, "nep/FeC_set_5", ["Fe", "Fe", "C", "C"], 2.33)
PY
before=target/paired-a3d6435/target/release/rmd-bench
after=target/paired-c729f4a/target/release/rmd-bench
for backend in avx512 portable; do
    python3 tools/compare_binaries.py "$before" "$after" \
        --backend "$backend" --workers 4 --cpus 8,9,10,11 \
        --case nep:C 1000 --case nep:FeCH 350 --case extra:ring_FeC_set_5 1100 \
        --case nep:YC 1500 --case nep:NiBN 900 --repeats 15 > "target/four-$backend.csv"
done
for backend in avx512 portable; do
    python3 tools/compare_binaries.py "$before" "$after" \
        --backend "$backend" --workers 1 --cpus 8 \
        --case nep:C 240 --case nep:FeCH 90 --case nep:YC 400 --case nep:NiBN 240 \
        --repeats 7 > "target/one-$backend.csv"
done
```

On Linux with user performance counters enabled, use the same binaries for the additional single-core check.

```sh
for backend in avx512 portable; do
    for binary in "$before" "$after"; do
        for case_steps in "nep:C 240" "nep:FeCH 90" "nep:YC 1500" "extra:ring_FeC_set_5 450" "nep:NiBN 240"; do
            set -- $case_steps
            RMD_CPUS=8 python3 tools/counters.py --events basic -- \
                "$binary" "$1" "$backend" 1 "$2" 7 50 nve 0.6 100
        done
    done
done
```
