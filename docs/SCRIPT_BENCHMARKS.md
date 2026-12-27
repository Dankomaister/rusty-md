# Complete protocol benchmarks

This report describes earlier revisions. See the [CPU execution audit](NATIVE.md) for design 0.8. The current generator uses 2 fs and a 1.0 Å skin for the two Fe/C slab scripts. To reproduce the historical 0.5 fs slab and edit timings below, use the generator from the measured revision together with its original binaries. Neither slab input is a nucleation run.

On four physical cores, the largest gain was in the sparse FeCH run with thermodynamics and RDF/MSD every 100 steps and XYZ every 1,000. Its median paired wall time fell **8.69% on Portable and 32.96% on AVX-512**. At that cadence the original serial histogram alone cost about 150 µs per step. The reduction in total step time is largest on the faster MD backend.

The dense carbon run with output took **669.79 µs/step on Portable and 127.13 µs/step on AVX-512**. Fe/C growth took **245.33 and 57.28 µs/step** respectively. The flat-expression controls matched constant-target files byte for byte. Their paired time changes ranged from +0.01% to +0.25%. In this matrix the largest measured difference from a constant-target control was +1.31% for AVX-512 NHC heating, where the model rebuilt its list 26 times instead of nine.

The full comparison used 594 measured processes and 1,836,000 MD steps after warmup. The main tables use the original local fits. See [measurements on the public inputs](#public-input-check) and [reproduction commands](#how-to-reproduce) for a self-contained alternative. The [plain script checks](#sensitivity-of-plain-scripts-to-code-placement) and [fixed-count checks](#fixed-count-nve-checks) cover small regressions and code placement tests.

## Whole processes with output

Every entry includes real file output and termination. The two values in each change column are the median paired change in elapsed time and its MAD in percentage points. Negative means faster. [All 66 measurements](script-runs.csv) include controls, variability, file sizes and event counts.

| Protocol | CPU | Before µs/step | Now µs/step | Time (s) | MAD | µs/day | Paired change |
|---|---|---:|---:|---:|---:|---:|---:|
| Carbon NHC | Portable | 672.60 | 669.79 | 2.0094 | 0.23% | 0.06450 | -0.41% ± 0.31 |
| Carbon NHC | AVX-512 | 131.84 | 127.13 | 0.3814 | 0.14% | 0.33981 | -3.74% ± 0.19 |
| FeCH SVR | Portable | 1735.77 | 1585.50 | 4.7565 | 0.10% | 0.01362 | -8.69% ± 0.14 |
| FeCH SVR | AVX-512 | 463.35 | 310.55 | 0.9317 | 0.23% | 0.06955 | -32.96% ± 0.17 |
| Fe/C growth | Portable | 247.83 | 245.33 | 0.7360 | 0.07% | 0.17609 | -1.05% ± 0.09 |
| Fe/C growth | AVX-512 | 59.81 | 57.28 | 0.1718 | 0.18% | 0.75421 | -4.22% ± 0.11 |
| Accelerated edits | Portable | 349.63 | 347.20 | 1.0416 | 0.14% | 0.12442 | -0.73% ± 0.10 |
| Accelerated edits | AVX-512 | 90.60 | 87.57 | 0.2627 | 0.08% | 0.49331 | -3.27% ± 0.20 |

## New protocols against same-build controls

| Protocol | CPU | Control µs/step | Protocol µs/step | Time (s) | MAD | µs/day | Paired change |
|---|---|---:|---:|---:|---:|---:|---:|
| NHC → NVE | Portable | 670.92 | 672.09 | 2.6884 | 0.10% | 0.06428 | +0.20% ± 0.04 |
| NHC → NVE | AVX-512 | 126.82 | 126.54 | 0.5062 | 0.24% | 0.34138 | -0.04% ± 0.22 |
| NHC heating | Portable | 669.79 | 671.20 | 2.0136 | 0.11% | 0.06436 | +0.19% ± 0.10 |
| NHC heating | AVX-512 | 127.13 | 128.83 | 0.3865 | 0.10% | 0.33534 | +1.31% ± 0.32 |
| SVR sinusoid | Portable | 671.52 | 670.46 | 2.0114 | 0.07% | 0.06443 | -0.18% ± 0.15 |
| SVR sinusoid | AVX-512 | 127.17 | 127.34 | 0.3820 | 0.35% | 0.33924 | +0.29% ± 0.57 |
| NHC flat expression | Portable | 669.79 | 669.46 | 2.0084 | 0.25% | 0.06453 | +0.06% ± 0.09 |
| NHC flat expression | AVX-512 | 127.13 | 127.45 | 0.3824 | 0.11% | 0.33895 | +0.25% ± 0.32 |
| SVR flat expression | Portable | 671.52 | 671.02 | 2.0131 | 0.17% | 0.06438 | +0.01% ± 0.17 |
| SVR flat expression | AVX-512 | 127.17 | 127.17 | 0.3815 | 0.15% | 0.33971 | +0.19% ± 0.29 |

### Force evaluations and list builds

An [untimed replay](../tools/protocol_work.rs) of the complete file-writing inputs gave the same work counts on both backends. All 11 protocols recorded 30 energy evaluations, zero virial reductions and four workers active at the final build. Each had exactly one initial force evaluation plus one per step and per accepted edit. The baseline counts matched for carbon, FeCH, growth and the edit stress test.

| Protocol | Force evaluations | List builds including setup |
|---|---:|---:|
| Carbon NHC, flat NHC | 3,001 | 9 |
| NHC heating and hold | 3,001 | 26 |
| Carbon SVR, flat SVR, SVR sinusoid | 3,001 | 12 |
| FeCH SVR | 3,001 | 108 |
| Fe/C growth | 3,010 | 187 |
| Accelerated edits | 4,201 | 1,201 |
| NHC throughout the production window | 4,001 | 13 |
| NHC → NVE | 4,001 | 11 |

The heating trajectory added 17 list builds on each backend. Its different dynamics and temperature-dependent coefficients both affect elapsed time. The flat controls provide a better estimate of the cost of calling a compiled function on the same trajectory.

## Breakdown in µs per step

These are separately timed complete workloads. Only the bare column excludes process and setup time. Small differences between separately linked executables and differences below run-to-run variation cannot isolate a language or filesystem cost.

| System | CPU | Build | Bare MD | API process | CLI | Energy | + RDF, MSD | + files |
|---|---|---|---:|---:|---:|---:|---:|---:|
| C | Portable | before | 665.23 | 666.10 | 661.58 | 664.62 | 669.99 | 672.60 |
| C | Portable | after | 656.59 | 657.49 | 667.55 | 669.10 | 668.79 | 669.79 |
| C | AVX-512 | before | 125.55 | 126.24 | 126.93 | 127.65 | 131.55 | 131.84 |
| C | AVX-512 | after | 125.51 | 126.17 | 126.50 | 126.60 | 127.01 | 127.13 |
| FeCH | Portable | before | 1584.44 | 1585.80 | 1582.02 | 1576.46 | 1737.05 | 1735.77 |
| FeCH | Portable | after | 1578.42 | 1579.88 | 1579.72 | 1583.80 | 1589.11 | 1585.50 |
| FeCH | AVX-512 | before | 308.24 | 309.36 | 309.37 | 307.03 | 462.17 | 463.35 |
| FeCH | AVX-512 | after | 309.98 | 311.01 | 307.31 | 308.17 | 309.13 | 310.55 |

## RDF cost per frame

Four workers, median ± MAD in µs per sample. Speedup is the median paired ratio. [All 96 measurements](rdf-samples.csv) cover one, two and four workers. Build 0 is the baseline.

| System | CPU | Radius (Å) | Bins | Population | Before | Now | Speedup |
|---|---|---:|---:|---|---:|---:|---:|
| C | Portable | 4 | 80 | fixed | 279.71 ± 1.82 | 27.48 ± 0.03 | 10.13× |
| C | AVX-512 | 4 | 80 | fixed | 279.07 ± 0.65 | 31.81 ± 0.10 | 8.75× |
| C | Portable | 7 | 68 | fixed | 442.30 ± 0.84 | 44.67 ± 0.50 | 9.95× |
| C | AVX-512 | 7 | 68 | fixed | 440.67 ± 1.47 | 49.69 ± 0.53 | 8.95× |
| C | Portable | 10 | 240 | fixed | 772.10 ± 4.07 | 156.98 ± 0.51 | 4.90× |
| C | AVX-512 | 10 | 240 | fixed | 765.77 ± 2.12 | 157.74 ± 1.05 | 4.85× |
| C | Portable | 7 | 128 | edit | 519.68 ± 4.39 | 56.20 ± 0.48 | 9.24× |
| C | AVX-512 | 7 | 128 | edit | 470.64 ± 2.21 | 47.55 ± 0.24 | 9.87× |
| FeCH | Portable | 4 | 80 | fixed | 14382.75 ± 10.11 | 19.12 ± 0.05 | 752.23× |
| FeCH | AVX-512 | 4 | 80 | fixed | 14349.61 ± 11.30 | 21.80 ± 0.10 | 658.97× |
| FeCH | Portable | 7 | 68 | fixed | 14771.69 ± 44.15 | 24.77 ± 0.50 | 598.90× |
| FeCH | AVX-512 | 7 | 68 | fixed | 14723.05 ± 14.24 | 27.86 ± 0.54 | 529.80× |
| FeCH | Portable | 10 | 240 | fixed | 15145.78 ± 36.97 | 159.27 ± 1.21 | 95.09× |
| FeCH | AVX-512 | 10 | 240 | fixed | 15129.59 ± 8.89 | 159.65 ± 1.63 | 94.57× |
| FeCH | Portable | 7 | 128 | edit | 14747.53 ± 33.06 | 34.10 ± 0.61 | 432.42× |
| FeCH | AVX-512 | 7 | 128 | edit | 14698.74 ± 28.51 | 26.96 ± 1.08 | 545.26× |

Across all cases the one-worker speedups ranged from 1.26× to 241.69×, two workers from 2.48× to 463.98× and four from 4.85× to 752.23×. At 7 Å the dense and sparse runs reuse the force list. With a 10 Å radius both search independently. Each ratio compares the same backend, worker budget, radius and bin count.

## Sensitivity of plain scripts to code placement

We repeated the full matrix after optimizing captured scalars. Both versions use the constant NVT path for these plain scripts. The small differences between the two runs motivated a check of code placement. To test sensitivity to code placement, rebuild each CLI with the same four LLD seeds used for the NVE investigation below. No special linking flags are used in release builds.

| Case | CPU | Initial | Final | Layout 1 | Layout 2 | Layout 3 | Layout 4 |
|---|---|---:|---:|---:|---:|---:|---:|
| C | Portable | -0.66% | +1.01% | -1.16% | +0.06% | -0.29% | -0.06% |
| C | AVX-512 | -0.08% | -0.54% | -0.01% | -0.04% | -0.09% | +0.46% |
| FeCH | Portable | -0.94% | +0.12% | -0.35% | -0.94% | -0.95% | -0.32% |
| FeCH | AVX-512 | -0.14% | -0.85% | -0.67% | -0.71% | -0.48% | -0.78% |

Each entry is a median paired time change from the starting build with matching linker settings. The initial comparison uses `f98b5af` and the final one uses `eab90d4`. The first two columns of changes use the full 3,000-step, nine-pair matrix. The layout checks use 1,000 steps, seven pairs and four workers. Use the same protocol driver, adding `--cases carbon sparse --modes plain --steps 1000 --repeats 7`. For each layout build both revisions with `cargo rustc --release --locked --offline --bin rusty-md -- "-Clink-arg=-Wl,--shuffle-sections=.text.*=$seed"` and point the driver at those release directories.

As an additional check, run the plain 1,000-step inputs pinned to a single core with one worker. These separate counter runs include setup and exit. Use `--emit` as below to create a fresh directory, adding `--steps 1000`. After one warmup, alternate five pairs of the standard releases under `taskset -c 8 perf stat -e cycles:u,instructions:u,branches:u,branch-misses:u -- "$new/rusty-md" --backend portable --workers 1 target/protocols/carbon.plain.rmd`. Repeat for `sparse.plain.rmd` and AVX-512.

| Case | CPU | Instructions | Cycles | Branches | Branch misses |
|---|---|---:|---:|---:|---:|
| C | Portable | -0.009% | +0.698% | +0.013% | +0.004% |
| C | AVX-512 | -0.028% | +0.016% | -0.015% | -1.220% |
| FeCH | Portable | -0.039% | -0.140% | +0.094% | +2.404% |
| FeCH | AVX-512 | -0.075% | -0.038% | -0.060% | -5.134% |

Plain carbon on Portable took longer in all nine standard pairs, with a median change of +1.01%. Across four link layouts it ranged from −1.16% to +0.06%. Retired instructions fell slightly in all four comparisons while cycles rose 0.70% for Portable carbon. The results are sensitive to placement, and we cannot attribute all the variation. With energy observations every 100 steps, Portable took 0.83% longer on carbon and 0.39% longer on FeCH. The earlier full matrix had changes of −0.62% and −0.34% for those workloads. No benchmark-specific build flags or kernel settings were adopted.

## Fixed-count NVE checks

The following controls measured the initial implementation at `f98b5af`. The fixed-count driver uses 1 fs, energy every 100 steps, Maxwell initialization at 300 K (seed 4815) and 50 excluded warmup steps. Each team member is pinned individually. Compare paired runs only with identical active worker counts, rebuilds, final entry counts and reported kinetic energy. Time columns are median ± MAD. Throughput uses this driver's 1 fs timestep.

| System | CPU | Workers | Steps | Pairs | Before µs/step | Now µs/step | Before µs/day | Now µs/day | Paired change (pp MAD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C | AVX-512 | 1 | 300 | 9 | 455.57 ± 0.64 | 455.11 ± 1.30 | 0.18965 | 0.18984 | -0.25% ± 0.42 |
| FeCH | AVX-512 | 1 | 150 | 9 | 1580.64 ± 2.46 | 1578.76 ± 4.00 | 0.05466 | 0.05473 | +0.01% ± 0.29 |
| C | AVX-512 | 4 | 1200 | 13 | 122.55 ± 0.42 | 122.59 ± 0.36 | 0.70502 | 0.70477 | -0.14% ± 0.58 |
| FeCH | AVX-512 | 4 | 600 | 13 | 318.96 ± 0.29 | 321.32 ± 1.03 | 0.27088 | 0.26889 | +0.53% ± 0.18 |
| C | Portable | 1 | 300 | 9 | 2640.36 ± 8.00 | 2648.17 ± 3.75 | 0.03272 | 0.03263 | +0.21% ± 0.26 |
| FeCH | Portable | 1 | 150 | 9 | 5300.84 ± 4.59 | 5351.61 ± 15.80 | 0.01630 | 0.01614 | +0.79% ± 0.03 |
| C | Portable | 4 | 1200 | 13 | 653.52 ± 0.91 | 656.54 ± 1.81 | 0.13221 | 0.13160 | +0.32% ± 0.14 |
| FeCH | Portable | 4 | 600 | 13 | 1592.23 ± 2.99 | 1601.29 ± 3.77 | 0.05426 | 0.05396 | +0.64% ± 1.00 |
| NiBN | AVX-512 | 4 | 500 | 9 | 42.10 ± 0.08 | 42.10 ± 0.08 | 2.05226 | 2.05216 | -0.01% ± 0.35 |
| YC | AVX-512 | 4 | 900 | 9 | 23.42 ± 0.02 | 23.40 ± 0.04 | 3.68874 | 3.69233 | -0.13% ± 0.23 |
| NiBN | Portable | 4 | 500 | 9 | 170.78 ± 0.49 | 171.65 ± 0.63 | 0.50593 | 0.50336 | +0.45% ± 0.17 |
| YC | Portable | 4 | 900 | 9 | 97.73 ± 0.24 | 97.49 ± 0.19 | 0.88410 | 0.88622 | -0.22% ± 0.08 |

For the longer NVE comparisons, let `old` and `new` name the two release directories. The fixed-count driver uses the historical `assets/nep` location for these measurements. The original cases require the development inputs.

```sh
for cpu in portable avx512; do
    python3 tools/compare_binaries.py "$old/rmd-bench" "$new/rmd-bench" \
      --backend "$cpu" --workers 4 --cpus 8,9,10,11 --case nep:C 1200 --case nep:FeCH 600 --repeats 13
    python3 tools/compare_binaries.py "$old/rmd-bench" "$new/rmd-bench" \
      --backend "$cpu" --workers 1 --cpus 8 --case nep:C 300 --case nep:FeCH 150 --repeats 9
    python3 tools/compare_binaries.py "$old/rmd-bench" "$new/rmd-bench" \
      --backend "$cpu" --workers 4 --cpus 8,9,10,11 --case nep:C 600 --case nep:FeCH 300 \
      --case nep:YC 900 --case nep:NiBN 500 --repeats 9
done
```

The last command was a pilot including two other models. Its four-worker carbon changes were +0.27% on Portable and +0.03% on AVX-512. FeCH changed by +0.87% and +0.82%. The table reports the longer carbon and FeCH reruns and the other models from the pilot.

For separate one-core counter checks, repeat the following with both binaries on each backend, using `nep:C` for 300 steps or `nep:FeCH` for 150 steps. Five measurement windows exclude setup and the 50-step warmup.

```sh
RMD_CPUS=8 python3 tools/counters.py --events basic -- \
  "$new/rmd-bench" nep:FeCH portable 1 150 5 50 nve
```

Retired instructions changed by −0.009% (C) and −0.038% (FeCH) on Portable and by −0.029% and −0.078% on AVX-512. User cycles changed by +0.20% and +1.03% on Portable, +1.71% and +0.06% on AVX-512. The tiny instruction changes and identical rebuild and work checks give little evidence for new per-atom work. Timing can still change with code placement, scheduling and clock rate.

To vary code placement while retaining identical source and compiler settings within each revision, link both with LLD using `cargo rustc --release --locked --offline --bin rmd-bench -- "-Clink-arg=-Wl,--shuffle-sections=.text.*=$seed"` for seeds 1 through 4. Compare matching seeds with the four-worker command using 600 C steps, 300 FeCH steps and seven pairs. No placement flag was used in the main timings or adopted by the project.

| Paired NVE time change | Layout 1 | Layout 2 | Layout 3 | Layout 4 |
|---|---:|---:|---:|---:|
| C, Portable ×4 | +0.75% | +0.79% | −0.62% | −0.63% |
| FeCH, Portable ×4 | +0.92% | +0.26% | −0.43% | −0.64% |
| C, AVX-512 ×4 | −0.16% | +1.02% | −0.11% | +1.28% |
| FeCH, AVX-512 ×4 | −0.37% | +1.15% | +0.05% | +0.47% |
| FeCH, Portable ×1 | +1.88% | +0.95% | +0.25% | −0.15% |

The last row repeats the 150-step portable FeCH run with one worker, seven pairs per layout. In the regular build, its +0.79% paired slowdown was repeatable. All five comparisons change sign under relinking. The three portable NEP kernel variants retained their original machine-code sizes. These checks show sensitivity to placement but cannot fully attribute every fraction of a percent. We kept the standard release settings. The initial four-worker NVE results include the small slowdowns in the table.

### NVE recheck of the final code

The final code at `eab90d4` also ran the four-system pilot command above with nine pairs, four workers and a 1 fs step. On these shorter runs all paired median changes were within 1.8% of baseline. Code placement and run length both affect comparisons near 1%.

| System | CPU | Before µs/step | Now µs/step | Now µs/day | Paired time change |
|---|---|---:|---:|---:|---:|
| C | Portable | 652.42 ± 2.02 | 651.27 ± 1.47 | 0.13266 | -0.30% ± 0.18 |
| FeCH | Portable | 1606.86 ± 9.68 | 1579.95 ± 8.20 | 0.05469 | -1.54% ± 0.65 |
| YC | Portable | 100.77 ± 0.36 | 99.35 ± 0.16 | 0.86962 | -1.70% ± 0.08 |
| NiBN | Portable | 177.94 ± 0.79 | 175.01 ± 0.69 | 0.49368 | -1.77% ± 0.18 |
| C | AVX-512 | 123.54 ± 0.37 | 123.45 ± 0.63 | 0.69986 | -0.18% ± 0.26 |
| FeCH | AVX-512 | 323.43 ± 1.24 | 319.56 ± 0.49 | 0.27037 | -1.04% ± 0.41 |
| YC | AVX-512 | 24.57 ± 0.05 | 24.45 ± 0.08 | 3.53390 | -0.36% ± 0.50 |
| NiBN | AVX-512 | 43.30 ± 0.05 | 43.32 ± 0.03 | 1.99446 | +0.06% ± 0.52 |

## Public input check

The [synthetic protocol runs](public-runs.csv) used the same binaries and settings with `--modes io --repeats 5`. The [public RDF checks](public-rdf.csv) used `--repeats 5` and the same three team sizes. Both sets include the starting build for compatible cases. The script driver checked the final state and all four output files. The generated inputs in the checkout allow repeating the after measurements without the original development data.

| Protocol | CPU | Atoms at start | Time (s) | MAD | µs/step | µs/day | Change from baseline |
|---|---|---:|---:|---:|---:|---:|---:|
| Carbon NHC | Portable | 216 | 1.3751 | 0.48% | 458.35 | 0.09425 | +0.52% |
| Carbon NHC | AVX-512 | 216 | 0.2591 | 0.10% | 86.38 | 0.50010 | -7.68% |
| FeCH SVR | Portable | 2362 | 0.7433 | 0.17% | 247.76 | 0.08718 | -35.94% |
| FeCH SVR | AVX-512 | 2362 | 0.2448 | 0.38% | 81.61 | 0.26468 | -62.29% |
| Fe/C growth | Portable | 160 | 0.2641 | 0.06% | 88.03 | 0.49075 | -4.91% |
| Fe/C growth | AVX-512 | 160 | 0.0675 | 0.11% | 22.51 | 1.91906 | -12.53% |

A [nine-pair recheck](public-stability.csv) of the synthetic carbon protocols used `--cases carbon hold production ramp flat-nhc --modes io --steps 3000 --repeats 9`. The 3,000-step time change narrowed to +0.08% on Portable and remained −7.62% on AVX-512. Portable flat NHC took 0.91% longer than a constant target and AVX-512 took 0.18% less. The heating ramp increased elapsed time 2.35% and 2.24%, respectively. The portable replay counted 133 list builds during heating and 81 under both constant and flat targets.

The synthetic `hold` control stays at 300 K for 1,000 steps before recording the same 3,000-step window. Its Portable wall time rose 1.47% in the first public comparison and 1.57% ± 0.10 percentage points in the recheck. Both builds used 4,001 forces, 30 energy evaluations, 110 list builds and 69,004 final entries, with identical output files. To test placement sensitivity, use the four layouts above and seven pairs with `--modes io`. Run `--cases carbon --steps 1000` on both backends and `--cases hold --steps 3000` on Portable.

| Public case | CPU | Layout 1 | Layout 2 | Layout 3 | Layout 4 |
|---|---|---:|---:|---:|---:|
| Carbon | Portable | +0.18% | +0.11% | −0.09% | +0.55% |
| Carbon | AVX-512 | −7.01% | −6.77% | −6.67% | −6.80% |
| Hold | Portable | +1.17% | +1.78% | +1.09% | +1.53% |

To isolate the extra initial segment we repeated the Portable hold with and without a single energy read (`let remembered = total` immediately after `run 1000 steps`). Both variants were faster than baseline in the diagnostic directory. We then held the entire script constant and varied only the launch paths. Median paired changes and MAD in percentage points over five pairs after warmup were

| Absolute working-directory length | `hold.io.rmd` | `hold.rmd` |
|---|---:|---:|
| 45 bytes, same length as the benchmark directory | +1.38% ± 0.21 | +1.42% ± 0.06 |
| 61 bytes | −2.28% ± 0.36 | −4.41% ± 0.12 |

To repeat this check, generate the public inputs with `--emit` as below. Copy the same `hold.io.rmd` to both names in two fresh directories of the corresponding lengths. It contains absolute model and structure paths. Run `taskset -c 8-11 "$new/rusty-md" --backend portable --workers 4 hold.io.rmd` in each directory with the corresponding filename and both release binaries. Use absolute paths to the executables. As in the primary measurement, start with the four output files absent, alternate binary order and shuffle cases within each repetition. All standard output and file bytes agreed. The change in sign shows sensitivity to the launch paths. These measurements do not identify the exact mechanism. The primary tables retain the original protocol timings.

## How to reproduce

These drivers need a release build, Python 3.10 or later and Linux CPU affinity. The simulation has no external Rust dependencies. Choose available physical cores, preferably on one cache, and select each backend explicitly. For a machine without AVX-512, use only `--backend portable`.

```sh
cargo build --locked --offline --release --bins --lib
tools/build_drivers.sh
models=tests/fixtures/synthetic/nep
python3 tools/protocol_bench.py target/release --models "$models" \
  --backend portable avx512 --cpus 8,9,10,11 --steps 3000 --repeats 9 >target/scripts.csv
python3 tools/rdf_compare.py target/release --models "$models" \
  --backend portable avx512 --cpus 8,9,10,11 >target/rdf.csv
```

The [public inputs](../tests/fixtures/synthetic) use [analytic cells and synthetic networks](../tools/fixture_corpus.py). Their parameters have no physical validity. The measured development corpus used separately supplied C and FeCH directories with `model.xyz` and `nep.txt`, and the Fe/C fit in `FeC_set_5/nep.txt`. Those files and the original development history are local. With authorized copies, change `models` to their parent directory. The programs use the same commands and output checks with either corpus. The public cases have different geometries and networks, so expect different timings.

To compare two revisions, compile each in a separate directory with identical profiles. Run `tools/build_drivers.sh /path/to/old/target/release` from the new checkout to compile the same control and histogram drivers against the old library. Add `--before /path/to/old/target/release` to the protocol command. Put the old release directory **before** the new directory in the RDF command. Both builds must have the Rust API for edits, protocols and measurements. The old CLI need only support single-ensemble protocols.

To inspect a particular input, generate a new directory and run the actual CLI.

```sh
python3 tools/protocol_bench.py target/release --models tests/fixtures/synthetic/nep \
  --backend portable --cpus 8,9,10,11 --emit target/protocols
target/release/rusty-md --backend portable --workers 4 target/protocols/production.io.rmd
```

To inspect work counts, use the generated inputs in a disposable directory. This replay writes the normal files again, replacing the outputs of the previous run. For example, run

```sh
target/release/protocol-work portable 4 target/protocols/*.io.rmd
```

The generator resolves input paths and creates an Fe slab. Generated scripts write relative to their directory. In timed runs each invocation starts with absent destinations. Pass `--raw target/trials.csv` with a fresh file name for individual process times. Use `--cases carbon sparse --modes plain io` for a smaller subset. Validation stays enabled for all modes.

## Timing method

The starting commit was `bc7f47009b5e696f25aac213cc8c8ed0227f4a5e`. The primary tables use the final simulation and CLI code at `eab90d4445240f50f0e7d1283a5b9951b08cd72f`. An earlier run at `f98b5af2605d0ff2a6e11a19e0e80ba9f69b08ae` predates the captured-scalar optimization. These hashes are from the development checkout. All builds used rustc 1.100.1, LLVM 23.1.5, the locked offline release profile with line tables, no extra compiler flags, no profiling features and no external crates. The CPU was an AMD Ryzen 9 9955HX on Linux x86-64. A shared affinity mask restricted the runner and its children to physical CPUs 8–11 on one L3. Each simulation used four workers including the caller. The size of an active subset can vary with work.

[The driver](../tools/protocol_bench.py) ran one complete unrecorded warmup of each case and build, then nine repetitions. It shuffled protocols in each group and alternated old-first and new-first order by repetition. The timer surrounds a fresh subprocess through exit, including startup, file reads, parsing, list and force setup, simulation, serialization, buffered writes, final flush and teardown. Files reside under the local `target/` directory. This measures writes to the OS page cache without requesting durable storage. Input generation, output validation and cleanup happen outside the timer.

- `api` runs the [Rust control](../tools/protocol_api.rs). Its internal timer surrounds only `advance`, excluding setup and the initial force. The CSV also records its full process time.
- `plain` runs the CLI with the same physical settings and one final state report.
- `thermo` adds a sampled total energy every 100 steps. It includes the cost of reductions and scheduled boundaries.
- `analysis` adds one 128-bin RDF to 7 Å and one MSD every 100 steps.
- `io` uses real files. Thermodynamics every 100 steps requests the same energies. Both measurements still sample every 100 steps. Their accumulated results go to separate files every 500 steps, and the trajectory receives a complete extended XYZ frame every 1,000 steps. Differences from `analysis` include formatting, output actions and file system costs.

Each 3,000-step measurement window has 30 thermo rows, 30 samples of each analysis, six writes of each result (768 RDF rows and six MSD rows) and three XYZ frames in the full protocol. An immediate final print checks the step, count, energy, temperature, newest active ID, and a position and velocity component. The driver requires identical final reports across equivalent workloads on each backend, including the API. It checks sample counts, timestamps and lags, finite values, every frame's IDs, and exact file digests across matched builds and repeats. Short output checks cannot prove physical convergence.

For wall time t in seconds and n steps, cost is 10⁶ t / n µs/step. Throughput is 86.4 dt / cost simulated µs per wall day, using the actual dt in fs. The CSV gives the median wall time, cost, throughput, median absolute deviation (MAD) as a percentage of the median, and median paired change in **time** with MAD in percentage points. Pairing compares each repetition to the control named in that row. Differences close to the variation should be interpreted cautiously.

## Inputs and controls

All cases use 0.6 Å skin, Maxwell seed 4815, 100 fs thermostat coupling and SVR seed 507 where applicable.

- `carbon` uses a dense 216-atom diamond cell, NHC at 300 K and dt = 0.5 fs. `sparse` uses 2,418 atoms in the large FeCH box, SVR at 300 K and dt = 0.25 fs.
- `growth` starts with 160 Fe atoms, a 4 × 4 × 5 bcc slab at 2.86 Å lattice spacing, in a fully periodic cell with a vacuum gap. At 700 K under SVR with dt = 0.5 fs, C arrives with velocity −0.015 Å/fs along z every 500 steps. The oldest carbon leaves every 1,000 steps. Six insertions and three deletions leave 163 atoms. Coincident events execute insertion, deletion, sampling and output in order. MSD follows the original Fe atoms and RDF includes the current carbon population.
- `stress` is an accelerated edit stress test. It inserts and immediately removes a distant C every five steps, for 600 insertions and 600 deletions with the same slab, timestep and thermostat. It is separate from the growth workload.
- `production` first runs 1,000 carbon NHC steps, switches to NVE and starts the measurements at that state. Its `hold` control stays in NHC at the boundary. All 4,000 steps count toward timing.
- `ramp` uses carbon NHC from 300 K to 1,300 K in 1 ps and holds for 0.5 ps. Its control is `carbon.io`. The `svr` control uses the same carbon case at 300 K with SVR. `sine` drives SVR through three periods of 300 + 30 sin(2π t / 500 fs) K. Changing the prescription changes the physics, neighbor work and kinetic response. The extra `flat-nhc` and `flat-svr` controls set the amplitude in the live expression to zero to measure evaluation on the same trajectory.

## RDF measurements

The [histogram driver](../tools/rdf_bench.rs) times `Measurement::sample` on an initialized simulation, including current-coordinate preparation, histogram work, normalization and accumulation. Each process warms up three times. [The comparison](../tools/rdf_compare.py) drops one complete run per binary, alternates the order over seven pairs, and checks weighted histogram sums. Fixed cases time 120 carbon or 12 FeCH samples. The changing-population cases time 12 samples, alternating deletion and reinsertion of the last row with fresh IDs. These timers exclude the edits themselves. The full scripts above include edit costs. One, two and four workers use the corresponding prefix of the CPU list.

The original serial traversal computed reciprocal bounds for every pair. In sampled user cycles at 7 Å, rounding bounds with floor and ceil accounted for about 22% on carbon and 54% on FeCH. Reusing the force list where every prepared species pair covers the analysis radius avoids most candidate work. At 10 Å both systems need an independent search. On dense carbon the first linked-cell-only prototype took 861 µs on one portable worker. Streaming the reciprocal slabs reduced it to 714 µs, and using the bounded bin range for conversion brought it near 600 µs. A sparse cell benefits from a separate spatial index. The [algorithm](ARCHITECTURE.md#sampling-radial-distributions) uses geometric coverage and the number of candidate edges to choose traversal and parallelism. [Exhaustive tests](../tests/rdf.rs) check individual bins, including one-ULP neighbors of shell edges and the outer cutoff.
