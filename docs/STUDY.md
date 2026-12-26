# CPU trajectory performance in development version 0.1.0

This study reports the checkpoint at `9a56ddd`. See the [current performance report](RESULTS.md) for the comparison at `cdbec3b`, including the subsequent geometry corrections.

With eight AVX-512 workers on **Zen 5**, the 217-atom FeC diagnostic delivered **2.097 µs/day** at 300 K and **2.078 µs/day** at 1,300 K. Relative to the starting commit, the wall time per step fell by 23.51% and 24.73%. Across the main NEP suite it fell by 26.18% on AVX-512 and 29.60% on Portable CPU.

The comparison covers 930 settings, three revisions and 19,530 trajectories, with 74,341,050 measured steps. The optimized median beat both baselines in 930 settings, including [474 of 474 held-out settings](#held-out-evaluation). [Repeat checks](#confirmation-after-the-first-evaluation) include all margins under 10% and earlier regressions. [Reproduction commands](#reproduction) include shorter alternatives to the full study.

[FeC timings](#fec-set-5-with-217-atoms) · [Profiles](#where-the-time-goes) · [Scaling](#scaling-and-workload-spread) · [Held-out results](#held-out-evaluation) · [NHC cost](#thermostat-cost) · [Reproduction](#reproduction)

## Matched comparison

| Revision | Meaning |
| --- | --- |
| `16d1018` | Actual starting commit, including the [boundary and strong-coupling defects](VALIDATION.md#exact-endpoints-and-degenerate-contacts) |
| `d37b91a` | Corrected numerical baseline with exact decisions, overlap protection and subcycled four-link NHC |
| `9a56ddd` | Optimized implementation with further numerical refinements, including a different symmetric chain splitting |

The [full results](study.csv) record each of the 930 settings for all three revisions. [The earlier study](PERFORMANCE.md) and its CSVs cover development through the starting commit. The [log](EXPERIMENTS.md#development-version-010) includes preliminary timings of both unchanged archives. The comparison here uses one timing driver across the three libraries.

* The **host** uses a Ryzen 9 9955HX, Zen 5, Linux 7.3.6 x86-64, 16 physical cores with SMT enabled, performance governor and boost. Each core has 48 KiB L1 data and 1 MiB L2. CPUs 0–7 share 32 MiB L3 and 8–15 share another 32 MiB. The Linux driver pins each thread to its own core in that order before warmup. The caller counts as one worker. The requested budget includes workers left idle on a phase.
* **Builds** use Rust 1.100.1 and LLVM 23.1.5 in Cargo’s release profile with line tables. All builds used the lockfile and offline mode. The comparison used no global CPU flags, Cargo features or profiling instrumentation. Both backends are in the same binary for each revision.
* **Timing** covers one call to `run` with a monotonic wall clock. Include all measured steps, integrator work, synchronization, reductions, sampling and natural list builds. Exclude input, setup, initial force, warmup and file I/O. Restart each repeat from identical inputs. Use 1 fs throughout. Unless specified, start with 50 warmup steps, skin 0.6 Å, energy every 100 steps and Maxwell seed 4815. Default NVE starts are 35 K for pairs and 300 K for NEP. SVR seed is 507.
* Each of **seven repeats** shuffles settings within a group of suites, then runs the three revisions consecutively in random order for each setting. Check active force workers, rebuilds, final entry count and printed kinetic energy for repeatability **within** a revision. The numerical fixes, summation order and trajectory divergence can change work across revisions. Check forces independently at identical configurations [on the diagnostic paths](VALIDATION.md#forces-on-the-thermal-diagnostic-trajectories).
* Report the **median** ± median absolute deviation (MAD), with no outlier filtering. At 1 fs the simulated µs/day are 86.4 divided by wall µs/step. Time changes use ratios of medians and geometric means across settings unless marked paired. The CSV also gives the median of seven within-repeat percentage changes relative to the start, their MAD in percentage points, extremes and the percentage of measured steps rebuilding. MAD describes observed spread. It gives no confidence level. Short trials, boost and code placement limit the interpretation of small changes.

### Sensitivity to differences in trajectory and work

At 1 fs small changes in arithmetic can change a later neighbor list. Per repeat the three revisions executed 3,540,050 timed steps and rebuilt 195,308, 195,356 and 195,507 times respectively. All 30 dense pair and 110 main NEP settings agreed across revisions on rebuild count and final list size. For the primary comparison the table progressively adds equality checks. Changes are percentages of wall time per step. Reproduce with `tools/study_overview.py --work` as [below](#comparing-three-revisions).

| Required matches across revisions | Settings | Optimized vs start | Optimized vs corrected |
| --- | ---: | ---: | ---: |
| All primary settings | 930 | −35.59% | −36.85% |
| Equal timed rebuilds and final entry count | 893 | −35.57% | −36.84% |
| Also equal final kinetic energy to the printed 12 decimals | 433 | −38.77% | −40.24% |
| Also equal final active force workers | 404 | −36.17% | −37.56% |

The endpoint comparisons check sensitivity to the work measured. Matching endpoints cannot establish identical trajectories. Only six primary settings changed the frequency of rebuilds by more than one percentage point relative to either baseline. All were the [finite BN flakes](VALIDATION.md#finite-flakes-and-periodic-sheets), where the 1 fs step poorly resolves close contacts. In the largest change, four AVX-512 workers rebuilt on 230, 239 and 314 of 320 steps. The [held-out comparison](#held-out-evaluation) keeps all six.

### Sensitivity to reference agreement

We replayed the initial state, warmup and every timed step for each revision at 1,926 settings. The [external checks](VALIDATION.md#replay-benchmark-configurations) passed on all 5,264,400 states at `9a56ddd`. Each historical revision had at least one discrepancy at the same 146 settings. These include the [142 translation cases](VALIDATION.md#historical-translation-errors) and all four settings for [the 2,940-atom dimer test](VALIDATION.md#dimer-virial-at-initialization) in the occupancy sweep. All reported full-suite results retain these timings.

To check how much these discrepancies affect the conclusions, compare medians again within settings that passed at all three revisions. Each setting contributes once to the geometric mean for its suite. The two held-out rows are subsets of the primary study.

| Suite | All settings | All three pass | Faster than both among passing settings | vs start | vs corrected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary | 930 | 868 | 868 | −35.53% | −36.74% |
| All held out | 474 | 432 | 432 | −32.83% | −34.23% |
| Final 16 held out | 96 | 72 | 72 | −37.13% | −37.20% |
| Occupancy | 384 | 380 | 380 | −44.93% | −47.81% |
| Supplementary training | 612 | 532 | 529 | −34.31% | −36.43% |

On the 432 passing held-out settings, Portable time fell 27.83% vs the start and 29.20% vs the correction. AVX-512 time fell 37.49% and 38.90% respectively. The 30 dense pair and 110 main NEP settings passed at all three revisions.

## FeC set 5 with 217 atoms

Use eight workers, NHC with target equal to the nominal initial Maxwell temperature, τ = 100 fs, seed 4815, 0.6 Å skin and energy every 100 steps. Each of seven runs has 1,000 warmup and 4,000 timed steps. Values are wall µs/step ± MAD followed by simulated µs/day in parentheses. Build counts follow the column order and exclude the initial build and warmup.

| CPU | K | Start | Corrected | Optimized | Rebuilds | vs start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portable | 300 | 237.34 ± 0.33 (0.364) | 237.20 ± 0.47 (0.3642) | 165.84 ± 0.28 (0.521) | 149 / 149 / 149 | -30.13% |
| Portable | 1300 | 246.11 ± 0.57 (0.3511) | 245.69 ± 0.66 (0.3517) | 166.86 ± 0.55 (0.5178) | 400 / 401 / 400 | -32.20% |
| AVX-512 | 300 | 53.87 ± 0.19 (1.604) | 54.46 ± 0.08 (1.586) | 41.20 ± 0.08 (2.097) | 149 / 149 / 149 | -23.51% |
| AVX-512 | 1300 | 55.25 ± 0.04 (1.564) | 56.41 ± 0.30 (1.532) | 41.58 ± 0.07 (2.078) | 398 / 399 / 404 | -24.73% |

In 28 of 28 individual comparisons the optimized code was faster than the start, and in 28 of 28 it beat the corrected baseline. At 300 and 1,300 K, respectively, paired AVX-512 time changes were −23.43 ± 0.25% and −24.78 ± 0.08% from the start, and −24.30 ± 0.16% and −26.40 ± 0.26% from the corrected version. The MADs are in percentage points.

The optimized AVX-512 trajectory rebuilt on 3.725% of steps at 300 K and 10.1% at 1,300 K. The warmer cluster finished with 17,390 entries, compared with 17,790 at 300 K. On Portable CPU the rebuild rates were 3.725% and 10%. Separate [energy, force and virial checks](VALIDATION.md#forces-on-the-thermal-diagnostic-trajectories) cover every measured frame on both backends.

**Clock variation matters on this host.** A separate counter run repeated the same 300 K AVX-512 trajectory 768 times at `a0d0304`. Median CPU time per core and step tracked median wall time to within 0.1 µs in each block of 96 trials. From the first block to the last, median time rose from 37.63 to 41.36 µs/step while cycles divided by CPU time fell from 4.41 to 3.98 GHz. Median total cycles per step changed from 1.324 to 1.316 million. All trials reproduced the same printed kinetic energy, entry count and build count. This is why we compare nearby runs in randomized order and report sustained timings. A short sequence after a different load can give a very different result.

### Sustained runs

As a separate check, repeat the same diagnostic 128 times per setting with a fresh shuffle. Also run seven longer trajectories per setting with the original warmup and 40,000 continuing measured steps. S, C and O denote starting, corrected and optimized. All time columns use µs/step ± MAD. The two 32-repeat columns use contiguous blocks of the shorter runs. Throughput and build counts refer to the 40,000-step trials.

| CPU | K | Rev | 128 repeats | First 32 | Last 32 | Longer run | µs/day | Rebuilds |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | S | 53.773 ± 0.151 | 53.463 ± 0.144 | 54.013 ± 0.137 | 53.952 ± 0.095 | 1.6014 | 1472 |
| AVX-512 | 300 | C | 54.388 ± 0.159 | 54.086 ± 0.245 | 54.545 ± 0.113 | 54.420 ± 0.120 | 1.5876 | 1480 |
| AVX-512 | 300 | O | 40.626 ± 0.125 | 40.428 ± 0.142 | 40.789 ± 0.090 | 40.686 ± 0.079 | 2.1236 | 1478 |
| AVX-512 | 1300 | S | 55.216 ± 0.176 | 54.955 ± 0.155 | 55.485 ± 0.080 | 55.311 ± 0.022 | 1.5621 | 4004 |
| AVX-512 | 1300 | C | 56.459 ± 0.248 | 56.226 ± 0.240 | 56.679 ± 0.206 | 56.485 ± 0.090 | 1.5296 | 3996 |
| AVX-512 | 1300 | O | 40.920 ± 0.118 | 40.728 ± 0.123 | 41.100 ± 0.104 | 41.372 ± 0.064 | 2.0884 | 4000 |
| Portable | 300 | S | 237.304 ± 0.727 | 235.958 ± 0.725 | 238.061 ± 0.359 | 237.718 ± 0.141 | 0.3635 | 1449 |
| Portable | 300 | C | 237.188 ± 0.656 | 235.705 ± 0.518 | 238.149 ± 0.271 | 237.820 ± 0.526 | 0.3633 | 1454 |
| Portable | 300 | O | 165.583 ± 0.505 | 164.842 ± 0.442 | 166.284 ± 0.245 | 166.472 ± 0.219 | 0.5190 | 1463 |
| Portable | 1300 | S | 245.977 ± 0.699 | 244.812 ± 0.546 | 246.872 ± 0.349 | 244.837 ± 0.151 | 0.3529 | 4013 |
| Portable | 1300 | C | 245.587 ± 0.564 | 244.385 ± 0.845 | 246.411 ± 0.376 | 243.767 ± 0.366 | 0.3544 | 3995 |
| Portable | 1300 | O | 166.594 ± 0.529 | 165.868 ± 0.459 | 167.263 ± 0.220 | 167.331 ± 0.577 | 0.5163 | 4015 |

The optimized AVX-512 time changes relative to the starting commit were -24.45% and -25.89% at 300 K and 1,300 K in the 128-repeat check and -24.59% and -25.20% in the longer runs. All 128 repeats per setting reproduced the corresponding primary build count, final entry count and printed kinetic energy. In the longer runs, compare every rebuild, the initial configuration, step one, every 25th step and the final configuration with NEP_CPU. All 52,042 frames passed, including warmup. Maximum differences in energy, virial and force were 3.87e-12 eV, 6.39e-12 eV and 1.63e-12 eV/Å. All twelve endpoints agreed with the respective throughput builds.

## Where the time goes

Take separate traces with identical controls. Each trace uses the same continuing trajectory, advancing one step per segment. Classify **individual** steps by the change in the neighbor-build counter. Within each repeat average the indicated steps, then take the median over repeats. All intervals below are in µs. Independently summarized intervals need not add to a separately summarized total. These profiles include timer overhead and segment boundaries. The previous section gives the uninstrumented end-to-end times.

### Descriptor construction and differentiation

The detailed `profile` build times each site. Compare `6911521` (instruments the corrected baseline) and `9a56ddd`. The table gives **mean time per worker** on reuse steps. Forward includes geometry, basis values and derivatives, harmonic values and moments. The moment contraction is a subset of forward. Invariants and the network each include both directions. Reverse includes edge derivatives and force scatter.

| CPU | K | Revision | Forward | of it moments | Invariants | Network | Reverse | Assignment |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | Corrected | 19.46 | 3.83 | 5.60 | 11.06 | 10.55 | 50.05 |
| AVX-512 | 300 | Optimized | 15.25 | 3.95 | 3.80 | 9.84 | 10.04 | 42.47 |
| AVX-512 | 1300 | Corrected | 18.92 | 3.78 | 5.64 | 11.08 | 10.36 | 49.52 |
| AVX-512 | 1300 | Optimized | 14.94 | 3.86 | 3.76 | 9.78 | 9.75 | 41.73 |
| Portable | 300 | Corrected | 91.61 | — | 12.54 | 55.70 | 44.10 | 207.79 |
| Portable | 300 | Optimized | 61.56 | — | 13.43 | 43.81 | 36.51 | 159.21 |
| Portable | 1300 | Corrected | 90.64 | — | 12.74 | 56.23 | 43.40 | 206.71 |
| Portable | 1300 | Optimized | 62.25 | — | 13.51 | 44.14 | 36.02 | 159.84 |

Forward work contributed the largest absolute saving. On AVX-512 at 1,300 K it fell by 3.99 µs per worker and the reverse work by 0.61. On reuse steps at 300 K the optimized code skipped 293 of 2,404 radial packets on average. Radial lane occupancy rose from 78.1% to 88.9% across evaluated packets. Angular occupancy went from 72.2% to 73.2% with 9.7 packet merges per step. Batches of centers fell from 74.4 to 34.7. At 1,300 K the optimized occupancy was 88.9% and 73.6%. Portable forward time fell by 32.8% and 31.3% at 300 and 1,300 K, leaving the network a substantial cost.

* Move the constant in each cutoff-weighted Chebyshev expansion into order zero using an exact sum at setup. Evaluate each polynomial and derivative together. Computing the independent term of the derivative recurrence first shortens its dependency chain. Separate the independent vector distances from the basis work.
* Tile both orientations of the radial projection. Reuse an input broadcast across the live outputs. Store the angular adjoints in consumption order, factor common terms in the generated contractions and compute only the live part of the last channel tile. Separate rarely used displacement and repulsion vectors from the four ordinary vectors per packet.
* For up to ten angular channels accumulate the projections and derivatives directly as each Chebyshev order is generated. Wider projections use tiles. If unused lanes are common, check for two partial packets per site with disjoint masks after reversing the second. Join them after projection to keep the separate species coefficients and cutoffs. Split their angular contributions before adding radial forces. [Packet tests](VALIDATION.md#forces-and-geometry) include changing masks without a rebuild.
* Within each assignment, stable grouping by center species lets up to eight sites share a weight broadcast through forward and reverse network sweeps. Use these same eight sites as the SIMD lanes for a last group of one to three angular channels. Reuse component and moment buffers. Bound the estimated eight-site working set at 768 KiB, falling back to smaller batches. Portable CPU uses four-neighbor packets. Both backends use a [rational tanh approximation](VALIDATION.md#elementary-functions).

At checkpoint `419511e`, with the larger eight-site limit and shared angular tails, eleven AVX-512 workloads on one worker took 1.43% less time across twelve executable layouts (0.26 percentage points MAD, 110/132 comparisons faster than `e358a23`). A larger limit lost time as working sets approached the 1 MiB L2. There is a memory cost. On 216-atom carbon the median peak resident size rose from 7.12 to 10.96 MiB at eight workers and 9.77 to 16.04 MiB at sixteen. These are whole-process high-water marks from `/usr/bin/time` across five runs with 50 warmup and 100 NVE steps. The largest increase on eleven inputs was 8.04 MiB for Diamond at sixteen workers.

Compare the later angular changes with `a0d0304` on six AVX-512 training systems. Each group shows the fraction of potential packets removed by joining disjoint lane masks, old → new live lane occupancy (%) and old → new elapsed µs per worker on reuse steps. Take the median of five detailed traces. Columns refer to one and eight workers. The workload and packing can change with the trajectory and partition.

| Case | 1 merged | 1 live % | 1 work | 8 merged | 8 live % | 8 work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mix_FeCH | 38.3% | 32.7 → 53.1 | 2108.89 → 1965.68 | 38.3% | 32.7 → 53.1 | 286.64 → 266.15 |
| ring_C | 0.0% | 62.2 → 99.5 | 494.45 → 357.55 | 0.0% | 62.2 → 97.1 | 67.96 → 50.75 |
| ring_FeCH | 3.6% | 18.5 → 82.3 | 430.92 → 184.82 | 8.6% | 18.5 → 75.6 | 63.63 → 27.87 |
| ring_FeC_set_5 | 0.0% | 18.7 → 99.2 | 378.85 → 193.97 | 10.8% | 18.7 → 88.3 | 52.95 → 29.18 |
| FeCH | 38.3% | 32.8 → 53.1 | 2080.99 → 1938.42 | 2.3% | 32.8 → 83.5 | 277.93 → 160.09 |
| NiBN | 0.0% | 67.3 → 67.3 | 188.72 → 188.32 | 2.5% | 67.3 → 69.0 | 26.20 → 25.51 |

#### Short environments

With few neighbors per species, vectorizing across neighbors can leave most lanes empty. The [AVX-512 path](ARCHITECTURE.md) can group five to eight matching sites and assign one lane to each site through the entire computation. Portable uses direct functions of two lengths and their included angle for up to two neighbors. It stores a second copy of the network weights in strips of eight descriptors for the gradient and uses ten hidden neurons per tile.

Compare the previous checkpoint `85f0acb` with `9a56ddd`. Use five detailed traces at eight workers on training inputs. P and V denote Portable and AVX-512. The Centers column gives the number of sites that used the direct or grouped calculation per reuse step. The numeral after each element or fit identifies the cluster size. Mix denotes a mixture of sizes in grouped (g) or shuffled (r) order. Forward, reverse, network and total work are **mean µs per worker on reuse steps**. Work also includes invariants, scatter and timer overhead. Live % gives active radial lanes on AVX-512. Arrows run from the old to the new revision. The last column gives the change in median wall time over seven uninstrumented full runs, including rebuilds.

| Case | CPU | Centers | Forward | Reverse | Network | Work | AVX live % | Step change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mix C g | V | 482.5 | 28.6 → 20.1 | 16.9 → 13.1 | 37.5 → 37.1 | 107.4 → 86.4 | 68.2 → 83.9 | -8.78% |
| Mix C g | P | 252.0 | 83.0 → 76.2 | 53.0 → 47.4 | 211.7 → 171.4 | 410.2 → 350.3 | — | -8.21% |
| Mix Si r | V | 444.1 | 26.9 → 18.9 | 14.9 → 11.5 | 13.5 → 13.6 | 76.7 → 57.7 | 57.1 → 76.6 | -13.32% |
| Mix Si r | P | 252.0 | 65.5 → 61.6 | 39.2 → 35.6 | 75.0 → 56.5 | 219.2 → 192.4 | — | -11.11% |
| Mix YC r | V | 442.8 | 32.1 → 23.3 | 13.8 → 10.7 | 14.8 → 15.6 | 79.9 → 62.3 | 44.8 → 63.6 | -13.21% |
| Mix YC r | P | 252.0 | 71.2 → 64.8 | 36.4 → 32.4 | 76.3 → 69.0 | 215.8 → 198.4 | — | -6.67% |
| C 4 | V | 704.0 | 19.5 → 8.5 | 10.3 → 5.5 | 30.3 → 30.3 | 80.0 → 52.0 | 37.5 → 96.4 | -17.87% |
| C 4 | P | 0.0 | 32.9 → 34.9 | 20.7 → 19.5 | 170.2 → 139.1 | 274.0 → 243.8 | — | -10.48% |
| FeC5 8 | V | 480.0 | 18.0 → 11.3 | 7.9 → 8.0 | 19.2 → 19.5 | 58.9 → 43.9 | 43.7 → 93.7 | -9.50% |
| FeC5 8 | P | 0.0 | 39.9 → 39.8 | 23.4 → 22.7 | 109.1 → 87.6 | 206.6 → 184.1 | — | -9.68% |
| GaAs 3 | V | 384.0 | 15.0 → 5.6 | 7.1 → 3.0 | 5.1 → 4.8 | 37.7 → 18.0 | 15.0 → 46.9 | -43.19% |
| GaAs 3 | P | 480.0 | 28.0 → 15.2 | 11.3 → 1.5 | 25.0 → 21.5 | 83.2 → 53.9 | — | -40.73% |
| Si 6 | V | 448.0 | 13.6 → 8.9 | 6.9 → 5.6 | 7.5 → 7.3 | 39.4 → 25.9 | 62.5 → 96.2 | -13.79% |
| Si 6 | P | 0.0 | 35.6 → 29.7 | 19.5 → 18.9 | 40.4 → 31.3 | 116.8 → 101.7 | — | -12.65% |
| YC 2 | V | 480.0 | 11.7 → 2.7 | 5.5 → 0.9 | 8.3 → 7.9 | 35.6 → 14.3 | 12.5 → 93.8 | -41.44% |
| YC 2 | P | 480.0 | 18.0 → 9.9 | 7.0 → 1.2 | 40.8 → 36.0 | 82.5 → 61.8 | — | -26.67% |

Grouping changes how much work is available to each worker. In the carbon mixture, mean AVX-512 work fell from 107.38 to 86.41 µs while the difference between the slowest and mean grew from 3.34 to 10.71 µs. A consistently full vector does not guarantee a balanced assignment. For YC dimers, reverse work fell from 5.48 to 0.89 µs per worker and the network became the largest cost. The Portable profiler now counts actual scalar slots for one- and two-lane tails, so the two versions' portable occupancy percentages have different denominators.

#### Instruction and data traffic

On the AVX-512 diagnostic trajectory, count user-mode events over the measured windows. Sum across all eight threads before taking the median of seven repeats, then divide by the step count. The same throughput executables support counter collection. The counters cover separate runs. M means millions. Cycles include spin time. FMA gives the share of counted floating-point operations attributable to multiply-add. The last column is the 512-bit fraction among scalar, 128-, 256- and 512-bit operations counted by width. This is separate from utilization of individual lanes. See the [Zen 5 FP event definitions](https://raw.githubusercontent.com/torvalds/linux/master/tools/perf/pmu-events/arch/x86/amdzen5/floating-point.json).

| K | Revision | M cycles | M insns | M loads | M stores | MiB fills | L2 share | M FLOP | FMA | 512 bits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 | Corrected | 1.795 | 6.353 | 1.580 | 0.444 | 10.81 | 98.9% | 26.26 | 87.8% | 85.6% |
| 300 | Optimized | 1.302 | 4.322 | 1.539 | 0.311 | 7.75 | 98.6% | 23.98 | 90.4% | 89.4% |
| 1300 | Corrected | 1.869 | 6.405 | 1.617 | 0.448 | 10.61 | 98.8% | 25.83 | 87.6% | 84.9% |
| 1300 | Optimized | 1.315 | 4.314 | 1.541 | 0.313 | 7.61 | 98.3% | 23.56 | 90.3% | 89.2% |

At 300 K the instruction count fell 32.0%, stores 30.0% and demand fills 28.3%. Load operations fell 2.6%. At 1,300 K demand fills fell 28.3%. Estimate 64 bytes per fill. L2 supplied over 98% of the lines. The [load/store unit events](https://raw.githubusercontent.com/torvalds/linux/master/tools/perf/pmu-events/arch/x86/amdzen5/load-store.json) measure cache activity. They do not measure DRAM traffic. The one-core NVE check on FeC set 5 showed 16.36 → 20.38 counted FP operations per cycle. The eight-worker trajectories used about 9% fewer floating-point operations.


Sample user-space instruction addresses in separate repetitions of the same phases with Linux perf. Classify by innermost resolved, qualified rusty-md function. We resolved the recorded offsets with `llvm-addr2line` 23.1.5, checking both ascending and descending address order. Fractions use all samples for each event including unresolved locations. “Team” includes waiting within team code. The last two columns give the NEP share of demand-fill and store samples.

| CPU | K | Revision | Cycle samples | NEP | Team | Fills in NEP | Stores in NEP |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | Corrected | 50,889 | 87.4% | 10.6% | 97.7% | 95.2% |
| AVX-512 | 300 | Optimized | 36,469 | 89.6% | 8.8% | 98.5% | 97.5% |
| AVX-512 | 1300 | Corrected | 53,662 | 82.6% | 14.9% | 97.7% | 94.2% |
| AVX-512 | 1300 | Optimized | 36,957 | 87.2% | 10.4% | 98.3% | 96.4% |
| Portable | 300 | Corrected | 57,311 | 87.0% | 6.0% | 90.6% | 95.1% |
| Portable | 300 | Optimized | 40,221 | 94.1% | 4.8% | 95.0% | 97.7% |
| Portable | 1300 | Corrected | 57,381 | 86.2% | 6.6% | 91.6% | 95.0% |
| Portable | 1300 | Optimized | 40,443 | 93.6% | 4.8% | 95.7% | 97.7% |

All 24 traces included the caller and all 49 helper threads across the seven independent repeats. Sample counts times the requested periods ranged from 0.973× to 1.029× the totals in the separate counting runs. Event skid, inlining, unresolved addresses and restarts at each repeat limit precision. Use these shares to localize expensive work. The uninstrumented times above determine the speedup.

### Worker balance and synchronization

Use the lighter `profile-workers` build of the optimized library. The next table gives wall times. Force includes dispatch, all assignments and join. List includes the search and kernel preparation. Other includes integration, thermostat, sampling and timing overhead.

| CPU | K | Step | Total | List | Refresh | Force | Reduce | Other |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | reuse | 38.16 | 0.00 | 0.19 | 36.63 | 0.44 | 0.87 |
| AVX-512 | 300 | rebuild | 52.58 | 14.24 | 0.00 | 36.98 | 0.44 | 0.94 |
| AVX-512 | 1300 | reuse | 37.47 | 0.00 | 0.19 | 35.96 | 0.45 | 0.88 |
| AVX-512 | 1300 | rebuild | 51.54 | 14.23 | 0.00 | 35.91 | 0.45 | 0.94 |
| Portable | 300 | reuse | 158.49 | 0.00 | 0.18 | 156.69 | 0.42 | 1.20 |
| Portable | 300 | rebuild | 178.87 | 15.61 | 0.00 | 161.57 | 0.42 | 1.28 |
| Portable | 1300 | reuse | 158.72 | 0.00 | 0.18 | 156.91 | 0.41 | 1.24 |
| Portable | 1300 | rebuild | 182.75 | 15.86 | 0.00 | 165.21 | 0.41 | 1.28 |

Now consider the same calls from the workers' perspective. For each step take the **mean and maximum elapsed assignment**. Start is the latest delay from dispatch to starting work. Join is time from the last assignment finishing until the caller records completion. Gap is maximum minus mean on each step. For the repeatable gap take each worker's median at each matching step across repeats *first*, then compute that step's gap and average the gaps. Rotate the assignment-to-core map through all eight placements for a second estimate. Verify identical assignments, sampling and build steps before pooling rotations.

| CPU | K | Step | Mean | Slowest | Gap | Start | Join | Repeatable | Rotated |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | reuse | 34.87 | 36.39 | 1.55 | 0.31 | 0.07 | 1.23 | 0.97 |
| AVX-512 | 300 | rebuild | 34.89 | 36.74 | 1.87 | 0.31 | 0.07 | 1.48 | 1.12 |
| AVX-512 | 1300 | reuse | 34.16 | 35.62 | 1.46 | 0.47 | 0.11 | 1.18 | 1.25 |
| AVX-512 | 1300 | rebuild | 34.10 | 35.55 | 1.48 | 0.43 | 0.11 | 1.17 | 1.25 |
| Portable | 300 | reuse | 150.94 | 156.44 | 5.81 | 0.32 | 0.10 | 4.47 | 4.80 |
| Portable | 300 | rebuild | 155.99 | 161.31 | 5.32 | 0.27 | 0.11 | 4.50 | 4.71 |
| Portable | 1300 | reuse | 151.08 | 156.65 | 5.47 | 0.34 | 0.10 | 4.03 | 4.30 |
| Portable | 1300 | rebuild | 158.20 | 164.93 | 6.38 | 0.33 | 0.11 | 4.76 | 4.98 |

NEP including dispatch accounted for 96.0% and 96.0% of AVX-512 wall time on reuse at 300 and 1,300 K, and 70.3% and 69.7% on rebuilds. On Portable CPU it accounted for about 99% on reuse. The AVX-512 gap between mean and slowest assignments exceeded dispatch and join delays. Rotating the CPUs retained a repeatable 0.97 µs gap on reuse steps at 300 K and 1.25 µs at 1,300 K. These intervals include any preemption. Clock rates, code placement and system load can make a separate instrumented run faster than its throughput counterpart.

Test whether the slowest assignment can be predicted on a separate run. For each step select the worker with the highest median elapsed time on the seven fixed-placement repeats. On each of eight **new** cyclic rotations measure the elapsed time of that assignment minus the simultaneous worker mean. Also follow the original physical core, which now executes each assignment exactly once, and a single worker chosen for the whole step class by its mean across the training medians. Maximum uses the actual slowest worker in each new step. All four columns give arithmetic means over every step and rotation, in µs. They are separate comparisons and do not sum to elapsed time.

| CPU | K | Step | Maximum | Same assignment | Same CPU | Constant worker |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | reuse | 1.186 | 0.942 | 0.063 | 0.749 |
| AVX-512 | 300 | rebuild | 1.320 | 1.107 | 0.042 | 0.957 |
| AVX-512 | 1300 | reuse | 1.525 | 1.221 | -0.031 | 0.721 |
| AVX-512 | 1300 | rebuild | 1.517 | 1.200 | -0.019 | 0.653 |
| Portable | 300 | reuse | 6.322 | 4.983 | -0.082 | 3.005 |
| Portable | 300 | rebuild | 6.125 | 4.656 | -0.081 | 2.214 |
| Portable | 1300 | reuse | 5.625 | 4.183 | 0.355 | 2.721 |
| Portable | 1300 | rebuild | 6.390 | 4.792 | 0.050 | 1.853 |

Following the assignment captured 79% and 80% of the observed AVX-512 gap on reuse steps at 300 K and 1,300 K. Following the physical CPU gave mean excess times of +0.063 and -0.031 µs. A fixed worker accounted for part of the gap here. Persistent differences between assignments remain measurable after rotating the CPUs. Cache effects, system noise and frequency variation can still change individual steps.

For scale, the next table pools **whole-step wall times** in the seven fixed traces, in µs. Upper percentiles use nearest ranks. The largest values include all interruptions. The wall-clock throughput study above uses uninstrumented calls covering the complete 4,000 steps.

| CPU | K | Step | Median | p95 | p99 | p99.9 | Max |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | reuse | 37.751 | 40.066 | 48.672 | 51.627 | 108.034 |
| AVX-512 | 300 | rebuild | 52.148 | 54.713 | 66.074 | 72.256 | 79.920 |
| AVX-512 | 1300 | reuse | 37.100 | 39.464 | 48.391 | 51.507 | 81.493 |
| AVX-512 | 1300 | rebuild | 51.026 | 53.941 | 64.782 | 79.510 | 98.305 |
| Portable | 300 | reuse | 156.745 | 161.273 | 227.819 | 241.084 | 344.228 |
| Portable | 300 | rebuild | 177.584 | 185.238 | 252.334 | 263.846 | 266.762 |
| Portable | 1300 | reuse | 157.135 | 162.686 | 231.896 | 242.806 | 333.988 |
| Portable | 1300 | rebuild | 180.825 | 188.094 | 260.390 | 270.078 | 272.062 |

Use structural costs from the preceding list to partition contiguous center ranges. Count packet and species work together with the cost per site. This avoids changes to the trajectory from scheduling noise. During tuning the more heterogeneous FeCH system benefited most. Seven eight-worker trials fell from 375.73 to 330.46 µs/step AVX-512 and 997.58 to 926.68 portable. Increasing only the fixed per-center weight slowed synthetic mixtures of clusters and isolated atoms by 23% and 11% respectively. The remaining indivisible unit of threaded work is one site.

We revisited those weights after the last descriptor changes. Fit the relative costs per center, species group, radial packet and angular packet on 18 workloads using cyclic CPU placements. Reducing the group cost by 25% and raising the angular cost by 20% matched the direction of all three fits at 4, 8 and 16 workers. In a separate comparison over 34 AVX-512 inputs at each worker count, the geometric mean of paired time ratios improved by just 0.05% and our uneven workloads slowed by 1.10%. We kept the original weights for this comparison. The [experiment log](EXPERIMENTS.md#exclusive-pair-outputs-and-cache-traffic) gives the measurement and prediction errors.

### Natural rebuilds and preparation

Each entry is wall time **per rebuild** in the detailed traces above. Binning includes periodic image generation. Packing places candidate coordinates in bin order. Search includes worker synchronization. Assembly combines fragments, balance covers compaction and assignment, and layout prepares the force kernel.

| CPU | K | Revision | Binning | Packing | Search | Assembly | Balance | Layout | List |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | Corrected | 5.20 | 0.63 | 29.73 | 0.03 | 0.12 | 14.49 | 50.45 |
| AVX-512 | 300 | Optimized | 2.14 | 0.85 | 3.83 | 0.57 | 0.31 | 8.10 | 16.02 |
| AVX-512 | 1300 | Corrected | 5.21 | 0.63 | 28.49 | 0.03 | 0.12 | 14.24 | 48.94 |
| AVX-512 | 1300 | Optimized | 2.04 | 0.83 | 3.85 | 0.56 | 0.30 | 6.03 | 13.91 |
| Portable | 300 | Corrected | 5.20 | 0.63 | 177.42 | 0.03 | 0.16 | 5.01 | 188.53 |
| Portable | 300 | Optimized | 2.76 | 0.79 | 10.71 | 0.53 | 0.32 | 0.49 | 15.84 |
| Portable | 1300 | Corrected | 5.25 | 0.63 | 184.00 | 0.03 | 0.17 | 4.98 | 195.26 |
| Portable | 1300 | Optimized | 2.71 | 0.84 | 10.84 | 0.53 | 0.32 | 0.40 | 15.85 |

On this host, AVX-512 search at 1,300 K fell from 28.49 to 3.85 µs per rebuild and layout preparation from 14.24 to 6.03 µs. Packing, assembly and assignment changed by +0.92 µs in total. The earlier 24 µs layout profile was on a different EPYC machine. At the observed frequency, the optimized list cost in the lighter traces averages 0.53 µs per MD step at 300 K and 1.44 at 1,300 K.

Vacuum lowered the estimated average bin population enough for the old search to choose just one worker. Use both stencil density and the preceding list size, and partition the search by row cost. The portable filter tests sixteen candidates together. AVX-512 uses mask compression, hardware population counts and a cold branch for ambiguous distances and contacts. When NEP cutoffs are uniform, carry two bits of distance class from search into the stable species buckets. Current distances still control every interaction. Trimming inactive trailing packets after checking them each step reduces both forward and reverse work.

For large lists, copy fragments with the search team while preserving their order. A second dispatch on short lists cost up to 4.6%. At eight workers the observed crossover was roughly 3,500–6,000 entries. The 4,096-entry rule reduced assembly on the hot FeC case from 1.98 to 0.58 µs per rebuild on AVX-512. On the same host, walking the wrapped coordinates alongside the original inputs and moving bin calculations out of the inner replica loop cut binning from 4.36 to 3.73 µs. The latter change helped more at zero skin, where binning on LJ 500 fell from 26.62 to 20.60 µs. Across eight cases and twelve link layouts its median eight-worker trajectory gain was 2.69% on AVX-512 and 1.79% on portable CPU.

### Force reduction

For scattered forces, combine up to eight private arrays per pass over the output, adding in the original order. At 48 KiB of potential inputs beyond worker zero, lend disjoint output slices to the existing team. AVX-512 pairs already have exclusive rows. In eight-worker trials around `2753276`, reduction fell from 9.6 to 1.8 µs on AVX-512 FeCH, 0.9 to 0.4 on FeC set 5 and 4.1 to 1.1 on portable LJ 2000. Portable pair trajectory time fell 6.8% over six eight-worker settings. A second dispatch on 48 atoms could cost 10%, so the small merge stays serial.

For AVX-512 pairs, give the force workers disjoint slices of the destination. Prefetch positions four eight-atom blocks ahead when the preceding force used multiple workers. In the 2,000-atom LJ case on cores 0–7, the median time per reuse step spent finishing the force result fell from 0.611 to 0.019 µs in five light traces. Separate hardware counters gave 635 → 612 KiB of demand fills per step across the team. Across two caches those figures were 1.564 → 0.019 µs and 605 → 541 KiB.

In eleven interleaved **uninstrumented** trials per revision the 2,000-atom LJ time fell from 14.59 to 13.73 µs/step on eight cores sharing a cache, 24.11 to 20.06 across two caches and 20.40 to 17.09 on sixteen cores. The 500-atom LJ and Morse cases cost 1.75% and 2.48% more on sixteen in the same comparison. On twelve shuffled layouts of all three cases on eight cores, position prefetch alone saved 1.64%, direct writes alone 1.89% and both together 3.62%. Also prefetching forces gave another 0.21 percentage points here but no consistent benefit across the wider set. Omitted it.

Extra dispatch fences, reversing launch order and varying the spin duration showed little benefit. A longer spin initially appeared to save 5% on FeCH. Repeating seven wait policies in a single binary gave less than 0.1% improvement by medians and changes within 0.5% paired. Kept the original waiting policy.

## Scaling and workload spread

Each row gives optimized wall µs/step at five worker budgets in NVE. The final three columns use eight workers. The speedup compares one worker with eight, and the change in time compares eight with eight on the starting revision. LJ 500 is orthorhombic. Morse 500 and the 2 × 2 × 1 replication for LJ 2000 are triclinic.

| System and atoms | CPU | 1 | 2 | 4 | 8 | 16 | 8 µs/day | 1÷8 | 8 vs start |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ (500) | Portable | 40.76 | 22.31 | 13.10 | 8.29 | 12.58 | 10.43 | 4.92× | -20.27% |
| LJ (500) | AVX-512 | 17.05 | 9.66 | 5.73 | 3.76 | 5.51 | 22.98 | 4.53× | -15.77% |
| Morse (500) | Portable | 103.70 | 55.14 | 30.01 | 17.72 | 19.44 | 4.876 | 5.85× | -11.85% |
| Morse (500) | AVX-512 | 38.30 | 20.54 | 11.50 | 6.69 | 7.60 | 12.91 | 5.72× | -9.99% |
| LJ (2000) | Portable | 163.75 | 88.89 | 50.30 | 31.30 | 50.66 | 2.76 | 5.23× | -19.23% |
| LJ (2000) | AVX-512 | 68.02 | 37.04 | 21.67 | 13.24 | 16.82 | 6.527 | 5.14× | -17.53% |
| FeC set 5 (217) | Portable | 1094.32 | 544.17 | 279.53 | 150.39 | 96.67 | 0.5745 | 7.28× | -31.73% |
| FeC set 5 (217) | AVX-512 | 240.53 | 124.01 | 66.02 | 37.06 | 36.79 | 2.331 | 6.49× | -27.62% |
| C (216) | Portable | 2433.44 | 1229.57 | 614.54 | 319.04 | 213.45 | 0.2708 | 7.63× | -32.14% |
| C (216) | AVX-512 | 435.47 | 223.39 | 120.41 | 64.03 | 55.19 | 1.349 | 6.80× | -27.15% |
| YC (81) | Portable | 355.44 | 180.30 | 95.10 | 51.84 | 42.89 | 1.667 | 6.86× | -32.01% |
| YC (81) | AVX-512 | 78.96 | 40.99 | 22.77 | 13.10 | 14.32 | 6.596 | 6.03× | -26.06% |
| FeCH (2418) | Portable | 4979.53 | 2725.68 | 1481.60 | 784.50 | 646.28 | 0.1101 | 6.35× | -16.52% |
| FeCH (2418) | AVX-512 | 1468.42 | 570.39 | 306.87 | 175.68 | 165.68 | 0.4918 | 8.36× | -56.26% |
| C (864) | Portable | 9806.29 | 4999.43 | 2617.33 | 1363.83 | 868.87 | 0.06335 | 7.19× | -27.91% |
| C (864) | AVX-512 | 1732.64 | 884.20 | 470.80 | 258.24 | 213.73 | 0.3346 | 6.71× | -22.92% |

Across all eleven NEP workloads including the four additional fits, the geometric mean speedup from one to eight workers was 7.12× on Portable CPU and 6.74× on AVX-512. With eight workers, optimized step times fell 30.27% and 28.26% from the start, respectively. FeCH on AVX-512 went from 401.70 ± 7.31 to 175.68 ± 1.48 µs/step.

Extending across both caches gave speedups of 1.44× on Portable CPU and 1.02× on AVX-512. Going from eight to sixteen workers improved 11 of 11 Portable medians and 7 of eleven on AVX-512. The median relative MAD at sixteen workers was 3.88% and 7.30%, respectively. Eight workers beat sixteen on 6 of 6 dense pair settings on Portable and 6 on AVX-512. On this host a group of workers sharing a last-level cache is a good starting point for a short trajectory.

In the table below, P means portable CPU and V means AVX-512. N counts distinct settings per backend, including worker budgets. Entries are geometric mean **percentage changes in step time**. Negative values are faster. S, C and O stand for start, corrected and optimized. Wins count lower optimized medians than at the start.

| Suite | N | P C/S | P O/S | P O/C | P wins | V C/S | V O/S | V O/C | V wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pairs | 15 | +0.40 | -14.33 | -14.67 | 15 | +1.50 | -11.24 | -12.55 | 15 |
| NEP | 55 | +0.19 | -29.60 | -29.73 | 55 | +0.72 | -26.18 | -26.70 | 55 |
| Thermostat | 16 | +9.41 | -41.28 | -46.33 | 16 | +5.15 | -58.90 | -60.91 | 16 |
| Diagnostics | 2 | -0.12 | -31.17 | -31.09 | 2 | +1.61 | -24.12 | -25.32 | 2 |
| Held pairs | 10 | +0.42 | -17.23 | -17.58 | 10 | +3.33 | -11.43 | -14.29 | 10 |
| Held NEP | 25 | +0.46 | -29.08 | -29.41 | 25 | +0.49 | -28.45 | -28.80 | 25 |
| Mixed order | 8 | -0.00 | -25.50 | -25.50 | 8 | +1.47 | -28.50 | -29.53 | 8 |
| Uneven sites | 6 | -0.07 | -45.60 | -45.56 | 6 | +2.49 | -42.95 | -44.33 | 6 |
| Frequent rebuilds | 10 | -1.53 | -37.12 | -36.14 | 10 | +5.81 | -34.04 | -37.66 | 10 |
| Output | 18 | +0.10 | -18.30 | -18.39 | 18 | -0.30 | -15.80 | -15.55 | 18 |
| Channels | 16 | +0.09 | -23.31 | -23.38 | 16 | -0.08 | -23.46 | -23.40 | 16 |
| Basis | 20 | -0.07 | -25.26 | -25.21 | 20 | +0.19 | -24.41 | -24.55 | 20 |
| Dilute | 20 | +11.65 | -43.36 | -49.27 | 20 | +0.37 | -65.17 | -65.30 | 20 |
| Translated pairs | 24 | -0.01 | -30.94 | -30.94 | 24 | +1.32 | -26.04 | -27.00 | 24 |
| Translated NEP | 12 | -0.21 | -29.89 | -29.74 | 12 | +0.32 | -25.47 | -25.71 | 12 |
| New held pairs | 20 | +5.41 | -28.58 | -32.25 | 20 | +3.24 | -37.00 | -38.97 | 20 |
| New held NEP | 10 | -0.34 | -26.78 | -26.53 | 10 | +2.11 | -26.75 | -28.26 | 10 |
| Final held pairs | 16 | +7.85 | -30.07 | -35.16 | 16 | +2.96 | -47.56 | -49.07 | 16 |
| Final held NEP | 16 | -0.34 | -38.33 | -38.12 | 16 | +2.37 | -38.19 | -39.62 | 16 |
| Gas NEP | 6 | -0.09 | -98.83 | -98.83 | 6 | -0.67 | -97.72 | -97.71 | 6 |
| Tilted held pairs | 12 | -4.22 | -43.42 | -40.92 | 12 | +24.16 | -37.08 | -49.32 | 12 |
| Tilted held NEP | 9 | -2.71 | -35.00 | -33.19 | 9 | +7.49 | -28.14 | -33.14 | 9 |
| Held sparse pairs | 27 | +8.67 | -19.24 | -25.68 | 27 | +1.96 | -41.53 | -42.65 | 27 |
| Held NEP budgets | 32 | +0.34 | -29.74 | -29.98 | 32 | +3.15 | -26.67 | -28.91 | 32 |
| Held rings | 12 | -0.88 | -25.07 | -24.40 | 12 | -0.29 | -57.38 | -57.26 | 12 |
| New materials | 36 | -0.19 | -26.12 | -25.97 | 36 | +0.40 | -46.50 | -46.72 | 36 |
| New offsets | 12 | -3.87 | -40.12 | -37.71 | 12 | +15.65 | -28.17 | -37.89 | 12 |

### Confirmation after the first evaluation

The first optimization checkpoint, `e358a23`, beat both baselines by median in 393 of 402 settings (8,442 uninstrumented trials). The AVX-512 FeC diagnostic took 40.43 ± 0.75 µs/step at 300 K and 40.63 ± 0.75 at 1,300 K. We specified the following confirmation rule before timing the held cases. If either baseline had a lower median, repeat the complete setting in 21 new interleaved trials of each revision using a different shuffle seed. Keep both sets of results.

Eight gas controls and one 16-worker LJ case met that rule. The medians remained slower than the start in all nine. Force-free 48-atom portable NVE took 17.4% longer on one worker. The increase for 3,000-atom portable NHC at τ = 10 fs was 19.4%, including the cost of the new accuracy. The LJ difference at 2,000 atoms was 1.31% by medians or +0.53 ± 3.62 percentage points paired. These results motivated follow-up experiments using ordinary tuning cases, new dilute inputs and CPU placement controls.

For empty buffered pair lists, clear output on one worker and skip image refresh. Continue the drift check and search when required. For NEP an isolated site can have nonzero energy at zero descriptors. The sparse tests include encounters that leave and reenter the list. We also [fixed loss of precision](VALIDATION.md#distant-periodic-replicas) for owners far outside the cell. Form accurate home positions once at a build. On reuse update by the unwrapped motion since then. Computing an exact translation for every ghost was far more expensive.

At the second checkpoint, `419511e`, 566 of 574 settings beat both baselines by median. The earlier gas and 2,000-atom LJ regressions disappeared. All eight rechecked settings beat the corrected medians. Two very sparse portable LJ cases lost against the start in all 21 extra trials. On a single worker, 1,150 atoms with two dimers took 7.33% longer and 1,200 atoms with a layer of dimers took 4.70% longer. The translated Morse tests with zero skin also had slower medians and mixed paired results. The full second study and both result files are available locally at `2a0cfdf`, for example with `git show 2a0cfdf:docs/study.csv`.

The third checkpoint, `a0d0304`, beat both baselines by median in 647 of 650 settings including all 194 held out. The 21-repeat checks still showed losses of 1.61% and 1.04% against the start on the translated zero-skin triclinic Morse case at one and eight workers. On a separate test of 384 dimer and octahedron settings eleven Portable cases remained slower, by up to 8.67%. Recover that timing study, its CSVs and validation report from `8086c0c`, for example with `git show 8086c0c:docs/STUDY.md`.

The fourth checkpoint, `85f0acb`, beat both baselines in 828 of 834 settings and all 384 supplementary sparse pair settings. All six remaining regressions were on new systems. The most pronounced reached 13.20% against the start on a sparse Portable NEP ring. This led to the sparse environment study. See the [experiment log](EXPERIMENTS.md#sparse-environment-follow-up) and the historical data at `0406447:docs/study.csv`.

Before the final radial change, compare `5b6960d` with `85f0acb` on training inputs. Pair twelve linker seeds with three repeats at each placement, on one and eight workers. This additional check used 77,760 whole trajectories and 25,649,280 timed steps. It shortens the timed segment and keeps warmup unchanged. For each placement take the geometric mean of the per-setting ratios of medians. Report the median and MAD across the twelve placements. Count wins separately by the median ratio across placements at each setting.

| Training settings | Settings | Steps timed | Change ± MAD (pp) | Faster |
| --- | ---: | ---: | ---: | ---: |
| Portable NEP, mixed order, rings, width sweeps | 118 | 1,199,664 | -4.38 ± 0.49 | 116 |
| AVX-512, same suites | 118 | 2,569,968 | -3.50 ± 0.31 | 27 |
| Both, small clusters and mixtures | 320 | 1,670,400 | -16.35 ± 0.19 | 283 |
| Both, translations, density, pairs, sampling, rebuilds | 524 | 20,209,248 | -6.39 ± 0.42 | 350 |

AVX-512 improved on all twelve ring settings, by 29.77% overall, while many dense inputs slowed slightly. The largest slowdown across these 118 settings was 2.30%. Cycle and data traffic measurements led to a final change. Initialize each radial sum from its first retained packet, including when its radial mask is empty. This removes a clear and a block of additions. Across eight single-worker models the median paired changes combined geometrically were −1.68% for stores, −0.58% for loads and −0.85% for cycles. Branch misses rose 3.54%.

Compare `9a56ddd` directly with `5b6960d` over the same 118 AVX-512 settings and twelve linker placements. The change in whole-step time across these 8,496 trials was −0.52 ± 0.60 percentage points, with 109 faster medians and a worst change of +0.59%. On a single worker the change was −0.73 ± 0.08 points. At eight workers the change was −0.34 ± 0.97 points. The one-worker result is more convincing. All rebuild counts, active worker counts, final entry counts and printed kinetic energies agreed across the two builds.

The AVX-512 pair kernel can fill a vector across consecutive short rows, charging each edge to its own center. This matters when many rows hold only a single neighbor. With little work per atom, one worker clears and computes the force. That avoids asking helpers to write cache lines the caller will immediately need. The [dispatch and traversal rules](ARCHITECTURE.md#parallel-execution) use model costs and actual list occupancy.

On empty lists, test for each velocity kick separately. A rebuild can bring a previously isolated atom into contact. Keep one force call per step, including any scheduled energy from isolated NEP sites. This saved 32.46% over 36 gas and separated controls relative to `1f092da`, using twelve text layouts. Sampling the resulting binary exposed a sequence of two stores per atom to clear the force triples. Clearing the same memory as one slice of doubles saved a further 11.01% across those controls. See the [experiment log](EXPERIMENTS.md#follow-ups-on-translation-occupancy-and-nep) for the controls with interactions.

No setting triggered the original 21-repeat rule in the study of `9a56ddd`.

After seeing the primary results, we extended the check to **all gains under 10%** against either baseline. We also included every case in the [six earlier regressions](recheck.csv) at `85f0acb` and the [eleven occupancy regressions](occupancy-recheck.csv) at `a0d0304`. Two of the six overlapped the 67 narrow margins. This gave 82 settings, 5,166 new interleaved trajectories and 48,057,660 timed steps. The [21-repeat data](margins.csv) use the identical three binaries and CPU placements. All 82 improved by both the ratio of medians and the median of paired changes against each baseline.

| Selection | Settings | 7 repeats vs S | 21 vs S | 7 vs C | 21 vs C | Smallest saving vs S on repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Under 10% | 67 | −6.88% | −7.81% | −8.39% | −9.24% | 0.63% |
| Earlier primary regressions | 6 | −23.12% | −22.47% | −28.35% | −27.93% | 1.87% |
| Earlier occupancy regressions | 11 | −20.24% | −20.43% | −27.64% | −27.55% | 15.82% |

The closest repeat result was single-worker AVX-512 Morse on the 500-atom triclinic cell, sampling energy every step. The three medians were 40.315 ± 0.127, 40.707 ± 0.356 and 40.060 ± 0.070 µs/step. The paired change against the start was −0.51 ± 0.40 percentage points, with 18 of 21 faster. For the eight-worker AVX-512 zirconia slab the optimized time went from 88.76 ± 21.79 µs/step in the seven-repeat evaluation to 64.94 ± 1.01 in the follow-up. The repeated baseline times were 90.42 ± 1.20 and 92.98 ± 1.98 µs/step.

### Sparse pair and NEP lists

The sparse changes target long-lived lists. Mark both endpoints of buffered pairs, keep their sorted indices for refresh when at most half the positions are needed, and avoid traversing empty regions of the force rows. AVX-512 pairs favor shared positions at low center occupancy. The exact [selection rules](ARCHITECTURE.md) depend on list and atom counts. A NEP center with no buffered entries has zero descriptors. Cache that network energy by species, including the biases, and leave the site out of force batches until the next rebuild. A center with an inactive but buffered edge still takes the regular path.

A separate comparison against `419511e` covered 448 settings, five paired repeats and twelve executable layouts (53,760 trajectories). Use one and eight workers. For each layout compute the geometric mean of the time ratios across settings. The changes below are medians across layouts with MAD in percentage points. Count a win if the setting's median ratio across the twelve layouts is below one. The last column gives the largest change across the individual setting medians.

| Group | Portable | AVX-512 | Wins | Largest |
| --- | ---: | ---: | ---: | ---: |
| Ordered or shuffled dimers, 660 or 1,014 atoms | -24.54 ± 1.19% | -44.43 ± 0.18% | 144/144 | -5.00% |
| Shuffled dimers and octahedra, 480–2,940 atoms | -24.45 ± 1.12% | -36.19 ± 0.22% | 238/240 | +1.23% |
| Original dilute LJ and Morse | -32.19 ± 0.98% | -41.12 ± 0.29% | 40/40 | -12.60% |
| Uneven NEP | -27.04 ± 0.47% | -22.35 ± 0.25% | 12/12 | -16.39% |
| Gas NEP | -98.77 ± 0.01% | -96.85 ± 0.01% | 12/12 | -90.76% |

We also ran the first two groups against the original and corrected versions with normal linking. The [384 settings](occupancy.csv) cover 8,064 additional trajectories. Entries give percentage changes in wall time in the same format as the [main comparison](#scaling-and-workload-spread).

| Suite | N | P C/S | P O/S | P O/C | P wins | V C/S | V O/S | V O/C | V wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| density | 72 | +11.35 | -28.92 | -36.16 | 72 | -0.06 | -56.96 | -56.94 | 72 |
| clusters | 120 | +11.35 | -30.99 | -38.03 | 120 | +0.05 | -56.38 | -56.41 | 120 |

All 384 medians improved relative to both controls. No case triggered the original 21-repeat rule. The [previous 11 rechecks](occupancy-recheck.csv) at `a0d0304` are retained for comparison.

### Cache sharing

A separate AVX-512 experiment interleaved 15 repeats of both diagnostics, three dense pairs and the seven supplied NEP scaling cases. Each CPU placement was tested for both revisions. The table compares times against CPUs 0–7 at the optimized revision and against `e358a23` on the same cores. The FeC and LJ columns give µs/step ± MAD.

| Placement | Time vs 0–7 | Median relative MAD | FeC 300 K | LJ 2000 | Time vs e358a23 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–7 | — | 1.76% | 41.67 ± 0.87 | 14.95 ± 0.26 | -8.17% |
| 8–15 | -3.46% | 1.59% | 40.20 ± 0.59 | 14.53 ± 0.11 | -7.61% |
| Eight, alternating caches | +15.45% | 1.24% | 44.79 ± 0.59 | 20.22 ± 0.09 | -9.23% |
| 0–15 | -3.87% | 7.52% | 36.66 ± 2.09 | 16.32 ± 0.51 | -6.17% |
| Sixteen, alternating caches | +1.72% | 7.76% | 38.85 ± 1.35 | 16.50 ± 0.19 | -8.54% |

Seven counter runs on FeC at 300 K estimated 3.93 GHz on CPUs 0–7 and 4.06 GHz on CPUs 8–15. In separate light traces, the repeatable gap on reuse steps was 1.06 µs on 0–7 and 2.57 with workers split across both caches. The reduction took 0.47 and 0.99 µs, respectively. All placements with the same worker budget reproduced the printed kinetic energy, rebuild count and entry count.

Compared with `e358a23` across twelve randomized text layouts on one worker, the median time change on eleven NEP cases was -3.96 ± 0.16% on AVX-512 and -7.04 ± 1.01% on Portable CPU. The MADs are in percentage points.

#### Repeating the matrix on the other cache group

With the **same three binaries**, place workers on CPUs 8–15 first, then 0–7. Repeat all 930 primary and 384 occupancy settings with a fresh shuffle. These 27,594 trials and 93,946,650 measured steps are separate from the main results. For each backend, the first column counts settings beating both baselines, the next two give geometric mean percentage changes in time against the start and the corrected code, and MAD gives the median relative MAD of optimized step time.

| Group | Portable faster | vs start | vs corrected | MAD | AVX-512 faster | vs start | vs corrected | MAD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Primary | 465/465 | −33.28% | −34.31% | 0.25% | 464/465 | −38.36% | −39.84% | 0.46% |
| Dense pairs | 15/15 | −14.48% | −15.40% | 0.37% | 15/15 | −11.97% | −12.42% | 0.86% |
| NEP | 55/55 | −29.68% | −29.72% | 0.30% | 55/55 | −27.94% | −28.48% | 0.49% |
| Held out | 237/237 | −29.23% | −30.22% | 0.25% | 236/237 | −37.51% | −39.71% | 0.49% |
| Latest reservations | 48/48 | −29.82% | −29.03% | 0.23% | 47/48 | −42.73% | −45.38% | 0.41% |
| Extra occupancy | 192/192 | −30.23% | −37.50% | 0.28% | 192/192 | −56.91% | −56.92% | 1.08% |

Optimized FeC times at 300 and 1,300 K were 41.060 ± 0.169 and 41.284 ± 0.072 µs/step on AVX-512, and 166.207 ± 0.526 and 166.676 ± 0.150 on Portable. Every setting reproduced its original list statistics, active worker count and printed kinetic energy for each binary.

One fresh workload slowed against the corrected baseline. For the translated 55-atom LJ cluster with eight AVX-512 workers, the optimized median was 6.09% below the starting time and 0.76% above the corrected time. On 21 further repeats the three medians were 0.837 ± 0.012, 0.790 ± 0.015 and 0.782 ± 0.024 µs/step, respectively. The optimized binary won 19 paired trials against the start and 11 against the corrected code. Treat the latter comparison as a tie.

#### Variation in worker timing

On `9a56ddd` the MAD exceeded 10% of the median at twelve settings in the primary study. A thirteenth met the same criterion in the comparison with `85f0acb`. Take **all thirteen**, plus the two eight-worker AVX-512 FeC diagnostic controls. Test both CPU orders. For each of these 30 combinations run 64 ordinary trials, 64 with Linux cycle and instruction counters, and 64 with memory counters. Shuffle in blocks of eight. This gives 5,760 trajectories and 8,298,240 measured steps. Work counts and printed end energies matched in every case.

Within each combination and mode, sort on wall time. Compare the 16 slowest trials to the 16 fastest. Average time and counter ratios geometrically, with equal weight per combination. The first column after N gives the median relative MAD across combinations in the ordinary runs. The next two columns give the increase in step time in the ordinary and cycle-counter runs. The cycles, instructions, rate and utilization columns use the cycle runs. The last column uses the independent memory runs.

| Cases | N | MAD | Time | Time with counters | Cycles | Instructions | Cycles per CPU ns | Utilization | Demand fills |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FeC controls, 8 workers | 4 | 1.44% | +9.38% | +8.84% | +0.43% | +0.02% | 4.22 → 3.89 | 99.87% → 99.87% | −0.01% |
| High variation, 8 workers | 6 | 2.09% | +12.64% | +15.49% | +5.31% | +0.06% | 4.38 → 4.02 | 99.99% → 99.37% | −0.38% |
| High variation, 16 workers | 20 | 7.84% | +33.77% | +34.16% | +8.81% | +0.15% | 3.78 → 3.13 | 98.25% → 96.11% | −1.09% |

Divide the team's user cycles by its scheduled time to estimate the effective rate. Divide the same scheduled time by worker count times wall time to obtain utilization, including spinning. Thus at fixed worker count the wall-time ratio is the cycle ratio divided by both the rate ratio and utilization ratio. At sixteen workers the rate fell 17.1%, the largest of the three changes. The maximum runnable delay reported by the kernel on any one worker went from 0.061% to 0.270% of the timed interval, taking the median within each quarter and then across combinations. These measurements include the overhead of the counter handshakes at the edges. Delays while parked are outside runnable delay. Cycle counts include both useful work and synchronization. This decomposition cannot attribute a specific slow step to scheduling or prove why clocks changed.

## Held-out evaluation

The [initial plan](EXPERIMENTS.md#development-version-010) reserved seven workloads until `e358a23`. All 70 median step times improved relative to both baselines in that first study, with 484 of 490 pairings faster than the start. Time changes averaged −21.63% on portable CPU and −19.95% on AVX-512. We left those workloads out of tuning and reserved **six more** before testing `419511e`. We reserved **eight further workloads** before evaluating `a0d0304`. These include three new dilute cells, a dense cluster and four NEP cases with different sizes, ordering and gas fractions. We [reserved another 28 workloads](EXPERIMENTS.md#follow-ups-on-translation-occupancy-and-nep) for `85f0acb`. We created the twenty new configurations only after freezing that revision and ran eight other NEP workloads with different settings or replication. The four groups add seven translated tilted cells, nine sparse mixtures, eight NEP trajectories with different worker budgets and four tilted cells of small rings. Some component models were used for scientific validation or appear in the earlier study. This comparison varies composition, shape, replication, temperature, ensemble, parameters and skin. Use [the exact input settings](../tools/study.py) and the [pinned model sources](../tests/fixtures/README.md#optional-additional-models).

Earlier results, including regressions, informed the priorities of the final iteration. Report them separately from the fresh evaluation. We [reserved 16 further workloads](EXPERIMENTS.md#sparse-environment-follow-up) before tuning short NEP environments, the network gradient, image updates and work scheduling. After freezing `9a56ddd`, we generated the inputs using [eight additional fits](../tools/materials.py) and [four translated cells](../tools/translated.py). The fits exercise molecules, thin layers, isolated clusters and dense solids. We did not tune using these trajectories or model files.

The table starts with those 16 new systems, followed by the groups of 28, eight, six and seven. All groups use 1, 4 and 8 workers. The initial 21 systems and the eight from `held-balance` add 16 workers, and the original 13 add 2. P is Portable and V is AVX-512. Times are **eight-worker µs/step**. Optimized times give median ± MAD and µs/day in parentheses. Builds are percentages of timed steps rebuilding with eight workers. The last two columns give changes from the start on one and eight workers.

| System and atoms | P start → corrected | P optimized | V start → corrected | V optimized | Builds P / V | 1 vs start P / V | 8 vs start P / V |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| bent_HfO2 (525) | 59.51 → 58.95 | 36.78 ± 0.32 (2.349) | 39.82 → 39.37 | 11.77 ± 0.19 (7.338) | 1.96% / 1.96% | -37.61% / -75.74% | -38.19% / -70.43% |
| fluorite_HfO2 (768) | 1007.50 → 997.87 | 702.40 ± 8.50 (0.123) | 223.14 → 225.32 | 155.70 ± 0.91 (0.5549) | 7.37% / 7.37% | -28.80% / -28.73% | -30.28% / -30.22% |
| slab_ZrO2 (480) | 353.21 → 360.04 | 255.73 ± 2.03 (0.3379) | 91.09 → 114.83 | 88.76 ± 21.79 (0.9734) | 12.86% / 12.86% | -20.09% / -25.58% | -27.60% / -2.56% |
| water (1296) | 254.16 → 256.15 | 162.27 ± 0.85 (0.5324) | 142.96 → 142.24 | 53.22 ± 0.28 (1.623) | 18.28% / 18.28% | -35.90% / -63.59% | -36.15% / -62.77% |
| hydroxides (240) | 27.77 → 27.42 | 14.94 ± 0.15 (5.784) | 18.75 → 18.86 | 13.23 ± 0.07 (6.532) | 33.23% / 33.23% | -50.39% / -34.16% | -46.21% / -29.45% |
| mixed_anions (812) | 152.41 → 151.91 | 135.90 ± 0.32 (0.6357) | 103.50 → 104.47 | 71.26 ± 0.43 (1.213) | 27.19% / 27.19% | -6.07% / -29.02% | -10.83% / -31.16% |
| flake_BN (600) | 123.51 → 124.01 | 91.28 ± 0.15 (0.9465) | 99.26 → 92.70 | 53.84 ± 1.25 (1.605) | 85.94% / 90.94% | -25.72% / -39.49% | -26.09% / -45.75% |
| flake_C (640) | 146.42 → 145.47 | 107.81 ± 0.57 (0.8014) | 123.71 → 110.07 | 55.79 ± 0.46 (1.549) | 100.00% / 100.00% | -23.77% / -33.76% | -26.37% / -54.90% |
| tetra_PdCuNiP (576) | 127.07 → 126.84 | 110.34 ± 0.76 (0.783) | 80.47 → 79.84 | 27.30 ± 0.30 (3.165) | 3.64% / 3.64% | -11.06% / -72.23% | -13.16% / -66.08% |
| alloy_PdCuNiP (720) | 543.71 → 549.06 | 407.21 ± 3.01 (0.2122) | 163.08 → 164.33 | 113.72 ± 1.83 (0.7598) | 9.05% / 9.05% | -19.01% / -28.51% | -25.11% / -30.27% |
| silica (720) | 236.60 → 238.23 | 195.29 ± 0.71 (0.4424) | 91.01 → 90.86 | 59.30 ± 0.28 (1.457) | 20.00% / 20.00% | -15.97% / -33.53% | -17.46% / -34.84% |
| bipyramid_Al2O3 (900) | 210.21 → 209.82 | 172.31 ± 1.50 (0.5014) | 98.88 → 97.30 | 43.53 ± 0.93 (1.985) | 3.33% / 3.33% | -16.18% / -58.89% | -18.03% / -55.97% |
| morse tilt_Ar_cluster_147_19 (147) | 28.94 → 28.25 | 10.91 ± 0.03 (7.922) | 13.43 → 18.23 | 5.94 ± 0.20 (14.54) | 100.00% / 100.00% | -24.12% / -11.02% | -62.31% / -55.75% |
| lj tilt_Ar_108_19171 (108) | 44.26 → 41.86 | 25.91 ± 0.09 (3.335) | 33.23 → 37.41 | 19.02 ± 0.03 (4.542) | 100.00% / 100.00% | -50.54% / -22.09% | -41.47% / -42.75% |
| lj tilt_Ar_cluster_55_2250171 (55) | 1.14 → 1.14 | 1.02 ± 0.02 (84.84) | 0.78 → 0.73 | 0.73 ± 0.02 (118.5) | 3.12% / 3.12% | -6.99% / -20.07% | -10.89% / -6.56% |
| morse tilt_Ar_500_301 (500) | 160.01 → 147.51 | 95.02 ± 1.21 (0.9093) | 89.23 → 104.18 | 68.51 ± 3.65 (1.261) | 100.00% / 100.00% | -52.54% / -15.58% | -40.62% / -23.22% |
| lj tilt_Ar_108_13 (108) | 26.60 → 25.54 | 18.18 ± 0.16 (4.751) | 23.33 → 26.54 | 12.53 ± 0.05 (6.898) | 100.00% / 100.00% | -40.00% / -23.05% | -31.63% / -46.31% |
| morse tilt_Ar_cluster_561_2001 (561) | 217.87 → 189.91 | 56.45 ± 3.82 (1.531) | 123.07 → 182.25 | 28.37 ± 0.21 (3.045) | 100.00% / 100.00% | -48.64% / -6.55% | -74.09% / -76.94% |
| morse tilt_Ar_cluster_923_5 (923) | 53.55 → 51.99 | 26.82 ± 0.09 (3.221) | 25.93 → 34.71 | 12.02 ± 0.12 (7.188) | 6.17% / 6.17% | -28.23% / -2.46% | -49.91% / -53.65% |
| lj tilt_Ar_500_712 (500) | 15.31 → 15.18 | 10.98 ± 0.12 (7.866) | 7.20 → 7.56 | 5.90 ± 0.03 (14.65) | 3.12% / 3.12% | -21.66% / -6.43% | -28.27% / -18.05% |
| tilt_FeC set 6_17 (217) | 273.51 → 262.83 | 155.31 ± 1.29 (0.5563) | 62.66 → 81.09 | 49.31 ± 3.74 (1.752) | 50.00% / 50.00% | -25.54% / -23.77% | -43.22% / -21.31% |
| tilt_YC_50 (81) | 79.03 → 78.55 | 55.11 ± 0.19 (1.568) | 21.63 → 22.22 | 16.22 ± 0.11 (5.328) | 18.14% / 18.14% | -27.30% / -25.98% | -30.26% / -25.02% |
| tilt_NiBN_1_4 (214) | 299.60 → 275.59 | 144.72 ± 0.14 (0.597) | 91.34 → 109.69 | 53.38 ± 8.60 (1.619) | 100.00% / 100.00% | -24.83% / -27.54% | -51.70% / -41.56% |
| lj staggered (462) | 2.56 → 2.79 | 2.19 ± 0.02 (39.53) | 1.96 → 1.97 | 1.37 ± 0.02 (63.03) | 0.94% / 0.94% | -15.68% / -55.26% | -14.58% / -30.22% |
| morse ordered (1560) | 10.61 → 11.92 | 7.69 ± 0.03 (11.24) | 8.22 → 9.21 | 4.62 ± 0.04 (18.7) | 1.19% / 1.19% | -26.26% / -68.09% | -27.56% / -43.80% |
| lj crossing (3024) | 15.46 → 16.95 | 12.78 ± 0.23 (6.762) | 11.67 → 11.61 | 7.74 ± 0.03 (11.16) | 0.90% / 0.90% | -19.45% / -54.60% | -17.36% / -33.71% |
| morse triangles (720) | 4.34 → 4.70 | 3.73 ± 0.03 (23.18) | 3.08 → 3.09 | 1.86 ± 0.02 (46.5) | 0.90% / 0.90% | -26.75% / -61.31% | -14.13% / -39.74% |
| lj trimers (1344) | 8.07 → 8.87 | 6.65 ± 0.03 (12.99) | 5.76 → 6.21 | 3.83 ± 0.08 (22.58) | 1.17% / 1.17% | -21.20% / -15.42% | -17.64% / -33.60% |
| morse trios (2700) | 18.41 → 19.48 | 14.85 ± 0.02 (5.82) | 12.47 → 12.47 | 8.96 ± 0.07 (9.641) | 0.86% / 0.86% | -24.64% / -9.35% | -19.34% / -28.12% |
| lj moving (630) | 3.59 → 3.92 | 3.10 ± 0.01 (27.88) | 2.92 → 2.96 | 1.82 ± 0.04 (47.42) | 1.80% / 1.80% | -14.68% / -49.90% | -13.67% / -37.52% |
| morse caged (2520) | 14.41 → 15.28 | 12.08 ± 0.03 (7.15) | 9.00 → 8.96 | 5.05 ± 0.06 (17.1) | 0.76% / 0.76% | -29.28% / -61.76% | -16.12% / -43.82% |
| lj crystal (2160) | 11.26 → 12.37 | 9.24 ± 0.06 (9.349) | 7.62 → 7.66 | 4.97 ± 0.03 (17.38) | 0.96% / 0.96% | -23.30% / -28.28% | -17.93% / -34.72% |
| FeC set 3 (868) | 816.29 → 819.63 | 578.30 ± 1.68 (0.1494) | 189.25 → 195.45 | 139.09 ± 3.25 (0.6212) | 12.79% / 12.79% | -22.24% / -22.79% | -29.15% / -26.50% |
| FeC set 1 (651) | 603.22 → 606.62 | 424.35 ± 4.42 (0.2036) | 136.28 → 145.29 | 104.33 ± 3.67 (0.8282) | 5.97% / 5.97% | -21.71% / -24.67% | -29.65% / -23.44% |
| ReC (728) | 531.68 → 531.21 | 353.89 ± 1.90 (0.2441) | 149.56 → 173.96 | 90.42 ± 1.33 (0.9555) | 10.27% / 10.27% | -21.65% / -25.46% | -33.44% / -39.54% |
| NiBN_1 (856) | 754.51 → 751.89 | 551.83 ± 2.08 (0.1566) | 187.69 → 184.69 | 135.01 ± 5.44 (0.64) | 6.05% / 6.05% | -19.88% / -26.34% | -26.86% / -28.07% |
| PbTe (864) | 404.26 → 403.97 | 281.03 ± 2.11 (0.3074) | 101.01 → 99.48 | 72.29 ± 0.57 (1.195) | 0.08% / 0.08% | -25.40% / -27.57% | -30.48% / -28.44% |
| LiH (648) | 1228.97 → 1238.88 | 822.11 ± 3.19 (0.1051) | 228.69 → 236.69 | 175.87 ± 5.39 (0.4913) | 21.22% / 21.22% | -32.09% / -19.66% | -33.11% / -23.10% |
| C (432) | 945.13 → 957.57 | 658.10 ± 1.70 (0.1313) | 185.00 → 186.00 | 135.69 ± 4.30 (0.6368) | 6.32% / 6.32% | -28.60% / -23.31% | -30.37% / -26.65% |
| YC (486) | 429.89 → 427.61 | 299.98 ± 1.05 (0.288) | 100.96 → 98.90 | 68.64 ± 0.51 (1.259) | 1.91% / 1.91% | -18.57% / -29.32% | -30.22% / -32.01% |
| tilt_ring_FeC set 2 (540) | 223.06 → 224.36 | 179.97 ± 2.59 (0.4801) | 85.87 → 84.88 | 42.61 ± 0.44 (2.027) | 6.23% / 6.23% | -17.26% / -49.75% | -19.32% / -50.37% |
| tilt_ring_NiBN_1 (525) | 95.32 → 93.95 | 67.18 ± 0.16 (1.286) | 55.48 → 56.43 | 31.40 ± 0.07 (2.752) | 28.38% / 28.38% | -27.63% / -58.82% | -29.52% / -43.40% |
| tilt_ring_PbTe (600) | 63.10 → 61.41 | 41.04 ± 0.12 (2.105) | 39.24 → 38.90 | 12.20 ± 0.07 (7.082) | 1.11% / 1.11% | -35.92% / -75.39% | -34.97% / -68.91% |
| tilt_ring_ReC (320) | 82.49 → 83.11 | 68.84 ± 0.50 (1.255) | 41.15 → 41.58 | 20.66 ± 0.22 (4.181) | 17.44% / 17.44% | -14.66% / -55.48% | -16.54% / -49.79% |
| lj sprinkle (1760) | 8.63 → 9.43 | 5.36 ± 0.04 (16.12) | 7.28 → 7.33 | 3.31 ± 0.02 (26.08) | 1.49% / 1.49% | -26.30% / -60.61% | -37.90% / -54.49% |
| morse band (1320) | 7.75 → 8.55 | 5.72 ± 0.06 (15.11) | 6.26 → 6.62 | 2.99 ± 0.07 (28.87) | 0.73% / 0.73% | -31.73% / -67.99% | -26.28% / -52.19% |
| lj approach (945) | 5.34 → 5.83 | 3.19 ± 0.02 (27.12) | 4.89 → 5.06 | 2.38 ± 0.01 (36.23) | 2.68% / 2.68% | -30.65% / -55.66% | -40.33% / -51.24% |
| Morse (882) | 20.13 → 20.33 | 15.71 ± 0.09 (5.499) | 7.38 → 7.54 | 6.85 ± 0.15 (12.62) | 0.73% / 0.73% | -15.04% / -1.33% | -21.93% / -7.23% |
| FeC set 9 (868) | 867.41 → 878.88 | 631.03 ± 2.58 (0.1369) | 197.74 → 208.04 | 144.29 ± 3.59 (0.5988) | 6.92% / 6.92% | -21.79% / -24.95% | -27.25% / -27.03% |
| NiBN (1050) | 723.89 → 725.47 | 545.87 ± 2.80 (0.1583) | 183.18 → 192.47 | 138.54 ± 5.95 (0.6237) | 8.66% / 8.66% | -17.27% / -23.53% | -24.59% / -24.37% |
| cloud_FeC set 4 (532) | 314.64 → 314.03 | 149.00 ± 0.67 (0.5798) | 82.92 → 83.66 | 38.29 ± 0.23 (2.257) | 8.43% / 8.43% | -47.49% / -53.72% | -52.64% / -53.82% |
| cloud_YC (354) | 134.82 → 137.60 | 67.05 ± 0.24 (1.289) | 37.79 → 38.08 | 19.51 ± 0.14 (4.428) | 11.42% / 11.42% | -39.50% / -46.81% | -50.27% / -48.36% |
| LJ (1122) | 22.25 → 22.68 | 13.62 ± 0.07 (6.344) | 9.08 → 10.40 | 6.60 ± 0.07 (13.09) | 1.42% / 1.42% | -10.36% / -4.87% | -38.80% / -27.31% |
| Morse (1296) | 48.80 → 49.31 | 39.99 ± 0.32 (2.161) | 18.25 → 18.90 | 15.72 ± 0.28 (5.495) | 1.84% / 1.84% | -20.39% / -1.93% | -18.05% / -13.85% |
| FeC set 8 (434) | 429.31 → 429.04 | 303.99 ± 1.90 (0.2842) | 109.41 → 106.75 | 72.48 ± 1.93 (1.192) | 9.67% / 9.67% | -22.20% / -24.23% | -29.19% / -33.75% |
| YC (324) | 291.57 → 292.76 | 205.77 ± 1.79 (0.4199) | 68.67 → 69.27 | 49.27 ± 0.23 (1.754) | 5.10% / 5.10% | -19.99% / -28.35% | -29.43% / -28.26% |
| lj vapor (715) | 3.89 → 4.25 | 2.23 ± 0.01 (38.77) | 3.38 → 3.46 | 1.68 ± 0.02 (51.31) | 2.19% / 2.19% | -29.89% / -56.94% | -42.66% / -50.19% |
| morse slab (1419) | 8.25 → 8.90 | 5.62 ± 0.03 (15.39) | 7.80 → 7.90 | 3.96 ± 0.01 (21.84) | 2.27% / 2.27% | -30.06% / -64.01% | -31.93% / -49.31% |
| LJ (923) | 22.74 → 23.11 | 15.25 ± 0.10 (5.666) | 8.50 → 9.40 | 6.76 ± 0.04 (12.77) | 0.71% / 0.71% | -3.61% / -5.98% | -32.94% / -20.45% |
| Morse (648) | 21.77 → 21.68 | 19.02 ± 0.33 (4.544) | 8.39 → 8.48 | 7.38 ± 0.06 (11.7) | 1.01% / 1.01% | -12.13% / -2.78% | -12.65% / -11.99% |
| FeC set 7 (434) | 435.15 → 436.73 | 307.14 ± 3.18 (0.2813) | 99.45 → 101.44 | 71.14 ± 1.12 (1.214) | 8.75% / 8.75% | -21.79% / -24.49% | -29.42% / -28.46% |
| ReC (1456) | 1051.77 → 1054.13 | 728.40 ± 8.22 (0.1186) | 303.34 → 327.85 | 181.11 ± 4.07 (0.4771) | 11.23% / 11.23% | -22.13% / -26.73% | -30.75% / -40.30% |
| NiBN_1 (642) | 568.42 → 563.45 | 409.95 ± 2.10 (0.2108) | 140.85 → 144.09 | 97.72 ± 2.23 (0.8841) | 7.07% / 7.07% | -19.53% / -26.29% | -27.88% / -30.62% |
| PbTe (864) | 407.73 → 400.19 | 276.44 ± 6.61 (0.3125) | 107.19 → 104.01 | 71.93 ± 0.36 (1.201) | 1.78% / 1.78% | -24.74% / -29.20% | -32.20% / -32.90% |
| LiH (432) | 807.13 → 823.39 | 540.47 ± 1.95 (0.1599) | 149.50 → 151.82 | 115.55 ± 1.64 (0.7477) | 11.53% / 11.53% | -32.07% / -19.34% | -33.04% / -22.71% |

The optimized medians beat both baselines in 474 of 474 settings. Relative to the start, time on the newest inputs fell 29.90% on Portable CPU and 42.41% on AVX-512. On earlier inputs it fell 29.11% and 35.59%, respectively. Of 3,318 individual comparisons across all reservations, 3,304 beat the start and 3,298 beat the corrected baseline.

A separate check interleaved `85f0acb` with `9a56ddd` over 280 settings for seven repeats each. The table gives geometric mean time changes, faster settings and largest individual time changes vs that checkpoint. The two versions differed in printed final kinetic energy or one of the recorded work counts in 52 settings. All 280 new outcomes agreed with the primary runs.

| Group | P change | P wins | P worst | V change | V wins | V worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| held-balance | -3.49% | 28/32 | +8.28% | -0.78% | 16/32 | +16.53% |
| held-materials | -22.20% | 35/36 | +0.35% | -23.19% | 34/36 | +23.75% |
| held-offsets | +0.81% | 3/12 | +6.63% | -13.41% | 12/12 | -2.99% |
| held-rings | -23.36% | 12/12 | -11.11% | -36.86% | 12/12 | -14.71% |
| held-sparse | +0.26% | 12/27 | +1.41% | -1.04% | 24/27 | +0.91% |
| held-tilted | -1.60% | 13/21 | +0.94% | -8.84% | 19/21 | +1.34% |

Across these 280 settings step time fell 11.04%, with 220 lower medians. On the newest 96, 84 improved and time fell 18.95% overall. The largest initial loss, +23.75%, occurred on the eight-worker AVX-512 Pd–Cu–Ni–P alloy. Its optimized median was 142.15 µs/step with a MAD of 30.30 µs/step. The same binary in the primary study took 113.72 ± 1.83 µs/step.

### Repeating the losses against the previous checkpoint

We repeated **all** 60 slower held settings and all 137 slower settings from a separate 612-setting training comparison with `85f0acb`. The latter covered short NEP environments, mixtures, layer dimensions and zero-skin pair trajectories with translated atoms. Its initial time changes were −8.29% on Portable and −18.36% on AVX-512. These additional 8,274 trials used 21 new repeats per revision. All final work counts and printed kinetic energies agreed with the respective first measurements. This is a deliberately selected subset. Keep it separate from the seven-repeat statistics.

| Comparison | Settings | Initially slower | Still slower | Still over +2% | Largest repeat change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier held groups | 184 | 48 | 23 | 2 | +6.73% |
| New inputs | 96 | 12 | 8 | 1 | +4.05% |
| Supplementary training | 612 | 137 | 121 | 5 | +2.76% |

For the alloy the medians changed from 114.58 ± 1.79 to 112.71 ± 0.82 µs/step, **−1.64%**. The two largest remaining differences were on sixteen workers. AVX-512 NiBN₁ took 6.73% longer and Portable FeC set 3 took 6.69% longer. The paired changes were +7.45 ± 14.29 and +5.29 ± 7.79 percentage points. At eight workers the largest remaining loss on the new systems was 4.05% on the 55-atom translated Ar cluster with Portable LJ, 1.007 → 1.047 µs/step. Some small changes were consistent. The one-worker AVX-512 GaAs mixture slowed in all 21 trials by a paired 2.20 ± 0.47 percentage points. These are comparisons against the recent checkpoint. All the primary held-out medians improved relative to the starting and corrected baselines on the first CPU placement.

The two 16-worker losses led to a second test on all eight workloads from `held-balance` at that worker count. Use both backends and CPU orders. For each of twelve linker seeds repeat both builds five times without shortening the trajectories. All 3,840 work counts and printed endpoint energies matched the original measurements for their respective revisions. By the median of the twelve geometric mean time ratios, `9a56ddd` improved on `85f0acb` by 2.68 ± 1.08 percentage points starting on CPU 0, and 0.63 ± 1.22 points starting on CPU 8.

Across the 24 layout and CPU combinations, Portable FeC set 3 was faster in 22 (median change −5.06 ± 1.48 points). AVX-512 NiBN₁ was faster in 13 (−1.30 ± 6.27 points). Five of sixteen settings showed slower medians in this experiment. The largest increase was AVX-512 YC (+3.34 ± 10.10 points) and the most consistent was Portable ReC (+2.08 ± 2.22, slower in 19 of 24 combinations). Timing differences on sixteen workers are sensitive to placement and load. We keep the original repeat results above.

### Supplementary training inputs against the original baselines

Use the same frozen binaries and CPUs as in the main comparison on all 612 supplementary settings. These are training cases, including deliberately compressed [GaAs clusters](VALIDATION.md#full-replay-of-the-supplementary-workloads). The table shows seven repeats per binary and setting, 12,852 trajectories with 14,474,628 measured steps in all. Count medians faster than both controls and give the geometric mean time change against each.

| Workloads | Portable faster | vs start | vs corrected | AVX-512 faster | vs start | vs corrected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small groups | 80/80 | −24.42% | −24.23% | 80/80 | −48.75% | −48.52% |
| Mixtures | 80/80 | −23.58% | −23.52% | 78/80 | −32.22% | −32.65% |
| Large translations | 120/120 | −31.25% | −28.93% | 120/120 | −48.53% | −59.36% |
| Network layers | 26/26 | −24.91% | −25.31% | 25/26 | −15.50% | −17.33% |
| All four | 306/306 | −27.01% | −26.02% | 303/306 | −42.37% | −47.60% |

Three settings were slower on eight AVX-512 workers. The table gives changes against the starting and corrected medians in order, and the optimized wall time with MAD in µs/step. Each got 21 new interleaved repeats. Identical inputs gave the same work counts and printed end energies for each binary.

| Case | Seven vs S / C | Optimized, seven | 21 vs S / C | Optimized, 21 |
| --- | ---: | ---: | ---: | ---: |
| cloud_SiNW_18 | +13.01% / +13.71% | 94.74 ± 1.96 | −19.64% / −19.09% | 68.03 ± 2.19 |
| blend_SiNW_r | +0.61% / +0.67% | 99.30 ± 17.79 | −29.13% / −27.87% | 72.57 ± 0.50 |
| layer_30_17_255 | −3.31% / +1.89% | 200.05 ± 8.62 | −6.48% / −4.52% | 198.25 ± 3.36 |

At the second placement, with CPUs 8–15 first, all 612 medians improved relative to both controls. Time changes against the starting and corrected code were −27.00% and −26.04% on Portable and −42.79% and −47.83% on AVX-512. In table order, the three cases above improved by 20.62%, 27.13% and 4.83% against the corrected code. The different magnitudes between runs warrant caution about any single short measurement.

### Periodic sheet comparison

The [finite flakes](VALIDATION.md#finite-flakes-and-periodic-sheets) develop close contacts at 1 fs. We [reserved](EXPERIMENTS.md#sparse-environment-follow-up) three periodic structures with the same Gr/hBN weights to check throughput in a less extreme environment. This separate comparison used the same three binaries, flags, affinity and seed 4815. Draw initial velocities at 200 K for C in NVE, 300 K for BN with NHC and 450 K for the bilayer with SVR. Use τ = 100 fs, skins 0.52, 0.6 and 0.6 Å respectively, and energy every 100 steps. Run 250 warmup and 1,000 timed steps per trial.

All [18 settings](sheets.csv) at one, four and eight workers improved on both controls. Across seven trials per revision the largest relative MAD was 1.82%. Against the start and correction, time fell by 30.84% and 30.98% on Portable and by 28.42% and 28.84% on AVX-512. The 378 trials gave the same rebuild counts and final list sizes across revisions. The table shows eight workers, median ± MAD in µs/step.

| System | Backend | Start | Corrected | Optimized | Optimized µs/day | Rebuilds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| C, 640 atoms | Portable | 534.66 ± 6.01 | 535.83 ± 1.86 | 362.58 ± 6.59 | 0.2383 | 1.5% |
| C, 640 atoms | AVX-512 | 110.26 ± 1.08 | 113.74 ± 0.48 | 81.31 ± 0.77 | 1.063 | 1.5% |
| BN, 600 atoms | Portable | 492.46 ± 2.14 | 494.33 ± 6.49 | 333.23 ± 3.17 | 0.2593 | 3.5% |
| BN, 600 atoms | AVX-512 | 121.06 ± 0.39 | 122.25 ± 0.87 | 82.88 ± 0.73 | 1.043 | 3.5% |
| BN/C, 1,200 atoms | Portable | 1,432.53 ± 22.27 | 1,434.37 ± 4.47 | 1,027.00 ± 5.69 | 0.0841 | 5.9% |
| BN/C, 1,200 atoms | AVX-512 | 347.38 ± 1.61 | 350.12 ± 1.20 | 249.03 ± 0.32 | 0.3470 | 5.9% |

## Thermostat cost

Each column gives µs/step for a single worker, with MAD for NHC. The NVE column uses the optimized code at the same starting temperature. Δ is optimized NHC minus optimized NVE in µs/step. The last column gives the optimized NHC rebuild rate.

| Case | CPU | τ | Start NHC | Corrected NHC | Optimized NHC | NVE | Δ | Builds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gas (3000) | Portable | 10 | 11.918 ± 0.088 | 16.322 ± 0.071 | 7.311 ± 0.016 | 2.907 | 4.404 | 0.00% |
| Gas (3000) | AVX-512 | 10 | 12.320 ± 0.106 | 15.591 ± 0.139 | 3.768 ± 0.030 | 1.696 | 2.072 | 0.00% |
| Gas (3000) | Portable | 100 | 12.070 ± 0.086 | 13.726 ± 0.107 | 6.699 ± 0.023 | 2.907 | 3.792 | 0.00% |
| Gas (3000) | AVX-512 | 100 | 12.238 ± 0.044 | 13.086 ± 0.039 | 3.223 ± 0.016 | 1.696 | 1.527 | 0.00% |
| Gas (48) | Portable | 100 | 0.559 ± 0.001 | 0.602 ± 0.009 | 0.310 ± 0.001 | 0.106 | 0.203 | 1.43% |
| Gas (48) | AVX-512 | 100 | 0.568 ± 0.001 | 0.602 ± 0.002 | 0.217 ± 0.003 | 0.063 | 0.154 | 1.43% |
| LJ (48) | Portable | 100 | 4.809 ± 0.014 | 4.883 ± 0.009 | 4.242 ± 0.011 | 4.000 | 0.242 | 0.89% |
| LJ (48) | AVX-512 | 100 | 2.261 ± 0.009 | 2.326 ± 0.014 | 1.956 ± 0.018 | 1.765 | 0.191 | 0.89% |
| LJ (500) | Portable | 100 | 47.114 ± 0.317 | 47.495 ± 0.175 | 42.286 ± 0.265 | 40.758 | 1.528 | 1.09% |
| LJ (500) | AVX-512 | 100 | 18.787 ± 0.067 | 19.418 ± 0.191 | 17.518 ± 0.042 | 17.053 | 0.465 | 1.09% |

The 3,000-atom gas has identical velocities along x at 75 K. Advance exactly 100 fs without warmup. There are no interactions or rebuilds. At τ = 10 fs, four chain cycles per half-step brought the [peak temperature error](VALIDATION.md#four-link-thermostat-transient) below 10⁻⁶ K. These runs took 0.612 µs/step longer on Portable CPU and 0.545 on AVX-512 than the τ = 100 fs runs with a single cycle.

At ordinary coupling we used 50,000 measured steps for both 48-atom controls and 30,000 for LJ 500. The NHC cost above NVE for the 48-atom gas was 0.203 µs/step on Portable CPU and 0.154 on AVX-512. On the 500-atom crystal the changes were +3.75% and +2.73%. These are trajectory differences. The thermostatted crystal rebuilt 328 times on Portable CPU and 328 times on AVX-512, compared with 221 and 221 in NVE.

## Sensitivity to code placement and build settings

Across the [twelve-layout training study](#confirmation-after-the-first-evaluation), large gains on short rows outweighed many small losses on dense AVX-512 cases. Repeating the placement experiment with older code illustrates the same problem. In 61,440 trials comparing `85f0acb` with `a0d0304`, the Portable NEP group was 0.12% slower overall. The changes ranged from −1.34% to +1.92% across the twelve placements. Results of that experiment are preserved in `0406447:docs/STUDY.md`.

Repeat the diagnostics, dense pairs and eleven NEP cases at one and eight workers, with seven repeats, the same affinities and a fresh shuffle. These 4,032 additional trajectories compare revisions **within** a build. The first two builds use the default x86-64 target. The third enables `-C target-cpu=znver5` for the whole program including the Portable implementation. That binary requires a compatible processor. Times in the last two columns are optimized eight-worker FeC medians and MAD in µs/step.

| Build | CPU | N | vs start | vs corrected | Wins | 300 K | 1,300 K |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.100.1 | Portable | 32 | -26.46% | -26.72% | 32 | 148.84 ± 1.08 | 148.69 ± 0.80 |
| 1.100.1 | AVX-512 | 32 | -23.70% | -25.26% | 32 | 35.33 ± 0.64 | 35.70 ± 0.43 |
| 1.89.0 | Portable | 32 | -23.93% | -23.58% | 32 | 172.92 ± 0.63 | 172.34 ± 0.29 |
| 1.89.0 | AVX-512 | 32 | -22.47% | -23.13% | 32 | 35.70 ± 0.18 | 36.79 ± 0.69 |
| 1.100.1 znver5 | Portable | 32 | -35.45% | -35.24% | 32 | 111.68 ± 1.08 | 113.40 ± 0.48 |
| 1.100.1 znver5 | AVX-512 | 32 | -24.53% | -25.04% | 32 | 34.83 ± 0.44 | 35.40 ± 0.38 |

All 64 medians improved relative to both controls within each build. For every revision the printed kinetic energies, active worker counts, rebuilds and final entry counts agreed across the three builds. Use care with comparisons **between** builds. Each build ran in a separate block, so clock variation affects these ratios.

At `85f0acb`, the 1.89.0 build regressed against the starting revision on the AVX-512 Si nanowire. The compiler copied entire weight and moment tiles for individual accesses. With [indexed weights and borrowed tiles](EXPERIMENTS.md#sparse-environment-follow-up), the frozen version improved on the start in this build from 317.72 to 261.74 µs/step with one worker and from 46.67 to 38.66 with eight. Across 26 AVX-512 NEP settings, the optimized 1.89.0 run took 1.29% more time than the optimized default 1.100.1 run. With a global Zen 5 target the optimized times across all 32 settings per backend were 18.44% lower on Portable and 0.57% lower on AVX-512 than in the default build.

## Comparisons with independent CPU codes

Start the external code and rusty-md from the same NVE inputs exported by the benchmark. On CPU 0, interleave all three programs in shuffled order for seven repeats. Use 1 fs, 50 warmup steps, and the same measured step counts in each comparison. The table shows median ± MAD in µs/step with µs/day in parentheses. Both blocks used GCC 16.2.1, `-O3 -march=znver5 -DNDEBUG` for the C++ builds. The second block adds global `-C target-cpu=znver5` to Rust, including Portable. Only use this flag for a compatible host.

| System, atoms | Rust CPU flags | External | Portable | AVX-512 |
| --- | --- | ---: | ---: | ---: |
| LJ, 500 | default | 43.03 ± 0.03 (2.008) | 40.41 ± 0.02 (2.138) | 16.47 ± 0.03 (5.247) |
| Morse, 500 | default | 135.10 ± 0.25 (0.6395) | 102.18 ± 0.17 (0.8456) | 37.31 ± 0.09 (2.316) |
| FeC set 5, 217 | default | 8085.38 ± 4.28 (0.01069) | 1146.45 ± 3.17 (0.07536) | 291.74 ± 1.97 (0.2962) |
| C, 216 | default | 23965.37 ± 31.14 (0.003605) | 2671.36 ± 5.15 (0.03234) | 654.04 ± 2.13 (0.1321) |
| YC, 81 | default | 2463.54 ± 4.61 (0.03507) | 388.29 ± 0.84 (0.2225) | 124.31 ± 1.19 (0.695) |
| LJ, 500 | znver5 | 42.76 ± 0.04 (2.021) | 35.48 ± 0.02 (2.435) | 16.52 ± 0.01 (5.229) |
| Morse, 500 | znver5 | 134.59 ± 0.12 (0.642) | 101.10 ± 0.40 (0.8546) | 37.39 ± 0.03 (2.311) |
| FeC set 5, 217 | znver5 | 8050.31 ± 6.34 (0.01073) | 894.30 ± 2.70 (0.09661) | 280.73 ± 1.78 (0.3078) |
| C, 216 | znver5 | 23926.48 ± 14.81 (0.003611) | 2295.25 ± 4.54 (0.03764) | 654.59 ± 2.93 (0.132) |
| YC, 81 | znver5 | 2458.71 ± 0.54 (0.03514) | 329.31 ± 0.78 (0.2624) | 125.31 ± 0.63 (0.6895) |

* [LAMMPS OPT](../tools/compare_lammps.py) uses the serial `lj/cut/opt` and `morse/opt` styles for 15,000 and 10,000 steps. Both programs use 0.6 Å skin, test for rebuilds every step and sample energy every 100 steps. The LAMMPS loop timer includes formatting thermodynamic text. Rust consumes the sample in memory. At 100 fs, K agreed with the Portable export within 1.1e−13 eV. The default AVX-512 build ran 2.61 times as fast for LJ and 3.62 times as fast for Morse.
* [Direct NEP_CPU](../tools/compare_nep.py) runs 150 steps in the [C++ Verlet driver](../tools/nep_reference.cpp). The evaluator rebuilds on every call and returns per-atom energies and virials. Use zero skin and sample full observables every step in Rust. Rust computes system totals directly. K at 100 fs agreed within 4.4e−13 eV. The large time differences here include different list algorithms and API costs. The comparison covers these specific CPU implementations and work requirements. Use the buffered [FeC diagnostic](#fec-set-5-with-217-atoms) for typical NHC throughput.

## Tradeoffs and limits

The NEP force evaluation still accounts for most of the time on FeC, including at 1,300 K. Constructing descriptors and applying the network take most of the Portable time. On AVX-512, differentiating angular descriptors and executing partly occupied SIMD packets are also substantial costs. Better assignment can close only part of the observed gap between the mean and slowest worker. Small systems leave less independent work per core. High variability on 16 cores complicates measurement. We measured one Zen 5 host. The results do not predict performance on another processor or a GPU.

See the [development log](EXPERIMENTS.md#development-version-010) for incremental tests. They use different workloads and code layouts. Adding the incremental percentages would give a misleading total. Among the rejected experiments were approximate reciprocal square roots, sharing radial and angular polynomial work, padding short network batches to eight sites, tracking touched force ranges, and fusing coordinate packing into drift. The latter mostly moved cost from refresh to integration. One faster rearrangement of the vector cutoff polynomial failed its pre-existing accuracy bound at 1,654 probe points.

Individual activation and projection refinements at earlier checkpoints saved around 1%. To separate small changes from executable placement, shuffle text sections with twelve linker seeds on the same core. The portable activation and AVX-512 projection won 49 and 58 of 60 paired workload/seed comparisons respectively. Median time reductions across seeds were 1.66% and 1.36%. Thirteen longer repeats across 17 eight-worker settings gave 0.73% savings for that AVX-512 projection change. The final three-way timings above use ordinary link flags.

## Reproduction

### Quick check on eight workers

This runs the four FeC combinations with the supplied inputs and prints one CSV row per trial. The median and MAD go to stderr. On Linux, adjust the core list to your host. Omit `avx512` on CPUs without the required features.

```sh
unset RUSTFLAGS RMD_COUNTER_GATE RMD_TRACE CARGO_TARGET_DIR
cargo build --offline --locked --release --bin rmd-bench
export RMD_CPUS=0,1,2,3,4,5,6,7
for backend in portable avx512; do
    for t in 300 1300; do
        target/release/rmd-bench nep:FeC_set_5 "$backend" 8 4000 7 1000 "nhc:$t:100" 0.6 100
    done
done
```

### Preparing the benchmark inputs

Run in the repository root with Git, Rust 1.100.1, Python 3.12+ and Bash. The Linux pinning examples use taskset. The diagnostic, pairs, nep, thermostat, sampling and held suites work with the supplied assets. To include every row in the primary and occupancy CSVs, first prepare the optional inputs. The first two commands need network access if their six and eight checksum-pinned [nep-data models](https://gitlab.com/brucefan1983/nep-data/-/tree/face5eed17366eb366cd507714adc48142da5d21), respectively, are missing. Generated inputs stay under `assets/extra/` and `assets/models/dilute/`.

```sh
python3 tools/extra_models.py
python3 tools/materials.py
python3 tools/materials.py --sheets
python3 tools/cluster_gas.py
python3 tools/mix_species.py
python3 tools/shape_cases.py
python3 tools/dilute.py
python3 tools/dilute.py --sweep
python3 tools/translated.py
```

The optional `sheets` suite reuses the Gr/hBN weights from `flake_BN`. It is separate from `--matrix`. Use a periodic honeycomb with two atoms per cell and spacing 1.42 Å for C or 1.45 Å for BN. The mixed bilayer uses a common 1.435 Å spacing with C displaced by one bond in plane and 3.4 Å out of plane. Every simulation cell has a 40 Å perpendicular repeat.

### Comparing three revisions

[study.py](../tools/study.py) builds local Git archives offline with the same timing driver. The CPU list assumes the topology above. Adjust it to the host. Output contains one row per trial. Use an empty results directory.

```bash
set -eu
mkdir -p results/study
unset RUSTFLAGS RMD_COUNTER_GATE RMD_TRACE RMD_CPUS CARGO_TARGET_DIR
team=(--cpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15)
python3 tools/study.py --matrix --rev 16d1018 --rev d37b91a --rev 9a56ddd \
    "${team[@]}" >results/study/trials.csv
python3 tools/summarize.py --repeats 7 --relative-to 16d1018 \
    results/study/trials.csv >results/study/summary.csv
python3 tools/study_overview.py --work results/study/summary.csv 16d1018 d37b91a 9a56ddd
```

The last command checks the full matrix and reproduces the suite-level time changes and win counts. It groups both `nep` and `extra` under NEP, and both `held` and `held-extra` under held workloads. For a smaller comparison omit that command and replace `--matrix` with `diagnostic --workers 8`, or e.g. `nep extra --workers 1 4 8`. Each group restarts the shuffle, so selecting one complete group yields the same order within it. For earlier studies use the groups and scripts recorded in the corresponding revisions, including the 650-setting comparison in `8086c0c` and the 834-setting comparison in `0406447`.

For the [periodic sheet comparison](#periodic-sheet-comparison), prepare the three extra structures with `python3 tools/materials.py --sheets` and use the following commands. The first command uses the Gr/hBN weights if these are already present, or downloads that one pinned model.

```bash
python3 tools/materials.py --sheets
python3 tools/study.py sheets --workers 1 4 8 --cpus 0,1,2,3,4,5,6,7 \
    --rev 16d1018 --rev d37b91a --rev 9a56ddd --repeats 7 --seed 71601 >results/study/sheets.csv
python3 tools/summarize.py --repeats 7 --relative-to 16d1018 \
    results/study/sheets.csv >results/study/sheets.summary
python3 tools/study_overview.py --sheets --work results/study/sheets.summary 16d1018 d37b91a 9a56ddd
```

The planned confirmation used `--confirm results/study/sheets.summary --repeats 21 --seed 71602` with the same revisions and CPUs. There were no slower medians to retest.

### Confirmation and CPU placement

Use the same executables for the conditional 21-repeat check.

```bash
bins=()
for rev in 16d1018 d37b91a 9a56ddd; do
    id=$(git rev-parse "$rev")
    bins+=(--binary "$id" "target/study/$id/release/rmd-bench")
done
python3 tools/study.py --confirm results/study/summary.csv --repeats 21 --seed 8923 \
    "${team[@]}" "${bins[@]}" >results/study/recheck.csv
if test -s results/study/recheck.csv; then
    python3 tools/summarize.py --repeats 21 --relative-to 16d1018 \
        results/study/recheck.csv >results/study/recheck-summary.csv
fi
```

The extra 21 repeats used the archived settings so a replay on another host selects the same cases. Run this with the current `tools/study.py`, which adds `--confirm-within` and `--include-settings` after the engine freeze. The first flag compares the candidate median to 90% of the faster baseline when given 10. The second takes the union with settings in an earlier summary. Match the CPU placement and full simulation parameters. To choose the near ties from a new comparison, substitute its summary for `docs/study.csv`.

```bash
git show 0406447:docs/recheck.csv >results/study/previous.csv
python3 tools/study.py --confirm docs/study.csv --confirm-within 10 \
    --include-settings results/study/previous.csv --repeats 21 --seed 31681 \
    "${team[@]}" "${bins[@]}" >results/study/narrow.csv
python3 tools/study.py --confirm docs/occupancy.csv --confirm-within 10 \
    --include-settings docs/occupancy-recheck.csv --repeats 21 --seed 31682 \
    --cpus 0,1,2,3,4,5,6,7 "${bins[@]}" >results/study/sparse-repeat.csv
python3 tools/summarize.py --repeats 21 --relative-to 16d1018 \
    results/study/narrow.csv results/study/sparse-repeat.csv >results/study/margins.csv
```

For a second measurement of all settings, reverse the order of the two L3 groups. Keep the executable paths fixed and start with a fresh shuffle. The last two commands check any slower settings at this placement. As above, an empty file means that no setting met the rule.

```bash
other=(--cpus 8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7)
second=(--cpus 8,9,10,11,12,13,14,15)
python3 tools/study.py --matrix "${other[@]}" "${bins[@]}" --seed 33928 >results/other.csv
python3 tools/study.py density clusters --workers 1 8 "${second[@]}" "${bins[@]}" \
    --seed 33929 >results/other-sparse.csv
for file in other other-sparse; do
    python3 tools/summarize.py --repeats 7 --relative-to 16d1018 \
        "results/$file.csv" >"results/$file.summary"
done
python3 tools/study.py --confirm results/other.summary "${other[@]}" "${bins[@]}" \
    --repeats 21 --seed 33930 >results/other-confirm.csv
python3 tools/study.py --confirm results/other-sparse.summary "${second[@]}" "${bins[@]}" \
    --repeats 21 --seed 33931 >results/other-sparse-confirm.csv
```

### Sustained trajectories and affinity

To repeat the sustained comparisons with the same executables, use these commands.

```bash
python3 tools/study.py diagnostic --workers 8 "${team[@]}" --repeats 128 --seed 995561 \
    "${bins[@]}" >results/study/repeat.csv
python3 tools/study.py diagnostic --workers 8 "${team[@]}" --repeats 7 --seed 995562 \
    --factor 10 "${bins[@]}" >results/study/long.csv
python3 tools/summarize.py --repeats 128 --relative-to 16d1018 results/study/repeat.csv
python3 tools/summarize.py --repeats 7 --relative-to 16d1018 results/study/long.csv
```

For the 32-repeat blocks use the median and MAD of `us_step` where `rep` is at most 32 or above 96, separately for each revision, backend and temperature. For the [independent replay](VALIDATION.md#replay-benchmark-configurations) use `--study nep:FeC_set_5 1x1x1 nhc:300:100 0.6 8 1000 40000` and repeat with `nhc:1300:100`.

To compare physical placements pass one `--placement` for each CPU list. The 16-worker interleaved group alternates the same two caches as the eight-worker split.

```bash
python3 tools/study.py diagnostic pairs nep --backend avx512 --repeats 15 \
    --seed 8651 --rev e358a23 --rev 9a56ddd \
    --placement 0,1,2,3,4,5,6,7 --placement 8,9,10,11,12,13,14,15 \
    --placement 0,8,1,9,2,10,3,11 \
    --placement 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    --placement 0,8,1,9,2,10,3,11,4,12,5,13,6,14,7,15 >results/placement.csv
python3 tools/summarize.py --repeats 15 --relative-to e358a23 results/placement.csv
```

### Linker layout and sparse cases

For the separate code placement study use the ELF LLD linker. The build passes `--shuffle-sections=.text.*=seed` for seeds 1–12. For each layout compute the ratio of the two medians in each setting and take the geometric mean across settings. The runner reports the median and MAD across those twelve means. This check uses shorter timed intervals with unchanged warmup. Keep its rows separate from the main comparison.

```bash
for cpu in avx512 portable; do
    scale=.15
    if [[ $cpu == portable ]]; then scale=.065; fi
    python3 tools/study.py nep extra --backend "$cpu" --workers 1 --cpus 0 \
        --rev e358a23 --rev 9a56ddd --layouts 12 --factor "$scale" \
        --repeats 4 --seed 89231 >"results/layout-$cpu.csv"
    python3 tools/summarize.py --repeats 4 --relative-to e358a23 \
        "results/layout-$cpu.csv" >"results/layout-$cpu.summary"
done
```

The separate occupancy checks use the ordered and shuffled dimers and octahedra generated with `tools/dilute.py --sweep` above. `density` changes the fraction of dimers and their order. `clusters` changes the number of sites per group at similar numbers of edges. Sizes range from 480 to 2,940 atoms. Each sweep starts at 8 K. The remaining suites include gas, mixed and encounter cases.

```sh
python3 tools/study.py density clusters dilute imbalance flight \
    --workers 1 8 --cpus 0,1,2,3,4,5,6,7 \
    --rev 419511e --rev 9a56ddd --layouts 12 --repeats 5 --seed 226187 \
    >results/occupancy.csv
python3 tools/summarize.py --repeats 5 --relative-to 419511e \
    results/occupancy.csv >results/occupancy.summary
```

Also run the two extra occupancy suites against the original and corrected baselines using the same ordinary executables as the main study. Use the Bash `bins` array from the conditional check above. The additional confirmation uses the same rule with seed 41535.

```bash
python3 tools/study.py density clusters --workers 1 8 --cpus 0,1,2,3,4,5,6,7 \
    "${bins[@]}" --repeats 7 --seed 13415 >results/direct.csv
python3 tools/summarize.py --repeats 7 --relative-to 16d1018 \
    results/direct.csv >results/direct.summary
python3 tools/study_overview.py --occupancy results/direct.summary 16d1018 d37b91a 9a56ddd
python3 tools/study.py --confirm results/direct.summary --cpus 0,1,2,3,4,5,6,7 \
    "${bins[@]}" --repeats 21 --seed 41535 >results/direct-again.csv
```

### Training and held-out comparisons

The [training comparisons for the previous checkpoint](EXPERIMENTS.md#follow-ups-on-translation-occupancy-and-nep) used the layout commands in `0406447:docs/STUDY.md`. To repeat the optional short-environment and large-layer sweeps at the current revision, use the additional commands below. The layer sweep raises the private reference limits described in [validation](VALIDATION.md).

```bash
python3 tools/motifs.py
python3 tools/shape_cases.py --layers
python3 tools/study.py motifs mixtures shifts layers --workers 1 8 --cpus 0,1,2,3,4,5,6,7 \
    --rev 85f0acb --rev 9a56ddd --repeats 7 --seed 67521 >results/optional.csv
python3 tools/summarize.py --repeats 7 --relative-to 85f0acb results/optional.csv >results/optional.summary
```

For the paired layout study of the integrated candidates, use the same settings across both revisions. The factor scales only the measured interval. The study program prints the geometric mean for each layout and the overall change on stderr.

```bash
layout_trial() {
    local group=$1 seed=$2 scale=$3
    shift 3
    python3 tools/study.py "$@" --workers 1 8 --cpus 0,1,2,3,4,5,6,7 \
        --rev 85f0acb --rev 5b6960d --layouts 12 --factor "$scale" \
        --repeats 3 --seed "$seed" >"results/layout-$group.csv"
}
layout_trial port 67525 .14 nep extra mixed diagnostic rings channels basis --backend portable
layout_trial avx 67526 .30 nep extra mixed diagnostic rings channels basis --backend avx512
layout_trial short 67527 .22 motifs mixtures
layout_trial other 67528 .17 shifts translated density pairs sampling renewal
python3 tools/study.py nep extra mixed diagnostic rings channels basis --backend avx512 \
    --workers 1 8 --cpus 0,1,2,3,4,5,6,7 --rev 5b6960d --rev 9a56ddd \
    --layouts 12 --factor .45 --repeats 3 --seed 67720 >results/layout-radial.csv
```

For the direct comparison with `85f0acb` on its 28 reserved workloads and the 16 fresh inputs, run the following commands. Use the same `team` array as for the main study.

```bash
held_trial() {
    local group=$1 seed=$2
    shift 2
    python3 tools/study.py "$group" --workers "$@" "${team[@]}" --repeats 7 \
        --seed "$seed" --rev 85f0acb --rev 9a56ddd >"results/$group.csv"
    python3 tools/summarize.py --repeats 7 --relative-to 85f0acb "results/$group.csv"
}
held_trial held-tilted 45591 1 4 8
held_trial held-sparse 45592 1 4 8
held_trial held-balance 45593 1 4 8 16
held_trial held-rings 45594 1 4 8
held_trial held-materials 45595 1 4 8
held_trial held-offsets 45596 1 4 8
python3 tools/summarize.py --repeats 7 --relative-to 85f0acb \
    results/{held-tilted,held-sparse,held-balance,held-rings,held-materials,held-offsets,optional}.csv \
    >results/previous.summary
old=$(git rev-parse 85f0acb)
opt=$(git rev-parse 9a56ddd)
python3 tools/study.py --confirm results/previous.summary "${team[@]}" \
    --binary "$old" "target/study/$old/release/rmd-bench" \
    --binary "$opt" "target/study/$opt/release/rmd-bench" \
    --repeats 21 --seed 31683 >results/previous-repeat.csv
```

Repeat the whole `held-balance` group at 16 workers with both placements, pairing the same twelve linker seeds on the two revisions. Each setting uses five full trajectories per linker seed.

```bash
python3 tools/study.py held-balance --workers 16 "${team[@]}" --rev 85f0acb --rev 9a56ddd \
    --layouts 12 --repeats 5 --seed 67290 >results/balance-0.csv
python3 tools/study.py held-balance --workers 16 "${other[@]}" --rev 85f0acb --rev 9a56ddd \
    --layouts 12 --repeats 5 --seed 67291 >results/balance-8.csv
```

For the additional comparison on the same 612 training settings against the two original baselines, restore the three primary binaries. The final command runs only the settings where at least one baseline had a lower median.

```bash
python3 tools/study.py motifs mixtures shifts layers --workers 1 8 --cpus 0,1,2,3,4,5,6,7 \
    "${bins[@]}" --repeats 7 --seed 66901 >results/training.csv
python3 tools/summarize.py --repeats 7 --relative-to 16d1018 \
    results/training.csv >results/training.summary
python3 tools/study.py --confirm results/training.summary --cpus 0,1,2,3,4,5,6,7 \
    "${bins[@]}" --repeats 21 --seed 66902 >results/training-repeat.csv
```

For the supplementary check on the second cache group, change both CPU lists to `8,9,10,11,12,13,14,15`, use seeds 66911 and 66912 and choose separate names for the outputs.

### Compiler sensitivity

To repeat the build sensitivity check, run this once with each compiler and flag combination, using a distinct output name for each run. Global CPU targeting here requires the matching hardware, including on the Portable path.

```bash
python3 tools/study.py diagnostic pairs nep extra --workers 1 8 \
    --cpus 0,1,2,3,4,5,6,7 --repeats 7 --seed 908114 \
    --rev 16d1018 --rev d37b91a --rev 9a56ddd >results/compiler.csv
python3 tools/summarize.py --repeats 7 --relative-to 16d1018 results/compiler.csv
```

### Profiling natural list builds and reuse

Use separate builds for timing breakdowns. `profile-workers` times each dispatch and worker assignment. `profile` adds per-site timers and lane counters. The [trace writer](../tools/bench_trace.rs) stores records in preallocated buffers and creates a **new** file. Use a fresh path for each run. Each step is its own segment of the same simulation. Check the build counts, final list length and printed kinetic energy against the uninstrumented rows.

```sh
mkdir -p results
export RMD_CPUS=0,1,2,3,4,5,6,7
cargo build --offline --locked --release --bin rmd-bench --features profile-workers
RMD_TRACE=results/thermal.trace target/release/rmd-bench \
    nep:FeC_set_5 avx512 8 4000 7 1000 nhc:1300:100 0.6 100
python3 tools/phase_report.py --workers --tails results/thermal.trace
```

Repeat with `profile`, at 300 K and with `portable`. For the corrected trace build `6911521` with `profile` and copy just the `pin` function from the current `tools/bench.rs` before compiling. This keeps the same name-based CPU placement outside the timed interval. The older trace format lacks some counters. To check for core effects, use one repeat per file with `profile-workers`, rotating the CPU list by one place each time. Pass all eight files for one condition to `tools/phase_report.py --combine --workers --tails`. The [reader](../tools/phase_report.py) checks for identical work assignments before combining.

For the [short-environment profiles](#short-environments), work from the repository root after running `tools/motifs.py`. Build the tracer and its matching library together at each revision. Use the same `phase_report.py` as above on each trace.

```bash
for rev in 85f0acb 9a56ddd; do
    tracer=target/profile-"$rev"
    mkdir -p "$tracer"
    git archive "$rev" Cargo.toml Cargo.lock build.rs src tools | tar -xf - -C "$tracer"
    cargo build --manifest-path "$tracer/Cargo.toml" --release --offline --locked \
        --features profile --bin rmd-bench
    for cpu in portable avx512; do
        trace_rows() {
            local case=$1 steps=$2 ens=$3 trace="results/$rev-$cpu-$1.trace"
            RMD_CPUS=0,1,2,3,4,5,6,7 RMD_TRACE="$trace" \
                "$tracer/target/release/rmd-bench" "extra:$case" "$cpu" 8 "$steps" 5 50 "$ens" 0.6 100
            python3 tools/phase_report.py --workers --tails "$trace"
        }
        for tag in YC_2 GaAs_3 C_4 Si_6 FeC_set_5_8; do
            trace_rows pilot_"$tag" 400 svr:90:75
        done
        for tag in YC_r C_g Si_r; do
            trace_rows blend_"$tag" 260 svr:60:100
        done
    done
done
```

For the [independent rotation test](../tools/rotation_report.py) rebuild with `--features profile-workers`. Use the same `profile-workers` executable and the seven-repeat fixed file above, followed by one **new** file for each rotation. Put the identity rotation first, then move the first CPU to the end of the list at each iteration. This script relies on the order of the filenames. The Linux benchmark identifies the caller by process ID and the other workers by their explicit thread names.

```bash
for k in {0..7}; do
    cpus=$(python3 -c "print(','.join(str((i+$k)%8) for i in range(8)))")
    RMD_TRACE="results/rot$k.trace" RMD_CPUS="$cpus" target/release/rmd-bench \
        nep:FeC_set_5 avx512 8 4000 1 1000 nhc:1300:100 0.6 100
done
python3 tools/rotation_report.py results/thermal.trace results/rot{0..7}.trace
```

### Counters and instruction samples

[counters.py](../tools/counters.py) uses Linux x86-64 user-space perf events on the child process. The raw events are specific to Zen 5 and require suitable OS permissions. The reader rejects [multiplexed counters](https://man7.org/linux/man-pages/man2/perf_event_open.2.html). It accepts a helper with zero enabled time only for a zero count and no change to its previously active [scheduling record](https://docs.kernel.org/scheduler/sched-stats.html). Use a **normal release** build and repeat for each counter set.

```sh
cargo build --offline --locked --release --bin rmd-bench
for events in basic zen5-memory zen5-math zen5-width; do
    python3 tools/counters.py --events "$events" -- target/release/rmd-bench \
        nep:FeC_set_5 avx512 8 4000 7 1000 nhc:1300:100 0.6 100 >"results/$events.csv"
done
```

The sustained clock check used the same `basic` event command with `avx512 8 4000 768 1000 nhc:300:100 0.6 100`. The timing CSV goes to stderr ahead of the human-readable summary. For each repeat divide the sum of all eight cycle counts by the sum of their `runtime_ns`. Take the median across consecutive groups of 96 repeats. Boost state and prior work affect this trace.

For the separate high-variability check use the optimized executable with the original 13 settings, plus the 300 K and 1,300 K AVX-512 diagnostics. Select the optimized rows with MAD greater than 10% of the median in the main and previous-checkpoint comparisons. Deduplicate by the fields in `study.py` and add the two diagnostic rows. Use both placements above. Run a block of eight new repeats each time, as in this example for the alloy.

```bash
rmd="target/study/$(git rev-parse 9a56ddd)/release/rmd-bench"
args=(extra:alloy_PdCuNiP avx512 8 210 8 50 nhc:400:100 0.37 100 1x1x1)
export RMD_CPUS=0,1,2,3,4,5,6,7
"$rmd" "${args[@]}" >results/plain.csv
for e in basic zen5-memory; do
    python3 tools/counters.py --events "$e" -- "$rmd" "${args[@]}" \
        >"results/$e.threads" 2>"results/$e.timing"
done
```

For the complete experiment, give each block its own output files. Sort settings by the strings for case, tile, backend, workers, steps, warmup, ensemble, skin, output and pair parameters. Form the product with placements (first CPU 0 then 8) and modes (plain, basic, zen5-memory). With a single `random.Random(270601)` use `sample(product, len(product))` eight times to permute the 90 blocks independently. This gives 64 trials per combination.

For the [instruction samples](../tools/pmu_samples.py), Linux `perf record` must support control pipes. Install GNU `objdump` and `llvm-addr2line` and retain the release line tables. The fallback GNU `addr2line` can miss inline frames in this build. Use identical arguments with the ordinary binaries from the matched study. Change the period to four times the one below plus three for Portable. The raw events `rff43` and `r0229` count demand fills and store dispatches on Zen 5. Both the counter and sampling tools use a pipe rendezvous before and after the measured part of each repeat.

```bash
cargo build --offline --locked --release --bin rmd-bench
export RMD_CPUS=0,1,2,3,4,5,6,7
for option in cycles:1000003 rff43:65537 r0229:262147; do
    python3 tools/pmu_samples.py --event "${option%:*}:u" --period "${option#*:}" -- \
        target/release/rmd-bench nep:FeC_set_5 avx512 8 4000 7 1000 nhc:1300:100 0.6 100 \
        >"results/${option%:*}-samples.csv"
done
```

### External programs

For the external comparisons, follow the [standalone build commands](PERFORMANCE.md#external-comparisons) using the versions of the wrappers in this tree. Use CPU 0 with the default Rust target first. Repeat both scripts with `RUSTFLAGS="-C target-cpu=znver5"` for the whole Rust binary. The C++ flags remain unchanged. The external builds require a processor compatible with that target.

```bash
unset RMD_CPUS RMD_TRACE RMD_COUNTER_GATE RUSTFLAGS
for target in default znver5; do
    if [[ $target == znver5 ]]; then export RUSTFLAGS="-C target-cpu=znver5"; fi
    python3 tools/compare_lammps.py --cpu 0 --repeats 7
    python3 tools/compare_nep.py --cpu 0 --repeats 7
done
unset RUSTFLAGS
```
