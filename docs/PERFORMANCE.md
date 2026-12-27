# Single-trajectory performance

For design 0.8 see the [CPU execution paths](NATIVE.md) and [numerical checks](VALIDATION.md#spatial-and-measurement-checks-for-design-08).

This report records the historical comparison at `0c584ac`, reviewed at `16d1018`. The words “release” and “current” in this report and its two CSV files refer to that snapshot. See the [README](../README.md) for the current development version.

On eight cores of a Ryzen 9 9955HX, the 500-atom Lennard-Jones trajectory ran at **20.21 µs/day** with AVX-512 and **8.52 µs/day** with portable CPU code. The same eight cores delivered **1.81 µs/day** for a 217-atom Fe/C cluster and **1.00 µs/day** for 216-atom periodic carbon with AVX-512 NEP4. Each number includes maintenance of the neighbor list and the work of the integrator.

## Main workloads

Times are median ± MAD in wall-clock µs/step. Rates are simulated µs/day at 1 fs per step. Gain compares each release backend with its own first implementation on the same core budget. The [full data](benchmarks.csv) give baseline times, dispersion, lengths, parameters and work counts. [Measurement](#measurement) describes the setup.

| System and atoms | Cores | Portable time | Rate | Gain | AVX-512 time | Rate | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ 500 | 1 | 44.361 ± 0.027 | 1.948 | 1.37× | 17.628 ± 0.006 | 4.901 | 3.46× |
| LJ 500 | 8 | 10.142 ± 0.020 | 8.519 | 2.33× | 4.276 ± 0.017 | 20.21 | 6.84× |
| Morse 500 | 1 | 116.687 ± 0.131 | 0.7404 | 1.11× | 38.350 ± 0.126 | 2.253 | 1.95× |
| Morse 500 | 8 | 19.457 ± 0.069 | 4.441 | 1.64× | 7.160 ± 0.046 | 12.07 | 4.19× |
| LJ 2000 | 1 | 237.186 ± 0.429 | 0.3643 | 1.20× | 69.972 ± 0.145 | 1.235 | 3.38× |
| LJ 2000 | 8 | 37.262 ± 0.375 | 2.319 | 2.19× | 15.507 ± 0.060 | 5.572 | 5.74× |
| FeC set 5, 217 | 1 | 1439.169 ± 2.204 | 0.06003 | 2.24× | 319.113 ± 0.791 | 0.2708 | 1.88× |
| FeC set 5, 217 | 8 | 217.896 ± 1.509 | 0.3965 | 2.22× | 47.644 ± 0.260 | 1.813 | 3.19× |
| C 216 | 1 | 3336.735 ± 2.758 | 0.02589 | 2.31× | 575.735 ± 1.682 | 0.1501 | 2.03× |
| C 216 | 8 | 468.823 ± 6.429 | 0.1843 | 2.32× | 86.118 ± 1.992 | 1.003 | 2.21× |
| NiBN 175 | 1 | 823.577 ± 2.976 | 0.1049 | 2.03× | 197.072 ± 0.602 | 0.4384 | 1.97× |
| NiBN 175 | 8 | 124.363 ± 1.222 | 0.6947 | 1.93× | 30.288 ± 0.091 | 2.853 | 2.60× |
| YC 81 | 1 | 500.356 ± 1.956 | 0.1727 | 1.74× | 109.088 ± 0.073 | 0.792 | 1.94× |
| YC 81 | 8 | 74.173 ± 0.072 | 1.165 | 1.83× | 17.472 ± 0.021 | 4.945 | 2.99× |

The LJ 500 system is orthorhombic. Morse 500 and the 2 × 2 × 1 replication for LJ 2000 use the triclinic input. The FeC and C models use 120 hidden neurons, NiBN uses 63 and YC uses an 89-element NEP4 model with ZBL and 80 neurons. YC and the additional NiBN_1 case exercise different subsets of the same fit. Across the seven workloads, the geometric mean speedup over the corresponding initial implementation was 1.65× portable and 2.29× AVX-512 on one core, 2.05× and 3.67× on eight. The release ran faster in all 196 paired trials.

## Held-out evaluation

Before optimization we reserved the triclinic Ar cluster, ReC and FeCH for performance evaluation. Two further models were held back from the additional [nep-data inputs](../tests/fixtures/README.md#optional-additional-models). All were eligible for numerical testing. The Morse cluster uses D = 0.009 eV, α = 1.42 Å⁻¹, r₀ = 3.68 Å and cutoff 7.6 Å. ReC and FeCH have 58 and 63 hidden neurons. The extra LiH model has equal 5 Å cutoffs and 30 neurons. Diamond has 17 radial and 13 angular basis functions and 100 neurons.

| System and atoms | Cores | Portable time | Rate | Gain | AVX-512 time | Rate | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ cluster 923 | 1 | 63.666 ± 0.066 | 1.357 | 1.24× | 26.132 ± 0.052 | 3.306 | 3.11× |
| LJ cluster 923 | 8 | 20.542 ± 0.065 | 4.206 | 1.41× | 8.215 ± 0.028 | 10.52 | 3.83× |
| Morse cluster 923 | 1 | 146.545 ± 0.110 | 0.5896 | 1.07× | 49.780 ± 0.160 | 1.736 | 1.84× |
| Morse cluster 923 | 8 | 29.971 ± 0.091 | 2.883 | 1.26× | 11.833 ± 0.035 | 7.302 | 2.77× |
| ReC 728 | 1 | 3350.426 ± 11.134 | 0.02579 | 1.91× | 805.872 ± 3.126 | 0.1072 | 2.08× |
| ReC 728 | 8 | 499.352 ± 5.454 | 0.173 | 2.10× | 159.466 ± 7.720 | 0.5418 | 3.10× |
| FeCH 2418 | 1 | 5935.518 ± 7.335 | 0.01456 | 2.26× | 2043.236 ± 4.608 | 0.04229 | 1.87× |
| FeCH 2418 | 8 | 989.038 ± 42.569 | 0.08736 | 4.36× | 384.511 ± 5.122 | 0.2247 | 4.19× |
| LiH 216 | 1 | 2773.540 ± 4.325 | 0.03115 | 1.64× | 463.073 ± 0.755 | 0.1866 | 2.14× |
| LiH 216 | 8 | 400.078 ± 5.079 | 0.216 | 1.75× | 78.078 ± 1.306 | 1.107 | 3.58× |
| Diamond 216 | 1 | 3945.032 ± 1.860 | 0.0219 | 2.42× | 677.315 ± 2.095 | 0.1276 | 1.89× |
| Diamond 216 | 8 | 553.759 ± 14.205 | 0.156 | 2.46× | 99.774 ± 3.010 | 0.866 | 2.14× |

Across these six cases, the geometric mean gain was **1.68× portable and 2.12× AVX-512 on one core**, and **2.03× and 3.19× on eight**. All 24 median comparisons improved over the original implementations. Each of the 168 paired trials took less time with the release code. The smallest median throughput gain was 6.9% on single-core portable Morse. For FeCH on eight AVX-512 workers, the 160-step windows gave a relative MAD of 1.33% and a range of 379–429 µs/step. Its seven final kinetic energies agreed to all printed digits. It rebuilt 23 times in each run. See the [longer measurements](#repeatability-and-sustained-throughput) for comparison.

Neighbor density and movement matter separately. At the end of the eight-core AVX-512 runs, carbon had 70,272 entries with two builds in 800 timed steps. The same number of LiH atoms had 17,436 entries with 131 builds in 1,200 steps. All of these timings include the rebuilds.

## Scaling

Median µs/step at each physical core budget. The last two columns give speedup relative to the same backend on one core. Changing the budget can change replica layout and the working set per core, so the cost per atom can also change.

| System and atoms | Backend | 1 | 2 | 4 | 8 | 16 | 8 vs 1 | 16 vs 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ 500 | Portable | 44.36 | 24.82 | 14.80 | 10.14 | 14.32 | 4.37× | 3.10× |
| LJ 500 | AVX-512 | 17.63 | 10.37 | 6.42 | 4.28 | 7.10 | 4.12× | 2.48× |
| LJ 2000 | Portable | 237.19 | 97.96 | 56.09 | 37.26 | 55.17 | 6.37× | 4.30× |
| LJ 2000 | AVX-512 | 69.97 | 40.33 | 24.47 | 15.51 | 21.72 | 4.51× | 3.22× |
| FeC set 5, 217 | Portable | 1439.17 | 751.35 | 400.02 | 217.90 | 184.72 | 6.60× | 7.79× |
| FeC set 5, 217 | AVX-512 | 319.11 | 161.68 | 87.51 | 47.64 | 53.90 | 6.70× | 5.92× |
| C 216 | Portable | 3336.73 | 1731.88 | 893.26 | 468.82 | 323.05 | 7.12× | 10.33× |
| C 216 | AVX-512 | 575.73 | 297.82 | 158.58 | 86.12 | 70.09 | 6.69× | 8.21× |

On this machine, start with eight nearby cores and measure the actual trajectory. Crossing the L3 boundary increased LJ 500 time by 66% on AVX-512. In a separate placement experiment during development, spreading the same eight workers over two L3 groups increased this workload from 5.79 to 13.04 µs/step. The larger compute cost per atom for portable NEP made 16 workers useful. For AVX-512 carbon the eight- and 16-core times were 86.118 ± 1.992 and 70.092 ± 9.938 µs/step. Even in the main group, a universal best worker count would be misleading.

With AVX-512 on FeCH the change from 384.51 to **369.28 µs/step (0.234 µs/day)** was smaller than the 22.42 µs/step MAD at 16 workers. Both Ar cluster runs took longer on 16 workers. Diamond changed from 99.774 ± 3.010 to 74.242 ± 1.992 µs/step. Across all release groups the median relative MAD was 0.27% at eight workers and 2.19% at 16. The highest value was 14.2% for carbon on 16 AVX-512 workers.

## Sampling, ensembles and model variation

Times below are µs/step at an eight-core budget. `Full` requests energy, temperature and all nine components of the virial every step. NVT columns sample energy every 100 steps. These cases ran in separate blocks, so differences between output disabled and sparse output can reflect system noise.

| Workload | NVE no output | NVE energy / 100 | NVE Full | NHC | SVR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Morse 500 portable | 20.107 | 19.457 | 27.173 | 21.434 | 21.259 |
| Morse 500 AVX-512 | 7.485 | 7.160 | 9.479 | 8.210 | 7.967 |
| YC 81 portable | 77.703 | 74.173 | 79.681 | 79.229 | 79.451 |
| YC 81 AVX-512 | 18.056 | 17.472 | 18.129 | 18.450 | 18.224 |

With zero skin, AVX-512 LJ 500 rebuilt the list every step and took 64.74 µs/step, versus 4.276 at 0.6 Å and 4.338 at 1.2 Å. FeC 5 went from 47.64 at 0.6 Å to 77.41 with zero skin. Carbon took 90.29 µs/step with a 0.25 Å skin. A larger skin can reduce search frequency at the cost of more distance checks. For the four additional 216-atom development crystals, the AVX-512 median ranged from 27.22 (PbTe) to 51.69 (SiNW). The CSV also contains an alternate Morse fit and a small LJ crystal with an extended cutoff.

## Independent one-core comparisons

Each comparison interleaves seven repetitions per program on CPU 0. Start from the exact unwrapped positions, masses and velocities exported by the benchmark. The table gives median ± MAD in µs/step with µs/day alongside. Absolute times in these separate blocks differ slightly from the main sweep.

| System and atoms | Reference time | Rate | Portable time | Rate | AVX-512 time | Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ 500 | 44.617 ± 0.324 | 1.936 | 46.318 ± 0.317 | 1.865 | 18.795 ± 0.152 | 4.597 |
| Morse 500 | 138.088 ± 0.753 | 0.6257 | 117.738 ± 0.448 | 0.7338 | 39.138 ± 0.257 | 2.208 |
| FeC set 5, 217 | 8146.035 ± 7.078 | 0.01061 | 1567.572 ± 2.203 | 0.05512 | 400.061 ± 0.474 | 0.216 |
| C 216 | 23975.820 ± 31.717 | 0.003604 | 4110.062 ± 6.377 | 0.02102 | 980.644 ± 1.625 | 0.08811 |
| YC 81 | 2465.409 ± 1.874 | 0.03504 | 570.202 ± 0.989 | 0.1515 | 161.108 ± 0.665 | 0.5363 |

* The [pair comparison](../tools/compare_lammps.py) uses a serial [LAMMPS OPT build](https://github.com/lammps/lammps/tree/9c5ab448c78a14fd534619622162ba418d6a1fb1/src/OPT) with `lj/cut/opt` and `morse/opt`. Rotate the input to restricted triclinic coordinates. Use the main NVE settings, the same step counts, list checks every step and the LAMMPS loop timer after warmup. LAMMPS formats thermodynamic text every 100 steps and at run boundaries, captured in a pipe. Rust consumes the sample in memory. K at 100 fs agreed within 1.1e−13 eV. Portable Rust took about 4% more time for LJ and 15% less time for Morse. AVX-512 gave about 2.37× and 3.53× the respective throughputs.
* The [NEP comparison](../tools/compare_nep.py) uses the direct double-precision [NEP_CPU evaluator](https://github.com/brucefan1983/NEP_CPU/tree/9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa) in a [standalone C++ Verlet loop](../tools/nep_reference.cpp). The evaluator rebuilds each call and produces per-atom U and W. Match this work by setting zero skin and requesting full output every step in Rust. Rust computes the totals directly. Time 150 steps after 50 warmup steps. K at 100 fs agreed within 4.4e−13 eV. The large ratios here also reflect the different neighbor algorithms and API requirements. These comparisons cover the specified CPU implementations only. They do not establish an upper performance bound or cover interpolation tables, alternative accelerator packages or GPUs.

## Repeatability and sustained throughput

The two CSV files summarize 1,820 segments totaling 25,227,580 timed steps. The primary comparison contains 1,246 segments in 178 groups, including the two baseline programs. Within each group, all seven repetitions gave identical printed final kinetic energy, rebuild count, active worker count and final list size.

The [work log](EXPERIMENTS.md#historical-record-through-16d1018) tracks several corrections to rounding near a periodic cutoff. After each correction we repeated the timing comparison. No performance tuning used the held-out results. All 126 release groups reproduced the work counts and printed kinetic energies of the previous revision (`git show b64f021:docs/benchmarks.csv`). Relative to that run the median absolute change in step time was 0.87%, with 119 of 126 within 5%. Step times ranged from 19.2% lower to 24.2% higher. All seven differences exceeding 5% involved AVX-512 NEP, five of them at 16 workers. System noise and changes to code layout can affect these separate runs.

A [second series](confirmation.csv) adds 574 timed segments in 82 groups. First we repeated the 13 NVE workloads on one and eight cores, with both release backends. All 52 groups matched the first series on printed kinetic energy and work. The median absolute change in step time was 0.29%, with 49 out of 52 within 5%. All three larger differences occurred on eight AVX-512 workers. Step time fell by 6.14% for LiH and 5.04% for ReC, and rose by 10.48% for FeCH.

### Longer held-out runs

Next we measured five times as many NVE steps on each held-out system, still after 50 warmup steps. Values are median ± MAD in µs/step with µs/day in parentheses.

| System and atoms | Steps | Portable 8 | Portable 16 | AVX-512 8 | AVX-512 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LJ cluster 923 | 50,000 | 20.742 ± 0.090 (4.165) | 28.021 ± 0.037 (3.083) | 8.221 ± 0.030 (10.51) | 11.594 ± 0.034 (7.452) |
| Morse cluster 923 | 40,000 | 31.539 ± 0.090 (2.739) | 36.370 ± 0.230 (2.376) | 12.429 ± 0.018 (6.951) | 13.948 ± 0.246 (6.194) |
| ReC 728 | 3,000 | 545.372 ± 1.678 (0.1584) | 374.308 ± 16.294 (0.2308) | 148.151 ± 0.179 (0.5832) | 155.836 ± 8.536 (0.5544) |
| FeCH 2418 | 800 | 1015.586 ± 0.672 (0.08507) | 826.299 ± 16.523 (0.1046) | 430.744 ± 1.179 (0.2006) | 335.037 ± 2.491 (0.2579) |
| LiH 216 | 6,000 | 447.468 ± 0.539 (0.1931) | 286.752 ± 1.959 (0.3013) | 83.846 ± 0.087 (1.03) | 88.898 ± 5.350 (0.9719) |
| Diamond 216 | 3,750 | 619.366 ± 0.793 (0.1395) | 379.911 ± 1.322 (0.2274) | 112.161 ± 0.283 (0.7703) | 83.521 ± 8.510 (1.034) |

For eight-core AVX-512, the relative MAD changed from 1.33% to 0.27% for FeCH and from 4.84% to 0.12% for ReC. At 16 cores the longer runs gave relative MADs of 5.5% for ReC and 10.2% for Diamond. The longer window also changes the physical work. For instance, the last Morse cluster list grew from 42,784 to 45,348 directed entries. Different durations and machine conditions can move the median by more than the within-block MAD. These results retain all trials.

### Sustained NVT runs

Finally we used SVR on eight cores. Each repetition starts from the same initial conditions, runs 50 warmup steps and then the stated number of steps. Time is µs/step, rate is µs/day, and builds count complete searches during the timed segment.

| System and atoms | Steps | Portable time | Rate | Builds | AVX-512 time | Rate | Builds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ 500 | 1,000,000 | 11.937 ± 0.054 | 7.238 | 10,996 | 5.213 ± 0.011 | 16.58 | 10,990 |
| C 216 | 50,000 | 524.378 ± 1.830 | 0.1648 | 489 | 98.072 ± 0.283 | 0.881 | 489 |
| FeCH 2418 | 20,000 | 1027.869 ± 1.382 | 0.08406 | 2,888 | 435.163 ± 0.867 | 0.1985 | 2,876 |

For each backend all seven timings reproduced the printed final kinetic energy, rebuild count and final list size of the [independently segmented replay](VALIDATION.md#long-segments-and-thermal-equilibration). Slight floating-point differences between backends can grow over a long trajectory. FeCH is a timing workload with weakly coupled groups. The global thermostat does not establish equal temperatures across species over the measured interval.

### Checking a possible regression

The largest increase between sessions was 24.2% on 16-core AVX-512 FeC set 5. We checked whether it persisted by running the same two binaries back to back in random order. The [paired comparison](../tools/compare_binaries.py) uses 21 pairs per setting, 336 more timed segments. The systems are from the development set. Each pair reproduced the printed kinetic energy and work counts.

Times are median ± MAD in µs/step with µs/day in parentheses. For the last column compute `100 × (after / before − 1)` on each pair of times, then take the median (percent) and MAD (percentage points). The median of paired changes can differ from the ratio of the two medians.

| System | Cores | Steps | Before (`b7fe2a1`) | After (`0c584ac`) | Paired time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| FeC set 5 | 8 | 1,200 | 53.759 ± 1.274 (1.607) | 54.378 ± 1.052 (1.589) | +0.39 ± 0.69 |
| FeC set 5 | 8 | 6,000 | 54.381 ± 0.841 (1.589) | 54.344 ± 1.173 (1.59) | +0.23 ± 0.50 |
| FeC set 5 | 16 | 1,200 | 49.684 ± 5.489 (1.739) | 48.578 ± 4.482 (1.779) | -10.47 ± 8.58 |
| FeC set 5 | 16 | 6,000 | 47.193 ± 1.716 (1.831) | 49.017 ± 1.422 (1.763) | -0.11 ± 5.08 |
| C | 8 | 800 | 96.029 ± 2.329 (0.8997) | 95.334 ± 2.181 (0.9063) | +0.49 ± 1.17 |
| C | 8 | 4,000 | 97.027 ± 1.588 (0.8905) | 97.039 ± 1.544 (0.8904) | +0.05 ± 0.63 |
| C | 16 | 800 | 79.424 ± 7.953 (1.088) | 86.542 ± 9.254 (0.9984) | -0.29 ± 18.47 |
| C | 16 | 4,000 | 82.250 ± 2.859 (1.05) | 83.184 ± 3.184 (1.039) | +0.63 ± 6.57 |

The 24.2% slowdown did not repeat. On 16 workers, the longer FeC and carbon runs had median paired changes of −0.11% and +0.63%. We also ran the [reproduction commands](#comparing-two-revisions) with freshly built binaries. All 336 runs reproduced the work counts and printed kinetic energies. The corresponding time changes were +2.60% and −2.81%, with MADs of 10.07 and 6.58 percentage points. These measurements give little evidence for a sustained change in either direction. We kept the correction for [cutoff accuracy](VALIDATION.md#forces-and-geometry).


## What changed

The [work log](EXPERIMENTS.md#historical-record-through-16d1018) records incremental measurements, alternatives and regressions. Intermediate measurements used the then-current code and often different measurement lengths. Speedups in the tables above come from fresh interleaved runs. The following experiments explain the choices.

* Early AVX-512 LJ 500 spent about 12 of 29 µs per step rebuilding lists on eight cores. Reuse periodic translations across centers, bin once, search contiguous runs with masked compaction and parallelize large searches. Each worker refreshes just the replicas it needs on long-lived lists. In isolation, this last change took LJ 500 from 5.81 to 4.53 µs/step on eight cores. Excessive packing hurt short-lived lists.
* Sampled instruction addresses and disassembly pointed to scattered coordinate reads. Replacing three gathers with aligned xyz records, register transposition and three-packet unrolling reduced one-core AVX-512 LJ 500 from 30.82 to 19.26 µs/step. This also eliminated a more complex optimization that searched for shared neighbors. Factoring the LJ force shortened dependencies on both backends. Approximate reciprocal refinement lost to division in the tested loops.
* Sum the radial basis once per species before multiplying by fitted weights. Pack neighbors in species groups and reuse angular storage. Compute moments in register tiles, then vectorize over channels. Contracting rotation generators in the reverse sweep saves three quarters of harmonic storage. Sharing a network tile across three adjacent centers helped more than two- or four-site versions. On portable CPU, exposing eight independent sums and four harmonic components let the optimizer use register parallelism.
* The order and shape of force work matter. Weight contiguous partitions by neighbor counts and dense layer dimensions. Exclusive center writes avoid private-array reduction for AVX-512 pairs. On short half-list ranges skip untouched prefixes. Limit pair worker participation by work and reduction cost. Extra fences for dispatch, several alternative accumulator layouts and different LTO modes were either slower or inconclusive.

Instruction sampling used a temporary, single-thread Linux profiling timer and symbolized instruction addresses alongside compiler output. Kernel performance counters were unavailable. Sampling can attribute a cost to an adjacent or inlined instruction. The deciding measurement was always a complete uninstrumented trajectory.

## Where time goes

The table gives instrumented wall time per step in µs. Take the median of three runs of the main workloads for each column. List includes the amortized search, allocation and layout preparation. Refresh updates positions between builds. Force includes team dispatch, the last worker's completion and any worker-local replica updates. Merge covers reductions or row copies. Other includes integration, displacement checks, sampling and timing overhead.

| Workload | Cores | List | Refresh | Force | Merge | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ 500 portable | 8 | 0.96 | 0.40 | 6.53 | 1.26 | 1.16 |
| LJ 500 AVX-512 | 8 | 0.52 | 0.34 | 2.91 | 0.18 | 0.61 |
| LJ 500 AVX-512 | 16 | 1.35 | 1.40 | 4.15 | 0.59 | 1.06 |
| Morse 500 AVX-512 | 8 | 0.54 | 0.34 | 5.70 | 0.18 | 0.66 |
| LJ 2000 AVX-512 | 8 | 1.87 | 1.53 | 9.90 | 0.67 | 1.99 |
| LJ 2000 AVX-512 | 16 | 3.43 | 5.47 | 8.56 | 1.63 | 2.53 |
| FeC set 5 AVX-512 | 8 | 3.11 | 0.15 | 48.52 | 0.91 | 0.40 |
| C AVX-512 | 8 | 0.44 | 0.16 | 88.12 | 0.92 | 0.44 |

These timers affect the code, especially the per-site NEP clocks. Their totals differ from the uninstrumented throughput measurements. The next table isolates single-core NEP work, in **worker µs/step**. In threaded profiles those counters are summed over workers. The dense layer column covers forward and reverse. The last column covers edge derivatives and force scatter.

| Workload | Descriptors | Invariants and gradients | Dense layer | Force derivatives |
| --- | ---: | ---: | ---: | ---: |
| FeC set 5 portable | 649.62 | 87.69 | 394.48 | 300.80 |
| FeC set 5 AVX-512 | 121.52 | 41.03 | 79.56 | 77.33 |
| C portable | 2045.85 | 87.26 | 411.06 | 790.24 |
| C AVX-512 | 303.24 | 41.54 | 85.90 | 162.04 |
| NiBN AVX-512 | 89.67 | 23.89 | 32.87 | 60.01 |
| YC AVX-512 | 55.88 | 7.07 | 19.39 | 29.94 |

Descriptor construction, the reverse pass over neighbors and the dense layer account for most NEP work. Reducing the traffic for angular moments or reusing weights across more sites could help, subject to register pressure and model shape. For pairs, serial position updates, search and force merging limit scaling across cache groups. For LJ 2000, moving from eight to 16 workers changed force time from 9.90 to 8.56 µs and refresh time from 1.53 to 5.47 µs. A topology-aware partition with coordinated integration and refresh is worth exploring for larger cells.

To repeat a profile, use the same arguments as in the main runs, including the number of steps from the CSV. For example, run

```sh
cargo build --offline --locked --release --features profile --bin rmd-bench
RMD_CPUS=0,1,2,3,4,5,6,7 target/release/rmd-bench lj:orthorhombic/Ar_500 avx512 8 15000 3 50 nve 0.6 100 1x1x1
RMD_CPUS=0 target/release/rmd-bench nep:FeC_set_5 avx512 1 1200 3 50 nve 0.6 100 1x1x1
```

Rebuild without `--features profile` before measuring throughput.

## Measurement

The `current` program in both CSV files uses the simulation code at `0c584ac`, Rust 1.100.1, LLVM 23.1.5, standard Cargo release optimization and line tables. The throughput runs use no global ISA flags or profiling. The host was an AMD Ryzen 9 9955HX under Linux 7.3.6 x86-64, with 16 physical cores, SMT enabled, two 32 MiB L3 groups, one NUMA node and a 1 MiB L2 per core. The performance governor and boost were enabled. Frequency and background load were not fixed.

Each trajectory gets the first p physical cores, one thread pinned per core on CPUs 0 through p−1, including the caller. The first eight share L3. Sixteen workers span both groups. No SMT siblings are in the worker set. The library leaves affinity to the application. Pair phases can use fewer workers than the budget. The [primary CSV](benchmarks.csv) includes the number of workers active in the last force call, the number of list rebuilds in the timed segment and the final list size. The list stores half as many pair entries in portable mode as in AVX-512.

* The [driver](../tools/benchmark.py) resets the system for every trial. It interleaves backends and revisions in a seeded random order within each repetition. Each primary, confirmation and external comparison group uses seven repetitions. The central value is the median and MAD is the unscaled median absolute deviation about it, in µs/step. The CSV records the full range and preserves the timer output digits for recalculating ratios and rates. These digits do not indicate measurement accuracy. No observations are removed. Ratios compare medians. Treat changes comparable to the measurement spread as inconclusive.
* Time in the [Rust executable](../tools/bench.rs) starts after input, packing, the initial force, thread creation and 50 warmup steps. Time the entire next segment with a monotonic wall clock. Include Verlet, any thermostat, neighbor maintenance and rebuilding, force evaluation, reductions, synchronization and a black-box consumer of samples. Exclude file I/O. Verify a finite final kinetic energy and one force call per timed step. For a 1 fs timestep the rate is **86.4 / (µs per step)** in µs/day. This extrapolates single-trajectory throughput, without assuming independent replicas or days of sustained boost.
* Defaults are NVE, 0.6 Å skin, energy every 100 absolute steps, initial Maxwell velocities from seed 4815 at 35 K for argon and 300 K for NEP. LJ uses ε = 0.01032 eV and σ = 3.405 Å. Morse uses D = 0.0108 eV, α = 1.55 Å⁻¹ and r₀ = 3.8 Å. Both use an 8.5 Å unshifted cutoff. The NVT controls use the starting temperature as target, τ = 100 fs and SVR seed 507. See the CSV for individual lengths, parameters and tiling.
* The portable baseline is `95ea05e`, the first complete portable trajectory implementation with a benchmark. AVX-512 uses `219d278`, the first complete vector path. Both are built offline from local history with the same argument handling, timing and thread placement from `c59341f`. The older portable build omits the unavailable vector enum arm. These historical checkpoints predate numerical fixes. Use them only for timing. Independently generated reference values check the [release numerics](VALIDATION.md).

## Reproduction

From the repository root with Git history, Python 3.12+ standard library and Linux `taskset`, adjust the CPU list to the host. For other platforms omit `--cpus`. On smaller hosts, pass a suitable list such as `--workers 1 4`. Set `--backend portable` if AVX-512 is unavailable. Omit `--baseline` to benchmark a source snapshot without Git history.

```sh
cargo build --offline --locked --release --bin rmd-bench
target/release/rmd-bench --help
RMD_CPUS=0,1,2,3 target/release/rmd-bench lj:orthorhombic/Ar_500 avx512 4 3000 5 100 nve 0.6 100 1x1x1
mkdir -p results
cpus=$(seq -s, 0 15)
python3 tools/benchmark.py main --baseline --repeats 7 --cpus "$cpus" >results/main.csv
python3 tools/benchmark.py scaling --workers 2 4 16 --repeats 7 --cpus "$cpus" >results/scale.csv
```

The remaining commands include six optional SHA-256 checked models. To stay entirely offline with the supplied models, skip the first command and omit the `extra` and `held-extra` suite names. The remaining suites can still run.

```sh
python3 tools/extra_models.py
python3 tools/benchmark.py held held-extra --baseline --repeats 7 --cpus "$cpus" >results/held.csv
python3 tools/benchmark.py held held-extra --workers 16 --repeats 7 --cpus "$cpus" >results/held16.csv
python3 tools/benchmark.py controls variants extra --workers 8 --repeats 7 --cpus "$cpus" >results/variety.csv
python3 tools/summarize.py --repeats 7 results/main.csv results/held.csv results/scale.csv results/variety.csv results/held16.csv >results/summary.csv
python3 tools/benchmark.py main held held-extra --repeats 7 --cpus "$cpus" >results/confirm.csv
python3 tools/benchmark.py held held-extra --workers 8 16 --step-multiplier 5 --repeats 7 --cpus "$cpus" >results/long.csv
python3 tools/benchmark.py sustained --workers 8 --repeats 7 --cpus "$cpus" >results/sustained.csv
python3 tools/summarize.py --repeats 7 results/confirm.csv results/long.csv results/sustained.csv >results/confirmation.csv
```

The [summary tool](../tools/summarize.py) also checks that repeated runs with the same inputs and program reproduce the printed final kinetic energy and work counters. Different kernel orders, trajectories, compiler versions and CPU implementations can change the last digits and eventually the trajectory.

### Comparing two revisions

The extra [regression check](#checking-a-possible-regression) used the same binaries as the two full sweeps. To reproduce it from Git, build both revisions and run from the repository root. The [tool](../tools/compare_binaries.py) expects equal work and equal printed final kinetic energy. Use the main driver for comparisons that can change trajectory order or traversal.

```sh
for rev in b7fe2a1 0c584ac
do
  src=$(mktemp -d)
  git archive "$rev" Cargo.toml Cargo.lock build.rs src tools/bench.rs | tar -xf - -C "$src"
  cargo build --manifest-path "$src/Cargo.toml" --offline --locked --release \
    --bin rmd-bench --target-dir "$PWD/target/paired/$rev"
  rm -r "$src"
done
python3 tools/compare_binaries.py target/paired/b7fe2a1/release/rmd-bench \
  target/paired/0c584ac/release/rmd-bench --backend avx512 --cpus "$cpus" \
  --case nep:FeC_set_5 1200 --case nep:C 800 --multipliers 1 5 --workers 8 16 \
  --repeats 21 >results/paired.csv
python3 tools/summarize.py --repeats 21 results/paired.csv >results/paired-summary.csv
```

### External comparisons

First prepare the separate [pinned checkouts](../tests/fixtures/README.md). These commands reproduce the single-core comparisons on Zen 5 using GCC 16.2.1, without fast-math. Adjust the architecture flag on other hosts. The scripts use CPU 0 by default and accept `--cpu` and `--portable-only`.

```sh
d=target/reference/lammps
cmake -S "$d/cmake" -B "$d/opt" -G Ninja -D CMAKE_BUILD_TYPE=Release \
  -D BUILD_MPI=OFF -D BUILD_OMP=OFF -D WITH_JPEG=OFF -D WITH_PNG=OFF \
  -D WITH_GZIP=OFF -D WITH_FFMPEG=OFF -D PKG_OPT=ON \
  -D CMAKE_CXX_FLAGS_RELEASE="-O3 -march=znver5 -DNDEBUG"
cmake --build "$d/opt" --parallel 16
python3 tools/compare_lammps.py --repeats 7

d=target/reference/NEP_CPU
c++ -std=c++17 -O3 -march=znver5 -DNDEBUG -I"$d/src" tools/nep_reference.cpp \
  "$d/src/nep.cpp" "$d/src/ewald_nep.cpp" "$d/src/neighbor_nep.cpp" \
  -o target/reference/nep_bench
python3 tools/compare_nep.py --repeats 7
```
