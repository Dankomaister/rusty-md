# CPU performance at `cdbec3b`

The 217-atom FeC trajectory ran at **2.2325 µs/day at 300 K** and **2.2107 µs/day at 1,300 K** on eight AVX-512 workers. The seven-repeat medians improved by 25.0% and 25.7% in wall time over the start. Across the eleven main NEP systems and five worker counts, time per step fell by 29.1% on Portable CPU and 27.5% on AVX-512.

[FeC and thermostat](#thermal-trajectories) · [Scaling](#scaling) · [Held-out results](#reserved-workloads) · [Regressions](#slower-settings-and-repeat-checks) · [Profiles](#where-the-time-goes) · [Reproduction](#reproduce-the-comparisons)

## Matched trajectories

We compared the actual starting commit **S** (`16d1018`), the first correction **C** (`d37b91a`) and the optimized implementation **O** (`cdbec3b`). C fixes the five reported distance and overlap cases and subcycles the four-link chain. O includes further numerical fixes, a more accurate chain integrator and the throughput work. The [previous study](STUDY.md) gives the intervening results through `9a56ddd`. See [the experiment log](EXPERIMENTS.md) for individual changes and rejected alternatives.

* One AMD Ryzen 9 9955HX with 16 Zen 5 cores running Linux 7.3.6, performance governor and boost enabled. Each worker uses a different physical core. The first eight share a 32 MiB L3 cache. The other eight share a second L3. Use a prefix of CPUs 0–15, including the caller in the budget. The engine can reduce active participation.
* Rust 1.100.1, LLVM 23.1.5, locked offline release builds. The [same driver](../tools/bench.rs) links to each library. No extra CPU flags, profiling or counters. Pin each worker before warmup. Both backends are in each executable.
* Time one call to `run` after setup and warmup. Include synchronization, integration, sampling, reductions and naturally triggered rebuilds. Exclude I/O. Use a 1 fs timestep throughout. Unless specified, warm up for 50 steps, set the skin to 0.6 Å, sample energy every 100 steps and initialize velocities with seed 4815. The SVR seed is 507.
* Restart each trial. Shuffle settings within suite groups on each round and shuffle the three builds within a setting. Check repeatability of active worker count, rebuilds, final list size and printed kinetic energy within each build. Count all trials. Report median wall µs/step ± median absolute deviation (MAD). Simulated µs/day equal 86.4 divided by wall µs/step. Percentages compare medians, taking the geometric mean of time ratios across settings. A negative change saves time. A small lead can lie within run-to-run variation.

The [complete medians](trajectories.csv) cover 1,980 settings × 3 builds × 7 trials, totaling **41,580 trajectories and 110,027,778 timed steps**. Each setting specifies the input, physics, sampling, backend and worker count. The CSV includes extrema, rebuild percentage and the median and MAD of paired changes versus S. The table counts a win when O has a lower median than **both** S and C.

| Settings | Count | Wins | Portable O/S | Portable O/C | AVX-512 O/S | AVX-512 O/C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main matrix | 930 | 929 | −33.08% | −34.07% | −38.06% | −39.81% |
| Dimer and cluster occupancies | 384 | 384 | −26.97% | −34.41% | −56.52% | −56.51% |
| Motifs, mixtures, translations and layers | 612 | 610 | −26.44% | −25.49% | −41.08% | −46.53% |
| Periodic sheets | 18 | 18 | −31.05% | −31.36% | −28.53% | −28.32% |
| Six new geometries | 36 | 36 | −33.65% | −34.08% | −38.30% | −41.92% |
| **All** | **1,980** | **1,977** | **−29.91%** | **−31.57%** | **−42.98%** | **−45.46%** |

The mix contains many sparse and force-free cases. For the main dense pair and NEP scaling sets, the changes are smaller. C alone added 0.34% and 1.28% on pairs, and 0.69% and 1.83% on NEP, in Portable and AVX-512 order. O versus S saved 15.06% and 10.34% on pairs and 29.12% and 27.47% on NEP. O versus C saved 15.34% and 11.48% on pairs and 29.61% and 28.77% on NEP.

### Sensitivity to work and numerical accuracy

Across all settings O saved 36.78% against S and 38.91% against C. The three builds rebuilt 800,764, 800,812 and 800,807 times per 5,239,418 measured steps. At the 1,914 settings with identical rebuilds and final entry counts, savings were 36.92% and 39.09%. Requiring equal printed final kinetic energy and active force workers as well left 982 settings, with savings of 38.09% and 40.68%. These checks limit the influence of diverging trajectories and changes in scheduling.

Both historical builds exceeded numerical tolerances at the same [146 settings](VALIDATION.md#historical-translation-errors), including [four dimer tests](VALIDATION.md#dimer-virial-at-initialization). Keep them in the tables. As a sensitivity check, at the other 1,834 settings O won 1,831 times and saved 36.75% and 38.71%. Across the 468 reserved settings in that subset it won all 468, saving 32.99% and 34.50%. The [independent replay](VALIDATION.md#current-replay-at-cdbec3b) passed all 5,349,654 states on O, checking instantaneous forces, energy and virial. Two [finite flake cases](VALIDATION.md#finite-flakes-and-periodic-sheets) stress the implementation at a physically under-resolved timestep. The periodic sheets provide better-resolved comparisons.

## Thermal trajectories

### FeC set 5

Use the supplied `FeC_set_5` with 217 atoms and eight workers. Start from Maxwell velocities at the NHC target, seed 4815. Use τ = 100 fs, dt = 1 fs, 0.6 Å skin and energy every 100 steps. Discard 1,000 warmup steps and time 4,000. Each timing cell gives **µs/step ± MAD (µs/day)**. Rebuilds are per 4,000 steps in S, C, O order.

| Backend | K | S | C | O | Rebuilds | O/S | O/C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | 51.630 ± 1.227 (1.6734) | 52.205 ± 1.176 (1.6550) | 38.701 ± 0.822 (2.2325) | 149 / 149 / 149 | −25.04% | −25.87% |
| AVX-512 | 1,300 | 52.613 ± 1.246 (1.6422) | 53.939 ± 1.128 (1.6018) | 39.082 ± 0.676 (2.2107) | 398 / 399 / 403 | −25.72% | −27.54% |
| Portable | 300 | 227.389 ± 4.438 (0.3800) | 227.724 ± 3.903 (0.3794) | 160.241 ± 2.612 (0.5392) | 149 / 149 / 149 | −29.53% | −29.63% |
| Portable | 1,300 | 238.525 ± 3.766 (0.3622) | 236.417 ± 4.849 (0.3655) | 160.784 ± 3.503 (0.5374) | 400 / 401 / 399 | −32.59% | −31.99% |

A separate [49-repeat check](steady.csv) explains how sustained performance differs. On AVX-512 at 300 K the optimized median rose from 37.52 µs/step in the first 16 trials to 39.74 in the last 16. Clock and temperature variation limit comparisons between sessions. In the same round O beat S and C on all 28 original and 196 additional FeC trials. Rebuild counts stayed the same within each revision.

| Backend | K | S, µs/step | C, µs/step | O, µs/step | O, µs/day | O/S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | 52.505 ± 0.390 | 52.821 ± 0.471 | 39.398 ± 0.375 | 2.1930 | −24.96% |
| AVX-512 | 1,300 | 53.906 ± 0.466 | 54.962 ± 0.617 | 39.759 ± 0.318 | 2.1731 | −26.24% |
| Portable | 300 | 230.943 ± 1.531 | 231.316 ± 1.381 | 162.981 ± 1.424 | 0.5301 | −29.43% |
| Portable | 1,300 | 240.030 ± 1.768 | 238.807 ± 1.896 | 162.731 ± 1.664 | 0.5309 | −32.20% |

### Four-link NHC cost

The [3,000-atom test](VALIDATION.md#four-link-thermostat-transient) starts at 75 K with equal velocities and zero chain state. Time all 100 steps from the initial state, without warmup. There are no interactions or rebuilds. For τ = 10 fs at 300 K, O uses four [symmetric cycles](ARCHITECTURE.md#ensembles) per half-step and reaches 212.553779704 K, within 0.000001 K of RK4. Peak extended-energy error falls from 1,258.71 to 0.000185 kBT or less. At τ = 100 fs just one cycle is needed. Each MD step still evaluates forces once.

Values below use 49 repeats of O and give µs/step. The last column takes the within-round difference between strong and ordinary coupling, then reports its median ± MAD. The difference between NVE and NHC also includes kinetic energy evaluation and velocity scaling. An empty force list allows the engine to use just the caller for force work.

| Backend | Budget | NVE | τ = 100 fs | τ = 10 fs | Strong − ordinary |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 1 | 1.486 ± 0.140 | 2.610 ± 0.369 | 3.337 ± 0.272 | 0.678 ± 0.233 |
| AVX-512 | 8 | 1.612 ± 0.060 | 3.006 ± 0.070 | 3.606 ± 0.075 | 0.620 ± 0.136 |
| Portable | 1 | 2.866 ± 0.046 | 6.953 ± 0.141 | 7.572 ± 0.132 | 0.656 ± 0.291 |
| Portable | 8 | 2.796 ± 0.038 | 6.864 ± 0.042 | 7.503 ± 0.065 | 0.600 ± 0.069 |

For comparison the first correction added 2.719 ± 0.170 µs on AVX-512 and 2.631 ± 0.329 µs on Portable at eight workers when tightening τ. In the seven-repeat matrix, switching from NVE to ordinary NHC on a 48-atom gas added 0.157 and 0.205 µs at eight workers. On LJ Ar 500 the times rose from 3.783 to 4.120 µs and 8.289 to 8.964 µs, respectively. Those trajectories also changed from 221 to 328 rebuilds over 30,000 steps.

## Scaling

Speedups below compare each worker budget with one worker in the same optimized build. Each row gives the geometric mean across the three main pair systems or eleven main NEP systems.

| Family | Backend | 2 | 4 | 8 | 16 |
| --- | --- | ---: | ---: | ---: | ---: |
| NEP | AVX-512 | 1.99× | 3.70× | 6.70× | 7.17× |
| NEP | Portable | 1.97× | 3.77× | 7.06× | 10.18× |
| Pair | AVX-512 | 1.82× | 3.14× | 5.05× | 3.86× |
| Pair | Portable | 1.86× | 3.27× | 5.35× | 3.93× |

Moving from eight to sixteen workers crosses the L3 boundary. All six pair comparisons slowed down. Among eleven NEP cases all improved on Portable and seven improved on AVX-512. Try one cache group first for shorter steps. Recheck both budgets when the force work is large.

Selected AVX-512 trajectories on eight workers follow. The final column gives the number of natural rebuilds per timed trajectory, identical at all three revisions on these rows. Times are µs/step ± MAD.

| Input | Atoms | S | C | O | O, µs/day | Rebuilds / steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ Ar | 500 | 4.505 ± 0.070 | 4.450 ± 0.028 | 3.783 ± 0.032 | 22.836 | 221 / 30,000 |
| LJ Ar, tilted | 2,000 | 16.076 ± 0.176 | 16.303 ± 0.093 | 13.443 ± 0.108 | 6.427 | 82 / 10,000 |
| Morse Ar, tilted | 500 | 7.516 ± 0.049 | 7.430 ± 0.068 | 6.838 ± 0.089 | 12.635 | 119 / 16,000 |
| FeC set 5, NVE | 217 | 48.794 ± 1.378 | 50.942 ± 1.561 | 35.630 ± 0.586 | 2.425 | 154 / 1,800 |
| NiBN | 175 | 31.246 ± 0.820 | 31.374 ± 0.518 | 23.089 ± 0.264 | 3.742 | 132 / 2,500 |
| C, 2 × 2 × 1 | 864 | 343.392 ± 3.460 | 343.100 ± 4.048 | 252.665 ± 2.864 | 0.342 | 0 / 500 |
| FeCH | 2,418 | 411.860 ± 9.258 | 419.333 ± 10.863 | 179.368 ± 13.325 | 0.482 | 56 / 400 |
| GaAs | 216 | 36.934 ± 0.425 | 37.097 ± 0.358 | 27.999 ± 0.416 | 3.086 | 19 / 1,800 |
| ZrO₂ slab | 480 | 92.448 ± 1.407 | 92.957 ± 0.469 | 65.137 ± 1.011 | 1.326 | 36 / 280 |
| PdCuNiP alloy | 720 | 163.744 ± 1.487 | 163.862 ± 0.639 | 112.965 ± 0.567 | 0.765 | 19 / 210 |

## Reserved workloads

The [earlier reservations](STUDY.md#held-out-evaluation) were evaluated in stages. Their results informed later work. Retesting all 474 settings gave improvements over both controls in every case. The last 96 of those settings, including eight separately reserved model files and four additional position offsets, saved 29.86% on Portable and 41.95% on AVX-512 against S.

For the latest geometry changes we [reserved six new inputs](../tools/fragments.py) using known models. They were generated after freezing `48ec5a1`. We fixed a further failure on a separate layered regression and froze `cdbec3b` before the first timing of these six. Test both backends at one, four and eight workers. All 36 medians beat both S and C. The smallest win against S was 1.27% on the one-worker AVX-512 Morse case. The following are the eight-worker AVX-512 results.

| Geometry | Atoms | S, µs/step | C, µs/step | O, µs/step | O, µs/day | Rebuilds / steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LJ edge, zero skin | 147 | 19.736 ± 0.168 | 24.483 ± 0.542 | 4.577 ± 0.033 | 18.878 | 1,750 / 1,750 |
| Morse in adjacent cell | 561 | 7.114 ± 0.051 | 7.807 ± 0.094 | 5.620 ± 0.019 | 15.375 | 35 / 3,000 |
| FeC in adjacent cell | 217 | 46.747 ± 0.544 | 47.244 ± 0.935 | 33.842 ± 0.136 | 2.553 | 52 / 1,000 |
| FeC on edge | 217 | 50.059 ± 0.452 | 51.140 ± 0.256 | 35.465 ± 0.441 | 2.436 | 105 / 1,000 |
| Translated ReC | 728 | 152.880 ± 14.658 | 189.408 ± 9.776 | 85.146 ± 0.184 | 1.015 | 46 / 500 |
| Split LJ layers | 334 | 1.442 ± 0.036 | 1.434 ± 0.015 | 0.932 ± 0.015 | 92.699 | 12 / 2,500 |

Pooling all 510 reserved settings, O reduced time by 29.11% on Portable and 37.16% on AVX-512 versus S. Against C the reductions were 30.00% and 39.69%. The 298 NEP settings alone saved 29.45% and 37.03% versus S. [Repeated measurements](#slower-settings-and-repeat-checks) show that the small wins are uncertain.

## Slower settings and repeat checks

All three initial losses were on AVX-512. We took [21 new repeats](trajectory-recheck.csv) at all 88 settings where O was slower than or within 10% of either baseline and included [82 prior close comparisons](margins.csv). The union was 110 settings, giving 6,930 additional trajectories and 49,695,282 timed steps. The table shows every loss in either pass. Each pair of percentages gives O versus S and C respectively.

| Input | Workers | O, 7 runs | Change | O, 21 runs | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Morse Ar 500, energy each step | 1 | 40.875 ± 0.536 | +0.21%, −2.39% | 40.110 ± 0.101 | −1.59%, −1.48% |
| `pilot_C_8`, 480 atoms | 8 | 58.729 ± 15.767 | +3.63%, +4.90% | 42.906 ± 0.089 | −23.90%, −23.15% |
| `cloud_C_18`, 648 atoms | 8 | 103.493 ± 22.746 | +1.11%, −0.36% | 77.980 ± 1.030 | −23.90%, −25.03% |
| Tilted LJ Ar 55, translated | 8 | 0.729 ± 0.009 | −6.26%, −0.91% | 0.729 ± 0.043 | −7.55%, +0.92% |

The three initial deficits reversed in the repeat study. The small translated cluster, a held-out input, changed sign against C. Its 0.007 µs difference is small relative to the 0.043 µs MAD. Retain the original results and the repeats separately.

### Second CPU placement

Repeat the entire matrix with CPUs 8–15 first, followed by 0–7. The two placements share the same 16 physical cores. We reused the three saved executables, verified worker affinity in 60 timed windows and shuffled the trial order again. Across 41,580 new trajectories all three revisions reproduced their original active counts, final list sizes, rebuild counts and printed kinetic energies.

O beat both baselines in **1,979 of 1,980 settings**, including all 510 reservations. Across the reservations it saved 28.99% on Portable and 37.71% on AVX-512 versus S. Across all settings and both backends the savings were 36.99% versus S and 38.94% versus C. For the FeC diagnostic the rebuild counts remained as in the first placement.

| Backend | K | S, µs/step | C, µs/step | O, µs/step | O, µs/day |
| --- | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | 53.304 ± 0.937 | 53.876 ± 0.831 | 40.351 ± 0.679 | 2.1412 |
| AVX-512 | 1,300 | 54.788 ± 0.718 | 55.821 ± 0.527 | 40.574 ± 0.499 | 2.1294 |
| Portable | 300 | 237.300 ± 1.674 | 236.949 ± 1.838 | 166.520 ± 0.999 | 0.5189 |
| Portable | 1,300 | 247.164 ± 1.762 | 246.842 ± 1.675 | 167.211 ± 0.801 | 0.5167 |

The only loss was the one-worker Morse test sampling every step. S took 43.707 ± 0.312 µs and O took 43.774 ± 0.280 µs (+0.15%). In 21 new repeats at the 85 settings within 10% or slower, all 85 optimized medians were lower than both controls. The same Morse test took 43.437 ± 0.111 µs in S and 43.403 ± 0.047 µs in O (−0.08%). Treat this as a tie. The translated LJ cluster took 0.789 ± 0.031 µs versus 0.792 ± 0.016 µs in C (−0.42%). The two noisy carbon cases improved by 24.70% and 25.62% over S in seven trials.

### Cost of the last geometry fixes

We also interleaved O with the preceding optimized engine `9a56ddd`. Eleven trials per setting on the six new geometries gave 25 wins and 11 losses, saving 7.65% on Portable and 9.99% on AVX-512 overall. With zero skin, eight-worker LJ at a face dropped from 12.320 to 5.983 µs/step on Portable and 9.635 to 4.766 µs/step on AVX-512. The largest slowdown was 5.72% for the split layers with one Portable worker.

On 100 existing pair, NEP, renewal and dilute settings at one and eight workers, seven trials showed a cost of 2.06% on Portable and 0.55% on AVX-512 versus `9a56ddd`. The worst slowdowns were 9.10% on sparse one-worker Portable Morse, 8.29% on eight-worker AVX-512 FeC and 7.60% on eight-worker AVX-512 LJ. The latter two rebuild every step. The 28 main NEP and 12 main pair comparisons changed by +0.08% and +0.29% across backends. Retain the connectivity check because an earlier density shortcut [failed the mixed-layer virial test](VALIDATION.md#whole-groups-with-a-common-shift).

## Where the time goes

Instrumentation uses separate binaries. Run the same 1,000 + 4,000 steps seven times, advancing the continuing trajectory a step at a time. Split on actual changes in the build count. Timed workload counters and printed final kinetic energy matched the corresponding uninstrumented runs. Within each repeat average the indicated steps, then take the median across repeats for each column. The phases need not add up exactly.

### Wall time and load balance

The `profile-workers` trace times a whole force assignment on each worker. The first four timing columns below are wall µs/step. The last two give elapsed µs on workers, excluding dispatch and join. “Slowest” takes the maximum **on each step** before averaging. A worker time is already contained in the force interval.

| Backend | K | Step | Wall | Build | Force | Reduce | Worker mean | Slowest |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | Reuse | 37.276 | 0 | 35.768 | 0.440 | 34.224 | 35.342 |
| AVX-512 | 300 | Rebuild | 49.988 | 12.718 | 35.851 | 0.438 | 34.160 | 35.400 |
| AVX-512 | 1,300 | Reuse | 36.674 | 0 | 35.166 | 0.435 | 33.712 | 34.885 |
| AVX-512 | 1,300 | Rebuild | 49.853 | 13.029 | 35.121 | 0.434 | 33.648 | 34.822 |
| Portable | 300 | Reuse | 155.984 | 0 | 154.188 | 0.411 | 148.995 | 153.986 |
| Portable | 300 | Rebuild | 175.489 | 14.053 | 159.779 | 0.412 | 154.526 | 159.551 |
| Portable | 1,300 | Reuse | 156.242 | 0 | 154.436 | 0.411 | 149.975 | 154.108 |
| Portable | 1,300 | Rebuild | 178.281 | 14.252 | 162.326 | 0.414 | 157.519 | 161.977 |

NEP force work including dispatch took 96.0% and 95.9% of AVX-512 reuse time at 300 and 1,300 K. At 1,300 K the slowest worker exceeded the mean by 1.173 µs. Start lag and join delay were 0.358 and 0.108 µs. Occasional interruptions matter. The 99th percentile of the worker gap was 2.450 µs and the maximum was 164.043 µs.

To separate physical CPU effects, predict the slowest assignment on each step from the fixed-placement repeats. Test that prediction in eight new cyclic rotations. On hot AVX-512 reuse steps the mean excess of that assignment over its simultaneous team mean was 1.221 µs, versus 1.301 µs for the actual slowest. Tracking the original CPU instead gave −0.009 µs. At 300 K the corresponding values were 0.976, 1.042 and 0.034 µs. On hot Portable reuse steps they were 4.035, 4.499 and −0.016 µs. Most of the gap followed the assigned work. Finer division must save enough time to pay for extra coordination and private state.

### Natural rebuilds

The following numbers are wall µs per rebuild in the same trace. Binning includes the decision to use Cartesian bins. Packing includes the spatial ordering, and layout is the separate preparation for force evaluation.

| Backend | K | Bin | Pack | Search | Assemble | Balance | Layout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 300 | 1.716 | 0.535 | 3.342 | 0.583 | 0.303 | 5.955 |
| AVX-512 | 1,300 | 1.696 | 0.540 | 3.277 | 0.607 | 0.309 | 6.178 |
| Portable | 300 | 1.571 | 0.498 | 10.371 | 0.559 | 0.318 | 0.441 |
| Portable | 1,300 | 1.595 | 0.518 | 10.636 | 0.547 | 0.313 | 0.380 |

At 1,300 K the AVX-512 layout cost averaged 0.62 µs per timed step after accounting for the 403 builds. The earlier EPYC observation of 24 µs per rebuild used a different machine. The local comparison uses the detailed `profile` build at both revisions. There, hot search fell from 28.384 to 3.310 µs per build and layout from 14.100 to 5.898 µs. On reuse, the ordered force reduction took 0.429 µs versus 0.954 µs on the instrumented correction. Even eliminating the current reduction entirely would save only about 1% on this system.

### Descriptors and memory traffic

The detailed timers include many more clock reads. Compare **worker** µs on reuse in this build only. The corrected trace uses `6911521`, which added instrumentation to the correction. Forward includes geometry, basis evaluation, harmonics and moments. Reverse includes force differentiation and scatter. The invariant and network timings each include evaluation and differentiation.

| AVX-512 at 1,300 K | Forward | Of which moments | Invariants | Network | Reverse | Entire assignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corrected | 18.772 | 3.738 | 5.566 | 10.947 | 10.222 | 49.047 |
| Optimized | 14.802 | 3.829 | 3.781 | 9.627 | 9.634 | 41.406 |

Forward work supplied the largest saving. Of 2,354 radial packets per step, about 295 could be skipped. Live lane fractions were 88.9% radial and 73.7% angular. The remaining reverse and network work is substantial. On hot Portable reuse the optimized forward, invariants, network and reverse times were 61.864, 13.456, 43.044 and 35.678 µs per worker.

Separate [Zen 5 counter runs](STUDY.md#instruction-and-data-traffic) at 1,300 K, summed over the eight workers, gave 1.881 → 1.301 million cycles, 1.617 → 1.537 million loads, 0.447 → 0.312 million stores and 10.45 → 7.57 MiB of estimated demand fills per step. The share of counted floating-point operations in 512-bit instructions rose from 84.9% to 89.2%. L2 supplied over 98% of demand fills. The events cover whole steps. They cannot isolate the byte count for individual descriptors. See the [earlier experiments](STUDY.md#where-the-time-goes) for the packet, tile, scheduling and reduction alternatives and their costs.

## Reproduce the comparisons

Use the [eight-worker quick check](STUDY.md#quick-check-on-eight-workers) with supplied files for just the diagnostic. For the full study, start with [input preparation](STUDY.md#preparing-the-benchmark-inputs) and run the following Bash commands in the repository root. Additional data downloads are for the standalone studies. Cargo stays offline.

```bash
set -eu
mkdir -p results/matched
unset RUSTFLAGS RMD_COUNTER_GATE RMD_TRACE RMD_CPUS CARGO_TARGET_DIR
python3 tools/motifs.py
python3 tools/shape_cases.py --layers
python3 tools/fragments.py
out=results/matched
all=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
eight=0,1,2,3,4,5,6,7
python3 tools/study.py --matrix --rev 16d1018 --rev d37b91a --rev cdbec3b \
    --cpus "$all" >"$out/main.csv"
bins=()
for rev in 16d1018 d37b91a cdbec3b; do
    id=$(git rev-parse "$rev")
    bins+=(--binary "$id" "target/study/$id/release/rmd-bench")
done
python3 tools/study.py density clusters --workers 1 8 --cpus "$eight" \
    "${bins[@]}" --seed 13415 >"$out/occupancy.csv"
python3 tools/study.py sheets fragments --workers 1 4 8 --cpus "$eight" \
    "${bins[@]}" --seed 71601 >"$out/extra.csv"
python3 tools/study.py motifs mixtures shifts layers --workers 1 8 --cpus "$eight" \
    "${bins[@]}" --seed 66901 >"$out/other.csv"
python3 tools/summarize.py --repeats 7 --relative-to 16d1018 \
    "$out"/{main,occupancy,other,extra}.csv >"$out/summary.csv"
python3 tools/study_overview.py --complete --work "$out/summary.csv" 16d1018 d37b91a cdbec3b
python3 tools/study.py --confirm "$out/summary.csv" --confirm-within 10 \
    --include-settings docs/margins.csv --cpus "$all" "${bins[@]}" \
    --repeats 21 --seed 31681 >"$out/again.csv"
python3 tools/summarize.py --repeats 21 --relative-to 16d1018 \
    "$out/again.csv" >"$out/recheck.csv"
```

The confirmation selects on local measurements. To test the same settings selected here, use `docs/trajectories.csv` in the `--confirm` argument. For the 49-repeat timings retain the CSV order when selecting the diagnostic and gas cases. In the same shell run

```bash
python3 - <<'PY'
import csv
with open('docs/trajectories.csv') as src, open('results/matched/selection.csv', 'w') as dst:
    rows = csv.DictReader(src)
    writer = csv.DictWriter(dst, rows.fieldnames)
    writer.writeheader()
    for r in rows:
        fec = r['case'] == 'nep:FeC_set_5' and r['warmup'] == '1000' and r['steps'] == '4000'
        if fec or r['case'] == 'gas:3000':
            writer.writerow(r)
PY
python3 tools/study.py --confirm "$out/selection.csv" --confirm-within 100 \
    --cpus "$eight" "${bins[@]}" --repeats 49 --seed 920741 >"$out/steady-raw.csv"
python3 tools/summarize.py --repeats 49 --relative-to 16d1018 \
    "$out/steady-raw.csv" >"$out/steady.csv"
```

For the second placement start a new output directory. Set `all=8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7` and `eight=8,9,10,11,12,13,14,15`. Reuse the same binaries. Run the matrix with `--seed 33928`, occupancy with 33929, motifs through layers with 33932 and finally sheets and fragments with 33933. Summarize in the same order. For confirmation use 33930, omit `--include-settings docs/margins.csv` and select against the new placement's summary.

For direct comparisons with the preceding optimized implementation use

```bash
eight=0,1,2,3,4,5,6,7
python3 tools/study.py fragments --workers 1 4 8 --rev 9a56ddd --rev cdbec3b \
    --cpus "$eight" --repeats 11 --seed 71602 >"$out/fragments-direct.csv"
python3 tools/study.py pairs nep renewal dilute --workers 1 8 --rev 9a56ddd --rev cdbec3b \
    --cpus "$eight" --repeats 7 --seed 71603 >"$out/training-direct.csv"
```

Use [natural build and reuse tracing](STUDY.md#profiling-natural-list-builds-and-reuse) on the current checkout for phase timings.

### Reproduce the numerical checks

Follow the [reference setup](VALIDATION.md#replay-benchmark-configurations), including LAMMPS and NEP_CPU. Build [the frame checker](VALIDATION.md#forces-on-the-thermal-diagnostic-trajectories) and the [supplementary NEP references](VALIDATION.md#short-rows-large-layers-and-close-contacts). The commands below use the original order of atoms and the same output requests as the performance study. Use the same compiler and flags for comparisons that require identical work counts and printed kinetic energies.

```bash
set -eu
export RMD_FRAME_SWEEP=1 OMP_NUM_THREADS=1
verify=(python3 tools/check_holdouts.py --jobs 4 --compare docs/trajectories.csv cdbec3b)
"${verify[@]}" --matrix
for workers in 1 8; do
    for suite in density clusters shifts layers; do
        "${verify[@]}" --workers "$workers" --suite "$suite"
    done
    for suite in motifs mixtures; do
        "${verify[@]}" --workers "$workers" --suite "$suite" \
            --reference target/reference/precision/in_cell/reference
    done
done
for workers in 1 4 8; do
    for suite in sheets fragments; do
        "${verify[@]}" --workers "$workers" --suite "$suite"
    done
done
```

For the independent initial-state pass replace `--compare docs/trajectories.csv cdbec3b` with `--initial integer`. This uses a second image search and [90-digit pair sums](VALIDATION.md#cross-check-without-known-translations).
