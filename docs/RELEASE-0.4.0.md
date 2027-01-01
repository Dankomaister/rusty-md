# rusty-md 0.4.0

This release implements [design v0.10](../DESIGN.md). CUDA packs NEP
projections, shares work within atomic environments, replays up to eight
eligible steps per graph and resumes interrupted steps after list growth.
CPU changes address correctness. Both CPU backends retain FP64 arithmetic.

## Correctness fixes

* Guaranteed recurring deletions of the same captured atom fail before
  output, including equivalent typed expressions and index-guarded runs.
* Repeating the active constant NHC prescription on CUDA preserves the
  chain and its subcycle count. Changes to a program still take effect.
* Thermodynamic output validates the entire row before opening a file.
  AVX-512 retries an overflowing directed pair sum with per-edge shares.
* Failed RDF samples preserve all bins, count and time. Force magnitudes
  handle overflow and underflow in squared components, including SIMD tails.
* CUDA NEP storage keeps spare rows across growth and validates all per-atom
  capacities before reusing edit buffers. The mixed model check protects
  hidden bias differences that FP32 could erase. Energy-only reductions
  initialize the entire shared record before a combined load.

## Precision and limits

FP64 is the default. `RMD_CUDA_PRECISION=mixed` requests mixed NEP across
the process. Pair forces and ineligible NEP models stay in FP64 on the
GPU. Selective FP64 corrections cannot detect every ill-conditioned fit.
Check energy, every force component and the full virial at identical
coordinates before using mixed arithmetic in a new regime. See the
[numerical limits](CUDA_V010.md#numerical-acceptance-criteria).

The test system ran Linux x86-64 on a Ryzen 9 9955HX with one GeForce
RTX 4070 Laptop GPU, driver 620.85.02 and CUDA 13.5. Release builds used
Rust 1.100.1 for CPU and Rust 1.99.1 for CUDA. Both CUDA compilation and
native assembly disabled implicit FMA contraction.

Follow the [toolchain setup](CUDA.md#toolchain) first. On SM 8.9, choose
a fresh package directory and run the bundled synthetic example with
the same settings as the comparison. The NEP timings use separate fits.

```bash
export CUDA_TOOLKIT_PATH=/opt/cuda CUDA_OXIDE_DEVICE_ARCH=sm_89
export PATH="$CUDA_TOOLKIT_PATH/bin:$PATH" CUDA_CACHE_MAXSIZE=4294967296
python3 -B tools/cuda_package.py target/native89 --arch sm_89
(cd target/native89 && sha256sum --check sha256sums)
RMD_CUDA_PRECISION=mixed target/native89/examples/nep --backend cuda --device 0
RMD_CUDA_PRECISION=fp64 target/native89/examples/nep --backend cuda --device 0
```

See the [quick start](../README.md#quick-start) for CPU and PTX builds
and the [comparison guide](CUDA.md#interleaved-trajectory-measurements)
to time the public fixtures.

## Verification

* CPU passed 395 tests, including a run with Rust 1.89.0. Both profiling
  configurations passed 396 tests. All 67 Python tests passed.
* GPU 0 ran 434 distinct Rust tests with each PTX target, default `sm_80`
  and `sm_89`. With JIT disabled, 359 native integration test invocations
  passed. The [launch audit](COVERAGE.md#operation-inventory) recorded
  29,117 launches across 102 of 103 production kernels per build.
  The peer join, physical multi-GPU operation and other GPU architectures
  remain unverified.
* Compute Sanitizer found no errors or hazards in 31 memcheck, 31 initcheck,
  24 synccheck and 24 racecheck runs. Padded memcheck covered two further
  insertions after packed storage grew at unchanged stride in both modes.
* Both precision settings selected `nep_neural` for the two-carbon cancellation test.
  Energy, force component and virial component errors against independent
  FP64 were below 4.45e−16 eV, 5.43e−20 eV/Å and 1.09e−19 eV respectively.
* Each precision setting passed 19,120 comparisons on 2,014 matched cases
  plus 580 additional model shapes. With mixed requested, 2,009 of those
  2,014 cases ran mixed and five stayed in GPU FP64. Across 720 independent
  100 fs checks the largest kinetic energy error was below 9.09e−12 eV.
  Replaying the 13 fixed-population workloads across eight configurations
  passed all 2,184 matched comparisons at 728 saved states.
* Over 500 fs of NVE, the worst mixed NEP peak error fell from 0.6665 to
  0.04184 meV/atom as the timestep fell from 1 to 0.25 fs. Pair checks
  accounted for cutoff jumps. Pooled NHC and SVR mean temperatures on
  both CUDA paths stayed within 0.2% of target.

## Single-GPU measurements

**CUDA beat AVX-512 on 4 of 15 sustained trajectories and 0 of 8 complete
scripts. No case reached 2×.** FeCH NHC came closest at 1.83×. Compared
with the 0.3.0 CUDA control after correctness fixes, the new native build
with mixed precision requested improved sustained throughput by 1.69–6.93×
and complete script throughput by 1.10–4.61×.

The tables show medians of three interleaved release runs after one
warmup per configuration. Speedup is frozen 0.3.0 AVX-512 time divided
by native 0.4.0 CUDA time with mixed NEP requested, for equal simulated
durations. CUDA FP64 is the default. Pairs use FP64 for both settings.
The 2× time is half the CPU median. Each CPU workload retained its fastest
verified thread count and placement. Comparisons use unrounded times.
N is the initial population. A dagger (†) marks a held-out input.

Both growth windows used NHC at 1,500 K, 2 fs steps, 1 Å skin, 10 ps
output and two carbon insertions at 5 C/ns. The insertion sphere followed
the Fe center of mass with radius 0.5 × √(5/3) × Fe.rg.

### Sustained trajectories

Times are in µs per completed step after warmup. Growth uses the interval
between the 10 and 410 ps records. Separate CUDA setup for the other
trajectories took 144–162 ms including initial force evaluation.

| Workload | N | AVX-512 | 2× time | CUDA FP64 | CUDA mixed request | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `carbon-8` | 1728 | 564.56 | 282.28 | 2555.02 | 735.48 | 0.768× |
| `carbon-hot` | 216 | 94.34 | 47.17 | 321.46 | 88.10 | 1.071× |
| `carbon-nhc` | 216 | 75.13 | 37.56 | 319.70 | 83.56 | 0.899× |
| `fec-6` | 1302 | 224.25 | 112.12 | 976.91 | 208.70 | 1.074× |
| `fec-nhc` | 217 | 42.32 | 21.16 | 181.56 | 53.91 | 0.785× |
| `fec-nve` | 217 | 41.05 | 20.53 | 173.67 | 47.04 | 0.873× |
| `fech-nhc` | 2418 | 230.35 | 115.17 | 623.42 | 126.07 | 1.827× |
| `lj` | 500 | 4.33 | 2.17 | 22.62 | 22.62 | 0.191× |
| `morse-svr` | 500 | 10.18 | 5.09 | 37.69 | 37.62 | 0.271× |
| `nibn-svr` | 175 | 26.99 | 13.50 | 122.32 | 38.96 | 0.693× |
| `yc-zbl` | 81 | 20.33 | 10.17 | 92.79 | 38.16 | 0.533× |
| `Fe55-early` | 55 | 11.55 | 5.77 | 81.65 | 33.27 | 0.347× |
| `nibn_1` † | 214 | 43.53 | 21.77 | 156.87 | 75.33 | 0.578× |
| `rec` † | 728 | 119.43 | 59.71 | 401.04 | 99.31 | 1.203× |
| `Fe147-late` † | 646 | 135.60 | 67.80 | 670.63 | 193.34 | 0.701× |

### Complete scripts

Times are in seconds through final output and exit, including setup
and edits. The growth windows span 410 ps each. All other scripts ran
3,000 steps. Separate CUDA `--check` runs on those scripts took 230–242 ms.
No setup costs were subtracted.

| Workload | N | AVX-512 | 2× time | CUDA FP64 | CUDA mixed request | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `carbon.io` | 216 | 0.200 | 0.100 | 1.211 | 0.487 | 0.411× |
| `growth.io` | 160 | 0.123 | 0.061 | 0.797 | 0.433 | 0.284× |
| `sparse.io` | 2418 | 0.570 | 0.285 | 2.252 | 0.615 | 0.927× |
| `Fe55-early` | 55 | 2.363 | 1.181 | 17.117 | 7.193 | 0.329× |
| `exchange.rdf-0` † | 216 | 0.377 | 0.188 | 2.290 | 1.642 | 0.230× |
| `exchange.rdf-5` † | 216 | 0.380 | 0.190 | 2.391 | 1.631 | 0.233× |
| `observations` † | 108 | 0.038 | 0.019 | 0.649 | 0.672 | 0.057× |
| `Fe147-late` † | 646 | 27.969 | 13.985 | 137.728 | 39.849 | 0.702× |

### Interpreting the comparison

For each workload we divided the median absolute deviation by the median
time. The median of those ratios was 3.9% for AVX-512 and 0.046% for CUDA
in sustained MD, and 1.6% and 0.40% in complete scripts. Individual CPU
trajectories reached 18%.

The laptop GPU reported a software thermal slowdown in 236 of 238
telemetry samples during the three late Fe147 runs with mixed requested.
Those runs took 39.73–39.90 s. All three are included.

These measurements describe one laptop and a bounded set of inputs.
Different precision settings can produce different rebuild histories on
long trajectories. Check new models at matched coordinates. The fitted
models, study states and raw traces are outside the public distribution.
