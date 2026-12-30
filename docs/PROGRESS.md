# Project progress

## Design 0.9

Version **0.3.0** adds an optional [CUDA backend](CUDA.md) for a single trajectory. Choose `--backend portable`, `--backend avx512` or `--backend cuda` explicitly. CPU builds still support Rust 1.89. The CUDA build uses Rust 1.99.1 and the pinned NVIDIA cuda-oxide toolchain.

The [execution guide](NATIVE.md#design-09) describes GPU residency, explicit readbacks and the CPU optimizations. The [validation guide](VALIDATION.md#design-09) covers complete output records, captured deletion schedules and closed periodic regions. Initial Maxwell draws now follow signed atom IDs, so custom IDs can change the seeded velocities. Physical multi-GPU operation and scaling remain unverified.

## Design 0.8

Version 0.2.1 was the last patch for design 0.8, which added [groups, selections and regions](PROTOCOL.md#regions-groups-and-selections). Both CPU backends support the same spatial operations and specialize fixed, ramped and expression-driven thermostat targets. See the [CPU execution paths](NATIVE.md) and [validation guide](VALIDATION.md#spatial-and-measurement-checks-for-design-08).

### Patch 0.2.1

This release fixes recurring deletion checks, guards on empty selections, closed skew-prism faces and translated periodic mass moments. It improves RDF sampling and keeps AVX-512 neighbor searches active with unequal NEP cutoffs. With `profile-workers`, `Simulation::last_wrapping_time()` reports the contribution from wrapping to the current list build. The trace appends a `wrapping` column in nanoseconds and reports zero on reuse. The public `Profile` fields and existing trace columns keep their 0.2.0 layout.

## Development version 0.1.0

Work resumed on a clean main branch at `16d101870fe41d4ec155eb244ae760fe6e9272c1`. The design was at 0.3 at that point. Commit `5ee05d3` sets the package version and offline lockfile. The existing tag is historical.

Find the [initial plan and reserved workloads](EXPERIMENTS.md#development-version-010), [experiment log](EXPERIMENTS.md) and [original project record](EXPERIMENTS.md#historical-record-through-16d1018) in one place. The [validation report](VALIDATION.md) and [timing study](RESULTS.md) identify their measured revisions. For the three-way comparisons, build each revision with the same driver and interleave their trajectories.

### Numerical corrections

* Reproduced the reported failures on both CPUs in `a70ab9e` and `1555403`. Commits `44a43ad` and `1daa2d9` separate inclusive list coverage, strict physical cutoffs, strict half-skin displacement and the exact periodic collision check. Later work covers tiny nonzero separations, long translations and tilted-cell faces.
* Further regressions at `96f9036`, `b6e0bba` and `731b149` found rounding losses when dividing subnormal components between two directed rows. Commits `d88b1c2` and `73b0764` correct the exceptional virial and energy split.
* Ran 168 local trials each on the starting archive and `d37b91a34d73f1f9fbb155fc02d1d0b88e5015ab`, the corrected baseline with symmetric NHC subcycling.
* The final chain scheme in `d303467` composes exact alternating-link updates. At 3,000 atoms, τ = 10 fs and dt = 1 fs the 100 fs quench ends at 212.553779704 K, within 0.000001 K of RK4. Peak extended-energy error is 0.000185 kBT or less. See [convergence and reversal](VALIDATION.md#four-link-thermostat-transient).

### Performance work

| Area | Main changes | Detailed trials |
| --- | --- | --- |
| NEP forward and reverse | Batch same-species neighbors on Portable. Tile projections on AVX-512, skip empty packets and share work over eight sites. | [Descriptors](EXPERIMENTS.md#nep-descriptors-differentiation-and-vector-utilization), [network](EXPERIMENTS.md#network-batches-contacts-and-pair-kernels) |
| Worker assignment | Charge previous packet and species counts. Check persistent work differences with CPU rotations. | [Balance](EXPERIMENTS.md#worker-balance), [follow-up](EXPERIMENTS.md#follow-up-on-assignment-assembly-and-reduction) |
| Lists and layout | Size searches by previous row lengths, pack by species and angular distance, parallelize large fragment copies. | [Search and layout](EXPERIMENTS.md#list-construction-and-layout) |
| Reduction | Partition ordered reductions across the existing team. Give each AVX-512 pair worker exclusive output rows. | [Reduction](EXPERIMENTS.md#force-reduction-and-synchronization), [cache traffic](EXPERIMENTS.md#exclusive-pair-outputs-and-cache-traffic) |

### Checkpoints

* `e358a23` and `419511e` completed independent validations and comparisons. The latter beat both baseline medians at 566 of 574 settings, including all 130 held out. Sparse Portable pairs warranted further work.
* `169165d` caches isolated-site energies. `0402e61` avoids refreshing unused positions and traversing empty rows on sparse lists. The matching study at `a0d0304` found 647 of 650 joint wins including all 194 held out. Additional occupancy tests found slower Portable timings at intermediate dimer densities relative to the starting revision.
* `8086c0c` records the matched results and independent replay at `a0d0304`. View that comparison with `git show 8086c0c:docs/STUDY.md`. All 159,900 frames across 714 trajectory settings passed, including every held-out setting.
* The [follow-up pilots](EXPERIMENTS.md#follow-ups-on-translation-occupancy-and-nep) included longer trajectories, twelve shuffled text layouts, clock measurements and a no-exchange scheduling control. Rejected adjacent work exchanges and an alternate angular derivative. Commit `c83e397` separates restoring distant owners from other binning work. Commits `31275a2` and `c7f864c` use a verified shared binary grid on tilted cells and pre-size the primary arrays. All 600,000 extra integer checks passed.
* Commit `608eef6` fills Portable four-edge packets across short half-list rows. Commit `569134c` joins AVX-512 angular packets with disjoint masks after species projection. Tests check all 6,050 disjoint mask pairs, face crossings and loss of usable lanes during reuse. The combined kernels passed the focused suites in default, release, detailed and worker-only profiling modes.
* Commit `d881740` fuses narrow angular projections into the Chebyshev recurrence. Over twelve text layouts this saved a median 1.73% across 34 AVX-512 settings.
* At `1f092da`, 61,440 cross-layout training runs showed gains of 2.23% for AVX-512 NEP and 7.37% for sparse Portable pairs. All 4,776 frames of the sensitive GaAs ring check passed against NEP_CPU.
* Moving one routine while holding all other text symbols fixed explained the Portable NEP timing variation. Nine new algebra and layout variants failed to give a reproducible gain across ordinary and synthetic inputs. `e36a803` adds gated PMU sampling for the ordinary release build.
* `27a9d9a` fills AVX-512 packets across short pair rows and uses the caller alone for very sparse forces. Paired layout trials saved 24.57% on 212 sparse settings. Four empty-list controls needed further investigation.
* `29b1f59` skips either velocity kick when its force is known to vanish. This reduced whole-step time by 32.46% across 36 force-free and separated controls over twelve layouts. The 52 dense and NEP controls were within 0.03% overall. The test added in `07d5e6a` checks inactive periodic images against empty lists through rebuilds and segment boundaries.
* Samples and assembly identified inefficient stores when clearing force triples. Clearing the same slice of scalars saved another 11.01% across the 36 controls and 5.33% over 24 partially occupied settings. The dense and NEP controls changed by less than 1% in aggregate.
* At `85f0acb`, the matched matrix improved over both controls at 828 of 834 settings, including 372 of 378 held out. The supplementary dimer and octahedron matrix improved at all 384 settings. Twenty-one additional repeats confirmed slower times on six fresh settings, chiefly sparse Portable environments.
* The [independent replay](VALIDATION.md#replay-benchmark-configurations) at `85f0acb` checked 416,006 configurations on all 1,218 paths. Each path reproduced its timed final kinetic energy and list statistics. The [timing study](STUDY.md) includes both controls, seven-repeat and sustained comparisons, compiler checks and a separate PMU profile.
* The sparse NEP trials at `a5b02a3` cover grouping equivalent environments, low-occupancy packets and two-bond rotational invariants. Found two sources of excess stores on Rust 1.89.0 and reproduced the improvement with the same compiler.
* Reduced three discrepancies in the double precision GaAs reference to small clusters. The extended precision check and an exact power-of-two vacuum scaling experiment traced them to the position round trip in the reference code. Retain the same tolerances.
* At `43a0546`, timestep refinement from the same stored state resolved the largest kinetic energy divergence in a distorted GaAs cluster. The [experiment log](EXPERIMENTS.md#sparse-environment-follow-up) records the sensitive frame comparisons, including extended precision.
* Across twelve code layouts, the leading short-row candidates saved 12.11% on 52 Portable settings and 18.65% on 116 AVX-512 settings against `85f0acb`. The latter skips rows averaging more than six neighbors per species. Binning and exact image recovery together saved 10.10% on 78 AVX-512 settings.
* Integrated AVX-512 binning and rebasing in `a7842ea`, revised weight access in `65650a5`, Portable short rows and reverse layers in `8b494dc` and `e164f93`, and AVX-512 grouped rows in `4a25950`. Commits through `5b6960d` include comparison tools and the difficult GaAs contacts. The combined comparison on training inputs covered 25,649,280 timed steps over 1,080 settings across twelve code placements.
* All 39,900 [sensitive frame comparisons](EXPERIMENTS.md#sparse-environment-follow-up) at the fourth checkpoint and `5b6960d` passed, including every step in the selected GaAs mixtures.
* Directly initializing the first radial packet in `9a56ddd` improved 105 of 118 settings against `5b6960d` over twelve executable layouts. The tests now overwrite NaN buffers for all 32 basis widths, including packets without radial support.
* Froze the implementation at `9a56ddd` before generating the sixteen [additional reservations](EXPERIMENTS.md#sparse-environment-follow-up). Confirmed the absence of all sixteen configurations before generation and recorded checksums for 501 inputs, including eight new model files.
* Repeated the offline verification, independent checks at 464,211 states and all four profiles at the freeze. All 930 primary and 384 extra occupancy medians improved relative to both controls. These are seven-repeat results on one CPU placement.
* Repeated 197 slower settings against `85f0acb` with 21 fresh trials. The largest initial slowdown disappeared, while two sixteen-worker NEP cases still lost over 5%. The [narrow margins and earlier regressions](margins.csv) all improved relative to both requested baselines in 21 new repeats on the same cores.
* Repeated the two larger losses at 16 workers under twelve code layouts and two CPU orders. The result depended on placement. Both improved by the median over placements. The [counter trials](EXPERIMENTS.md#sparse-environment-follow-up) also showed variation in cycles per CPU second.
* Checked all 1,272,564 states including the initial positions, warmup and every measured step on the 474 held-out trajectories. Verified every force component, energy and virial against LAMMPS or NEP_CPU, and reproduced the timed endpoints.
* Reversing the order of the two L3 groups gave 929 of 930 improvements against both controls. The translated 55-atom LJ cluster lost 0.76% relative to the corrected timing and regained 1.04% in a further 21 trials. The 384 occupancy settings all improved again.
* The supplementary training suites improved at 609 of 612 settings on the first placement and 612 of 612 on the second. Repeating the three slower cases with 21 new trials gave improvements against both controls. The [one-core checks](STUDY.md#comparisons-with-independent-cpu-codes) compared current step times with serial LAMMPS OPT and direct NEP_CPU.
* Commits `c00da51` and `a4cbdba` add frame capture, independent decimal energy differences for the isolated GaAs configurations and error counts for historical comparisons. All 718,036 supplementary states passed the [independent checks](VALIDATION.md#full-replay-of-the-supplementary-workloads), including the six disputed GaAs frames after isolating reference roundoff.
* The complete [frame comparison](VALIDATION.md#replay-benchmark-configurations) covered another 4,546,364 states across the 930 primary and 384 occupancy settings, including the 464,211 in the first pass. This gives 5,264,400 states across 1,926 paths including the supplementary training suites. All passed.
* Rechecked 14,752 quantities on ten isolated GaAs states per backend using 68-digit energy differences. Rebuilt 507 generated inputs or model copies byte for byte twice from the pinned weights, including the six files for the periodic sheets added in `b18f9cd`.
* The [equal-work comparison](STUDY.md#sensitivity-to-differences-in-trajectory-and-work) in `a780570` showed that the main time ratios change by less than 0.03 percentage points at matching list counts. The [flake checks](VALIDATION.md#finite-flakes-and-periodic-sheets) explain why two of the synthetic timings should be treated as stress cases.
* Verified every initial state a second way with the [independent integer image search](VALIDATION.md#cross-check-without-known-translations) in `e750ce5`. All 996 pair and 930 NEP settings passed. Both historical controls showed the same 122 discrepancies at step zero on the 378 settings with deliberately translated atoms.
* Completed 10,528,800 historical frame comparisons across both control revisions. There were 313,587 discrepancies counted by frame on each. All 5,264,400 states on the optimized engine passed. On the [868 primary settings with agreement at all revisions](STUDY.md#sensitivity-to-reference-agreement), the optimized median beat both controls in every case.
* On the [periodic sheets](STUDY.md#periodic-sheet-comparison) all 67,554 frames passed and all 18 optimized medians improved relative to both controls. Across one, four and eight workers median time fell 30.84% on Portable and 28.42% on AVX-512 relative to the starting revision.

### Refinement after the first complete replay

* The [dimer diagnosis](VALIDATION.md#dimer-virial-at-initialization) confirmed all eight historical discrepancies. Moving the layer relative to the periodic faces exposed related cancellation at `9a56ddd`. The new regression in `895f19e` failed in 60 of 72 comparisons, including every initial state. Added a distant spectator in `09aeb23` and 12,096 translated layers in `0fcf579`.
* Cancelled identical slot translations in `ffe26ff` and kept compact systems in Cartesian bins in `48ec5a1`. Every layer and all 28 dimer checks at seven origins pass the existing tolerances. The extended release run passed 184 tests, including enumeration around the change of grid and moving dimers with transient periodic interactions.
* First froze the Cartesian bin change at `48ec5a1705d1a85e793deacb02d6528bde7df3cd`. Generated six [additional geometries](../tools/fragments.py) after the freeze. Initial checks against integer image enumeration, 90-digit pair sums and NEP_CPU passed on both backends with one, four and eight workers.
* Before timing those geometries, a new control in `3ab277b` found a dependence on unrelated atoms in a denser plane. Replaced the density screen by a connectivity check in `cdbec3b`. All 65,536 five-slot graph cases, the expanded 24,192 layered systems and 12,096 more with a spectator passed. Confirmed all 28 dimer checks with the 90-digit reference again. The extended release run passed 185 tests.
* Froze the engine and benchmark sources at `cdbec3ba201c0f0ebdd9e7e7c15c4eeca368332a`. At this freeze all six reserved geometries were still unused for timing. Independently checked every step of all 108 trajectories on those geometries at `16d1018`, `d37b91a` and `9a56ddd`. All 188,208 frames passed.

### Measurements at `cdbec3b`

* The [matched comparison](RESULTS.md) includes 41,580 trajectories and 110,027,778 timed steps across both backends. Of 1,980 settings, 1,977 improved against both controls. These include all 510 reserved settings. A separate 21-repeat check of 110 settings reversed the three slower cases and found a 0.92% regression against C on a 55-atom translated Ar input.
* Each of the 196 new FeC comparisons in a [49-repeat check](RESULTS.md#thermal-trajectories) beat both baselines. At eight AVX-512 workers the sustained medians were 2.1930 and 2.1731 µs/day. Tightening τ from 100 to 10 fs in the 3,000-atom test added 0.620 ± 0.136 µs/step at that worker budget.
* The [worker and detailed traces](RESULTS.md#where-the-time-goes) include each reuse and rebuild on the same trajectory, CPU rotations and separate event counts. The dominant cost remains NEP force evaluation.
* The [second placement](RESULTS.md#second-cpu-placement) repeated all 1,980 settings with the same binaries and the other cache group first. All 510 reserved settings and 1,979 overall improved against both controls. The one slower case, sampling energy on every step of one-worker AVX-512 Morse, was within 0.16% of the starting build in both seven and 21 trials.

### Independent replay at `cdbec3b`

* All 5,349,654 [states](VALIDATION.md#current-replay-at-cdbec3b) passed across 1,980 paths. A second integer image search verified every starting configuration. All 8,204 dimer frames passed with 90-digit reference sums.
* Rechecked 121,920 short-environment frames against two more NEP_CPU builds. Extended precision passed all frames. The original C++ calculation exceeded tolerance on three GaAs force components. [Independent decimal derivatives](VALIDATION.md#close-contacts-after-the-geometry-changes) confirmed all three Rust results. Across 13 stored and captured states both backends passed all 21,316 quantities at one and eight workers.
* All 16 supplied NEP inputs matched [independent 100 fs integration](VALIDATION.md#dynamics) within 8.45e−12 eV in kinetic energy at both list skins, both worker budgets and on both backends. All 18,462 states in the separate NVE material check passed.
* Repeated the six [continuity checks](VALIDATION.md#long-segments-and-thermal-equilibration). All individual samples, final forces, system states and counters matched through one million Ar, 50,000 C and 20,000 FeCH steps. A near-target global temperature still masks slow transfer between the disconnected FeCH groups.
* Checked 184 default and 185 all-feature tests offline in debug and release. The [extended checks](VALIDATION.md#offline-and-cpu-checks) include Rust 1.89, Zen 5, i686, emulated AArch64, missing AVX-512, address and thread sanitizers, Memcheck and worker stress.
* Repeated the [3,000-atom Ar distribution study](VALIDATION.md#kinetic-distribution-at-9000-degrees-of-freedom) at 1 fs for 43.2 million steps. The mean temperature in each confirmation group was within 0.0115 K of 300 K.
* Added fine-step replay and independent periodic Gr/hBN energy derivatives in `7e7cba7`. All 93,444 [fine-step states](VALIDATION.md#close-encounters-at-164-fs) agreed with the extended-precision reference. Decimal derivatives resolved two discrepancies with the stock build.

### Review

* The revised reference tools reproduced the 21,316 earlier GaAs values exactly at binary64 precision, all 234 earlier timestep results and both fine-step comparisons. All 28,676 independent quantities across 17 contact frames passed on both backends with one and eight workers.
* The [performance report](RESULTS.md) and [validation report](VALIDATION.md) cover the engine at `cdbec3b`. Subsequent changes affect standalone validation and documentation. No external Rust packages were added. Version 0.1.0 was still in development at that point.
* The largest remaining cost is NEP evaluation. Gains depend on CPU, model and worker placement. Further work should compare the [measured alternatives](EXPERIMENTS.md) on other machines. For physical use, check timestep convergence and equilibration for the selected model and starting configuration.
