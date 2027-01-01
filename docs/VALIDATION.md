# Numerical validation

## Design 0.10

The [0.4.0 release notes](RELEASE-0.4.0.md) record the current CPU, CUDA and integration checks. See [CUDA verification](CUDA.md#release-verification) for the reproducible device gate and [component tolerances](RELEASE-0.4.0.md#precision-and-limits) for matched-state comparisons. The earlier measurements below keep their original code versions.

## Public checkout

The default suite uses [synthetic inputs and independent numerical references](../tests/fixtures/README.md). The [script benchmark report](SCRIPT_BENCHMARKS.md) describes the ensemble, temperature and analysis workloads. Sections below document historical runs with their original commits and inputs. References to `assets/`, `tests/fixtures/lammps/`, the original fitted-model references and short Git hashes in historical reports refer to the private development checkout. Those files and that history are excluded from publication. Reproducing the original numbers requires those inputs. The public cases use their own reference values and the same physics checks.

Before the 0.8 revision the native checks ran on Linux x86-64 with Portable and AVX-512. Rust 1.100.1 passed **253 default and 254 all-feature tests**, including a doctest, in debug and release. Rust 1.89.0 passed the all-feature suite. All five CLI examples, the library examples and the Rust snippets in the README and language guide also ran from an offline checkout on 1.89.0. Both the public corpus and the separately supplied data passed the extended sweeps. The latter also included six additional NEP references. The public reference generators reproduced the checked-in NEP_CPU and LAMMPS outputs byte for byte.

AddressSanitizer and the serial ThreadSanitizer runner each passed 252 unit and integration tests using prebuilt, uninstrumented standard libraries. The portable suite passed 224 unit and integration tests on each of 32-bit x86 Linux and AArch64 Linux emulated with QEMU. The CLI rejected AVX-512 on both, and on QEMU's Nehalem CPU model. The Windows GNU target passed an all-targets, all-features compile check. Native Windows execution remains unverified.

## Design 0.9

The [native inventory](COVERAGE.md) maps each operation to its tests,
timing driver and CUDA kernels. Use the [pinned build](CUDA.md) before
running the CUDA checks. The CPU build uses stable Rust 1.89 or later.
Populate Cargo's cache once with `cargo fetch --locked` before using
the offline commands below. The CPU feature `profile` includes
`profile-workers`. Historical all-feature counts through design 0.8
predate the optional CUDA dependencies.

The [allocation test](../tests/allocations.rs) also checks that
protocol compilation can handle repeated structures without building
a second host copy of the future system. The
[allocator comparison](../src/protocol/preflight/ids.rs) checks
wraparound and deletion against explicit enumeration. The
[CLI regression](../tests/cli.rs) exercises accepted and rejected
references in both execution modes.

These regressions cover three fixes on the CPU paths and the required CUDA backend.

| Fix | Test targets | Evidence |
|---|---|---|
| Output | [CLI](../tests/cli.rs) | `failed_record_leaves_files_and_stdout_untouched` covers an absent destination and a sentinel. `failed_recurring_record_retains_complete_rows_from_all_writers` checks earlier successful rows. `evaluation_precedes_io_and_physical_writes_can_still_fail_mid_record` distinguishes a rejected field from a partial physical write. |
| Capture identity | [CLI](../tests/cli.rs), [protocol](../tests/protocol.rs) | `captured_deletion_conflicts_precede_md_and_all_output` checks both launch modes. `deletion_identity_follows_values_not_variable_names` follows copies, branches, known short circuits and reassignment. `captured_fractional_deadlines_match_half_step_enumeration` compares 3,072 schedules with independent enumeration. |
| Closed periodic regions | [CLI](../tests/cli.rs), [spatial](../tests/native_spatial.rs) | `periodic_block_and_prism_include_their_translated_origin` checks the three counts. `periodic_candidate_bounds_preserve_closed_endpoints_in_packets_and_tails` uses integer coordinates. `repeated_thin_solid_counts_both_rounded_placement_endpoints` checks placement multiplicity. `periodic_derived_boxes_enclose_faces_between_representable_coordinates` checks curved surfaces and prism faces. |

```bash
cargo test --locked --offline --release --test cli --test protocol --test native_spatial
export CUDA_TOOLKIT_PATH=/opt/cuda CUDA_OXIDE_DEVICE_ARCH=sm_89
RMD_CUDA_REQUIRED=0 tools/cuda-oxide.sh test --release --test cli --test protocol --test native_spatial
RMD_CUDA_COVERAGE="$(mktemp -d)/activity" tools/test_cuda.sh 0
```

The deletion checks also exercise pure expressions with captured
operands. `composed_captures_follow_immutable_operands` covers copies,
short circuits, branch joins, loop indices, a fractional period and
reassignment. `deletion_joins_distinguish_id_equality_from_operand_equality`
checks the boundary between ID comparison and arithmetic. Even when
two slots both select atom 1 on every branch, adding 2⁵³ to an integer
or a binary64 operand can give different results. The tests execute
the valid pair of edits and check the surviving IDs.

The full gate requires the selected hardware, checks the release
executables and runs the independent integer, nearest-image and RDF
oracles. The optional activity directory adds a mandatory CUPTI check
of each reachable kernel. Run the gate again with `0,1` on a machine
with reciprocal peer access. A single-device run cannot validate
the peer join or cross-device reproducibility. Use the original
[componentwise error bounds](#numerical-reference-suite) for every
backend. Compare forces along diverging trajectories by evaluating
the independent reference at the same instantaneous coordinates.

### System and compiler checks for design 0.9

The CPU-only archive excluded the private assets. With its cached
dependencies and without an SDK, driver, GPU or CUDA compiler, it
passed 377 tests on both stable Rust 1.100.1 and Rust 1.89.0.
The two tests beyond the 375 library and integration tests are
documentation tests. The same 375 library and integration tests
passed under AddressSanitizer with leak detection on the x86-64
host, using a prebuilt standard library. See
[the sanitizer commands](../tools/sanitizers.sh).

The portable test set on Linux musl contained 346 tests on each of
32-bit x86 and emulated AArch64. Their names matched. The remaining
29 are specific to x86-64. The first 32-bit run exposed an incorrect
test expectation. On x86-64 with no usable AVX-512, the program
reports the missing CPU or OS capability. On a different target it
reports the x86-64 requirement. The [CLI test](../tests/cli.rs) now
checks each diagnostic, empty stdout and preserved destinations
in both launch modes. The [image test](../src/neighbors/tests.rs)
stores its vector search flag only on x86-64. It retains all the
fixed-point comparisons on portable systems.

The three targets passed strict Clippy for all targets with `profile`
and repeated all library and CLI tests with warnings denied.
A separate emulated Nehalem run, with FMA and AVX-512 unavailable,
passed 18 group, 19 native spatial and 16 CLI tests. Both the
parent test executable and each CLI child ran under that CPU model.
All four CPU configurations reproduced the five printed rows of the
fixed example at the original precision. Only native runs contribute
performance data.

To run the portable checks, install the two Rust musl targets and
configure QEMU user-mode execution for AArch64, including child
processes. The Linux host must support 32-bit execution. From an
x86-64 Linux checkout with cached dependencies run

```bash
(
    set -e
    linker="$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld"
    export CARGO_TARGET_I686_UNKNOWN_LINUX_MUSL_LINKER="$linker"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER="$linker"
    export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=qemu-aarch64-static
    for target in i686-unknown-linux-musl aarch64-unknown-linux-musl; do
        cargo clippy --frozen --target "$target" --all-targets --features profile -- -D warnings
        RUSTFLAGS="-D warnings" cargo test --frozen --target "$target" --release \
            --lib --tests -- --test-threads=2
    done
)
```

The [PTX target checks](CUDA.md#checking-a-second-ptx-target) use the
same RTX 4070 Laptop GPU on ordinal 0.

### Checks for the revised execution paths

* The [anchor test](../tests/groups.rs) selects each signed ID extreme,
  including the maximum ID as the only member. It places the winner
  inside a full vector and in the scalar tail.
* The [zero-skin test](../tests/pairs.rs) moves individual atoms by
  one binary64 subnormal unit. Its square is zero. A rounded-away
  displacement must leave the list intact, while any representable
  change at zero skin must rebuild it. A positive skin still uses
  the strict half-skin comparison.
* The [changing row test](../tests/pairs.rs) crosses the 64-neighbor
  capacity with both pair laws. A rejected insertion, a committed
  insertion, deletion and intervening steps exercise the two edit
  buffers at different populations. An unordered sum checks forces
  against the radial derivative and checks the energy and all nine
  virial entries on observed steps. The test also compares trajectories
  with full output every step and every seventh step.
* The [one-period test](../tests/translated.rs) places 257 Morse dimers
  exactly at equilibrium across a long diagonal period. The short axis
  forces a search over multiple candidate images. Both input orders and
  shift signs must give zero force and stress. Offsets include the
  smallest subnormal and adjacent values at the exponent guard.
* [Network widths of 127, 128 and 129](../tests/shapes.rs) exercise
  blocks that span successive environments, with an odd number of
  angular orders. A left-handed skew cell and its replicas test the
  descriptors. Finite differences check the force and strain derivatives.

Run the [padded memory check](CUDA.md#checking-storage-across-edits)
when changing list capacity, edit storage or the lifetime of a device view.

See the [operation inventory](COVERAGE.md#operation-inventory) for
the kernels, tests and timing drivers used by each operation. Use
[unprofiled runs](CUDA.md#interleaved-trajectory-measurements) to compare
wall time, and separate traces for launch and transfer counts.

### Recovering from a full neighbor list

The [capacity diagnostic](CUDA.md#following-an-interrupted-neighbor-rebuild)
creates two groups of 80 and 144 argon atoms. It uses the seeded velocities
generated by the selected backend to place them on straight paths in a
65,536 Å periodic box. Their paths converge at steps 8 and 13. This is
a storage test with a zero-strength pair interaction and zero skin.
The kinetic energy stays constant. A separate minimum-image enumeration
checks the directed counts on both sides of each focus. At steps
7, 8, 9, 12, 13 and 14 the counts were 0, 6,320, 0, 2, 20,592 and 2.

Both GPU 0 builds completed each of the six schedules with the two
expected expansions. The 80-step batch submitted 219 drifts. Of these,
139 were suppressed once a resize became necessary. Sampling energy
every step reduced this count to zero. A tensor sample every four steps
left three suppressed drifts. An uninterrupted segment after the two
warmup expansions passed the residency check. Separate reader tests
reject mismatched steps, truncated traces, inconsistent metadata and
host operations crossing an integration boundary.

### Checking a feedback history

The [standalone checker](../tools/check_observations.rs) runs the
[observation stress script](../tools/observation_stress.rmd) twice.
The second run writes an XYZ snapshot on every step, records all
scheduled values and writes extra frames immediately after each
insertion and bulk deletion. It must reproduce the original standard
output byte for byte. The checker uses only the Rust standard library.
Run from the repository root with a new directory for each capture.

```bash
cargo build --locked --offline --release
rustc --edition 2024 -Dwarnings -O tools/check_observations.rs -o target/check-observations
target/check-observations target/release/rusty-md target/history-p 1000 --backend portable
target/check-observations target/release/rusty-md target/history-a 1000 --backend avx512
tools/cuda-oxide.sh build --release
target/check-observations target/cuda/release/rusty-md target/history-g 50000 --backend cuda --devices 0
target/check-observations --replay target/history-g 50000
```

Both lengths work on every backend. A full capture takes about 780 MiB.
The checker verifies every saved ID, step, sample count, contributing
population and lag. The first 108 rows remain Ar. The script inserts Ne
every 50 steps and deletes both Ne atoms every 100 steps. It switches
from SVR to NHC halfway through. The transient 110-atom state must have
the expected peak force, kinetic energy, potential energy and pressure
before the population returns to 108.

The reference pairs each atom with all preceding atoms. Both cutoffs
are shorter than half the edge of this cubic cell, so each pair has at
most one contributing image. The full sum and the Ar-only sum give
independent pressure, energy, maximum force norm and shear references.
The checker follows the Ar IDs for unwrapped displacement and diffusion,
integrates viscosity by trapezoids with a fresh origin after edits, and
averages the 24 individually normalized [RDF bins](PROTOCOL.md#radial-distribution-function).
The midpoint of the two unwrapped marker atoms and half their separation
determine the moving sphere. Each step's target uses the preceding
results and the membership after any edits. Output rows can mix values
from different sampling times.

The CSV gives the count, peak absolute error and largest fraction of the
componentwise error limit for each field. The energy and force limits
are the [direct pair limits](#forces-and-geometry). Pressure and the
isolated value use the same bounds as energy. The RDF and target
use 1e−13 absolute and relative. Viscosity uses 1e−20 absolute and 1e−12
relative. Displacement, diffusion, geometry, kinetic energy and temperature
use 1e−14 absolute and 1e−12 relative. The extra observations make this a
correctness check. Use the original script for performance measurements.

## CPU regression checks

The [CLI](../tests/cli.rs) and [protocol](../tests/protocol.rs) tests check that a provably repeated fixed-ID deletion fails at registration before opening output files. They cover loop transfers, index-dependent periods, captured variables and live ID lookups. [Selected expressions](../tests/spatial_protocol.rs) guard undefined fields through same-step changes in population.

[Prism tests](../tests/native_spatial.rs) use an integer determinant reference for skew faces, edges, vertices and neighboring representable points. [Mass moments](../tests/groups.rs) cover half-cell ties under translation, tilted cells and unequal masses. The [neighbor tests](../src/neighbors/tests.rs) compare periodic images and nonuniform cutoff classes against exhaustive enumeration. [RDF tests](../tests/rdf.rs) compare shell counts and verify that sampling leaves dynamics, insertion draws and neighbor history unchanged.

Run these checks using the bundled synthetic fixtures. On hosts with AVX-512 the tests exercise both backends.

```sh
cargo test --locked --offline --test cli --test protocol --test spatial_protocol
cargo test --locked --offline --test groups --test native_spatial --test rdf
cargo test --locked --offline --features profile --test edits
cargo test --locked --offline --release --lib neighbors::
```

## Spatial and measurement checks for design 0.8

The [CPU execution audit](NATIVE.md) identifies each implementation and its numerical safeguards. These focused checks use the included synthetic fixtures. They exercise Portable and AVX-512 when available.

```sh
cargo test --locked --offline --test regions --test groups --test native_spatial
cargo test --locked --offline --test spatial_protocol --test analysis --test feedback_storage
cargo test --locked --offline --test allocations --test protocol --test cli --test temperature
```

* [Closed solids](../tests/regions.rs) exercise primitive faces, rims, tips, set differences, independently repeated solids and clipped half-spaces. Tests compare octant and axial means, the second moment and inner volume of a sphere, frequencies in equal-volume bins of overlapping and widely separated unions, and five different directly sampled solids of equal volume. [Packet and tail cases](../tests/native_spatial.rs) include exact integer ellipsoid boundaries and the next representable exterior points. Closest-image distances in a tilted box are compared to an exhaustive lattice cube.
* [Group checks](../tests/groups.rs) move unequal masses across faces, use signed IDs, fail on empty or ambiguous moments and check selected virials against fresh evaluations. A rejected 128-attempt placement resolves its sphere once. Under both thermostats, subsequent accepted changes and MD match an untouched control. Other tests check conditional volume and independent Maxwell draws.
* [Protocol checks](../tests/spatial_protocol.rs) insert carbon into a live Fe-centered sphere every three steps, with no scheduled output or with output every four steps and multiple splits. They compare positions, velocities, forces, list builds and event details to the Rust API. A second comparison uses group feedback on both baths, same-step edits and exact filtered XYZ bytes. At one boundary a kinetic target can share a live resolver with full output without inheriting the output's virial. A source containing an empty-group moment, a singular intermediate expression and a pressure dependency sees 499 intervening steps with zero energy and virial evaluations. [Allocation counters](../tests/allocations.rs) also exercise nested shared geometry and clipped planes in per-step thermostat feedback.
* [Analysis tests](../tests/analysis.rs) guard measurements after a failed integration. The [feedback storage test](../tests/feedback_storage.rs) counts simultaneous live bytes across redefinitions and retains genuinely scheduled references. [CLI checks](../tests/cli.rs) verify that predictable repeated deletion fails before output. The [normalizations and time origins](PROTOCOL.md#definitions-and-changes-in-membership) are defined independently of file output.
* [Temperature tests](../tests/temperature.rs) compare ramps, holds and live feedback across changes in ensemble, population and output cadence. [The trajectory comparison tool](../tools/check_policies.py) accepts two release executables and a fresh CSV path. It checks the CLI and extended XYZ output for both thermostats and both backends.

## Ensemble changes, temperature programs and RDF

Run the focused checks from the repository root. The optional CLI cross-check needs Python 3.10 or later. On a machine without AVX-512, pass only `--backend portable` to that check.

```sh
cargo test --locked --offline --test switching --test temperature --test rdf
cargo test --locked --offline --test cli --test protocol --test allocations
cargo build --locked --offline --release
python3 tools/check_rdf.py target/release/rusty-md --backend portable avx512
```

- [Switching](../tests/switching.rs) checks identity of coordinates, velocities, forces, IDs, list rebuild counts and the absolute sample clock across all potential families. A bound Morse pair avoids discontinuities from crossing an unshifted cutoff. After 2,000 steps under either thermostat, the peak deviation from the switch energy stays below 10⁻⁸ eV over 10,000 NVE steps at 0.5 fs.
- [Temperature programs](../tests/temperature.rs) compare the four-link chain to a separate RK4 integration of the friction, coordinate and kinetic equations, using 16 subdivisions per prescribed interval. [SVR checks](../src/simulation/temperature.rs) reconstruct the signed conditional kinetic transition using the absolute step and seed. Flat targets reproduce the constant trajectories. Splitting runs or adding per-step pressure output preserves velocities and forces. An RDF feedback test advances all four potential families one step at a time for comparison. At a shared deadline the histogram samples first, then edits change the state seen by the next step.
- [RDF tests](../tests/rdf.rs) compare all traversal paths with exhaustive periodic image enumeration. The separate [CLI check](../tools/check_rdf.py) computes squared distances and squared shell edges as exact fractions of the binary64 inputs. Across both backends, 322,272 bins from 432 runs matched, including translated and left-handed cells. The check requires exact agreement on empty bins and relative agreement within 10⁻¹² on normalized nonzero values.
- [File protection and preflight tests](../tests/cli.rs) exercise both `--check` and execution in disposable directories. They include hard links to the script, XYZ, potential and other outputs, a link introduced after compilation, and a guaranteed second deletion before execution. [Protocol tests](../tests/protocol.rs) also cover single firings and live ID selection.

The three review cases were reproduced on the starting revision in disposable directories. Execution truncated a hard-linked structure, the 5.25 Å dimer occupied shell 50 of 68 at 7 Å, and the second scheduled deletion of ID 1 from Ar₁₀₈ failed at runtime after a successful check. The new runner rejects the two invalid protocols before writing anything, and places the dimer in shell 51 with shell 50 empty.

### Prescribed and measured temperature

The [SVR ramp test](../tests/temperature.rs) runs 2,048 independent eight-atom ideal gases from Maxwell initial velocities at 300 K with 1 fs steps and τ = 20 fs. The bath heats at 25 K/fs for 40 fs, then holds at 1,300 K. In the absence of forces, the SVR energy transition has the same distribution as the squared norm of Gaussian velocities with exponential relaxation of their variance. For c = exp(−dt/τ), the expected kinetic temperature follows mₙ₊₁ = c mₙ + (1−c) Tₙ, where Tₙ is the target at the start of the step. The predicted variance is 2 m² / (3N). The test checks both moments to six standard errors without reading the thermostat's random stream. Both backends gave the following means to the precision shown.

| Completed step | Applied target (K) | Predicted kinetic mean (K) | Measured mean (K) |
| ---: | ---: | ---: | ---: |
| 20 | 775 | 475.97 | 473.44 |
| 41 | 1,300 | 878.39 | 881.92 |
| 61 | 1,300 | 1,144.90 | 1,152.45 |
| 121 | 1,300 | 1,292.28 | 1,289.51 |

## Particle edits and input protocols

At `c729f4a` on x86-64 Linux, both CPU backends ran natively. Rust 1.100.1 passed **222 default and 223 all-feature tests** in debug and release, including one doctest. The all-feature release run enabled all the extended sweeps below and six extra NEP references. Rust 1.89.0 passed the 223 all-feature tests. See the [fixed-count timings](PROTOCOL_PERFORMANCE.md) for a separate comparison with `a3d6435`.

Run the focused checks from the repository root.

```sh
cargo test --locked --offline --test input --test edits --test allocations
cargo test --locked --offline --test analysis --test protocol --test cli
```

- [XYZ tests](../tests/input.rs) cover reordered columns, missing and duplicate values, signed limits and round trips. [Edit tests](../tests/edits.rs) repeatedly grow and shrink across worker and vector boundaries. One case admits all 89 species in the YC model, removes 88 and repeats in reverse order. A ten-atom Fe cluster tests the first appearance of C when two eight-lane packets are still sufficient but their species groups require more counters.
- The edit tests compare forces, energy and virial to a fresh evaluation with absolute tolerance 2 × 10⁻¹⁰ and relative tolerance 2 × 10⁻¹¹. The first NVE step uses 10⁻¹² for both tolerances on positions and velocities. A separately integrated four-link chain and a step-keyed SVR draw check thermostat state after changes.
- Invalid proposals and explicit rejection must reproduce the unchanged trajectory, forces, samples and rebuild counts. The [allocation test](../tests/allocations.rs) counts heap operations across ordinary timesteps on both sides of population changes.
- [Analysis checks](../tests/analysis.rs) compare the RDF with directed image enumeration, displacement and diffusion with ballistic motion, and the viscosity integral with a constant shear in SI units and an interacting pair. See [definitions and membership rules](PROTOCOL.md#definitions-and-changes-in-membership).
- [Protocol tests](../tests/protocol.rs) compare all four potential families and all three ensembles with Rust, including demand for energy and virial. An independent integer clock checks the order of 111,147 computation and output pairs over 16,384 MD steps, with 17 periods and staggered registration. A dynamic period of one third of a step must keep its phase through a zero-length run and subsequent segments.
- [CLI checks](../tests/cli.rs) execute the shipped examples in temporary directories, match each growth frame with a separately advanced Rust trajectory and demand identical XYZ bytes after adding per-step pressure output.

AddressSanitizer passed all 221 unit and integration tests. ThreadSanitizer passed the 58 allocation, analysis, CLI, edit, NEP and protocol tests with the [serial test runner](../tools/tsan_suite.sh). Both used the prebuilt, uninstrumented standard library. The 30 CLI, edit and protocol tests also passed on 32-bit x86 Linux and on AArch64 Linux emulated with QEMU. Under QEMU's Nehalem CPU model, Portable ran both scripts and an AVX-512 request failed at setup.

## Numerical reference suite

**All 184 default and 185 all-feature tests passed** in debug and release on Rust 1.100.1, x86-64, at `cdbec3b`. Both CPU backends ran natively. The default count includes 183 unit and integration tests and one doctest. Enabling either profiler adds one test. See the [5,349,654-state comparison](#current-replay-at-cdbec3b), [thermostat tests](#four-link-thermostat-transient) and [offline and CPU checks](#offline-and-cpu-checks). Earlier numerical examples use `9a56ddd` unless another revision is specified.

Run the offline suite from the repository root. Tests use every available CPU backend by default. The release command below prints numerical residuals. To include the six additional model references, first follow the [fixture instructions](../tests/fixtures/README.md) and set `RMD_EXTRA_REFERENCES=target/reference/extra`.

```sh
cargo test --locked --offline
cargo test --locked --offline --features profile
cargo test --locked --offline --release -- --nocapture --test-threads=1
```

To run the extended CPU sweeps together, use the following command.
It exercises up to 33 workers in one simulation and needs no external programs
or downloaded inputs. The individual sections below give shorter commands to
isolate specific checks.

```sh
RMD_MATH_SWEEP=1 RMD_IMAGE_SWEEP=1 RMD_WRAP_SWEEP=1 \
RMD_ENDPOINT_SWEEP=1 RMD_TRANSLATION_SWEEP=1 RMD_MANY_WORKERS=1 \
RMD_CHAIN_SWEEP=1 RMD_CHAIN_LONG=1 RMD_REVERSAL_SWEEP=1 \
cargo test --locked --offline --release --features profile -- --test-threads=1
```

Production and external MD references use binary64. The boundary and thermostat checks below also use integer and higher-precision oracles. For componentwise comparisons, the bound is `|actual − reference| ≤ atol + rtol |reference|`. Energies and total configurational virials are in eV, forces in eV/Å, positions in Å, velocities in Å/fs. Absolute terms protect zeros and cancellations. Relative terms allow roundoff to grow with the magnitude. Tests never change the cutoff to get agreement.

## Forces and geometry

| Comparison | Quantity | atol | rtol |
| --- | --- | ---: | ---: |
| Direct ordered pair sum | U and each W | 5e−13 | 5e−13 |
| Direct ordered pair sum | Each F | 2e−13 | 2e−13 |
| NEP_CPU | U and each W | 1e−8 | 1e−10 |
| NEP_CPU | Each F | 1e−9 | 1e−10 |
| Independent NEP leapfrog | K | 1e−10 | 1e−10 |
| Independent NEP leapfrog | Final positions | 1e−11 | 1e−13 |
| Independent NEP leapfrog | Final velocities | 1e−12 | 1e−11 |

* [Pair references](../tests/pairs.rs) sum explicit images with direct powers and exponentials, independently of both production traversals. The tolerances cover changing the summation order over hundreds of contributions and using fused multiply-add. The tests vary coefficients, cutoff, handedness, cell shape, skin and team size.
* [Neighbor tests](../src/neighbors/tests.rs) compare sets of atom indices **and integer image identities** against exhaustive enumeration, with no duplicates. They include self images, short axes, large boxes, shear, unwrapped translations, distinct pair radii, half lists and full lists. Further checks cover compressed rows and tails, varying parallel participation, and poisoned stale replicas during local updates. Adjacent floating-point values on either side of the cutoff, exact equality, common, canceling and distinct translations of negative positions, repeated boundary crossings and the half-skin threshold have separate regression tests. A sweep over independent translations up to 16,384 cells varies the axis, configuration order and direction of the nearest image in a tilted, left-handed cell. The 11,520 cases on the two backends test the list, unshifted energies and signed forces exactly on and to either side of the cutoff.
* A second set of 4,032 comparisons on the two backends exercises noninteger cell lengths, including translations along three lattice vectors by as many as 50,023,078,804 cells. A fixed-point reference uses signed 128-bit integers in units of 2⁻⁶⁰ Å to represent the input doubles exactly. It rounds the displacement once after cancelling the integer lattice translation. Include the two adjacent doubles and both atom orders at both physical and buffered boundaries. Require exact opposite forces for the two atoms. In particular, 0.01 and 31.51 Å in a 40 Å cell give a distance of 8.499999999999998 Å from the stored inputs. Rounding the position difference before subtracting 40 gives 8.5 Å and would miss the interaction.
* [NEP4 tests](../tests/nep.rs) use a separate direct [NEP_CPU build](https://github.com/brucefan1983/NEP_CPU/tree/9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa) on all 16 supplied systems and a synthetic degree-eight case. Compare every force and all nine W entries with one and four workers. Six optional models use additional distorted crystals. Two supplied 89-element files have identical weights. Count these as distinct configurations. The tolerance accounts for basis conventions, nonlinear layers, high-order contractions, cancellation and sums over up to 2,418 atoms. Check the actual fitted potential, independent of any energy or force labels stored in XYZ metadata.
* Compare AVX-512 radial projections in both orientations and angular values and derivatives against scalar fused accumulation for all 1,024 channel and basis dimension pairs. Require exact agreement after the same ordered multiply-adds, including masked lanes. Check the underlying vector basis separately against trigonometric identities. Compare 513 sets of grouped neighbor rows before and after compaction, including coincident and overlapping buffers. A moving icosahedral test brings entire inactive packets into and out of range without rebuilding, with radial, angular and ZBL support each outermost in turn.
* [Shape tests](../tests/shapes.rs) cover all 64 switch subsets, irregular tails, maximum descriptor and hidden widths, angular support beyond the radial cutoff, rotations, independent lattice translations and replicated supercells. The synthetic fit exercises a missing species, unequal cutoffs, neighbor counts exceeding both hints and repulsive forces above 60 eV/Å. A separate zero-network test isolates the inner and outer ZBL switch, including repulsion beyond the descriptor cutoff.
* The [reverse projection test](../src/nep/wide/tests.rs) compares with direct scalar sums for all 32 channel counts and eight maximum degrees. It includes a nonzero radial input, every harmonic derivative and unused weight rows filled with NaNs. Dyadic inputs keep the comparison exact even if the addition order changes.
* Check every pair of nonempty eight-bit masks disjoint after reversal (6,050 possibilities) for an exact inverse. On the [O–Y–Si tests](../tests/nep.rs), compare forces, energy and all nine virials at the same positions with new Portable zero-skin lists. A reused list of 17 triangles changes angular occupancy at a tilted face. An icosahedral shell includes active radial contributions in lanes shared by two angular projections and an intervening radial-only group. In the latter test five neighbors enter angular support and end the merge. Check profile counts at both endpoints as well as derivatives by finite differences.
* [Short angular tiles](../src/nep/wide/tests.rs) compare sharing across eight sites with computing the same channels one site at a time. Use 0–7 neighbor packets in the eight lanes, either all eligible optional terms or none, and all 12 widths with remainders 1–3 among 1–32 channels. The 192 combinations over eight degrees require equal finite descriptors and moment derivatives with small dyadic inputs. Unused initial values include NaNs to catch reads of stale data.
* Compare complete site batches and tails on 512 synthetic networks, varying angular degree 1–8, channels 1–32 and optional terms. Another 24 cases mix ordinary bonds, separations down to 10⁻³⁰⁰ Å and a distant replica in five triangles and a dimer. Rotate the site order to vary which SIMD lanes need contact recovery. Across backends allow 2e−11 eV absolute for energy and 2e−10 for forces and virial, plus 1e−11 relative for different summation orders.
* [Central differences](../tests/common/mod.rs) use h = 2e−6 Å for coordinates and 2e−6 for strain. For W[a,b] add ±h times component a to component b in **both** positions and lattice vectors and negate the energy derivative. Test all nine entries. The pair force tolerances are 4e−8 absolute and relative, and 3e−7 for the stiff synthetic NEP fit. W uses triple the absolute floor. These allow both O(h²) truncation and the O(machine epsilon × |U| / h) subtraction error amplified by the fit. Check the discontinuous pair cutoff directly. At the ZBL switch a piecewise second derivative gives a larger O(h) error and the 1e−6 Å stencil uses 3e−5 absolute plus 1e−7 relative.
* A simultaneous affine strain and independent displacement of every atom checks the work from forces and virial on the supplied C, FeC set 5, NiBN and YC fits. Use three displacement fields, both backends and three workers. The nearest cutoff is over 5e−5 Å from a neighbor distance, while the perturbations change any relevant distance by less than 1.4e−5 Å. At h = 2e−6 the maximum absolute difference was 2.19e−7 eV or less. Allow 3e−6 eV plus 3e−9 relative for subtracting total energies of order 10³ eV.

Across the 23 static NEP configurations the largest absolute differences from the independent evaluator were as follows. Each column gives its own maximum over configurations, components and team sizes, rounded up.

| Backend | U (eV) | W (eV) | F (eV/Å) |
| --- | ---: | ---: | ---: |
| Portable | 3.42e−12 | 2.54e−11 | 7.30e−12 |
| AVX-512 | 3.42e−12 | 2.71e−11 | 7.29e−12 |

See the [fixtures and regeneration commands](../tests/fixtures/README.md) for all external references. Regenerated the six LAMMPS cases, the angular model, 23 NEP force references and three NEP trajectories in a separate directory. All compared byte for byte with the fixtures used for testing. C++ and Python are optional standalone validation tools. Cargo never downloads or links these tools.

### Image identities under shear

An [independent enumeration](../src/neighbors/reduced.rs) starts with orthogonal periods of lengths 3k, 4k and 5k, rotated away from the Cartesian axes. Apply an integer shear and optionally reverse handedness. Independently translate individual atoms by up to 2³⁶ original cells. Undo the supplied translations in integer units of 2⁻⁵⁴ Å and enumerate the 5 × 5 × 5 surrounding indices in the **orthogonal** basis. The shortest period rules out indices outside this cube. Transform each accepted index into the input basis by the exact inverse shear. The radius is 5k or 4k with the skin changed by one representable value in either direction, so the set includes self-image ties.

The longer check compares the exact sets before and after compaction for 120 cells, 9–17 atoms each, on half lists, variable-radius full lists and uniform full lists with AVX-512 grouping when available. Run it with

```sh
RMD_IMAGE_SWEEP=1 cargo test --offline --locked --release --lib exact_image_sets_under_integer_shear
```

### Distant periodic replicas

Compare [AVX-512 and scalar binning](../src/neighbors/tests.rs) on 2,058 inputs covering six lattice shapes, seven translation scales up to 10¹¹ and 1–49 atoms. Require identical wrapped coordinates, bins, image identities, contact sets and edges. Compare more than 30,000 restored centers against the multiword translation as well.

The [translation tests](../tests/translated.rs) shift 18 atoms independently by millions of lattice vectors. For each of five consecutive states, recover equivalent nearby positions in units of 2⁻⁵⁶ Å using signed integers. Compare U, every F and all nine W entries using the pair and NEP tolerances above. Both axis-aligned and tilted boxes are short enough for multiple images. Use one and three workers and all four potential families, including a C–C bond in the ZBL switching range. Require the original list to be reused. Checking the stored positions at each step avoids attributing the drift's finite resolution at large coordinates to a force error. Before correcting image positions all eight tests failed, with energy differences up to 5.41e−8 eV.

Use the extended checks below to mix nearby owners with translations up to 2⁴³ cells. The total on both backends is 38 offset patterns × 3 lattice matrices × 2 worker counts × 5 frames × 4 laws × 2 backends = 9,120 comparisons. The second test uses 2,000 Ar atoms and 33 workers to check exclusive AVX-512 pair rows at two skins. Forces and velocities must be bitwise equal to the one-worker run. The ordinary test uses 500 atoms and five workers. The same switch runs a 33-worker rebuild test. Alternate dense cells, one nearly coincident pair, and an empty two-atom list. Require a switch between serial and parallel search, and compare the entire edge order, row boundaries, contact list and recovered separations to serial construction.

```sh
RMD_TRANSLATION_SWEEP=1 cargo test --offline --locked --release --test translated
RMD_MANY_WORKERS=1 cargo test --offline --locked --release --test pairs exclusive_force_rows
RMD_MANY_WORKERS=1 cargo test --offline --locked --release --lib alternating_serial
```

### Exact endpoints and degenerate contacts

[Boundary regressions](../tests/boundaries.rs) compare the **stored binary64 values**. Rounding the squared norms or wrapping atoms separately before testing equality can change a discontinuous answer. All 18 initial backend-specific reproductions failed before the fixes. Linking the expanded test file against the original `16d1018` library reproduced failures in all 32 cases. Both backends now pass, including the adjacent binary64 numbers on either side of each boundary.

| Decision | Regression | Required result |
| --- | --- | --- |
| Drift exceeds half the skin | Two moving Ar, also with six stationary atoms, dt = 1 fs, 0.9 Å skin | Rebuild before the second force evaluation. Identical state and sample to zero skin, U = −0.320336594278575 eV within 2e−15, Fₓ(A) = 1.151406017337804 eV/Å within 5e−15. |
| Physical sphere is open | (3k, 4k, 0), k = 1000000002/2³⁰, cutoff 5k | Zero U, F and W exactly for LJ and Morse. |
| List sphere is closed | k = 1000000018/2³⁰, cutoff 5k − 0.5, 0.5 Å skin | Pair present in the list and physically inactive. |
| Two cells of separation | 31 and 10.8 Å in a 10.1 Å cell, both orders | Reject the exact collision before evaluating LJ, Morse, NEP4 or NEP4+ZBL. Accept the distinct neighbors on both sides. |

Additional cases reach an overlap during reuse, cross faces without rebuilding and preserve the low bits of cutoff + skin. A reused sparse list test moves the second endpoint from outside to the exact physical cutoff and its two adjacent binary64 neighbors. Check LJ and Morse with an 18-atom system and four workers. Require a single list build, exactly zero contributions at and beyond cutoff and equal and opposite forces on the inner side. A separate integer oracle enumerates images in tilted cells, including self replicas. Mixed packets with 8–17 sites and one or three workers use 2⁻⁵² Å units for both strict and inclusive thresholds. The tests check entry counts, forces, energies and virials, exercising full vectors and scalar tails together. The few-ULP absolute tolerances on the moving dimer allow for force-law evaluation order. List membership, overlap and rebuild decisions have no tolerance.

A second fixed-point oracle draws decimal tilted cells of both handednesses and exact integer translations up to 10¹² cells. The local position compensates for rounding of the distant one, then moves one ULP each way. A 2⁻⁵⁷ Å integer grid resolves the residual and the squared distance even if binary64 subtraction of the two positions cannot. Both directions, both pair laws, exact contacts, three Pythagorean directions and two skins at the list boundary passed 491,520 checks on the two backends. Half used two atoms. The other half used 8–17 atoms, covering complete SIMD blocks and every tail. Run the longer variant with

```sh
RMD_ENDPOINT_SWEEP=1 cargo test --offline --locked --release --test boundaries tilted_cut -- --nocapture
```

The [public wrapping regressions](../tests/wrapping.rs) include signed diagonal cells, the 10.1 Å period, nonorthogonal faces and a case where a 2⁻¹⁰⁷⁶ term decides which cell contains the point. An independent signed integer inverse determines the half-open cell and residual coordinates on a 2⁻⁵⁶ grid before rescaling. Run the longer check for 43,470 comparisons, including both orientations, all three face normals, positive and negative translations through 2⁴¹ cells and power-of-two scales from 2⁻³⁰⁰ to 2³⁰⁰.

```sh
RMD_WRAP_SWEEP=1 cargo test --offline --locked --release --test wrapping
```

Run `python3 tools/check_images.py` from the repository root for the [nearest-image reference](../tools/check_images.py). Both this check and the arithmetic checker build the locked release library offline. On Rust 1.89.0 and 1.100.1 the public `Cell::nearest_displacement` matched all 9,240 diagonal and 12,000 tilted cases. Diagonal tests include half periods and their adjacent representable points across billions of cells. For the tilted inputs, diagonal magnitudes are at least 10 Å and off-diagonal magnitudes at most 1.2 Å. This bounds the smallest singular value above 7 Å. Enumerate every offset that can beat or tie a known image, sum exact integer squares over a common denominator and round only the resulting components. Accept any equally short image. This sweep included 89 tilted ties.

For a separate arithmetic check, run `python3 tools/check_exact.py --cases 600000`. The [Python reference](../tools/check_exact.py) converts each double to an integer in units of 2⁻¹⁰⁷⁴ Å and uses arbitrary precision for lattice products, squared norms, threshold comparisons, sums and all three cell-face signs. The reference forms determinants from a point translated along **all three** axes, whereas the Rust test only needs one face index. A standalone Rust executable checks the production predicates and final rounded values. Seed 72134 passed 600,000 cases, including 133,336 exactly on the sphere. These cover extreme exponents, subnormals, cancellation between image products that individually overflow binary64, and both directions of ties to even. This tests the arithmetic in isolation. Some inputs would be inadmissible cells in a simulation.

Run `python3 tools/check_exact.py --cases 0 --translations 240000` for additional lattice cancellations. For each column, add one, two or three signed products to the nearest binary64 value of their negated sum. Compare the rounded result and its exact difference from a second atom placed at that value. Vary image widths from one to 53 bits, including products that span 123–125 bits when aligned to a common exponent. With seed 72134, 106,918 cases had an exact collision and 133,082 had a nonzero residual. Require all classifications and resulting binary64 coordinates to match the independent integers. A second seed passed 80,000 additional checks, including 26,790 exact ties. Reproduce with `python3 tools/check_exact.py --cases 40000 --translations 40000 --seed 328198`.

For the tilted-cell translation grid, run `python3 tools/check_exact.py --cases 0 --grids 600000`. Vary the nine lattice entries, including zeros and exponent differences near the supported limit, exact and near cancellations, signed image counts up to 53 bits wide and coordinates on either side of the alignment window. Seed 72134 exercised 415,130 shared-grid translations and 184,870 fallbacks. All 600,000 matched the integer oracle, including 267,530 exact coincidences. A separate [unit test](../src/exact.rs) requires bitwise agreement with the 34-word accumulator at extreme exponents and the grid boundaries.

At `644d061` all four arithmetic commands above also compared each bit of the displacement computed without a squared norm. All 1,520,000 cases passed on Rust 1.100.1. On 1.89.0, `python3 tools/check_exact.py --cases 60000 --grids 10000 --translations 10000` passed another 80,000 checks. The [spatial tests](../tests/native_spatial.rs) include two targets across a full packet boundary, self-exclusion and a partial tail in diagonal and tilted cells. The test moves one target a full period and checks that a hit on it survives a borderline miss on the other.

Full simulations also check what happens when all squared displacements underflow to zero or two rounded maxima coincide at 1 Å. Move the faster atom between a SIMD block and the scalar tail. For skins of zero through twelve subnormal units, the first displacement strictly over half the skin must rebuild. For the unit-distance tie, a perpendicular component of 2⁻¹⁰⁷⁴ Å decides both displacement and periodic list membership.

An exact nonzero difference can have a subnormal or zero rounded **square**. Very short bond tests include zero-strength LJ and Morse, a finite LJ force with an overflowing U′/r, a Morse dimer and an NEP dimer down to the smallest positive spacing. For an angular environment with a third atom, rotate the tiny bond through a finite angle and compare virtual work with the energy derivative down to 10⁻³⁰⁰ Å. These cases test numerical behavior outside the training domain. They imply no physical accuracy of a fitted model at these distances.

[List tests](../src/neighbors/tests.rs) compare flat edges with ordered rows over worker subranges, with shared and private images. Grow and shrink a local cluster through the switch at four edges per nonempty row on Portable and two on AVX-512. Include empty assignments, alternate which atoms occupy the rows and poison packed coordinates to check every buffered endpoint on refresh.

In a tilted cell with one 9.5 Å period, permute 2–17 dimers among 64 atoms. Two images of the same neighbor can fall inside 5 Å. One begins exactly at the physical cutoff, then enters as the center crosses a face. Heavy masses keep the velocities exactly representable. Compare positions, forces, energy and all nine virials to free translation with an exhaustive 125-image sum at eleven frames. On both backends use one and eight workers and skins 0 and 0.25 Å. Check every build count, including reuse at exactly half the skin, and repeat without sampling.

[Additional pair tests](../tests/pairs.rs) put nine or 56 dimers among 180 atoms in a tilted box. During reuse one reaches a periodic contact or almost-contact after moving exactly half the skin. Other dimers enter or reach the physical cutoff. Verify all forces and virial entries to 2e−14 relative plus two smallest subnormal increments for the virial. This allows for the pair law, rounding the products and reducing the two orientations. With Morse depth 10³⁰⁴ eV, α = 1 Å⁻¹, r₀ = 3 Å and separation 2⁻¹⁰⁷⁴ Å, the correct virial is 3.7879346727184e−17 eV. The previous AVX-512 recovery path returned zero. Also require exact energies for isolated dimers with subnormal half well depths. Repeat with a chain of inactive buffered pairs so the endpoints of the active dimer go to separate AVX-512 workers. Compare all forces and observations exactly. These extreme inputs probe arithmetic only.

For [universal ZBL](../tests/nep.rs), give a carbon pair exactly two tilted
lattice vectors of separation plus a gap (0, ±3a, −4a), for a = 2⁻⁶²,
2⁻²⁵⁵ or 2⁻⁵⁰⁷ Å. The four screening weights sum to one. At these radii
the correction is below unit roundoff. For unit direction u and
C = 36 × 14.399645 eV Å, compare rU, r²F on the first atom and rW with
C, −Cu and C u ⊗ u. Both backends meet 5e−14 relative tolerance,
including exact zeros, even for forces above 10³⁰⁶ eV/Å. Scaling removes
the singular powers so the tolerance covers just the floating-point
products and sums.

## Elementary functions

The [scalar tests](../src/math.rs) compare the cutoff at 1,000,001 points in [0,1] with the standard cosine and sine. Check portable tanh at 2,000,001 points in [−25,25], both sides of each range reduction boundary, and throughout the binary64 exponent range. Require absolute error below 5e−16 and relative error no more than five machine epsilons. The [vector tests](../src/avx512.rs) check 2,000,001 points for cutoff and derivative and tanh on [−50,50], then 1,460,000 exponential inputs from −750 to 709.999 in increments of 0.001. Apply the same range boundary, exponent and relative-error checks to AVX-512 tanh. Cutoff derivatives are with respect to normalized distance.

| Function | Observed maximum error | Test bound |
| --- | ---: | ---: |
| Scalar cutoff | 2.23e−16 | 6e−16 |
| Scalar derivative | 8.61e−16 | 2e−15 |
| Portable tanh | 2.23e−16 | 5e−16 |
| AVX-512 cutoff | 2.23e−16 | 4e−16 |
| AVX-512 derivative | 7.78e−16 | 8e−16 |
| AVX-512 tanh | 3.34e−16 | 5e−16 |
| AVX-512 exp | 2 ULP | 3 ULP |

For both activations, reduce exp(−2|x|) to 2ⁿ exp(r) with |r| < 0.347. Use P(r)/P(−r) with P(r) = Σⱼ binom(6,j) (12−j)! rʲ/6!, j = 0,…,6. Integrating by parts gives

```text
exp(r) P(−r) − P(r) = r¹³ / 6! ∫₀¹ exp(rt) t⁶ (1−t)⁶ dt.
```

Since P(−r) > 549,000 the approximation error before rounding is at most 0.347¹³ exp(0.347) 6! / (13! × 549,000) < 3.2e−19. Fold P(−r) into the division for tanh. When n = 0, form the difference as twice the negative odd part to preserve very small inputs.

The [small-activation test](../tests/nep.rs) uses nine C dimers with a one-neuron network. With q the radial descriptor and c = 2⁴⁰, 2⁶⁰, 2³⁰⁰ or 2¹⁰²³, the site energy c tanh(q/c) agrees with q up to O(1/c²). Check the total energy, virial and force against the analytic cosine cutoff. Directly evaluating 1 − exp(−2|x|) lost 1.98e−4 eV even at the smallest c tested. The absolute activation tolerance alone would not have caught this.

An independent check against MPFR at 160 bits used 1,048,576 values, split equally between [−20,20], random finite bit patterns, neighborhoods of half-integer range reductions and [−1,1]. Maximum relative errors were 8.09e−16 on portable CPU and 4.30e−16 on AVX-512. To repeat the extended vector check against the standard library on 50 million inputs spaced 10⁻⁶ apart, use

```sh
RMD_MATH_SWEEP=1 cargo test --offline --locked --release --lib vector_math_accuracy -- --nocapture
```

The generated harmonics also satisfy the addition theorem. Independent differences for all 80 nonconstant components including polar directions gave maximum distance-scaled derivative error below 2e−10 (limit 1e−8).

## Dynamics

* [LAMMPS tests](../tests/lammps.rs) use serial [LAMMPS 9c5ab44](https://github.com/lammps/lammps/tree/9c5ab448c78a14fd534619622162ba418d6a1fb1) on 48 Ar in an orthorhombic LJ cell and a triclinic Morse cell. The 8.5 Å radius includes multiple images. Compare every step's U, K, six independent W entries and thermostat contribution over 64 fs, and all final unwrapped positions, velocities and forces. At 1 fs in NVE, the largest energy or virial difference was below 1.4e−14 eV and final force differences below 5e−15 eV/Å. The absolute limits are 1e−12 for U, W, positions and forces, 5e−14 for K and 1e−14 for velocities.
* LAMMPS NVT uses 256 substeps per chain half-step. Both implementations split the physical and thermostat evolution, with different integrators for the same four-link chain. At 1 fs the limits for U, K, W and the additional bath energy are 7e−10, 3e−8, 3e−9 and 3e−7 eV. Final positions, velocities and forces have absolute limits 4e−10, 2e−10 and 2e−10. The largest observed bath discrepancy fell from 8.82e−10 to 9.47e−11 eV at half timestep. A fourth-order chain step suggests a factor of 16 at fixed duration. Require each maximum to fall to at most 15% plus a 2e−13 numerical floor to allow for reference substeps and roundoff. An independent ideal-gas RK4 chain integration gave maximum temperature error 4.90e−10 K (limit 2e−5 K).
* A separate staggered-velocity Python integrator calls NEP_CPU at every configuration for C (40 × 0.5 fs), FeC set 5 (24 × 0.5 fs) and the repulsive synthetic case (32 × 0.1 fs). Check every K, U, W and final state with one and five workers. The largest absolute differences were 7.82e−14, 3.87e−12 and 4.08e−12 eV for K, U and W and 1.48e−12 eV/Å for the final forces. Moving NiBN, YC and carbon environments also agree with fresh portable zero-skin lists at checkpoints. Short trajectories are compared directly. On long, chaotic trajectories the tests use conservation or distributions.
* For smooth dimer dynamics over 20,000 steps require physical NVE or extended NHC energy excursions below 2e−7 eV. In a separate 108-atom crystal test, many pairs cross a 6.7 Å cutoff. The energy diagnostic subtracts the change in the count of interacting pairs times U(rᶜ⁻). At 1 fs, 600 fs of LJ gave a raw 0.245 eV excursion and a residual of 1.51e−5 eV. For Morse the values were 0.0876 and 1.84e−5 eV. Require the residual below 5e−5 eV and 0.1% of the raw excursion, decreasing at half timestep. A force discontinuity precludes assuming quadratic convergence there. The engine always reports the unshifted energy.
* On the unrelaxed 217-atom FeC set 5 cluster over 256 fs, maximum NVE deviations at 1, 0.5 and 0.25 fs were 0.15545, 0.03898 and 0.00975 eV. Halving dt gave the expected factor of four. The test bounds excursions relative to peak kinetic energy, checks the second half for growth and limits momentum error to 5e−10 amu Å/fs. Only the finer two steps meet 0.5 meV/atom here. Choose the production timestep according to the required accuracy.

At `cdbec3b` we also integrated all 16 supplied NEP inputs for 100 fs using two independent Verlet loops. Across 128 Rust runs, final kinetic energy agreed with the serial [NEP_CPU loop](../tools/nep_reference.cpp) within 8.45e−12 eV including output rounding. The largest difference was on FeCH. The limit in [the reference comparison](../tools/benchmark.py) is 1e−10 eV. The external loop rebuilds at every step.

To repeat, use the [frame reference](#forces-on-the-thermal-diagnostic-trajectories) and the [benchmark binary](RESULTS.md). Use a new filename for each initial snapshot. Compare the second number printed by the reference with the CSV field `final_kinetic`. Repeat the Rust run on both backends with one and eight workers and skins 0 and 0.6 Å, starting from the same velocities in each case.

```sh
RMD_INITIAL_XYZ=target/initial-FeCH.xyz target/release/rmd-bench nep:FeCH portable 1 50 1 50 nve:300 0 full:1
OMP_NUM_THREADS=1 target/reference/nep_reference assets/nep/FeCH/nep.txt target/initial-FeCH.xyz --time 50
```

### Independent integration from step zero

[check_integrators.py](../tools/check_integrators.py) exports the initialized
positions, velocities and masses before warmup. The [NEP_CPU loop](../tools/nep_reference.cpp)
or a serial [LAMMPS run](../tools/lammps_reference.py) advances this state
independently for 100 steps of 1 fs in NVE. For triclinic LAMMPS inputs
the positions and velocities undergo the same rotation. The check compares
the final total kinetic energy using the existing 1e−10 eV absolute limit
in [benchmark.py](../tools/benchmark.py). Time measurements in these
diagnostic files play no role in the performance tables.

Each system uses seed 4815, two skins (0 and 0.6 Å) and two output
schedules (full observations every step and no observations). The four
initial snapshots must match by SHA-256 on that backend. A zero skin
must rebuild on all 50 steps after the first 50. For pairs it tests LJ
and Morse on 48, 108 and 500 Ar atoms at 35 K in both cell shapes.
For NEP it checks every directory under the selected corpus's `nep`
directory, starting at 300 K. This includes the five public examples
or all 16 supplied inputs.

Build the [NEP_CPU driver](../tests/fixtures/README.md#nep4) and the
[serial LAMMPS executable](../tests/fixtures/README.md#pair-trajectories-and-four-link-chains)
from the pinned sources. Build the release executables you want to test. Use a new directory for the raw coordinates, CSVs
and external outputs. These commands exercise the public cases.

```bash
out=$(mktemp -d target/integrators.XXXXXXXX)
for cpu in portable avx512; do
    python3 -B tools/check_integrators.py --backend "$cpu" "$out/$cpu" > "$out/$cpu.csv"
done
python3 -B tools/check_integrators.py --backend cuda --devices 0 "$out/cuda" > "$out/cuda.csv"
```

Use `--inputs assets` for the supplied set. Use `--bench`, `--reference`
and `--lmp` to point to a different release benchmark, NEP_CPU driver
or serial LAMMPS executable. CPU-only runs need the two independent
reference programs and a CPU release benchmark. The CUDA path checks
that the selected ordinals and active device count match in every
result. Missing inputs, reference failures and failed simulations
stop the check.

### Forces on the thermal diagnostic trajectories

[The moving-frame validator](../tools/check_frames.rs) uses the FeC set 5 benchmark temperatures, seed, eight workers, dt, τ, skin and segment lengths. For each backend and temperature it compares the end state and forces of a 1,000 + 4,000 step run sampling energy every 100 steps with a replay advancing the second segment one step at a time with full output. These must agree exactly with 5,001 force evaluations each. For the measured segment NEP_CPU evaluates the same stored positions at every natural list build and its successor, every 37th step, and at the end. Apply the static NEP tolerances to each energy, virial and force component at these positions. This is separate from the timed benchmark.

At `cdbec3b` all 2,590 selected configurations passed (1,100 rebuilds, 1,490 reuses). Maximum errors were below 3.64e−12 eV in U, 5.35e−12 eV in W and 1.53e−12 eV/Å in F. At 1,300 K the two trajectories have different rebuild histories, with 399 builds on Portable and 403 on AVX-512. Both built 149 times at 300 K.

After building the [standalone NEP_CPU oracle](../tools/reference.sh), run

```sh
cargo build --offline --locked --release --lib
rustc --edition 2024 -O tools/check_frames.rs --extern rusty_md=target/release/librusty_md.rlib -o target/check-frames
OMP_NUM_THREADS=1 target/check-frames
RMD_FRAME_SWEEP=1 OMP_NUM_THREADS=1 target/check-frames
```

The `RMD_FRAME_SWEEP` command checks **every** step in the 4,000-step measured interval. All 16,000 frames passed. These are maximum absolute errors over both backends and both temperatures, comparing the Rust result and NEP_CPU at identical positions.

| Steps | Frames | U (eV) | W (eV) | F (eV/Å) |
| --- | ---: | ---: | ---: | ---: |
| Rebuild | 1,100 | 3.183e−12 | 4.533e−12 | 1.522e−12 |
| Reuse | 14,900 | 4.320e−12 | 5.450e−12 | 1.572e−12 |

For the general replay options below, setting `RMD_FRAME_SWEEP` also includes the initial positions and every warmup step. The checker requires finite numbers on both sides. Set `RMD_REFERENCE_PEAKS=1` to print the reference value and allowed error to standard error whenever a new peak needs the relative part of the tolerance. Each completed comparison then reports the number of components checked and the maximum fraction of the allowed error for energy, virial and force, in that order. The fraction is `abs(computed − reference) / (atol + rtol × abs(reference))`, evaluated separately for each component. The component with the largest absolute error can have a smaller fraction than another component. The machine-readable summary on standard output stays unchanged.

### Replay benchmark configurations

The same program accepts `--study [--dt FS] [--output MODE] MODEL TILE ENSEMBLE SKIN WORKERS WARMUP STEPS [PARAMS]`. The timestep defaults to 1 fs. Use seed 4815 for thermalization and 507 for SVR. The force-free gas uses equal x velocities, exactly as in the benchmark. Replay each path once with the benchmark observation schedule and again in one-step segments with full sampling. The default `--output 100` samples energy every 100 steps. Output tests also use `0`, `1` and `full:1`. Compare the final systems and forces exactly, check list history and assignment size, and require one new force evaluation per step. On the second path compare U, all nine components of W and every force at steps 0 and 1, every rebuild, every 25th step and the final step. Include the warmup in the comparison.

For Ar use the [LAMMPS frame helper](../tools/lammps_frame.py) with the serial build from the [pair reference instructions](../tests/fixtures/README.md#pair-trajectories-and-four-link-chains). Keep the original Cartesian frame. For each lattice vector a take a normal n to the other two, oriented so n·a > 0. For a neighbor within cutoff R the projection n·r must lie between the smallest and largest projections of the centers extended at each end by R |n|. Translating an atom by i a + j b + k c adds i (n·a) to this projection. On an integer grid representing all input doubles exactly, floor R |n| with an integer square root and compute both integer bounds for i. The three bounds give a finite box of candidate images of each atom. Only the final Cartesian coordinates of these extra replicas are rounded.

Run LAMMPS with fixed nonperiodic boundaries around these points and exclude interactions between two added replicas. On the original atoms, sum [pair energies](https://docs.lammps.org/compute_pe_atom.html) and negate the sum of [pair stress tensors](https://docs.lammps.org/compute_stress_atom.html) using `math.fsum`. Two original endpoints contribute one half each. For an added image, its reverse supplies the other half, including for self images. Compare the total energy and tensor and each original force with the direct pair tolerances. Use the exact boundary tests above for cases where rounding a replica itself could change membership.

Two numerical issues motivated this procedure. In the 923-atom LJ cluster, summing absolute positions times forces lost precision. At step 1,701 a 90-digit independent pair sum gave W[x,z] = 0.25580694041490914 eV. The Rust error was 3.95e−15 eV, and the original LAMMPS pressure route differed by 6.37e−13 eV. Direct pair virials fixed that cancellation. In a replicated tilted cluster, rotating the coordinates for LAMMPS still introduced a 5.69e−13 eV error in W[x,y] at step 850. The explicit Cartesian method reduced the two errors to 9.95e−16 and 4.65e−16 eV. The Rust comparison limits stayed unchanged.

Run `python3 tools/check_lammps.py` to check the helper itself. The [70-digit reference](../tools/check_lammps.py) enumerates a cube of translations bounded by diagonal dominance, including multiple images, self images, both cell orientations and a large common translation. The largest absolute difference across 12 frames was 1.18e−16.

For NEP pass the standalone NEP_CPU executable. For example, after preparing the dilute inputs with `python3 tools/dilute.py`, use

```sh
target/check-frames tools/lammps_frame.py --study lj:dilute/encounters 1x1x1 nve:120 0.6 8 50 3000
OMP_NUM_THREADS=1 target/check-frames target/reference/nep_reference --study nep:FeC_set_5 1x1x1 nhc:300:100 0.6 8 100 200
```

The 648-atom encounter case starts with no buffered neighbors. Run the same command with `morse:dilute/encounters` too. Both laws built the list 55 times after warmup. The final portable half lists had 377 and 376 entries respectively, and the full AVX-512 lists had twice as many.

#### Current replay at `cdbec3b`

We checked **5,349,654 states across 1,980 settings**. Each path includes the initial configuration, every warmup step and every timed step. All energies, force components and virial entries passed the [componentwise tolerances](#forces-and-geometry). Each replay matched its [timed trajectory](trajectories.csv) in final active force workers, rebuilds during measurement, final entry count and printed kinetic energy. The 510 reserved settings account for 1,335,300 of these states. See the [reproduction commands](RESULTS.md#reproduce-the-numerical-checks).

The table gives maximum absolute differences. Use the mixed absolute and relative limits per component. The comparison uses LAMMPS for pair forces, NEP_CPU for fitted potentials and the [supplementary reference builds](#short-rows-large-layers-and-close-contacts) for the corresponding model variants. The gas has an empty list. Its energy, forces and virial vanish exactly. Separately, we compared all small-group and mixture states with two additional builds and investigated [three differences in stock NEP_CPU](#close-contacts-after-the-geometry-changes).

| Inputs | Settings | States | U (eV) | W (eV) | Force (eV/Å) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Interacting pair models | 994 | 4,167,054 | 6.338e−12 | 7.368e−12 | 2.220e−14 |
| Force-free gas | 20 | 401,620 | 0 | 0 | 0 |
| NEP | 966 | 780,980 | 8.367e−11 | 1.598e−9 | 1.346e−9 |

We repeated all initial-state comparisons with an [independent integer image search](#cross-check-without-known-translations), using 90-digit arithmetic for pair interactions. The 1,014 pair and gas settings gave maximum discrepancies of 6.338e−12 eV, 7.375e−12 eV and 3.731e−15 eV/Å. The 966 NEP settings gave 8.004e−11 eV, 1.010e−10 eV and 1.682e−11 eV/Å. All passed.

The six new geometries in the performance study account for 62,736 states on 36 paths here. At `16d1018`, `d37b91a` and `9a56ddd` the same inputs also passed all 188,208 frame comparisons across the three builds. All 885,498 [translated states](#historical-translation-errors) passed on the current engine.

#### Previous replay at `9a56ddd`

At `9a56ddd`, the [frame checker](../tools/check_holdouts.py) verified **every frame on 1,314 paths** against independent reference codes. These 4,546,364 states include the initial positions, warmup and every measured step. The 930 [primary paths](STUDY.md#reproduction) account for 3,593,180 states, including 1,272,564 on the 474 held-out paths. Another 384 occupancy paths add 953,184 states. The table gives maximum absolute errors over 3,936,016 comparisons with LAMMPS and 610,348 with NEP_CPU. The force-free thermostat tests used LJ in both codes and gave exact zeros.

Each path reproduced the printed final kinetic energy, final active force worker count, buffered entry count and timed rebuild count. For the occupancy settings these values agreed across the ordinary binary and all 12 shuffled layouts. The count includes the 464,211 states in the first pass, which also covered all 16,000 measured FeC steps checked separately above. It excludes other runs on the two older revisions. Recover the first-pass table with `git show b0def9b:docs/VALIDATION.md` and the previous 1,218-path report with `git show 8665cf5:docs/VALIDATION.md`.

| Suite | Reference | Paths | Frames | U (eV) | W (eV) | Force (eV/Å) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First 13 held out | LAMMPS | 60 | 548,060 | 5.315e−12 | 1.833e−12 | 7.383e−15 |
| First 13 held out | NEP_CPU | 70 | 85,570 | 4.547e−11 | 4.528e−11 | 5.673e−12 |
| Next 8 held out | LAMMPS | 32 | 140,032 | 5.471e−13 | 1.599e−13 | 7.161e−15 |
| Next 8 held out | NEP_CPU | 32 | 28,432 | 2.183e−11 | 1.529e−11 | 4.925e−12 |
| New materials | NEP_CPU | 72 | 27,762 | 3.274e−11 | 7.071e−11 | 4.436e−10 |
| New offsets | LAMMPS | 24 | 63,084 | 1.997e−12 | 4.743e−13 | 1.187e−15 |
| Tilted | LAMMPS | 24 | 63,624 | 2.622e−12 | 2.842e−13 | 2.220e−14 |
| Tilted | NEP_CPU | 18 | 15,918 | 5.002e−12 | 1.102e−11 | 4.899e−12 |
| New sparse | LAMMPS | 54 | 216,354 | 3.126e−13 | 2.539e−13 | 2.076e−14 |
| New rings | NEP_CPU | 24 | 24,624 | 1.501e−11 | 4.457e−11 | 2.824e−11 |
| New NEP budgets | NEP_CPU | 64 | 59,104 | 8.004e−11 | 3.034e−11 | 5.151e−12 |
| Translated | LAMMPS | 48 | 140,448 | 3.169e−12 | 3.482e−13 | 2.720e−15 |
| Translated | NEP_CPU | 24 | 14,184 | 4.093e−12 | 4.602e−12 | 1.354e−12 |
| Dilute | LAMMPS | 40 | 122,040 | 2.442e−15 | 9.215e−15 | 5.607e−15 |
| Uneven sites | NEP_CPU | 12 | 4,812 | 9.095e−12 | 7.445e−11 | 2.819e−11 |
| Gas NEP | NEP_CPU | 12 | 18,612 | 3.098e−12 | 8.370e−12 | 1.063e−11 |
| Dimer density | LAMMPS | 144 | 460,944 | 1.599e−14 | 1.077e−14 | 1.110e−16 |
| Dimers and octahedra | LAMMPS | 240 | 492,240 | 2.327e−13 | 4.152e−13 | 1.523e−14 |
| NEP | NEP_CPU | 110 | 197,610 | 8.367e−11 | 4.094e−11 | 1.388e−11 |
| Dimension sweeps | NEP_CPU | 72 | 46,872 | 3.126e−13 | 6.764e−12 | 1.264e−12 |
| FeC diagnostics | NEP_CPU | 4 | 20,004 | 4.093e−12 | 5.475e−12 | 1.475e−12 |
| Output intervals | LAMMPS | 24 | 193,224 | 3.169e−12 | 2.789e−13 | 2.220e−15 |
| Output intervals | NEP_CPU | 12 | 11,412 | 3.638e−12 | 4.640e−12 | 1.284e−12 |
| Thermostats | LAMMPS | 32 | 922,232 | 3.169e−12 | 2.789e−13 | 3.025e−15 |
| Mixed order | NEP_CPU | 16 | 23,416 | 6.730e−11 | 4.357e−11 | 1.212e−11 |
| Dense pairs | LAMMPS | 30 | 561,530 | 6.338e−12 | 7.368e−12 | 3.914e−15 |
| Frequent rebuilds | LAMMPS | 4 | 12,204 | 3.169e−12 | 2.824e−13 | 1.957e−15 |
| Frequent rebuilds | NEP_CPU | 16 | 32,016 | 3.638e−12 | 4.910e−12 | 1.330e−12 |

Generate the optional inputs as in the [timing study](STUDY.md#reproduction), including `python3 tools/dilute.py --sweep`. Build both external programs above. The dimension sweeps also need the source checkout under `target/reference/NEP_CPU` to build a copy with enlarged buffers in a temporary directory. Running the full matrix can take hours. Omit the export to reproduce the first pass on 464,211 states. Adjust `--jobs` to change the number of simultaneous validation processes. Add `--workers N` to select the entries for one worker budget, or use `--suite NAME --workers N` for one suite. The default without either selector checks the first thirteen held-out trajectories with eight workers. Use a summary from the same binaries and floating-point settings with `--compare`. Omit that option to perform the external comparisons without requiring identical trajectory checksums.

Use `--checker PATH` to select a copy of the frame checker linked to a different revision. By default a mismatch stops the individual replay. With `--count-failed`, report the number of frames and individual components outside tolerance for each backend. The check still exits with an error on any discrepancy. Nonfinite values always stop the affected replay immediately.

```bash
revision=9a56ddd
export RMD_FRAME_SWEEP=1
python3 tools/check_holdouts.py --matrix --jobs 4 --compare docs/study.csv "$revision"
for p in 1 8; do
    for suite in density clusters; do
        python3 tools/check_holdouts.py --suite "$suite" --workers "$p" \
            --jobs 4 --compare docs/occupancy.csv "$revision"
    done
done
unset RMD_FRAME_SWEEP
```

For a separate check on the cost and accuracy of undoing periodic translations, run

```sh
python3 tools/translated.py
python3 tools/check_holdouts.py --translated
```

The [generator](../tools/translated.py) moves selected atoms in the 500-atom Ar cells, C and FeC set 5 by integer multiples of the original cell vectors. One case moves only a few atoms. The other cases move six of every seven atoms by up to four or ten million cells along each axis. Ar runs with 0.6 Å skin and again with zero skin. Evaluate each selected frame by undoing the initial translations **on the current stored coordinates** with Python rational arithmetic, rounding once, and passing the result to LAMMPS or NEP_CPU. This preserves drift quantization in the distant trajectory while allowing the reference program to evaluate positions close to its primary cell. The same energy, force and virial tolerances apply.

Use `--workers 1` and `--workers 8` with `--translated` to reproduce the 72 paths in the table. The translated comparison uses the known integer lattice shifts to evaluate the reference in a nearby image. Use `--suite held-tilted` and worker budgets 1, 4 and 8 for the new tilted inputs. For originally diagonal cells we change the basis to a+b, b+c, c, with no change to the set of lattice translations.

#### Cross-check without known translations

The standalone [integer image search](../tools/exact_frame.py) also works without the generator's shift indices. It puts cell, positions and pair cutoff on a common binary grid. Let V be the absolute determinant and c a cofactor vector oriented so its projection onto the corresponding lattice vector is V. Cramer's rule gives an integer image and a residual q in [0, V) along each axis.

For a pair inside the open sphere of radius R, the image coefficient m on each axis must satisfy |qⱼ − qᵢ + mV|² < R² |c|² by Cauchy–Schwarz. Take the integer square root of R² |c|² − 1 to bound the absolute value. Enumerate the product of those three integer intervals, compare squared distances exactly and sum one copy of each interaction at 90 decimal digits. The LJ and Morse oracle uses only Python's standard library. For NEP the same image calculation rounds each rebased position once and sends the frame to NEP_CPU. This is quadratic in the number of atoms for pairs. Use it on individual states and short runs.

The [reference tests](../tools/check_lammps.py) check both sides of the reported cutoffs and overlap and compare the integer method against a 70-digit ordered sum over a cube of images. They include self images, both cell orientations, distinct translations by multiples of 2⁴⁰ and strongly sheared bases for the same lattice. After preparing the [optional inputs](STUDY.md#preparing-the-benchmark-inputs) and building `target/check-frames`, the following commands need no external MD program.

```sh
python3 tools/check_holdouts.py --initial integer --suite held-offsets --workers 8
RMD_FRAME_SWEEP=1 target/check-frames tools/exact_frame.py --study \
    lj:dilute/tilt_Ar_cluster_55_2250171 1x1x1 svr:14:55 0.11 1 0 2
python3 tools/exact_frame.py --primary assets/models/dilute/tilt_Ar_cluster_55_2250171.xyz > target/local.xyz
```

With `--initial default`, the checker uses the usual study references at step zero. With `--initial integer`, it uses the independent image search. Both options skip warmup and integration. The 378 translated settings comprise `translated` and `shifts` with one and eight workers plus `held-tilted` and `held-offsets` with one, four and eight. Both checks passed every starting state at `9a56ddd`. On each historical revision the checks identified the same 122 settings outside tolerance. For example, on `far_C_10000000` with one Portable worker the largest initial force error against the second reference fell from 5.010e−7 to 6.063e−14 eV/Å.

For a full step-zero check, replace `--compare SUMMARY REVISION` with `--initial integer` in the [main replay](#replay-benchmark-configurations) and [supplementary replay](#full-replay-of-the-supplementary-workloads) commands. Use the `in_cell` reference for motifs and mixtures. With these settings all 1,926 initial configurations passed at `9a56ddd`. Each maximum below is an absolute error. Apply the same mixed absolute and relative tolerances as on moving frames.

| Initial-state comparison | Settings | U (eV) | W (eV) | Force (eV/Å) |
| --- | ---: | ---: | ---: | ---: |
| 90-digit pair sums, including the free gas | 996 | 6.338e−12 | 7.375e−12 | 4.523e−15 |
| NEP_CPU with independent image reduction | 930 | 8.004e−11 | 9.777e−11 | 1.681e−11 |

For a separate control, pass the coordinates through `--primary` first and replace only the model XYZ files in a temporary copy. This rounds each local position once before Rust reads it. Check those inputs against the ordinary LAMMPS and NEP_CPU programs directly, without applying the original translations again. All three revisions passed all 378 starting configurations with this change. The initial entry counts were unchanged.

#### Historical translation errors

Replaying **all 885,498 translated states per revision** found 313,583 states outside the study tolerances at both `16d1018` and `d37b91a`, and none at `9a56ddd`. Each historical revision failed on 142 paths. Of those, 122 already failed on the initial configuration. The maximum historical absolute errors were 1.834e−7 eV in U, 6.958e−7 eV in W and 5.759e−7 eV/Å in F. These counts compare each revision's own states with the external double-precision programs.

For both controls, every measured backend and worker count was affected on exactly these one-based cases in [study order](../tools/study.py). The affected cases are 9–12 and 17 in `translated`, 2–4 in `held-tilted`, 1–4 in `held-offsets` and 7–12, 31–36 and 53–60 in `shifts`.

For the other 20 paths on each historical revision, the first discrepancy occurred later. Some individual decisions depended on reference rounding. For example, on one Portable worker at `16d1018`, with `pilot_shift_tilt_34`, the LJ virial discrepancy at step 238 and the Morse force discrepancy at step 1,341 were 1.000044 and 1.000084 times the LAMMPS-based tolerance. Against 90-digit sums the ratios were 0.999851 and 0.998874. The original counts retain both.

To check the path classifications, save all offending states along those 40 paths (110,640 frames including passing states). For each path take the component with the largest **absolute error divided by its tolerance** against LAMMPS. Compare that same computed component against a 90-digit sum at the stored coordinates and recompute the tolerance with the new reference value. All 40 still had a discrepancy. The ranges below are for these selected components.

| Input | Paths across both controls | Error / tolerance against 90-digit sum |
| --- | ---: | ---: |
| `tilt_Ar_cluster_147_19`, Morse | 12 | 2.0027–2.0049 |
| `tilt_Ar_cluster_923_5`, Morse | 12 | 1.0188–1.1013 |
| `pilot_shift_tilt_34`, LJ | 8 | 1.2122–1.2123 |
| `pilot_shift_tilt_34`, Morse | 8 | 1.0115–1.0117 |

There were twelve distinct position and law combinations. At these **same historical positions**, both optimized backends passed every component against the 90-digit sums with one worker. Maximum absolute differences were 2.132e−13 eV in U, 2.367e−13 eV in W and 8.002e−15 eV/Å in F.

Build the current checker against each historical library using the same Rust toolchain as the timing study. Use `--checker target/check-16d1018 --count-failed` or `--checker target/check-d37b91a --count-failed` in the replay commands. Select the corresponding revision with `--compare`. The checker exits with an error when discrepancies are present.

```bash
for rev in 16d1018 d37b91a; do
    work=$(mktemp -d)
    git archive "$rev" Cargo.toml Cargo.lock build.rs src tools | tar -xf - -C "$work"
    cargo build --offline --locked --release --lib --manifest-path "$work/Cargo.toml" --target-dir "$work/out"
    rustc --edition 2024 -O tools/check_frames.rs --extern rusty_md="$work/out/release/librusty_md.rlib" \
        -o "target/check-$rev"
    rm -r -- "$work"
done
```

For example, capture the LJ discrepancies on the sheared pilot cell with the following command. This can leave many XYZ files. The error stream gives the filename, step, zero-based component index, computed value, external reference and tolerance. To obtain the independent values, pass a saved frame as `FRAME` in `python3 tools/exact_frame.py lj:0.01032:3.405:8.5 FRAME target/decimal.txt`. The output order is U, nine row-major virial components and the force triples.

```bash
RMD_FRAME_SWEEP=1 RMD_SAVE_FAILED=1 RMD_IMAGE_LIMIT=34 OMP_NUM_THREADS=1 \
    target/check-16d1018 tools/translated.py --study \
    lj:dilute/pilot_shift_tilt_34 1x1x1 nve:8 0 1 50 2400
```

#### Dimer virial at initialization

The four remaining historical failures per revision all concern one value of Wₓₓ. At step zero of `lj:dilute/duo_2940_8`, 235 dimers lie along x, close to the LJ minimum. Seventy cross a face of the **tilted** cell. Subtracting coordinates near x = 525 Å after wrapping loses low bits of the separation. The resulting errors can accumulate in the same direction.

As a check, sort the stored x coordinates separately for each (y,z). Distinct rows are separated along y or z by at least 25 Å, including periodic images. In a row, only the dimer gaps of about 3.82 Å lie inside 8.5 Å. Even the gap from the last atom to the first in the next cell exceeds 20 Å. With exact rational arithmetic on the binary64 inputs, use q = (σ/Δx)⁶, U = 4εq(q−1), Wₓₓ = 24εq(2q−1) and Fₓ on the left atom = −Wₓₓ/Δx. This gives total Wₓₓ = 0.09105750663014891 eV. All 8,830 numbers agreed with the 90-digit image enumeration to within 3.04e−88.

The allowed error here is 5.455e−13 eV. At one and eight workers the two historical revisions exceeded it by 4.6–7.0% against the 90-digit reference. LAMMPS differed from that reference by 1.9% of the tolerance. The largest initial errors at `9a56ddd` were 4.230e−13 eV on Portable and 3.865e−13 eV on AVX-512. These are aggregate rounding errors. All three builds found 235 unordered pairs.

To isolate the effect of the wrapping direction, add 4 Å to every x coordinate before loading the cell, rounding back to binary64, and compare with the 90-digit result for those new inputs. The error falls below 6.4e−15 eV on all three builds. With a shift of −4 Å the two ends of each of the 70 boundary dimers both translate by 525 Å. At `9a56ddd` Wₓₓ then missed tolerance on **both** backends, with absolute errors of 7.119e−13 eV and 7.117e−13 eV. A shift of −8 Å also failed.

#### Whole groups with a common shift

At `cdbec3b`, a second comparison against [90-digit pair sums](../tools/exact_frame.py) covered **all 8,204 states** on the 2,940-atom dimer input. Both backends passed at one and eight workers. Peak discrepancies were 1.110e−14 eV in U, 5.995e−15 eV in W and 9.021e−17 eV/Å in F. Each trajectory rebuilt 12 times during measurement. We reused an oracle result only after verifying a byte-for-byte identical frame. The following commands recompute each reference.

```bash
for w in 1 8; do
    RMD_FRAME_SWEEP=1 target/check-frames tools/exact_frame.py --study --output 100 \
        lj:dilute/duo_2940_8 1x1x1 nve:8 0.6 "$w" 50 2000
done
```

At `48ec5a1` the same test at x offsets 0, ±4, ±8 and ±16 Å passed at one and eight workers on both backends. Peak absolute Wₓₓ error was 6.314e−15 eV over the 28 initial states. [Original coordinates](ARCHITECTURE.md#geometry-and-pair-interactions) avoid the two rounding errors when a connected group needs no relative lattice shift.

The [layer regression](../tests/pairs.rs) also includes unrelated atoms which need a periodic image or are 12,345 cells away. A separate [square-layer sweep](../tests/translated.rs) uses 12 side lengths (49 to 1,024 horizontal bonds), 21 box lengths, four origins, three law and spacing combinations and two well depths. Transverse bonds lie within the cutoff but have zero x component. Check their count too. The 12,096 backend and geometry combinations passed after the first correction. The preceding `9a56ddd` failed 1,174 and 4,978 checks at the two depth scales.

Repeat with an isolated spectator across the x face and a disconnected dense plane. Every extra bond has zero x extent, so the exact Wₓₓ stays the same. Using the mean list density to decide when to remove translations caused 1,174 and 4,882 additional failures in `48ec5a1`. The current grouping depends on connectivity. All 24,192 checks in the sweep pass, with peak errors below 0.081 and 0.418 times tolerance, respectively. A separate 12,096 with just the spectator also passed. As a smaller exhaustive check, compare with transitive closure on each of the 1,024 possible undirected graphs on four primary slots and one ghost. Test all 32 assignments of two translations for each of two choices of the translation pair.

Reproduce the per-bond reference constants before scaling by the number of horizontal bonds and the depth multiplier. Round the coordinates to binary64 first, including the subtraction that constructs the left endpoint. Then evaluate −rU′(r) with 72 decimal digits.

```python
from decimal import Decimal as D, getcontext

getcontext().prec = 72
for x in [-0.125, -1.4375, -3.5, -4.75]:
    for k, gap in enumerate([3.82, 3.8, 3.821983274493415]):
        r = D(x) - D(x - gap)
        if k == 1:
            z = (D(1.55) * (D(3.8) - r)).exp()
            w = 2 * D(0.0108) * D(1.55) * r * z * (z - 1)
        else:
            q = (D(3.405) / r) ** 6
            w = 24 * D(0.01032) * q * (2*q - 1)
        print(x, gap, float(w))
```

```sh
RMD_TRANSLATION_SWEEP=1 cargo test --offline --locked --release --test translated
cargo test --offline --locked --release --test pairs
cargo test --offline --locked --release --lib cartesian_
cargo test --offline --locked --release --lib shift
```

The [bin tests](../src/neighbors/tests.rs) compare half and directed lists with explicit images at and around the switch between Cartesian and fractional bins, with both signs of the determinant. Check 1,769,418 pairs near bin edges at three origins and three length scales. Eleven moving dimers also enter and leave periodic contact over 720 steps. The test compares energies, forces and virials against the pair law through both changes in list construction.

### Synthetic dimension sweeps

The [optional study inputs](../tools/shape_cases.py) sweep 16 angular channel counts and 20 basis widths using the same carbon geometry and deterministic, nonphysical weights. Two of the highest orders are sensitive to trajectory divergence. At 1 fs, after the 50-step warmup and 600 steps in NVE, the final kinetic energies of the starting and optimized implementations differed by 2.2–9.5% with 29 basis functions and 6.9–7.3% with 32. Both sets of runs count in the performance comparison. At width 32 the AVX-512 runs built the list 47 times at the start revision and 46 at the optimized revision.

To check the underlying forces, use the pinned checkout from the [fixture instructions](../tests/fixtures/README.md#nep4) and run

```sh
python3 tools/shape_cases.py --validate
```

This builds the independent direct NEP_CPU evaluator in a temporary directory, increasing only three fixed array lengths in its header. The maximum basis count increases from 17 to 32, the descriptor capacity from 103 to 104 and the angular capacity from 90 to 96. Do not use the unmodified evaluator for oversized inputs. A separate C++ AddressSanitizer and UndefinedBehaviorSanitizer pass on all 36 initial frames succeeded. For four inputs within the original limits the two reference builds produced byte-identical results.

On each path, check the initial state, step one, every rebuild, and every 25th step through 650 fs. Require identical positions, velocities, forces and build counts with energy every 100 steps and with full output in one-step segments. Each timed setting's final kinetic energy to the printed precision, rebuild count and entry count matched the validator for that revision. Across 3,900 evaluations per baseline and 3,902 at `9a56ddd`, the maximum absolute errors vs NEP_CPU were below 2.56e−13 eV, 6.77e−12 eV for virial and 1.27e−12 eV/Å.

For an all-frame check set `RMD_FRAME_SWEEP=1` when running `python3 tools/shape_cases.py --validate`. Repeating with the validators linked against each library gave 140,616 comparisons (36 shapes × 651 frames × two backends × three revisions). Absolute errors stayed below 3.13e−13 eV for energy, 6.77e−12 eV for virial and 1.27e−12 eV/Å for force. At widths 29 and 32 the largest force-component error across 7,812 frames was 1.116e−12 eV/Å.

In separate timestep checks at `cdbec3b`, peak total energy errors over the first 100 fs at dt = 1, 0.5, 0.25 and 0.125 fs were 0.05645, 0.01420, 0.00356 and 0.00089 meV/atom at width 29. At width 32 the values were 0.12235, 0.03317, 0.00824 and 0.00206. Over the full 650 fs the peak at width 29 increased from 0.19–0.24 to 0.26–0.28 meV/atom on the first halving, then dropped below 0.041 and 0.0085 respectively. Long-time energy error need not decrease monotonically as chaotic trajectories diverge.

### Refining the NVE timestep

The [drift check](../tools/check_drift.rs) reads the NEP model and XYZ in a directory, draws initial velocities with seed 4815 and checks each step for a fixed duration. Pass the temperature in K, a number of base steps and a number of timestep halvings. Each halving doubles the step count to keep the duration fixed. The defaults are 1 fs, NVE, a 0.6 Å skin and one worker on each available backend. Set `--dt FS`, `--skin A` and `--workers N` to follow a specific trajectory. With `--nhc K:TAU_FS`, start a four-link chain at rest and include its bath energy in H.

With `--near-jump STEPS`, first search that many base steps for the largest single-step change in H. Restart two steps before the jump, using the initial state if it occurs on the first step. **All such restarts use NVE** from the saved positions and velocities, including after an NHC search. This isolates integration of the atomic motion. Continue a live simulation to retain its chain state. The two basis cases above require `python3 tools/shape_cases.py`. Prepare the uneven mixtures with `python3 tools/extra_models.py` and `python3 tools/cluster_gas.py`.

```sh
cargo build --offline --locked --release --lib
rustc --edition 2024 -O tools/check_drift.rs --extern rusty_md=target/release/librusty_md.rlib -o target/check-drift
target/check-drift assets/extra/basis_29 40 650 3
target/check-drift assets/extra/basis_32 40 650 3
for case in work_C work_Si work_GaAs; do
    target/check-drift "assets/extra/$case" 50 400 4
done
```

The `work` inputs are scheduling probes, retested at `cdbec3b`. Each combines a cut-out crystal in vacuum with as many isolated atoms. Removing the periodic neighbors can cause rapid relaxation. Compare peak absolute total energy excursions over 400 fs in meV/atom, taking the larger value from the two backends.

| Mixture | 1 fs | 0.5 fs | 0.25 fs | 0.125 fs | 0.0625 fs |
| --- | ---: | ---: | ---: | ---: | ---: |
| C | 1.132318 | 0.279978 | 0.070938 | 0.017730 | 0.004432 |
| Si | 0.002018 | 0.000506 | 0.000127 | 0.000032 | 0.000008 |
| GaAs | 9.576292 | 3.110794 | 0.359865 | 0.071877 | 0.019004 |

In the GaAs mixture at 1 fs the final kinetic energy was about 197 eV. During the first 100 fs, peaks dropped from 0.992 to 0.252, 0.0636, 0.0159 and 0.00398 meV/atom. All timings still include the 1 fs runs. For physical use check equilibration, the model's training domain and convergence with the timestep.

At 1 fs compare every frame of the mixtures and initially isolated gases with NEP_CPU. The `imbalance` and `flight` commands and peak differences appear in the [frame replay results](#replay-benchmark-configurations).

### Finite flakes and periodic sheets

The finite `flake_C` and `flake_BN` [benchmarks](STUDY.md#held-out-evaluation) expose a limit of 1 fs timesteps. Each cluster consists of two fused hexagons in vacuum. The generated structures exercise a Gr/hBN model in environments where its forces can drive atoms very close together. These trajectories stress list construction and force evaluation. **Do not use the flake trajectories to infer equilibrium properties.**

Compare periodic honeycomb sheets with the same weights and nominal bond lengths. The table shows the larger peak |H(t) − H(0)| in **meV/atom** over the two backends at `cdbec3b`, one worker, sampled every step including warmup. Temperature labels give the Maxwell draw parameter in K. The NHC cases start the chain at rest with the draw parameter as target and τ = 100 fs. The mixed bilayer uses NVE for this conservation check and SVR in the timing study.

| System, ensemble, duration | 1 fs | ½ fs | ¼ fs | ⅛ fs | 1/16 fs | 1/32 fs | 1/64 fs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C flakes, NVE 200, 360 fs | 3,983 | 676 | 285 | 50.2 | 56.0 | 52.4 | 54.6 |
| BN flakes, NVE 300, 370 fs | 15,451 | 6,168 | 1,000 | 147 | 8.23 | 0.791 | 0.171 |
| BN flakes, NHC 300, 370 fs | 7,236 | 2,829 | 646 | 259 | 3.90 | 0.680 | 55.7 |
| C sheet, NVE 200, 1,250 fs | 0.214 | 0.0528 | 0.0132 | 0.00329 | — | — | — |
| BN sheet, NVE 300, 1,250 fs | 0.248 | 0.0621 | 0.0155 | 0.00387 | — | — | — |
| BN sheet, NHC 300, 1,250 fs | 0.319 | 0.0762 | 0.0189 | 0.00472 | — | — | — |
| BN/C stack, NVE 450, 1,250 fs | 0.409 | 0.101 | 0.0253 | 0.00632 | — | — | — |

At 1 fs the two flakes and two single sheets reproduced all 24 corresponding final kinetic energies in [trajectories.csv](trajectories.csv) to the printed precision with one, four and eight workers. The BN flake NHC run reached 53,817 K. On AVX-512 with one worker, the largest single-step change in extended energy occurred between 46 and 47 fs. At 46 fs one pair was 0.1001 Å apart and the largest force norm exceeded 1,287 eV/Å. Even at 1/64 fs the BN flakes reached 33,026 K with NHC and over 69,000 K in NVE. The periodic BN sheet stayed below 313 K with NHC at all four resolutions. Subcycling the chain cannot resolve atomic motion between force evaluations.

The C flakes show why a maximum along a diverging path can be nonmonotone. To hold the starting state fixed, replay four fs around the largest single-step energy jump of each 1 fs **NVE** trajectory. This starts at 63 fs for C and 80 fs for BN on both backends. At steps of 1/1,024, 1/2,048 and 1/4,096 fs, peak deviations were 0.000099, 0.000025 and 0.000006 meV/atom for C and at most 0.00455, 0.00114 and 0.000285 meV/atom for BN. Each halving reduces the error by about four. These short intervals test the integrator at close contacts. They cannot establish accuracy of long trajectories in these extreme environments.

In the earlier study at `9a56ddd` and its controls, every step of the three [periodic timing cases](STUDY.md#periodic-sheet-comparison), including the SVR bilayer, passed against NEP_CPU. This covered 67,554 frames across the three revisions, two backends and three worker counts. The maximum discrepancies were 4.366e−11 eV in U, 5.582e−11 eV in W and 1.787e−12 eV/Å in F. Reproduce with `RMD_FRAME_SWEEP=1 python3 tools/check_holdouts.py --suite sheets --workers 8 --compare docs/sheets.csv 9a56ddd`. Also use one and four workers. Select the corresponding [historical checker](#historical-translation-errors) and revision for each control.

The NVE comparison also covered the other ten cases in `held-materials` and the tilted NiBN rings (`tilt_ring_NiBN_1`). The largest excursions among those ten cases were 14.64, 3.67, 0.918 and 0.232 meV/atom at the four coarsest resolutions, all for silica. The tilted rings gave 17.40, 4.66, 1.11 and 0.286 meV/atom. Use each [study case](../tools/study.py)'s skin, initial draw temperature and full duration including warmup. Switch off the thermostat.

At 1 fs we checked the full 16-system NVE comparison at `cdbec3b` against NEP_CPU using one worker per backend. All 18,462 states passed. The largest absolute differences were 4.366e−11 eV in U, 1.465e−10 eV in W and 2.873e−10 eV/Å in F. The [frame replay](#replay-benchmark-configurations) used `--study --output 1` with `nve:K`, keeping the study's step counts. The printed final kinetic energy matched the drift check for every path.

After [building the drift tool](#refining-the-nve-timestep) and preparing the [optional inputs](STUDY.md#preparing-the-benchmark-inputs), run

```sh
target/check-drift assets/extra/flake_C 200 360 6 --skin 0.52
target/check-drift assets/extra/flake_BN 300 370 6
target/check-drift assets/extra/flake_BN 300 370 6 --nhc 300:100
target/check-drift assets/extra/sheet_C 200 1250 3 --skin 0.52
target/check-drift assets/extra/sheet_BN 300 1250 3
target/check-drift assets/extra/sheet_BN 300 1250 3 --nhc 300:100
target/check-drift assets/extra/sheet_stack 450 1250 3
target/check-drift assets/extra/flake_C 200 4 12 --skin 0.52 --near-jump 360
target/check-drift assets/extra/flake_BN 300 4 12 --near-jump 370
```

#### Close encounters at 1/64 fs

Use the standalone checks from `7e7cba7` or later for these commands. The validation tools gained timestep selection and a periodic Gr/hBN reference after the engine freeze at `cdbec3b`.

The C NVE and BN NHC peaks increased on the last halving on AVX-512. At 1/64 fs, the Portable peaks were 0.147 and 0.258 meV/atom. On AVX-512 the largest one-step jumps ended at steps 9,828 and 12,371 (153.5625 and 193.296875 fs), respectively. The nearest separations over the two endpoints were 0.00745 and 0.00781 Å. Restarting each interval in NVE as above, the peak error over 1/16 fs fell by about four per halving. At steps of 1/16,384, 1/32,768 and 1/65,536 fs the C errors were 0.000407, 0.000102 and 0.000025 meV/atom. BN gave 0.000377, 0.000094 and 0.000024.

```sh
target/check-drift assets/extra/flake_C 200 4 10 --dt 0.015625 --skin 0.52 --near-jump 23040
target/check-drift assets/extra/flake_BN 300 4 10 --dt 0.015625 --nhc 300:100 --near-jump 23680
```

[Independent energy differences](#checks-on-the-unmodified-reference) at 68-digit precision confirmed all 7,360 quantities at the two jump endpoints and two earlier BN frames, on both backends with one and eight workers. The largest errors were 1.273e−11 eV in U, 2.387e−12 eV in W and 2.760e−10 eV/Å in F. These checks use the Gr/hBN fit's separate 8 and 4 Å cutoffs. The [decimal program](../tools/check_contact_derivatives.py) computes each nearest image from the unwrapped inputs and strains the whole displacement. It requires a diagonal cell wide enough to have at most one candidate per pair even under perturbation.

Across 93,444 states, **all energies, virials and forces passed** against the extended-precision NEP_CPU build. The largest absolute differences were 3.092e−11 eV in U, 7.140e−11 eV in W and 2.751e−10 eV/Å in F.

The stock comparison found two discrepancies, both on AVX-512 BN. At step 11,598, component 23 differed from the independent derivative by 0.00381 of the allowed error for Rust and 1.112 for stock. At step 11,691, component 202 used 0.000371 and 1.109 of the limit respectively. Skipping the reference's round trip through fractional coordinates for in-cell atoms brought every component on these four frames within 0.005 of its limit.

To repeat the fine-step comparison, first build [the reference variants](#short-rows-large-layers-and-close-contacts). The last command checks disputed components if the stock comparison exits with an error. For a full independent reference at any of these steps, save the system with `write_xyz` at that step and pass `MODEL XYZ OUTPUT` to the decimal program. Use the same coordinates on each backend when comparing a saved snapshot.

```sh
(
    set -e
    export OMP_NUM_THREADS=1 RMD_FRAME_SWEEP=1
    wide=target/reference/precision/extended/reference
    target/check-frames "$wide" --study --dt 0.015625 --output 1 extra:flake_C 1x1x1 nve:200 0.52 1 0 23040
    target/check-frames "$wide" --study --dt 0.015625 --output 1 extra:flake_BN 1x1x1 nhc:300:100 0.6 1 0 23680
    if ! RMD_SAVE_FAILED=1 target/check-frames target/reference/nep_reference --study --dt 0.015625 \
        --output 1 extra:flake_BN 1x1x1 nhc:300:100 0.6 1 0 23680 2>target/flake-errors.log
    then
        python3 tools/check_contact_derivatives.py --logs --model assets/extra/flake_BN/nep.txt target/flake-errors.log
    fi
)
```

### Diverging trajectories

A different order of arithmetic may affect the timing workloads by changing the trajectory. To distinguish this effect from a force error, compare `a0d0304` with `85f0acb` on six ring systems and four tilted ones. Check **every** frame with NEP_CPU, including warmup, independently for each path. Use 1 and 8 workers on the six tuning inputs and 1, 4 and 8 on the tilted ones, on both backends. All 77,904 frames passed. The largest absolute differences were 2.774e-11 eV in energy, 3.132e-10 eV in virial and 2.346e-09 eV/Å in force.

For example, thermalize `ring_GaAs` at 120 K and apply SVR with τ = 50 fs, dt = 1 fs, 0.6 Å skin and eight AVX-512 workers. The largest change in an initial force component was 6.66e−15 eV/Å. The maximum difference in a position component was 1.42e−14 Å at 50 fs and first exceeded 1e−8 Å at 303 fs. Rebuild decisions first differed at 366 fs. The final kinetic energies were 2.757 eV apart at 596 fs. Absolute endpoint agreement over hundreds of steps would miss the distinction between divergence and a bad instantaneous force.

Use `RMD_FRAME_SWEEP=1` and the [frame checker](#replay-benchmark-configurations) at each revision with the `rings` and `held-rings` settings in `tools/study.py`. Use 546 measured steps for `rings` after the usual 50 warmup steps. For example, after building the helper with the library under test, run

```sh
OMP_NUM_THREADS=1 RMD_FRAME_SWEEP=1 target/check-frames target/reference/nep_reference \
    --study extra:ring_GaAs 1x1x1 svr:120:50 0.6 8 50 546
target/check-drift assets/extra/ring_GaAs 120 400 4
```

In the ten separate 400 fs NVE refinements at `85f0acb`, the maximum energy excursion across the two backends and nine other systems fell from 21.39 to 5.37, 1.34, 0.337 and 0.0842 meV/atom. The **GaAs rings are an extreme scheduling stress test**. For 100 fs at 120 K initial temperature, peaks on this system dropped from 5.36 to 1.37, 0.345, 0.0863 and 0.0216 meV/atom as dt halved from 1 to 0.0625 fs. The 400 fs peaks were 3867, 1715, 563, 221 and 47.1 meV/atom respectively. Keep the 1 fs timing results. Those long unconverged paths do not support physical conclusions.

The 1 fs NVE simulations reached a minimum separation of only 0.0259 Å at 187 fs. All 802 frames agreed with NEP_CPU. The largest force discrepancy, 3.90e−9 eV/Å, occurred for a component of 729 eV/Å. The existing limit there is 7.39e−8 eV/Å. For a convergence check at the encounter, run

```sh
target/check-drift assets/extra/ring_GaAs 120 4 10 --near-jump 400
```

The optional argument scans 400 fs with a 1 fs step for the largest absolute single-step change in total energy on each backend. Restart two steps before that change. Refine the same 4 fs segment from the same positions and velocities on each halving. The events occurred at 240 fs on Portable and 380 fs on AVX-512. With steps of 1/256, 1/512 and 1/1024 fs, local peak energy errors fell from 0.00241 to 0.000606 and 0.000151 meV/atom on Portable, and from 0.00339 to 0.000851 and 0.000213 on AVX-512. The factor of four per halving is consistent with second-order integration. This diagnostic separates local time resolution from differences in which encounters take place.

Repeating the GaAs ring check at `cdbec3b` gave 400 fs peaks of 4,509, 1,702, 669, 162 and 40.9 meV/atom. All 802 frames from the 1 fs runs, including the initial configurations, agreed with NEP_CPU, with a maximum absolute force discrepancy of 3.628e−9 eV/Å. The largest jumps moved to 292 and 180 fs on Portable and AVX-512, respectively. Across both backends the local peaks at the three finest steps were 0.00643, 0.00161 and 0.000403 meV/atom.

### Short rows, large layers and close contacts

For 40,960 [one- and two-bond environments](../src/nep/portable/two_bonds/tests.rs), compare the direct Legendre formulas with the full spherical harmonic expansion. Check each invariant and radial and tangential derivative, including parallel, antiparallel and nearly collinear bonds. Use eight maximum degrees, all 64 switch masks restricted to terms supported at that degree and 80 geometry and weight choices. The limit is 2e−11 times one plus the larger magnitude of the two values. Cancellation can make an individual term small even with large intermediate values. The physical energy, force and virial checks keep their separate limits.

[Portable hidden layer tests](../src/nep/portable.rs) require exact agreement with scalar sums for all 357 combinations of 1–17 inputs and 1–21 hidden neurons and two larger layers. Fill the gradient with NaNs before each call and check every output, including padding. For the [AVX-512 radial initialization](../src/nep/wide/tests.rs), start with NaNs in the scratch arrays at all 32 basis widths. Even a completely masked first packet must replace every entry.

[Short rows](../tests/shapes.rs) include two periodic images of the same center, and trimers with only angular, both radial and angular, or buffered inactive edges. Check every projection width on both backends. [Additional derivative checks](../tests/nep.rs) put eight oxygen sites around one common force destination, mix species in batches with unused lanes and exercise switched ZBL. Moving groups cross different physical cutoffs during reuse. A larger skin adds inactive images to exercise the general code path on the same positions.

The [optional model checks](../tools/shape_cases.py) cover 32 sparse projections. Radial and angular widths each span 1–32. The two C–C cutoffs exchange order on consecutive inputs. An unused He species gives the external search its full required radius. Without this precaution, the pinned reference's radial binning missed five of 153 angular interactions on the odd cases. A separate all-pairs calculation confirmed the result. For 13 additional layers up to 480 inputs and 1,024 neurons, the script raises the private reference's fixed limits including the descriptor scaler. The standalone wrapper checks the scaler size before parsing fitted weights.

The `--projections` sweep generates five more cases at each width in a
temporary directory. Compare one-species C on the same sparse geometry
and on perturbed 256- and 500-site FCC lattices. Repeat both dense inputs
with He mixed into the lattice. The He network and coefficients involving
He are zero. With only one species in the model, use a 5.13 Å radial
cutoff to cover the angular range in NEP_CPU. These artificial parameters
test indexing, short tails and accumulation. Each case checks every force
component, energy and virial at initialization and after nine NVE steps
at 0.1 fs, for 1,600 frame checks per backend. This sweep needs only
the pinned NEP_CPU checkout and the build tools. Pass `--devices 0` or
`--devices 0,1` to require the named CUDA devices.

Use `--degrees` to isolate the angular force derivative. Hold the
perturbed 256-site lattice fixed within each input series and vary
the maximum degree from zero (radial only) through eight, with all
optional couplings off. This covers 0, 3, 8, 15, 24, 35, 48, 63 and 80
harmonic components. Each degree has a one-species and a two-species
model with either 9 radial and 9 angular basis functions or 4 radial
and 28 angular basis functions. The 36 inputs use the same ten-frame
checks as the projection sweep.

The [close-contact fixtures](../tests/fixtures/README.md#close-gaas-contacts) isolate an effect of coordinates on the external reference. All relevant pairs are in a single Cartesian cluster. An internal conversion of positions to fractional coordinates and back changes the last bits even without image moves. This matters when closely spaced atoms lie far from the origin. On three frames, a force component from the stock double reference differed from a wider evaluation by 1.15 to 2.58 times the stated tolerance. Both Rust backends passed the wider comparison. Expanding only the vacuum to a 256 Å cube makes the scaling exact and brings the stock double calculation within 0.0063 of the tolerance on all three frames. Leaving in-cell positions unchanged in the original cell also works. The [diagnostic](../tools/check_precision.py) runs all three checks with unchanged error limits. The primary timing matrix uses the stock double arithmetic.

The fourth frame is an even closer encounter, also retested at `cdbec3b`. At 138 fs two atoms were 0.02444 Å apart, with forces above 17,600 eV/Å. Restarting NVE at 137 fs on the 18 isolated atoms with their stored velocities, both backends showed a peak over the next 3 fs of 2,454.64 **eV per atom** at 1 fs. At 1/4,096, 1/8,192 and 1/16,384 fs it fell to 0.42432, 0.10926 and 0.02727 **meV per atom**. The trend approaches the expected fourfold decrease on halving dt. Do not interpret these artificially compressed clusters as stable trajectories or a test of material properties.

After preparing the [optional inputs](STUDY.md#reproduction), the local NEP_CPU checkout and both Rust checking programs above, run these checks from the repository root. Replace the concurrency setting with `--jobs 1` for serial replay. These jobs run independent validation processes and do not time the simulations.

```bash
python3 tools/motifs.py
RMD_FRAME_SWEEP=1 python3 tools/shape_cases.py --short
RMD_REFERENCE_PEAKS=1 python3 tools/shape_cases.py --projections --degrees
RMD_FRAME_SWEEP=1 python3 tools/shape_cases.py --layers --validate
python3 tools/check_holdouts.py --suite layers --workers 1 --jobs 3
python3 tools/check_precision.py
for suite in motifs mixtures; do
    python3 tools/check_holdouts.py --suite "$suite" --workers 8 --jobs 4 \
        --reference target/reference/precision/in_cell/reference
done
target/check-drift assets/extra/GaAs xyz:tests/fixtures/contacts/GaAs_restart.xyz 3 14
```

### Full replay of the supplementary workloads

At `9a56ddd`, check the initial state, warmup and every timed step on another 612 paths. All 718,036 states passed the same energy, virial and force limits, and each path reproduced its timed final kinetic energy and list statistics. The last two rows repeat 121,920 of these states in extended precision. The in-cell version skips the conversion through fractional coordinates for an atom already in the cell. The extended version retains this conversion and uses wider arithmetic. Both parse the XYZ positions and model inputs as binary64.

| Workloads | Independent reference | Paths | States | Max ΔU (eV) | Max ΔW (eV) | Max ΔF (eV/Å) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shifted Ar cells | LAMMPS | 240 | 588,240 | 2.451e−12 | 1.865e−13 | 3.806e−15 |
| Network layers | NEP_CPU, enlarged arrays | 52 | 7,876 | 6.217e−15 | 6.141e−15 | 9.697e−18 |
| Small groups | NEP_CPU, in cell | 160 | 72,160 | 2.046e−11 | 1.703e−10 | 3.206e−10 |
| Mixtures | NEP_CPU, in cell | 160 | 49,760 | 3.092e−11 | 1.584e−9 | 1.691e−9 |
| Small groups | NEP_CPU, extended | 160 | 72,160 | 2.137e−11 | 1.827e−10 | 1.927e−10 |
| Mixtures | NEP_CPU, extended | 160 | 49,760 | 2.547e−11 | 1.614e−9 | 1.682e−9 |

The maximum force difference came from a component of −405.037 eV/Å at step 116 on `cloud_GaAs_18` with one Portable worker. The combined absolute and relative allowance for this component is 4.15e−8 eV/Å.

Reproduce after the [supplementary timing runs](STUDY.md#reproduction), using the two reference builds created by `tools/check_precision.py`. The timing summary supplies the check on trajectory reproducibility. Omit `--compare` and both its arguments for the framewise check alone.

```bash
for p in 1 8; do
    args=(--workers "$p" --jobs 4 --compare results/optional.summary 9a56ddd)
    for suite in layers shifts; do
        RMD_FRAME_SWEEP=1 python3 tools/check_holdouts.py --suite "$suite" "${args[@]}"
    done
    for suite in motifs mixtures; do
        for mode in in_cell extended; do
            RMD_FRAME_SWEEP=1 python3 tools/check_holdouts.py --suite "$suite" "${args[@]}" \
                --reference "target/reference/precision/$mode/reference"
        done
    done
done
```

#### Checks on the unmodified reference

At `9a56ddd`, replaying the same 121,920 small-group and mixture states against **stock** NEP_CPU gave 11 force components and one virial component outside tolerance on **six frames**. These were Portable steps 70 and 71 on `cloud_GaAs_36` (eight workers), Portable steps 200 and 260 and AVX-512 step 138 on `blend_GaAs_g` (one worker), and AVX-512 step 129 on `blend_GaAs_r` (one worker).

For each frame the gap between a system and its nearest periodic replica exceeded 8.6 Å along the separating axis. Both cutoffs are 6 Å. Replacing the enclosing vacuum with a 256 Å cube therefore preserved all interactions and made fractional rescaling exact. Compare every component against extended precision, dividing each difference by its own tolerance. The largest ratio in the stock C++ result fell from 6.603 to 0.01057 when only the vacuum changed. Skipping the round trip in the original cell gave a maximum of 0.01297. On the twelve disputed components, the corresponding ratios in rusty-md were at most 0.07950.

A [third calculation](../tools/check_contact_derivatives.py) evaluates the energy of the pinned GaAs fit in 68-digit decimal arithmetic. It uses pairwise Legendre polynomials for the band powers and a determinant for the 222 invariant. For a channel with bond weights g and unit vectors u, set Q = Σ g (3uuᵀ − I). The cubic invariant of this traceless symmetric tensor is proportional to det Q. A unit bond on the z axis has det Q = 2 and fixes the normalization through the axial Wigner coefficient −√(2/35). This avoids the spherical-harmonic recurrences and reverse passes in both force codes.

Using the original binary64 model coefficients and positions, take centered energy differences at 10⁻¹⁴ and 10⁻¹⁸ Å for each disputed force, or dimensionless strains of the same sizes for the virial. The GaAs vacuum gap rules out periodic interactions through both perturbations. At the two increments the derivatives differed by at most 1.16e−20 in their respective units. Relative to the finer difference, rusty-md used **at most 1.38%** of the allowed error. Stock NEP_CPU used between **108% and 662%** on the same twelve components. For example, at 260 fs the independent force was −2.03365429435605 eV/Å, compared with −2.03365429434576 in Rust and −2.03365430231607 in the stock calculation.

Check **all 14,752 quantities** at the four stored and six captured configurations, using the same two increments for every derivative. Each backend passed at a fresh list build. Over 4,884 atoms the maximum absolute errors were 1.364e−12 eV in total energy, 2.602e−11 eV in virial and 9.259e−10 eV/Å in force. Refining the increment changed any derivative by at most 1.11e−16. The original snapshots include the more difficult 138 fs contact even though its largest force component passed the relative limit.

Also substitute the independent values on the original six frames during trajectory replay, identifying each by its serialized state. Both backends passed wherever the frames occurred. Against the 14,752 decimal results, the stock reference exceeded the limit on the twelve new components and ten in the stored fixtures. The padded, in-cell and extended references stayed below 10.4% of the limit throughout.

To inspect the discrepancies, run the following Bash commands after `tools/check_precision.py`, in a shell without `set -e`. Each replay in this example returned **nonzero** on this machine at `9a56ddd`. With `RMD_SAVE_FAILED` enabled, a finite mismatch saves an XYZ snapshot, reports each offending component and continues to the end of the run before signaling failure. A nonfinite result always stops the run. The precise failing frames depend on the floating-point environment. The fixed fixtures above are useful on machines with different trajectories.

```bash
audit=$(mktemp -d)
replay_contact() {
    TMPDIR="$audit" RMD_SAVE_FAILED=1 RMD_REFERENCE_PEAKS=1 RMD_FRAME_SWEEP=1 \
        OMP_NUM_THREADS=1 target/check-frames target/reference/precision/stock/reference \
        --study "extra:$1" 1x1x1 svr:60:100 0.6 "$2" 50 260 \
        2>"$audit/$1.log"
}
replay_contact cloud_GaAs_36 8
replay_contact blend_GaAs_g 1
replay_contact blend_GaAs_r 1
```

For these captured frames, check the two precision controls and recompute the twelve components by high-precision differences.

```bash
python3 tools/check_precision.py --reuse --inspect "$audit"/rusty-md-frames-*/failed-*.xyz
python3 tools/check_contact_derivatives.py --logs "$audit"/*.log
```

For the complete independent energy, virial and force comparison, run the energy script directly as the reference program. This can take tens of minutes. The four stored fixtures work without captured frames. The `--inspect` command above adds the numbered `contact_*` inputs for the loop below.

```bash
(
    root=$PWD
    cd target/reference/precision
    export RMD_FD_JOBS=16
    for name in GaAs_{1..4} contact_{1..6}; do
        "$root/target/check-frames" "$root/tools/check_contact_derivatives.py" \
            --study "extra:$name" 1x1x1 nve:80 0.6 1 0 0
    done
)
```

#### Close contacts after the geometry changes

At `cdbec3b` we repeated all 121,920 small-group and mixture comparisons against both the extended and the stock builds. The extended build passed every frame. Its maximum absolute discrepancies were 2.728e−11 eV in U, 1.603e−9 eV in W and 1.431e−9 eV/Å in F. Against stock NEP_CPU, three force components on three different frames exceeded the mixed tolerance. These were all on AVX-512 with one worker. The table compares each result with the 68-digit energy derivative, dividing the absolute error by its allowed error.

| Configuration | Step | Component index | rusty-md / limit | Stock / limit |
| --- | ---: | ---: | ---: | ---: |
| `cloud_GaAs_36` | 71 | 1247 | 0.01282 | 1.699 |
| `cloud_GaAs_36` | 78 | 95 | 0.04193 | 1.169 |
| `blend_GaAs_g` | 193 | 1226 | 0.00022 | 1.108 |

Across these three frames, four fixtures and the six earlier captures, all **21,316 quantities** passed on both backends with one and eight workers. Peak absolute errors were 1.364e−12 eV, 2.413e−11 eV and 9.550e−10 eV/Å respectively. The 14,752 earlier reference values reproduced exactly after rounding to binary64. We then repeated the calculation with the periodic version of the decimal checker in `7e7cba7`. All 21,316 GaAs values reproduced exactly at binary64 precision. The largest errors divided by the component limits were 0.165 or less for the padded reference, 0.144 for the in-cell build and 0.130 for the extended build, rounded up. The original C++ calculation exceeded the limit on 25 components including the 22 historical ones. Substituting the independent results on the three new frames during replay also passed. All tolerances are unchanged.

To reproduce the new captures, use the [preceding checks](#checks-on-the-unmodified-reference) with `replay_contact cloud_GaAs_36 1` and `replay_contact blend_GaAs_g 1`. Use a separate capture directory for each build. Pass both sets of XYZ files to `--inspect` to make nine numbered inputs. Use `contact_{1..9}` in the final loop and repeat with eight workers. Identify frames by their contents because the generation order can change.

## Four-link thermostat transient

[The force-free test](../tests/chain.rs) starts identical Ar velocities at 75 K and all chain variables at zero. Set g = 3N and the target to 300 K. All positions translate together and no neighbors enter the list. An independent RK4 calculation integrates log(T/300 K) and the four scaled friction rates for 100 fs. It uses no thermostat splitting and no approximate damping function. Halving its step from 1/256 to 1/512 fs must change every quarter-fs temperature by less than 2e−8 K. For 3,000 atoms and τ = 10 fs the reference endpoint is 212.553780657 K.

The limits on the entire 100 fs test are 0.001 K and 0.01 kBT for the **whole system**, with kBT evaluated at the target. For 3,000 atoms that temperature tolerance is below 1/4,000 of the equilibrium standard deviation, and the energy tolerance is about 2.2 parts per million of the mean target kinetic energy. These budgets isolate thermostat integration error well below physical fluctuations. They do not set a universal accuracy bound on interacting trajectories.

| τ (fs) | dt (fs) | Cycles per half | T at 100 fs (K) | Peak absolute ΔT (K) | Peak absolute ΔH / kBT |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 1 | 1 (`16d1018`) | 221.148286 | 8.5945 | 1,258.71 |
| 10 | 1 | 10 (`d37b91a`) | 212.553789551 | 8.894e−6 | 1.558e−3 |
| 10 | 1 | 4 | 212.553779704 | 9.534e−7 | 1.844e−4 |
| 10 | 0.5 | 3 | 212.553780469 | 1.887e−7 | 3.642e−5 |
| 10 | 0.25 | 2 | 212.553780598 | 5.973e−8 | 1.152e−5 |
| 100 | 1 | 1 | 87.363199099 | 3.842e−9 | 1.719e−6 |
| 100 | 0.5 | 1 | 87.363199096 | 2.410e−10 | 1.086e−7 |
| 100 | 0.25 | 1 | 87.363199096 | 1.616e−11 | 6.787e−9 |

Values are for 3,000 atoms. The first two rows show the starting and corrected baselines using the same measurement code. The other rows use the final alternating-link splitting. Peaks are maxima over the two backends at completed steps. ΔH includes the chain energy. The main regression uses 8, 64, 1,000 or 3,000 atoms, τ = 10, 25 or 100 fs and all three timesteps. It also checks hot and cold starts between 30 and 1,200 K, identical segmented results, list history and exactly one new force evaluation per step. A second regression includes small, strongly coupled gases and up to 5,000 atoms.

The extended check exercises 90 sizes, seven coupling times and 21 initial temperatures at all three timesteps. It uses noninteracting Ar through the usual simulation API, one worker and the same error budgets. Across 79,380 trajectories on two backends the maximum temperature and extended-energy errors were 3.795e−4 K and 1.370e−3 kBT. The two RK4 resolutions differed by at most 1.836e−9 K. A separate NVE check on 5,000 and 5,007 atoms tests the initial kinetic sum and the full-step kick against the analytical temperature to 1e−10 K. Run the longer chain sweep with

```sh
RMD_CHAIN_SWEEP=1 cargo test --offline --locked --release --test chain large_cold -- --nocapture
```

An independent [rational expansion](../tools/check_reversal.py) of the split using the stored binary64 coefficients gave a maximum coefficient error of 1.22e−16 through degree four and a degree-five residual norm of 9.6071e−4. The [chain unit tests](../src/thermostat.rs) check both orders and hold the cycle count at ten to check fourth-order convergence independently of the setup heuristic. The 100 fs endpoint errors fall from 2.45e−8 through 1.53e−9 to 9.57e−11 K. Reversing each step of the transient separately, including negating the friction rates, gave maximum dimensionless state error 2.44e−13 (limit 1e−10). Small-argument damping differed from the standard exponential by at most one ULP on 3,000,003 probes. Its integral φ differed from expm1(x)/x by at most two ULP on three million nonzero probes. The [resolution rule](ARCHITECTURE.md#ensembles) stays fixed during a run. At integer count transitions the error may plateau. A smaller timestep can still be necessary for strong heating or fast physical modes.

A longer test keeps the same 0.01 kBT extended-energy limit over **1,000 coupling times**. Integrate 64 and 3,000 atoms from both 75 and 600 K with τ = 10 and 100 fs, again at 1, 0.5 and 0.25 fs. Evaluate kinetic energy from the common x velocity independently of the reduction and compare the extended energy with the analytical initial value. Over all 48 runs (6,160,000 completed steps) the largest absolute deviation was 2.232e−4 kBT. For the 3,000-atom 75 K start the worst of the two backends gave 2.232e−4, 4.408e−5 and 1.395e−5 kBT at τ = 10 fs, and 5.711e−6, 3.581e−7 and 2.404e−8 at τ = 100 fs. This gas keeps every velocity parallel and equal, so use the interacting systems below to test thermal statistics.

```sh
RMD_CHAIN_LONG=1 cargo test --offline --locked --release --test chain extended_energy_through -- --nocapture
```

### Reversing the force-free transient

[A separate conditioning check](../tools/check_reversal.py) addresses the full 100 fs quench. In the five variables x = (log(T / T_target), z₁, z₂, z₃, z₄), let F be the Jacobian of the forward flow, J the derivative of the differential equations and M = F⁻¹. The ηᵢ are passive integrals. Integrate M′ = −M J from the identity alongside the gas by RK4. The infinity norm estimates the largest first-order response of the initial state to an error in the final state. A separate lower bound is det(M)^(1/5), from integrating (log det M)′ = z₂ + z₃ + z₄. Time is in units of τ.

At one coupling time the norm is 1.41 × 10⁶. The Rust test integrates to τ, negates the four rates and integrates back, without resetting intermediate states. Use τ = 10 and 100 fs and all three timesteps. The 2e−7 limit allows roughly 600 times this amplification of one machine epsilon for the accumulated arithmetic. The largest relative kinetic or absolute chain error was below 3.69e−11.

At **ten** coupling times (100 fs with τ = 10 fs) even the lower bound is above 10⁵³. The log₁₀ norm is 191.5480. Doubling RK4 resolution from 256 to 512 subdivisions/fs changes this exponent by less than 10⁻⁶. A binary64 endpoint cannot be expected to recover the start. As a check on the symmetric splitting itself, repeat both halves with decimal exponentials, the four free coefficients in the source and the remaining coefficients derived in that precision. At 220 and 244 decimal digits the largest dimensionless round-trip errors, including the ηᵢ, were 5.655e−29 and 4.843e−53. A final-state perturbation of 10⁻²¹⁰ in the direction predicted by M gave a log₁₀ amplification of 191.5481. This checks the mathematical splitting separately from the binary64 implementation above.

```sh
python3 tools/check_reversal.py
```

### Coupled dynamics and reversal

[The coupled test](../tools/check_coupled.rs) compares the full MD trajectory with RK4 on identical, isolated, contracting Morse dimers. Opposite velocities preserve zero center-of-mass motion. Symmetry gives one distance r with relative speed v and four physical friction rates. Integrate dv/dt = −2U′(r)/m − ζ₁v simultaneously with the chain, using T = mv²/(12 kB) and g = 3N. The full MD run retains all particles, four workers and ordinary list rebuilds. The reference solutions with steps 1/256 and 1/512 fs differed by less than 1e−13 Å and 1.44e−11 K.

Use the same 75 to 300 K initial condition and 100 fs duration with 8, 64, 1,000 and 3,000 atoms, τ = 10 and 100 fs. For these smooth motions require errors below 10⁻⁴ of the equilibrium length, target temperature and mean target kinetic energy. These budgets allow the second-order Verlet error, whose natural scale is (ω dt)² ≈ 3e−5 at 1 fs near the Morse minimum. Require the error after halving dt to be 18–32% of its previous value, around the second-order expectation of 25%. Across 48 trajectories the ratios for all three errors were 24.78–25.15%. With 3,000 atoms and τ = 10 fs, the peak temperature errors were 0.00377, 0.000947 and 0.000237 K at 1, 0.5 and 0.25 fs. Peak extended-energy excursions were 0.01382, 0.00345 and 0.000864 kBT. The increased error relative to the force-free case illustrates the need to check the **physical** timestep even with accurate chain propagation.

```sh
cargo build --offline --locked --release --lib
rustc --edition 2024 -O tools/check_coupled.rs --extern rusty_md=target/release/librusty_md.rlib -o target/check-coupled
target/check-coupled
```

A separate [round trip](../src/simulation/reversal.rs) exercises the full Verlet loop. After 20 fs, negate all atomic velocities and all four zᵢ without changing the chain coordinates, positions, force or list history. Integrate another 20 fs and compare each step with its saved counterpart (negating velocities). Only the unit-test build allows this private operation. Use the 108-atom orthorhombic LJ and triclinic Morse cells, C, FeC set 5 and YC, one and eight workers, both backends, seed 4815 and 0.1 Å skin. Set the initial Maxwell temperature to a quarter of the target (35 K for pairs, 1,300 K for FeC, 300 K otherwise).

The default test uses τ = 10 fs and dt = 1 fs. Add τ = 100 fs and dt = 0.5 and 0.25 fs with

```sh
RMD_REVERSAL_SWEEP=1 cargo test --offline --locked --release --lib reverse_interacting_chain -- --nocapture
```

Allow absolute errors of 1e−8 Å, 1e−9 Å/fs, 1e−7 eV/Å, 1e−7 eV in the physical energy and 1e−8 eV in the bath energy. Require the chain coordinates and scaled rates to return to within 1e−8 of zero. These limits allow for force summation order changes after rebuilding and amplification of roundoff through up to 160 steps, while resolving changes far below typical thermal motion. A missing velocity or friction reversal would affect the leading-order dynamics.

All 120 round trips passed. Sixty rebuilt the list during the round trip, with as many as 22 additional builds. Peak differences were below 2.14e−14 Å, 3.50e−15 Å/fs, 1.29e−12 eV/Å, 2.73e−12 eV in the physical energy and 1.93e−12 eV in the bath energy. The final absolute chain coordinates and scaled rates were below 9.86e−11. This short reversal tests the ordering of both kicks, drift and thermostat updates. Long-time reversibility is limited by the amplification of roundoff.

## Ensembles

The [statistics tests](../tests/dynamics.rs) use reproducible seeds and include the post-thermostat scale in the observed kinetic energy. With g = 3N the canonical K/(kT) is Gamma(g/2, 1) and the temperature standard deviation is T√(2/g). Bounds allow for serial correlation. Results depend on equilibration and the choice of initial state.

* At fixed initial K compare the SVR transition's conditional mean and variance with 100,000 draws for g = 3, 12 and 1,500. Check negative scales and repeated draws for each absolute step. The mean must be within five standard errors, the variance within 2.5%. On a force-free two-atom gas at dt = τ, 131,072 steps gave maximum CDF error 0.001993 at five thresholds (limit 0.01). Lag-one and lag-four correlations were 0.36717 and 0.01509, within 0.025 of exp(−1) and exp(−4).
* At 35 K with 48 Ar and 2 fs steps, test τ = 10, 40 and 100 fs for NHC and 40 fs for SVR. Discard 10,000 steps and sample every 20 for 100,000 more. NHC and SVR on both backends with one and three workers must be within 0.5 K of the mean and within 15% of the expected standard deviation 4.125 K. NHC means ranged from 34.948 to 35.056 K and standard deviations from 3.997 to 4.168 K. SVR means ranged from 34.926 to 34.927 K and standard deviations from 4.017 to 4.045 K.
* A diamond conventional cell with eight Si atoms uses the 89-element NEP4 ZBL fit. At 300 K and τ = 30 fs, use four Maxwell starts for each thermostat, backend and one or three workers. After 4,000 steps of 1.5 fs, sample every eight for 16,000 more, giving 96 ps total production per setting. The observed mean ranged from 297.81 to 301.17 K and the standard deviation from 83.76 to 88.13 K, expected 86.60 K. Require the mean within 12 K and the width within 15%, allowing for correlations in a small cell. This uses kinetic-only output and checks the scaled velocities directly.
* [Configurational validation](../tests/ensembles.rs) independently evaluates the Morse Hessian trace in a 108-atom crystal. Use Tᶜ = ⟨Σ |F|²⟩ / (k ⟨∇²U⟩). Start eight replicas with positions from 200 Metropolis sweeps each and Maxwell velocities. At 10 K with 2 fs steps and τ = 80 fs, allow 10,000 equilibration steps, then sample every 50 for 30,000 steps. Both thermostats on one and four workers gave Tᶜ between 9.96 and 10.02 K and 3N velocity temperatures between 9.99 and 10.02 K. Limits are 4% and 1.5% respectively, with 15% on the kinetic standard deviation.
* A cold-position start at 18 K velocity temperature can keep Tᶜ between 9.28 and 9.35 K despite a 10 K global velocity temperature. Global scaling also acts on the center-of-mass mode, which exchanges no energy directly with the potential. For both cold and equilibrated starts, Tᶜ must agree within 2% with the velocity temperature computed after removing center-of-mass motion **in the diagnostic only**. All dynamics and reported temperatures use 3N.

### Kinetic distribution at 9,000 degrees of freedom

The longer [bulk check](../tools/check_bulk.rs) heats 3,000 interacting Ar atoms from a 75 K Maxwell distribution to 300 K. Use a 15 × 10 × 5 FCC lattice of 5.9 Å conventional cells with LJ ε = 0.01032 eV, σ = 3.4 Å and cutoff 8.5 Å. Use eight workers, dt = 1 fs, 0.6 Å skin and eight velocity seeds 4815–4822 per condition and SVR seeds 507–514. Check NHC at τ = 10 and 100 fs and SVR at 100 fs on both backends. After 20 ps of equilibration, recompute temperature from the velocities every 4 fs for 80 ps. This gives 640 ps per condition.

Compare the pooled mean, standard deviation and cumulative probabilities at the mean and ±1 and ±2 equilibrium standard deviations. For m = 3N/2, Pr[K/kBT ≤ x] equals the probability of at least m counts under Poisson(x). Sum relative weights outwards from m to avoid underflow. Report standard errors across independent starts. Samples within each trajectory are correlated.

Require mean error below 0.15 equilibrium standard deviations (0.671 K), width within 12% of the predicted 4.472 K and cumulative probabilities within 0.04. A 100 fs correlation time would give about 3,200 effectively independent samples and a standard error below 0.009 at the median. These limits allow additional correlation, particularly in the chain, while detecting a substantial bias or suppressed fluctuations.

```sh
cargo build --offline --locked --release --lib
rustc --edition 2024 -O tools/check_bulk.rs --extern rusty_md=target/release/librusty_md.rlib -o target/check-bulk
target/check-bulk
RMD_BULK_CONFIRM=1 target/check-bulk
```

At `cdbec3b` all 48 runs of the first batch finished with 100,001 force evaluations each. The means and widths below use all 160,000 production samples for each condition. SE is the sample standard deviation of the eight run means divided by √8. The CDF column gives the largest absolute probability difference over the five thresholds. An independent 65-digit decimal sum of 1 − exp(−x) Σⱼ₌₀ᵐ⁻¹ xʲ/j! matched all five reference probabilities to the printed eight decimal places.

| CPU | Bath | τ (fs) | Mean ± SE (K) | SD (K) | Max CDF error |
| --- | --- | ---: | ---: | ---: | ---: |
| Portable | NHC | 10 | 300.005 ± 0.017 | 4.489 | 0.00098 |
| Portable | NHC | 100 | 300.026 ± 0.052 | 4.459 | 0.00351 |
| Portable | SVR | 100 | 299.987 ± 0.060 | 4.484 | 0.00375 |
| AVX-512 | NHC | 10 | 299.997 ± 0.013 | 4.456 | 0.00120 |
| AVX-512 | NHC | 100 | 299.922 ± 0.032 | 4.478 | 0.00597 |
| AVX-512 | SVR | 100 | 299.988 ± 0.060 | 4.482 | 0.00144 |

The AVX-512 NHC mean at 100 fs was 2.4 estimated standard errors below the target in this batch. The second command runs 64 **fresh** starts per condition, velocity seeds 4823–4886 and SVR seeds 515–578, for 5.12 ns of production sampling and 1,280,000 temperatures per condition. Apply the same limits and estimate standard errors across the 64 run means. Keep the two batches separate.

| CPU | Bath | τ (fs) | Mean ± SE (K) | SD (K) | Max CDF error |
| --- | --- | ---: | ---: | ---: | ---: |
| Portable | NHC | 10 | 299.993 ± 0.005 | 4.471 | 0.00038 |
| Portable | NHC | 100 | 300.008 ± 0.016 | 4.456 | 0.00114 |
| Portable | SVR | 100 | 299.989 ± 0.028 | 4.463 | 0.00127 |
| AVX-512 | NHC | 10 | 299.997 ± 0.004 | 4.469 | 0.00020 |
| AVX-512 | NHC | 100 | 299.992 ± 0.016 | 4.483 | 0.00060 |
| AVX-512 | SVR | 100 | 299.989 ± 0.028 | 4.462 | 0.00186 |

All 384 additional trajectories passed. The AVX-512 NHC mean at 100 fs was within one estimated standard error of 300 K. Across the six confirmation groups, the largest errors were 0.0115 K in the mean, 0.0163 K in the standard deviation and 0.00187 in a cumulative probability, rounded up. These checks cover the global kinetic distribution. For example, they cannot establish equipartition among the species of a slowly relaxing mixture.

## Long segments and thermal equilibration

The [continuity example](../examples/continuity.rs) starts the same SVR trajectory twice. One run takes 50 warmup steps and then the whole measured segment. The other starts at zero and takes segments of at most 2,333 steps, crossing many output and rebuild boundaries. Match every sample and the final system, forces and work counters exactly on the same backend. Independently sum kinetic energy from the sampled velocities. Use a 1 fs step, 0.6 Å skin, 100 fs coupling, Maxwell seed 4815 and SVR seed 507. Run from the repository root with

```sh
cargo run --offline --locked --release --example continuity -- --backend portable lj 1000000 8
cargo run --offline --locked --release --example continuity -- --backend portable assets/nep/C 50000 8
cargo run --offline --locked --release --example continuity -- --backend portable assets/nep/FeCH 20000 8
```

All six replays at `cdbec3b` matched, including 11,000 LJ list builds on Portable and 10,993 on AVX-512. The largest absolute discrepancy between the reported and directly summed kinetic energies was 8.53e−14 eV. Temperatures are mean ± sample standard deviation in K over the second half, every 100 steps. The initial states differ in their degree of equilibration. These measurements check long-run behavior and continuity. The controlled ensemble tests above assess equilibrium statistics.

| SVR system | Samples | Target | Portable | AVX-512 | Canonical SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ar 500 | 5,000 | 35 | 35.077 ± 1.278 | 35.077 ± 1.277 | 1.278 |
| C 216 | 250 | 300 | 298.187 ± 17.352 | 298.187 ± 17.352 | 16.667 |
| FeCH 2418 | 100 | 300 | 299.348 ± 5.974 | 299.272 ± 6.348 | 4.981 |

### FeCH relaxation by element

**FeCH remains out of equilibrium.** The starting cell is 467.53 Å across. Connecting atoms within the 7 Å model cutoff gives one Fe₁₄₇C₂₇₁ group and 500 separate C₂H₂ molecules. Both thermostats scale all velocities by a common factor. In the 110–120 ps window, Fe averaged 845 K with NHC and 738 K with SVR. H averaged 156 K and 163 K, respectively. A global mean near 300 K can coexist with persistent differences between weakly coupled groups.

The table gives AVX-512 mean temperatures in K at `cdbec3b`, sampled every 25 fs. A fourfold timestep reduction at fixed elapsed time has little effect on this temperature separation. Use this input for throughput and integration checks. Equilibrate and check the relevant degrees of freedom before making thermodynamic inferences.

| Bath | dt (fs) | Interval (ps) | Total | Fe | C | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NHC | 1 | 10–20 | 300.80 | 847.80 | 351.05 | 156.52 |
| NHC | 0.5 | 10–20 | 299.84 | 804.04 | 354.90 | 155.74 |
| NHC | 0.25 | 10–20 | 301.12 | 829.44 | 353.65 | 156.69 |
| NHC | 1 | 110–120 | 300.49 | 845.30 | 350.86 | 156.39 |
| SVR | 1 | 10–20 | 299.20 | 838.44 | 352.06 | 152.75 |
| SVR | 0.5 | 10–20 | 299.87 | 847.66 | 352.51 | 152.44 |
| SVR | 0.25 | 10–20 | 298.92 | 870.60 | 348.09 | 152.40 |
| SVR | 1 | 110–120 | 299.44 | 738.24 | 355.71 | 163.43 |

For the same FeCH initial state in NVE, see the independent [100 fs check](#dynamics). Over 500 fs of AVX-512 NVE on eight workers, measuring at every step, maximum energy excursions were 0.6022, 0.1518, 0.0374 and 0.0093 meV/atom at 1, 0.5, 0.25 and 0.125 fs. Smaller timesteps reduce the integration error even though they do not achieve equipartition in the short SVR run.

[Reproduce the FeCH relaxation check](../tools/check_relaxation.rs) on the same initial conditions with SVR and the four-link chain. Both use a target of 300 K and τ = 100 fs. Run 120,000 steps at each of 1, 0.5 and 0.25 fs, sampling kinetic temperatures every 25 fs. Compute each element's temperature by summing m|v|² over its atoms and dividing by 3Nₑ kB. Require the atom-weighted mean to agree with the reported total within 1e−9 K, allowing for the independent sum over 2,418 atoms. Each printed mean covers a separate 10 ps interval. The tool also reports the NVE timestep study. It selects AVX-512 when available.

```sh
cargo build --offline --locked --release --lib
rustc --edition 2024 -O tools/check_relaxation.rs --extern rusty_md=target/release/librusty_md.rlib -o target/check-relaxation
target/check-relaxation
```

## State, memory and parallel execution

Segmented tests require bitwise-identical system, samples, forces and work counters with fixed settings. Timestamps from optional profiling are excluded. Changing output intervals also preserves the pair dynamics. Comparisons across different worker counts and backends use numerical tolerances because force summation order can change. One initial force plus one per step is required. A changing-density test triggers changes in active worker count and checks 240 fresh-list checkpoints.

[The allocation counter](../tests/allocations.rs) intercepts allocations on all threads around seven steps without a rebuild for both pair laws, NEP4 and NEP4 with ZBL in all ensembles. The count is zero across 192 settings, combining both backends, one or three workers, four interaction variants, three ensembles and four output levels. Each run also checks that the requested energy and virial counts include step zero and skip unscheduled steps. Additional checks on both backends use six workers for LJ 500 and FeCH 2418, covering the second dispatch used for large force reductions.

Measure the first 64 steps without warmup for an empty list with five workers, four of them inactive. Also move 16 dimers by exactly half the skin on the first step, from a separation just over 0.125 Å to 2⁻⁵⁵ Å. One endpoint starts 2³⁴ cells away. Large artificial masses keep the first kick below one ULP of the moving velocity. All four potential types must give finite, nonzero force without a rebuild or an allocation. This tests that storage for *new* exact displacements is already available. On both backends, `RMD_MANY_WORKERS=1` extends the LJ allocation check to 2,000 atoms and 33 active workers. Use a 17 Å cutoff so the half list also has enough work for those helpers.

The allocation counter also follows 160 C atoms with zero or four dimers over 64 steps without rebuilding, using both CPU backends, one or four workers and both pair laws plus the C and YC fits. A [moving dimer test](../tests/dynamics.rs) switches between one active pair and 18 in a tilted box and crosses periodic faces. Over 520 steps there were 17–18 builds. All four models reproduced the fresh, zero-skin portable forces, energy and virial at 26 snapshots with absolute tolerances 2e−12 eV/Å, 2e−11 eV and 2e−11 eV and relative tolerances 1e−11, 1e−12 and 1e−11 respectively. Uninterrupted and segmented runs agreed bit for bit.

[Force-free integration](../tests/dynamics.rs) compares an empty list to buffered, inactive self images in a tilted box. Start 7, 8, 11 or 25 atoms about to cross a face. Compare both backends, all four model families and all three ensembles. Check positions and velocities exactly at nine segment boundaries, including step zero, and against a single unsampled run. Require zero forces and virials, identical thermostat energies and kinetic sums and 61 force evaluations over 60 steps. Allow 5e−13 eV absolute plus 5e−14 relative in the potential energy for differences in summing isolated site terms.

For [isolated NEP sites](../tests/nep.rs) use a two-species model with hidden biases and a nonzero offset. Independently evaluate the zero-input energy and the analytic energy and derivatives as C–Si dimers enter and leave the list. Separately [poison the packed positions](../src/neighbors/tests.rs) between builds. Compare refreshed centers and destinations with their owners and translations, check every possible split of the occupied real IDs and keep ghost IDs out of the force assignments.

Other tests exercise disjoint mutable worker buffers, parking, recovery from caller and worker panics and simultaneous simulations sharing a model while moving between host threads.

On x86-64 Linux, [tools/sanitizers.sh](../tools/sanitizers.sh) ran AddressSanitizer on all 183 Rust unit and integration tests at `cdbec3b`. It also runs ThreadSanitizer on a standalone team stress test (30,000 dispatches) and 24 benchmark combinations covering the two pair laws, NEP4 with and without ZBL, both backends and all three ensembles. These checks completed without sanitizer reports.

[tools/tsan_suite.sh](../tools/tsan_suite.sh) ran all 183 unit and integration tests at `cdbec3b` under ThreadSanitizer. It uses a temporary copy with nightly test registration, calling each test function in turn with its usual worker teams. All passed, including the six extra reference cases. Deliberate panics printed by the recovery test are expected. Both scripts require the preinstalled `nightly-2025-05-01` toolchain for ThreadSanitizer. Only these optional diagnostic builds enable unstable compiler flags.

The standard library is prebuilt and uninstrumented. The installed stable compiler disallows ThreadSanitizer with that std ABI. The nightly permits it, but running the default test harness produced reports in its uninstrumented channels. The custom runner bypasses that harness without suppressing diagnostics. These checks cover the exercised paths and complement the safety invariants in [the architecture notes](ARCHITECTURE.md).

An independent Valgrind 3.25.1 Memcheck pass used three Portable workers, full output, four warmup steps and six more steps. Check LJ on the tilted Ar 108, Morse on the orthogonal Ar 500, hot FeC set 5 and YC, with both reuse and forced rebuilds. Run the allocation test under Memcheck as well. There were no reported memory access errors or definitely or indirectly lost blocks. All four simulation programs left 548 bytes reachable at process exit. Both the allocation test and an empty Rust test harness also reported a possibly lost 64-byte block from the standard library’s current-thread initialization. Valgrind does not exercise AVX-512 here.

```sh
cargo build --offline --locked --release --bin rmd-bench
valgrind --track-origins=yes --leak-check=full --show-leak-kinds=all \
    target/release/rmd-bench nep:FeC_set_5 portable 3 6 1 4 nhc:1300:100 0 full:1
```

Memcheck needs symbols for the dynamic loader. The host lacked matching symbols. For this check only, link the driver to a local loader, libc and libm with matching debug files from the signed Arch Linux packages `glibc` and `glibc-debug` version `2.44+r95+ga19add984c22-1`. The [Arch mirror](https://geo.mirror.pkgbuild.com/) supplied both packages. Check their detached signatures against the distribution keyring. The timing study uses the unmodified host runtime.

## Offline and CPU checks

For the current design, see [design 0.10](#design-010) for the test matrix
and [the build guide](CUDA.md) for the optional dependency pin.
To list only the default CPU dependency graph after fetching, use

```sh
cargo tree --workspace --locked --offline --target all
```

The following results are historical. At `cdbec3b` the project was one
package with no external dependencies. Its all-feature suite passed on
Rust 1.89.0 and in a Rust 1.100.1 release build with
`RUSTFLAGS='-C target-cpu=znver5'`. A clean export ran the frozen
release suite with an empty Cargo home. The 0.3.0 lockfile includes
the optional CUDA crates and their transitive dependencies. The CPU
measurements use no global architecture flags.

The same Linux host ran a statically linked 32-bit i686 musl binary directly. All 155 applicable tests passed in release mode, including the optional reference models. A four-worker YC chain trajectory completed and an explicit AVX-512 request was rejected. To reproduce on a host with 32-bit execution enabled and the i686 musl Rust target installed, run

```sh
export CARGO_TARGET_I686_UNKNOWN_LINUX_MUSL_LINKER="$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld"
cargo test --locked --offline --release --target i686-unknown-linux-musl --lib --tests
```

QEMU 11.1.3 with the x86-64 Nehalem CPU model ran portable LJ and NEP trajectories. An explicit AVX-512 request returned the setup error. QEMU AArch64 passed all 155 applicable unit and integration tests using the official Rust 1.100.1 musl standard library and rust-lld. The remaining 28 tests require x86-64 and exercise the AVX-512 implementation. These are emulation checks. Performance measurements use native execution exclusively.

To repeat on x86-64 Linux, provide the AArch64 musl target for your toolchain and the two QEMU user-mode executables.

```sh
cargo build --offline --locked --release --bin rmd-bench
qemu-x86_64-static -cpu Nehalem target/release/rmd-bench lj:triclinic/Ar_108 portable 3 12 1 4 svr 0.6 full:1
qemu-x86_64-static -cpu Nehalem target/release/rmd-bench nep:FeC_set_4 portable 3 12 1 4 svr 0.6 full:1
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_LINKER="$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld"
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER=qemu-aarch64-static
cargo test --locked --offline --release --target aarch64-unknown-linux-musl --lib --tests -- --test-threads=2
```
