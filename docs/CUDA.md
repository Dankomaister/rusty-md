# Building the CUDA program

The CPU build uses stable Rust 1.89 or later. It has no CUDA build step.
Cargo needs the optional Git manifests once to resolve the lockfile.
After `cargo fetch --locked`, use `cargo build --release --locked --offline`
or `cargo test --locked --offline` without enabling any device features.

## Toolchain

Use [NVIDIA's installation instructions at the pinned revision](https://github.com/NVIDIA/cuda-rust/blob/42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e/cuda-oxide/cuda-oxide-book/getting-started/installation.md).
The following commands target Linux with CUDA 13, a matching NVIDIA driver,
Clang and libclang. Set the toolkit path to the directory containing
`include/cuda.h` and `bin/nvcc`. The Rust toolchain for CUDA is 1.99.1.
All three optional crates, cargo-oxide and rustc_codegen_cuda must come
from `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e`.

```bash
rustup toolchain install 1.99.1 --profile minimal \
  --component rust-src,rustc-dev,rust-analyzer,clippy,rustfmt,llvm-tools
export CUDA_TOOLKIT_PATH=/opt/cuda
export CUDA_OXIDE_DEVICE_ARCH=sm_89
tools/cuda-oxide.sh setup
tools/cuda-oxide.sh doctor
tools/cuda-oxide.sh build --release
tools/cuda-oxide.sh test --release --lib cuda::
```

Choose the architecture of the least capable selected GPU. The default
target is `sm_80`. The script installs private copies under `target/`,
checks both tool binaries against their recorded digests and selects
the backend with `CUDA_OXIDE_BACKEND`. This leaves a global cargo-oxide
installation and compiler cache untouched. Setup uses the network.
Subsequent builds and tests pass `--locked --offline` to Cargo.
The CUDA target directory defaults to `target/cuda`. Use a separate
directory for each architecture. The build disables implicit FMA
contraction to preserve the operation order of geometric predicates.
Running Cargo alone with `--features cuda` bypasses device code generation.

See the [0.4.0 release checks](RELEASE-0.4.0.md) for current validation and single-GPU measurements.

### Checking a second PTX target

In 0.3.0 on the validation GPU with compute capability 8.9, the default
`sm_80` build and the `sm_89` build passed the same 166 selected
tests. The `sm_90` library, `--check` and execution rejected this GPU
before the protocol ran. All three builds contained the same 70 entry
point names. These checks cover loading PTX on a single 8.9 device.
They give no performance or numerical results for physical 8.0 or
9.0 devices.

To test a compatible alternate target on such a host, keep its build
and output in a fresh directory. Set `RMD_CUDA_REQUIRED` to an ordinal
on the local system.

```bash
(
    export CUDA_TOOLKIT_PATH=/opt/cuda CUDA_OXIDE_DEVICE_ARCH=sm_80
    export CARGO_TARGET_DIR="$(mktemp -d)" RMD_CUDA_REQUIRED=0
    tools/cuda-oxide.sh build --release
    bin="$CARGO_TARGET_DIR/release"
    python3 -B tools/check_cuda_binary.py --arch "$CUDA_OXIDE_DEVICE_ARCH" \
        --extract "$CARGO_TARGET_DIR/module.ptx" "$bin/rusty-md" "$bin/rmd-bench"
    "$bin/rusty-md" --backend cuda --device "$RMD_CUDA_REQUIRED" --check examples/fixed.rmd
    tools/cuda-oxide.sh test --release --test translated --test device --test pairs \
        --test nep --test boundaries --test shapes --test native_spatial --test groups --test cli \
        -- --test-threads=2
)
```

### Optional native assembly before linking

For repeated short processes on the same architecture, assemble the
release PTX during the build. This avoids compiling the module in the
driver when its cache is cold. Python 3.11+, GNU binutils and the
toolkit's `ptxas` are required for this optional Linux step. Choose a
new destination and a target supported by every selected GPU.

```bash
export CUDA_TOOLKIT_PATH=/opt/cuda CUDA_OXIDE_DEVICE_ARCH=sm_89
python3 -B tools/cuda_package.py target/native89 --arch sm_89
(cd target/native89 && sha256sum --check sha256sums)
CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1 \
    target/native89/rusty-md --backend cuda --device 0 examples/fixed.rmd
python3 -B tools/cuda_coverage.py target/native89-audit --release target/native89 \
    --cubin target/native89/rusty_md.cubin --devices 0
```

The [packager](../tools/cuda_package.py) verifies the PTX in the release
executables and library, then adds a cubin to a copy of the compiler's
relocatable artifact before linking fresh executables and examples.
It preserves the PTX, entry names, metadata and compilation flags.
The assembler uses `--fmad=false` to match the compiler's `--no-fmad`.
The pinned loader selects the cubin first. A binary for an incompatible
device fails to load. Rebuild for the intended architecture or use the
ordinary PTX build for a mixed device set. The optional library's
`deps` link points to the original build tree for additional Rust drivers.
The executables have both payloads embedded.

The pinned compiler's optional `--materialize-cubin` crashed in nvJitLink
on this installation. The separate assembly step uses the toolkit's
command-line assembler. The default PTX procedure remains available
without this step.

## Running a trajectory

The CLI always requires `--backend portable`, `--backend avx512` or
`--backend cuda`. CUDA uses visible ordinal 0 by default. Choose one
ordinal with `--device` or a comma-separated set with `--devices`.
All selected devices cooperate on the same trajectory. The lowest
ordinal owns the global arrays and must have reciprocal peer access to
each other ordinal. CPU worker counts apply to the CPU backends only.

```bash
bin=target/cuda/release
"$bin/rusty-md" --backend cuda --device 0 --check examples/fixed.rmd
"$bin/rusty-md" --backend cuda --devices 0 examples/fixed.rmd
tools/cuda-oxide.sh build --release --examples
"$bin/examples/argon" --backend cuda --device 0 morse
"$bin/examples/nep" --backend cuda --device 0
"$bin/examples/continuity" --backend cuda --devices 0 lj 5000
"$bin/examples/feedback" --backend cuda --device 0
```

The default is FP64. To try mixed precision for a CUDA NEP simulation,
set `RMD_CUDA_PRECISION=mixed` before starting the process. This applies
to the CLI and the Rust API. Pair forces stay in FP64. A model outside
the [tested envelope](CUDA_V010.md#setup-policy-for-the-mixed-trials)
uses the FP64 CUDA path. Check a new fit against independent energies,
forces and virials at matched coordinates. To force the FP64 control,
set `RMD_CUDA_PRECISION=fp64` or unset the variable.

```bash
RMD_CUDA_PRECISION=mixed "$bin/examples/nep" --backend cuda --device 0
```

In Rust use `Backend::cuda(&[0])?` or, for example, `Backend::cuda(&[0, 1])?`
and one host worker. The [argon example](../examples/argon.rs) requests
velocity generation in `SimulationSpec::start_with` and reads scalar
samples. [NEP](../examples/nep.rs) adds a device peak-force reduction.
[Continuity](../examples/continuity.rs) compares scalar and full-frame
callbacks across irregular segments. [Feedback](../examples/feedback.rs)
captures a group, prepares a moving sphere, drives the bath with live
expressions and a ramp, then requests one MSD and one point.

### Host and device boundaries

* Put source rows in `SimulationSpec` and pass repeats and any requested
  Maxwell temperature and seed through `Initialization`. Standalone
  `System` methods operate on host data. The compiler checks static
  dimensions, species, parameter ranges and representability. These
  checks include finite input velocities and thermal variances. It can
  use the repeated cell dimensions to validate analysis ranges.
  The GPU receives the source rows and original parameters. It builds
  the repeated system, generates any requested velocities, prepares the
  potential, constructs neighbors and evaluates the initial forces and
  thermostat, including for `--check`.
  Calling `Protocol::specification` explicitly requests host initial
  conditions. Use `Protocol::run` for script output alone or `execute`
  to also retrieve the final named results.
* `advance` waits for completion and checks status without downloading
  particle state. `run_samples` requests each scheduled scalar sample.
  At a period of one step on one device, it can read 16 records at
  once and deliver the callbacks in order. A failure still delivers
  all earlier completed records. If a callback panics, discard the
  CUDA simulation.
  `run` requests the complete system and forces for each `Frame` callback.
  The acceptance closure passed to `trial` also asks for the trial frame.
  The device computes its forces and thermodynamics before the callback.
  To keep the decision on the GPU, compile a `TrialCondition` with
  `trial_expression` and reuse it with `trial_if`.
* `Simulation::spatial` borrows the current boundary. On that view or
  the simulation, use `try_system`, `try_forces`, `try_sample` or
  `try_target_temperature` to request data and propagate transfer errors.
  `try_statistics` and `try_settings` are available on the simulation.
  A driven target can require a scalar read. The original infallible
  accessors panic on a failed transfer. Repeated reads of a system or
  force array share the same cached snapshot at an unchanged boundary.
  At a later boundary, a frame request reuses the cell, row metadata
  and storage when possible. A new frame between edits needs position,
  velocity and force vectors. After an edit it refreshes metadata too.
  [Frame and sample comparisons](#frame-and-sample-callbacks) measure
  the transfers and time for those requests.
* Use `set_temperature_expression`, `set_temperature_ramp`,
  `group_expression` and `geometry_expression` for numerical feedback.
  CPU closures such as `Group::live`, `Geometry::live` and
  `set_temperature_function` cannot be compiled into device code. CUDA
  rejects them when installing a controller or preparing the request.
  Direct calls to `Backend::nearest_displacements` and `wrap_positions`
  take explicit host inputs and return the requested vectors.

### Deciding a trial on the selected backend

The condition sees a full sample from the proposed system. A nonzero
result accepts it. This example assumes that the potential supports
carbon and the caller has chosen unwrapped candidate positions in Å.

```rust
use rusty_md::{Atom, Edit, Simulation};

fn try_sites(md: &mut Simulation, sites: &[[f64; 3]]) -> rusty_md::Result<()> {
    let carbon = md.group_expression("element C", &[], &[])?;
    let mut accept = md.trial_expression(
        "carbon.count <= 100 and max_force < 5", &[("carbon", carbon)],
    )?;
    for &p in sites {
        let edit = Edit::Insert(Atom::new("C", p)?);
        if md.trial_if(edit, &mut accept)?.is_some() {
            break;
        }
    }
    Ok(())
}
```

Rejection and evaluation errors preserve the live state, including
forces, counters, thermostat and next ID. The CUDA program rebinds
selection slots on species changes and grows its storage when needed.
The [trial driver](../tools/trial_bench.rs) compares rejected proposals
under a compiled condition with explicit frame callbacks.

```bash
tools/cuda-driver.sh tools/trial_bench.rs target/trials
target/trials cuda:0 1 511 100 predicate
target/trials cuda:0 1 511 100 callback
```

## Release verification

```bash
tools/test_cuda.sh 0
# On a host with both GPUs present and reciprocal peer access
tools/test_cuda.sh 0,1
```

This gate builds both release executables, checks their embedded PTX against
the source declarations and target, runs `--check` and a 200-step argon
script, executes the library and integration suites and evaluates the
independent image and histogram oracles. It also checks a
[1,000-step feedback history](VALIDATION.md#checking-a-feedback-history)
using saved particle states before and after each edit. The gate includes 30,000 exact
arithmetic cases from Python integers (including 6,000 translated bonds
and 6,000 force screens each in diagonal and tilted cells),
chain reversal and the generated multiple-species cutoff tests. It requires
Python 3.10+.
The gate sets `RMD_CUDA_REQUIRED` to the entire supplied list. The Rust
tests reject unavailable devices and check the number of active ranks.
The device test compares a force-free SVR trajectory, seeded velocity
generation and two insertion events across the selected partition and
each GPU alone. It separately compares interacting NEP environments,
including ZBL, at the ordinary numerical tolerances. For a changing
population, the selected devices use a buffered list while the first
GPU alone rebuilds every step. A rejected trial, deletion of a middle
atom and reinsertion with a new ID exercise cached reverse neighbors
and changes of row ownership. The test compares positions, velocities,
IDs, species, kinetic and potential energy, virial and every force
component. The old CPU case names in the translated and boundary tests
denote input variants. The required selection overrides those names.

On a Linux host with CUDA 13.5 CUPTI, set `RMD_CUDA_COVERAGE` to a new
directory to require the launch audit in the same gate. To run just
that audit after building the release binaries and examples above, use

```bash
python3 -B tools/cuda_coverage.py target/cuda-activity --devices 0
# On a two-device system
python3 -B tools/cuda_coverage.py target/cuda-activity-peer --devices 0,1
```

The audit compares the embedded PTX byte for byte across the CLI,
benchmark, region and trial clients, and feedback and NEP examples.
It compiles both clients against the selected release library. It
records fresh activity from all six programs and checks the exact
device set in every trace. The resulting `inventory.tsv` links the
[operation table](COVERAGE.md#operation-inventory) to each compiled
entry, launch count per device and contributing trace. An unknown
entry or a missing operation mapping fails the check.

For each trace, `partition.tsv` accounts for the neighbor and force
passes on every device. List reuse and overflow recovery both launch
the neighbor kernel. Isolated selections use filtered rows on the
primary. The audit requires a complete forward and reverse pass for
each NEP evaluation, one primary reduction per evaluation and one
join per peer per full-system evaluation. It also checks driver calls
for peer access and the stream waits on both sides of each exchange.
The tests in [test_cuda_binary.py](../tools/test_cuda_binary.py)
exercise the accounting with deliberately incomplete records.
Run the launch audit on the actual device set to verify execution.

For a periodic Boolean combination and a
periodic ellipsoid it also compares feedback, region draws, insertion
contacts and attempt counts to the portable backend. Repeated direct
draws at one boundary must share a single geometry setup and return
one 32-byte point and status record per draw. The generated
wide-basis networks exercise dispatch boundaries and have no
physical significance. The stress script checks five insertions, two
bulk deletions, seven measurement counts and a final XYZ selection.
A second script keeps the live temperature program, moving groups,
isolated thermodynamics and all four histories. Its 256 steps after
warmup must have no intermediate transfers, storage changes, host
polls or completed host waits. Each trace must show balanced device
allocations. Across 32 consecutive simulations in one process, the
audit also requires one primary-context retain and one stream creation
per selected GPU. The program keeps a common context owner alongside
the immutable module on each GPU. This lets the pinned runtime reuse
idle streams while concurrent simulations keep distinct streams and
working storage. The directory retains each input, log, CSV, trace
summary and the extracted module.

To run the standalone moving-frame and thermostat drivers with locally
prepared references, first follow [VALIDATION.md](VALIDATION.md).

```bash
tools/cuda-oxide.sh build --release
for driver in frames drift coupled bulk relaxation; do
    tools/cuda-driver.sh "tools/check_$driver.rs" "target/cuda/check-$driver"
done
export RMD_CUDA_REQUIRED=0 OMP_NUM_THREADS=1
target/cuda/check-coupled
target/cuda/check-frames
RMD_FRAME_SWEEP=1 target/cuda/check-frames tools/exact_frame.py --study \
    lj:triclinic/Ar_48 1x1x1 nve:35 0.6 1 5 35
RMD_FRAME_SWEEP=1 target/cuda/check-frames tools/lammps_frame.py --study \
    morse:triclinic/Ar_48 1x1x1 nhc:35:100 0.6 1 5 35
target/cuda/check-drift assets/extra/basis_29 40 650 3
target/cuda/check-drift assets/extra/basis_32 40 650 3
RMD_REFERENCE_PEAKS=1 python3 -B tools/shape_cases.py --projections --degrees --devices 0
python3 -B tools/check_precision.py --frames target/cuda/check-frames --devices 0
```

The last command needs the extra GaAs fit and the pinned NEP_CPU source.
It builds the [three close-contact references](VALIDATION.md#short-rows-large-layers-and-close-contacts).
Use `--reuse` for repeated checks. Both the in-cell and extended-precision
comparisons verify the complete device set in the frame driver's output.

Set `RMD_SUPPLIED=1` and `RMD_EXTRA_REFERENCES` to the directory of extra
reference frames to test the optional fits. Unset both for the public
corpus. The required suite never needs private files by default.

For the [extended thermostat checks](VALIDATION.md#ensembles),
use the same device selection and the drivers built above. The
chain sweep and the two LJ distributions need no extra models.
The first LJ command uses eight starts per setting. The next one uses
64 new starts. The last command requires the supplied FeCH input and
reports separate element temperatures.

```bash
export RMD_CUDA_REQUIRED=0 OMP_NUM_THREADS=1
RMD_CHAIN_SWEEP=1 RMD_CHAIN_LONG=1 tools/cuda-oxide.sh test --release \
    --test chain -- --nocapture --test-threads=1
unset RMD_BULK_CONFIRM
target/cuda/check-bulk
RMD_BULK_CONFIRM=1 target/cuda/check-bulk
target/cuda/check-relaxation
```

For an independent 100 fs integration from each initialized state,
run the [two serial references](VALIDATION.md#independent-integration-from-step-zero).
The default uses the public models and structures. The output directory
must be new.

```bash
python3 -B tools/check_integrators.py --backend cuda --devices 0 target/cuda/integration-0
```

### Checking storage across edits

Test a change in atom count together with an increase in neighbor
capacity. Use padding to expose writes that could otherwise land inside
an adjacent allocation. The driver below obtains the current test
executable from Cargo's log and runs the same case on GPU 0. Check
that the log reports one passing test, zero memory errors and zero
leaked bytes. This check uses the public fixtures.

```bash
set -euo pipefail
export PATH="$CUDA_TOOLKIT_PATH/bin:$PATH" RMD_CUDA_REQUIRED=0
log=$(mktemp)
case_name=pair_rows_follow_population_and_stride_changes
tools/cuda-oxide.sh test --release --test pairs -- --exact "$case_name" 2>&1 | tee "$log"
test_program=$(sed -n 's|^ *Running tests/pairs.rs (\(.*\))$|\1|p' "$log")
test -x "$test_program"
compute-sanitizer --tool memcheck --padding 1048576 --leak-check full \
    --error-exitcode 7 "$test_program" --exact "$case_name" --test-threads=1
```

For the release sanitizer suite, assemble the native package above, then run

```bash
tools/cuda-sanitize.sh 0 target/native89 target/sanitizer89
```

Choose a new log directory each time. This runs memcheck, initcheck, synccheck and racecheck. The packed NEP growth test covers repeated insertions into alternating buffers at unchanged row stride in both precision modes.

## Profiling release builds

The `profile-workers` and `profile` features measure CPU work.
With CUDA selected, `Statistics::active_workers` counts the selected
devices, the CPU profile counters stay at zero and `worker_profiles()`
is empty. The benchmark rejects `RMD_TRACE` for CUDA so that an empty
CPU timing cannot be mistaken for a device measurement.

`tools/cuda-trace.sh` uses CUDA 13.5 CUPTI activity records through the
driver's injection interface on Linux. It builds a separate C++17 shared
object. The simulation process is the ordinary release executable.
Provide a new trace filename, as the injector uses exclusive creation.

```bash
export CUDA_TOOLKIT_PATH=/opt/cuda
export RMD_INPUTS=tests/fixtures/synthetic
tools/cuda-trace.sh target/trace.csv target/cuda/release/rmd-bench \
    nep:FeC cuda 1 500 1 50 nhc 0.6 0
python3 tools/cuda_trace.py target/trace.csv --warmup 50 --steps 500 --resident --balanced
python3 -B tools/cuda_memory.py --devices 0 target/process-memory.csv \
    target/cuda/release/rmd-bench nep:FeC cuda:0 1 4000 1 500 nhc 0.6 0
python3 -B tools/check_cuda_binary.py target/cuda/release/{rusty-md,rmd-bench} \
    --arch sm_89 --extract target/release-module.ptx --trace target/trace.csv \
    --require initialize --require nep_assemble --require finish
python3 -B tools/cuda_occupancy.py target/cuda/release/rmd-bench \
    target/occupancy.csv target/trace.csv --devices 0
ptxas -arch=sm_89 --fmad=false -v -o target/rusty-md.cubin target/release-module.ptx
cuobjdump -sass target/rusty-md.cubin > target/rusty-md.sass
for tool in memcheck initcheck synccheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 7 target/cuda/release/rmd-bench \
        nep:FeC cuda 1 10 1 2 nhc 0.6 full:1
done
```

To capture the module that the driver actually loaded, set
`RMD_CUDA_MODULES` to a new empty directory. Each resource callback
saves its borrowed cubin immediately. Keep this audit separate from
timings. The following example compares the assembled instructions
with the driver output for a one-device process.

```bash
mkdir target/loaded
RMD_CUDA_MODULES="$PWD/target/loaded" tools/cuda-trace.sh target/loaded/cli.csv \
    target/cuda/release/rusty-md --backend cuda --device 0 examples/fixed.rmd
cuobjdump -sass target/loaded/*.cubin > target/loaded/cli.sass
cmp target/rusty-md.sass target/loaded/cli.sass
```

With a preassembled program, also compare its saved cubin byte for
byte to the packaged file. PTX JIT compilation can produce different
toolkit notes even when the instructions agree.

The report separates full-process activity from the integration window
through the last reduction or scale. Use `--resident` for an uninterrupted
segment without host observations or edits. It rejects intermediate
copies, allocations, stream and event queries, free-memory queries and
completed host synchronization. The final API status download follows
the integration window. Peer memory accesses inside kernels are separate
from explicit peer copy records. The `--balanced` check pairs device
allocation and release records across the process by device, address
and size. An incomplete trace can also fail this check.

CUPTI's allocation peak excludes the driver context and its module
resources. For a separate diagnostic replay, `cuda_memory.py` samples the
child's total GPU memory through NVML on Linux. Use the same CUDA-visible
ordinals for both programs. The sampler resolves each by UUID, records
per-device memory, temperature and SM clock every 10 ms by default, and
fails if it sees no resident bytes on any requested device. This sampled
peak is a lower bound. Run the executable directly for timing.

The SASS above is a local assembly of the embedded PTX for inspection.
Use the activity log to verify which kernels the binary executed.
Repeat `--trace` to combine workloads from the same build. The `--single`
check requires every declared kernel except the peer join. With `--all` it
requires every kernel and activity on at least two devices. The test-only
probes are absent from the production module.

`cuda_occupancy.py` loads the executable's embedded PTX through the
driver and queries each observed block size with zero dynamic shared
memory, as in the release kernels. `resource_limit_pct` is the maximum
resident warp fraction per SM. `grid_limit_pct` also limits the number
of warps to the whole launch grid across all SMs. Both are upper bounds.
For example, one warp on one SM can leave every other SM idle. The two
columns with the `cupti_` prefix retain the raw activity fields separately
from the driver's register and local memory attributes. On the test host
CUPTI reported zero local bytes even for functions with a stack frame.
Use the assembler output to distinguish stack size from spill traffic.

When checking a possible host wait inside a graph, retain the original
timestamps and match the operation and graph to their driver calls by
correlation ID. GPU activity and driver API records can disagree on
the relative time of a boundary. Before assigning a wait to the next
step, check that the host had already submitted it. Match the previous
graph, output read, wait and next graph in order.
Keep any unexplained overlap as a failed check.

### Following an interrupted neighbor rebuild

A submitted CUDA graph can outlive a capacity request from an earlier
step. In this case the remaining kernels see the request and return
without advancing state. After expanding the table, the backend
finishes the interrupted step from the original drift, then submits
the remaining steps. Counting each drift launch as an integration
step would overstate the work completed.

This applies to graphs that include a recurring computation, too.
Check the published sample count and values against separate steps.
One regression forces the fourth step of an eight-step recording
to grow the list and checks all 97 RDF contributions. Another
compares feedback across controller changes, edits and a failure.
See [device tests](../tests/device.rs) and
[protocol tests](../tests/protocol.rs).

Run the standalone [capacity check](../tools/check_cuda_resize.py) from
the repository root. It uses a new directory, the release benchmark
and one physical device. No external models or inputs are needed.

```bash
python3 -B tools/test_cuda_trace.py
scratch=$(mktemp -d target/resize.XXXXXXXX)
python3 -B tools/check_cuda_resize.py --device 0 "$scratch/check"
python3 -B tools/cuda_trace.py "$scratch/check/batch.csv" --balanced \
    --steps 80 --warmup 0 --rebuilds "$scratch/check/batch.steps" \
    --stepwise "$scratch/check/batch-step.csv" --interval 0
```

For a rebuild breakdown that also works with divergent trajectories,
use the diagnostic's own activity. The capture wrapper saves the digests
of both outputs together in `batch-step.csv.work`. The reader verifies
the digests, requires one launch per completed step and accounts for any
resumption. Use this mode to classify work. Synchronization after every
step perturbs timings.

```bash
python3 -B tools/cuda_trace.py "$scratch/check/batch-step.csv" --balanced \
    --steps 80 --warmup 0 --rebuilds "$scratch/check/batch.steps" --same-run
```

Only combine two traces when the simulation replays exactly within the
same build and precision policy. Never use a different backend, release
or policy to infer rebuild times.

For another fixed-size `rmd-bench` command, first capture its unmodified
CUPTI trace. Repeat the command with `RMD_REBUILD_STEPS` naming a new
file and capture this second trace separately. Use one repetition.
Pass the two CSV files in the order above. Use the same warmup,
steps and output argument as the benchmark, including the `full:`
prefix for tensor observations. The stepwise replay sends a completion
request after every step. Its timestamps have no role in the reported
durations.

The [reader](../tools/cuda_resize.py) aligns each direct kick with the
diagnostic rebuild and the absolute sample or run boundary. It checks
allocated and released volumes, control uploads and downloads, including
the extra bytes requested for a sample. With every-step output it
recognizes aligned blocks of 16 and checks the length of each interrupted
read. An energy block takes 912 bytes and a tensor block takes 2,064,
including the 16-byte status. A resumed step gets its own read.
The reader keeps all intervening launches
and the host allocation delay in the resized step's elapsed span.
Ordinary and rebuild medians exclude such steps. Whole-process counts
include every launch, copy, allocation and synchronization. Use
`--resident` only for an uninterrupted observation-free interval.
Collect [unprofiled timings](#interleaved-trajectory-measurements)
separately from these diagnostics.

### Hardware counters on a single GPU

Use [cuda_counters.py](../tools/cuda_counters.py) with Python 3.11 or
newer, a C++20 compiler and a CUDA 13.5 toolkit that includes
`extras/CUPTI/samples`. The NVIDIA driver must allow performance
counter access. Start from the regular release build and give the
tool a new output directory. This example uses a public test fixture.

```sh
export CUDA_TOOLKIT_PATH=/opt/cuda
RMD_INPUTS=tests/fixtures/synthetic python3 -B tools/cuda_counters.py \
    --pc --metrics sm__cycles_elapsed.avg,sm__warps_active.avg.pct_of_peak_sustained_active,dram__bytes.sum \
    target/counters-nep nep:FeC cuda:0 1 32 1 10 nhc 0.6 full:1
```

The arguments after the directory are those of `rmd-bench`. Select
one visible device, one host worker and one repetition. Use `--release`
before the directory to point to a different CUDA release directory.
Run with the kernel declarations from the same revision as the release.
For a packaged release the tool also checks both binaries against the
exact `rusty_md.cubin` beside the benchmark and records its SHA-256.
Set `CUDA_DISABLE_PTX_JIT=1 CUDA_CACHE_DISABLE=1` to require native code.
Each `--metrics` group must fit one hardware pass. Repeat the option
for additional groups. Counter names and availability depend on the
GPU and installed driver. A missing privilege or an incomplete pass
fails the command.

For per-kernel counters use short runs. Each `--nodes` group includes
two additional metrics for the block and warp counts. It must fit
a single pass too. The number of profiling ranges grows with the
number of launches, including those in warmup.

```sh
export CUDA_TOOLKIT_PATH=/opt/cuda
RMD_INPUTS=tests/fixtures/synthetic python3 -B tools/cuda_counters.py \
    --nodes sm__inst_executed.sum,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum \
    target/counters-launches nep:FeC cuda:0 1 16 1 8 nhc 0.6 full:1
```

The tool checks that the original executable and its instrumented
client contain identical PTX. It runs the original as a control, then
starts a fresh process for each group and for `--pc`. The
[CUPTI host code](../tools/cuda_counters.cpp) runs at benchmark phase
boundaries. Whole-window counters and PC sampling start after warmup.
Per-launch profiling begins **before graph capture**, with kernel
replay enabled. This includes warmup. Each pass records its own activity
in `nodes-*.activity.csv`. The reader verifies each kernel name, phase,
grid, register count and ordinal against a separate timed activity trace.
It checks the block and warp counters against each pass's actual launches.
CUPTI can omit timestamps during replay and insert `WaitNs` kernels on a
private stream. The `activity_us` column in `nodes-*.csv` therefore comes
from the timed activity trace. This mapping requires a repeatable
single-stream schedule with numeric CUPTI range labels.

Every process must match the control on all reported trajectory fields,
including rebuilds, neighbor entries and final kinetic energy. The output
directory contains the raw counter images, logs, any requested instruction
samples and, on success, `results.json`. Use uninstrumented trials for
wall time. Compare full windows and individual kernels separately.

An instruction sample records a warp's current instruction and
scheduler state. A sample with a reason ending in `_not_issued`
also counts toward the corresponding reason without that suffix.
The reader checks this subset, the program counter count and the
total sample count. It rejects dropped samples. CUPTI includes
[non-user samples](https://docs.nvidia.com/cupti/13.5.0/api/structCUpti__PCSamplingData.html)
in its total without supplying instruction records. The report lists
these as `non_user` and checks that adding them to the application
`samples` gives `all_samples`. See the
[NVIDIA CUPTI guide](https://docs.nvidia.com/cupti/13.5.0/main/main.html)
for definitions and interpretation.

## Interleaved trajectory measurements

Use unprofiled release executables. The example compares public 0.3.0
(`03e91cf`) with the current release using the same toolchain, architecture,
commands, warmup boundaries and physical inputs. It uses FP64 by default.
The earlier control `627c93e` in the historical CUDA study was a 0.2.1
development build. For the native 0.4.0 mixed configuration and its
separate fitted-model results, see the [release notes](RELEASE-0.4.0.md).
Start at the repository root with the [toolchain](#toolchain) installed
and the selected toolkit and architecture exported.

```bash
set -euo pipefail
unset RMD_CUDA_PRECISION
cargo build --release --locked --offline
tools/cuda-oxide.sh build --release
INITIAL_REV=03e91cfb1d9f50086dc25f19258e68d7fd224946
mkdir target/cuda-control
git archive "$INITIAL_REV" | tar -x -C target/cuda-control
export INITIAL_TARGET="$PWD/target/cuda-control/target/cuda"
RMD_OXIDE_ROOT="${RMD_OXIDE_ROOT:-$PWD/target/oxide-42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e}" \
    CARGO_TARGET_DIR="$INITIAL_TARGET" target/cuda-control/tools/cuda-oxide.sh build --release
INITIAL_BENCH="$INITIAL_TARGET/release/rmd-bench"
INITIAL_CLI="$INITIAL_TARGET/release/rusty-md"
```

With both current executables built at HEAD, the following runs the
small public matrix. Adjust the ordered list of physical cores for the
host. Choose new output directories for each experiment.

```bash
export RMD_INPUTS=tests/fixtures/synthetic
common=(--suite public --cpu HEAD target/release/rmd-bench --cpus 0,1,2,3)
python3 -B tools/trajectory_comparison.py target/cpu-tuning \
    "${common[@]}" --tune 1 2 4 --repeats 5
python3 -B tools/trajectory_comparison.py target/comparison \
    "${common[@]}" --workers target/cpu-tuning/workers.csv \
    --initial "$INITIAL_REV" "$INITIAL_BENCH" --cuda HEAD target/cuda/release/rmd-bench \
    --devices 0 --repeats 7
```

With a peer-connected pair use `--devices 0 0,1` for separate single and
two-device trials. For the supplied corpus unset `RMD_INPUTS` and use
`--suite main held sustained` in both calls. The tuning stage chooses the
lowest median short-run time for each CPU backend and workload. The
measurement stage verifies input and CPU binary hashes, interleaves
separate processes and rotates their order between repetitions.
`manifest.json` records executable and input hashes, commands and
affinity. `startup.csv` separates the first context and module load per
CUDA build and selection from the timed processes. `trials.csv` records
every completed run. `summary.csv` gives medians and median absolute
deviations. `setup_us` includes the initial force, `first_run_us` covers
the warmup segment, and `us_step` covers the subsequent synchronized
trajectory with its requested scalar observations. `process_s` includes
process creation, file parsing, setup, warmup, execution and exit. Disk
output protocols require separate CLI measurements.

### Frame and sample callbacks

The [frame driver](../tools/frame_bench.rs) runs `Simulation::run` or
`run_samples` with `Sampling::Full` and an identical period. It reports
one synchronized measurement per invocation. Both modes use a 0.25 fs
timestep, 0.6 Å skin and SVR with 100 fs coupling. The `lj` input is
an argon XYZ file at 35 K. For `nep` supply a directory containing
`model.xyz` and `nep.txt`. That mode uses 110 K. The last three
arguments set the period, warmup and measured steps. Choose positive
values with at least one observation in each phase.

```bash
cargo build --locked --offline --release
rustc --edition 2024 -O -Dwarnings -L dependency=target/release/deps \
    --extern rusty_md=target/release/librusty_md.rlib tools/frame_bench.rs -o target/frame-cpu
tools/cuda-driver.sh tools/frame_bench.rs target/frame-gpu
for mode in sample frame; do
    target/frame-cpu portable 1 lj tests/fixtures/synthetic/models/orthorhombic/Ar_500.xyz "$mode" 1 100 1000
    target/frame-cpu avx512 4 lj tests/fixtures/synthetic/models/orthorhombic/Ar_500.xyz "$mode" 1 100 1000
    target/frame-gpu cuda:0 1 lj tests/fixtures/synthetic/models/orthorhombic/Ar_500.xyz "$mode" 1 100 1000
    target/frame-gpu cuda:0 1 nep tests/fixtures/synthetic/nep/FeC "$mode" 100 100 1000
done
```

The kinetic energy in the CSV is the final binary64 bit pattern.
Compare the two modes at the same worker or device configuration.
Reported wall times include callback
delivery. The closures pass the values to `black_box` and count calls.

### Complete scripts and output

Use the same releases for the CLI. Set `INITIAL_CLI` to the earlier
`rusty-md` path. Each pair of RDF scripts verifies identical final state,
thermodynamics and XYZ bytes with and without the RDF observations. The
two variants use the same CPU worker count. This example uses public
models and a subset of the available scripts.

```bash
common=(--cpu HEAD target/release/rusty-md --cpus 0,1,2,3
        --models tests/fixtures/synthetic/nep
        --cases carbon.io growth.rdf feedback observations)
python3 -B tools/script_comparison.py target/script-tuning \
    "${common[@]}" --tune 1 2 4 --steps 1000 --repeats 3
python3 -B tools/script_comparison.py target/scripts \
    "${common[@]}" --workers target/script-tuning/workers.csv \
    --initial "$INITIAL_REV" "$INITIAL_CLI" --cuda HEAD target/cuda/release/rusty-md \
    --devices 0 --steps 3000 --repeats 5
```

Omit `--models` and `--cases` in both calls to run the full set against
locally supplied models. The driver requires Python 3.11 or newer and
Linux affinity. It records inputs and commands, retains one complete
output sample per measured configuration and checks repeat hashes.
`raw.csv` includes the warmup process at repetition zero. `summary.csv`
uses the subsequent complete process times. The feedback case runs
five times the requested number of steps. Production includes another
1,000 NVT steps before the ensemble switch. The step count in each row
includes both segments. The slab growth, exchange and observation stress
cases deliberately accelerate edits. They do not measure a physical
carbon supply rate.

### Measuring individual analyses

Compile the same standalone client against each archived release library.
For example, set `INITIAL_TARGET` to an absolute path containing the
initial build's `release/librusty_md.rlib` and `release/deps/`. Run
from the current source checkout.

```bash
CARGO_TARGET_DIR="$INITIAL_TARGET" tools/cuda-driver.sh \
    tools/observable_bench.rs target/initial-observables
tools/cuda-driver.sh tools/observable_bench.rs target/current-observables
python3 -B tools/compare_observables.py --drivers \
    target/initial-observables target/current-observables \
    --supplied --backends cuda --devices 0 --repeats 5 \
    --raw target/observables.csv
```

The client reverses IDs to exercise the displacement cohort. Use
`--supplied` when comparing across the change to ID-keyed initial
velocities in design 0.9. It sets identical nonzero binary64 velocities
before setup and checks MSD, diffusion and viscosity after one ballistic
step. Both modes exclude the first ten observations of each quantity.
Costs include the requested scalar read. The related clients
`tools/spatial_bench.rs` and `tools/rdf_bench.rs` time group queries,
accepted edit pairs and fixed or post-edit histograms. For the RDF
client name each executable `rdf-bench` in a separate directory and
pass those directories to `tools/rdf_compare.py`.

Use the region client to time each of the seven primitives, Boolean
combinations and periodic images on the same skew lattice. The optional
third argument to `cuda-driver.sh` selects an archived directory that
contains both `librusty_md.rlib` and `deps/`.

```bash
tools/cuda-driver.sh tools/region_bench.rs target/region-bench
target/region-bench cuda:0 1 combined 511 feedback 1200
target/region-bench cuda:0 1 ellipsoid 511 insert 100
target/region-bench portable 1 ellipsoid 511 insert 100
```

Choose `sphere`, `block`, `prism`, `cone`, `cylinder`, `clipped` (a
plane through a sphere), `periodic` (a translated sphere), `ellipsoid`
or `combined`. The client measures four operations.

* `feedback` times full NHC steps with a live count in the target after
  100 warmup steps. The other modes exclude 12 warmup calls.
* `select` requests a count after each new step and times just the query.
* `draw` returns a uniform point at fixed particle coordinates.
* `insert` measures placement with an avoidance check, insertion and
  deletion, including both new force evaluations. The CSV records all
  proposal attempts including warmup. The checksum omits warmup.

Direct samples of MSD, diffusion and viscosity read 48 bytes including
status and time metadata. The history remains on the device. RDF reads
the header and bins after validating the normalization. An explicit
group count or kinetic energy reads 8 bytes, temperature reads 16
including the count, and mass, center and gyration radius use 40 bytes
together. Repeated requests can use these values until the step,
population or expression inputs change. Reading IDs downloads the
ordered signed IDs after obtaining the count. An immutable group
capture keeps its list on the device.

## Physical peer tests

The primary GPU owns the integration state, global reductions and
edit decisions. Each selected GPU computes a disjoint range of central
rows using full environments. Rebuilding can change storage, and
changing the population can shift the ranges. The primary gathers
reverse gradients through peer pointers. GPU counts can change launch
shapes, but the atom ID and event counter for a random draw are
independent of this partition. Run the required gate for each
configuration to test the draws and the full physical state under
changes of ownership.

For the single-device run, the binary reported only one visible
device and rejected both the missing ordinal and the requested
pair. On another host, test the two standalone ordinals first to
distinguish device eligibility from peer access.

The following commands require two physical GPUs with reciprocal
peer access, the [pinned compiler setup](#toolchain) and
Linux CUPTI. The generated inputs need a checkout of
[NEP_CPU](https://github.com/brucefan1983/NEP_CPU/tree/9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa)
at `target/reference/NEP_CPU`. The shape driver uses a temporary
source copy. Choose an architecture supported by both devices and
give every process the same visible device set.

```bash
set -euo pipefail
export CUDA_TOOLKIT_PATH=/opt/cuda CUDA_OXIDE_DEVICE_ARCH=sm_80
export PATH="$CUDA_TOOLKIT_PATH/bin:$PATH"
git -C target/reference/NEP_CPU cat-file -e 9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa^{commit}
unset RMD_INPUTS RMD_CUDA_REQUIRED RMD_SUPPLIED RMD_EXTRA_REFERENCES
out=$(mktemp -d target/peer.XXXXXXXX)
nvidia-smi topo -m > "$out/topology.txt"
for direction in r w; do
    nvidia-smi topo -p2p "$direction" > "$out/peer-$direction.txt"
done
for ids in 0 1 0,1; do
    RMD_CUDA_COVERAGE="$out/trace-$ids" tools/test_cuda.sh "$ids"
    RMD_REFERENCE_PEAKS=1 python3 -B tools/shape_cases.py --projections --degrees --devices "$ids"
done
bin=target/cuda/release
rustc +1.99.1 --edition 2024 -Dwarnings -O tools/check_observations.rs -o "$out/check-observations"
"$out/check-observations" "$bin/rusty-md" "$out/stress" 50000 --backend cuda --devices 0,1
export RMD_INPUTS=tests/fixtures/synthetic
for ids in 0 1 0,1; do
    cmd=("$bin/rmd-bench" nep:FeC "cuda:$ids" 1 500 1 50 nhc 0.6 0)
    tools/cuda-trace.sh "$out/step-$ids.csv" "${cmd[@]}"
    python3 -B tools/cuda_trace.py "$out/step-$ids.csv" --warmup 50 --steps 500 --resident --balanced
    python3 -B tools/cuda_memory.py --devices "$ids" "$out/memory-$ids.csv" "${cmd[@]}"
    for tool in memcheck initcheck synccheck racecheck; do
        compute-sanitizer --tool "$tool" --error-exitcode 7 "${cmd[@]}"
    done
done
unset RMD_INPUTS
```
