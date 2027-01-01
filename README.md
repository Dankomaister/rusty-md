# rusty-md

Run molecular dynamics for a single periodic system from a [script](docs/PROTOCOL.md) or the Rust API. Equilibrate under NVT, start NVE production in place, change the target temperature, schedule measurements, follow atom groups, or insert and remove atoms in moving regions. Each trajectory retains its force evaluator and CPU worker team or CUDA device resources across runs.

**rusty-md 0.4.0** targets a few hundred to a few thousand atoms. It supports Lennard-Jones, Morse, NEP4 and NEP4 with universal ZBL. The [design](DESIGN.md) and [implementation notes](docs/ARCHITECTURE.md) describe the specialized velocity Verlet integrators.

See the [0.4.0 release notes](docs/RELEASE-0.4.0.md) for CUDA settings, measured throughput, precision limits and correctness fixes. The design document has its own version, v0.10.

## Quick start

Install Rust 1.89 or later. From the repository root, cache the locked dependencies, build and run a fixed-count simulation of a 108-atom argon crystal.

```sh
cargo fetch --locked
cargo build --locked --offline --release
target/release/rusty-md --backend portable --workers 4 --check examples/fixed.rmd
target/release/rusty-md --backend portable --workers 4 examples/fixed.rmd
```

The first fetch uses the network, including for the optional NVIDIA Git source. CPU builds and tests need only the Rust toolchain and the cached sources. The check initializes the selected backend, neighbors, thermostat and forces without advancing or writing files. The simulation prints step, time in fs, atom count, temperature in K and kinetic, potential and total energies in eV at steps 0, 50, 100, 150 and 200. This example starts with Maxwell velocities at 35 K. Under NVE, the kinetic temperature changes as the crystal exchanges kinetic and potential energy.

Choose **one backend explicitly**. `--backend portable` uses portable CPU code. On compatible x86-64 machines, try `--backend avx512` with the same input. CPU worker counts include the caller and default to one. Paths inside an input are relative to that file.

### NVIDIA CUDA

Follow the [pinned cuda-oxide setup](docs/CUDA.md#toolchain) with Rust 1.99.1 and set the target architecture for your GPU. Build with the device compiler and use the same script.

```sh
tools/cuda-oxide.sh build --release
target/cuda/release/rusty-md --backend cuda --device 0 --check examples/fixed.rmd
target/cuda/release/rusty-md --backend cuda --device 0 examples/fixed.rmd
tools/test_cuda.sh 0
```

CUDA uses FP64 by default. To request mixed precision for eligible NEP4 models, run this example with the bundled synthetic model after the CUDA build.

```sh
tools/cuda-oxide.sh build --release --examples
RMD_CUDA_PRECISION=mixed target/cuda/release/examples/nep --backend cuda --device 0
```

The precision setting applies to the CLI and the Rust API. Check new models at matched coordinates against FP64 before using mixed precision. See [model selection and limitations](docs/RELEASE-0.4.0.md#precision-and-limits).

CUDA defaults to visible device 0. Use `--devices 0,1` for one trajectory distributed over two peer-connected GPUs. The CUDA CLI takes no `--workers` option. An unavailable backend, device or required peer link is an error. The [operation inventory](docs/COVERAGE.md) records the single-GPU evidence and outstanding multi-GPU checks.

For small systems, check the CPU worker count on your own input before choosing a backend. The [comparison guide](docs/CUDA.md#interleaved-trajectory-measurements) runs the same public workloads with both CPU paths and two CUDA builds. The [device audit](docs/CUDA.md#release-verification) checks which kernels actually ran. Physical multi-GPU operation and scaling remain unverified.

## Run a protocol

```sh
target/release/rusty-md --backend portable --workers 4 examples/production.rmd
target/release/rusty-md --backend portable --workers 4 examples/ramp.rmd
target/release/rusty-md --backend portable --workers 4 examples/sinusoid.rmd
target/release/rusty-md --backend portable --workers 4 examples/growth.rmd
target/release/rusty-md --backend portable --workers 4 examples/regions.rmd
```

| Example | What to look for |
| --- | --- |
| [Production](examples/production.rmd) | Equilibrate for 3 ps under stochastic velocity rescaling (SVR). Switch to NVE and measure displacement from the switch for 5 ps. |
| [Ramp and hold](examples/ramp.rmd) | Heat dilute Ar from 300 K to 1,300 K in 10 ps, then hold for 2 ps. |
| [Sinusoid](examples/sinusoid.rmd) | Drive a four-link Nosé–Hoover chain (NHC) through two 10 ps cycles. Compare prescribed and kinetic temperatures. |
| [Moving region](examples/regions.rmd) | Follow the Fe center and size, insert every three steps, count nearby guests and measure the original atoms' displacement. |
| [Growth](examples/growth.rmd) | Insert C into an Fe system every 40 fs. Delete the oldest carbon every 40 steps. Replace `target/growth.xyz` with five ID-bearing frames. The last contains IDs 0, 7, 31, 90, 93 and 94. |

These short examples illustrate the commands. The growth network is a synthetic test fixture with no physical validity. Choose a suitable model, timestep, equilibration period and production length for your application.

An ensemble command takes effect at the current state, after the preceding run's due events. A switch preserves time, atom IDs, velocities, forces, neighbor history and existing measurements. Declare a new measurement where you want its origin. For example, after `system`, `potential` and `timestep` in the argon input, use

```text
ensemble nvt svr temperature 35 K tau 100 fs seed 7301
run 3 ps
ensemble nve
compute msd as displacement every 100 steps
output print step displacement.lag displacement temperature total every 500 steps
run 5 ps
```

Both NVT thermostats accept a constant, a linear ramp or a dynamic expression. The following lines illustrate alternative programs for a system suitable for high temperatures.

```text
ensemble nvt svr temperature 300 K to 1300 K over 10 ps tau 100 fs seed 7301
run 12 ps
let dynamic target = 1300 + 100 * sin(2 * pi * time / 10000)
ensemble nvt nhc temperature target K tau 100 fs
output print step (time - dt) target_temperature temperature every 250 steps
run 20 ps
```

Time is absolute in fs. A ramp starts at the command and holds its endpoint. The integrator uses one target from each step's starting state. After the step, `target_temperature` gives the applied value and `temperature` gives the measured response. Changing the output interval leaves the trajectory and random draws unchanged. See [the measured response of an ideal gas](docs/VALIDATION.md#prescribed-and-measured-temperature). The [language guide](docs/PROTOCOL.md) covers feedback, control flow, event ordering, input protection and equilibrium assumptions.

An RDF averages normalized frames and counts every periodic image of distinct atoms inside its cutoff. MSD and the Einstein diffusion estimate follow surviving IDs. A membership change restarts the single-origin shear viscosity integral at the next sample. See [definitions, units and limitations](docs/PROTOCOL.md#definitions-and-changes-in-membership) before interpreting these quantities.

## Groups and regions

A static group captures IDs at declaration. A dynamic group matches the current atoms when read. Geometry can change with either membership policy. For example, the following commands define an Fe-only source in the [noninteracting example](examples/regions.rmd).

```text
group dynamic iron element Fe
let dynamic size = 0.5 * sqrt(5 / 3) * iron.rg
region feed sphere center iron.com_x iron.com_y iron.com_z A radius size A
modify insert C in feed seed 73 temperature 1500 K avoid group iron 0.6 A avoid element C 0.35 A attempts 1000 every 3 steps
```

The example distances and zero-strength potential are for testing. The sphere resolves immediately before each insertion, once across all retries. Sampling is uniform by volume conditional on the requested minimum distances. The [spatial language and Rust API](docs/PROTOCOL.md#regions-groups-and-selections) also cover tilted cells, Boolean solids, scoped analyses, filtered XYZ and transactional bulk removal.

## Library examples and checks

```sh
cargo test --locked --offline
cargo test --locked --offline --features profile
cargo doc --locked --offline --no-deps
cargo run --release --locked --offline --example argon -- --backend portable lj 4
cargo run --release --locked --offline --example argon -- --backend portable morse 4
cargo run --release --locked --offline --example nep -- --backend portable tests/fixtures/synthetic/nep/FeC 4
cargo run --release --locked --offline --example nep -- --backend portable tests/fixtures/synthetic/nep/YC 4
cargo run --release --locked --offline --example continuity -- --backend portable lj 5000 4
cargo run --release --locked --offline --example feedback -- --backend portable
```

[Argon](examples/argon.rs) runs a triclinic crystal with NHC. [The NEP example](examples/nep.rs) takes a directory containing `nep.txt` and `model.xyz` and reports energies and peak forces across two SVR segments. [Continuity](examples/continuity.rs) takes `lj` or a NEP directory, at least 400 steps and a worker count. It compares an uninterrupted trajectory with irregular segments on the selected backend and reports temperature statistics by element. Global temperature control can leave different groups at different temperatures.

## Running a trajectory

Use the `rusty_md` library from a local example or reference this repository by path from an application.

```rust
use rusty_md::{Backend, Ensemble, Initialization, Potential, Sampling, SimulationSpec, System};

fn main() -> rusty_md::Result<()> {
    let system = System::read_xyz("examples/argon-fcc.xyz")?;
    let potential = Potential::LennardJones { epsilon: 0.01032, sigma: 3.405, cutoff: 8.5 };
    let mut spec = SimulationSpec::new(system, potential);
    spec.ensemble = Ensemble::Svr { temperature: 35.0, tau: 100.0, seed: 7301 };
    let (backend, workers) = (Backend::Portable, 4);
    let mut md = spec.start_with(backend, workers, Sampling::Energy(100), Initialization {
        repeats: Some([3, 3, 3]),
        thermal: Some((20.0, 4815)),
    })?;
    md.advance(3000)?;
    md.set_ensemble(Ensemble::Nve)?;
    let initial = md.try_sample()?.unwrap().total_energy().unwrap();
    md.run_samples(5000, |s| {
        println!("{} fs   {} K   ΔE = {} eV", s.time, s.temperature,
                 s.total_energy().unwrap() - initial);
    })?;
    assert_eq!(md.try_statistics()?.force_evaluations, 8001);
    Ok(())
}
```

For CUDA change the tuple to `(Backend::cuda(&[0])?, 1)` or `(Backend::cuda(&[0, 1])?, 1)` in a device build. Replication and thermalization run on the chosen backend. `advance`, `run_samples` and `run` honor the same absolute sampling interval. On CUDA, `run_samples` requests scalar observations and `run` requests complete host frames. See [host and device boundaries](docs/CUDA.md#host-and-device-boundaries).

During NVT, call `set_temperature_ramp` or `set_temperature_expression` for a driven segment. The [feedback example](examples/feedback.rs) combines live geometry, group membership and a ramp. CPU backends additionally accept Rust closures. See [the Rust equivalents](docs/PROTOCOL.md#rust-and-diagnostics). Keep the simulation to continue with the same forces, neighbor history, random stream and thermostat. Constructing a new simulation from the final positions and velocities starts a new trajectory.

* `Simulation::new` computes the initial force once. Step zero is available through `sample()` whenever sampling is enabled. Run callbacks start at the next scheduled step. A callback borrows the system and forces in the input atom order. Copy only what you need to keep.
* `system()` and `forces()` give the current state even between samples. `sample()` returns `None` there. `statistics()` reports cumulative work including setup. If numerical integration fails, discard that simulation and adjust the initial state, model or timestep.
* `Settings::default()` selects portable CPU, one worker, 1 fs, 0.6 Å skin, NVE and full output every step. Choose the timestep for the actual physics. A larger skin trades more distance tests for fewer list builds.
* `Settings::workers` includes the caller. For the small systems targeted here, try one worker and several cores sharing one last-level cache. The fastest team depends on the system, the force law and the CPU.
* Use `Backend::Avx512` when `Backend::Avx512.is_available()` is true. An explicit unsupported request fails during setup. Normal builds isolate these instructions. Avoid global target CPU flags if distributing a portable binary.

| Sampling | At step zero and every interval |
| --- | --- |
| `None` | No sample |
| `Kinetic(n)` | Kinetic energy, measured temperature and optional NVT target |
| `Energy(n)` | Kinetic quantities and potential energy |
| `Full(n)` | Both energies, temperature and configurational virial |

All NVT samples are taken after velocity scaling. Chain runs also report the thermostat contribution in `bath_energy`. `total_energy()` returns the physical energy only. A thermostat may still require kinetic energy on an unsampled step.

## Particle edits from Rust

Between calls to `run` or `advance`, use `md.insert(atom)?` to append an atom and `md.delete(id)?` to remove one by ID. For example, in a system with room for an additional Ar atom at the given position,

```rust
use rusty_md::{Atom, Edit};

let mut atom = Atom::new("Ar", [12., 8., 4.])?;
atom.velocity = [0.001, 0., 0.];
let id = md.insert(atom)?;
md.advance(20)?;
md.delete(id)?;

let proposal = Edit::Insert(Atom::new("Ar", [16., 8., 4.])?);
let accepted_id = md.trial(proposal, |frame| {
    frame.sample.potential.unwrap() < 0.
})?;
```

The example predicate illustrates the transaction API. A scientific Monte Carlo protocol must supply its own acceptance rule. A trial callback receives full quantities for the proposed state. Rejection returns `None`. Invalid changes return an error, including removal of the last atom, unsupported NEP elements, periodic overlaps and leaving SVR with zero kinetic energy. Both outcomes preserve the trajectory and its cached force.

Every accepted change updates forces immediately. Positions, velocities, masses and IDs of surviving atoms stay intact. The step, time, sampling schedule and SVR stream continue. The chain keeps its coordinates and friction rates and updates its inertia and subcycling for the new system. The [implementation notes](docs/ARCHITECTURE.md#changing-the-atom-set) explain buffer reuse and what work is counted.

## Physics and inputs

Use Å, fs, amu, eV and K. Positions are unwrapped, velocities in Å/fs, forces in eV/Å and total configurational virials in eV. For an affine strain of both positions and cell, `W[a][b] = −∂U/∂ε[b,a]`. All runs use 3N degrees of freedom. `System::thermalize` draws independent Maxwell velocities without removing center-of-mass motion.

* Create a fully periodic, fixed orthorhombic or triclinic cell with `Cell::orthorhombic` or `Cell::new`. Lattice vectors are **rows**. `System::new` uses elemental masses and zero velocities. Override masses and velocities before setup as needed. `replicate([a,b,c])` tiles the system along lattice vectors.
* `System::read_xyz` reads the first extended XYZ frame. Supply a quoted `Lattice` with nine numbers, then the atom rows. The default schema is `species:S:1:pos:R:3`. A `Properties` schema can reorder columns and include `mass:R:1` and `vel:R:3`. A declared `id:I:1` column must contain unique signed 64-bit integers, including any zero or negative IDs. Without it, IDs are 1 through N in file order. Unrelated columns, including stored forces, are ignored. If supplied, `pbc` must specify full periodicity.
* `system.write_xyz(&mut writer)?` writes one extended XYZ frame, including `id:I:1`, unwrapped positions, velocities, masses and the lattice. Reuse a buffered writer to save a trajectory. The file captures the current atoms only. Reading it back starts a new trajectory without thermostat, neighbor or deleted-ID history. Use `System::swap_atoms` to exchange whole rows before setup. Replication preserves the first cell’s IDs and gives copies fresh ones.
* `Potential::LennardJones { epsilon, sigma, cutoff }` and `Potential::Morse { depth, alpha, equilibrium, cutoff }` use one parameter set for all pairs. Both are truncated and unshifted. Energy can jump when a pair crosses the cutoff. At the cutoff itself, energy and force are zero.
* The list includes every periodic image within or on the buffered radius, except the atom's own zero image. Movement beyond half the skin triggers a rebuild. Exact periodic overlaps fail before evaluation. See [boundary handling](docs/ARCHITECTURE.md#three-distinct-boundary-decisions) for how these tests use the original coordinates and integer images.
* Pass a loaded `Nep4` directly to `Simulation::new`. Element symbols are matched case-sensitively. Model files may have more species than the system. Cloning the model shares the input weights. See [model format and limits](docs/ARCHITECTURE.md#nep4-models).
* `Ensemble::Nve`, `Ensemble::NoseHoover { temperature, tau }` and `Ensemble::Svr { temperature, tau, seed }` work with every potential and backend. Coupling time `tau` is in fs. SVR requires positive kinetic energy initially and before each rescaling. The seed and absolute step determine each draw.
* The four-link chain starts at rest on entry. With unchanged coupling time, its coordinates and rates persist through target changes. It [chooses the subcycle count](docs/ARCHITECTURE.md#ensembles) at setup, after an edit and when the target changes. Subcycles cost no extra forces. For strong coupling or far-from-equilibrium starts, [check convergence](docs/VALIDATION.md#four-link-thermostat-transient) by reducing the timestep.

## Measurement and validation

The [execution guide](docs/NATIVE.md) and [coverage table](docs/COVERAGE.md#operation-inventory) connect scientific operations to CPU paths, device kernels and regression tests. The [script benchmarks](docs/SCRIPT_BENCHMARKS.md) separate integration, startup, analysis and file output. To time full MD steps with the public synthetic inputs, run

```sh
cargo run --release --locked --offline --bin rmd-bench -- --help
RMD_INPUTS=tests/fixtures/synthetic target/release/rmd-bench lj:orthorhombic/Ar_500 portable 4 3000 5
RMD_INPUTS=tests/fixtures/synthetic target/release/rmd-bench nep:C portable 4 500 5
```

See the [independent reference fixtures](tests/fixtures/README.md) and [numerical validation](docs/VALIDATION.md). Historical [fixed-count comparisons](docs/PROTOCOL_PERFORMANCE.md), [CPU results](docs/RESULTS.md), [scaling study](docs/STUDY.md) and [initial measurements](docs/PERFORMANCE.md) refer to development commits and supplied inputs kept outside the public history.

## License and inputs

The rusty-md code is available under the [MIT License](LICENSE), copyright © 2026 Daniel Hedman. The public examples and tests use project-generated inputs. No `assets/` directory, third-party model weights, training sets, external simulators or compiled binaries are distributed. To use your own NEP4 potential, put the text model and a compatible extended XYZ structure at paths accessible to the script. Specify those paths in `potential nep4` and `system xyz`.

Third-party programs, models and configurations retain their own terms. See [input provenance and optional acquisition](tests/fixtures/README.md) for the numerical references, upstream citations and optional checksum-verified model downloads.
