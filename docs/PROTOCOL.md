# Simulation protocols

The same UTF-8 input runs on either CPU backend. From the repository root, try

```sh
cargo run --release --locked --offline -- --backend portable --workers 4 examples/fixed.rmd
cargo run --release --locked --offline -- --backend portable --workers 4 examples/growth.rmd
target/release/rusty-md --backend portable --workers 4 examples/production.rmd
target/release/rusty-md --backend portable --workers 4 examples/ramp.rmd
target/release/rusty-md --backend portable --workers 4 examples/sinusoid.rmd
```

On a compatible machine, try `target/release/rusty-md --backend avx512 --workers 4 --check examples/growth.rmd`. Choose exactly one of `portable` and `avx512` on the command line. An unavailable or missing backend is an error. The team includes the caller and defaults to one worker. The allowed range is 1 through 1,024. The script contains only physical settings and protocol commands.

Save the following input under `examples/` or use [the supplied file](../examples/fixed.rmd).

```text
system xyz argon-fcc.xyz repeat 3 3 3 temperature 35 K seed 4815
potential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A
timestep 1 fs
ensemble nve

output print "step time_fs atoms temperature_K kinetic_eV potential_eV total_eV"
output thermo
output thermo every 50 steps
run 200 steps
```

## Input conventions

- Separate arguments with whitespace. Newlines end statements. Braces delimit blocks and may touch adjacent words. Outside double quotes, `#` starts a comment through the end of the line.
- Use bare filenames and element symbols. Quote an argument with spaces, braces or a literal `#`, such as `"carbon #1.xyz"`. Inside quotes use `\"` for a quote and `\\` for a backslash. All relative paths start in the input file's directory.
- Commands, variable names and symbols are case sensitive. Named parameters may be reordered. In the syntax below, brackets around optional arguments are descriptive. Brackets indexing a histogram are literal.
- Put the unit after the value, separated by whitespace. A vector takes one unit after all three components. Parenthesize a multiword expression in an argument, as in `run (stages * 20) steps`. A `let` right hand side and an `if` or `while` condition consume the remainder of the statement.
- Expressions are numeric. State reads use the internal units in the table. The compiler checks units at command arguments and converts values there. It does not infer dimensions inside an expression.

| Quantity | Accepted units | Internal unit |
| --- | --- | --- |
| Distance | `A`, `Å`, `nm` | Å |
| Inverse distance | `1/A`, `1/Å`, `1/nm` | Å⁻¹ |
| Time | `fs`, `ps`, `ns` | fs |
| Velocity | `A/fs`, `Å/fs`, `A/ps`, `Å/ps`, `nm/ps` | Å/fs |
| Energy | `eV`, `meV` | eV |
| Mass | `amu` | amu |
| Temperature | `K` | K |
| Step count | `step`, `steps` | integer MD steps |

## Setup

Give one `system` and one `potential` at top level. The optional `timestep` defaults to 1 fs. These settings are fixed for the trajectory and precede executable commands. You can define constants with `let` before or among the setup lines. Setup parameters must resolve to constants.

```text
let bath = 2 * 150
system xyz "initial structure.xyz" repeat 2 2 1 skin 0.6 A temperature bath K seed 4815
potential nep4 model.txt
timestep 0.5 fs
ensemble nvt svr temperature bath K tau 100 fs seed 7301
```

- `system [xyz] PATH [repeat NX NY NZ] [skin R A] [temperature T K seed KEY]` reads the first extended XYZ frame. Supply a fully periodic orthorhombic or triclinic lattice. The skin defaults to 0.6 Å. Replication counts are positive integers. Without thermalization, use file velocities or zeros. Supplying both a temperature and a seed draws independent Maxwell velocities after replication and keeps center-of-mass motion. Seeds are unsigned 64-bit integers.
- A declared `id:I:1` requires one unique signed 64-bit integer on every row. Negative and zero IDs are valid. Without a declaration, IDs start at 1 in file order. The first replica keeps its IDs. Additional replicas and insertions receive fresh positive IDs. See [XYZ details](../README.md#physics-and-inputs).
- `timestep DT fs` takes a positive time. Choose it for the model, masses and velocities.

Choose one interaction model. Example parameters show the required names and dimensions.

```text
potential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A
potential morse depth 10.8 meV alpha 1.55 1/A equilibrium 3.8 A cutoff 8.5 A
potential nep4 path/to/nep.txt
potential nep4_zbl path/to/nep.txt
```

The pair laws use the same parameters for every pair. They are truncated and unshifted. The alias `lennard_jones` also selects LJ. The `nep4` reader recognizes both supported headers, including fixed-radius universal ZBL. Requesting `nep4_zbl` requires a ZBL model. Every initial and inserted element must be supported by the model. See [model limits](ARCHITECTURE.md#nep4-models).

## Ensembles and temperature programs

Change `ensemble` between runs, including in an `if`, `for` or `while` block. The `nvt` word is optional before the thermostat name. The default is NVE. For example, [production.rmd](../examples/production.rmd) equilibrates with stochastic velocity rescaling and measures displacements under NVE.

```text
ensemble nvt svr temperature 35 K tau 100 fs seed 7301
run 3 ps
ensemble nve
compute msd as displacement every 100 steps
output print step displacement.lag displacement temperature total every 500 steps
run 5 ps
```

All events due on the last equilibration step take place first. The switch leaves positions, velocities, IDs, cached forces, list history, time and the absolute step unchanged. Existing schedules and measurements continue. Declare new measurements after the switch for a fresh production origin.

- `ensemble nve` disables the thermostat. Returning to NVT requires another ensemble command.
- `ensemble nvt nhc temperature 300 K tau 100 fs` uses a four-element Nosé–Hoover chain. The coordinates and friction rates start at zero on entry, including re-entry from NVE or SVR, or a change of coupling time. An unchanged coupling time preserves them through NHC target changes and particle edits.
- `ensemble nvt svr temperature 300 K tau 100 fs seed 7301` uses global stochastic velocity rescaling. It needs positive kinetic energy. The draw depends on the specified seed and absolute step, including on re-entry. Maxwell initialization has its own seed.

Both thermostats use 3N degrees of freedom. Changing the ensemble never redraws or rescales velocities at the command. Use positive finite temperatures and coupling times. The three temperature forms work with either thermostat.

```text
ensemble nvt nhc temperature 300 K tau 100 fs
ensemble nvt svr temperature 300 K to 1300 K over 10 ps tau 100 fs seed 7301
let dynamic target = 1300 + 100 * sin(2 * pi * time / 10000)
ensemble nvt nhc temperature target K tau 100 fs
```

A linear [ramp](../examples/ramp.rmd) starts at its declaration. Supply constant endpoints in K and a positive physical duration. The target at elapsed time t is T₀ + (T₁ − T₀) min(t / duration, 1). Reverse the endpoints for cooling. The endpoint holds until another ensemble command. A run split neither restarts the ramp nor changes its slope.

The [sinusoid](../examples/sinusoid.rmd) uses absolute trajectory time in fs. To start its phase at a later boundary, save `let origin = time` there and use `time - origin`. A target expression captures ordinary values and loop indices at the ensemble command. Expressions with only fixed inputs use the constant-temperature integrator. Dynamic reads use the current state and the latest sampled values of named computations. For example, `let dynamic target = 300 + 0.1 * (300 - temperature)` uses kinetic temperature as feedback. A pressure-dependent drive requests a virial on every step regardless of the output cadence.

The engine evaluates a dynamic target on entry and at the **start** of every step, after any events or edits at that boundary. The same value applies through both NHC half-steps or the final SVR rescaling. The first step of a ramp uses T₀. A step starting at or beyond the endpoint uses T₁. If dt is 1 fs, a 10 ps ramp starting at zero first applies T₁ to step 10,001. Output at step n sees the applied `target_temperature` for the step just completed, the kinetic `temperature` after scaling, and the time n dt. An ordinary read of the dynamic expression here uses the new state. Immediately after an ensemble command the target read reports its initial setting. NVE reports zero in the language and `None` in Rust.

The system can lag behind the prescribed target, fluctuate or respond differently in different groups. See [a measured example](VALIDATION.md#prescribed-and-measured-temperature). A changing bath exchanges energy with the system and changes the NHC inertias. Its extended energy need not be conserved. These short examples demonstrate the protocol and do not establish thermal equilibration.

## Variables and control flow

```text
let start = total
let dynamic drift = total - start
let n = 0
while n < 8 {
    let n = n + 1
    run 20 steps
    if n == 1 { continue }
    if abs(drift) > 0.1 {
        output print "energy change" drift "eV at step" step
        break
    } else if n % 2 == 0 {
        output thermo
    } else {
        output print n temperature
    }
}
for i in 3..=1 by -1 {
    run i steps
}
```

`let name = expression` saves the value when that statement executes. Repeating `let` updates an existing visible ordinary variable. New names are local to the enclosing block. `let dynamic name = expression` defines a read-only expression that reads the current state whenever referenced. A saved `total` keeps its old value through subsequent runs and edits. The dynamic `drift` above uses the energy at its exact point of use, even on a step without output.

`for i in a..b` visits integer values starting at a and excluding b. Use `..=` to include b and `by stride` for a nonzero increment, which defaults to 1. Bounds and stride are evaluated on entry. The read-only index is local to the loop. `while` tests before each iteration. `break` exits the innermost loop and `continue` skips the remainder of its current iteration.

Names use ASCII letters, digits and underscores and cannot begin with a digit. Use distinct names for dynamic variables, computations and ordinary variables. Constants, state fields, logical words and `in as every to dynamic` are reserved.

- Operators in increasing precedence are `||` or `or`, `&&` or `and`, `== !=`, `< <= > >=`, `+ -`, `* / %`, unary `+ - ! not`, and right-associative `^` or `**`. Logical operations short-circuit. Zero is false and comparisons return 0 or 1.
- Constants are `true false pi e kb`, with Boltzmann's constant in eV/K. Numbers may use scientific notation. Integer literals, atom IDs, counters and exact integer arithmetic use signed 128-bit intermediates. Real arithmetic uses finite binary64. Division returns a real if needed.
- Single-argument functions are `sqrt cbrt exp log ln log10 log2 sin cos tan asin acos atan sinh cosh tanh abs floor ceil round trunc`. Both `log` and `ln` are natural logarithms. Angles use radians. Two-argument functions are `min max pow atan2 hypot`, as in `max(1, atoms - 1)`.

| Read | Meaning |
| --- | --- |
| `step time dt` | Absolute step, elapsed fs and timestep in fs |
| `atoms` or `count`, `volume` | Active count and cell volume in Å³ |
| `target_temperature` | Applied bath target in K, zero in NVE |
| `temperature kinetic potential total` | K, kinetic eV, potential eV and their energy sum excluding the thermostat |
| `pressure` | (2 kinetic + trace of configurational virial) / (3 volume), in eV/Å³ |
| `id(i)`, `last_id` | ID at zero-based row i, ID of the last active row |
| `mass(ID)`, `x(ID) y(ID) z(ID)` | Mass in amu and unwrapped position in Å |
| `vx(ID) vy(ID) vz(ID)`, `fx(ID) fy(ID) fz(ID)` | Velocity in Å/fs and force in eV/Å |

Rows can move when atoms are removed. Save an atom's ID when you need to follow that atom.

## Event order

Use `run 500 steps` or `run 0.5 ps` to advance. A nonnegative duration in time advances by the ceiling of duration / dt, rounded separately for each run. A zero run does nothing. No run boundary implicitly samples, writes, resets or reschedules anything.

Each `compute`, `output` or `modify` without `every` acts immediately in statement order. To register a repeating action, append `every N steps` or `every P fs`. The positive period is evaluated once at registration. The first action is due one period later. Registrations last through every subsequent `run` in this execution, including registrations inside loops. Each registration captures its ordinary variables and loop indices. State reads, dynamic expressions and referenced computation results are evaluated at firing time, with the captured ordinary values. Each execution of a local `compute` declaration creates an independent measurement.

1. Complete velocity Verlet and the thermostat step. For registration at step S, a time event with index k starting at 1 runs at step S + ceil(k P / dt). The compiler represents a constant period P / dt as a fraction of a step. A dynamic period is converted once at registration. The conversion chooses the first continued-fraction convergent within 8 ε relative error, with ε the binary64 machine epsilon. Integer products from the origin keep coincident events tied, including between steps. A single time-based `run` snaps to a nearby integer step within the same tolerance before rounding up.
2. Run **all** events due on that step in increasing order of nominal time, then in registration order for ties. Fractional offsets within the step are compared to a precision of 10⁻¹² step. A period shorter than dt can fire more than once per step. The reported time is the actual completed-step time. There is no interpolation.
3. Each event sees earlier events' effects, including freshly updated forces after a modification. At the end of a run, execute due events before proceeding to the next statement. A new run starts from there without replaying the boundary.

For dt = 1 fs, a 1.5 fs period registered at zero fires at steps 2, 3, 5 and 6. A second action registered for every 2 steps fires after the 1.5 fs deadline at step 2. At step 6 their nominal times match, so declaration order decides. Split the six steps into runs of two and four and the same events occur once each.

## Compute and reuse results

```text
compute rdf bins 80 cutoff 8 A as g every 10 steps
compute msd as displacement every 5 steps
compute diffusion as D every 5 steps
compute viscosity temperature 300 K as eta every 10 fs
compute value (total / atoms) as energy_per_atom every 5 steps
output print step displacement.samples displacement D g[10] eta energy_per_atom every 100 steps
run 250 steps
compute sample displacement
output result displacement
output result g to rdf.txt
```

A declaration sets the origin at the current state. With `every`, sampling begins at the first deadline. Without it, one sample is taken immediately. The name after `as` defaults to the computation kind. Use `compute sample NAME`, optionally with `every`, to take more samples without changing the origin. Bin counts, cutoffs and reference temperatures must be constant. A `compute value` stores its expression's latest value. An output command reads the last completed result and never adds a sample.

Use the name alone for a scalar and a zero-based bin such as `g[10]` for an RDF. A result's `.samples` is a lifetime count starting at zero. Other reads before the first sample are errors. Guard an early read with `if d.samples > 0 { output result d }`. The fields `.time`, `.lag` and `.atoms` give actual sample time in fs, time since the current origin in fs and contributing atom count. For `compute value`, lag is zero and count is the current population at sampling. Integer results remain exact for use as IDs.

### Definitions and changes in membership

#### Radial distribution function

`compute rdf bins B cutoff R A` uses B equal-width spherical shells on [0, R). For each unordered pair of distinct IDs it counts all periodic translations in each shell, including images beyond the nearest. Images of an atom paired with itself are excluded. An exact inner edge belongs to the shell on its right. The outer cutoff is excluded. The per-frame dimensionless value is `V n_shell / ((N(N−1)/2) ΔV)`, with cell volume V, current population N and `ΔV = 4π(r_hi³ − r_lo³)/3`. At least two atoms are needed at sampling. The reported histogram is the arithmetic mean of these normalized frames, each with equal weight even when N changes. The analysis cutoff is independent of the force cutoff.

#### Mean squared displacement

`compute msd` averages `|r(t) − r(0)|²` in Å² using unwrapped positions and matching IDs. It follows survivors of the original set, excluding later arrivals. If none survive, the next sample sets a new origin for the current population and returns zero.

#### Self-diffusion

`compute diffusion` uses the same cohort and origin rule. The three-dimensional Einstein estimate is `D(t) = MSD(t) / (6 t)` in Å²/fs, with elapsed lag t in fs. It reports zero at zero lag. Multiply by 10⁻⁵ for m²/s. The finite-time ratio can include ballistic motion and center-of-mass drift. Look for a diffusive regime before interpreting it.

#### Shear viscosity

`compute viscosity temperature T K` uses a fixed positive reference temperature T and a single time origin. For each of xy, xz and yz, define the extensive momentum flux in eV as `S_ab = Σ_i m_i v_ia v_ib + (W_ab + W_ba)/2`, converting the kinetic term to eV. W is the configurational virial. With the three components treated as a vector S, the Green–Kubo estimate in Pa s is

```text
η(t) = 1.602176634 × 10⁻⁴ / (3 V kb T) × ∫₀ᵗ S(0) · S(t′) dt′
```

Use V in Å³, time in fs and kb in eV/K. Integration uses trapezoids over actual sample times, including the origin. An accepted edit breaks the correlation even if the count later returns to its old value. The next sample restarts the integral at zero. There is no subtraction of mean shear, streaming velocity or center-of-mass motion. Interpret this estimator for an equilibrated stationary system with zero mean shear. Average independent origins and check convergence before reporting a transport property.

#### Interpreting repeated samples

The displacement, diffusion and viscosity estimates retain one origin through unchanged runs. They can be noisy in short trajectories. Repeated samples at the same time count separately and add no time interval to an integral. The [analysis tests](../tests/analysis.rs) check explicit periodic image counts, ballistic motion, a constant kinetic shear and an interacting dimer with a known virial.

## Output

Each command accepts `[to PATH] [every PERIOD]`. Output defaults to standard output. For XYZ, `to` before the path is optional. Parent directories must already exist. At its first write in an execution, a file is created or truncated. Subsequent writes to the same file append, including across run segments. Keep tabular data and XYZ in separate files. The compiler rejects output paths that refer to the script, structure or potential, including hard links. Separate output names may not be hard links to each other. The runner checks again before starting MD and compares the open file's identity before truncating it. Repeating the same output path shares a writer. Use separate output paths for simultaneous executions.

| Command | One record contains |
| --- | --- |
| `output thermo` | Step, time (fs), N, temperature (K), kinetic, potential and total energy (eV) |
| `output print "label" step time (total / atoms)` | Quoted literal text and evaluated expressions separated by spaces |
| `output result NAME` | Output step and time, name, sample count, sample time, lag, contributing atom count and value |
| `output xyz to film.xyz` | One extended XYZ frame including lattice, periodic flags, `Step`, `Time` in fs, species, position, velocity, mass and `id:I:1` |

An RDF result uses one row per shell, with the zero-based bin index and center in Å immediately before the value. Output times can be later than sample times. Tabular output has no implicit header. Use an immediate `output print` to add one. The XYZ frame stores unwrapped coordinates and complete atom rows. Reading it back starts a new trajectory with a new clock, thermostat, measurement history and ID allocator.

## Particle changes

```text
modify insert Ar at 12 8 4 A velocity 0.001 0 0 A/fs mass 39.948 amu
let visitor = last_id
run 20 steps
modify delete id visitor
```

`modify insert ELEMENT at X Y Z A` appends one atom with a fresh ID. The optional `velocity` and `mass` default to zero velocity and the elemental mass. Coordinates and velocities may be expressions. `modify delete id ID` removes one atom and preserves the order of survivors. Deleting the last atom is an error. Both commands accept `every`. Each accepted change rebuilds neighbors and computes forces before the next action. No time passes. The trajectory keeps its clock, SVR stream, NHC coordinates and friction rates. Temperature, inertia and thermostat degrees of freedom use the updated population. An ID is never reused within this trajectory.

A recurring deletion with a fixed ID cannot succeed twice. The compiler rejects it if the known run lengths reach its second deadline, including split runs and two deadlines on a single step. Ordinary variables and loop indices are captured at registration. Use a live selection such as `modify delete id id(0) every 200 steps` to remove the first active row on each firing. Future membership and state-dependent selections are checked when the event runs.

The [growth example](../examples/growth.rmd) uses an illustrative synthetic Fe/C network. It has no physical validity. Four Fe atoms start with IDs 0, 7, 31 and 90. A carbon atom arrives every 2 fs. At steps 40 and 80 the insertion precedes removal of the oldest carbon, then the XYZ writer sees the updated population. The run split at step 30 leaves the clocks and the original Fe displacement reference intact.

| Step | Active atoms | Carbon IDs in `target/growth.xyz` |
| ---: | ---: | --- |
| 0 | 4 | none |
| 20 | 5 | 91 |
| 40 | 5 | 92 |
| 60 | 6 | 92, 93 |
| 80 | 6 | 93, 94 |

For conditional acceptance in Rust, [`Simulation::trial`](../README.md#particle-edits-from-rust) exposes the candidate's forces and full observables while preserving the original state until acceptance. The application supplies the decision rule.

## Rust and diagnostics

```rust
use rusty_md::{Backend, Protocol, Sampling};

fn main() -> rusty_md::Result<()> {
    let protocol = Protocol::read("examples/fixed.rmd")?;
    let mut reference = protocol.specification().clone()
        .start(Backend::Portable, 4, Sampling::Energy(50))?;
    reference.advance(200)?;
    let result = protocol.execute(Backend::Portable, 4, std::io::stdout())?;
    assert_eq!(reference.system(), result.simulation.system());
    Ok(())
}
```

`Protocol::compile(text, path)` accepts source in memory. `Protocol::from_spec(spec, body, path)` takes the physical setup from a Rust `SimulationSpec` and compiles the remaining commands. Both use the path for diagnostics and relative paths. `Protocol::execute` starts a fresh trajectory each time. It returns the live simulation and the latest sampled readings of top-level computations. `Reading::integer` preserves an exact integer alongside the binary64 value when applicable. Schedules belong to the execution. To retain scheduled actions, put all the run segments in that execution. A subsequent direct `advance` on the returned simulation continues the trajectory with no further script events.

Call `simulation.set_ensemble(ensemble)?` between runs. This also cancels a previous temperature program. For either NVT variant use `simulation.set_temperature_ramp(1300., 10_000.)?` to ramp from the current target over 10,000 fs. A function can instead prescribe the value from each starting frame.

```rust
use rusty_md::{Ensemble, Simulation, TargetInputs};

fn drive(md: &mut Simulation) -> rusty_md::Result<()> {
    md.set_ensemble(Ensemble::NoseHoover { temperature: 1300., tau: 100. })?;
    md.set_temperature_function(TargetInputs::Kinetic, |f| {
        1300. + 100. * (std::f64::consts::TAU * f.sample.time / 10_000.).sin()
    })?;
    md.advance(20_000)?;
    md.set_ensemble(Ensemble::Nve)
}
```

`TargetInputs::Kinetic` includes the clock, system and forces. Select `Energy` or `Full` for potential energy or virial and make that quantity available at installation via the sampling schedule. The Rust callback first runs when the next integration step starts. Until then, `Simulation::target_temperature()` reports the existing bath setting. After each step it reports the applied value, also available as `Sample::target_temperature` during sampling. The program survives direct `advance` calls, including on a returned script simulation. Named results used by a script target retain their last values after script scheduling ends.

For direct sampling, create a `Measurement` with `Measurement::new(analysis, &simulation)` and call `sample(&simulation)` at the chosen completed steps. `reading()` returns the latest result. Viscosity needs a virial at its origin and at every sample, available with `Sampling::Full` at the corresponding steps.

The compiler checks syntax, scopes, static arithmetic, units, models, species, path conflicts and constant periods across the entire input, including unused branches. It checks known membership and first sample availability while it can prove them. `--check` also initializes the chosen backend, neighbors, thermostat and forces. It checks leading temperature expressions against the initial state and never writes an output file. State-dependent errors such as a future overlap, a dynamic invalid ID, write failures and numerical instability can still occur during execution. Diagnostics identify the source file, line and statement column. A scheduled action reports its declaration site. Earlier successful actions and file writes are retained if execution later fails.

Blocks may nest to 64 levels. Expression nesting and expanded tree depth are limited to 128, with at most one million tree visits per expression. The scheduler supports up to one million firings on one completed step. RDF allows up to one million bins and a conservative bound of ten million periodic image candidates per pair. The [architecture notes](ARCHITECTURE.md#from-a-protocol-to-the-same-loop) describe how the compiler requests just the observables needed at each boundary.

See the [script benchmark methods](SCRIPT_BENCHMARKS.md) for the costs of sampling, writing files and changing populations.
