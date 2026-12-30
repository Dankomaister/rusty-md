# rusty-md design philosophy

**Document version 0.9**

rusty-md is a high-performance molecular dynamics (MD) code written in Rust for systems of **a few hundred to a few thousand atoms**. The goal is to minimize time to solution for a single trajectory, targeting **microseconds of simulated time per wall-clock day (µs/day)**.

**Think of rusty-md as a compiler for MD simulations.** Given a backend, potential, and simulation settings, select a statically specialized program for the entire MD hot loop. Aim for the performance of a hand-written loop for the same physics and hardware.

## Input language

**Treat the input script as the source code of a simulation protocol.** Combine GPUMD’s concise, keyword-based commands with the scripting capabilities of LAMMPS and the structured control flow of modern programming languages.

Prioritize human readability, conciseness, and consistency. Use descriptive keywords, named parameters, and explicit physical units. Keep simple simulations simple while allowing complex simulation protocols to be expressed directly in the input script.

Use whitespace to separate arguments, newlines to terminate statements, `#` for comments, and braces to delimit blocks. Filenames, paths, element symbols, and other simple arguments require no quotation marks. Allow double quotes for arguments containing whitespace.

### Core keywords

Keep the top-level vocabulary small and stable. Extend functionality through subcommands and parameters wherever possible.

| Keyword | Purpose |
|---|---|
| `let` | Declare variables and evaluate expressions. |
| `system` | Define the atomic system. |
| `region` | Define a named spatial region. |
| `group` | Define a named group of atoms using a selection. |
| `potential` | Specify the interatomic potential. |
| `timestep` | Specify the integration timestep. |
| `ensemble` | Define the statistical ensemble and thermostat. |
| `compute` | Perform scientific calculations and analyses. |
| `output` | Write simulation data and results. |
| `modify` | Modify the simulation state. |
| `run` | Advance the simulation. |

### Variables and control flow

Support arithmetic expressions, mathematical functions, comparisons, logical expressions, and standard control-flow constructs including `if`, `else`, `for`, `while`, `break`, and `continue`.

Ordinary variables are evaluated when their declaration is executed. Dynamic variables, declared using `let dynamic`, are evaluated on demand from the current simulation state.

Preserve the order of operations. Expressions must reflect the simulation state at the point of evaluation, independently of the output schedule.

### Atom groups, selections, and spatial regions

A **region** defines a volume in 3D space. A **selection** tests a condition on an atom. A **group** names the set of atom IDs matching a selection. Geometry and membership can change independently.

Define regions using `block`, `cone`, `cylinder`, `ellipsoid`, `plane` (an oriented half-space), `prism`, and `sphere`. Combine named regions using `union`, `intersect`, `difference`, and `complement`. Include the boundary of each primitive. Overlaps in a union contribute only once. Use unwrapped Cartesian coordinates by default and allow bounded regions to repeat periodically in orthorhombic and triclinic cells.

Each geometric parameter can be fixed or dynamic. Capture ordinary values at declaration and evaluate live expressions, including `let dynamic` variables, on demand. A sphere can follow a moving center while retaining a fixed radius. Composed regions follow changes in their operands.

Select atoms by element, ID, atom properties, group membership, distance to other atoms, or location inside a region. Combine conditions with `and`, `or`, and `not`. Support groups and inline selections in `compute`, `output`, and `modify` where applicable.

- `group` captures the matching IDs at declaration. Only deletion removes a member. Later insertions never join the group.
- `group dynamic` selects from the current atoms whenever used. It sees earlier insertions and deletions at the same step.

Make the center of mass and mass-weighted radius of gyration available directly in expressions, independently of scheduled measurements. Use a consistent unwrapped image of a compact cluster across periodic boundaries. Reject circular dependencies and report a clear error if either quantity is requested for an empty group.

Allow `modify insert` to sample positions uniformly within a bounded region of positive volume, even if it contains no atoms. As an example, for nanotube growth, a sphere can follow the Fe catalyst’s center of mass while a user expression converts its instantaneous radius of gyration into an insertion radius. Resolve the geometry once per insertion event and keep it fixed across placement attempts.

### Computation, output, and modification

Separate scientific analysis (`compute`), data output (`output`), and state modification (`modify`).

Use `compute` for operations such as radial distribution functions, mean squared displacements, self-diffusion coefficients, viscosity, etc. Allow computations to be named using `as` and their results to be referenced by other commands and expressions.

Support the `every` modifier for scheduling recurring computations, outputs, and modifications using either physical time or MD steps. Keep computation and output frequencies independent. Without `every`, output and modification commands execute immediately.

Preserve scheduled operations and accumulated measurements across consecutive run segments.

### Compilation and execution

Translate input scripts and Rust API calls into a common simulation specification. Analyze and validate the complete protocol before execution wherever possible. Provide clear diagnostics identifying the source location of errors.

Resolve static expressions and dependencies ahead of execution. Evaluate dynamic expressions only when required. Allow the compiler to specialize execution programs, combine compatible operations, reuse intermediate results, and eliminate unnecessary calculations.

Share geometry, selection, and group calculations while their inputs are unchanged. A region used only for occasional insertion should add no work to intervening MD steps.

Keep script parsing and interpretation outside the MD hot loop.

## Specialize the whole hot loop

Use Rust’s generics, const generics, macros, etc. as needed to compile variants for different backends, potential families, integrators, thermostats, and observable requirements. Resolve these choices once at setup to avoid repeated dispatch inside the loop. Favor measured gains in trajectory throughput over a smaller binary.

Keep masses, timesteps, cutoffs, and NEP weights as data. Support arbitrary valid model dimensions within documented limits. Decisions that depend on the evolving state, such as when to rebuild a neighbor list, belong inside the loop.

Compute quantities only when required. An NVE run sampling energy every 100 steps can skip intermediate energy reductions. A thermostat may need kinetic energy every step. For a fixed set of atoms, velocity Verlet needs one initial force evaluation and one per step. Reuse these evaluations for observations and across unchanged run segments.

## Separate physics from execution

Physical models define equations, dependencies, and state transitions. Each backend chooses layouts, traversal, and scheduling. Allow compatible operations to share a pass over the atoms without forcing intermediate arrays or synchronization at module boundaries.

Keep simulation state resident on the backend. Reuse CPU worker scratch space and GPU work buffers so ordinary timesteps require no allocation. Neighbor-list rebuilds may grow storage as needed.

Splitting an unchanged run into segments must preserve the dynamics, thermostat state, random streams, observation schedule, and neighbor-list displacement history.

## Variable particle count

Treat the active atom count as runtime data. Keep it fixed within each MD segment and allow insertion and deletion between segments. Retain the specialized program, prepared potential, backend resources, and persistent CPU worker team across changes. Allow the protocol to introduce species supported by the potential even if they are absent initially.

Keep storage capacity separate from the active atom count. Grow storage as needed between segments without adding work to ordinary timesteps.

Allow higher-level programs to combine specialized MD and for example Monte Carlo phases that share backend-resident state. As an example, rejected trials must leave the physical state and cached forces unchanged. After insertion or deletion, ensure that neighbor data, forces, kinetic energy, degrees of freedom, and thermostat state are consistent with the new system and the simulation protocol before MD resumes.

### Atom IDs

Give each atom a unique integer ID. If the initial extended XYZ frame declares an `id` property (`id:I:1`), preserve its values exactly. Reject missing, malformed, or duplicate IDs when the property is declared. If it is absent, assign IDs from 1 to N in the order the atoms appear in the file.

Keep IDs stable across run segments, internal reordering, and changes in atom count. Give each inserted atom a fresh ID and never reuse a deleted atom’s ID within the trajectory. Write `id:I:1` in every extended XYZ output frame.

## Execution backends

All backends must preserve the physics, command order, requested observables, and accuracy requirements of a given protocol. Reject unsupported combinations of potential, integrator, and ensemble at setup.

- **Portable CPU** runs across architectures without requiring a specific SIMD instruction set.
- **AVX-512** targets the AVX-512 subsets of the AMD Zen 5 (`znver5`) ISA profile. Isolate specialized instructions from portable code and verify CPU and operating system support at setup.
- **NVIDIA CUDA** keeps numerical state in NVIDIA GPU memory and runs all numerical work on NVIDIA GPUs.

The same GPU execution requirements apply to future backends such as **AMD ROCm**.

### Feature parity and native execution

**Every simulation feature must be implemented for every supported backend.** This includes potentials, integrators, ensembles, thermostats, neighbor lists, scientific computations and analyses, atom groups, selections, spatial regions, particle modifications, and any other simulation-related functionality.

Implement these operations natively on the selected backend. For example, radial distribution function (RDF) computation must exploit SIMD where beneficial on AVX-512 and run entirely on the GPU with CUDA.

Share algorithms, mathematical expressions, and implementation code across backends wherever appropriate through generics, macros, and other specialization mechanisms. Never silently fall back to another backend or route performance-sensitive operations through a generic CPU implementation.

Backend-independent functionality, such as input parsing, protocol compilation, file I/O, and formatting and writing results, may use a shared host-side implementation.

Consider a simulation feature complete only when it has been implemented, validated, and performance-tested on every supported backend. Apply the same requirement to existing features when introducing a new backend.

### Parallel execution

**Use one execution path per backend, independent of CPU worker count or GPU count.** Vary the distribution of work by phase. Exploit parallelism across atoms and within each atomic environment. For small systems, NEP can expose additional parallelism across neighbors, descriptor channels, and hidden neurons.

Each CPU simulation creates one fixed worker team at setup and reuses it across all timesteps and run segments. Every threaded phase shares this team. Never spawn threads in the hot loop or create separate pools per phase. Vary active participation and run a phase serially when that is faster.

When several GPUs advance one trajectory, exchange data directly between GPUs without staging it in host memory. Preserve atom IDs and count every physical contribution exactly once as work moves between devices.

### GPU execution starts at setup

**The GPUs perform all numerical work from initialization through final analysis.** The host handles input parsing, protocol compilation, high-level control, and I/O.

- At setup, generate velocities when requested, build the initial neighbor list, and evaluate the initial forces on the GPU.
- Run the entire MD hot loop on the GPU, including integration, force evaluation, thermostat updates, random draws, and reductions. Decide when to rebuild the neighbor list and perform the rebuild on the GPU.
- Compute observables, evaluate expressions that depend on simulation state, and perform particle modifications on the GPU. For example, the GPU can compute the Fe cluster’s center of mass and radius of gyration and sample a position in the resulting insertion sphere without a host round trip.

Retain device resources and compatible state across run segments, ensemble changes, and particle edits. Limit host transfers to inputs, essential control information, and requested results. Minimize kernel launch overhead and avoid host synchronization on ordinary timesteps. Allow asynchronous execution while preserving the order in which script commands observe and modify state.

Check device capabilities, available memory, and required peer connectivity at setup and whenever requirements change, including when atom or neighbor storage grows. If a requirement cannot be met, stop with a clear diagnostic. Never fall back to CPU computation or host storage for working data.

## Physical conventions

### Dynamics and observables

Use Å, fs, amu, eV, and K. Use the same degrees of freedom for temperature and thermostatting. For unconstrained dynamics, this gives 3N degrees of freedom for N active atoms. Sample kinetic quantities after the full integration step, including any thermostat scaling.

Tie random draws to the seed and simulation event. Use stable atom IDs for per-atom draws and the absolute MD step for global stochastic velocity rescaling (SVR). Changing the worker count, GPU count, work distribution, or output frequency must leave the draws for a given event unchanged.

### Interatomic potentials

Map atoms to the model’s species indices by chemical symbol, even when only a subset of species is present. Honor the model’s cutoffs and optional terms. For NEP4, these include global or species-specific radial and angular cutoffs, `l_max` switches, and any specified ZBL repulsion. Document limits and reject unsupported models at setup. Treat neighbor counts in model files as storage hints and accommodate larger environments.

Apply physical cutoffs using current distances. For truncated, unshifted pair potentials, use the original energy and force strictly inside the cutoff. Both vanish at and beyond it.

### Periodic neighbors

Include every periodic image required by the interaction, excluding only the atom’s own zero image. Preserve image identities across boundary crossings. Full lists, half lists, and equivalent representations must count each physical contribution exactly once and provide complete local environments for many-body potentials.

When using a buffered Verlet list in a fixed orthorhombic or triclinic cell, include all images at or within the applicable cutoff plus a configurable skin. Rebuild before force evaluation if any atom’s unwrapped displacement since the last build exceeds half the skin.

## Validate correctness

Check energies, forces, and virials against independent double-precision references using documented absolute and relative tolerances, including for approximate math and reduced precision. Test neighbor coverage against exhaustive image enumeration.

Away from cutoff discontinuities, check forces by finite differences of energy. Check the total configurational virial (eV) by deforming cell and positions together. For `r′ = (I + ε)r`, verify `W[a,b] = −∂U/∂ε[b,a]` at zero deformation.

Compare short-time integration, NVE conservation, and NVT statistics across backends, CPU worker counts, and GPU counts. Apply the same documented tolerances across configurations. Account for energy jumps when pairs cross unshifted cutoffs. Long trajectories may diverge even when both implementations are correct.

Test geometry and membership independently, including boundary points, overlapping regions, periodic crossings, particle edits, and split runs. Verify that changing the distribution of work preserves atom identities and the random draws assigned to each event.

Prefer safe Rust. Isolate `unsafe` operations behind narrow interfaces with documented safety invariants.

## Benchmarking and performance optimization

**Optimizations must generalize across supported potential parameterizations and system sizes.** Use hardware capabilities and workload properties such as neighbor populations and descriptor dimensions. Never hard-code execution paths, worker counts, or tuning tables for particular benchmark systems, atom counts, NEP models, or parameter combinations.

Measure complete timesteps, including rebuilds, synchronization, and reductions. Report wall time per step, µs/day (1 fs timestep), and variability across repeated runs under matched settings and hardware budgets. Use kernel timings to locate bottlenecks.

For GPU runs, also time complete scripted trajectories from setup through final output, including completion of asynchronous work. Report setup time separately. Track peak memory per GPU, host–device transfers, inter-GPU communication, and synchronization. Measure how a single trajectory scales as the GPU count changes.

Check gains and regressions on systems and models held out from tuning. Vary size, composition, geometry, and NEP parameterization. When performance is equivalent, prefer the simpler design.

## References

| Topic | Sources |
| --- | --- |
| Input language | GPUMD [simulation protocol](https://gpumd.org/gpumd/input_files/run_in.html). LAMMPS [variables and expressions](https://docs.lammps.org/variable.html), [loops](https://docs.lammps.org/Howto_multiple.html), and [conditionals](https://docs.lammps.org/if.html). |
| Regions and groups | LAMMPS documentation on [regions](https://docs.lammps.org/region.html), [groups](https://docs.lammps.org/group.html), [center of mass](https://docs.lammps.org/compute_com.html), and [radius of gyration](https://docs.lammps.org/compute_gyration.html). |
| Rust specialization | The Rust Reference on [generics](https://doc.rust-lang.org/reference/items/generics.html) and [macros](https://doc.rust-lang.org/reference/macros.html), and the Rust Compiler Development Guide on [monomorphization](https://rustc-dev-guide.rust-lang.org/backend/monomorph.html). |
| CPU features and safety | LLVM’s [Zen 5 feature set](https://llvm.org/doxygen/X86TargetParser_8cpp_source.html#l00242), Rust’s [code generation attributes](https://doc.rust-lang.org/reference/attributes/codegen.html), [runtime feature detection](https://doc.rust-lang.org/std/macro.is_x86_feature_detected.html), and [unsafe Rust](https://doc.rust-lang.org/book/ch20-01-unsafe-rust.html). |
| GPU execution | NVIDIA [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) and AMD [HIP Performance Guidelines](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/performance_guidelines.html). |
| Velocity Verlet | W. C. Swope et al., [J. Chem. Phys. **76**, 637–649 (1982)](https://doi.org/10.1063/1.442716), Appendix. |
| Buffered neighbor lists and periodic images | L. Verlet, [Phys. Rev. **159**, 98–103 (1967)](https://doi.org/10.1103/PhysRev.159.98). LAMMPS documentation on [neighbor lists](https://docs.lammps.org/stable/Developer_par_neigh.html) and [periodic replicas](https://docs.lammps.org/stable/Developer_par_comm.html). |
| Pair potential equations | LAMMPS documentation for [Lennard-Jones 12–6](https://docs.lammps.org/pair_lj.html) and [Morse](https://docs.lammps.org/pair_morse.html). |
| NEP descriptors and NEP4 | Z. Fan et al., [J. Chem. Phys. **157**, 114801 (2022)](https://doi.org/10.1063/5.0106617). K. Song et al., [Nat. Commun. **15**, 10208 (2024)](https://doi.org/10.1038/s41467-024-54554-x). |
| NEP4 model files | The [GPUMD v5.9.1 reader](https://raw.githubusercontent.com/brucefan1983/GPUMD/v5.9.1/src/force/nep.cu) illustrates the `nep4` and `nep4_zbl` headers and switching radii. |
| Universal ZBL repulsion | J. F. Ziegler, J. P. Biersack and U. Littmark, [*The Stopping and Range of Ions in Solids*](https://agris.fao.org/search/en/providers/122535/records/65dde9ba4c5aef494fd72ca3) (Pergamon, 1985). |
| Many-body forces and virials | Z. Fan et al., [Phys. Rev. B **92**, 094301 (2015)](https://doi.org/10.1103/PhysRevB.92.094301). |
| Nosé–Hoover chains | G. J. Martyna, M. L. Klein and M. Tuckerman, [J. Chem. Phys. **97**, 2635–2643 (1992)](https://doi.org/10.1063/1.463940). |
| Stochastic velocity rescaling | G. Bussi, D. Donadio and M. Parrinello, [J. Chem. Phys. **126**, 014101 (2007)](https://doi.org/10.1063/1.2408420). |
| Physical validation | P. T. Merz and M. R. Shirts, [PLoS ONE **13**, e0202764 (2018)](https://doi.org/10.1371/journal.pone.0202764). |
| Performance measurement | T. Hoefler and R. Belli, [*Scientific Benchmarking of Parallel Computing Systems*](https://doi.org/10.1145/2807591.2807644), SC15 (2015). |
