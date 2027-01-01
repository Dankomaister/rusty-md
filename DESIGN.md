# rusty-md design philosophy

**Document version 0.10**

rusty-md is a high-performance molecular dynamics (MD) code written in Rust for systems of **a few hundred to a few thousand atoms**. The goal is to minimize time to solution for a single trajectory. The primary measure of performance is **microseconds of simulated time per wall-clock day (µs/day)**.

**rusty-md is designed as a compiler for MD simulations.** A user describes the experiment in physical terms. Given the backend, potential, and simulation settings, rusty-md selects a statically specialized program for the entire MD hot loop. The aim is to match the performance of a hand-written loop for the same physics and hardware.

## Specialization of the whole hot loop

The backend, potential family, integrator, thermostat, and required observables determine much of the work before the first step. Rust’s generics, const generics, and macros allow specialized variants. Selecting a variant once, including its precision and determinism policies, keeps repeated dispatch out of the hot loop. Measured gains in trajectory throughput justify a larger binary.

Masses, timesteps, cutoffs, and potential parameters remain runtime data. The design accommodates arbitrary valid parameter values and model dimensions within the documented limits of each potential family. Decisions that depend on the evolving state, such as when to rebuild a neighbor list, belong in the loop.

The dynamics and the observation schedule together determine which quantities are needed. An NVE trajectory that records energy every 100 steps can skip energy reductions between samples. A thermostat may still need kinetic energy every step. For a fixed set of atoms, velocity Verlet needs one initial force evaluation and one per step. Observations and subsequent run segments can reuse those forces while they remain current.

## Physics and execution

Physical models define equations, dependencies, and state transitions. Each backend chooses data layouts, traversal, and scheduling. The physical dependencies determine where synchronization and intermediate storage are necessary. Compatible operations can share a pass over the atoms across module boundaries.

Simulation state stays on the selected backend. Reusable CPU worker scratch space and GPU work buffers keep ordinary timesteps free of allocation. Neighbor-list rebuilds can grow storage when necessary.

**A run boundary has no physical significance of its own.** Splitting an unchanged trajectory preserves the equations of motion, integration and thermostat state, random streams, observation schedule, and displacement history since the last neighbor-list build.

## Input language

**The input script is the source code of a simulation protocol.** The language combines GPUMD’s concise commands with the scripting capabilities of LAMMPS and the structured control flow of modern programming languages. Descriptive keywords, named parameters, and explicit units make short inputs easy to read and longer experiments easy to follow.

Whitespace separates arguments, newlines end statements, `#` introduces a comment, and braces delimit blocks. Filenames, paths, element symbols, and other simple arguments can appear unquoted. Double quotes allow whitespace within an argument.

### Core keywords

A small, stable vocabulary makes the structure of a script recognizable across different experiments. Subcommands and parameters carry the details of individual methods.

| Keyword | Meaning |
| --- | --- |
| `let` | A variable and the expression that defines it |
| `system` | The atomic system |
| `region` | A named volume in space |
| `group` | A named set of atoms defined by a selection |
| `potential` | The interatomic potential |
| `timestep` | The integration timestep |
| `ensemble` | The statistical ensemble and thermostat |
| `compute` | A scientific calculation or analysis |
| `output` | Data and results to write |
| `modify` | A change to the simulation state |
| `run` | An interval of MD evolution |

### Variables and control flow

Statements take effect in script order. An ordinary variable captures its value when the declaration executes. A `let dynamic` variable evaluates its expression on demand against the state at that point in the protocol. The output schedule has no bearing on the value of a live expression.

Arithmetic, mathematical functions, comparisons, and logic combine with `if`, `else`, `for`, `while`, `break`, and `continue` to express protocols that respond to the simulation.

### Atom groups, selections, and spatial regions

A **region** describes a volume in three dimensions. A **selection** tests a condition on an atom. A **group** names a set of atom IDs. Geometry and membership can change independently. A sphere of fixed radius can follow a moving center, and the atoms inside it can change even when the sphere stays still.

The primitives are `block`, `cone`, `cylinder`, `ellipsoid`, `plane` (an oriented half-space), `prism`, and `sphere`. Each includes its boundary. Named regions combine through `union`, `intersect`, `difference`, and `complement`. Overlaps in a union count once. Coordinates are unwrapped and Cartesian by default. Bounded regions can repeat periodically in orthorhombic and triclinic cells.

Each geometric parameter can capture a value at declaration or depend on a live expression. Composed regions follow changes in their operands. Selections combine tests on element, ID, atom properties, group membership, distance to other atoms, and location inside a region using `and`, `or`, and `not`.

- `group` captures the matching IDs at declaration. Only deletion removes a member. Later insertions never join the group.
- `group dynamic` selects from the current atoms whenever used, including the effects of earlier edits at the same step.

Group properties, including the center of mass and mass-weighted radius of gyration, are available directly in expressions, independently of scheduled measurements. For compact clusters crossing periodic boundaries, these quantities use a consistent unwrapped representation. Circular dependencies and requests for either quantity on an empty group produce clear errors.

Dynamic regions, selections, and groups incur computational cost only when their values are required.

In a nanotube growth simulation, the insertion sphere follows the Fe cluster’s center of mass. An expression relates its radius to the cluster’s instantaneous radius of gyration. Each insertion event fixes this geometry for all placement attempts. More generally, `modify insert` can sample positions uniformly in any bounded region of positive volume, even when it contains no atoms.

### Computation, output, and modification

A protocol distinguishes what it measures (`compute`), what it records (`output`), and what it changes (`modify`). Each can refer to a group or an inline selection where applicable.

Calculations include radial distribution functions, mean squared displacements, self-diffusion coefficients, and viscosity. A result named with `as` is available to other commands and expressions.

The `every` modifier schedules recurring operations in physical time or MD steps. Measurements and output have independent frequencies. Without `every`, output and modification commands take effect immediately. Schedules and accumulated measurements continue across run segments.

### Compilation and execution

Input scripts and Rust API calls describe the same simulation specification. The compiler resolves static expressions and dependencies ahead of execution, checks the complete protocol wherever possible, and ties diagnostics to their source locations. Checks that depend on the evolving state take place when the relevant operation executes.

Parsing and interpretation stay outside the hot loop. The compiler can combine compatible operations, omit unused work, and share geometry, selection, and group calculations while their inputs remain unchanged.

## Variable particle count

The active atom count is runtime data, fixed within each MD execution segment. A single `run` can contain multiple segments separated by particle insertions or deletions. Changes in atom count alone do not require a new specialized program.

Insertions and deletions preserve the prepared potential, backend resources, and persistent CPU worker team. Any species supported by the potential can enter the system, including species absent initially.

Storage capacity can grow independently of the active count between segments, keeping that cost out of ordinary timesteps.

The same design accommodates protocols that alternate MD and Monte Carlo phases on shared backend-resident state. A rejected trial leaves the physical state and cached forces unchanged. After an accepted edit, neighbor data, forces, kinetic energy, degrees of freedom, and thermostat state all reflect the new system and the protocol before MD resumes.

### Atom IDs

An atom’s unique integer ID survives reordering, population changes, and run boundaries. The initial extended XYZ frame can supply IDs through the `id` property (`id:I:1`). These values are preserved exactly. Missing, malformed, or duplicate entries in a declared ID field are errors. Without the field, IDs run from 1 to N in file order.

Each inserted atom receives a fresh ID. Deleted IDs remain retired for the rest of the trajectory. Every extended XYZ output frame includes `id:I:1`.

## Execution backends

**A protocol has the same scientific meaning on every backend.** The physics, order of commands, and requested observables are independent of hardware. Incompatible combinations of potential, integrator, and ensemble are errors at setup.

### Native execution and feature parity

A simulation feature is complete only when it runs natively on every supported backend, with correctness tests and performance measurements for each. The same standard applies to existing features when a new backend joins rusty-md.

This covers potentials, integrators, ensembles, thermostats, neighbor lists, analyses, groups, selections, regions, particle edits, and all other simulation features. Even a single frequent measurement can dominate a trajectory if it moves data off the device. For example, a radial distribution function (RDF) uses SIMD where beneficial on AVX-512 and runs entirely on the GPUs with CUDA/ROCm.

Backends can share mathematics, algorithms, and Rust code through specialization. Scientific work always stays on the selected backend, with no silent fallback to a generic CPU implementation. Parsing, protocol compilation, file I/O, and formatting results are common host responsibilities.

### Portable CPU

**Portable CPU is the deterministic, double-precision (FP64) reference.** Its value comes from being easy to inspect, verify, and run across architectures without a required SIMD instruction set. Efficient algorithms, memory access, and parallel execution keep it useful for production trajectories as well as validation.

### AVX-512

This backend targets the AVX-512 subsets of the AMD Zen 5 (`znver5`) ISA profile. Hardware-specific instructions stay isolated from portable code. Availability depends on both CPU and operating system support, verified at setup.

The best choice of what to vectorize varies by phase. Several atomic environments may fit well together in one phase, while descriptor channels within a single environment may fill the SIMD lanes more effectively in another. Precision choices also affect how much work fits in registers and cache.

### NVIDIA CUDA

A small system may have too few atoms to keep a GPU busy. Parallelism within each environment then becomes especially valuable. For machine learning interatomic potentials (MLIPs), this may include parallelism across neighbors, descriptor channels, hidden neurons, and other model-specific dimensions.

Keeping intermediate values in registers or shared memory can reduce memory traffic. Fusing operations can also increase register pressure. During differentiation, recomputing a per-neighbor quantity may cost less than storing and rereading it. The balance depends on the model, precision, and hardware, and ultimately shows up in the cost of a complete timestep.

### AMD ROCm (future)

A future ROCm backend would share CUDA’s scientific requirements and GPU residency model. The best division of work across wavefronts and workgroups, and the benefits of mixed precision, kernel fusion, and shared memory reuse, depend on the target AMD hardware.

### Parallel execution

A single execution path per backend serves any supported CPU worker count or GPU count. The distribution of work can vary by phase, both across atoms and within each environment.

A CPU simulation creates one fixed worker team at setup and shares it across all threaded phases, timesteps, and run segments. This keeps thread creation out of the hot loop. The number of active workers can vary by phase, down to one when serial execution is faster.

When several GPUs advance one trajectory, they exchange data directly through peer connections. Work can move between devices while atom IDs remain stable and each physical contribution counts exactly once.

### GPU residency

**GPU execution begins at initialization and extends through final analysis.** The host orchestrates the protocol. The GPUs own the working state and perform all numerical simulation work.

The GPUs generate initial velocities when requested, build the first neighbor list, and evaluate the initial forces. During MD they handle integration, forces, thermostat updates, random draws, and reductions. They decide when to rebuild the list and perform the rebuild.

The same principle extends to observables, expressions that read simulation state, and particle edits. In the nanotube example, the GPUs can compute the catalyst’s center of mass and radius of gyration and sample a position in the resulting sphere without a host round trip.

Device resources and compatible state persist across run segments, ensemble changes, and particle edits. Host transfers are limited to inputs, essential control information, and requested results. Small systems are particularly sensitive to launch overhead and host synchronization. The design favors few launches and asynchronous execution while preserving the order in which commands observe and change state.

Device capabilities, available memory, and required peer connectivity are checked at setup and whenever requirements change, including growth of atom or neighbor storage. An unmet requirement stops the run with a clear diagnostic. Working data and computation stay on the GPUs.

## Numerical precision

**Precision and determinism are independent choices.** Portable CPU uses FP64 throughout. For AVX-512, CUDA, and future ROCm backends, mixed precision offers a way to increase throughput where the physics permits it. Storage, arithmetic, and accumulation can each benefit from a different precision in the same calculation.

Positions, velocities, integration, and thermostat state favor FP64 because their errors can carry into every subsequent step. For MLIPs, one possibility is single precision (FP32) for computationally expensive operations such as descriptor construction, neural network evaluation, and differentiation, with FP64 accumulation of forces and global observables. Accuracy and stability determine where higher precision remains essential.

## Determinism and reproducibility

**Portable CPU guarantees bitwise reproducibility at a fixed worker count.** Given the same inputs, seeds, executable, hardware, and floating-point environment, repeated runs reproduce the simulation state and numerical observations bit for bit. Worker scheduling and equivalent splits into run segments leave that result unchanged.

Changing the worker count can change the grouping of floating-point sums. Neither CPU backend guarantees bitwise agreement across worker counts.

AVX-512, CUDA, and future ROCm backends allow nondeterministic execution when it improves throughput. Atomic force updates and parallel reductions may add contributions in different orders. Every contribution still counts exactly once.

For a given physical state, every backend respects the same cutoff and boundary rules, periodic image identities, atom IDs, and order of scheduled actions. Over time, roundoff can lead to different trajectories and therefore different decisions based on the evolving state.

Random draws belong to a seed and a simulation event. Distinct stochastic operations, occurrences, and sampling attempts have distinct random draw identities, preserved across equivalent run segments. Stable atom IDs identify per-atom draws, and the absolute MD step identifies a global stochastic velocity rescaling (SVR) event. A given event receives the same draws regardless of worker count, GPU count, work distribution, or output frequency.

## Physical conventions

### Dynamics and observables

The units are Å, fs, amu, eV, and K. Temperature and thermostatting share the same degrees of freedom, giving 3N for N active atoms in unconstrained dynamics. Kinetic observations describe the state after the full integration step, including thermostat scaling.

### Interatomic potentials

Chemical symbols determine the mapping to model species indices, even when only a subset of species is present. The model defines its cutoffs and optional terms. For NEP4 these include global or species-specific radial and angular cutoffs, `l_max` switches, and any specified ZBL repulsion. Support limits are explicit, and unsupported models fail at setup. For NEP4, neighbor counts in model files are storage hints. The physical cutoffs determine the complete atomic environment.

Physical cutoffs apply to current distances. A truncated, unshifted pair potential retains the original energy and force strictly inside the cutoff. Both vanish at and beyond it.

### Periodic neighbors

Every periodic image required by the interaction belongs to the local environment, excluding only the atom’s own zero image. Image identities survive boundary crossings. Full lists, half lists, and other representations are equivalent when each physical contribution counts exactly once and every many-body environment is complete.

In a fixed orthorhombic or triclinic cell, a buffered Verlet list covers all images at or within the applicable cutoff plus a configurable skin. If any atom’s unwrapped displacement since the last build exceeds half the skin, the list is rebuilt before the next force evaluation.

## Scientific validation

Backends that share code can also share an error. Independent double-precision references provide a check on Portable CPU itself. Validation of each optimized backend compares its results with both at identical coordinates. Each precision policy has documented, justified absolute and relative tolerances for energies, force components, and virials. These apply across systems and hardware, including paths that use approximate math.

Energy derivatives provide a second check away from cutoff discontinuities. Finite differences of energy with respect to atomic positions test forces. Deforming the cell and positions together tests the total configurational virial in eV. For `r′ = (I + ε)r`, the convention is `W[a,b] = −∂U/∂ε[b,a]` at zero deformation.

Long trajectories can diverge even when both implementations are correct. Short-time integration, NVE energy drift, NVT statistics, and relevant physical observables reveal different kinds of error across backends, worker counts, and GPU counts. NVE drift estimates account for energy jumps at unshifted cutoffs. Repeated nondeterministic runs expose systematic bias and excessive variability.

Portable CPU reproducibility is tested bit for bit at each fixed worker count. Comparisons across worker counts on either CPU backend use numerical tolerances at identical physical states. Atom identities and random draws for a given event remain exact when the distribution of work changes.

Exhaustive image enumeration provides an independent test of neighbor coverage. Separate tests of geometry and membership cover boundary points, overlapping regions, periodic crossings, particle edits, and split runs.

Safe Rust is the default. Narrow interfaces with documented safety invariants keep `unsafe` operations open to review.

## Performance and benchmarking

**The measure of an optimization is how much sooner a scientifically valid trajectory finishes.** Kernel timings locate bottlenecks. Complete timesteps reveal whether the gain survives neighbor rebuilds, synchronization, and reductions.

A useful comparison reports wall time per step, µs/day at the actual timestep and normalized to 1 fs, and variability across repeated runs with matched settings and hardware budgets. Precision, determinism, and validation results give those numbers their scientific context.

On every backend, end-to-end benchmarks measure complete scripted simulations from initialization through final output, including scheduled computations, particle modifications, and completion of asynchronous work. Setup time is reported separately.

For GPUs, peak memory per device, host–device transfers, inter-GPU communication, and synchronization help explain how a single trajectory scales across GPU counts.

**Performance gains need to generalize across supported system sizes and potential parameterizations.** Hardware capabilities, neighbor populations, and descriptor dimensions can guide algorithm selection and work distribution. Hard-coded paths, worker counts, or tuning tables for specific benchmarks, atom counts, MLIPs, or parameter combinations fall outside this design.

Systems and models held out from tuning reveal gains and regressions across sizes, compositions, geometries, and MLIP parameterizations. Once accuracy and reproducibility are established, the goal is the highest trajectory throughput across representative workloads. When performance is equivalent, the simpler design wins.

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
| Mixed precision in MD | P. Eastman et al., [PLoS Comput. Biol. **13**, e1005659 (2017)](https://doi.org/10.1371/journal.pcbi.1005659). |
| Reproducible summation | Ahrens, Demmel, and Nguyen, [ACM Trans. Math. Softw. **46**, Article 22 (2020)](https://doi.org/10.1145/3389360). |
| Physical validation | P. T. Merz and M. R. Shirts, [PLoS ONE **13**, e0202764 (2018)](https://doi.org/10.1371/journal.pone.0202764). |
| Performance measurement | T. Hoefler and R. Belli, [*Scientific Benchmarking of Parallel Computing Systems*](https://doi.org/10.1145/2807591.2807644), SC15 (2015). |
