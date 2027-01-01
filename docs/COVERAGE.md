# Design 0.10 execution and evidence

Use the [CUDA setup and verification guide](CUDA.md) to build the device
program and exercise the [public fixtures](../tests/fixtures/README.md).
The [numerical checks](RELEASE-0.4.0.md#precision-and-limits) retain the
FP64 limits and set separate component limits for optional mixed NEP. The [architecture](ARCHITECTURE.md) explains
how the CPU and GPU programs implement the same physics.

## Entry points

* `rusty-md` reads a compiled `Protocol`. The `check`, `run` and `execute` methods initialize
  a trajectory. `Protocol::from_spec` and `SimulationSpec::start` are the Rust
  setup paths alongside `Simulation::new` and `SimulationSpec::start_with`.
* `advance`, `run`, `run_samples` and protocol segments share the resident program. Direct
  state readers include `sample`, `system`, `forces`, `statistics`, `Frame`
  callbacks, `SpatialState`, group diagnostics and trial callbacks.
  [Device tests](../tests/device.rs) check every-step CUDA callback
  prefixes at failures, after edits and across neighbor growth for
  kinetic, energy and tensor samples. The [resize gate](../tools/check_cuda_resize.py)
  also checks aligned and partial observation blocks against stepwise
  activity, including masked launches and exact transfer sizes.
* `Measurement` supports global or selected sampling. Script computations
  additionally hold value expressions, named readings and subscriptions.
  Group, geometry and temperature closures can observe host references.
  CUDA compiles explicit expression, selection and geometry programs for these operations.
* `rmd-bench`, the standalone clients in `tools/` and the CLI comparisons
  time different boundaries. Use identical input, clock, sampling and
  output when comparing. The public corpus lives in `tests/fixtures`.
  Fitted controls, study records and raw runs stay outside Git.

## Operation inventory

The [release coverage check](../tools/cuda_coverage.py) expands the kernel
names in this table against the PTX extracted from the executables. Its
`inventory.tsv` gives the launch count on each device and the public traces
that reached each entry. A shared kernel can serve several operations. Its
launches show that code ran, while the tests in each row check the individual
results. The timing column names the separate measurement drivers.

Two sites per rank exercise the combined network and edge derivatives
at both matrix widths. The 128-site traces also check the layout chosen
for the device. A combined pass must have one launch per geometry pass
and no separate backward launch. The shape tests cover periodic rows
longer than a block, including energy, forces and virial after a step.

| Operation | Portable | AVX-512 | CUDA kernels and work | Correctness evidence | Timing evidence |
|---|---|---|---|---|---|
| XYZ setup, signed IDs, masses, velocities, replication | System rows | Same | `lattice`, `initialize` · Expand lattice and rows, retain supplied values | input, cli | CLI setup |
| Maxwell velocities | Seeded stream | Same | `initialize` · Seeded per-atom events | device, dynamics, switching | setup |
| Initial state and check | Prepared Verlet | ISA check and prepared Verlet | `check_input`, `configure` · Initial list, force and bath | cli, protocol, device | setup |
| Image search, both handednesses, multiple images | Cartesian or fractional bins | Vector wrapping and stencil | `candidate_rows`, `slab_index`, `slab_rows`, `slab_lj`, `slab_morse`, `neighbors` · Identify integer shifts, complete environments | device, boundaries, translated, neighbors, check_images | CUPTI phases |
| Buffered build and growth | Half or directed rows | Full grouped rows | `neighbors`, `nep_geometry*` · Inclusive per-pair limits and growable storage | neighbors, shapes, device | CUPTI phases |
| Refresh, skin and rebuild | Displacement maximum | SIMD drift and tail | `drift`, `drift_nhc`, `finish_drift_*` · Device decision before force | boundaries, allocations | rmd-bench |
| Overlap, boundary and translation recovery | Fixed-point replay | Uncertain lanes | `neighbors`, `cell_queries` · Exact device replay | boundaries, translated, wrapping, check_exact | CUPTI phases |
| Lennard-Jones | Half scatter | Full central rows | `prepare_pair`, `screen_lj`, `slab_lj`, `lennard_jones`, `lennard_jones_kick`, `lennard_jones_sample_kick` · Strict unshifted law | pairs, translated, lammps | rmd-bench LJ |
| Morse | Half scatter | Full central rows | `prepare_pair`, `screen_morse`, `slab_morse`, `morse`, `morse_kick`, `morse_sample_kick` · Strict exponential law | pairs, translated, lammps | rmd-bench Morse |
| NEP4 preparation and species | Packed pairs | Padded species tables | `nep_prepare`, `nep_check` · Device tables and scales, new species | model, edits | setup, CUPTI phases |
| Radial and angular bases | Four bonds | Species packets | `nep_bonds*`, `nep_mono*`, `nep_radial_map`, `nep_project_*`, `nep_geometry_factored` · Ordered pair channels, shared single-species projections and derivatives | nep, shapes | rmd-bench NEP |
| Harmonics, powers and six optional terms | Generated scalar | Generated SIMD | `nep_moments`, `nep_invariants`, `nep_adjoint*`, `nep_network_*`, `nep_batch_*` · Degree 0–8 moments and adjoints | shapes, angular fixture | shape_cases |
| Network and gradient | Interleaved neurons | Eight-site tiles | `nep_neural`, `nep_derivatives`, `nep_network_*`, `nep_batch_*`, `nep_refine` · Hidden activation, reverse contraction and local FP64 correction | nep, shapes | shape_cases |
| ZBL and switching | Directed half contribution | Vector directed terms | `nep_geometry*`, `nep_assemble*` · Screening, switch and derivative | nep, shapes, translated | rmd-bench YC |
| Site derivatives and force assembly | Private scatter | Site scatter and reduction | `nep_backward*`, `nep_network_local_*`, `nep_assemble*`, `nep_kick` · Unique ownership and reverse forces | nep, translated, shapes | CUPTI phases |
| Energies and full virial | Ordered reduction | Fused vector partials | `finish` · Reduction by requested level | pairs, nep, lammps | rmd-bench |
| Kinetic, temperature and pressure | Mass sums, trace | SIMD sums | `kick`, `nep_kick`, `lennard_jones_kick`, `lennard_jones_sample_kick`, `morse_kick`, `morse_sample_kick`, `finish`, `finish_nhc`, `finish_scale_nhc`, `finish_drift_nhc`, `finish_drift_svr`, `refresh_kinetic`, `scalar` · Full-step observables | dynamics, protocol, switching, check_observations | observable_bench |
| Velocity Verlet, NVE and continuation | Specialized loop | Vector kicks and drift | `drift`, `drift_nhc`, `finish_drift_*`, `kick`, `nep_kick`, `lennard_jones_kick`, `lennard_jones_sample_kick`, `morse_kick`, `morse_sample_kick`, `finish`, `finish_nve`, `finish_nhc`, `finish_scale_nhc` · Persistent integrator | dynamics, switching | rmd-bench |
| Four-link NHC | Subcycles | Same, vector scaling | `control`, `finish`, `finish_nhc`, `drift_nhc`, `finish_drift_nhc`, `finish_scale_nhc`, `scale` · Adaptive cycles and bath energy | chain, lammps | rmd-bench nhc |
| Global SVR | Step-keyed stream | Same, vector scaling | `finish`, `finish_drift_svr`, `scale` · Signed scale, event draws | dynamics, ensembles | rmd-bench svr |
| Switches and ramps | Inlined policy | Inlined policy | `configure`, `ramp` · Retain state and inline ramp | switching, temperature | check_policies |
| Dynamic targets | Bound functions | Bound SIMD reads | `scalar`, `control` · Compiled feedback including spatial queries | temperature, spatial_protocol, check_observations | check_policies |
| Scalar math, guards and named values | Expression tree | Same | `scalar`, `publish` · Ordered lazy expressions and results | protocol, feedback_storage | protocol_bench |
| Atom IDs, property reads and peak force | Ordered lookup | SIMD peak | `scalar`, `peak` · Selected rows and reductions | spatial_protocol | protocol_bench |
| Static and dynamic group membership | ID capture and masks | SIMD comparisons | `capture`, `predicate` · Stable ID sets and live masks | groups, native_spatial, device | spatial_bench |
| Selection predicates and Boolean combinations | Row tests | Vector masks | `predicate` · Mass, component, speed, force and energy comparisons | native_spatial | spatial_bench |
| Within and avoidance | Closest images | Vector candidate tests | `predicate`, `place*` · Exact minimum distances and overlaps | groups, native_spatial | spatial_bench |
| Center of mass and radius of gyration | Two passes | SIMD spans and variance | `group_offsets`, `moments` · Lowest-ID unwrap and ambiguity tests | groups, check_observations | spatial_bench |
| Block and plane | Closed bounds and projection | Packet comparisons | `region_setup`, `contains*` · Closed faces | regions | region_bench |
| Sphere and ellipsoid | Norm and exact replay | Packet norms | `region_setup`, `contains*` · Closed curved surfaces | regions, native_spatial | region_bench |
| Cone and cylinder | Frustum | Vector projections | `region_setup`, `contains*` · End faces and radial condition | regions | region_bench |
| Prism | Determinant replay | Guarded projections | `region_setup`, `contains*` · Oriented closed parallelepiped | native_spatial | region_bench |
| Union, intersection, difference, complement | Short circuit | Masked operands | `contains*` · Resolved Boolean trees | regions, native_spatial | region_bench |
| Periodic repetition | Candidate enumeration | Lane ranges | `contains*`, `draw_region*` · Conservative bounds and exact filter | regions, native_spatial | region_bench |
| Uniform placement and retries | Volume sampler | Vector exclusion | `draw_region*`, `place*` · Event streams, overlap thinning and clipping | groups, regions, native_spatial | region_bench |
| Direct and random insertion | Spare rows | Same | `place*`, `copy_rows`, `commit_event` · ID allocation, velocity and placement | edits, spatial_protocol, check_observations | rdf_protocol, region_bench |
| Single and bulk deletion | Ordered survivors | SIMD mask | `plan_change`, `copy_rows` · Stable compaction and search range | groups, edits, probes, check_observations | rdf_protocol |
| Trials, acceptance and rejection | Spare list and force | Vector scratch | `change_extent`, `copy_rows` · Transactional state including bath | edits | trial_bench |
| Compiled acceptance conditions | Bound predicate | Bound predicate and SIMD groups | `predicate`, `summary`, `scalar` · Decide on the full candidate | edits, cuda_coverage | trial_bench |
| Selected thermodynamics | Isolated trial | Vector trial | `isolate_rows`, `isolate_edges`, `observation` · Isolated list, energy, virial and force | groups, spatial_protocol, check_observations | protocol_bench |
| RDF and normalization | Half list, grid or slab | Compressed bins | `rdf_index`, `histogram`, `replay_shells`, `average`, `commit_rdf` · Distinct images and exact shell placement | rdf, check_rdf, check_observations | rdf_bench |
| MSD and diffusion | ID cohort | Masked displacements | `measure` · Persistent origins, survivor reduction | analysis, groups, check_observations | observable_bench |
| Viscosity | Shear and trapezoids | Vector shear | `measure` · Membership reset, correlation and integral | analysis, groups, check_observations | observable_bench |
| Output, event ordering and callbacks | Scheduled boundary | Same | `pack_rows`, `scalar`, `sampling_status` · Evaluate and compact requested records | cli, protocol, device | rdf_protocol, trajectory_comparison |
| One trajectory across devices | Worker team | Worker team | `join` · Peer exchange, global results, no host staging | Requires multiple GPUs | Requires multiple GPUs |

## Explicit frame readbacks

The sample and frame variants of [the same client](../tools/frame_bench.rs)
advance an identical trajectory. A sample requests the selected observables.
A frame also requests positions, velocities and forces. Compare the copies
and synchronization at a fixed sampling interval with the
[CUDA tracing tools](CUDA.md). Include the final read and separate setup
from the steady integration window.

## Release checks on public fixtures

See [0.4.0 results](RELEASE-0.4.0.md) for the current gate.

### Historical 0.3.0 checks

On an AMD Ryzen 9 9955HX, the default CPU suite passed 377 tests in
debug and release. Each CPU profiling configuration passed 378. On one
RTX 4070 Laptop GPU (sm_89), the required CUDA suite passed 386 tests.
The PTX and native builds each recorded 27,487 launches across 69 of
the 70 production kernels. The native run disabled PTX JIT.

The [independent integrations](VALIDATION.md#independent-integration-from-step-zero)
covered 17 systems with two skins and two output schedules each. Across
portable CPU, AVX-512, CUDA PTX and native CUDA, the largest absolute
difference in kinetic energy after 100 fs was about 6.82 × 10⁻¹³ eV.
The limit was 10⁻¹⁰ eV.

## Physical device coverage

The single-GPU suite checks all production entries except the peer join.
A second physical GPU with reciprocal peer access is required to verify
inter-device traffic, synchronization, error propagation and scaling.
See the [physical peer tests](CUDA.md#physical-peer-tests).
