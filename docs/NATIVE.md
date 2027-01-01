# Native execution audit

## Design 0.10

See the [implementation notes](ARCHITECTURE.md#cuda-execution) and [release checks](RELEASE-0.4.0.md) for 0.4.0. CPU changes since 0.3.0 address correctness. Performance work in this release applies to CUDA.

## Design 0.9

The [coverage table](COVERAGE.md#operation-inventory) maps each operation
to its Portable, AVX-512 and CUDA implementations. The
[device program](ARCHITECTURE.md) uses primary-resident trajectory state
and partitions force environments by central atom. When an additional
GPU participates, peer reads supply the full environment and an ordered
join precedes the global reduction. Only one physical GPU was available
for this audit. The [release verification commands](CUDA.md#release-verification)
check the PTX in the binaries and use CUPTI to identify launched kernels,
memory copies and synchronization points on the selected ordinals.

The [review regressions](VALIDATION.md#design-09) cover both CPU paths
and the CUDA gate.

### Auditing the released trajectory

Use the [public comparison drivers](CUDA.md#interleaved-trajectory-measurements)
to measure completed steps and whole scripts. Record device activity on
a separate run of the same input with the same observation schedule.
A launch count identifies execution. The independent physical checks
in [validation](VALIDATION.md#design-09) determine whether its answer
is accurate.

The CUDA build embeds PTX in the CLI, benchmark, library clients and
test programs. The [package workflow](CUDA.md) can also include a
native image for a specific architecture. Check the installed programs,
the image observed at module load and the commands that ran on it.
Two builds with equal SASS can still use different grids or launch
sequences. Use the [counter reader](CUDA.md#hardware-counters-on-a-single-gpu)
to inspect the work submitted to the GPU.

An uninterrupted unsampled advance keeps positions, velocities, forces,
neighbor lists, thermostat state and numerical feedback on the GPU.
Setup copies the initial inputs. A completion status, an edit decision
or a requested measurement can cross a run boundary. A frame callback
requests positions, velocities and forces. The cached host copy becomes
stale on advance or commit. To isolate the cost of readback, compare
[frame and sample callbacks](CUDA.md#frame-and-sample-callbacks) at
the same cadence.

The stream-partition tests split one GPU into several row ranges.
They exercise ownership, including ranges with no centers. Only the
[physical peer checks](CUDA.md#physical-peer-tests) can establish device-to-device
visibility, link traffic and speedup for a second GPU.

### CPU changes in design 0.9

The [group reduction](../src/spatial/group.rs) finds the lowest
selected signed ID before unwrapping. Portable scans packed membership
bytes for sparse groups. For denser groups it starts with the smaller
ID at the ends of the selected span, then checks the interior. Input
order can be arbitrary. The [AVX-512 path](../src/spatial/wide.rs)
reduces masked packets of eight signed IDs and searches for the winning
member. It reapplies the mask when locating the winner because the
maximum signed ID is both a valid atom ID and the neutral minimum
operand. Both paths include the tail.

The [clipping arithmetic](../src/exact/clipping.rs) keeps the
outward-rounded intervals and the original elimination order. On
x86-64, runtime FMA detection selects an inlined implementation of
the product residual. Other hosts retain the portable `mul_add` path.

## CPU execution for design 0.8

The CLI requires a backend. The Rust API and the compiler enter the same [simulation builder](../src/simulation.rs). It checks the ISA once, prepares a specialized force evaluator and creates one team, including the caller. A checked capability also travels with the resident state for operations outside the loop. The AVX-512 build requires F, DQ, VL, FMA, POPCNT, AVX2 and OS support. No global target flags are needed. A missing capability is an error.

## Execution paths

The last column links to the relevant test suites. The [architecture](ARCHITECTURE.md) details the original kernels. Newly implemented paths are marked **new**.

| Feature and control path | Portable CPU | AVX-512 | Tests |
| --- | --- | --- | --- |
| Setup, XYZ, replication, initialization | Host atom order, signed IDs, seeded Maxwell stream | Same, then pack active species and check ISA | [input](../tests/input.rs), [model](../tests/model.rs), [protocol](../tests/protocol.rs) |
| LJ and Morse through Verlet | Four-lane half rows, Newton scatter | Eight-lane full rows, private central writes | [pairs](../tests/pairs.rs), [boundaries](../tests/boundaries.rs) |
| NEP4 including ZBL and element cutoffs | Four-neighbor packets, ten interleaved neurons, direct small-row contraction | Species packets, eight angular channels, packed matrix and network operations | [nep](../tests/nep.rs), [shapes](../tests/shapes.rs) |
| Binning, image shifts and compact refresh | Cartesian or fractional bins with exact translations | Vector primary wrapping and rebasing for all radius tables | [wrapping](../tests/wrapping.rs), [translated](../tests/translated.rs) |
| Neighbor search and cutoff decisions | Sixteen-candidate blocks with pair-specific limits | Eight-lane masks and compact stores with broadcasts, register tables or gathers | [images](../src/neighbors/tests.rs), [boundaries](../tests/boundaries.rs) |
| NEP classification and layout | Active species mapping and row packets | Buffered angular and outer shells tagged during search, packed species up to eight, stable per-worker buckets | [shells](../src/neighbors/tests.rs), [edits](../tests/edits.rs) |
| Kicks, drift, skin, kinetic and scale | Specialized Verlet loop on packed triples | Eight-atom blocks, same boundary replay | [dynamics](../tests/dynamics.rs), [switching](../tests/switching.rs), [allocations](../tests/allocations.rs) |
| Force, energy, virial and pressure | Worker scatter arrays and ordered reduction | Full pair rows or NEP scatter with team reduction | [pairs](../tests/pairs.rs), [nep](../tests/nep.rs), [edits](../tests/edits.rs) |
| NVE, four-element NHC, SVR | Scalar chain and step-keyed RNG, fused velocity passes | Same controller algebra and SIMD passes | [chain](../tests/chain.rs), [ensembles](../tests/ensembles.rs), [temperature](../tests/temperature.rs) |
| **New** target specialization | Constant loop, inline ramp or prepared expression with spatial queries | Same policies specialized with vector kernel | [temperature](../tests/temperature.rs), [spatial_protocol](../tests/spatial_protocol.rs) |
| **New** value, subgroup thermo, atom lookups, XYZ | Direct masked reads, kinetic and force reductions | SIMD masked reductions, ordered filtered rows | [spatial_protocol](../tests/spatial_protocol.rs), [groups](../tests/groups.rs), [cli](../tests/cli.rs) |
| **New** RDF, reused or independent search | Paired ranges on full lists, one-sided grid or image slabs | Same ownership rules, vector half stencil, compressed bin batches or vector slab lanes | [rdf](../tests/rdf.rs) |
| **New** MSD and diffusion | Align ID cohort on edits, eight displacement sums | Same cohort, masked xyz vectors and popcounts | [analysis](../tests/analysis.rs), [groups](../tests/groups.rs) |
| **New** viscosity | Fused kinetic xy/xz/yz and sampled virial | Three masked SIMD sums, same trapezoids | [analysis](../tests/analysis.rs), [groups](../tests/groups.rs) |
| **New** captured IDs, elements, property and Boolean masks | Ordered merge or indexed IDs, row predicates and byte masks | Signed ID and property packets, byte masks | [native_spatial](../tests/native_spatial.rs), [groups](../tests/groups.rs) |
| **New** distance to other members | Cached target rows, conservative bounds, exact closest images | Eight query centers, reciprocal slab filters with lane replay | [native_spatial](../tests/native_spatial.rs) |
| **New** seven solids, four operations, unwrapped or periodic | Closed predicates, determinant replay, lattice enumeration and short-circuit trees | Eight queries with short-circuit masks and lane-specific images | [regions](../tests/regions.rs), [native_spatial](../tests/native_spatial.rs) |
| **New** center of mass and radius of gyration | Two passes, common unwrapped anchor and eight partials | Vector spans and mass moments with exact replay of ambiguous images | [groups](../tests/groups.rs), [spatial_protocol](../tests/spatial_protocol.rs) |
| **New** uniform placement and distances | One keyed proposal at a time, nearest-image exclusion | Same proposal stream, vector contact and overlap reduction | [groups](../tests/groups.rs), [spatial_protocol](../tests/spatial_protocol.rs) |
| Insertion, deletion, bulk removal, trial and commit | Spare resident state, prepare new species, rebuild and evaluate | Same transaction with vector list and force kernel | [edits](../tests/edits.rs), [groups](../tests/groups.rs) |

An isolated selection's potential or virial uses the prepared evaluator's trial buffers and the same team. This extra force calculation is explicit in the [scope rules](PROTOCOL.md#restricting-commands). Parser, scheduling, expression binding, formatting, file operations and independent test oracles run outside the specialization. Results are published only at their declared deadlines.

## Granularity and numerical safeguards

* The serial parts of a single proposal, three Gaussian draws, four thermostat variables, ID allocation and interval arithmetic have no long independent vector dimension. Preserving draw order also keeps rejection reproducible. Species names and static ID masks are compared when the population changes. Merging sorted signed IDs is linear. Unsorted populations use indexed lookups. A retained cohort eliminates lookup on unchanged steps.
* Contiguous selection bytes support native Boolean operations without repacking. Expensive spatial searches split disjoint output blocks on the resident team, with at least one full packet per task. Small cases stay on the caller. Reusing the team inside a target expression does not lend a worker a script callback.
* The [AVX-512 stencil](../src/neighbors/packets.rs) searches the maximum radius and checks each lane against its own radial, angular and applicable ZBL limits plus skin. Uniform limits use broadcasts. Nonuniform tables use one register per row up to eight species, two through sixteen and indexed gathers above sixteen. The packed shell class survives compaction. Ordered appends to species buckets stay scalar within each worker because accepted neighbors can share a destination.
* Independent RDF searches keep one orientation per image pair and exclude every self image. Directed lists assign each worker ranges from opposite ends to balance accepted hits. Vector lanes compress into a private buffer before counting. RDF uses private integer histograms. Incrementing repeated bins in lane order avoids scatter conflicts. Scalar tails and uncertain distances reuse exact shell tests on original coordinates and integer images. Narrow near-boundary and exceptional translation paths are shared. Wide execution never changes the selected MD backend.
* MSD and shear sum eight independent partials before horizontal reduction. Below two full packets a direct unmasked shear sum avoids three horizontal reductions. Ordinary kinetic integration keeps its established order. New MSD and stress reductions can differ from older output by roundoff.
