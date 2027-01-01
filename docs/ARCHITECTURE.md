# Execution and physics

The [execution inventory](COVERAGE.md) maps commands to CPU paths,
CUDA kernels, tests and timing drivers. The [CPU execution audit](NATIVE.md)
describes the portable and AVX-512 paths. [Device execution](#cuda-execution)
explains how CUDA stores the same state and schedules work.

## Preparing a program

The protocol compiler checks static atom references before opening
outputs. For `system ... repeat`, it keeps a sorted copy of the input
IDs. A new positive ID has a known rank in the allocator's sequence,
which starts above the largest positive ID, wraps to one and skips
existing IDs. Comparing this rank with the number issued lets
[preflight](../src/protocol/preflight/ids.rs) check a repeated
structure without allocating a table of replicas. Deletion never
releases an ID. If an edit's effect depends on live data, execution
checks the remaining uncertain references.

`Simulation::new` checks the state and settings, matches symbols, prepares the model, builds the first list and evaluates the initial force. The public state is in atom order. `SimulationSpec::start_with` can also replicate source rows and generate velocities on the chosen backend. The compiler defers these operations until backend selection. An explicit `Protocol::specification()` materializes the equivalent initial conditions for a host reader.

On the CPU a boxed `Program` erases the type only at the boundary of a run segment. The resident `Verlet<K>` retains the force kernel and backend. Each segment dispatches once to an integrator specialized over the controller and, for constant targets, the output level. Timesteps, masses, interaction parameters, fitted weights, shapes and observation intervals remain data.

The loop in [simulation.rs](../src/simulation.rs) advances in this order.

1. Propagate the first chain half-step if present. Fuse its scale, the first velocity kick, drift and displacement check.
2. Rebuild before force evaluation if any squared unwrapped displacement exceeds (skin/2)². Otherwise refresh packed coordinates with the same image translations.
3. Compute one new force. Compile-time flags select whether the same call accumulates energy and virial. The only output choice at runtime is whether this absolute step is scheduled.
4. Apply the second velocity kick. Accumulate kinetic energy here only when demanded by sampling or the thermostat. Apply any final thermostat scale and update kinetic energy by its square. Report quantities for the completed step.

The force buffer, unwrapped coordinates, displacement reference, control state and absolute clock persist between runs. There is no implicit end-of-segment sample. Callbacks run synchronously on the caller after workers join. They receive immutable borrows. No ordinary step requires heap allocation inside the engine.

## From a protocol to the same loop

The [language compiler](../src/protocol/compile.rs) and Rust constructors produce a [`SimulationSpec`](../src/simulation/spec.rs) containing the initial system, interaction model, timestep, skin and ensemble. The backend and team size enter when starting it. The compiler resolves names to slots, folds constants, converts units, reads the inputs and checks both arms of conditionals. A [forward pass](../src/protocol/preflight.rs) checks known atom IDs and the first deadlines at which results become available. It drops facts that depend on runtime control flow.

For recurring deletions of a fixed or captured ID, a [timeline pass](../src/protocol/preflight/timeline.rs) tracks the remaining steps to the second firing relative to registration. It also keeps the earliest known deletion per concrete ID or captured value. Each assignment from a live lookup gets a fresh identity. Copies share that identity. A known arithmetic subtree has the same typed identity whether computed inline or assigned to a variable first. The [capture table](../src/protocol/expr/capture.rs) gives the same number to a pure operation on the same ordered operand versions. It distinguishes integer operands from binary64 bit patterns. A chain of assignments like `let x = x + x` needs only one new operation per visit. At a join, two slots still agree if they agree on each incoming edge. This is checked separately for IDs and arithmetic operands. For example, `1` and `1.0` delete the same atom but behave differently when added to 2⁵³. A deletion survives the join only if both edges guarantee it for the value in question. A later registration can conflict on its first firing, with nominal deadlines defining the order within each step. The pass uses the runtime period and rounding rules. Fallthrough and continue paths join at the next iteration. Break paths join the loop exit. Only progress guaranteed on every incoming path counts. Direct integer-index runs can be summed as an arithmetic series. For run-only bodies, each comparison of a loop index with a known integer partitions the progression at that integer. The pass sums only the selected intervals. When a guard singles out one index, it evaluates run durations there with the usual typed arithmetic and physical time conversion. Other loops have a fixed budget of extra body visits per syntax node. The pass can conservatively summarize the middle of a long range and retain its last two indices for descending periods and final captures. Decisions that need live state retain runtime checks.

A [backward pass](../src/protocol/plan.rs) finds the highest observable level a statement's successors may need before the next change of state. It takes the union at branches, iterates loop requirements to a fixed point and allows zero-length runs to pass demand through. An edit separates the reads used to specify the proposal from reads of the resulting state. The [scheduler](../src/protocol/schedule.rs) applies this rule backwards to each group of events due on the same step. It then executes them forwards in the order specified in the [language guide](PROTOCOL.md#event-order).

The [interpreter](../src/protocol/runtime.rs) requests a segment up to the next event or run boundary. For a terminal observation at absolute step S, interval S has only one multiple in the segment. This reuses the same force and reduction code as a Rust sampling schedule. On CPU a long run without events needs one dispatch. On CUDA the scheduler can enqueue measurements across many boundaries in one submission window. The caller handles control flow and file I/O. A switch replaces the controller and sampling metadata. If a direct API switch follows an unsampled NVE step, the engine can run the same backend kinetic reduction without applying a kick. Scripted switches request that reduction at the preceding boundary.

The [target compiler](../src/protocol/expr/target.rs) binds dynamic target arithmetic, slots and physical reads into numeric functions. A named result used for feedback publishes its latest value only when sampled. The [driven loop](../src/simulation/temperature.rs) resolves ramp versus prepared function at segment entry. The ramp instantiation inlines the two endpoint branches and direct interpolation from an absolute step offset. The expression instantiation calls the bound function before a step. Both share the existing Verlet implementation. It combines feedback and output dependencies on each force evaluation. No parser, symbol lookup or statement interpreter enters that loop. Constant targets use the original specialized loop without a per-step check for a temperature program.

## Spatial and measurement dependencies

[Spatial state](../src/spatial/mod.rs) borrows the simulation arrays and its checked backend capability. Expressions inside a segment can borrow the idle worker team for a spatial query. The segment keeps exclusive access to the evaluator at all other times. Lexical binding captures ordinary arguments and references to live inputs. The language resolves earlier declarations, while a recursion guard rejects cyclic API callbacks before taking the same cache lock again.

Static groups save IDs. Dynamic predicates memoize masks by trajectory, population revision and relevant state changes. A version for published results covers updates at the same physical time. The key for live resolvers also includes the applied target and which observables are available. A feedback callback can require less than a simultaneous output. Mass moments have a separate cache, since even an unchanged population can move. A live region supplies geometry only to a consumer. Placement holds the resolved solid and exclusion masks across attempts for one event. Group tasks work on disjoint row ranges. Selected expressions borrow the membership mask first. Count, kinetic energy and temperature use group methods directly. Only an evaluated field needing interactions requests an isolated sample. The command can reuse this sample for further fields, and a short-circuited branch cannot trigger a sample or an empty-group error. Isolated evaluations use the spare state without committing its list or counters.

Each composite live geometry [reuses two operand slots](../src/spatial/region/operands.rs) while branches move to the next revision. The last reader of a slot releases its children before returning the slot for reuse. A Rust reader retaining a historical snapshot keeps its original value. The [enclosure solver](../src/spatial/region/enclosure.rs) streams clipped convex pieces through reusable plane buffers. For each Cartesian axis it eliminates the other two coordinates to obtain a conservative sampling interval. For fully periodic Boolean expressions a uniform draw in the primary lattice cell suffices.

The [shared projection routine](../src/exact/clipping.rs) keeps the input plane equations. It carries a signed residual and an error bound through each elimination. When cancellation, overflow or underflow makes a sign or quotient unreliable, it reconstructs the expression from the original values in fixed-width integer bins. A nearly parallel pair can also be discarded if it provably accepts the entire interval found from the other faces. Otherwise the solver retries without that shortcut. Only the resulting enclosure expands outwards. A CPU operand stores that result with its immutable snapshot. Recycling the slot clears the cached result.

The [region predicates](../src/spatial/region.rs) first classify points in binary64, eight at a time on AVX-512. Recheck uncertain lanes using [signed products](../src/exact/regions.rs) on the stack. For ellipsoids clear the denominators by multiplying by the product of the three semiaxes. For a frustum with axis u and point offset d, test both end planes, then compare |u|² |u × d|² with the square of the radius interpolant multiplied by |u|⁴. Both sides are sums of squared cubic forms. This retains closed rims and excludes points just outside even when an intermediate quotient rounds onto the boundary.

Each prism stores two projection bounds derived from the residual of its computed inverse times the edge matrix. The bound for repeated images includes the rounding of a translation near the origin of the solid. When an estimated coordinate approaches 0 or 1, the exact test compares all three signed determinant numerators to zero and the signed volume using the original points, edges and shifts. The bounds only select which points need replay.

For periodic image candidates, compute the displacement to a box center as (lower corner − query) + half width. This keeps the common translation out of the midpoint rounding error. Use the sign of the addition residual when rounding derived primitive boxes outwards. Scalar queries, vector packets and placement multiplicities all use these conservative boxes. A candidate still has to satisfy the original closed predicates.

Repeated solids carry the original coordinates and integer lattice shifts through Boolean operations. Error bounds include rounding of the translation. A point close to a face is classified with those original terms, even when adding a cell length rounds it exactly onto the face. The [closest-image search](../src/spatial/periodic.rs) also checks ambiguous half-period choices and ties in skew cells before rounding the displacement. Near a distance threshold, `within` includes exact equality and `avoid` rejects only strictly closer contacts. An exact overlap always precludes placement.

Insertion computes a lower bound on the shortest lattice translation once per event. Any nonzero translation has a nonzero integer projection onto at least one reciprocal vector, so its length is at least the shortest cell height. The implementation reduces this bound to allow for the residual of the numerical inverse and for roundoff. Below half the bound, the triangle inequality guarantees that the unshifted displacement is shortest. Portable rows, AVX-512 packets and their tails share the bound across all retries. At or beyond it, the full closest-image test determines the contact. Using half the shortest **basis vector** would be unsafe in a tilted box, as the [skew contact test](../tests/native_spatial.rs) demonstrates.

For a translated displacement, the two positions and three integer lattice products share a fixed-point scale when each aligned term fits in 124 magnitude bits. Five such terms fit in a signed 128-bit sum. An exact power of two rescales the rounded sum. A wider range of exponents or a subnormal scale uses the full [34-word accumulator](../src/exact.rs). This avoids computing a squared norm for callers that only need the displacement, including the two passes for group moments.

For a compact group's [mass moments](../src/spatial/group.rs), use the lowest ID as the unwrapped anchor. Reduce translated differences in Cartesian space before projecting onto reciprocal axes. The first translated point prepares an exact lattice grid shared across the two moment passes if all coefficients fit. Direct clusters skip this work. This preserves a half-period tie that could be lost by subtracting large fractional coordinates. Recheck near-limit spans using signed determinant numerators with the lattice image already subtracted. This also covers a worst-case span between two members distinct from the anchor. The [ambiguity rule](PROTOCOL.md#regions-groups-and-selections) is unchanged.

[Distance selections](../src/spatial/search.rs) check the fractional extent and a halo for the requested radius once. If no other lattice image can enter that radius, the AVX-512 query skips all reciprocal projections. In this direct search, each eight-row packet excludes the target row and keeps masks for definite and possible hits. A later target can establish membership without resolving an earlier borderline distance. Only undecided rows need the exact cutoff comparison.

A measurement is owned by its lexical binding or a scheduled consumer. Prepared live reads hold the most recent published snapshot and the producer retains weak subscriptions. Scope exit can reclaim the accumulator and its worker histograms without losing a captured value. Before creating or updating any measurement the engine checks the integration failure flag. An in-place integration error leaves diagnostic arrays available and prevents further physical samples. A failed trial in the spare state leaves the current trajectory valid.

[Single-origin displacements](../src/analysis/cohort.rs) align origin rows on edits and use a mask for unequal populations. The [reduction kernels](../src/reductions.rs) combine this mask with current membership. They also implement shear, selected kinetic energy and peak force. See [normalization and origin rules](PROTOCOL.md#definitions-and-changes-in-membership) for the corresponding estimators.

## Changing the atom set

[Particle edits](../src/simulation/edit.rs) run synchronously between segments. Each array's length is the active size and its capacity may be larger. An insertion appends one row. Deletion preserves survivor order. IDs travel with rows, independently of worker partitions, packed slots and periodic images. New positive IDs start above the largest initial ID (at least one), wrapping at the signed 64-bit limit. A cursor visits each positive integer at most once and skips the sorted original IDs even after deletion. Only acceptance consumes a proposed ID.

The first edit allocates spare state, list and worker buffers. Subsequent edits alternate reusable buffers with independent capacities. Both use the same specialized program, worker team, binning workspace and prepared potential. The first appearance of a new NEP species packs its network and the extra row and column of ordered pairs. Existing parameter arrays move by handle. Packed parameters remain available if a species disappears. A rejected trial restores the old mapping and table dimensions, list, partition and worker scratch. The live force and displacement reference remain intact.

The candidate gets new half kicks, kinetic energy, 3N degrees of freedom, a new list, fresh cost estimates and one force evaluation. An acceptance predicate requests energy and virial even off schedule. The regular sample still follows the absolute sampling interval. Statistics count committed evaluations and builds, excluding speculative work that was discarded. NHC preserves all four coordinates and scaled friction rates. Its first inertia scales with 3N and the integration resolution is chosen again with the new kinetic energy. SVR changes its chi-square dimension and draws at the next absolute step. No physical time passes during the edit.

## Parallel execution

Each simulation owns one [team](../src/team.rs) including the caller. Setup runs one empty task on every worker before returning. This waits for runtime initialization, including any allocations by helpers that have no atoms assigned on the first step. The requested size bounds participation. The library leaves affinity to the application. Search uses the larger of a stencil population estimate and four times the previous list size to select participation. Contiguous row ranges are weighted by prior row lengths plus a fixed visit cost, with a higher fixed cost on half lists because both orientations must be examined.

In a serial search the builder lends its edge and offset buffers directly to the search task. With several tasks, concatenate their row offsets in order. When there are at least 4,096 entries (16 KiB) and at most 32 search tasks, each worker copies its own edges into a disjoint slice of the final list. This preserves order while reducing traffic between cores. Other sizes use a serial copy to limit dispatch overhead and avoid a large temporary array of slice references.

[Force assignment](../src/force.rs) starts with buffered row lengths and a per-center charge. Later NEP assignments use previous per-row costs, including descriptor and network dimensions, radial and angular packets, and species groups on AVX-512. Portable records active packets during force evaluation. AVX-512 estimates them when grouping the list. A binary search on the cumulative cost finds each split. It rounds to the closer boundary while reserving a row per remaining worker. A lone worker needs no lookups. NEP uses at most one worker per center and per directed list entry, with a minimum of one. Each site requiring a new descriptor calculation owns at least one entry. When the number of participants changes we restart with row lengths. For pair forces we estimate cost as A/p + Bp for p workers. A accounts for the rows and interactions, charging more for Morse. B estimates dispatch and, for half lists, private force reduction. With at most one buffered LJ entry per four atoms, or one Morse entry per eight, both backends use the caller alone for forces. This avoids dispatch, transferring force cache lines back to the integrator and any private-array reduction. The threshold counts half-list entries on Portable and directed entries on AVX-512. These choices depend only on structural work. Wall times, requested samples and run boundaries never affect assignments. `statistics()` reports the last active force count.

Kernels that scatter derivatives to neighbors accumulate in private arrays, with storage O(workers × atoms). The first worker swaps its array with the integrator. Half-list scatter accesses only that worker's first row or later atoms, so initialization and reduction skip untouched prefixes. The reduction reads up to eight arrays together, adding in worker order. At 2,048 or more potential input vectors beyond worker zero (48 KiB), the team handles disjoint output slices. NEP scratch depends on each worker's largest site and the fitted dimensions.

AVX-512 pairs compute full rows. Each task borrows a disjoint mutable slice of the final forces. Split the output along the current row boundaries before dispatch and bind each chunk to its worker's scratch space. A small stack array holds up to 32 temporary borrows. Larger teams use a separate stack frame sized for the worker limit. No private force arrays, copies or additions are needed for these rows. The caller integrates all atoms. After a threaded force phase, AVX-512 drift asks for cache lines four eight-atom position blocks ahead, using addresses inside the array.

**Safety boundary.** A synchronous dispatch lends disjoint slice elements to a stack-resident closure. The mailbox publishes the task pointer before a release store. Workers acquire it, use their unique index, then release completion. The caller acquires completion from every participant before dropping any borrowed data or propagating a panic. A bounded spin gives way to parking during inactivity. No worker executes a callback or borrows state across dispatches. Dropping the simulation wakes and joins the team.

## Geometry and pair interactions

The [list builder](../src/neighbors.rs) first checks whether the entire unwrapped cloud is isolated from its replicas. Let H have the lattice vectors as rows, L be the three Cartesian spans and R the largest cutoff plus skin. The sufficient condition on each column a is

    |Haa| > La + R + Σ(b ≠ a) |Hba|.

Round the right hand side upwards, including the spans and R. For any nonzero integer image m, choose a where |mₐ| is maximal. The lattice translation on this axis has magnitude at least |mₐ| (|Haa| − Σ(b ≠ a) |Hba|). The separation along this axis alone then exceeds R. The check is conservative even for tilted cells and unwrapped clusters straddling a face.

When the bound holds, bin the original points relative to their Cartesian minima. This keeps small molecular separations accurate and avoids searching empty space. Cap scaled coordinates at 65,536, apart from rounding, and start with bin scale at most (1 − 65,536 × 32 × machine epsilon) / R. Each endpoint needs just one subtraction and multiplication. Their combined rounding error in bin units is below the reserved margin, including rounding of the scale. The radius and reciprocal must both be normal. Reduce the scale further as needed to limit total bins. All three boundary tests below still use the same physical distances. An isolated list remains valid until the ordinary displacement test requests a rebuild.

Otherwise, the builder wraps each center at build time only. It keeps the identity mapping for real owners, discards old ghost IDs and fills the primary image and position arrays together. Centers already inside the home cell need no lattice product. For lattice dual vectors bᵢ with bᵢ·aⱼ = δᵢⱼ, a displacement of length ≤ R has fractional component of magnitude ≤ R |bᵢ|. The largest buffered cutoff sets these slab bounds. Roundoff padding accounts for the extent of unwrapped coordinates and the residual of the numerical lattice inverse. The builder packs all candidate periodic replicas inside the slabs, bins in fractional coordinates, then tests Cartesian distances against the applicable pair radius plus skin, inclusively. Bins can grow larger in sparse boxes. This works even for cells shorter than a cutoff, arbitrary tilt and negative determinant. There is no minimum-image assumption. Only the center's own zero image is excluded from a full environment.

A periodic list can contain both a cluster translated as a whole and a separate group needing genuine image shifts. [Group packed coordinate slots](../src/neighbors/components.rs) using the buffered edges as undirected links. If every slot in a connected group has the same image, reset them all to the original owner coordinates together. Relative images and future drift remain unchanged. Two replicas of the same owner can be in different groups. Reuse the counting-sort permutation for the group labels after compaction.

A path to an edge with unequal shifts fixes every slot along it. A slot already at zero shift can also stay fixed. For speed, first propagate those constraints using the first and last edges of every nonempty row. Check every neighbor of each undecided center next. If all centers with edges are fixed, return immediately. Otherwise propagate the fixed centers' constraints to all their neighbors and union the unresolved groups. This shortcut can prove that a translation must stay. Removing one always requires checking the whole group.

The public [`Cell::wrap`](../src/geometry.rs) helper chooses a **half-open** cell before rounding the result back to Cartesian coordinates. Diagonal cells use a signed Euclidean remainder. For other cells bound the possible integer part of each fractional coordinate using the computed reciprocal and its residual. Across a possible face n, the sign of det(p − n a, b, c) relative to det(a, b, c) decides the side exactly. Cycle the cell vectors for the other two coordinates. Combine all translations with the original point before rounding. The simulation keeps its unwrapped input and integer images. Its search tolerates a different choice of home image near a face and has no need to evaluate determinants per atom.

For long-lived lists the builder discards unused replicas or lets workers remap their own subsets into dense local arrays. A positive skin and a mean lifetime of at least 24 evaluations favor this extra work, starting optimistically at the initial build. Private remapping is available to threaded pair and AVX-512 NEP kernels unless a collision is possible. It normally requires replicas. Dense AVX-512 pair lists with more directed edges than atoms can also distribute the refresh of real positions across workers. The builder adds the integer wrap and replica indices before converting each translation to Cartesian coordinates. Every retained image then follows its unwrapped owner with one fixed translation until the next rebuild. On local lists, workers pack their own centers first and the remaining neighbors in order of first use. These workers never read stale global coordinates. Pair copies preserve edge order so the original row always identifies the exact image.

When a long-lived list has at most one entry per atom and at most one in eight centers has a nonempty row, AVX-512 pairs favor shared coordinates. Counting centers allows for dense pockets of atoms in a large vacuum. This heuristic applies to the simple translation path. Lists with distant owners retain the ordinary packing choice.

During compaction of a shared list with at most one entry per atom, mark both endpoints of every buffered edge and slot zero for SIMD padding. On the simple translation path, keep the sorted IDs if they cover at most half as many positions as there are atoms. Only those coordinates need refreshing until the next rebuild. A prefix table maps each worker's range to the corresponding real IDs. The appended ghosts are excluded from that range. For sparse AVX-512 pairs each worker clears its output slice, then writes the selected rows.

At most once per assignment, pair kernels choose between traversing individual rows and filling packets across rows. The latter uses one extra real center ID per buffered edge. Use it with at most one edge per atom overall and a mean of at most four edges per **nonempty** Portable half row or two per AVX-512 directed row. This avoids many scalar tails and partially filled vectors. Longer rows, including dense pockets in vacuum, retain per-center partial sums.

Portable updates both endpoints of each four-lane packet. AVX-512 gathers eight centers and their neighbors, then adds the contributions in order to the worker's own output rows. Repeated centers in a packet are allowed. The center IDs stay global when private images change the neighbor IDs. Each backend uses the same law, cutoff and exact fallback for both traversals. Compiling separate loops preserves inlining in the dense kernel.

On periodic lists where any owner needs more than an adjacent cell translation, rounding the translation separately can damage force accuracy even far from a cutoff. For those lists, round each center's position plus its integer lattice products once before generating replicas. A diagonal lattice needs just one fused multiply-add per axis. For a tilted cell first try a single binary grid for the whole build. Use a normal power-of-two unit 60 binary orders below the largest cell exponent. All nine lattice coefficients must round-trip exactly. Each then needs at most 61 magnitude bits, so multiplying by any signed 64-bit image gives a magnitude below 2¹²⁴. Shift the input coordinate's significand into that grid only if it fits with the same bound. All four terms then fit together in a signed 128-bit integer, even without cancellation. If a shift or lattice entry fails this test, align the four terms separately per coordinate or use the full arithmetic described below. Each ghost adds only its small extra lattice shift. A replica whose net image is zero uses the original coordinate directly to avoid a rounded round trip. Store the resulting coordinates in the space normally used for translations. Both private and global refresh then add only the owner's unwrapped motion since the build. Positions in the public system remain unwrapped. Very large coordinates still limit the resolution of the drift itself.

[AVX-512 binning](../src/neighbors/wrapping.rs) transforms eight primary positions at once, with the same product and addition order as scalar binning. For a common binary grid, eight lanes can also restore distant owners. Accumulate the lattice products and signed significands modulo 2⁶⁴. Bounds on the exponents and image indices limit the error in the provisional point to less than 2⁵⁸ grid units. Require its magnitude below 2⁶² units, so the signed modular result is exact and one conversion rounds it to binary64. If any bound fails, use the scalar translation paths for the block.

### Three distinct boundary decisions

* Include an image when |d| ≤ rᶜ + skin, retaining the low bits of the sum.
* Apply a truncated pair law only when |d| < rᶜ at the current positions.
* Rebuild before evaluation when 2 |p − p₀| > skin for any unwrapped position p and build position p₀. The fast drift pass tracks the largest rounded squared norm. A near tie revisits all potentially tied atoms, including the scalar tail.

The [builder](../src/neighbors.rs) bounds displacement error from translations, subtraction and the norm using the cell, image bounds and forward rounding error. It converts an absolute error e into a squared-distance guard (2R + e)e plus terms for the rounded radius and gradual underflow. The drift guard separately covers the subtraction, square and positive additions. Neither guard changes a cutoff. Outside the uncertain interval ordinary double comparisons suffice.

After a large translation the spacing of the original positions can be much larger than the error in the local coordinates. For the physical pair comparison, also protect both orientations within one representable change of either input per coordinate. If Δ is a bound on this spacing, two such changes can move a displacement by at most 2√3 Δ, so include 4Δ in e for that comparison. This keeps forces opposite at the adjacent inputs without expanding the list or contact set.

Inside the interval, [exact predicates](../src/exact.rs) represent each input double as an integer times 2⁻¹⁰⁷⁴. Combine the two original unwrapped positions with the **integer** relative image and original lattice. Stack arrays of 34 words per component and 68 per sum of squares cover finite inputs with the supported image bounds. Compare integer squares, then round the displacement once to nearest, ties to even, for the force law. This resolves exact equality, including after cancellation in separately wrapped coordinates. The pair kernels defer ambiguous lanes, repeating the same rounded norm in their recovery pass.

Before each force call check the small subset of list edges close enough to collapse during reuse. Each endpoint can travel at most half the skin, so this set needs one skin plus protection against coordinate roundoff. Reject only an exact coincidence. If packing hides a nonzero separation, use preallocated correction storage for NEP and the exact recovery pass for pairs. Scale exceptional direction vectors before squaring. For NEP the reciprocal and angular weight split a factor of 2⁶⁴ to handle subnormal separations. Singular energies or forces that exceed the floating-point range remain errors.

For directed pair rows in the exact recovery pass, form the virial product before dividing it between rows. Halving a subnormal displacement first can lose the entire product even if it is in the normal range. Rescale the displacement first only when the unscaled product overflows. If halving a contribution loses a bit at the bottom of the binary64 range, assign the remainder to one orientation using the atom IDs and the sign of the displacement for self images. This same path handles models whose half well depth falls below the normal range. It protects isolated terms during splitting. Sums over many contributions still have ordinary floating-point rounding error.

All current models give zero force when the buffered list is empty. Test this before the first velocity kick and again before the second, since a rebuild can change the answer. In that case skip the corresponding force loads and velocity additions. Keep the drift, displacement test, thermostat scales and any required kinetic sum. There is still one force evaluation per step. No image positions need refreshing, the caller alone clears pair forces and isolated NEP sites can contribute energy.

The unshifted pair laws are U = 4ε[(σ/r)¹² − (σ/r)⁶] and U = D[z² − 2z] with z = exp[α(r₀−r)]. Both U and its force are zero for r ≥ rᶜ. Portable pair kernels keep one orientation per pair, choosing the lexicographically positive translation for self images. They evaluate four neighbors together and add equal and opposite force contributions in row order, with four partial sums for the center. AVX-512 uses full rows, writes only the central force, and halves the energy and virial. Force traversal uses aligned 32-byte coordinate records. The AVX-512 kernels read a complete xyz triple with one 256-bit load, discard the padded fourth scalar and transpose eight neighbors into registers. The dense pair loop unrolls groups of three packets with one masked tail per row. Search packs separate x, y and z arrays in bin order. Portable search filters sixteen candidates at a time. Uniform-radius AVX-512 search compresses eight-lane masks.

For a site energy Uᵢ, displacement d = rⱼ + translation − rᵢ, and g = ∂Uᵢ/∂d, the force contributions are +g on i and −g on j. The configurational virial contribution is −d ⊗ g. Periodic self images contribute to the virial even when their net force is zero.

## NEP4 models

The [reader](../src/nep/model.rs) follows the text conventions of [GPUMD v5.9.1](https://raw.githubusercontent.com/brucefan1983/GPUMD/v5.9.1/src/force/nep.cu). Supported fits are energy models with one hidden layer, optional universal ZBL and a shared output bias.

| Field | Accepted values |
| --- | --- |
| First line | `nep4` or `nep4_zbl`, count and 1–118 distinct element symbols |
| `zbl` | Required for `nep4_zbl`, two fixed radii with 0 ≤ inner < outer |
| `cutoff` | One radial/angular pair or a pair per element in model order, followed by two integer neighbor hints |
| `n_max`, `basis_size` | Two maximum orders each, 0–31 (1–32 channels or basis functions) |
| `l_max` | Degree 0–8 and two to six switches in order 222, 1111, 112, 123, 233, 134 |
| `ANN` | Hidden width 1–1024 followed by 0 |

An omitted trailing switch is off. Accept 0/1 switches and the conventional 2 for enabled 222. A switch requires its highest participating degree. The input dimension is radial channels + angular channels × (degree + enabled switches), at most 480. The reader checks the exact coefficient count and finite numbers. Unsupported versions, flexible ZBL, extra network layers and trailing data fail explicitly. Neighbor counts never cap list lengths.

The ordered pair coefficients follow model indices even when elements are absent. Pair cutoffs are arithmetic means of the corresponding element radii. Each list radius includes radial, angular and ZBL support. The pair basis uses t = r/rᶜ and

```text
f_k(t) = (1 + T_k(2(t−1)²−1)) (1 + cos(πt)) / 4       for 0 ≤ t < 1
```

At setup, [parameter packing](../src/nep/parameters.rs) moves the additive constants into the order-zero coefficient using an exact sum. Both backends differentiate the cutoff times Tₖ directly. For ordinary rows, sum radial basis values by species, apply the coefficient matrix once per species and propagate the derivative through its transpose. AVX-512 initializes each sum with the first retained packet. This packet can have angular or ZBL interactions but no radial neighbors, so it must also write zero to every inactive radial lane. Subsequent packets accumulate in order. AVX-512 packs both radial orientations so each input broadcasts once for one to four output registers. The packed width follows the dimensions of the fit. Sum the remaining basis orders individually at a partial tile and skip both projections for groups with no active packets.

Angular channels weight normalized real spherical harmonics. [build.rs](../build.rs) generates scalar and vector harmonic values from Legendre recurrences. The rotational invariants are band powers, sparse cubic Wigner 3j couplings in the real basis and the quartic 1111 term (7/15 times the squared degree-one power). The same polynomial terms generate their reverse derivatives. Descriptor scales are folded into the active elements' first-layer weights. Setup rejects overflow and nonzero products that round to zero. The network uses tanh and subtracts the fitted biases.

The [Portable hidden layer](../src/nep/portable.rs) interleaves ten neurons for each forward accumulation and stores a second copy for the gradient, in strips of eight descriptors. This preserves the order of every scalar contraction. Per active species with D descriptors and N neurons, weight storage in doubles is N′ × (D + D′), rounding N up to a multiple of ten and D up to a multiple of eight. Setup supplies zero weights for the padding. Each worker uses one padded gradient vector.

Both backends reduce exp(−2|x|) by an integer multiple of ln 2. They combine an order (6,6) Padé ratio with the division in tanh. The [portable function](../src/math.rs) uses the odd part directly for the numerator at unit scale. The [vector function](../src/avx512.rs) uses 1 ± scale as factors, so the even part drops out of the numerator at unit scale. Both preserve tiny activations, including those multiplied by large readout coefficients. Morse uses a separate exponential. [Validation](VALIDATION.md#elementary-functions) covers the range boundaries and approximation errors.

Portable code finishes one site at a time with up to four neighbors per packet. AVX-512 initially groups eight neighbors of one species. It contracts moments and invariants across up to eight channels, with shorter tiles for the remaining channels. Both backends update the basis value and its derivative together. Computing the independent term first in 2x dFₙ + (2x′ Fₙ − dFₙ₋₁) leaves a single multiply-add on the derivative recurrence.

For [Portable rows with at most two buffered edges](../src/nep/portable/two_bonds.rs), project both basis expansions directly and differentiate each angular descriptor with respect to the two distances and their bond cosine c. For projections x and y the power in band ℓ is proportional to x² + y² + 2xy Pℓ(c). Contracting a cubic term with two factors along the same axis also leaves a Legendre polynomial. The fourth-order term squares the first power. Evaluate these expressions relative to c = ±1, using half the squared length of the shorter of the sum and difference of unit vectors. This avoids losing small angular terms for nearly straight bonds. The scaled correction for very close contacts uses the general path.

For up to ten angular channels the AVX-512 loop multiplies each polynomial and derivative into the learned projections as soon as the recurrence produces them. At ten channels these sums need twenty of the 32 vector registers. This path dispenses with the temporary basis buffer. Wider projections use eight-channel tiles and a final partial tile, reusing the expanded basis for every tile. Both paths accumulate each weighted sum in order.

The [AVX-512 search](../src/neighbors/packets.rs) keeps its hardware capability for all cutoff shapes. The maximum outer radius plus skin defines the stencil. Test each lane against its own prepared pair radius plus skin, including ZBL in the outer radius. A uniform pair table uses broadcasts. When outer or angular radii differ, the prepared rows are padded to a multiple of eight entries. Select by packed species with one-register permutations for up to eight species, two-register permutations up to sixteen and indexed gathers above that. Padded lanes have valid indices even for the final partial load. Borderline inclusion uses the original displacement and the lane's own limit.

At list construction AVX-512 groups each species by angular sphere, angular skin, remaining interaction sphere and remaining buffer, in that order. Uniform and nonuniform AVX-512 searches record these classes in two spare edge bits. For up to eight species, the remaining three spare bits carry the packed species. Larger tables recover the species from the owner while distributing the accepted edges to stable buckets. The layout belongs to an assignment on the existing worker team. The classes affect grouping only. Every step computes current distances for all packets. A backwards scan then excludes trailing packets outside all three physical radii from descriptor and force work. The reverse pass uses the corresponding prefix of the owner list, including repeated owners.

Species with few neighbors can leave many angular lanes empty. During layout, count centers whose active lanes would fit in fewer packets at the current positions. If saving one packet at each of these centers would recover more than one eighth of a worker's angular packets, enable a merge check for that assignment. On each step, **after** applying the species-dependent cutoffs and weights, combine at most one pair of consecutive active angular packets per center. Reverse the second packet's lanes and require the current masks to be disjoint. The combined packet shares the angular moments and their derivatives. Keep the angular result in scratch until the next active packet, restore its lane order, then add each contribution to its own radial and ZBL terms. Owner indices and virial displacements stay in their original order.

At setup, evaluate the network at **zero descriptors** for each active species. The hidden biases and output offset can produce a nonzero energy. At each rebuild workers sum these constants for centers with **empty buffered rows**. Such centers have zero force and virial from their site term and stay isolated through the life of the list. Retain all other centers, including sites whose current neighbors lie outside the physical cutoff. Sum each worker's cached contribution only when computing energy. Portable visits the retained centers in input order.

AVX-512 groups retained centers by species within each assignment. If the estimated working data for eight sites fit in 768 KiB, a [network tile](../src/nep/network.rs) broadcasts each weight across eight centers. The estimate includes geometric data, basis derivatives, angular projections, harmonics and moment adjoints. The estimate guides cache reuse. Actual allocations also depend on padding and capacity retained from earlier assignments. Smaller batches and larger environments use one to three sites with up to 24 independent forward sums. The same packed 8 × 8 weight tiles serve both paths and their reverse derivatives. Each tile is a 64-byte-aligned array of scalar rows so that broadcasting one coefficient also compiles to a direct load on Rust 1.89.

Use the [short-row path](../src/nep/wide/across.rs) for rows of at most eight neighbors when full site batches fit and the assignment averages at most eight neighbors per species group. Leave a row on the ordinary path if its own average exceeds six. Match centers with identical sequences of neighbor species within each network. For groups of five to eight matching sites, one vector lane follows one center through all displacements, projections, harmonics, network operations and their derivatives. Each column has a common set of coefficients. Skip a column only when every occupied lane lies outside all physical ranges at this step. Scatter in lane order to support repeated owners. Keep rows with possible contacts and all other groups on the ordinary path. Update the assignment cost by the ratio of column work to ordinary packet work, capped at one, keeping the fixed site cost.

When an eight-site batch leaves one to three angular channels in its last tile, use each vector lane for a different **site** in that tile. Sum over neighbors for eight spherical components together, then transpose the moments. Three channels need 24 accumulators and leave registers for operands. The per-site component buffer is free until the reverse sweep. Retain the transposed moments in the unused last tiles and take the corresponding descriptor derivatives directly from the network’s gradient columns. After differentiating the invariants, transpose back into the ordinary layout. This shares the existing invariant code and requires no additional arrays on the heap.

The buffered angular cutoff bounds harmonic storage. For unit direction u, the reverse pass contracts the generators of rotation in each harmonic band to obtain L = Σₖ (∂U/∂Yₖ) (u × ∇Yₖ). Then (L × u)/r is the gradient projected by (I − uuᵀ)/r. The generators couple adjacent orders in x and y and the two real components of each order in z. This avoids coordinate singularities at the poles and storing three derivatives per component. Each directed site contributes half the switched universal ZBL pair energy. The inner region uses the full screened repulsion and the transition uses a cosine switch, including its derivative. See the [NEP4 paper](https://doi.org/10.1063/5.0106617) and [many-body virial derivation](https://doi.org/10.1103/PhysRevB.92.094301).

## Output identity

The [path checks](../src/protocol/files.rs) compare canonical names and filesystem identities before execution. Open a file without truncation and verify that handle again before shortening it. Unix uses device and inode. Windows uses the volume serial number and 128-bit file ID from [FILE_ID_INFO](https://learn.microsoft.com/en-us/windows/win32/api/winbase/ns-winbase-file_id_info) via [GetFileInformationByHandleEx](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-getfileinformationbyhandleex). The corresponding [Rust metadata methods](https://doc.rust-lang.org/std/os/windows/fs/trait.MetadataExt.html#method.file_index) are unstable on Rust 1.89. Platforms without either mechanism require new output files.

## Sampling radial distributions

The [RDF histogram](../src/analysis/rdf.rs) can read the force list when the smallest prepared species-pair radius covers the requested analysis cutoff. The skin protects displacement between builds and contributes nothing to this guarantee. A half list already contains one orientation. For a full list the histogram keeps the orientation in increasing owner order. Both skip every self image, remove packed species tags from indices and require both owners to pass any selection. At the build positions, analysis can borrow the global coordinates even when workers maintain local copies. Only a request for RDF checks for bitwise equality with the build reference. If a local list has moved, analysis refreshes its own coordinates from current positions and saved translations.

For a larger radius the independent linked-cell search keeps one orientation of each pair on both CPUs. A pair with translation **n** and the reverse pair with translation **−n** describe the same separation. Relative to the wrapped primary points, the search generates only translations whose first nonzero component is positive. It skips whole planes or lines of replicas where possible. Within the primary cell it keeps pairs in increasing point order. The replicas follow all primary points in storage, so one greater-than comparison on point indices covers both cases. In a retained replica the other atom can have a smaller owner index. The histogram still excludes equal owners and checks both endpoints of a selection. The MD pair kernels keep their existing order and scatter rules.

The [AVX-512 stencil](../src/neighbors/packets.rs) can skip entire packets of reverse pairs before loading coordinates. The [vector histogram](../src/analysis/rdf/wide.rs) computes distances and shell indices in packets, replaying uncertain lanes and compressing definite hits into a 512-byte buffer per active worker. Draining the buffer one increment at a time handles repeated bin indices without scatter conflicts. Where the volume of a three-bin stencil reaches the cell volume or an axis spans multiple cells, the histogram streams candidate images from reciprocal-space bounds. It evaluates each candidate in Cartesian coordinates. This limits temporary storage for very dense image sets.

The persistent team partitions list rows using the edge prefix plus a per-center setup cost. Full-list partitions pair ranges of comparable cost from opposite ends to distribute the work surviving the owner test. The team size accounts for the higher fraction of contributing edges in a half list. Freshly packed replica lists use a coarser split to limit transfers of coordinate and owner data between cores. Image slabs use the triangular pair count. Each participating worker fills private integer counters before reduction. Analysis leaves the MD buffers, list history, work counters and sampling schedule intact.

A rounded distance near an edge cannot decide membership reliably. The distance error bound selects a slow path comparing B² |d|² to (k R)² with the [exact integer accumulator](../src/exact.rs), where B is the bin count, R is the cutoff and k is the edge index. This retains the actual half-open shells, including the strict outer cutoff. [Tests](../tests/rdf.rs) include one-ULP perturbations and independent periodic image enumeration.

## Ensembles

[thermostat.rs](../src/thermostat.rs) uses g = 3N and kT in eV. NVE adds no control. The four-link [Nosé–Hoover chain](https://doi.org/10.1063/1.463940) has inertias (g,1,1,1) kT τ². Its coordinates and friction velocities start at zero. The additional reported energy sums Qᵢ ζᵢ²/2 + (g,1,1,1)ᵢ kT ηᵢ.

Use dimensionless time t/τ, zᵢ = τζᵢ and κ = 2K/(g kT). In the thermostat flow, dηᵢ/d(t/τ) = zᵢ and d log |v| / d(t/τ) = −z₁. The four friction rates evolve as

```text
z₁′ = κ − 1 − z₁ z₂         z₂′ = g z₁² − 1 − z₂ z₃
z₃′ = z₂² − 1 − z₃ z₄       z₄′ = z₃² − 1
```

Flow A fixes the odd rates and advances the even rates, η₁, η₃, and the velocity scale. Flow B fixes the even rates and kinetic energy and advances the odd rates, η₂ and η₄. Within each flow every rate equation reduces to u′ = p − qu with constant p and q. Its exact update over δ is u + δ(p − qu) φ(−qδ), where φ(x) = expm1(x)/x and φ(0) = 1. A Taylor polynomial handles small arguments. This also exposes independent operations within each flow. Update κ by the square of each scale and apply the product to the atoms once per half-step.

Each subcycle alternates six A and five B intervals, starting and ending with A. Their respective weights are (a,b,c,c,b,a) and (d,e,f,e,d), each summing to one. Write Xᵢ for the cumulative B weight before Aᵢ and Yⱼ for the cumulative A weight before Bⱼ. Symmetry and Σ Aᵢ Xᵢ² = Σ Bⱼ Yⱼ² = 1/3 give fourth order. We chose the free coefficients by constrained least squares on the 32 degree-five coefficients of the product of exponentials, each targeting 1/120. A test expands the noncommuting series independently, checking every coefficient to degree four and bounding the fifth-degree residual norm. Combine adjacent A intervals between cycles. The outer Verlet splitting remains second order.

For h = dt/τ and s² = max(g, 2K₀/kT) the number of cycles **per half-step** is

```text
ceil(max(1, sqrt(h (25 + s²/128)), s h / 3, 10 h))
```

A strong temperature change can transfer O(g) thermal units to one link with scaled friction of order √g. The linear terms limit the substep size. The square-root term gives approximately second-order convergence or better as the step is refined, with possible plateaus when the integer count changes. Its constant term also resolves the auxiliary rates in small systems. This empirical rule was tested over a grid of force-free transients. At dt = 1 fs, 3,000 atoms and a 75 → 300 K quench it uses four cycles for τ = 10 fs and one for 100 fs. Keep the count fixed while membership, target and coupling time remain unchanged. Recompute it on a change using the current kinetic energy K₀. Counts above 65,535 fail validation. Extreme later energy transfers or fast interatomic motion can still require smaller timesteps. Subcycling adds no interatomic force evaluations.

[SVR](https://doi.org/10.1063/1.2408420) acts after each full Verlet step. With c = exp(−dt/τ), b² = (1−c) kT/2, R a standard normal, S an independent χ² draw with g−1 degrees of freedom, set p = √(cK) + bR. Multiply all velocities by sign(p) √((p² + b²S)/K). A SplitMix64 stream keyed by seed and absolute step supplies Box–Muller normals and a Marsaglia–Tsang gamma draw. Variable rejection counts never shift a later step's stream.

A drive samples the starting state once per step and holds the prescription fixed for the full split integrator. In NHC the coordinates and scaled friction rates continue while kT, the implied inertias, κ and the bath energy use the new temperature. SVR keeps √c and 1−c fixed and updates b. The left-endpoint hold approximates a continuous drive to first order in the step size. The [tests](../tests/temperature.rs) use a separate RK4 integration with the same held targets and the [SVR test](../src/simulation/temperature.rs) checks the conditional kinetic transition and signed velocities.

## Backend boundaries and limits

Both CPU backends use binary64 for floating-point state and force arithmetic. Boundary predicates also use exact integers. Portable code needs no architecture-specific features. On x86-64 the AVX-512 capability checks F, DQ and VL, AVX2, FMA, POPCNT and OS vector-state support using Rust runtime detection. Only functions with local target features execute the specialized instructions. The gather helper relies on the list builder, worker remapping and NEP permutation preserving valid indices into a nonempty array. Other vector accesses use checked slice bounds, exact lane masks and padded bin arrays. The AVX-512 integration passes process eight xyz triples at a time, with the scalar Verlet kernel covering partial groups. Squared displacement is summed per atom in xyz order in both backends. The vector exponential uses split ln 2 reduction. Cutoff and exponential coefficients are computed at compile time by interpolation at Chebyshev roots. See [validation](VALIDATION.md) for measured errors.

CPU setup accepts 1–1024 workers subject to available OS resources. The absolute determinant must exceed 10⁻¹² times the product of lattice-vector lengths. The conservative image bound is 2²⁷ packed candidates, and the maximum buffered fractional radius is 10⁵ along any axis. Coordinates beyond 4.5 × 10¹⁵ cell lengths are rejected. Floating-point resolution degrades much earlier for enormous translations, tiny cell heights and extreme parameter scales. Size memory for the actual environment, especially highly replicated cells. Constraints, changing cells, tail corrections and checkpoint files are outside the current model.

To add a pair interaction, implement its scalar law, exceptional radial derivative, zero-strength test and vector values. A many-body model supplies its range, preparation and force kernels. A thermostat supplies control hooks and its kinetic requirements. New integrator or device programs can implement the segment interface and own different resident storage. The existing programs share physical parameters and scheduling semantics while specializing layout and traversal.

## CUDA execution

The [device builder](../src/cuda/program.rs) prepares a `Resident` for
the lifetime of one trajectory. Each selected GPU has a stream, a loaded
module, a contiguous range of central atoms and local force workspace.
The first visible ordinal in the selection owns the global atom arrays,
Verlet reference, bath, event streams, clock, counters, observations,
selections and measurement histories. The [view tables](../src/cuda/storage.rs)
contain device addresses and scalar dimensions. The driver checks
available memory on each allocation. New storage invalidates affected
graphs before their addresses can be used again.

The NEP geometry pass and mixed projection, network and reverse
passes receive the array addresses and model dimensions as fixed-layout
kernel arguments. This removes dependent loads from the device tables.
The host builds the arguments from the same allocations when recording
the graph. An isolated group uses a zero population marker so each
kernel reads the live extent published by compaction on the GPU.

The input transfer supplies source rows and model parameters.
[Initialization](../src/cuda/dynamics.rs) expands the lattice and
atom rows, assigns replica IDs, preserves supplied velocities or draws
from the shared ID-keyed Maxwell stream, and prepares kick factors.
Device kernels normalize the model, build the list, evaluate forces
and configure the thermostat. A check uses the same numerical setup.

### Dependencies within a step

1. The primary stream resolves a ramp or prepared expression from the
   completed state. It applies the first NHC half-step when needed.
   For a constant target the [chain update](../src/cuda/chain.rs)
   assigns links 1 and 2 to lane zero and links 3 and 4 to lane one.
   They exchange the adjacent rates at each stage. A driven target
   uses one lane for retargeting and the first half-step. Both paths
   use two lanes for the second half-step and keep FP64 chain state.
   The drift checks displacements and sets a device rebuild flag.
2. Each rank builds or reuses its directed rows. A warp scans neighbors
   of a central atom, keeping ordered image shifts. On longer searches
   an initial pass screens diagonal and tilted rows. A tilted row
   can use one candidate per pair if each reciprocal slab, including
   its floating-point error bound, spans less than one lattice period.
   Its only possible integer is the nearest integer to the slab center.
   A separate Cartesian comparison tests the actual species cutoff.
   With distant shifts that comparison can certify list membership even
   when a force still needs the exact displacement. A wide slab, large
   translation or uncertain cutoff sends the entire row back through
   the general image search. All ranks read the same positions and
   rebuild decision.
   In diagonal single-image cells the primary can build
   [periodic slab masks](../src/cuda/force/slabs.rs) and cache three
   slab indices per particle. With a buffered list this starts at 1,024
   particles. At zero skin the thresholds are 384 particles for pair
   laws and 768 for NEP. Each particle sets its bit only for slabs
   touched by its closed, padded search interval.
   Large translations admit the entire axis. A warp intersects the
   masks for up to 1,024 candidates. It scans dense words directly and
   packs sparse words into a shared tile using a prefix sum. Both visits
   preserve increasing atom order, including a partial final word.
   The exact pass skips rows that the screen resolved before it loads
   the cell. NEP retains the ordered species pair used to fetch each
   cutoff. Eight bytes hold the atom index, ordered pair and all
   three image components when each is −1, ±0 or +1. One index bit
   selects a separate FP64 shift at the same slot for larger images.
   Each rank reserves both arrays on list growth. The common path
   reads only the compact array.
   Isolating a selection remaps atom indices and preserves the pairs.
3. [Pair forces](../src/cuda/force.rs) have one owner per center and
   canonical energy and virial contributions. The [NEP fit](../src/cuda/fit.rs)
   selects projection widths, harmonic and adjoint variants and
   workspace dimensions from the file. The [NEP passes](../src/cuda/nep.rs)
   resolve geometry, project directed bonds, accumulate harmonics and
   invariants, evaluate neurons and differentiate each site energy. At
   rebuild, rows of up to four neighbors reserve four slots each from
   the end of the workspace. Longer rows reserve warp-aligned spans
   from the front. An empty row takes no space. Each front warp and
   each short row needs one 32-bit index to find its center. Number
   the short rows from the back so the two reservations can proceed
   independently. Device counters let the edge kernels skip the gap.
   At 1,024 or more local sites the initial projection allocation
   budgets 48 slots per row, rounded up to a whole warp in total.
   Projection capacity and neighbor stride grow independently. After
   all ranks have joined, a larger demand retires the old scratch
   before allocating its replacement. The model parameters stay live.
   Separate planes store distance, direction
   and displacement data. A permutation puts angular neighbors first.
   FP64 radial projections follow the original row order. Mixed kernels
   that store radial projections use the same permutation for both
   expansions, keeping adjacent writes together. For mixed rows processed
   by a full warp, geometry omits images outside every interaction from
   both passes. It records the retained count alongside the angular count
   and clears the omitted gradients. The gather still uses all original
   slots. A reverse lookup on rebuild gives the partner derivative for
   each directed image. NEP and pair forces share the same search.
   When the cell admits at most one buffered image per pair, the
   probes need only the target index. Otherwise they compare the
   index and all image components in lexicographic order. Both paths
   check the index and opposite shift before accepting a match.
   On one rank, the NEP projection grid maps reverse addresses for
   every buffered edge before dropping inactive neighbors. Across
   ranks, the primary builds that map after the peer join.
4. The primary waits for all ranks, combines status and assembles the
   NEP force by gathering the two directed derivatives. On force and
   kinetic steps this kernel also applies the second velocity kick.
   Energy and virial steps use a separate kick after the site reduction.
   On grids of at least 1,024 atoms, four lanes can also gather the
   force and observables for each row with up to four neighbors.
   Each lane accumulates eight partial energies and folds the first
   three levels of the warp sum locally. Two shuffles finish the same
   FP64 sum as on a full warp. The primary sizes an isolated launch
   by capacity and assigns rows using the live selection count.
   Each directed NEP edge contributes −d ⊗ g to the site virial with
   one FP64 fused multiply-add per component. The primary reduces
   requested observables and finishes the thermostat. In the general
   finish kernel, one warp sums kinetic energy and updates the chain.
   Each lane accumulates four independent FP64 kinetic sums and adds
   them in order before the warp reduction. A deferred kinetic read
   uses the same tree so sampling cannot change the next thermostat step.
   Energy output adds one warp to sum site energies. Full output adds
   five warps, one per pair of fields across U and the nine virial
   entries. Each sum keeps its lane order and reduction tree. The block
   joins before the leader checks and publishes the requested fields.
   Global SVR draws use the absolute step. Unsampled NVE
   can defer the kinetic reduction until a caller or controller needs it.

In the FP64 path, each angular thread follows one harmonic component
through a row of neighbors and accumulates up to two angular channels.
An odd final channel uses only the first accumulator. The radial part
of the same launch uses one warp per radial channel. The derivative
of the site network with respect to each input is independent. A flat
grid of 128-thread blocks packs successive centers, so a partially
occupied block at a row boundary can also work on the next center.
Dividing the linear index by the input width recovers the local row.
The remainder names the descriptor. This changes neither the neuron
order in a contraction nor the summation order along a neighbor row.

On eligible single-species files the FP64 path instead reduces one
plane per radial basis function. The coefficient matrix is constant
over the row. A warp multiplies the reduced vector by this matrix
before the network and applies its transpose to the radial adjoints.
The [selection and accuracy checks](CUDA_V010.md#numerical-acceptance-criteria)
account for the different order of the coefficient and neighbor sums.

The optional [mixed path](../src/cuda/nep/mixed.rs) packs projection
coefficients by basis order in groups of four channels. The device
fills unused orders and the last partial group with zeros at setup.
In the single-site layout a block evaluates one environment. Eight lanes
sum a radial channel and a lane handles each angular moment. For one
species, when the basis fits in the radial adjoint storage, geometry reduces the unweighted basis to eight FP64
partials per center and basis function. The block finishes these sums
and applies the radial matrix and its transpose once per environment
in the forward and reverse passes respectively. This layout stores
only angular projections on edges and recomputes radial slopes from
the radius in the reverse pass.
The block forms invariants, evaluates the network and differentiates
the site energy using shared memory.

For short grids with unfactored radial channels, the same block can
also compute all directed edge gradients. After the transposed layer
and a barrier, the angular adjoints take the place of the activation
derivatives and partial sums. The block strides over the entire row.
This saves two global arrays and one kernel launch. The wide network
can assign both halves of a neuron to one thread, preserving the dot
products and their final addition. At setup, [Fit](../src/cuda/fit.rs)
estimates resident blocks from the register use measured on SM 8.9.
It chooses the combined path when it avoids an extra wave of blocks,
using the largest partition and the smallest SM count across ranks.
Edits and buffer growth preserve the choice and the prepared weights.

For one to four species and enough sites per rank, a
[batch](../src/cuda/nep/batch.rs) evaluates eight centers with a common
weight matrix. Factored batches use consecutive centers. Otherwise,
neighbor-list construction assigns each center to a species queue,
including centers with no edges. The network pads the
last block of each species with zeros. Each warp forms one environment,
then the block shares the two matrix products using pairs of scaled
FP16 operands with FP32 accumulation. Each lane uses two neurons for
two sites. It saves the required energy terms and packs the activation
derivatives directly into the next matrix. A row index in each column's
padding identifies the site across this change of ownership.
Descriptors outside the packing
range trigger FP64 correction. Each column has its own output and
adjoints, so queue order has no effect on the reductions. Both layouts
use the same projection, activation and descriptor derivatives.

For up to three angular neighbors, a batched warp can use the
[Gram matrix](../src/cuda/nep/gram.rs) of the unit bond vectors.
The addition theorem expresses the squared norm at degree ℓ as
(2ℓ + 1)/(4π) times the sum over ordered pairs of radial weights
multiplied by the Legendre polynomial of their dot product.
The three off-diagonal entries also determine the 222, 1111 and
112 couplings. Each channel stores three weights and three cosines,
then replaces them with their derivatives. The reverse pass projects
the cosine derivatives onto each bond's tangent plane.

This shortcut uses mixed arithmetic for degrees two through four on
the path with per-edge radial projections. The warp chooses it from
the active angular count each step, so a neighbor crossing its cutoff
can change paths between list builds. Longer rows, other couplings
and FP64 corrections use the harmonic expansion.

The reverse edge grid contracts descriptor derivatives with the projected slopes.
For a mixed fit with a factored radial matrix and angular degree four,
one channel loop updates all 24 harmonic components. This reuses each
value and slope while keeping both summation orders. The general
version works in blocks to limit register pressure.
FP64 geometry supplies membership, the radius and direction. The final
force reduction, ZBL contributions, integration and thermostat use FP64.
[Setup](../src/cuda/fit/precision.rs) selects the tile or the FP64 path
for the whole model before the ranks start.

The [mixed precision checks](CUDA_V010.md#setup-policy-for-the-mixed-trials)
tag short contacts, symmetric environments and large contributions to
the virial. Before any rank gathers gradients, a
[correction pass](../src/cuda/nep/refine.rs) reads the tags of four
centers per block. It recomputes the descriptors, network and directed
derivatives of each tagged center in FP64. At energy observations a large
site energy can also trigger a forward pass alone. The original model
allocation retains the scaled weights and folded coefficients for both
cases. A shared tile covers 56 neighbors. Longer rows regenerate
projections in the reverse sweep.

With one GPU, the execution plan caches [CUDA graphs](../src/cuda/driver/replay.rs)
for the required reduction levels. Long pair and NEP segments can
replay eight steps per graph. At interior boundaries with a constant
bath, the final reduction saves the post-scale and, for NHC, computes
the next half-step. The adjacent even intervals have the same length
and odd rates, so each lane reuses its last exponential or damping
integral once. The two rate updates stay separate. Drift applies the
two velocity scales in order with separate FP64 rounding.
When a force-only step defers the scale to that drift,
it omits the unused observation and chain energy. It still checks
kinetic energy and scales and advances all counters. The last step
publishes the observation and scaled velocities. An interrupted drift
resumes at the force evaluation and also finishes on a visible boundary.
Ramps and feedback keep the control stage on every step.

On one GPU with up to 224 particles, a block can hold both the reduction
warp and one lane per atom. At internal force-only boundaries the leading
warp finishes the step while the other warps read the next drift's
inputs. A block barrier publishes the scales and status before any
position changes. An interrupted or failed step suppresses the drift.
For NHC a block can also combine initial control with drift on a constant
prescription, or the final reduction with velocity scaling.

With multiple GPUs, stream events order the same work across contexts.
Each secondary accesses the primary's state directly, and the primary
reads each secondary's status,
image and derivative arrays through peer mappings. Setup and changes of
storage check both directions of these links. No host buffers carry
inter-device contributions. The [hardware gate](CUDA.md#release-verification)
requires a separate run on a peer-connected host for multi-GPU evidence.

### Completing work and growing buffers

A capacity shortfall latches the required size before a force pass can
consume an incomplete list. Remaining queued steps see the interruption.
At a completion boundary the host grows the affected buffers and
resumes the interrupted force calculation with its original reduction
level. The drift, callback and scheduled samples each occur once.
A numerical error latches a failure instead. Completion also checks
driver errors on each participating stream.

On one GPU, `run_samples` can deliver every-step observations in
aligned groups of 16. Two eight-step graphs write to fixed storage
beside the completion status. Earlier records keep the fields with
the least demand first, so a contiguous copy can omit both virials
and potential energies. The host checks absolute step numbers and
delivers callbacks in order. With an interruption it delivers the
successful prefix before reporting an error or recovering the
interrupted step. Short tails and unaligned prefixes use individual
reads. A callback panic leaves this trajectory failed because the
device can already have advanced beyond that record. Frame callbacks
and script commands continue to observe the live boundary.

### Pair storage and accumulation

The [drift test](../src/cuda/geometry.rs) checks the finite displacement
before comparing with the half skin. At zero skin it compares the
coordinates directly. This handles a nonzero component whose square
rounds to zero, and treats both signed zeros as the same coordinate.

The [displacement calculation](../src/cuda/geometry.rs) also checks
the accuracy of a short bond formed by cancellation across cell
boundaries. It compares binary64 magnitudes to guard the exponent
range, and uses FastTwoSum with the larger term first to recover
each addition's rounding residual. In a diagonal cell, a shift by
one period multiplies each nonzero component of the lattice by
exactly +1 or −1. There is no product residual on these axes, and
an unshifted axis needs just one subtraction. More general shifts
retain the product residuals. The same guard sends wide exponent
ranges to the exact device calculation.

On a buffered rank large enough for the force screen, a local pair can
share a force calculation. Each row keeps the full ordered neighborhood.
One lane processes each candidate edge. For a diagonal single-image
cell or a tilted cell the force screen can use a fixed error bound.
It requires coordinates and absolute lattice sums along each axis
bounded by 1,024 Å, shifts of at most one period per lattice vector
and a cutoff in [1/8, 128] Å. For tilted cells it uses a table of 27
translations with their rounding residuals. The pair law reuses the
squared length of the corrected displacement. Separations below
10⁻⁴ Å and cutoff comparisons within 10⁻⁸ Å² go to the full calculation.
The general screen remains available beyond the fixed bounds.

For an edge from a lower atom index to a higher one in the same range,
the lower index owns both contributions. A binary search matches the
reverse atom and opposite lattice image. The owner writes one force to
its own slot and the opposite force to the reverse slot. Self images
have no net force. Across rank boundaries each GPU computes its own
directed contribution. No force atomics or remote writes are needed.

The next kernel on the same stream sums each row in the original lane
and neighbor order. A nonfinite marker for an uncertain edge sends
both affected rows to the full calculation. Energy and virial steps
use the same distance screen inside the directed pair kernel. They
resolve uncertain edges individually and count each pair once. A
binary64 fused multiply-add accumulates each virial component. Small
ranks, isolated selections and zero-skin lists keep the directed
calculation without a reverse table. On one GPU, the final row owner
applies the second kick directly on each integrating step. Energy
and virial steps use separate kernels so their partial sums stay
out of the ordinary force and kinetic kernels. Initial force
evaluations and isolated selections leave velocities alone.
With multiple ranks the primary waits for every contribution before
applying the kick.

On a single GPU with zero skin, an indexed force-only or kinetic step
screens each completed row in the warp that built it. A barrier within
that warp precedes the force reads. Rows awaiting precise membership,
rows above capacity and uncertain or nonfinite forces fall through to
the regular passes. The second kick waits for all rows, so a failed
reservation cannot change velocities twice. The timing report charges
the joint work to `pair_build`.

The first screen after a rebuild constructs a compact list of owners.
A single atomic reservation per owner records the two directed slots
in one 64-bit word. Later screens visit these entries directly.
Their order can vary without changing the order of the force sum.
Self images and contributions to other ranks use a sentinel for the
reverse slot. Above 2³²−1 reserved slots a rank keeps the directed
calculation.

The shared workspace still costs 32 bytes per reserved edge. It
holds an array of FP64 XY vectors, the FP64 Z components and the
owner list. Each rank also has a 32-bit count. The current and
trial states own their tables independently. When storage is reused,
the logical extent may change without replacing the allocation. When
an edge buffer is replaced, the rank retires its reverse table and
checks the full new capacity before publishing the replacement view.
Rebuilds invalidate the previous reverse indices. Requests for energy
or virial every step through the API avoid the table entirely.
See the [storage regression](CUDA.md#checking-storage-across-edits) for a check across list growth and rejected edits.

### Measurements, feedback and population changes

The [device expression compiler](../src/protocol/expr/device.rs) and
[query builder](../src/cuda/program/query.rs) bind registers, guards,
group masks and region parameters. A warp loads up to 32 instructions
at a time into shared memory. One lane evaluates a scalar range in
order. It reads the incoming error once, carries it across warp loads
and publishes failures before any subsequent kernel consumes the row.
Guards and row status see the current local error immediately.

The compiler splits a scalar range at each `max_force` instruction.
Two warps reduce the selected rows after checking its guard. The Rust
API uses the same reduction over all atoms. If the largest squared
norm overflows or lies below the normal range, both warps repeat the
scan with scaled norms. A skipped instruction never reads the mask.

A [sampling queue](../src/cuda/program/samples.rs)
submits due computations in statement order and publishes the results in
device memory. A scalar-only computation uses the publication warp for
evaluation, too. The publishing lane records a failed registration in
the step status before any later sample or drift can start.
The host resolves control decisions and destinations.

On one GPU, eight consecutive steps and their samples can replay
together. A new capture requires at least 64 consecutive steps with
the same registration and observation level. The trajectory retains
one such executable and the registration's storage. A change to the
controller, particle layout or list allocation retires it with the
integration graphs. Irregular deadlines, isolated measurements and
partial groups keep their individual sample graphs. All paths preserve
the order of operations at a shared deadline. The device checks for an
error or an interrupted rebuild before publishing each sample.

An isolated selection filters the parent's complete rows into its own
compact index space on the primary GPU. It uses the original cell and
normal force evaluator. [Analysis kernels](../src/cuda/analysis.rs)
retain the origin cohort, shear history and RDF accumulator. Each RDF
sample stages its new means in the consumed histogram. A separate launch
commits all bins and the sample metadata if every bin succeeded. When
a diagonal cell admits multiple images but the requested radius stays
safely below one period on each axis, two shifts per axis suffice.
The first pass reuses six squared components for those eight images.
Large translations and poorly conditioned cells keep the general
image bounds. Ambiguous shells still take a separate exact pass.

When the force list cannot cover a single-image RDF, the primary can
reuse its periodic slab storage after all ranks have finished reading.
It fills the masks at the RDF radius. The next force rebuild always
regenerates its own masks. A warp scans the selected row, packing
sparse candidates into consecutive lanes. One ambiguous pair sends
the whole row to the second pass in input order. That pass counts
only images deferred by the original shell test.

[Edits](../src/cuda/program/edit.rs) use a second resident state.
A device plan computes survivor counts and the new active search range.
Placement resolves geometry and contacts on the primary. A program
containing only spheres, blocks and their Boolean or periodic
combinations uses kernels without the larger exact arithmetic arrays
needed for other solids. This check covers live parameter dependencies.
A [region setup](../src/cuda/region.rs) resolves live operands in
order. When a repeated composite or a placement needs a projection,
one lane collects the planes of each piece. Three groups of eight
lanes then [project the coordinates](../src/cuda/region/enclosure/rows.rs)
in disjoint workspaces. Within each group, votes pack the signs into
32-bit masks. The lanes share the Cartesian products of opposite signs
and handle parallel rows once. Both elimination rounds stream blocks
of rows. At the second round's work limit, one lane repeats the
projection in input order on the GPU. This preserves the order of
a contradiction and a resource error. The shape tree bounds the number
of constraints. Other requests use one lane
and need no elimination workspace. A fixed, unguarded program reuses
a successfully resolved range, including the proposal volumes.

In [rejection sampling](../src/cuda/placement.rs) one thread draws
proposals in event order. Up to eight warps check distances and vote
on each proposal before a new point can be drawn. Direct API draws
reuse resolved geometry until the step, edits or published values
change. A failed draw invalidates that cache. The point and status
travel back together in one read.

The host needs dimensions and status for storage
management. Only acceptance publishes the candidate rows, forces,
thermostat and ID cursor. The old buffers are available for the next
trial. Calls that ask for a frame, a reading, output columns or an
acceptance callback make the corresponding data visible to the caller.
An explicit frame at a new step can reuse host storage and metadata
from the previous frame. Only positions, velocities and forces need
to cross again. A candidate invalidates its snapshot and metadata,
even for edits that leave the population size unchanged. The
[refresh](../src/cuda/program.rs) publishes a snapshot only
after all requested transfers succeed.
See [API boundaries](CUDA.md#host-and-device-boundaries).
