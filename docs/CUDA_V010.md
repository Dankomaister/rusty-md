# Checking CUDA precision in rusty-md 0.4.0

## Numerical acceptance criteria

Use the same cell, positions and species for every comparison. For each
scalar, require an error of at most `absolute + relative × |reference|`.
U is total potential energy in eV, W is each of the nine configurational
virial components in eV, F is each force component in eV/Å and N is the
current population. Limits were set before the comparison. More stringent
case-specific FP64 tests still apply.

| Arithmetic | U absolute / relative | F absolute / relative | W absolute / relative |
| --- | --- | --- | --- |
| FP64 pairs | 5e−13 / 5e−13 | 2e−13 / 2e−13 | 5e−13 / 5e−13 |
| FP64 NEP | 1e−8 / 1e−10 | 1e−9 / 1e−10 | 1e−8 / 1e−10 |
| Mixed NEP | 2e−6 N / 2e−6 | 1e−4 / 2e−5 | 1e−5 N / 1e−5 |

The mixed thresholds allow a few parts per million in site energy and up
to 20 parts per million in derivatives after nonlinear layers. Near a
cancellation the absolute terms bound the residual. Each force has its own
limit independent of system size. The limits are acceptance tests for the
measured systems. They do not certify new models or extrapolated geometries.

## Setup policy for the mixed trials

FP64 is the default. Set `RMD_CUDA_PRECISION=mixed` to request mixed NEP
in the CLI or Rust API. Pair laws stay in FP64. The
[model check](../src/cuda/fit/precision.rs) considers every species,
including those that could enter through an edit. A rejected request
uses the FP64 CUDA path for the entire model.

* Allow at most 128 descriptors, 128 hidden neurons, 16 channels per
  expansion, nine basis functions and harmonic degrees through four.
* Require cutoffs in [1/16, 64] Å and nonzero parameter magnitudes in
  [2⁻⁶³, 64]. Limit the magnitude of each scaled input weight to one.
* Per species, bound the sum of absolute readout weights by 256. For
  each descriptor, bound the sum of absolute products of its scaled
  input weights and the corresponding readout weights by eight.
* Keep distinct hidden bias magnitudes in FP64 when their separation
  is no larger than their combined FP32 rounding errors. In a
  [two-carbon test](../tests/shapes.rs), two inputs of 32 with biases
  31.4999991 and 31.5000009 give exactly the same activation after
  rounding both biases to 31.5. Opposite readouts would then erase
  the energy, force and virial.

Eligible models use FP32 for parts of projection, descriptors, the network
and derivatives. The device retains FP64 state, geometry checks, readout
accumulation, integration and thermostat updates. It recomputes sensitive
sites in FP64, including short contacts and large directed virial terms.
The symmetry and cancellation checks are heuristics. See the
[implementation](ARCHITECTURE.md#cuda-execution) for their scope.

## Reproducing the checks

After the [CUDA build](CUDA.md#toolchain), run these commands on a
compatible device. They use the bundled synthetic cases. The integer
in `RMD_CUDA_REQUIRED` is the visible device ordinal.

```bash
tools/test_cuda.sh 0
tools/cuda-driver.sh tools/cuda_physics.rs target/cuda-physics
for policy in fp64 mixed; do
    RMD_CUDA_REQUIRED=0 RMD_CUDA_PRECISION="$policy" target/cuda-physics \
        short "$policy" tests/fixtures/synthetic/nep/FeC/{nep.txt,model.xyz}
done
```

The short test compares eight 0.25 fs steps against Portable under NVE,
NHC and SVR. Position and velocity limits are 1e−9 in Å and Å/fs for
FP64 and 5e−6 for mixed. It also checks equivalent splits. For longer
runs, check drift and temperature statistics. Trajectories using different
arithmetic can diverge and rebuild on different steps.

For a new model, compare matched snapshots to both Portable and an
[independent reference](../tests/fixtures/README.md#nep4). Use
[device tracing](CUDA.md#profiling-release-builds) on a separate run to
verify the selected path. The FP64 network entry is `nep_neural`.
Mixed entries start with `nep_network_` or `nep_batch_`. A refinement
launch does not imply that every site was recomputed. The supplementary
study scripts can also use local fitted inputs and archived growth states.
Those data and the separate nucleation study are outside the public suite.
