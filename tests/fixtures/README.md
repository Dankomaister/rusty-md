# Independent reference data

## What ships

The public checkout includes independently generated numeric fixtures. Cargo never downloads inputs. The supplied development corpus under `assets/`, its corresponding reference trajectories and the old history are kept local. The [script benchmark guide](../../docs/SCRIPT_BENCHMARKS.md) explains how to rerun the workloads with public or user-provided data.

- [fixture_corpus.py](../../tools/fixture_corpus.py) creates the [synthetic corpus](synthetic). It builds ideal or perturbed lattice sites and isolated fragments with explicit formulas. The NEP4 files use a short-range radial feature and seeded random coefficients. The YC case exercises ZBL and species absent initially. The FeC network also drives the growth example. These are software tests with no physical validity.
- [angular](angular) contains a small, deliberately irregular geometry and [generated weights](../../tools/angular_fixture.py) for testing higher angular orders. The [argon and iron examples](../../examples) use small, constructed geometries.
- The small `cancellation.xyz`, `readout.xyz` and `contact-*.xyz` cases in [nep](nep) use synthetic positions generated for this project. They test sensitivity to rounding in energy, forces and virials. They contain no fitted parameters.
- [contacts](contacts) contains numerical snapshots from the project's synthetic GaAs mixtures described below. The associated third-party model is acquired separately.

The [MIT license](../../LICENSE) covers rusty-md. Third-party programs and optional external inputs remain under their own terms. The external reference programs are separate validation tools. See the [NEP_CPU license](https://github.com/brucefan1983/NEP_CPU/blob/9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa/LICENSE) and [LAMMPS license](https://github.com/lammps/lammps/blob/9c5ab448c78a14fd534619622162ba418d6a1fb1/LICENSE) at the pinned versions. Neither source tree nor any executable is included. Only numerical results from these programs are used by the offline suite.

Developers who already have the complete original input collection and matching local reference files can also run `RMD_SUPPLIED=1 cargo test --offline --locked`. This is an explicit alternate corpus. Its configurations, fitted models and reference files are unnecessary for the default tests.

## NEP4

Each `synthetic/refs/*.ref` and `nep/angular.ref` contains the total energy (eV), three rows of the total configurational virial (eV), and all forces in atom order (eV/Å). Each basename identifies a directory in `synthetic/nep` or the `angular` case here. XYZ labels may come from different theories or fits. These references use the exact corresponding potential file.

Generated using the double precision [NEP_CPU 9bc09df](https://github.com/brucefan1983/NEP_CPU/tree/9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa) direct evaluator (no interpolation, fast-math or OpenMP). The pinned revision accepts the GPUMD NEP4 format and all optional terms. Run these commands from the repository root with Git, Python 3 and a C++17 compiler.

```sh
python3 tools/fixture_corpus.py
python3 tools/angular_fixture.py
git clone https://github.com/brucefan1983/NEP_CPU.git target/reference/NEP_CPU
git -C target/reference/NEP_CPU checkout --detach 9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa
tools/reference.sh
```

These commands regenerate the synthetic inputs and overwrite the checked-in NEP reference outputs. The Rust tests read those files directly. The standalone generators stay outside Cargo. The angular model has deliberately small neighbor hints, unequal per-species radii, all six switches, degree eight, a missing species, and a switched ZBL term. Its geometry and weights are for testing only.

The same script also runs `tools/trajectory_reference.py`. Each `.traj` starts with step count and timestep, then one initial velocity triple per atom. Each step including zero has one line with kinetic energy, potential energy and nine virial components. Finally, one line per atom gives position, velocity and force. The Python driver advances staggered velocities by full impulses and launches the independent direct energy model for every geometry. The analytic velocity scales use 450 K for the small carbon solid, 600 K for the Fe/C cluster and 150 K for the angular model with repulsion.

## Optional additional models

After building the independent reference executable above, run
`python3 tools/extra_models.py --verify`. The script downloads six NEP4 fits
from [nep-data, revision face5eed](https://gitlab.com/brucefan1983/nep-data/-/tree/face5eed17366eb366cd507714adc48142da5d21),
checks each SHA-256 digest, generates small distorted crystals and compares
both available backends to NEP_CPU. The individual paths, digests and cell
parameters are in [the generator](../../tools/extra_models.py). See the
[upstream table](https://gitlab.com/brucefan1983/nep-data/-/blob/face5eed17366eb366cd507714adc48142da5d21/README.md)
for publications. These locally generated structures exercise different
cutoffs and model dimensions. They are illustrative benchmarks and make
no claim about the domain of validity of a fit.

Use `python3 tools/extra_models.py` without `--verify` to prepare just the
optional benchmark inputs in `assets/extra/`. The default tests and the script benchmark driver require no network access.
Check the individual upstream terms before using or sharing external data.

With access to the original development corpus, for the additional 16 historical held-out workloads run `python3 tools/materials.py` and
`python3 tools/translated.py` after the input preparation in the
[performance study](../../docs/STUDY.md#reproduction). The first command uses
[eight more fits](../../tools/materials.py) from the same pinned revision,
with SHA-256 checks and locally constructed configurations. The other four
inputs use supplied Ar positions displaced by exact lattice products, with
a change of basis for two cells. Generated files stay in ignored directories.

## Pair trajectories and four-link chains

The files in `synthetic/lammps/` come from [LAMMPS stable 22 Jul 2025 Update 6](https://github.com/lammps/lammps/tree/9c5ab448c78a14fd534619622162ba418d6a1fb1).
The generator uses a serial build with its default double precision, without packages. Reproduce in a separate build directory from the repository root with Git, CMake, Ninja, a C++17 compiler and Python 3.

```sh
d=target/reference/lammps
git clone --filter=blob:none --single-branch --depth=1 --no-checkout \
  --branch stable_22Jul2025_update6 https://github.com/lammps/lammps.git "$d"
git -C "$d" sparse-checkout init --cone
git -C "$d" sparse-checkout set src cmake lib/fmt
git -C "$d" checkout --detach 9c5ab448c78a14fd534619622162ba418d6a1fb1
cmake -S "$d/cmake" -B "$d/build" -G Ninja -D CMAKE_BUILD_TYPE=Release \
  -D BUILD_MPI=OFF -D BUILD_OMP=OFF -D WITH_JPEG=OFF -D WITH_PNG=OFF \
  -D WITH_GZIP=OFF -D WITH_FFMPEG=OFF
cmake --build "$d/build" --parallel 8
python3 tools/fixture_corpus.py
python3 tools/lammps_reference.py "$d/build/lmp"
cargo test --locked --offline --test lammps -- --nocapture
```

[The generator](../../tools/lammps_reference.py) rotates the constructed 48-atom Ar cells to restricted triclinic form, perturbs the positions and draws velocities at 57 K. It runs LJ in the orthorhombic cell and Morse in the triclinic one. LAMMPS [reduced units](https://docs.lammps.org/units.html) use numerical lengths in Å, time in fs and energy in eV. Multiply masses by the amu (Å/fs)² to eV conversion and temperatures by the Boltzmann constant in eV/K. Set [extra/dof](https://docs.lammps.org/compute_modify.html) to zero for 3N, turn off per-atom normalization and take the [virial part of pressure](https://docs.lammps.org/compute_pressure.html) times volume. For NVT we use [fix nvt](https://docs.lammps.org/fix_nh.html) with `tchain 4 tloop 256`, at 35 K with 30 fs coupling.

Each file gives atom count, number of steps, timestep, target temperature and coupling time. Next come three lattice vectors, one initial position and velocity row per atom, and one row per step including step zero (U, K, Wxx, Wyy, Wzz, Wxy, Wxz, Wyz, bath energy or zero in NVE). Final rows give unwrapped position, velocity and force in atom order. Different reference builds may change the last digits.

## Close GaAs contacts

The five small `contacts/` snapshots are subsets of the synthetic cluster mixtures from [motifs.py](../../tools/motifs.py), with positions preserved as binary64 values in the original 144 × 144 × 120 Å cell. They use the SHA-256 pinned GaAs fit from [extra_models.py](../../tools/extra_models.py). Start from thermalization seed 4815 at 60 K and use SVR with seed 507, 60 K, τ = 100 fs, a 1 fs timestep and 0.6 Å skin. These are stored states from an AVX-512 scheduling study. Small changes in arithmetic can cause a rerun to land on other points in phase space.

| Frame | Mixture | Step | Workers | Atoms retained |
| --- | --- | ---: | ---: | ---: |
| `GaAs_1` | `blend_GaAs_r` | 165 | 1 | 18 |
| `GaAs_2` | `blend_GaAs_r` | 121 | 8 | 18 |
| `GaAs_3` | `blend_GaAs_g` | 156 | 8 | 6 |
| `GaAs_restart` | `blend_GaAs_g` | 137 | 1 | 18 |
| `GaAs_4` | `blend_GaAs_g` | 138 | 1 | 18 |

The first three keep all sites within 12 Å of the atom of interest, twice the interaction range. The last two retain sites 684–701 (zero based), including a pair separated by about 0.02444 Å on step 138. The restart includes velocities for timestep refinement from a common initial state. These are numerical stress cases outside the intended application of the fit.

See [validation](../../docs/VALIDATION.md) for reproduction. [check_precision.py](../../tools/check_precision.py) uses the pinned NEP_CPU sources above and needs a C++ compiler with a wider `long double`. It builds three separate executables in `target/` and checks the four numbered frames without changing the inputs in this directory.
