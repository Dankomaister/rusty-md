"""Check 100 fs of NVE evolution against two external Verlet loops.

The external program receives only the exact initialized snapshot. Repeating
the integration with a different skin or output schedule must preserve that
snapshot. The 1e-10 eV kinetic energy limit is the one in benchmark.py.
"""
import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path
import subprocess
import sys

import benchmark
import cuda_selection as gpu
import lammps_reference as ref


def run(cmd, output, **options):
    with output.open("x") as stream:
        subprocess.run(cmd, check=True, stdout=stream, **options)
    return output.read_text()


def lammps(lmp, folder, path, law):
    xyz = path.read_text().splitlines()
    box, rotate = ref.restricted(xyz)
    atoms = []
    for line in xyz[2:]:
        symbol, *values = line.split()
        if symbol != "Ar" or float(values[6]) != 39.948:
            raise ValueError(f"{path} expected 39.948 amu Ar")
        atoms.append((rotate(list(map(float, values[:3]))),
                      rotate(list(map(float, values[3:6])))))
    if len(atoms) != int(xyz[0]):
        raise ValueError(f"{path} wrong atom count")
    ref.write_config(folder, box, atoms)
    (folder / "input").write_text(ref.commands(law) + """timestep 1
fix integrate all nve
thermo 100
thermo_style custom step pe ke
thermo_modify norm no format float %.17g
compute_modify thermo_temp extra/dof 0
run 100
""")
    text = run([lmp, "-log", "none", "-in", "input"], folder / "lammps.log", cwd=folder)
    k, = [float(s.split()[2]) for s in text.splitlines()
          if len(s.split()) == 3 and s.split()[0] == "100"]
    return k


def check(opts, system, folder, writer):
    law, name = system.split(":")
    temperature = 300 if law == "nep" else 35
    initial = reference = None
    for skin in (0., .6):
        for output in ("full:1", "0"):
            case = benchmark.Case(system, 50, f"nve:{temperature}", skin, output)
            stem = f"skin{skin}-{'full' if output == 'full:1' else 'none'}"
            snapshot = folder / (stem + ".xyz")
            args, env = benchmark.invocation(opts.bench, case, opts.selection, 1, None, snapshot)
            env["RMD_INPUTS"] = str(opts.inputs)
            text = run(args, folder / (stem + ".csv"), env=env)
            row, = csv.DictReader(io.StringIO(text))
            if opts.backend == "cuda":
                gpu.require(row, opts.selection[5:])
            elif row["backend"].lower() != opts.backend:
                raise ValueError(f"wrong backend {row}")
            if (row["case"] != system or row["ensemble"] != case.ensemble or
                    row["workers"] != "1" or float(row["skin"]) != skin or
                    row["output"] != output or row["steps"] != "50" or
                    row["warmup"] != "50" or (skin == 0 and row["rebuilds"] != "50")):
                raise ValueError(f"unexpected benchmark result {row}")
            digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
            if initial is None:
                initial = digest
                if law == "nep":
                    fit = opts.inputs / "nep" / name / "nep.txt"
                    text = run([opts.reference, fit, snapshot, "--time", "50"], folder / "nep.log")
                    _, reference, _ = map(float, text.splitlines()[-1].split())
                else:
                    reference = lammps(opts.lmp.resolve(), folder, snapshot, law)
            if initial != digest:
                raise ValueError(f"initial state changed for {system}")
            kinetic = float(row["final_kinetic"])
            error = abs(kinetic - reference)
            writer.writerow([system, row["backend"], row["atoms"], skin, output, digest,
                             reference, kinetic, error])
            if not math.isfinite(error) or error > 1e-10:
                raise ValueError(f"{system} at 100 fs, K={kinetic} eV, expected {reference} eV")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new directory for snapshots and reference output")
    parser.add_argument("--backend", choices=["portable", "avx512", "cuda"], required=True)
    parser.add_argument("--devices", help="CUDA ordinal or list, default 0")
    parser.add_argument("--bench", type=Path, help="release rmd-bench executable")
    parser.add_argument("--inputs", type=Path, default=Path("tests/fixtures/synthetic"))
    parser.add_argument("--reference", type=Path, default=Path("target/reference/nep_reference"))
    parser.add_argument("--lmp", type=Path, default=Path("target/reference/lammps/build/lmp"))
    opts = parser.parse_args()
    opts.selection = gpu.requested(parser, opts.devices, [opts.backend]) or opts.backend
    if opts.bench is None:
        root = Path("target/cuda" if opts.backend == "cuda" else "target")
        opts.bench = root / "release/rmd-bench"
    models = sorted(p.name for p in (opts.inputs / "nep").iterdir() if p.is_dir())
    if not models:
        parser.error("no NEP models found")
    systems = [f"{law}:{shape}/Ar_{n}" for law in ("lj", "morse")
               for shape in ("orthorhombic", "triclinic") for n in (48, 108, 500)]
    systems.extend("nep:" + name for name in models)
    os.environ["OMP_NUM_THREADS"] = "1"
    opts.directory.mkdir(parents=True)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("system backend atoms skin output initial_sha256 reference_eV kinetic_eV abs_dK_eV".split())
    for i, system in enumerate(systems):
        folder = opts.directory / str(i)
        folder.mkdir()
        check(opts, system, folder, writer)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
