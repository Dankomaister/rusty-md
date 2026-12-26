"""Generate offline pair trajectories using an external serial LAMMPS.

Use reduced units with numerical length in Å, time in fs and energy in eV.
This lets us use the same physical masses and Boltzmann constant despite
different unit tables. The Nose-Hoover chain has 4 links and uses 256 inner
updates per half step in LAMMPS, independent of the Rust splitting.
"""
from pathlib import Path
import math
from os import getenv
from random import Random
import subprocess
import sys
import tempfile


KB = 1.380649e-23 / 1.602176634e-19
MASS = 39.948 * (1.66053906892e-27 * 1.0e10 / 1.602176634e-19)
ROOT = Path("assets" if getenv("RMD_SUPPLIED") else "tests/fixtures/synthetic")
OUT = Path("tests/fixtures/lammps") if getenv("RMD_SUPPLIED") else ROOT / "lammps"
TEMPERATURE = 35
TAU = 30


def row(*values):
    return " ".join(f"{n:.17g}" for n in values) + "\n"


def restricted(xyz):
    """Express the three XYZ lattice vectors in LAMMPS restricted form."""
    lattice = list(map(float, xyz[1].split('Lattice="')[1].split('"')[0].split()))
    a, b, c = [lattice[i:i+3] for i in range(0, 9, 3)]

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v))

    def normalized(u):
        return [x / math.sqrt(dot(u, u)) for x in u]

    x = normalized(a)
    y = normalized([v - t * dot(x, b) for v, t in zip(b, x)])
    z = [x[i-2] * y[i-1] - x[i-1] * y[i-2] for i in range(3)]

    def rotate(v):
        return [dot(e, v) for e in (x, y, z)]

    box = [[dot(x, a), 0., 0.], [dot(x, b), dot(y, b), 0.], rotate(c)]
    assert box[2][2] > 0
    return box, rotate


def system(shape):
    xyz = (ROOT / "models" / shape / "Ar_48.xyz").read_text().splitlines()
    box, rotate = restricted(xyz)
    rng = Random(197742)
    atoms = []
    for line in xyz[2:2 + int(xyz[0])]:
        p = rotate(list(map(float, line.split()[1:4])))
        atoms.append(([v + rng.uniform(-0.04, 0.04) for v in p],
                      [rng.gauss(0., math.sqrt(57 * KB / MASS)) for _ in p]))
    return box, atoms


def write_config(cwd, box, atoms):
    with (cwd / "config").open("w") as data:
        data.write(f"Ar\n\n{len(atoms)} atoms\n1 atom types\n\n")
        for i, coord in enumerate("xyz"):
            data.write(f"0 {box[i][i]:.17g} {coord}lo {coord}hi\n")
        if any((box[1][0], box[2][0], box[2][1])):
            data.write(f"{box[1][0]:.17g} {box[2][0]:.17g} {box[2][1]:.17g} xy xz yz\n")
        data.write("\nAtoms # atomic\n\n")
        for i, (p, _) in enumerate(atoms, 1):
            data.write(row(i, 1, *p))
        data.write("\nVelocities\n\n")
        for i, (_, v) in enumerate(atoms, 1):
            data.write(row(i, *v))


def commands(law, suffix=""):
    params = {"lj": ("lj/cut", "0.01032 3.405"), "morse": ("morse", "0.0108 1.55 3.8")}
    style, coeff = params[law]
    return f"""units lj
atom_style atomic
boundary p p p
read_data config
mass 1 {MASS:.17g}
pair_style {style}{suffix} 8.5
pair_coeff 1 1 {coeff}
pair_modify shift no tail no
neighbor 0.6 bin
neigh_modify delay 0 every 1 check yes
"""


def run(lmp, cwd, law, nhc, dt):
    box, atoms = system("triclinic" if law == "morse" else "orthorhombic")
    write_config(cwd, box, atoms)
    t = TEMPERATURE * KB
    fix = f"nvt temp {t} {t} {TAU} tchain 4 tloop 256\nfix_modify bath temp all_dof" if nhc else "nve"
    steps = round(64 / dt)
    (cwd / "input").write_text(commands(law) + f"""timestep {dt}
compute all_dof all temp
compute_modify all_dof extra/dof 0
compute w all pressure NULL virial
fix bath all {fix}
thermo 1
thermo_style custom step pe ke c_w[1] c_w[2] c_w[3] c_w[4] c_w[5] c_w[6] {"f_bath" if nhc else ""}
thermo_modify temp all_dof norm no format float %.17g
dump final all custom {steps} snapshot id xu yu zu vx vy vz fx fy fz
dump_modify final sort id format line "%d{" %.17g"*9}"
run {steps}
""")
    text = subprocess.check_output([lmp, "-log", "none", "-in", "input"], cwd=cwd, text=True)
    records = []
    volume = math.prod(box[i][i] for i in range(3))
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 9 + nhc and fields[0] == str(len(records)):
            e, k, *w = map(float, fields[1:])
            records.append([e, k, *(volume * q for q in w[:6]), *(w[6:] or [0.])])
    if len(records) != steps + 1:
        raise ValueError(text)
    last = (cwd / "snapshot").read_text().splitlines()[-len(atoms):]
    file = OUT / f"{law}_{'nhc' if nhc else 'nve'}_{dt:g}.ref"
    with file.open("w") as target:
        target.write(row(len(atoms), steps, dt, TEMPERATURE, TAU))
        for vector in box:
            target.write(row(*vector))
        for p, v in atoms:
            target.write(row(*p, *v))
        for record in records:
            target.write(row(*record))
        for i, line in enumerate(last, 1):
            idx, *values = line.split()
            assert int(idx) == i and len(values) == 9
            target.write(row(*map(float, values)))
    print(file)


if __name__ == "__main__":
    lmp = Path(sys.argv[1] if len(sys.argv) > 1 else "target/reference/lammps/build/lmp").resolve()
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        for law in ("lj", "morse"):
            for nhc, dt in [(False, 1.), (True, 1.), (True, 0.5)]:
                run(lmp, Path(work), law, nhc, dt)
