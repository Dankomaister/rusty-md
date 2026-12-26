"""Evaluate the original Cartesian positions with the pair fixture LAMMPS build.

check_frames.rs passes e.g. lj:0.01032:3.405:8.5 and paths for an XYZ frame and
a reference (energy, nine virial components, then forces in atom order).
No rotation of the input or recomputation of coordinates by the MD engine.
"""
from itertools import product
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from lammps_reference import MASS, row


def replicas(lattice, points, cutoff):
    """Cover every translated neighbor independently of the Rust search.

    For a face normal n = b × c oriented so n·a > 0, translating a point
    by (i,j,k) changes its projection by i (n·a). The translated point must
    project into the range of the original atoms expanded by cutoff |n|.
    On a common dyadic grid we can take the integer square root exactly.
    """
    scale = max(x.as_integer_ratio()[1] for v in [lattice, *points, [cutoff]] for x in v)

    def integer(x):
        num, den = x.as_integer_ratio()
        return num * (scale // den)

    a, b, c = [tuple(map(integer, lattice[i:i+3])) for i in range(0, 9, 3)]
    p = [tuple(map(integer, v)) for v in points]
    radius = integer(cutoff)
    axes = []
    for u, v, w in [(a, b, c), (b, c, a), (c, a, b)]:
        normal = [v[i-2] * w[i-1] - v[i-1] * w[i-2] for i in range(3)]
        h = sum(x*y for x, y in zip(normal, u))
        if h == 0:
            raise ValueError("singular lattice")
        if h < 0:
            normal = [-x for x in normal]
            h = -h
        x, y, z = normal
        proj = [x*i + y*j + z*k for i, j, k in p]
        pad = math.isqrt(radius**2 * (x*x + y*y + z*z))
        lo, hi = min(proj) - pad, max(proj) + pad
        axes.append([range(-((q - lo) // h), (hi - q) // h + 1) for q in proj])
    shifts = {}
    for point, *ranges in zip(p, *axes):
        for image in product(*ranges):
            if image == (0, 0, 0):
                continue
            if image not in shifts:
                i, j, k = image
                shifts[image] = [i*x + j*y + k*z for x, y, z in zip(a, b, c)]
            # Round only the final position, and only for replicas.
            yield tuple((x+y) / scale for x, y in zip(point, shifts[image]))


def evaluate(spec, frame, cwd):
    kind, *params = spec.split(":")
    style, count = {"lj": ("lj/cut", 3), "morse": ("morse", 4)}[kind]
    if len(params) != count:
        raise ValueError(f"{style} needs {count} parameters")
    *coeff, cutoff = map(float, params)
    n = int(frame[0])
    lattice = list(map(float, frame[1].split('Lattice="')[1].split('"')[0].split()))
    points = []
    for line in frame[2:2+n]:
        symbol, x, y, z, *_ = line.split()
        if symbol != "Ar":
            raise ValueError("expected argon")
        points.append((float(x), float(y), float(z)))
    if len(points) != n or len(lattice) != 9:
        raise ValueError("invalid XYZ frame")
    atoms = points + list(replicas(lattice, points, cutoff))
    with (cwd / "config").open("w") as data:
        data.write(f"Cartesian images\n\n{len(atoms)} atoms\n1 atom types\n\n")
        for axis, values in zip("xyz", zip(*atoms)):
            lower, upper = math.floor(min(values)-cutoff), math.ceil(max(values)+cutoff)
            data.write(f"{lower} {upper} {axis}lo {axis}hi\n")
        data.write("\nAtoms # atomic\n\n")
        for i, p in enumerate(atoms, 1):
            data.write(f"{i} 1 {p[0]} {p[1]} {p[2]}\n")
    (cwd / "in").write_text(f"""units lj
atom_style atomic
boundary f f f
read_data config
mass 1 {MASS:.17g}
pair_style {style} {cutoff:.17g}
pair_coeff 1 1 {row(*coeff).strip()}
pair_modify shift no tail no
neighbor 0.6 bin
group centers id 1:{n}
group images subtract all centers
neigh_modify exclude group images images
compute u centers pe/atom pair
compute w centers stress/atom NULL pair
dump out centers custom 1 snapshot id fx fy fz c_u c_w[1] c_w[2] c_w[3] c_w[4] c_w[5] c_w[6]
dump_modify out sort id format float %.17g
run 0
""")
    lmp = Path(os.environ.get("RMD_LMP", "target/reference/lammps/build/lmp")).resolve()
    run = subprocess.run([lmp, "-log", "none", "-in", "in"], cwd=cwd,
                         text=True, stdout=subprocess.PIPE)
    if run.returncode:
        raise ValueError(run.stdout)
    # Both endpoints of an ordinary pair get half its virial and energy.
    # An image contributes half to one center, and its reverse supplies the
    # other half. This holds for self images too. Stress has opposite sign.
    lines = (cwd / "snapshot").read_text().splitlines()[-n:]
    forces, terms = [], []
    for i, line in enumerate(lines, 1):
        atom, *values = line.split()
        if int(atom) != i or len(values) != 10:
            raise ValueError("invalid per-atom record")
        fx, fy, fz, *term = map(float, values)
        forces.extend([fx, fy, fz])
        terms.append(term)
    energy, *stress = map(math.fsum, zip(*terms))
    xx, yy, zz, xy, xz, yz = [-s for s in stress]
    return [energy, xx, xy, xz, xy, yy, yz, xz, yz, zz, *forces]


if __name__ == "__main__":
    spec, xyz, output = sys.argv[1:]
    with tempfile.TemporaryDirectory() as work:
        result = evaluate(spec, Path(xyz).read_text().splitlines(), Path(work))
    Path(output).write_text(row(*result))
