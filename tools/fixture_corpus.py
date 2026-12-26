"""Generate the public numeric test inputs using only analytic cells and seeded numbers.

These small NEP4 networks are synthetic. They have no fit or physical validity.
The formulas do not use or load external model parameters or configurations.
"""
from itertools import product
from pathlib import Path
from random import Random


ROOT = Path("tests/fixtures/synthetic")


def xyz(file, box, atoms):
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("w") as f:
        print(len(atoms), file=f)
        lattice = " ".join(f"{r:.9g}" for v in box for r in v)
        print(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3', file=f)
        for element, coord in atoms:
            print(element, *(f"{v:.9g}" for v in coord), file=f)


def cubic(a):
    return [(a, 0, 0), (0, a, 0), (0, 0, a)]


def fcc(extent, a):
    for i, j, k in product(*(range(2*n) for n in extent)):
        if (i+j+k) % 2 == 0:
            yield (i * a/2, j * a/2, k * a/2)


def argon():
    for shape in ["orthorhombic", "triclinic"]:
        def skew(p):
            x, y, z = p
            if shape == "triclinic":
                return x + 0.073*y - 0.11*z, y + 0.052*z, z
            return p

        for extent in [(2, 2, 3), (3, 3, 3), (5, 5, 5)]:
            a = 5.4
            box = [skew([i*x for x in v]) for i, v in zip(extent, cubic(a))]
            atoms = [("Ar", skew(x)) for x in fcc(extent, a)]
            xyz(ROOT / "models" / shape / f"Ar_{len(atoms)}.xyz", box, atoms)


def network(name, elements, width, seed, zbl=False):
    """A positive short-range radial feature and random, smooth many-body terms."""
    rng = Random(seed)
    folder = ROOT / "nep" / name
    folder.mkdir(parents=True, exist_ok=True)
    n = len(elements.split())
    radial, angular, br, ba = 5, 4, 6, 5
    dim = radial + 5 * angular
    with (folder / "nep.txt").open("w") as f:
        print("nep4_zbl" if zbl else "nep4", n, elements, file=f)
        if zbl:
            print("zbl 1 2", file=f)
        print("cutoff 7 4 512 128", file=f)
        print("n_max", radial-1, angular-1, file=f)
        print("basis_size", br-1, ba-1, file=f)
        print("l_max 4 2 0", file=f)
        print("ANN", width, 0, file=f)

        def put(x):
            print(f"{x:.7g}", file=f)

        for _ in range(n):
            for i, j in product(range(width), range(dim)):
                put((0.08 if j == 0 else 0) if i == 0 else rng.uniform(-0.15, 0.15))
            for _ in range(width):
                put(rng.uniform(-0.12, 0.12))
            for i in range(width):
                put(12 if i == 0 else rng.uniform(-0.09, 0.09))
        put(-0.2)
        # Expansion of (1 - r/rc)^6 in shifted Chebyshev functions
        # (1 + T_k(2(1-r/rc)^2 - 1))/2. A smooth cutoff multiplies all channels.
        for weight in (-12/32, 30/32, 12/32, 2/32, 0, 0):
            for _ in range(n*n):
                put(weight)
        for _ in range(n*n*((radial-1)*br + angular*ba)):
            put(rng.uniform(-0.16, 0.16))
        for _ in range(dim):
            put(1)
    return folder / "model.xyz"


def materials():
    rng = Random(78363)

    def jitter(x):
        return tuple(v + rng.uniform(-0.025, 0.025) for v in x)

    # Diamond, slightly distorted to avoid distances exactly on a cutoff.
    a = 3.58
    path = network("C", "C", 23, 411)
    xyz(path, cubic(3*a), [("C", jitter([x+d for x in p]))
                           for p in fcc((3, 3, 3), a) for d in (0, a/4)])

    # A finite, compressed binary cluster and an isolated group of light atoms.
    path = network("FeC", "Fe C", 13, 887)
    atoms = []
    for i, j, k in product(range(5), range(4), range(4)):
        at = "C" if (i+2*j+3*k) % 7 == 0 else "Fe"
        atoms.append((at, jitter([8 + 1.94*q for q in (i, j, k)])))
    atoms += [("C", (20., 15., 15.)), ("C", (21., 15., 15.))]
    xyz(path, cubic(30), atoms)

    # A dense core in a large box of well-separated fragments.
    path = network("FeCH", "Fe C H", 18, 739)
    atoms = [("Fe", jitter([x+72 for x in p])) for p in fcc((4, 4, 4), 3.65)]
    for site in product(range(9), repeat=3):
        if all(3 <= i <= 5 for i in site):
            continue
        x, y, z = jitter([9 + 18*i for i in site])
        atoms += [("C", (x, y, z)), ("H", (x+1.12, y, z)), ("H", (x-0.44, y+1.03, z))]
    xyz(path, cubic(162), atoms)

    for name, elements, zbl in [("NiBN", "Ni B N", False), ("YC", "Y C Si O Fe H Al Ni B N", True)]:
        path = network(name, elements, 11, 219 if zbl else 195, zbl)
        xyz(path, cubic(12.3), [(elements.split()[i % (2 if zbl else 3)], jitter(p))
                                for i, p in enumerate(fcc((3, 3, 3), 4.1))])


if __name__ == "__main__":
    argon()
    materials()
