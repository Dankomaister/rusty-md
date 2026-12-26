"""Generate uneven NEP workloads for the optional study suites.

The imbalance cases combine a 216-atom crystal in vacuum with as many
isolated atoms. The held-final cases instead use two tilted boxes with
different cluster sizes, compositions, gas fractions and orderings.
Three flight cases start with every site outside pair range. The ring
suites create small multispecies environments with partial SIMD packets.
These are scheduling stress tests. The potential fits may be outside
their training domains. No generated model or configuration is committed.
"""
from itertools import product
from math import cos, pi, sin
from pathlib import Path
from random import Random


def read(source):
    atoms = []
    for row in (source / "model.xyz").read_text().splitlines()[2:]:
        species, x, y, z, *_ = row.split()
        atoms.append((species, float(x), float(y), float(z)))
    return atoms


def save(name, source, cell, atoms):
    directory = Path("assets/extra", name)
    directory.mkdir(parents=True, exist_ok=True)
    lines = [str(len(atoms)), f'Lattice="{cell}" Properties=species:S:1:pos:R:3 pbc="T T T"']
    lines.extend(" ".join(map(str, atom)) for atom in atoms)
    for filename, data in [("model.xyz", ("\n".join(lines)+"\n").encode()),
                           ("nep.txt", (source / "nep.txt").read_bytes())]:
        path = directory / filename
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
        elif path.read_bytes() != data:
            raise ValueError(f"{path} differs from generated file")


def generate(source):
    atoms = [(s, x+20, y+20, z+20) for s, x, y, z in read(source)]
    if len(atoms) != 216:
        raise ValueError(f"{source} must contain a 216-atom crystal")
    gas = [(atom[0], x * 14 + 55, y * 14 + 55, z * 14 + 55)
           for (x, y, z), atom in zip(product(range(6), repeat=3), atoms, strict=True)]
    save("work_" + source.name, source, "145 0 0 0 145 0 0 0 145", atoms + gas)


def cloud(source, counts, pitch, shuffle, *, flight=False):
    atoms = read(source)
    lower = [min(col) for col in list(zip(*atoms))[1:]]
    sites = [] if flight else [(s, *(a-b+20 for a, b in zip(xyz, lower))) for s, *xyz in atoms]
    rng = Random(4701)
    for i, unit in enumerate(product(*(range(n) for n in counts))):
        xyz = [65 + pitch * (k + rng.uniform(-0.02, 0.02)) for k in unit]
        sites.append((atoms[i % len(atoms)][0], *xyz))
    if shuffle:
        rng.shuffle(sites)
    x, y, z = (85 + pitch*n for n in counts)
    name = "flight_" if flight else "cloud_"
    rows = [(s, *(f"{a:.15g}" for a in xyz)) for s, *xyz in sites]
    save(name + source.name, source, f"{x} 0 0 7 {y} 0 -12 5 {z}", rows)


def rings(rng, model, species, side, counts=(5, 5, 4), *, tilted=False):
    # Orient and perturb independent polygons. The tilted boxes use
    # a different grid, species pattern and distribution of planes.
    radius = side / (2 * sin(pi / len(species)))
    atoms = []
    for i, j, k in product(*(range(n) for n in counts)):
        spin = rng.uniform(-pi, pi)
        phi = rng.uniform(-pi, pi)
        cx, cy, cz = i*22+11, j*22+11, k*22+11
        if tilted:
            cx += 0.18*cy - 0.08*cz
            cy += 0.12*cz
        for n, symbol in enumerate(species):
            theta = spin + 2*pi*n/len(species)
            x, y = radius*cos(theta), radius*sin(theta)
            if tilted:
                p = (cx + y*cos(phi), cy + x, cz + y*sin(phi))
            else:
                p = (cx + x, cy + y*cos(phi), cz + y*sin(phi))
            atoms.append([symbol, *(v + rng.uniform(-0.05, 0.05) for v in p)])
    rng.shuffle(atoms)
    a, b, c = (22*n for n in counts)
    cell = f"{a} 0 0 0 {b} 0 0 0 {c}"
    if tilted:
        cell = f"{a} 0 0 {0.18*b} {b} 0 {-0.08*c} {0.12*c} {c}"
    source = Path("assets", model)
    save(("tilt_ring_" if tilted else "ring_") + source.name, source, cell, atoms)


if __name__ == "__main__":
    for model in ["nep/C", "extra/Si", "extra/GaAs"]:
        generate(Path("assets", model))
    for model in ["nep/C", "nep/NiBN", "extra/GaAs"]:
        cloud(Path("assets", model), (10, 8, 6), 14., True, flight=True)
    # A shuffled variant for the timestep refinement test.
    cloud(Path("assets/extra/GaAs"), (6, 6, 6), 14., True)
    cloud(Path("assets/nep/FeC_set_4"), (7, 9, 5), 14.75, True)
    cloud(Path("assets/nep/YC"), (3, 4, 8), 12.5, False)

    rng = Random(1148)
    rings(rng, "nep/NiBN", ["Ni", "B", "N", "B", "N"], 2.18)
    rings(rng, "nep/FeC_set_5", ["Fe", "Fe", "C", "C"], 2.33)
    rings(rng, "extra/GaAs", ["Ga", "As"]*3, 2.77)
    rings(rng, "nep/YC", ["Y", "C", "C"]*2, 2.6)
    rings(rng, "nep/FeCH", ["Fe", "C", "H", "C", "C"], 1.98)
    rings(rng, "nep/C", ["C"]*6, 1.58)

    rng = Random(9825)
    rings(rng, "nep/FeC_set_2", ["Fe", "C"]*3, 2.35, (6, 5, 3), tilted=True)
    rings(rng, "nep/NiBN_1", ["Ni", "B", "N", "N", "B"], 2.12, (5, 7, 3), tilted=True)
    rings(rng, "extra/PbTe", ["Pb", "Te", "Pb"], 3.3, (10, 4, 5), tilted=True)
    rings(rng, "nep/ReC", ["Re", "C", "Re", "C", "Re"], 2.65, (8, 4, 2), tilted=True)
