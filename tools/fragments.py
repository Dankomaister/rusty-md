"""Generate the six geometry holdouts for the compact-cloud list builder.

Translate copies of supplied clusters without changing their order or weights.
As in the benchmark, round the supplied numbers to binary64 first. Subtract
the specified number of cell lengths with just one final rounding.
"""
from fractions import Fraction
from itertools import product
from pathlib import Path


ASSETS = Path("assets")
DILUTE = ASSETS / "models" / "dilute"


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path} differs from generated file")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def write_xyz(path, lattice, sites):
    header = f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 pbc="T T T"'
    lines = [str(len(sites)), header]
    lines.extend(f"{label} {x:.17g} {y:.17g} {z:.17g}" for label, x, y, z in sites)
    save(path, ("\n".join(lines) + "\n").encode())


def translate(source, target, cells):
    count, info, *atoms = source.read_text().splitlines()
    lattice = info.split('Lattice="')[1].split('"')[0]
    h = [Fraction(float(x)) for x in lattice.split()]
    if len(h) != 9 or any(x for i, x in enumerate(h) if i % 4):
        raise ValueError(f"expected a diagonal cell in {source}")
    offset = [x * Fraction(n) for x, n in zip(h[::4], cells, strict=True)]
    sites = []
    for line in atoms:
        label, x, y, z, *_ = line.split()
        sites.append((label, *(float(Fraction(float(r)) - d)
                                for r, d in zip((x, y, z), offset))))
    if len(sites) != int(count):
        raise ValueError(f"atom count mismatch in {source}")
    write_xyz(target, lattice, sites)


def split_layers():
    # Two disjoint sets of dimers normal to different faces. One more
    # pair really does interact through an image of the x lattice vector.
    sites = [("Ar", x, 24 + 15*i, 30 + 15*j)
             for i, j in product(range(8), range(12)) for x in (-5.73, -1.91)]
    sites += [("Ar", 30 + 15*i, 166 + 15*j, z)
              for i, j in product(range(10), range(7)) for z in (-4.835, -1.015)]
    sites += [("Ar", x, 145, 120) for x in (317.75, 1.5)]
    write_xyz(DILUTE / "split_layers.xyz", "320 0 0 16 288 0 -10 8 256", sites)


def main():
    source = ASSETS / "models" / "orthorhombic"
    translate(source / "Ar_cluster_147.xyz", DILUTE / "edge_147.xyz", (0.5, 0.5, 0))
    translate(source / "Ar_cluster_561.xyz", DILUTE / "adjacent_561.xyz", (1, 0, 0))
    for model, tag, cells in (("FeC_set_4", "adjacent_FeC", (0, 1, 0)),
                              ("FeC_set_8", "edge_FeC", (0.5, 0, 0.5)),
                              ("ReC", "translated_ReC", (2, -1, 3))):
        source = ASSETS / "nep" / model
        target = ASSETS / "extra" / tag
        translate(source / "model.xyz", target / "model.xyz", cells)
        save(target / "nep.txt", (source / "nep.txt").read_bytes())
    split_layers()


if __name__ == "__main__":
    main()
