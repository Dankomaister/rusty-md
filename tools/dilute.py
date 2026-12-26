"""Generate dilute Ar configurations for pair traversal and list reuse.

The sites form a grid in a tilted box. Some adjacent indices form dimers
near the LJ minimum. Also mix clusters, trimers and single atoms. Use
--sweep for the additional occupancy sweeps with ordered and shuffled
dimers and shuffled octahedra. These traversal tests can start far from
equilibrium.
"""
import argparse
from itertools import product
from math import prod, sqrt
from pathlib import Path
from random import Random


def write(name, counts, pitch, dimers, shuffle=False):
    rng = Random(45812)
    sites = []
    for point in product(*(range(n) for n in counts)):
        x, y, z = (pitch * (k + rng.uniform(0.42, 0.58)) for k in point)
        sites.append((x + 0.17*y - 0.11*z, y + 0.14*z, z))
    for i in range(dimers):
        x, y, z = sites[2*i]
        sites[2*i+1] = (x + 3.82, y, z)
    if shuffle:
        rng.shuffle(sites)
    save(name, counts, pitch, sites)


def save(name, counts, pitch, sites):
    a, b, c = (n * pitch for n in counts)
    cell = f'{a} 0 0 {0.17*b} {b} 0 {-0.11*c} {0.14*c} {c}'
    folder = Path("assets/models/dilute")
    folder.mkdir(exist_ok=True)
    file = folder / f"{name}.xyz"
    lines = [str(len(sites)), f'Lattice="{cell}" Properties=species:S:1:pos:R:3 pbc="T T T"']
    lines.extend(f"Ar {x:.15g} {y:.15g} {z:.15g}" for x, y, z in sites)
    data = "\n".join(lines)+"\n"
    if file.exists():
        if file.read_text() != data:
            raise ValueError(f"{file} differs from generated file")
    else:
        with file.open("x") as stream:
            stream.write(data)


def density_cases():
    """Match density across two input orderings, including near half occupancy."""
    for grid, percentages in [((13, 13, 6), [6, 14, 18, 22, 28]), ((11, 10, 6), [2, 10, 20, 40])]:
        for rate, order in product(percentages, ("run", "perm")):
            name = f"dimers_{prod(grid)}_{rate}_{order}"
            yield name, grid, 24.5, prod(grid)*rate//100, order == "perm"


def cluster_cases():
    """Match approximate edge counts with different cluster sizes."""
    for grid in [(10, 8, 6), (15, 10, 8), (21, 14, 10)]:
        for shape, rate in product(("duo", "oct"), [2, 8, 14, 22, 35]):
            pairs = 15 if shape == "oct" else 1
            count = max(1, prod(grid)*rate//(100*pairs))
            yield f"{shape}_{prod(grid)}_{rate}", grid, shape, count


def tilted_sites(counts, pitch, offset=(0, 0.5, 0.5)):
    sites = []
    for point in product(*(range(n) for n in counts)):
        x, y, z = ((i + t) * pitch for i, t in zip(point, offset, strict=True))
        sites.append((x + 0.17*y - 0.11*z, y + 0.14*z, z))
    return sites


def clusters(name, counts, shape, count):
    pitch = 25
    sites = tilted_sites(counts, pitch)
    s = 2.70
    offsets = [(-1.91, 0, 0), (1.91, 0, 0)]
    if shape == "oct":
        offsets = [(-s, 0, 0), (s, 0, 0), (0, -s, 0), (0, s, 0), (0, 0, -s), (0, 0, s)]
    for first in range(0, count*len(offsets), len(offsets)):
        center = sites[first]
        for j, d in enumerate(offsets):
            sites[first+j] = tuple(x + r for x, r in zip(center, d))
    Random(40232).shuffle(sites)
    save(name, counts, pitch, sites)


def mixtures(name, counts, trimers, dimers):
    # Equilateral trimers, dimers and isolated sites. Straddle the x
    # boundary and shuffle the atom order before forming the half list.
    pitch = 25
    sites = tilted_sites(counts, pitch)
    first = 0
    side = 3.82
    for group in range(trimers + dimers):
        x, y, z = sites[first]
        sites[first] = (x - 0.5*side, y, z)
        sites[first+1] = (x + 0.5*side, y, z)
        first += 2
        if group < trimers:
            sites[first] = (x, y + sqrt(3)*0.5*side, z)
            first += 1
    Random(18631).shuffle(sites)
    save(name, counts, pitch, sites)


def cuboids(name, counts, cubes, octahedra):
    # A compact FCC cluster shares the box with octahedral clusters
    # and many isolated atoms. Clusters can straddle the y boundary.
    pitch = 31
    sites = tilted_sites(counts, pitch, (0.5, 0, 0.5))
    s = 5.385 / 2
    crystal = [tuple(s*(x-n+0.5) for x, n in zip(point, cubes))
               for point in product(*(range(2*n) for n in cubes)) if sum(point) % 2 == 0]
    octahedron = [(-s, 0, 0), (s, 0, 0), (0, -s, 0), (0, s, 0), (0, 0, -s), (0, 0, s)]
    first = 0
    for group in [crystal] + [octahedron]*octahedra:
        center = sites[first]
        for offset in group:
            sites[first] = tuple(x + r for x, r in zip(center, offset))
            first += 1
    Random(58123).shuffle(sites)
    save(name, counts, pitch, sites)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true", help="generate only the two occupancy suites")
    if parser.parse_args().sweep:
        for case in density_cases():
            write(*case)
        for case in cluster_cases():
            clusters(*case)
        return
    write("separated", (10, 8, 6), 36., 0)
    write("layers", (15, 10, 8), 26., 120)
    write("shuffled", (15, 10, 8), 26., 120, True)
    write("encounters", (9, 9, 8), 12.7, 0)
    write("few", (23, 10, 5), 27., 2)
    write("vapor", (11, 13, 5), 18., 0)
    write("slab", (43, 11, 3), 20., 119)
    write("sprinkle", (11, 16, 10), 22., 29, True)
    write("band", (12, 11, 10), 23., 170)
    write("approach", (15, 9, 7), 13.5, 0, True)
    write("staggered", (11, 7, 6), 23., 151, True)
    write("ordered", (15, 13, 8), 23., 690)
    clusters("crossing", (18, 14, 12), "duo", 823)
    mixtures("triangles", (12, 10, 6), 78, 29)
    mixtures("trimers", (14, 12, 8), 230, 0)
    mixtures("trios", (18, 15, 10), 420, 400)
    mixtures("moving", (10, 9, 7), 20, 210)
    cuboids("caged", (18, 14, 10), (2, 3, 2), 8)
    cuboids("crystal", (18, 12, 10), (3, 2, 3), 16)


if __name__ == "__main__":
    main()
