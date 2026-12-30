"""Cross-check CLI histograms against exact rational shell assignments."""

import argparse
from bisect import bisect_right
from fractions import Fraction
from itertools import combinations, product
from math import comb, inf, isclose, nextafter, pi
from pathlib import Path
from random import Random
from subprocess import check_output
from tempfile import TemporaryDirectory


SHELLS = [(68, 7.), (240, 9.5), (87, 5.25), (251, 1.6), (23, 3.8), (77, 3.5)]


def translate(cell, p, shift):
    return [p[a] + sum(row[a]*n for row, n in zip(cell, shift)) for a in range(3)]


def distances(cell, points):
    # Lower triangular cells. Bound integer offsets starting with z, including
    # every possible contribution of the skew terms to y and then x.
    radius = max(Fraction(r) for _, r in SHELLS)
    for p, q in combinations(points, 2):
        delta = [x-y for x, y in zip(p, q)]
        bound = [0]*3
        for i in reversed(range(3)):
            limit = radius + abs(delta[i]) + sum(abs(cell[j][i])*bound[j] for j in range(i+1, 3))
            bound[i] = limit // abs(cell[i][i])
        for shift in product(*(range(-n, n+1) for n in bound)):
            yield sum(d*d for d in translate(cell, delta, shift))


def reference(cell, points):
    volume = abs(cell[0][0]*cell[1][1]*cell[2][2])
    pairs = comb(len(points), 2)
    squared = list(distances(cell, points))
    for bins, cutoff in SHELLS:
        edges = [(Fraction(cutoff)*j/bins)**2 for j in range(bins+1)]
        counts = [0]*(bins+1)
        for d2 in squared:
            counts[bisect_right(edges, d2)-1] += 1
        for j, n in enumerate(counts[:-1]):
            shell = 4*pi/3 * (cutoff/bins)**3 * ((j+1)**3 - j**3)
            yield n*volume/(pairs*shell)


def inputs(directory, rng, size, tilt, hand, jump, side, packets):
    cell = [[size+2, 0, 0], [tilt, size+1, 0], [tilt, -tilt, size*hand]]
    edge = nextafter(5.25, side*inf) if side else 5.25
    original = [[0, 0, 0], [edge, 0., 0.], [0, 2.1, 2.8],
                [3.15, 4.2, size+1.], [2.25, 3., 0.], [.75, 1.25, 2.]]
    if packets:
        # Exercise SIMD lanes, repeated shell hits, an incomplete packet
        # and a boundary at the end of the second group of eight.
        original += [[0.125*i, 1.25, 1.75] for i in range(1, 11)]
        original += [[0., edge, 0.]]
    shifts = [[0]*3] + [[rng.randint(-jump, jump) for _ in range(3)] for _ in original[1:]]
    positions = [translate(cell, p, n) for p, n in zip(original, shifts)]
    with (directory / "cell.xyz").open("w") as file:
        lattice = " ".join(str(x) for row in cell for x in row)
        print(len(positions), file=file)
        print(f'Lattice="{lattice}"', file=file)
        for p in positions:
            print("Ar", *p, file=file)
    # The translated binary64 inputs may have lost low bits. Undo each
    # known translation exactly from those inputs before enumerating images.
    reduced = [translate(cell, list(map(Fraction, p)), [-k for k in n])
               for p, n in zip(positions, shifts)]
    return list(reference(cell, reduced))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--backend", required=True, nargs="+", choices=["portable", "avx512", "cuda"])
    parser.add_argument("--devices", help="CUDA device list, e.g. 0 or 0,1")
    parser.add_argument("--packets", action="store_true")
    args = parser.parse_args()
    if args.devices and "cuda" not in args.backend:
        parser.error("--devices requires --backend cuda")
    rng = Random(8823)
    body = "".join(f"compute rdf bins {b} cutoff {r} A as g{k}\noutput result g{k}\n"
                   for k, (b, r) in enumerate(SHELLS))
    counts = runs = 0
    with TemporaryDirectory() as work:
        path = Path(work) / "check.rmd"
        for size, (tilt, hand), jump in product([7, 15, 32, 85], [(0, 1), (3, -1), (2, 1)], [0, 2**20]):
            for side in (-1, 0, 1):
                expected = inputs(path.parent, rng, size, tilt, hand, jump, side, args.packets)
                for radius, backend in product([1, 7, 10], args.backend):
                    path.write_text("system cell.xyz\n"
                                    f"potential lj epsilon 0 eV sigma 1 A cutoff {radius} A\n" + body)
                    target = (["--devices", args.devices or "0"] if backend == "cuda"
                              else ["--workers", "4"])
                    cmd = [args.binary.resolve(), "--backend", backend, *target, path]
                    result = check_output(cmd, text=True)
                    rows = zip(result.splitlines(), expected, strict=True)
                    for row, value in rows:
                        actual = float(row.split()[-1])
                        if not isclose(actual, value, rel_tol=1e-12):
                            case = (size, tilt, hand, jump, side, radius, backend)
                            raise ValueError(f"{case} expected {value}, got {row}")
                        counts += 1
                    runs += 1
    print(f"{counts} bins from {runs} runs matched exact shell assignments")


if __name__ == "__main__":
    main()
