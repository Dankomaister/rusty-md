#!/usr/bin/env python3
"""Independent 68-digit energy differences for GaAs and Gr/hBN contacts.

Use as a reference program for tools/check_frames.rs (MODEL XYZ OUTPUT).
Set RMD_FD_JOBS to use more than one Python process. To check just the
disputed components pass --logs followed by the stderr files produced
with RMD_SAVE_FAILED=1. Use --model with --logs for fits other than GaAs.
Neither mode calls Rust or C++ for the physics.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D, localcontext
from functools import lru_cache, partial
import hashlib
from itertools import combinations_with_replacement
import os
from pathlib import Path
import re
import sys

from check_precision import MODEL as GAAS_MODEL

FLAKE_MODEL = "cce00ea8e9d893fb0d3248d7cd2b20ba57752a811264ce859cab173aa80d22ab"

PI = D("3.1415926535897932384626433832795028841971693993751058209749445923078164062862")


def binary(value):
    return D.from_float(float(value))


def cosine(x):
    # The only arguments are in [0, pi].
    total = term = D(1)
    for k in range(2, 200, 2):
        term *= -x * x / (k * (k - 1))
        if total + term == total:
            return total
        total += term
    raise ArithmeticError("cosine failed to converge")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def read_model(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() not in (GAAS_MODEL, FLAKE_MODEL):
        raise ValueError("expected the pinned GaAs or Gr/hBN fit")
    header = path.read_text().splitlines()
    _, _, *elements = header[0].split()
    n = len(elements)
    # Both fits include the 222 cubic with the angular cutoff at most
    # the radial cutoff. Gr/hBN has different radii.
    cutoff, angular = map(binary, header[1].split()[1:3])
    nr, na = (1 + int(t) for t in header[2].split()[1:])
    br, ba = (1 + int(t) for t in header[3].split()[1:])
    l = int(header[4].split()[1])
    dim = nr + na * (l + 1)
    width = int(header[5].split()[1])
    params = iter(map(binary, " ".join(header[6:]).split()))

    def take(size):
        return [next(params) for _ in range(size)]

    networks = [([take(dim) for _ in range(width)], take(width), take(width))
                for _ in elements]
    offset = next(params)
    projections = [[take(n * n) for _ in range(size)] for size in [br] * nr + [ba] * na]
    scales = take(dim)
    if next(params, None) is not None:
        raise ValueError("unused fit coefficients")

    def basis_at(t):
        x = 2 * (1 - t) ** 2 - 1
        poly = [D(1), x]
        for _ in range(2, max(br, ba)):
            poly.append(2 * x * poly[-1] - poly[-2])
        scale = (1 + cosine(PI * t)) / 4
        return [(1 + a) * scale for a in poly]

    def site(species, neighbors):
        q = [D(0)] * dim
        bonds = []
        for other, d in neighbors:
            r = dot(d, d).sqrt()
            if r >= cutoff:
                continue
            pair = species * n + other
            radial = basis_at(r / cutoff)
            for i, channel in enumerate(projections[:nr]):
                q[i] += sum(radial[k] * row[pair] for k, row in enumerate(channel))
            if r < angular:
                basis = radial if angular == cutoff else basis_at(r / angular)
                g = [sum(basis[k] * row[pair] for k, row in enumerate(channel))
                     for channel in projections[nr:]]
                bonds.append(([v / r for v in d], g))

        # Addition theorem. Form each band power without storing harmonics.
        for left, right in combinations_with_replacement(range(len(bonds)), 2):
            u, a = bonds[left]
            v, b = bonds[right]
            c = dot(u, v)
            multiplicity = 1 if left == right else 2
            weights = [x * y * multiplicity for x, y in zip(a, b, strict=True)]
            prev, p = D(0), D(1)
            for k in range(1, l + 1):
                prev, p = p, ((2 * k - 1) * c * p - (k - 1) * prev) / k
                factor = p * (2 * k + 1) / (4 * PI)
                for j, w in enumerate(weights):
                    q[nr + (k - 1) * na + j] += w * factor

        # Q = sum g(3 u u^T - I). On a unit z bond det(Q) = 2.
        # The axial harmonic contraction is -(2/35)^0.5 (5/(4 pi))^1.5.
        factor = -(D(2) / 35 * (5 / (4 * PI)) ** 3).sqrt() / 2
        for j in range(na):
            xx, xy, xz, yy, yz, zz = (
                sum((3 * u[a] * u[b] - int(a == b)) * g[j] for u, g in bonds)
                for a, b in combinations_with_replacement(range(3), 2)
            )
            det = xx * yy * zz + 2 * xy * xz * yz - xx * yz**2 - yy * xz**2 - zz * xy**2
            q[nr + l * na + j] = factor * det

        weights, biases, outputs = networks[species]
        inputs = [x * s for x, s in zip(q, scales, strict=True)]
        energy = -offset
        for w, b, y in zip(weights, biases, outputs, strict=True):
            z = (2 * (dot(w, inputs) - b)).exp()
            energy += y * (z - 1) / (z + 1)
        return energy

    return elements, cutoff, site


@lru_cache(maxsize=1)
def setup(fit, path):
    elements, radius, site = read_model(fit)
    lines = path.read_text().splitlines()
    lattice = re.search(r'Lattice="([^"]+)"', lines[1])
    if not lattice:
        raise ValueError("missing XYZ lattice")
    cell = list(map(binary, lattice.group(1).split()))
    if (len(cell) != 9 or not all(x.is_finite() for x in cell)
            or any(x for j, x in enumerate(cell) if j % 4)):
        raise ValueError("expected a diagonal box")
    fields = [line.split() for line in lines[2:]]
    if len(fields) != int(lines[0]) or not fields:
        raise ValueError("wrong number of atoms")
    kinds = [elements.index(r[0]) for r in fields]
    base = [list(map(binary, row[1:4])) for row in fields]
    if any(len(v) != 3 or not all(x.is_finite() for x in v) for v in base):
        raise ValueError("expected three finite coordinates per atom")
    steps = D("1e-14"), D("1e-18")
    # Every perturbed distance is at least (1-h)r-h, with h the larger
    # increment. The boxes here have at most one candidate per pair,
    # including for affine strain. Check the actual cutoff anew in site().
    bound = (radius + steps[0]) / (1 - steps[0])
    lengths = cell[::4]
    if min(lengths) <= 2 * bound:
        raise ValueError("expected a unique nearest image inside the search radius")
    bound2 = bound * bound
    rows = [[] for _ in base]
    for i, u in enumerate(base):
        for j in range(i):
            d = [a - b for a, b in zip(u, base[j], strict=True)]
            d = [x - round(x / size) * size for x, size in zip(d, lengths, strict=True)]
            if dot(d, d) <= bound2:
                rows[j].append((i, d))
                rows[i].append((j, [-x for x in d]))
    return site, kinds, steps, rows


def evaluate(fit, path, component):
    with localcontext() as context:
        context.prec = 68
        return difference(*setup(fit, path), component)


def difference(site, kinds, steps, rows, component):
    if not 0 <= component < 10 + 3 * len(rows):
        raise ValueError("invalid component")
    strain = 0 < component < 10
    i, j = divmod(component - (1 if strain else 10), 3)

    def energy(delta):
        # For a force only the moved site and its neighbors can change.
        centers = range(len(rows)) if component < 10 else [i] + [t for t, _ in rows[i]]
        total = D(0)
        for k in centers:
            neighbors = []
            for t, bond in rows[k]:
                d = bond.copy()
                if strain:
                    d[j] += delta * d[i]  # Strain includes the lattice shift.
                elif component:
                    d[j] += delta * ((t == i) - (k == i))
                neighbors.append((kinds[t], d))
            total += site(kinds[k], neighbors)
        return total

    if component == 0:
        return energy(0), D(0)
    coarse, fine = [(energy(-h) - energy(h)) / (2 * h) for h in steps]
    if abs(coarse - fine) > D("1e-15") * (1 + abs(fine)):
        raise ArithmeticError(f"unconverged differences {coarse} {fine}")
    return fine, abs(coarse - fine)


def frame(fit, path, output):
    with path.open() as stream:
        n = 10 + 3 * int(stream.readline())
    if n < 13:
        raise ValueError("empty frame")
    jobs = int(os.environ.get("RMD_FD_JOBS", "1"))
    evaluate_one = partial(evaluate, fit, path)
    if jobs == 1:
        results = list(map(evaluate_one, range(n)))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(evaluate_one, range(n)))
    values, changes = zip(*results)
    print(path, n, "components, maximum difference between increments", f"{max(changes):.4e}",
          file=sys.stderr)
    output.write_text("\n".join(map(str, values)) + "\n")


def check(logs, fit):
    cases = defaultdict(list)
    for path in logs:
        for line in path.read_text().splitlines():
            if line.startswith("mismatch "):
                match = re.fullmatch(r"mismatch (.+) step (\d+) component (\d+) "
                                     r"computed (\S+) reference (\S+) limit (\S+)", line)
                if not match:
                    raise ValueError(f"unrecognized mismatch in {path}")
                snapshot, step, component, rust, stock, _ = match.groups()
                cases[Path(snapshot)].append((step, int(component), binary(rust), binary(stock)))
    if not cases:
        raise ValueError("no diagnostic frames found")
    for path, observations in cases.items():
        for step, k, rust, stock in observations:
            value, change = evaluate(fit, path, k)
            limit = D("1e-8" if k < 10 else "1e-9") + D("1e-10") * abs(value)
            x, y = abs(rust - value) / limit, abs(stock - value) / limit
            print(path.name, step, k, f"derivative={value:.18e} refinement={change:.3e}",
                  f"Rust/limit={x:.5e} reference/limit={y:.5e}", flush=True)
            if x > 1:
                raise ArithmeticError("discrepancy with independent energy difference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", action="store_true", help="inspect failed-frame logs")
    parser.add_argument("--model", type=Path, help="fit used to produce --logs (default GaAs)")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    if args.logs:
        check(args.paths, args.model or Path("assets/extra/GaAs/nep.txt"))
    elif len(args.paths) == 3 and args.model is None:
        frame(*args.paths)
    else:
        parser.error("supply MODEL XYZ OUTPUT or --logs LOG ...")
