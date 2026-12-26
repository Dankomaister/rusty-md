"""Check the Cartesian LAMMPS frame helper with exhaustive Decimal sums.

Run python3 tools/check_lammps.py after building the fixture version of LAMMPS.
"""
from decimal import Decimal as D, localcontext
from itertools import product
from pathlib import Path
import math
import tempfile

from exact_frame import Frame, pair_reference
from lammps_frame import evaluate, row


def direct(lattice, points, spec):
    """Sum ordered pairs over an independent cube of translations."""
    kind, *params = spec.split(":")
    strength, *shape, rc = [D(float(x)) for x in params]
    cell = [tuple(map(D, v)) for v in lattice]
    xyz = [tuple(map(D, v)) for v in points]
    # For |m|_inf = k, at least one translation component has magnitude
    # >= k * margin, by diagonal dominance of the transposed cell.
    margin = min(abs(col[i]) - sum(abs(x) for j, x in enumerate(col) if j != i)
                 for i, col in enumerate(zip(*cell)))
    span = max(max(col) - min(col) for col in zip(*xyz))
    assert margin > 0
    limit = math.ceil((span + rc) / margin)
    energy = D(0)
    virial = [D(0)] * 9
    force = [[D(0)] * 3 for _ in xyz]
    count = 0
    for m in product(range(-limit, limit + 1), repeat=3):
        h = [sum(i*x for i, x in zip(m, col)) for col in zip(*cell)]
        for i, j in product(range(len(xyz)), repeat=2):
            if i == j and not any(m):
                continue
            d = [v + t - u for u, v, t in zip(xyz[i], xyz[j], h)]
            r2 = sum(t*t for t in d)
            if r2 >= rc*rc:
                continue
            count += 1
            r = r2.sqrt()
            if kind == "lj":
                s = shape[0] / r
                e = 4 * strength * (s**12 - s**6)
                f = 24 * strength * (s**6 - 2*s**12) / r2
            else:
                alpha, r0 = shape
                z = (alpha * (r0 - r)).exp()
                e = strength * (z*z - 2*z)
                f = 2 * strength * alpha * (z - z*z) / r
            energy += e / 2
            for a, v in enumerate(d):
                force[i][a] += f * v
                for b, w in enumerate(d):
                    virial[3*a+b] -= f * v * w / 2
    return count, [energy, *virial, *(x for v in force for x in v)]


def sheared(cell, points):
    # Unimodular change of basis and distinct translations for the two
    # sites. The eighth-angstrom grid here is still exact at this scale.
    a, b, c = cell
    h = [x-7*y+4*z for x, y, z in zip(a, b, c)]
    h += [y-2*z for y, z in zip(b, c)]
    h += list(c)
    lines = ["2", 'Lattice="' + row(*h).strip() + '"']
    for i, p in enumerate(points):
        q = [w + 2**40*(x-3*y+i*z) for w, x, y, z in zip(p, a, b, c)]
        lines.append("Ar " + row(*q))
    return lines


def check_boundaries():
    # The legs and hypotenuse are exact integer multiples of powers of two.
    # Moving one coordinate by a single representable step crosses the sphere.
    for scale in (1000000002, 1000000018):
        k = scale / 1073741824
        for direction in (0., 3*k, math.inf):
            x = math.nextafter(3*k, direction)
            lines = ["2", 'Lattice="24 0 0 0 20 0 0 0 20"', "Ar 0 0 0", f"Ar {x} {4*k} 0"]
            for spec in (f"lj:1:3:{5*k}", f"morse:1:1:3:{5*k}"):
                assert any(pair_reference(lines, spec)) == (direction == 0.)
    for x in (math.nextafter(31., 0.), 31., math.nextafter(31., math.inf)):
        lines = ["2", 'Lattice="10.1 0 0 0 20 0 0 0 20"', f"Ar {x} 0 0", "Ar 10.8 0 0"]
        try:
            pairs = list(Frame(lines, 4.).pairs())
        except ValueError as exc:
            assert x == 31. and "overlap" in str(exc)
        else:
            assert x != 31. and len(pairs) == 1


def main():
    check_boundaries()
    cells = [
        [(4.25, 0., 0.), (0., 4.5, 0.), (0., 0., 5.)],
        [(4.25, -0.5, 0.125), (0.25, 4.75, -0.375), (0., 0.125, 5.)],
        [(-4.25, -0.5, 0.125), (0.25, 4.75, -0.375), (0., 0.125, 5.)],
    ]
    n = 0
    peak = 0.
    for cell in cells:
        for shift in [(0., 0., 0.), (262144., -196608., 131072.)]:
            # Include a non-primary translation of the second atom,
            # short axes with self images and a large common offset.
            points = [shift, tuple(x+y+z for x, y, z in
                                   zip(shift, cell[1], (1.875, 1.625, 2.25)))]
            frame = ["2", 'Lattice="' + row(*sum(cell, ())).strip() + '"']
            frame.extend("Ar " + row(*point) for point in points)
            for spec in ["lj:0.01032:3.405:8.31", "morse:0.0108:1.55:3.8:8.31"]:
                with localcontext() as ctx, tempfile.TemporaryDirectory() as work:
                    ctx.prec = 70
                    pairs, ref = direct(cell, points, spec)
                    got = evaluate(spec, frame, Path(work))
                    for variant in (frame, sheared(cell, points)):
                        sphere = Frame(variant, spec.split(":")[-1])
                        assert pairs == 2*sum(1 for _ in sphere.pairs())
                        for x, y in zip(pair_reference(variant, spec), ref, strict=True):
                            # Compare the 90-digit half sum with the 70-digit
                            # ordered cube sum, leaving ten digits for cancellation.
                            assert abs(x-y) <= D("1e-60")*(1+abs(y))
                assert pairs > 50 and pairs % 2 == 0
                for i, (x, y) in enumerate(zip(got, ref, strict=True)):
                    tol = 5e-13 if i < 10 else 2e-13
                    error = abs(x - float(y))
                    if not error <= tol * (1 + abs(float(y))):
                        raise AssertionError((cell, shift, spec, i, x, y))
                    peak = max(peak, error)
                n += 1
    print(f"{n} LAMMPS frames passed, largest absolute error {peak:.3e}")


if __name__ == "__main__":
    main()
