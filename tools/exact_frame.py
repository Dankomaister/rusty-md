#!/usr/bin/env python3
"""Independent frame checker for distant periodic images.

Pass as the reference program to target/check-frames, or run
python3 tools/exact_frame.py --primary FRAME to write a rebased XYZ frame.
The input is one extended XYZ with species and three Cartesian positions
first. Work in integers up to the final coordinate conversion for NEP_CPU,
or through image selection and the strict pair cutoff for the 90-digit
LJ and Morse sums. Use on individual states. Pair work is quadratic.
"""
from decimal import Decimal as D, localcontext
from itertools import chain, product
from math import isqrt
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return (y*w-z*v, z*u-x*w, x*v-y*u)


class Frame:
    def __init__(self, lines, cutoff=0.):
        if len(lines) < 3 or len(lines) != int(lines[0])+2:
            raise ValueError("expected one XYZ frame")
        cell = re.search('Lattice="([^"]+)"', lines[1])
        if not cell or len(cell.group(1).split()) != 9:
            raise ValueError("missing lattice")
        self.header, self.atoms = lines[:2], [s.split() for s in lines[2:]]

        # Each binary denominator divides the largest, even across subnormals.
        def ratios(fields):
            return [float(x).as_integer_ratio() for x in fields]

        h = ratios(cell.group(1).split())
        points = [ratios(row[1:4]) for row in self.atoms]
        rc, = ratios([cutoff])
        self.scale = max(d for _, d in chain([rc], h, *points))

        def grid(v):
            return [n*(self.scale//d) for n, d in v]

        self.cutoff, = grid([rc])
        h = grid(h)
        a, b, c = h[:3], h[3:6], h[6:]
        self.cols = tuple(zip(a, b, c))
        dual = (cross(b, c), cross(c, a), cross(a, b))
        det = dot(a, dual[0])
        if not det:
            raise ValueError("singular lattice")
        self.volume = abs(det)
        self.dual = dual
        self.positions, self.residuals = [], []
        for point in points:
            p = grid(point)
            # Exact integer image and fractional remainder by Cramer's rule.
            parts = [divmod(dot(p, n), det) for n in dual]
            image = [q for q, _ in parts]
            self.residuals.append([abs(r) for _, r in parts])
            local = [x-dot(image, col) for x, col in zip(p, self.cols, strict=True)]
            self.positions.append(local)

    def xyz(self):
        rows = list(self.header)
        for atom, p in zip(self.atoms, self.positions, strict=True):
            rows.append(" ".join([atom[0], *(repr(x/self.scale) for x in p), *atom[4:]]))
        return "\n".join(rows)+"\n"

    def pairs(self):
        """One representative of each unordered periodic interaction."""
        if self.cutoff <= 0:
            raise ValueError("positive cutoff required")
        square = self.cutoff**2
        # Inside the sphere, |cofactor.d|² < cutoff² * |cofactor|².
        # All products are integers. Subtract one before the integer
        # square root so the interval is inclusive and the sphere is open.
        bounds = [isqrt(square*dot(n, n)-1) for n in self.dual]
        v = self.volume
        for i, a in enumerate(self.residuals):
            for j in range(i, len(self.residuals)):
                intervals = []
                for x, y, k in zip(a, self.residuals[j], bounds, strict=True):
                    # Solve -k <= y-x + m*v <= k for integer m.
                    lo, hi = -((k+y-x)//v), (k+x-y)//v
                    if lo > hi:
                        break
                    intervals.append(range(lo, hi+1))
                else:
                    for m in product(*intervals):
                        if i == j and m <= (0, 0, 0):
                            continue
                        delta = [y-x+dot(m, col) for x, y, col in
                                 zip(self.positions[i], self.positions[j], self.cols, strict=True)]
                        r2 = dot(delta, delta)
                        if r2 == 0:
                            raise ValueError(f"periodic overlap between {i} and {j}")
                        if r2 < square:
                            yield i, j, delta, r2


def pair_reference(lines, spec):
    law, *params = spec.split(":")
    if len(params) != {"lj": 3, "morse": 4}.get(law):
        raise ValueError(f"invalid pair specification {spec}")
    strength, *shape, cutoff = [D(float(x)) for x in params]
    frame = Frame(lines, cutoff)
    with localcontext() as ctx:
        ctx.prec = 90
        energy = D(0)
        virial = [D(0)]*9
        force = [[D(0)]*3 for _ in frame.positions]
        for i, j, delta, d2 in frame.pairs():
            r2 = D(d2)/frame.scale**2
            d = [D(x)/frame.scale for x in delta]
            if law == "lj":
                sigma, = shape
                q = (sigma**2/r2)**3
                energy += 4*strength*q*(q-1)
                factor = 24*strength*q*(1-2*q)/r2
            else:
                alpha, r0 = shape
                r = r2.sqrt()
                q = (-alpha*(r-r0)).exp()
                energy += strength*q*(q-2)
                factor = 2*alpha*strength*q*(1-q)/r
            for a, x in enumerate(d):
                f = factor*x
                if i != j:
                    force[i][a] += f
                    force[j][a] -= f
                for b, y in enumerate(d):
                    virial[3*a+b] -= f*y
        return [energy, *virial, *(x for row in force for x in row)]


def reference(spec, source, output):
    lines = Path(source).read_text().splitlines()
    if spec.startswith(("lj:", "morse:")):
        values = pair_reference(lines, spec)
        Path(output).write_text(" ".join(map(str, values))+"\n")
    else:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)/"model.xyz"
            path.write_text(Frame(lines).xyz())
            program = os.environ.get("RMD_NEP_REFERENCE", "target/reference/nep_reference")
            subprocess.run([program, spec, path, output], check=True)


if __name__ == "__main__":
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
    elif len(sys.argv) == 3 and sys.argv[1] == "--primary":
        sys.stdout.write(Frame(Path(sys.argv[2]).read_text().splitlines()).xyz())
    elif len(sys.argv) == 4:
        reference(*sys.argv[1:])
    else:
        raise SystemExit("usage: exact_frame.py --primary FRAME | SPEC FRAME OUTPUT")
