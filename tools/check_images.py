"""Cross-check nearest periodic images with exact integer lattice searches.

Run from the repository root with Python 3.10 or later. This exercises the
public Cell API shared by the spatial search and insertion predicates.
"""
import argparse
from fractions import Fraction
from itertools import product
import math
import os
from pathlib import Path
from random import Random
from subprocess import check_output, run
from tempfile import TemporaryDirectory

from check_exact import build


def diagonal():
    rng = Random(352)
    for h in (10.1, -3.1, 1., 9.9, -12.37, 127.8, 2.**-90, -1.442, 45.02183):
        for i in [0, 1, 2, 127, 3590, 1234567, 10**10, 10**12, 10**14, 10**15, 2*10**15, 4*10**15]:
            for sign in (-1, 1):
                mid = sign * h * (i + .5)
                for b in (math.nextafter(mid, -math.inf), mid, math.nextafter(mid, math.inf)):
                    for a in [0., 1e-30*h, -1e-30*h, -.00002*h, rng.uniform(-h, h)]:
                        yield h, 13., 14., a, b
    for _ in range(6000):
        h = rng.uniform(-15, 15)
        a = h * rng.uniform(-1e10, 1e10)
        span = 4_400_000_000_000_000
        b = a + (rng.randint(-span, span) + .5)*h
        yield h, rng.uniform(1, 10), rng.uniform(1, 10), a, b


def check_axis(exe):
    cases = list(diagonal())
    lines = [f"{h} 0 0 0 {y} 0 0 0 {z} {a} 0 0 {b} 0 0\n" for h, y, z, a, b in cases]
    answers = check_output([exe, "--nearest"], input="".join(lines), text=True)
    for case, answer in zip(cases, answers.splitlines(), strict=True):
        h, _, _, a, b = case
        d = Fraction(b) - Fraction(a)
        r = d - round(d / Fraction(h)) * Fraction(h)
        x, y, z = map(float, answer.split())
        if y or z or (x != float(r) and not (2*abs(r) == abs(Fraction(h)) and x == -float(r))):
            raise AssertionError((case, answer, r))
    print(len(cases), "diagonal images matched.")


def tilted():
    rng = Random(58273)
    for i in range(12000):
        h = [[rng.choice([-1, 1])*rng.uniform(10., 12.) if j == k else rng.uniform(-1.2, 1.2)
              for k in range(3)] for j in range(3)]
        high = [0, 0, 0, 10, 10**5, 10**10, 10**12][i % 7]
        n = [rng.randint(-high, high) for _ in range(3)]
        if i % 3 == 0:
            q = [rng.uniform(-.5, .5) for _ in range(3)]
        elif i % 3 == 1:
            q = [0., 0., 0.]
            q[i // 3 % 3] = rng.choice([-.5, .5])
        else:
            q = [rng.choice([-.5, .5, 0.]) for _ in range(3)]
        a = [rng.choice([0., math.ldexp(rng.uniform(-1, 1), -70), rng.uniform(-20, 20)])
             for _ in range(3)]
        b = [math.fsum([a[k]] + [(n[j]+q[j])*h[j][k] for j in range(3)]) for k in range(3)]
        if i % 2:
            b[i % 3] = math.nextafter(b[i % 3], rng.choice([math.inf, -math.inf]))
        yield sum(h, []) + a + b, n


def nearest(case, n):
    # Represent all 15 coordinates as integers over one power of two.
    ratios = [x.as_integer_ratio() for x in case]
    den = max(d for _, d in ratios)
    data = [num * (den // d) for num, d in ratios]
    u, v, w = data[:3], data[3:6], data[6:9]
    d = [data[12+k] - data[9+k] - n[0]*u[k] - n[1]*v[k] - n[2]*w[k] for k in range(3)]
    # The smallest singular value is at least 10 - 2*1.2 > 7. A competing
    # lattice vector must be at most twice as long as d by the triangle
    # inequality. Enumerate the resulting integer cube including all ties.
    best = sum(x*x for x in d)
    bound = math.isqrt(4*best) // (7*den)
    answers = set()
    for i, j, k in product(range(-bound, bound+1), repeat=3):
        y = tuple(d[m] + i*u[m] + j*v[m] + k*w[m] for m in range(3))
        size = sum(t*t for t in y)
        if size < best:
            best = size
            answers.clear()
        if size == best:
            answers.add(tuple(t/den for t in y))
    return answers


def check_tilted(exe):
    cases = list(tilted())
    lines = [" ".join(map(str, case)) + "\n" for case, _ in cases]
    observations = check_output([exe, "--nearest"], input="".join(lines), text=True)
    ties = 0
    for (case, n), answer in zip(cases, observations.splitlines(), strict=True):
        valid = nearest(case, n)
        ties += len(valid) > 1
        if tuple(map(float, answer.split())) not in valid:
            raise AssertionError((case, n, answer, valid))
    print(len(cases), "tilted images matched, including", ties, "ties.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default=os.environ.get("RMD_CUDA_REQUIRED"),
                        help="require the CUDA release library and listed devices")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        binary = Path(work) / "check-images"
        if args.devices is not None:
            os.environ["RMD_CUDA_REQUIRED"] = args.devices
            run(["tools/cuda-driver.sh", "tools/check_exact.rs", binary], check=True)
        else:
            build(binary)
        check_axis(binary)
        check_tilted(binary)
