"""Cross-check the binary64 predicates and final rounding with Python integers.

Run from the repository root. Tests the arithmetic module directly. Some inputs
are far outside the physical cell limits of the public trajectory interface.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from random import Random
import struct
import subprocess
import tempfile


UNIT = 1 << 1074
TINY = math.ulp(0.)
ZERO = (0., 0., 0.)


def integer(x):
    numerator, denominator = x.as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


def rounded(x):
    try:
        return x / UNIT
    except OverflowError:
        return -math.inf if x < 0 else math.inf


def generate(rng, trial):
    def finite():
        while True:
            x, = struct.unpack('<d', rng.randbytes(8))
            if math.isfinite(x):
                return x

    def vector():
        return tuple(finite() for _ in range(3))

    def image():
        return rng.randrange(-(1 << 53) + 1, 1 << 53)

    direction = (0, 1, -1)[(trial // 6) % 3]
    side = math.copysign(math.inf, direction)
    kind = trial % 6
    m = image()
    if kind == 0:
        return (vector(), vector(), (m, image(), image()),
                (vector(), vector(), vector()), abs(finite()), abs(finite()))
    if kind == 1:
        # Exact coincidence or the smallest possible residual, even after
        # individual products outside the representable range of a double.
        b, lattice = vector(), vector()
        return ((direction * TINY, 0., 0.), b, (-1, m, -m), (b, lattice, lattice), 0., 0.)
    if kind == 2:
        # Add a rounding bit and vary the sticky bit of a positive or
        # negative sum. Both even and odd low bits are exercised.
        q = math.ldexp(1., rng.randint(-1021, 1023))
        half = math.ldexp(q, -53)
        if rng.getrandbits(1):
            q = math.nextafter(q, math.inf)
        sign = rng.choice((-1, 1))
        h = ((sign * direction * TINY, 0., 0.), ZERO, ZERO)
        return ((-sign * half, 0., 0.), (sign * q, 0., 0.), (1, 0, 0), h, q, half)

    # Exact Pythagorean triangles, with products chosen to stay finite.
    q = math.ldexp(rng.randrange(1, 1 << 30), rng.randint(-1074, 989))
    x = 3 * q
    a = (math.nextafter(x, side) if direction else x, 4 * q, 0.)
    if kind == 3:
        t = math.ldexp(1., rng.randint(-1074, 970))
        return (a, (m * t, 0., 0.), (-m, 0, 0), ((t, 0., 0.), ZERO, ZERO), 4 * q, q)
    if kind == 4:
        return a, ZERO, ZERO, (ZERO, ZERO, ZERO), q, 10 * q
    skin = abs(finite())
    if direction == 0:
        skin = 0.
    return a, ZERO, ZERO, (ZERO, ZERO, ZERO), 5 * q, skin


def translated(rng, trial):
    """Cancel one, two or three lattice products at a controlled bit width."""
    # A product with b image bits and a shift s spans up to 53 + b + s
    # bits. Straddle the 124-bit magnitude limit and the normal range
    # for the common power of two, as well as trying shorter products.
    b = rng.randint(1, 53)
    span = rng.choice((70, 71, 72, rng.randint(b, 71))) - b
    e = rng.choice((-1022, -971, -970, -969, rng.randint(-1022, 947)))

    def signed(n):
        return n if rng.getrandbits(1) else -n

    def entry(offset):
        n = signed(rng.randrange(1 << 52, 1 << 53))
        return math.ldexp(n, e + offset - 52)

    m = tuple(signed(rng.randrange(1 << (b - 1), 1 << b)) for _ in range(3))
    k = trial % 3 + 1
    rows = [[entry(offset) for _ in range(3)]
            for offset in (span, 0, rng.randint(0, span))]
    for column in range(3):
        # Rotate the subset of nonzero products independently by column.
        for i in range(k, 3):
            rows[(column + i) % 3][column] = 0.
    shift = [sum(n * integer(x) for n, x in zip(m, col)) for col in zip(*rows)]
    p = tuple(rounded(-x) for x in shift)
    assert all(map(math.isfinite, p))
    # Include a second point displaced by the *rounded* residual. This
    # makes many of the exact displacement comparisons ties or near ties.
    residual = tuple(rounded(integer(x) + s) for x, s in zip(p, shift))
    return residual, p, m, rows, 0., 0.


def batched_translation(rng, trial):
    """Reuse the lattice scale, varying signs, cancellation and exponent gaps."""
    high = rng.choice((-962, -961, 0, 943, rng.randint(-962, 943)))

    def signed(x):
        return x if rng.getrandbits(1) else -x

    def entry(e):
        return math.ldexp(signed(rng.randrange(1 << 52, 1 << 53)), e - 52)

    h = [[entry(high - rng.randrange(9)) for _ in range(3)] for _ in range(3)]
    h[0][0] = entry(high)
    if trial % 5 == 0:
        h[1][0] = 0.
        h[2][1] = -0.
    if trial % 7 == 0:
        h[0][1] = entry(high - 9)
    b = rng.choice((1, 2, 52, 53, rng.randint(1, 53)))
    m = tuple(signed(rng.randrange(1 << b)) for _ in range(3))
    shift = [sum(n * integer(x) for n, x in zip(m, col)) for col in zip(*h)]
    p = []
    for q in shift:
        x = rounded(-q)
        if trial % 3 == 0:
            x = entry(high + rng.choice((-9, -8, 2, 16, 63, 64)))
        elif trial % 3 == 1:
            x = math.nextafter(x, signed(math.inf))
        p.append(x)
    residual = tuple(rounded(integer(x) + s) for x, s in zip(p, shift))
    return residual, p, m, h, 0., 0.


def translated_bond(rng, trial):
    """Short physical bonds after cancellation of up to three lattice products."""
    scale = math.ldexp(1., rng.randint(-470, 450))
    diagonal = trial % 2 == 0
    length = rng.choice((1, 1, 1, 3, 5, 8, 27, (1 << rng.randrange(1, 45)) - 1))
    image = tuple(rng.randint(-length, length) for _ in range(3))
    if not any(image):
        image = (1, 0, 0)

    def signed(x):
        return x if rng.getrandbits(1) else -x

    def element(i, j):
        if i == j:
            return signed(scale * rng.uniform(1., 1.5))
        return 0. if diagonal else scale * rng.uniform(-0.15, 0.15)

    h = [[element(i, j) for j in range(3)] for i in range(3)]
    p = [scale * rng.uniform(-.08, .08) for _ in range(3)]
    if trial % 7 == 0:
        p[1] = math.ldexp(p[1], -rng.choice((35, 36, 37, 38, 39, 40, 41, 42, 43, 61)))
    if trial % 5 == 0:
        p[2] = 0.
    q = []
    for col in zip(*h):
        offset = sum(n * integer(x) for n, x in zip(image, col))
        q.append(rounded(integer(scale * rng.uniform(-.08, .08)) - offset))
    return p, q, image, h, scale * (.0625 if trial % 11 == 0 else .375), 0.


def force_screen(rng, trial, *, tilted=False):
    """Single-period shifts, including the limits of the bounded CUDA screen."""
    cutoff = rng.choice((.125, 128., rng.uniform(.125, 128.)))
    widths = [rng.choice((-1, 1)) * rng.uniform(2.01, 4.) * cutoff for _ in range(3)]
    h = [[width if i == j else 0. for i in range(3)] for j, width in enumerate(widths)]
    image = [rng.randint(-1, 1) for _ in range(3)]
    a = [rng.uniform(-.45, .45) * x for x in widths]
    d = [rng.uniform(-.75, .75) * cutoff for _ in range(3)]
    if trial % 2:
        # Probe both sides of the physical cutoff and of the two guard bands.
        center = rng.choice((cutoff, 1e-4, math.sqrt(cutoff**2 + rng.choice((-1, 1)) * 1e-8)))
        d = [rng.choice((center, math.nextafter(center, 0.), math.nextafter(center, math.inf))),
             0., 0.]
    if tilted:
        # A sum of two or three columns of the lattice usually needs a
        # residual. The integer oracle below uses all the original terms.
        for i in range(3):
            for j in range(i):
                h[i][j] = rng.uniform(-.45, .45) * cutoff
        shift = [math.fsum(n * row[k] for n, row in zip(image, h)) for k in range(3)]
    else:
        shift = [n * width for n, width in zip(image, widths)]
    b = [x - delta + dx for x, delta, dx in zip(a, shift, d)]
    return a, b, image, h, cutoff, 0.


def tilted_screen(rng, trial):
    return force_screen(rng, trial, tilted=True)


def oracle(a, b, images, lattice, cutoff, skin):
    d = [integer(y) - integer(x) for x, y in zip(a, b)]
    exceeds = 4 * sum(x*x for x in d) > integer(skin)**2
    for m, row in zip(images, lattice):
        for i, x in enumerate(row):
            d[i] += int(m) * integer(x)
    residual = sum(x*x for x in d) - (integer(cutoff) + integer(skin))**2
    sign = (residual > 0) - (residual < 0)
    terms = (*a, *b, *images, *lattice[0], *lattice[1], *lattice[2])
    total = rounded(sum(map(integer, terms)))
    position = [v + integer(x) for v, x in zip(d, a)]
    # Use the full translated vector in Cramer's rule. The Rust
    # predicate instead tests a single face and its lattice offset.
    h = [list(map(integer, row)) for row in lattice]
    faces = []
    for i in range(3):
        x, y, z = position
        j, k, l = h[(i + 1) % 3]
        u, v, w = h[(i + 2) % 3]
        det = x * (k*w-l*v) + y * (l*u-j*w) + z * (j*v-k*u)
        faces.append((det > 0) - (det < 0))
    return sign, struct.pack('<32d', *terms, cutoff, skin, sign,
                             *map(rounded, d), exceeds, total,
                             *map(rounded, position), *faces)


def build(exe):
    # Use the real Cell and its public nearest-image method. Ask Cargo where
    # the library was written, including when a custom target dir is in use.
    output = subprocess.check_output(
        ["cargo", "build", "--locked", "--offline", "--release", "--lib",
         "--message-format=json-render-diagnostics"], text=True)
    [lib] = [path for event in map(json.loads, output.splitlines())
             if event["reason"] == "compiler-artifact" and event["target"]["name"] == "rusty_md"
             for path in event["filenames"] if path.endswith(".rlib")]
    subprocess.run(["rustc", "--edition=2024", "-O", "-Dwarnings", "--extern",
                    f"rusty_md={lib}", "tools/check_exact.rs", "-o", exe], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=60000)
    parser.add_argument("--translations", type=int, default=0,
                        help="additional lattice cancellation cases")
    parser.add_argument("--grids", type=int, default=0,
                        help="additional shared lattice translations")
    parser.add_argument("--bonds", type=int, default=0,
                        help="additional translated pair displacements")
    parser.add_argument("--screens", type=int, default=0,
                        help="additional single-period pair force screens")
    parser.add_argument("--tilted-screens", type=int, default=0,
                        help="additional pair force screens with tilted lattice shifts")
    parser.add_argument("--seed", type=int, default=72134)
    parser.add_argument("--write", type=Path,
                        help="write the oracle input for the CUDA test and exit")
    args = parser.parse_args()
    suites = [(generate, args.cases), (translated, args.translations),
              (batched_translation, args.grids), (translated_bond, args.bonds),
              (force_screen, args.screens), (tilted_screen, args.tilted_screens)]
    total = sum(count for _, count in suites)
    if any(count < 0 for _, count in suites) or total == 0:
        parser.error("expected nonnegative counts and at least one case")
    rng = Random(args.seed)
    signs = Counter()

    def emit(stream):
        stream.write(struct.pack("<Q", total))
        for draw, count in suites:
            for i in range(count):
                sign, record = oracle(*draw(rng, i))
                signs[sign] += 1
                stream.write(record)

    if args.write:
        with args.write.open("xb") as stream:
            emit(stream)
        print(f"Wrote {total} exact arithmetic cases to {args.write}.")
        return
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp, "check-exact")
        build(exe)
        with subprocess.Popen([exe], stdin=subprocess.PIPE) as check:
            with check.stdin as stream:
                emit(stream)
        if check.returncode:
            raise SystemExit(check.returncode)
    print(f"{total} exact checks passed. Inside {signs[-1]}, "
          f"equal {signs[0]}, outside {signs[1]}.")


if __name__ == "__main__":
    main()
