"""Check cutoff_cases.py controls against NEP_CPU and exact image counts.

Pass the directory created by cutoff_cases.py, a check_frames.rs executable
and the external NEP_CPU executable. This checker handles triangular cells.
"""
import argparse
from fractions import Fraction
import os
from pathlib import Path
import re
import subprocess


def images(path, skins):
    model = (path / "nep.txt").read_text().splitlines()
    symbols = model[0].split()[2:]
    header = next(row for row in model if row.startswith("cutoff "))
    limits = list(map(float, header.split()[1:-2]))
    if len(limits) == 2:
        limits *= len(symbols)
    zbl = float(model[1].split()[2]) if model[0].startswith("nep4_zbl ") else 0.
    radii = {(a, b): max(zbl, *((limits[2*i+k] + limits[2*j+k])/2 for k in (0, 1)))
             for i, a in enumerate(symbols) for j, b in enumerate(symbols)}
    lines = (path / "model.xyz").read_text().splitlines()
    cell = list(map(float, lines[1].split('Lattice="')[1].split('"')[0].split()))
    points = [line.split()[:4] for line in lines[2:] if line.strip()]
    xyz = [[float(x) for x in p[1:]] for p in points]
    # All inputs are binary64. Reduce the sphere and the lattice to the
    # same integer grid before adding the skin or squaring displacements.
    values = cell + list(radii.values()) + skins + [x for p in xyz for x in p]
    scale = max(x.as_integer_ratio()[1] for x in values)

    def fixed(value):
        return int(Fraction(value) * scale)

    ax, ay, az, bx, by, bz, cx, cy, cz = map(fixed, cell)
    if ay or az or bz or min(ax, by, cz) <= 0:
        raise ValueError(f"{path} needs a lower triangular cell with positive diagonal")
    atoms = [(p[0], *map(fixed, v)) for p, v in zip(points, xyz, strict=True)]
    thresholds = {pair: [fixed(r) + fixed(s) for s in skins] for pair, r in radii.items()}
    result = [[] for _ in skins]
    # Enumerate unordered endpoints, including all nonzero self images.
    # Each triangular coordinate independently bounds one lattice index.
    for i, (a, x, y, z) in enumerate(atoms):
        for j in range(i, len(atoms)):
            b, u, v, w = atoms[j]
            rr = thresholds[a, b]
            r = rr[-1]
            for k in range(-((w-z+r)//cz), (z-w+r)//cz+1):
                dz2 = (w-z+k*cz)**2
                dy = v-y+k*cy
                for l in range(-((dy+r)//by), (r-dy)//by+1):
                    d2 = dz2 + (dy+l*by)**2
                    if d2 > r*r:
                        continue
                    dx = u-x+k*cx+l*bx
                    for m in range(-((dx+r)//ax), (r-dx)//ax+1):
                        if i == j and k == l == m == 0:
                            continue
                        squared = d2 + (dx+m*ax)**2
                        for h, cutoff in enumerate(rr):
                            if squared <= cutoff*cutoff:
                                result[h].append((i, j, m, l, k))
                                if i != j:
                                    result[h].append((j, i, -m, -l, -k))
    return result


def check(args, path):
    skins = [0., 0.6]
    for skin, workers, edges in zip(skins, [1, 4], images(path, skins), strict=True):
        expected = len(edges)
        if args.images:
            with (args.controls / "images" / f"{path.name}-{workers}").open("x") as f:
                print(skin, workers, file=f)
                for edge in edges:
                    print(*edge, file=f)
        dt = 0.0001 if path.name.endswith("-tilted") else 1.
        cmd = [args.frames, args.reference, "--study", "--dt", str(dt),
               f"nep:{path.resolve()}", "1x1x1", "nve", str(skin), str(workers), "0"]
        env = dict(os.environ, RMD_FRAME_SWEEP="1")
        initial = subprocess.check_output([*cmd, "0"], env=env, text=True)
        rows = [int(n) for n in re.findall(r' entries=(\d+)', initial)]
        if not rows or any(n != expected for n in rows):
            raise AssertionError((path, skin, expected, rows))
        print(path.name, skin, workers, "initial directed edges", expected, flush=True)
        subprocess.run([*cmd, str(args.steps)], env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controls", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--images", action="store_true",
                        help="also save directed image sets for the extended Rust image test")
    options = parser.parse_args()
    if options.images:
        (options.controls / "images").mkdir()
    for model in sorted((options.controls / "nep").iterdir()):
        check(options, model)
