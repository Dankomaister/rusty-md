#!/usr/bin/env python3
"""Check short NEP contacts and sparse coordination against both FP64 controls."""

import argparse
from collections import Counter
import csv
import itertools
import math
import os
from pathlib import Path
import random
import subprocess

from cuda_matrix import Case, measure, write_xyz

# Keep order and seeds fixed, including when a single fit is selected.
MODELS = ("FeCH", "C", "FeC_set_5", "NiBN", "YC")
SWEEPS = {"radial": (51925899, 1024, 1, 8), "angular": (778915263, 1536, 2, 4)}


def clusters(model, rng, count, field, divisor):
    with model.open() as stream:
        species = next(stream).split()[2:]
        low = float(next(line.split()[field] for line in stream
                         if line.startswith("cutoff "))) / divisor

    def vector(length):
        v = [rng.gauss(0, 1) for _ in range(3)]
        return [length * x / math.hypot(*v) for x in v]

    for i in range(count):
        style = i % 4
        anchor = rng.uniform(low, 2.1)
        if style == 0:
            anchor = low + rng.random() * .02
        if style == 2:
            anchor = rng.uniform(low, max(low + .1, 1.35))
        points = [[0., 0., 0.], vector(anchor)]
        if style == 1:
            # Almost opposite directions change the angular cancellation.
            delta = 10 ** rng.uniform(-7., -1.)
            points.append([-x + delta * d for x, d in zip(points[1], vector(1.))])
        for _ in range(2 + i // 4 % 11):
            for _ in range(20):
                if style == 3:
                    q = rng.choice(points)
                    v = [x + y for x, y in zip(q, vector(rng.uniform(low, 1.75)))]
                else:
                    v = vector(rng.uniform(low, 1.95 if style == 2 else 3.25))
                if max(map(abs, v)) < 3.6 and min(math.dist(v, p) for p in points) > low:
                    points.append(v)
                    break
        rng.shuffle(points)
        shift = vector(rng.uniform(.1, 10.))
        yield [(rng.choice(species), *(x + y for x, y in zip(v, shift))) for v in points]


def cells(source):
    """Keep clusters independent in an 8 × 4 × 4 array of 16 Å cells."""
    for group in zip(*[iter(source)] * 128, strict=True):
        atoms = []
        for i, cluster in enumerate(group):
            center = [(min(axis) + max(axis)) / 2 for axis in zip(*(a[1:] for a in cluster))]
            origin = [8 + 16 * v for v in (i % 8, i // 8 % 4, i // 32)]
            for element, *point in cluster:
                delta = [p - x for p, x in zip(point, center)]
                if max(map(abs, delta)) > 3.61:
                    raise ValueError("cluster extends into an adjacent contact cell")
                atoms.append((element, *(x + y for x, y in zip(origin, delta))))
        yield atoms


def sparse(species):
    """Pack 192 independent dimers, trimers or four-atom groups per frame."""
    rng = random.Random(58273)

    def vector(length):
        v = [rng.gauss(0, 1) for _ in range(3)]
        return [length * x / math.hypot(*v) for x in v]

    def point(style, i, k, axis):
        if style == 0:
            return vector(rng.uniform(1., 3.995))
        if style in (1, 2, 3):
            # Nearly parallel and antipodal bonds, perturbations down to 1e-10 Å.
            length = rng.uniform(1.02, 1.9)
            z = (length, -length, 3.98 if style == 1 else 3.)[k]
            jitter = 10 ** (-1 - i % 10)
            return [z * t + jitter * rng.gauss(0, 1) for t in axis]
        if style == 4:
            return vector(rng.choice([1., 1.001, 1.00001, 1.0000001]))
        if style == 5:
            # Straddle the 4 Å angular cutoff in the packed comparison.
            return vector((1.13, 2.25, rng.choice([4. - 1e-10, 4., 4. + 1e-10]))[k])
        if style == 6:
            return vector(rng.uniform(1., 4.))
        if style == 7:
            return vector(rng.uniform(1., 1.31))
        if style == 8:
            return vector(1. + rng.random() / 100)
        if style in (9, 10):
            angle = k * 2. * math.pi / 3. + i
            length = rng.uniform(1.05, 2.3) if style == 9 else 1.24
            return [math.cos(angle) * length, math.sin(angle) * length, 1e-6]
        return vector(rng.uniform(1., 1.999))

    def cluster(style, i):
        points = [(0., 0., 0.)]
        count = (3, 3, 3, 2, 3, 3, 2, 3, 2, 3, 3, 1)[style]
        axis = vector(1.)
        for k in range(count):
            for _ in range(1024):
                p = point(style, i, k, axis)
                if min(math.dist(x, p) for x in points) >= .999:
                    if max(map(abs, p)) >= 4.5:
                        raise ValueError("sparse groups could interact across 16 Å cells")
                    points.append(p)
                    break
            else:
                raise ValueError(f"could not place sparse group {style}, {i}")
        rng.shuffle(points)
        return [(rng.choice(species), *p) for p in points]

    for style in range(12):
        for i in range(40):
            # Replication makes coherent virial errors visible. The second
            # half mixes environments and chemical identities within a batch.
            fixed = cluster(style, i)
            atoms = []
            for cell in itertools.product(range(8), range(6), range(4)):
                origin = [16 * a + (8 if i % 4 else 0) for a in cell]
                group = fixed if i < 20 else cluster(style, i)
                for element, *p in group:
                    atoms.append((element, *(x + y for x, y in zip(origin, p))))
            yield atoms


def verify(rows, paths):
    expected = Counter((str(i), kind) for i in range(1, len(paths) + 1)
                       for kind in ("portable-oracle", "cuda-portable", "cuda-oracle"))
    if Counter((r["stage"], r["comparison"]) for r in rows) != expected:
        raise ValueError("incomplete or duplicate snapshot comparisons")
    for r in rows:
        if int(r["step"]) or int(r["atoms"]) != paths[int(r["stage"]) - 1][1]:
            raise ValueError("unexpected step or atom count")
        for field in ("u_limit", "w_limit", "f_limit"):
            value = float(r[field])
            if not math.isfinite(value) or value < 0 or value > 1 and not int(r["violations"]):
                raise ValueError(f"inconsistent {field} in {r}")


def main(o):
    o.out.mkdir(parents=True)
    if o.sweep != "sparse":
        seed, count, field, divisor = SWEEPS[o.sweep]
        rng = random.Random(seed)
    packed = o.pack or o.sweep == "sparse"
    failed = 0
    for name in MODELS:
        directory = o.assets / "nep" / name
        model = directory / "nep.txt"
        paths = []
        if o.sweep == "sparse":
            if name not in o.only:
                continue
            with model.open() as stream:
                species = next(stream).split()[2:]
                cutoff = next(line for line in stream if line.startswith("cutoff "))
            if max(map(float, cutoff.split()[1:3])) > 7.:
                raise ValueError("sparse sweep requires cutoffs at most 7 Å")
            source = sparse(species)
            lattice = "128 0 0 0 96 0 0 0 64"
        else:
            source = clusters(model, rng, count, field, divisor)
            lattice = "16 0 0 0 16 0 0 0 16"
            if o.pack:
                source = cells(source)
                lattice = "128 0 0 0 64 0 0 0 64"
        for i, atoms in enumerate(source):
            if name in o.only:
                label = f"{name}-pack-{i}" if packed else f"{name}-{i % 4}-{i}"
                xyz = write_xyz(o.out, label, atoms, lattice)
                paths.append((xyz, len(atoms)))
        if not paths:
            continue
        # Classify the actual program with the regular trace and edit checks.
        # Precision eligibility depends only on the model.
        probe = Case(name + "-check", model, paths[0][0] if packed else directory / "model.xyz",
                     seed="keep")
        controls = measure(o, probe, o.policy)
        failed += sum(int(r["violations"]) for r in controls)
        actual = controls[0]["actual"]
        if packed and actual == "mixed" and "," not in o.devices:
            with model.open() as stream:
                types = int(next(stream).split()[1])
            if types <= 4 and not controls[0]["kernel"].startswith("nep_batch_"):
                raise ValueError(f"{name} did not exercise the batched network")
        inputs = o.out / f"{name}.list"
        inputs.write_text("".join(f"{p}\n" for p, _ in paths))
        env = dict(os.environ, RMD_CUDA_REQUIRED=o.devices, RMD_CUDA_PRECISION=o.policy)
        run = subprocess.run([o.driver, o.reference, actual, model, "--snapshots", inputs],
                             env=env, text=True, capture_output=True)
        (o.out / f"{name}.csv").write_text(run.stdout)
        (o.out / f"{name}.err").write_text(run.stderr)
        rows = list(csv.DictReader(run.stdout.splitlines()))
        verify(rows, paths)
        bad = sum(int(r["violations"]) for r in rows)
        if not bad:
            run.check_returncode()
        failed += bad
        peaks = [max(float(r[k]) for r in rows) for k in ("u_limit", "w_limit", "f_limit")]
        print(o.sweep, name, actual, len(rows), bad, *peaks, flush=True)
    if failed:
        raise SystemExit(f"{failed} components outside their bounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", choices=(*SWEEPS, "sparse"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--policy", choices=("mixed", "fp64"), required=True)
    parser.add_argument("--reference", type=Path, default=Path("target/reference/nep_reference"))
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--devices", default="0")
    parser.add_argument("--pack", action="store_true", help="group 128 clusters per snapshot")
    parser.add_argument("--only", choices=MODELS, nargs="+", default=MODELS)
    main(parser.parse_args())
