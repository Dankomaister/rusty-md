"""Replay matched states with two FP64 references and verify the actual CUDA kernels.

Use a separate output directory per policy and suite. Run the held and late
suites only after freezing the candidate. Raw activity is for verification,
never for trajectory timing.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys

import trajectory_comparison as md

TRAIN = {"FeC_set_5": ("Fe", "C"), "C": ("C", "C"), "FeCH": ("C", "H"),
         "NiBN": ("Ni", "N"), "YC": ("Y", "C")}
ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT / "tools/cuda-trace.sh"


@dataclass(frozen=True)
class Case:
    label: str
    model: Path
    xyz: Path
    steps: int = 0
    dt: float = .001
    skin: float = .6
    temperature: int = 1500
    seed: str = "3456"
    derivatives: bool = False
    saved: tuple[float, float] | None = None
    tile: str = ""


def write_xyz(out, name, atoms, lattice="24 0 0 0 24 0 0 0 24"):
    path = out / (name + ".xyz")
    with path.open("x") as f:
        print(len(atoms), file=f)
        print(f'Lattice="{lattice}" Properties=species:S:1:pos:R:3 pbc="T T T"', file=f)
        for row in atoms:
            print(*row, file=f)
    return path


def scaled(out, name, source, factor):
    data = source.read_text().splitlines()
    lattice = re.search(r'Lattice="([^"]+)"', data[1])[1]
    lattice = " ".join(str(factor * float(x)) for x in lattice.split())
    atoms = []
    for line in data[2:]:
        if line.strip():
            element, x, y, z, *_ = line.split()
            atoms.append((element, *(factor * float(t) for t in (x, y, z))))
    assert len(atoms) == int(data[0])
    return write_xyz(out, name, atoms, lattice)


def tiles(out, models):
    """Whole and partial network blocks near the single-GPU crossover."""
    for label, sizes in (("FeC_set_5", (191, 192, 193, 512, 513)),
                         ("NiBN", (383, 384, 385, 1024, 1025)),
                         ("C", (191, 192, 193))):
        fit = models / label
        data = (fit / "model.xyz").read_text().splitlines()
        cluster = [(e, float(x), float(y), float(z))
                   for e, x, y, z, *_ in (line.split() for line in data[2:] if line.strip())]
        assert len(cluster) == int(data[0])
        center = [sum(a[k] for a in cluster) / len(cluster) for k in (1, 2, 3)]
        atoms = []
        for i in range(max(sizes)):
            tile, index = divmod(i, len(cluster))
            e, *p = cluster[index]
            pos = [p[k] - center[k] + 16 + 32 * (tile // 4**k % 4) for k in range(3)]
            atoms.append((e, *pos))
        for n in sizes:
            key = f"{label}-{n}"
            xyz = write_xyz(out, key, atoms[:n], "128 0 0 0 128 0 0 0 128")
            for factor in (.81, .965, 1, 1.12):
                name = f"{key}-{factor}"
                yield Case(name, fit / "nep.txt", scaled(out, name, xyz, factor),
                           8 if factor == 1 else 0, .05)


def density(out, models):
    """Uniform strains can make the same rounding error recur on many sites."""
    for name in TRAIN:
        fit = models / name / "nep.txt"
        for percent in range(80, 121):
            label = f"{name}-scale-{percent}"
            xyz = scaled(out, label, fit.with_name("model.xyz"), percent / 100)
            yield Case(label, fit, xyz, skin=1., seed="keep")


def pressure(out, models):
    """Resolve narrow virial cancellations between the coarser strains."""
    fit = models / "C" / "nep.txt"
    # Displacing one fcc sublattice tests cancellation in radial sums
    # and coherent errors when the first angular moment is nonzero.
    offsets = {
        19918: (-0.002212890257598701, -0.002086735886061886, -0.0009724075891123059),
        19943: (0.001842363616972682, 0.000485641399523504, 0.005120734253052002),
        19970: (7.839982828983329e-5, -2.3757373062545828e-4, 2.130570226183693e-4),
        19985: (-0.004641611459825295, 0.0033247318277570873, 0.0012307704275167622),
    }
    larger = {
        19943: (0.016715813959297852, 0.0052118417773940615, -0.01449705029633272),
        19970: (-0.009271339004350664, -0.028275171134335413, 0.046269516670323585),
    }
    for i in range(19700, 20301):
        label = f"C-pressure-{i}"
        xyz = scaled(out, label, fit.with_name("model.xyz"), i / 20000)
        yield Case(label, fit, xyz, skin=.6, seed="keep")
        for suffix, cases in (("shift", offsets), ("large", larger)):
            if i not in cases:
                continue
            shift = cases[i]
            data = xyz.read_text().splitlines()
            lattice = re.search(r'Lattice="([^"]+)"', data[1])[1]
            side = float(lattice.split()[0])
            atoms = []
            for line in data[2:]:
                element, *p = line.split()
                moved = round(float(p[0]) / side * 12) % 2
                atoms.append((element, *(float(x) + moved * dx for x, dx in zip(p, shift))))
            name = f"{label}-{suffix}"
            yield Case(name, fit, write_xyz(out, name, atoms, lattice), seed="keep")

    # Diamond supercells near the zeros of the pressure curves for two
    # multi-species fits. Their projection and reduction paths differ
    # from those of the single-species model.
    fcc = [(0., 0., 0.), (.5, .5, 0.), (0., .5, .5), (.5, 0., .5)]
    basis = fcc + [tuple(x + .25 for x in p) for p in fcc]
    for model, side in (("FeC_set_5", 7.132731487344538), ("FeCH", 7.134677873651776),
                        ("FeCH", 7.16186304954657)):
        label = f"{model}-diamond-{side}"
        atoms = [("C", *((i + x) * (side / 2) for i, x in zip(cell, point)))
                 for cell in itertools.product(range(2), repeat=3) for point in basis]
        xyz = write_xyz(out, label, atoms, f"{side} 0 0 0 {side} 0 0 0 {side}")
        yield Case(label, models / model / "nep.txt", xyz, seed="keep")


def stress(out, models):
    rng = random.Random(63109641)

    # A short C–C bond in a nine-site cluster. Large site contributions
    # nearly cancel (total U about -0.165 eV for the supplied FeCH fit).
    # Check before, during and after deletion with the original coordinates.
    yield Case("FeCH-cancellation", models / "FeCH/nep.txt",
               ROOT / "tests/fixtures/nep/cancellation.xyz", seed="keep")
    # The shortest bond is outside the correction interval. One site
    # contributes over 19 eV to a cluster with only -0.37 eV total.
    yield Case("FeCH-readout", models / "FeCH/nep.txt",
               ROOT / "tests/fixtures/nep/readout.xyz", seed="keep")
    for model, field in [("C", "energy"), ("FeC_set_5", "stress"), ("YC", "force")]:
        for radius in ("radial", "angular"):
            key = f"contact-{field}-{radius}"
            yield Case(f"{model}-{key}", models / model / "nep.txt",
                       ROOT / f"tests/fixtures/nep/{key}.xyz", seed="keep")

    def vector(r):
        v = [rng.gauss(0, 1) for _ in range(3)]
        length = math.hypot(*v)
        return [r * x / length for x in v]

    for name, (a, b) in TRAIN.items():
        fit, initial = models / name / "nep.txt", models / name / "model.xyz"
        yield Case(name + "-hot", fit, initial, 512, .5, 1.)
        key = name + "-compressed"
        yield Case(key, fit, scaled(out, key, initial, .82), skin=1.)
        key = name + "-images"
        xyz = write_xyz(out, key, [(a, 0, 0, 0), (b, 2.1, .1, .1),
                                  (a, 2.3, 2.6, 1.1), (b, 4.9, 1.7, .1)],
                        "6 0 0 2 6 0 1.5 0.5 7")
        yield Case(key, fit, xyz, 4, .1)
        key = name + "-derivatives"
        xyz = write_xyz(out, key, [(a, .1, .2, .4), (b, 2.32, -.05, .15),
                                  (a, -.45, 2.38, -.7), (b, -.15, -1.28, 1.97)])
        yield Case(key, fit, xyz, derivatives=True)
        radii = [1e-4, .001, .01, .02, .03, .05, .075, .1, .15, .18, .2,
                 .21, .25, .32, .4, .5, .6, .65, .8, 1., 1.1, 1.4, 1.7, 1.8,
                 2.1, 2.4, 2.8, 3.8, 4. - 1e-9, 4. + 1e-9, 7. - 1e-9, 7. + 1e-9]
        for c in (1., 2., 4., 5., 6., 7.):
            radii.extend((math.nextafter(c, 0.), c, math.nextafter(c, math.inf)))
        for r in sorted(set(radii)):
            key = f"{name}-radius-{r}"
            xyz = write_xyz(out, key, [(a, 0, 0, 0), (b, r, 0, 0),
                                      (a, .3, 1.9, -.4), (b, .4, -1.7, .1)])
            yield Case(key, fit, xyz)
        for k in range(25):
            key = f"{name}-rotated-{k}"
            xyz = write_xyz(out, key, [(a, 0, 0, 0), (b, *vector(10**(-2.2 + k * .11))),
                                      (a, *vector(1.9)), (b, *vector(2.2))])
            yield Case(key, fit, xyz)


def sweep(out, models):
    """Small isolated clusters with independent orientations and translations."""
    rng = random.Random(47915273)
    species = {"FeC_set_5": ("Fe", "C"), "C": ("C",), "FeCH": ("Fe", "C", "H"),
               "NiBN": ("Ni", "B", "N"), "YC": ("Y", "C")}

    def vector(length):
        direction = [rng.gauss(0, 1) for _ in range(3)]
        return [v * length / math.hypot(*direction) for v in direction]

    for model, elements in species.items():
        fit = models / model / "nep.txt"
        # A binary power avoids introducing an extra rounding of absolute
        # coordinates when NEP_CPU wraps the input via fractional space.
        # Check that even the closest possible nonzero image is outside.
        header = fit.read_text().splitlines()[:3]
        cutoff = max(float(r) for line in header if line.startswith(("cutoff ", "zbl "))
                     for r in line.split()[1:3])
        for i in range(48 if model == "YC" else 168):
            low, high = [(-3., -1.), (.1, .8), (.8, 1.8), (1.8, 3.8)][i % 4]
            distance = rng.uniform(low, high)
            if low < 0:
                distance = 10 ** distance
            points = [[0., 0., 0.], vector(distance)]
            for _ in range(2 + i % 7):
                p = vector(rng.uniform(1.7, 3.2))
                if min(math.dist(p, q) for q in points) > .9:
                    points.append(p)
            shift = vector(rng.uniform(0., 30.))
            atoms = [(rng.choice(elements), *(x + y for x, y in zip(p, shift))) for p in points]
            extent = max(max(axis) - min(axis) for axis in zip(*(a[1:] for a in atoms)))
            if 16 - extent <= cutoff:
                raise ValueError(f"{model} cluster {i} has a possible periodic image")
            label = f"{model}-cluster-{i:03}"
            xyz = write_xyz(out, label, atoms, "16 0 0 0 16 0 0 0 16")
            yield Case(label, fit, xyz, seed="keep")


def window(o, fit):
    """Unpack the complete, flushed trajectory of an audited timing sample."""
    from cuda_growth import FIELDS
    sample = o.samples
    trial = sample.parent.parent.name
    with (sample.parents[2] / "raw.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["trial"] == trial and
                f'{r["build"]}-{r["backend"]}-{r["rep"]}' == sample.name]
    stamp = hashlib.sha256()
    for name in ("diagnostics.txt", "initial.xyz", "trajectory.xyz", "events.txt"):
        stamp.update((sample / name).read_bytes())
    if (len(rows) != 1 or rows[0]["output_sha256"] != stamp.hexdigest() or
            rows[0]["requested_precision"] != o.policy):
        raise ValueError(f"{sample} is not a recorded {o.policy} timing sample")
    diagnostics = (sample / "diagnostics.txt").read_text().splitlines()
    if len(diagnostics) != 42:
        raise ValueError(f"incomplete window in {sample}")
    xyz = iter(((sample / "initial.xyz").read_text() +
                (sample / "trajectory.xyz").read_text()).splitlines(keepends=True))
    for i, line in enumerate(diagnostics):
        row = dict(zip(FIELDS, map(float, line.split()), strict=True))
        count, header = next(xyz), next(xyz)
        step = 5000 * i
        if (row["step"] != step or row["atoms"] != int(count) or
                f" Step={step} Time={2*step}" not in header):
            raise ValueError(f"unmatched observation {i} in {sample}")
        key = f"{trial}-{step}"
        path = o.out / f"{key}.xyz"
        path.write_text(count + header + "".join(next(xyz) for _ in range(int(count))))
        yield Case(key, fit, path, dt=2., skin=1., seed="keep",
                   saved=(row["potential"], row["max_force"]))
    if next(xyz, None) is not None:
        raise ValueError(f"unexpected trailing observations in {sample}")


def cases(o):
    models = o.assets / "nep"
    if o.suite == "stress":
        yield from stress(o.out, models)
    elif o.suite == "density":
        yield from density(o.out, models)
    elif o.suite == "pressure":
        yield from pressure(o.out, models)
    elif o.suite == "tiles":
        yield from tiles(o.out, models)
    elif o.suite == "scaling":
        from cuda_study import trajectories
        for trial, _ in trajectories("scaling"):
            c = trial.case
            fit = models / c.system.split(":")[1]
            yield Case(trial.label, fit / "nep.txt", fit / "model.xyz", c.warmup + c.steps,
                       trial.dt, c.skin, 300, "4815", tile=c.tile)
    elif o.suite == "sweep":
        yield from sweep(o.out, models)
    elif o.suite == "window":
        yield from window(o, models / "FeC_set_5/nep.txt")
    elif o.suite in ("early", "late"):
        key, step = ("Fe55", 0) if o.suite == "early" else ("Fe147", 49900000)
        state = o.growth_inputs / key / f"step-{step}.xyz"
        yield Case(key, models / "FeC_set_5/nep.txt", state, 2048, 2., 1., seed="keep")
    else:
        if o.suite == "held":
            systems = (x.case.system.split(":") for x in md.workloads("held"))
        else:
            systems = (("nep", k) for k in [*TRAIN, *(f"FeC_set_{i}" for i in range(1, 11)
                                                     if i != 5)])
        for family, label in systems:
            d = o.assets / family / label
            yield Case(label, d / "nep.txt", d / "model.xyz", 32, 1., .6, 300, "4815")


def kernels(trace, devices):
    counts = Counter()
    with trace.open() as f:
        for x in csv.DictReader(f):
            if x["kind"] == "kernel":
                counts[int(x["device"]), x["name"]] += 1
    return network(counts, devices, trace)


def network(counts, devices, trace):
    """Verify the complete NEP sequence from per-device activity counts."""
    if {d for d, _ in counts} != set(devices):
        raise ValueError(f"{trace} ran on unexpected devices")
    geometry = {name for (_, name), n in counts.items()
                if n and name in ("nep_geometry", "nep_geometry_factored")}
    if len(geometry) != 1:
        raise ValueError(f"{trace} missing or inconsistent geometry across ranks")
    entry, = geometry
    widths = set()
    for d in devices:
        steps = counts[d, entry]
        stage = {k for (dev, k), n in counts.items() if dev == d and n and
                 k in ("nep_network_64", "nep_network_128",
                       "nep_network_local_64", "nep_network_local_128", "nep_batch_64",
                       "nep_batch_128", "nep_batch_factored_64", "nep_batch_factored_128",
                       "nep_neural")}
        if not steps or len(stage) != 1 or counts[d, next(iter(stage))] != steps:
            raise ValueError(f"{trace} incomplete or inconsistent evaluation on device {d}")
        network, = stage
        if not network.startswith("nep_network_") and (
                network.startswith("nep_batch_factored_") != (entry == "nep_geometry_factored")):
            raise ValueError(f"{trace} invalid network for radial projection on device {d}")
        local = network.startswith("nep_network_local_")
        if local and (entry != "nep_geometry" or any(
                n and dev == d and k.startswith("nep_backward") for (dev, k), n in counts.items())):
            raise ValueError(f"{trace} invalid local derivatives on device {d}")
        mixed = 0 if "nep_neural" in stage else steps
        expected = {"nep_refine": mixed}
        factored = entry == "nep_geometry_factored"
        for operation in ("project", "backward"):
            separate = operation != "backward" or not local
            expected[f"nep_{operation}_mixed"] = mixed if separate and not factored else 0
            expected[f"nep_{operation}_factored"] = mixed if factored else 0
        for name, count in expected.items():
            if counts[d, name] != count:
                raise ValueError(f"{trace} inconsistent {name} count on device {d}")
        widths.update(stage)
    if len(widths) != 1:
        raise ValueError(f"{trace} inconsistent precision across ranks")
    return widths.pop()


def verify(rows, case):
    actual = Counter((r["stage"], int(r["step"]), r["comparison"]) for r in rows)
    checks = ("cuda-portable", "cuda-oracle", "portable-oracle")
    expected = Counter(("initial", 0, k) for k in checks)
    step = 0
    while step < case.steps:
        step = min(2 * step + 1, case.steps)
        expected.update(("moving", step, k) for k in checks)
    for stage in ("delete", "restore"):
        expected.update((stage, step, k) for k in checks)
    if case.derivatives:
        expected.update(("initial", 0, k) for k in ("cuda-fd", "oracle-fd"))
    if expected != actual:
        raise ValueError(f"{case.label} missing or duplicate matched observations")
    if case.tile:
        with case.xyz.open() as xyz:
            atoms = int(xyz.readline()) * math.prod(map(int, case.tile.split("x")))
        if any(int(r["atoms"]) != atoms - (r["stage"] == "delete") for r in rows):
            raise ValueError(f"{case.label} wrong replicated population")
    for row in rows:
        for field in ("u_limit", "w_limit", "f_limit"):
            value = float(row[field])
            if not math.isfinite(value) or value < 0 or (value > 1 and not int(row["violations"])):
                raise ValueError(f"invalid {field} in {case.label}")


def printed(case, rows, policy):
    """Compare the live script observables, allowing the Verlet list to change on replay."""
    raw, = (r for r in rows if r["stage"] == "initial" and r["comparison"] == "cuda-oracle")
    n = int(raw["atoms"])
    u, peak = float(raw["oracle_U"]), float(raw["oracle_peak"])
    # ||f-f_ref|| <= sqrt(3) * atol + rtol * ||f_ref||, by the triangle
    # inequality. Taking the maximum over atoms keeps the same bound.
    if policy == "mixed":
        du, df = 2e-6 * (n + abs(u)), 1e-4 * math.sqrt(3) + 2e-5 * peak
    else:
        du, df = 1e-8 + 1e-10 * abs(u), 1e-9 * math.sqrt(3) + 1e-10 * peak
    errors = abs(case.saved[0] - u) / du, abs(case.saved[1] - peak) / df
    if any(not math.isfinite(x) or x > 1 for x in errors):
        raise ValueError(f"{case.label} printed U or maximum force outside limits {errors}")
    for r in rows:
        r.update(printed_u_limit=errors[0] if r is raw else "",
                 printed_peak_limit=errors[1] if r is raw else "")


def measure(o, case, limits):
    key = o.out / f"{case.label}-{limits}"
    trace = Path(f"{key}.trace.csv")
    args = [TRACE, trace, o.driver, o.reference, limits, case.model, case.xyz,
            "nhc", str(case.temperature), "100", str(case.dt), str(case.skin),
            str(case.steps), case.seed]
    if case.derivatives:
        args.append("--derivatives")
    if case.tile:
        args.extend(["--tile", case.tile])
    env = dict(os.environ, RMD_CUDA_REQUIRED=o.devices, RMD_CUDA_PRECISION=o.policy)
    run = subprocess.run(args, env=env, text=True, capture_output=True)
    Path(f"{key}.csv").write_text(run.stdout)
    Path(f"{key}.err").write_text(run.stderr)
    rows = list(csv.DictReader(run.stdout.splitlines()))
    verify(rows, case)
    kernel = kernels(trace, list(map(int, o.devices.split(","))))
    if run.returncode and not any(int(r["violations"]) for r in rows):
        run.check_returncode()
    actual = "fp64" if kernel == "nep_neural" else "mixed"
    if actual == "mixed" and limits != "mixed":
        raise ValueError("unexpected mixed kernel")
    if actual != limits:
        # Keep the opt-in environment. Require the FP64 limits when the
        # model-wide setup guard retained double precision on the device.
        return measure(o, case, actual)
    if case.saved:
        printed(case, rows, actual)
    return [dict(case=case.label, requested=o.policy, actual=actual, kernel=kernel,
                 **row) for row in rows]


def main(o):
    o.out.mkdir(parents=True)
    jobs = list(cases(o))
    if o.only:
        jobs = [c for c in jobs if c.label in o.only]
        if {c.label for c in jobs} != set(o.only):
            raise ValueError("unknown case")
    files = {o.driver, o.reference, *(c.model for c in jobs), *(c.xyz for c in jobs)}
    identity = {str(f): md.identity(f)["sha256"] for f in sorted(files)}
    manifest = dict(command=shlex.join(sys.argv), sha256=identity, cases=[vars(c) for c in jobs])
    (o.out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    bad = 0
    with (o.out / "results.csv").open("x", newline="") as stream:
        writer = None
        for c in jobs:
            rows = measure(o, c, o.policy)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            failed = sum(int(r["violations"]) for r in rows)
            bad += failed
            peak = [max(float(r[k]) for r in rows) for k in ("u_limit", "w_limit", "f_limit")]
            print(c.label, rows[0]["kernel"], len(rows), failed, *peak, flush=True)
    if bad:
        raise SystemExit(f"{bad} components outside their bounds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=["train", "stress", "density", "pressure", "tiles", "sweep",
                                     "early", "late", "held", "window", "scaling"])
    p.add_argument("out", type=Path)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=Path("target/reference/nep_reference"))
    p.add_argument("--growth-inputs", type=Path)
    p.add_argument("--samples", type=Path, help="directory for one CUDA growth repetition")
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--devices", default="0")
    p.add_argument("--policy", choices=("mixed", "fp64"), required=True)
    p.add_argument("--only", nargs="+")
    options = p.parse_args()
    if options.suite in ("early", "late") and not options.growth_inputs:
        p.error("specify --growth-inputs for the catalytic windows")
    if options.suite == "window" and not options.samples:
        p.error("specify --samples for replay of a timed growth window")
    main(options)
