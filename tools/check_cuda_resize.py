"""Generate two deterministic list expansions and check their CUPTI traces.

Use a new output directory. The probe needs one real GPU, CUPTI and the
release rmd-bench. It does not need a potential or a supplied structure.
"""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import re
import subprocess

from cuda_resize import reconcile
import cuda_selection as gpu
import cuda_trace as trace


N = 224
EDGE = 65536
SCANS = (
    # name, warmup, steps, OUTPUT, expected masked graph steps
    ("segment", 2, 20, "0", 23),
    ("batch", 0, 80, "0", 139),
    ("warmup", 16, 20, "0", 11),
    ("energy", 3, 20, "10", 9),
    ("every", 0, 20, "1", 8),
    ("energies", 0, 80, "1", 8),
    ("tensors", 0, 80, "full:1", 8),
    ("unaligned", 3, 80, "full:1", 0),
    ("tensor", 0, 20, "full:4", 3),
)


def xyz(path, points):
    with path.open("x") as f:
        print(N, file=f)
        print(f'Lattice="{EDGE} 0 0 0 {EDGE} 0 0 0 {EDGE}" '
              'Properties=species:S:1:pos:R:3 pbc="T T T"', file=f)
        for p in points:
            print("Ar", *p, file=f)


def entries(positions, velocities, step):
    points = [[x + v * step for x, v in zip(p, u, strict=True)]
              for p, u in zip(positions, velocities, strict=True)]
    count = 0
    for i, p in enumerate(points):
        for q in points[:i]:
            d2 = sum(math.remainder(x - y, EDGE) ** 2 for x, y in zip(p, q, strict=True))
            if abs(d2 - 1.5 ** 2) < 1e-6:
                raise ValueError("the ballistic count is too close to the cutoff")
            count += 2 * (d2 < 1.5 ** 2)
    return count


def probe(binary, output, device):
    if len(gpu.ordinals(device)) != 1:
        raise ValueError("this check requires one CUDA device")
    output.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("RMD_")}
    env["RMD_INPUTS"] = str(output.resolve())
    models = output / "models"
    models.mkdir()

    def run(name, model, steps, warmup=0, period="0", activity=False, **variables):
        args = [str(binary), "lj:" + model, "cuda:" + device, "1", str(steps),
                "1", str(warmup), "nve:1e10", "0", period, "1x1x1", "0:1:1.5"]
        if activity:
            args = ["tools/cuda-trace.sh", str(output / (name + ".csv")), *args]
        job = subprocess.run(args, text=True, capture_output=True, env=dict(env, **variables))
        (output / (name + ".out")).write_text(job.stdout)
        (output / (name + ".err")).write_text(job.stderr)
        if job.returncode:
            raise RuntimeError(f"{name} failed: {job.stderr}")
        if "RMD_REBUILD_STEPS" in variables:
            return job.stderr
        row, = csv.DictReader(io.StringIO(job.stdout))
        gpu.require(row, device)
        if (row["case"] != "lj:" + model or int(row["steps"]) != steps
                or int(row["warmup"]) != warmup or int(row["atoms"]) != N
                or row["output"] != period or int(row["rebuilds"]) != steps):
            raise ValueError(f"{name} executed a different workload")
        return row

    # Ask the selected backend for its seeded Maxwell velocities. Two
    # clouds then travel ballistically, since the LJ strength is zero.
    xyz(models / "seed.xyz", ((4 * i, 0, 0) for i in range(N)))
    source = output / "seed.xyz"
    kinetic = run("seed", "seed", 1, RMD_INITIAL_XYZ=str(source))["final_kinetic"]
    rows = [r.split() for r in source.read_text().splitlines()[2:]]
    if [int(r[-1]) for r in rows] != list(range(1, N + 1)):
        raise ValueError("unexpected atom IDs")
    velocities = [tuple(map(float, r[4:7])) for r in rows]
    positions = []
    for i, v in enumerate(velocities):
        step, base = (8, 16384) if i < 80 else (13, 49152)
        point = base, base + i % 16 / 32, base + i // 16 / 32
        positions.append(tuple(x - step * u for x, u in zip(point, v, strict=True)))
    xyz(models / "focus.xyz", positions)
    for step in (7, 8, 9, 12, 13, 14):
        expected = entries(positions, velocities, step)
        result = run(f"point-{step}", "focus", step)
        if int(result["entries"]) != expected or result["final_kinetic"] != kinetic:
            raise ValueError(f"ballistic trajectory mismatch at step {step}")
        print(f"step {step} matched {expected} directed edges")

    for name, warmup, steps, period, skipped in SCANS:
        reference = name + "-step"
        schedule = output / (name + ".steps")
        status = run(reference, "focus", steps, warmup, period, True,
                     RMD_REBUILD_STEPS=str(schedule))
        n = warmup + steps
        builds = list(map(int, schedule.read_text().split()))
        if (builds != list(range(1, n + 1)) or not re.fullmatch(
                f"diagnostic {n} steps, {n} rebuilds after setup, final kinetic "
                + re.escape(kinetic) + r"\n", status)):
            raise ValueError(f"{name} failed the separate stepwise replay")
        queued = run(name, "focus", steps, warmup, period, True)
        if (queued["final_kinetic"] != kinetic
                or int(queued["entries"]) != entries(positions, velocities, n)):
            raise ValueError(f"{name} failed the batched replay")
        path = output / (reference + ".csv")
        rows = trace.load(output / (name + ".csv"))
        diagnostic = trace.load(path)
        if any(r["device"] != int(device) for records in (rows, diagnostic)
               for r in records if r["kind"] == "kernel"):
            raise ValueError(f"{name} executed on a different device")
        actual, growth = reconcile(rows, diagnostic, warmup, steps, period, set(builds))
        if (len(actual) != n or list(growth) != [8, 13]
                or sum(event.masked for event in growth.values()) != skipped):
            raise ValueError(f"{name} failed to reconcile its submitted steps")
        trace.summarize(rows, warmup, steps, name == "warmup", schedule, True, path, period)
        print(f"{name} verified {n} steps and {skipped} masked submissions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/cuda/release/rmd-bench"))
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    probe(args.binary, args.output, args.device)
