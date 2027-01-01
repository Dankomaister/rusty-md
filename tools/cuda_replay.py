"""Reproduce the measured MD schedules outside timing, with two FP64 references.

Pass one md or scaling timing directory and the mixed-requested activity
directory for the same suite. Compile the checker against each preserved
release library. Compare the original callback stream to a full replay and
the work totals to that release's own measurements. Check the exported
coordinates against Portable CPU and either NEP_CPU or LAMMPS.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

from cuda_matrix import network
from cuda_results import RELEASES, require, summarize, timings
from cuda_study import md, precision


def build(directory, name, release):
    dest = directory / name
    lib = release / "librusty_md.rlib"
    if name.startswith("cpu"):
        command = ["rustc", "--edition=2024", "-O", "-Dwarnings", "--extern",
                   f"rusty_md={lib}", "tools/check_frames.rs", "-o", dest]
    else:
        command = ["tools/cuda-driver.sh", "tools/check_frames.rs", dest, release]
    subprocess.run(command, check=True)
    return dict(binary=md.identity(dest), library=md.identity(lib),
                command=shlex.join(map(str, command)))


def selected(case, kernels, device):
    """Keep the original tolerances when the model uses FP64."""
    kind, _ = case.system.split(":")
    if kind in ("lj", "morse"):
        force = "lennard_jones" if kind == "lj" else "morse"
        require(force in kernels or force + "_kick" in kernels, f"{kind} absent from trace")
        return "pair"
    counts = Counter({(device, k): n for k, n in kernels.items()})
    double = network(counts, [device], case.system) == "nep_neural"
    projections = sum(n for k, n in kernels.items() if k in ("nep_bonds", "nep_mono")
                      or k.startswith(("nep_bonds_", "nep_mono_")))
    require(projections == kernels.get("nep_neural", 0), f"{case.system} FP64 projection count")
    return "fp64" if double else "mixed"


def compare(values, reference, policy, n):
    require(len(values) == len(reference) == 10 + 3*n, "wrong component count")
    bounds = {
        "pair": [(5e-13, 5e-13), (5e-13, 5e-13), (2e-13, 2e-13)],
        "fp64": [(1e-8, 1e-10), (1e-8, 1e-10), (1e-9, 1e-10)],
        "mixed": [(2e-6*n, 2e-6), (1e-5*n, 1e-5), (1e-4, 2e-5)],
    }[policy]
    result = dict(violations=0, components=len(values))
    for field, span, (atol, rtol) in zip("uwf", (slice(1), slice(1, 10), slice(10, None)),
                                         bounds, strict=True):
        errors, ratios = [], []
        for x, y in zip(values[span], reference[span], strict=True):
            delta, bound = x - y, atol + rtol * abs(y)
            require(math.isfinite(delta) and math.isfinite(bound), f"nonfinite {field}")
            errors.append(delta)
            ratios.append(abs(delta) / bound)
            result["violations"] += abs(delta) > bound
        result[field + "_abs"] = max(map(abs, errors))
        result[field + "_limit"] = max(ratios)
        result[field + "_mean"] = math.fsum(errors) / len(errors)
        result[field + "_rms"] = math.hypot(*errors) / math.sqrt(len(errors))
    return result


def independent(program, case, frame):
    kind, model = case.system.split(":")
    if kind in ("lj", "morse"):
        default = {"lj": "0.01032:3.405:8.5", "morse": "0.0108:1.55:3.8:8.5"}
        command = [sys.executable, "-B", "tools/lammps_frame.py",
                   kind + ":" + (case.params or default[kind])]
    else:
        command = [program, Path("assets") / kind / model / "nep.txt"]
    dest = frame.with_suffix(".ref")
    subprocess.run([*command, frame, dest], check=True)
    return list(map(float, dest.read_text().split()))


def check_work(record, measured):
    for key in ("active", "entries", "rebuilds", "atoms", "final_kinetic"):
        require(record[key] == measured[key],
                f"{key} changed on replay ({record[key]} vs {measured[key]})")


def capture(driver, root, case, measured):
    backend = measured["backend"].split(":")[0]
    env = os.environ.copy()
    if backend == "cuda":
        env["RMD_CUDA_REQUIRED"] = measured["backend"].split(":")[1]
    cmd = [driver, root, "--capture", backend, "--dt", measured["dt_fs"], "--output",
           case.interval, case.system, case.tile, case.ensemble, str(case.skin),
           measured["workers"], str(case.warmup), str(case.steps)]
    if case.params:
        cmd.append(case.params)
    cpus = measured["affinity"]
    proc = subprocess.run(["taskset", "--cpu-list", cpus, *cmd], check=True, env=env,
                          stdout=subprocess.PIPE, text=True)
    record, = csv.DictReader(proc.stdout.splitlines())
    check_work(record, measured)
    frames = sorted(root.glob("*.xyz"), key=lambda f: int(f.stem))
    w, n = case.warmup, case.steps
    require(len(frames) == int(record["frames"]) and
            [int(f.stem) for f in frames] == sorted({0, 1, w, w+1, w+n//3, w+n-n//3, w+n}),
            "incomplete frame sequence")
    return record, frames


def append(path, rows):
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def run(o):
    family, raw, groups = timings(o.timing)
    require(family in ("md", "scaling"), "expected a trajectory timing set")
    data = json.loads((o.timing / "manifest.json").read_text())
    activity = json.loads((o.activity / "manifest.json").read_text())
    require(activity["binary"]["sha256"] == data["builds"]["optimized"]["sha256"],
            "wrong activity binary")
    device = activity["device"]
    require({r["backend"] for r in raw if r["build"] == "optimized"} == {f"cuda:{device}"},
            "wrong activity device")
    kernels = defaultdict(dict)
    with (o.activity / "kernels.csv").open() as stream:
        for r in csv.DictReader(stream):
            require(r["family"] == family and r["policy"] == "mixed", "wrong activity policy")
            counts = kernels[r["trial"]]
            require(r["kernel"] not in counts and int(r["calls"]) > 0, "invalid kernel counts")
            counts[r["kernel"]] = int(r["calls"])
    if o.only:
        require(set(o.only) <= data["trials"].keys(), "missing trajectory")
    o.out.mkdir(parents=True)
    drivers, violations = {}, 0
    meta = dict(command=shlex.join(sys.argv), reference=md.identity(o.reference), drivers=drivers,
                timing=md.identity(o.timing / "raw.csv"),
                activity=md.identity(o.activity / "kernels.csv"))
    for (key, _, label), rows in sorted(groups.items()):
        if (o.only and key not in o.only) or label not in o.releases:
            continue
        print(family, key, label, flush=True)
        summarize(rows, label, family, o.repeats)
        job = rows[0]
        info = data["trials"][key]
        case = md.Case(**info["case"])
        require(case.steps == int(job["steps"]) and case.warmup == int(job["warmup"])
                and info["dt"] == float(job["dt_fs"]), f"{key} schedule changed")
        for x in (info["inputs"], activity["inputs"][key]):
            require([v["sha256"] for v in x] == [v["sha256"] for v in md.inputs(case)],
                    f"{key} inputs changed")
        policy = selected(case, kernels[key], device)
        if policy == "pair" and "lammps" not in meta:
            lmp = os.getenv("RMD_LMP", "target/reference/lammps/build/lmp")
            meta["lammps"] = md.identity(Path(lmp))
        control = "pair" if policy == "pair" else "fp64"
        used = policy if job["requested_precision"] == "mixed" else control
        name = "optimized" if label == "optimized_fp64" else job["build"]
        if name not in drivers:
            binary = data["builds"][name]
            path = Path(binary["path"])
            require(md.identity(path)["sha256"] == binary["sha256"], "release changed")
            drivers[name] = build(o.out, name, path.parent)
        (o.out / "manifest.json").write_text(json.dumps(meta, indent=2))
        common = dict(family=family, trial=key, held=info["held"], release=label, policy=used)
        checks = []
        with TemporaryDirectory() as tmp, precision(job["build"], data["optimized_precision"]):
            record, frames = capture(o.out / name, Path(tmp), case, job)
            for frame in frames:
                oracle = independent(o.reference, case, frame)
                with frame.with_suffix(".csv").open() as stream:
                    pairs = (map(float, r) for r in csv.reader(stream))
                    observed, portable = zip(*pairs, strict=True)
                for pair, x, y, limits in (("portable-oracle", portable, oracle, control),
                                           ("observed-portable", observed, portable, used),
                                           ("observed-oracle", observed, oracle, used)):
                    result = compare(x, y, limits, int(job["atoms"]))
                    checks.append(dict(**common, step=int(frame.stem), comparison=pair, **result))
        replay = dict(**common, steps=case.steps, warmup=case.warmup, **record)
        append(o.out / "replay.csv", [replay])
        append(o.out / "errors.csv", checks)
        violations += sum(c["violations"] for c in checks)
    require(drivers, "empty selection")
    require(not violations, f"{violations} components outside declared limits")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("timing", "activity", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--reference", type=Path, default=Path("target/reference/nep_reference"))
    p.add_argument("--only", nargs="+")
    p.add_argument("--releases", nargs="+", choices=RELEASES, default=RELEASES)
    for name in ("RMD_CUDA_REQUIRED", "RMD_INPUTS", "RMD_CUDA_PRECISION"):
        os.environ.pop(name, None)
    os.environ["OMP_NUM_THREADS"] = "1"
    run(p.parse_args())
