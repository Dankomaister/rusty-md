"""Interleave unprofiled rmd-bench processes for one physical trajectory.

Run once with --tune to freeze CPU worker counts using short trajectories.
Run again with --workers and the same suite, binaries and core order for
the comparison. Specify a revision and a built executable after each of
--cpu, --initial and --cuda. All times except process_s come from the driver.
The public suite runs with RMD_INPUTS=tests/fixtures/synthetic.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
import hashlib
import json
from math import isclose, isfinite
import os
from pathlib import Path
from random import Random
import shlex
from statistics import median
import subprocess
import sys
import time

from benchmark import Case, FE, LJ, MORSE, SUITES, invocation, measure
import cuda_selection as gpu


@dataclass(frozen=True)
class Trial:
    label: str
    case: Case
    dt: float = 1.


def workloads(suite):
    if suite == "public":
        return [
            Trial("argon", Case("lj:orthorhombic/Ar_108", 800, "nve", warmup=100)),
            Trial("morse", Case("morse:triclinic/Ar_48", 800, "svr", interval="full:1")),
            Trial("iron", Case("nep:FeC", 300, "nhc"), 0.5),
        ]
    if suite == "sustained":
        return [Trial(name, replace(case, warmup=warmup))
                for name, case, warmup in zip(("lj-long", "carbon-long", "fech-long"),
                                              SUITES[suite], (5000, 1000, 500), strict=True)]
    family = [
        Trial("lj-small", Case("lj:orthorhombic/Ar_108", 30000, warmup=3000)),
        Trial("lj", Case(LJ, 15000, warmup=2000)),
        Trial("lj-tilted", replace(SUITES["main"][2], warmup=500)),
        Trial("lj-rebuild", Case(LJ, 1500, skin=0., warmup=200)),
        Trial("lj-full", Case(LJ, 10000, "nhc", interval="full:1", warmup=1000)),
        Trial("morse-small", Case("morse:triclinic/Ar_cluster_55", 30000, warmup=3000)),
        Trial("morse-cluster", replace(SUITES["held"][1], warmup=1000)),
        Trial("morse", Case(MORSE, 10000, warmup=1000)),
        Trial("morse-nhc", Case(MORSE, 10000, "nhc", warmup=1000)),
        Trial("morse-svr", Case(MORSE, 10000, "svr", warmup=1000)),
    ]
    for name, system, steps in [("carbon", "nep:C", 1200), ("fec", FE, 2400),
                                ("fech", "nep:FeCH", 500), ("nibn", "nep:NiBN", 2000)]:
        for method in ["nve", "nhc", "svr"]:
            family.append(Trial(f"{name}-{method}",
                                Case(system, steps, method, warmup=max(200, steps // 5))))
    family.extend([
        Trial("carbon-hot", Case("nep:C", 1200, "nhc:1500:100", warmup=300), 0.5),
        Trial("fec-rebuild", Case(FE, 600, "nhc", skin=0., warmup=100)),
        Trial("fec-full", Case(FE, 1500, "nhc", interval="full:1", warmup=200)),
        Trial("yc-zbl", Case("nep:YC", 2200, "nve", warmup=400)),
        Trial("yc-full", Case("nep:YC", 2200, "svr", interval="full:1", warmup=400)),
    ])
    if suite == "main":
        return family
    return [Trial(case.system.split(":")[1].lower(), replace(case, warmup=200))
            for case in [SUITES["held"][2], SUITES["variants"][-1],
                         *SUITES["extra"], *SUITES["held-extra"]]]


def tuning_case(case):
    if case.system.startswith(("lj:", "morse:")):
        size = 300 if case.skin == 0 else 2000
    else:
        size = min(200, case.steps // 5)
    return replace(case, steps=min(case.steps, size), warmup=min(case.warmup, size // 4))


def identity(path):
    with path.open("rb") as f:
        return {"path": str(path.resolve()), "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def build(rev, binary):
    sha = subprocess.check_output(["git", "rev-parse", "--verify", f"{rev}^{{commit}}"],
                                  text=True).strip()
    return dict(identity(Path(binary)), revision=sha)


def inputs(case):
    root = Path(os.environ.get("RMD_INPUTS", "assets"))
    law, name = case.system.split(":")
    if law in ("lj", "morse"):
        return [identity(root / "models" / (name + ".xyz"))]
    return [identity(root / law / name / file) for file in ("model.xyz", "nep.txt")]


def save(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def stats(rows):
    first = rows[0]
    result = {k: first[k] for k in ("trial", "build", "backend", "workers", "active", "case", "tile",
                                    "atoms", "ensemble", "skin", "output", "warmup",
                                    "steps", "dt_fs", "pair", "affinity")}
    if any(row[k] != value for row in rows for k, value in result.items()):
        raise ValueError(f"mismatched repetitions for {result}")
    work = {(r["rebuilds"], r["entries"], r["final_kinetic"]) for r in rows}
    if len(work) != 1:
        raise ValueError(f"changed work or final kinetic energy on replay for {result}: {work}")
    result["final_kinetic"] = first["final_kinetic"]
    result["repeats"] = len(rows)
    for k in ["us_step", "setup_us", "first_run_us", "process_s", "rebuilds", "entries"]:
        values = [float(row[k]) for row in rows]
        m = median(values)
        result[k] = m
        if k not in ("entries", "rebuilds"):
            result[k + "_mad"] = median(abs(x - m) for x in values)
        if k == "us_step":
            result["min_us"] = min(values)
            result["max_us"] = max(values)
            result["us_day_1fs"] = 86.4 / m
            result["us_day"] = result["us_day_1fs"] * float(first["dt_fs"])
    return result


def read_workers(path):
    selected = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["trial"], row["backend"].lower()
            if key in selected:
                raise ValueError(f"duplicate worker selection {key}")
            selected[key] = row
    return selected


def programs(opt, t, chosen):
    for backend in ("portable", "avx512"):
        counts = opt.tune
        if not counts:
            previous = chosen[t.label, backend]
            count = int(previous["workers"])
            if (previous["affinity"] != ",".join(opt.cpus[:count])
                    or previous["case"] != t.case.system
                    or previous["ensemble"] != t.case.ensemble
                    or previous["tile"] != t.case.tile
                    or previous["output"] != t.case.interval
                    or float(previous["skin"]) != t.case.skin
                    or float(previous["dt_fs"]) != t.dt):
                raise ValueError(f"mismatched worker selection for {t.label} {backend}")
            counts = [count]
        for workers in counts:
            if not 1 <= workers <= len(opt.cpus):
                raise ValueError(f"need one CPU per worker for {workers} workers")
            yield "cpu", backend, workers, ",".join(opt.cpus[:workers])
    if not opt.tune:
        for devices in opt.devices:
            for build_name in ("initial", "cuda"):
                yield build_name, f"cuda:{devices}", 1, opt.cpus[0]


def check(row, t, workers):
    case = t.case
    if (row["case"] != case.system or row["ensemble"] != case.ensemble
            or row["output"] != case.interval or row["tile"] != case.tile
            or int(row["steps"]) != case.steps or int(row["warmup"]) != case.warmup
            or int(row["workers"]) != workers or float(row["skin"]) != case.skin
            or float(row["dt_fs"]) != t.dt or int(row["atoms"]) < 1
            or not isfinite(float(row["final_kinetic"]))):
        raise ValueError(f"unexpected trajectory for {t} with {workers} workers: {row}")
    for k in ("us_step", "setup_us", "first_run_us"):
        if not 0 < float(row[k]) < float("inf"):
            raise ValueError(f"invalid {k} in {row}")
    for k, dt in [("us_day", t.dt), ("us_day_1fs", 1.)]:
        if not isclose(float(row[k]), 86.4 * dt / float(row["us_step"]),
                       abs_tol=6e-9, rel_tol=1e-6):
            raise ValueError(f"incorrect rate {k} in {row}")


def run(opt):
    chosen = {} if opt.tune else read_workers(opt.workers)
    builds = {"cpu": build(*opt.cpu)}
    if not opt.tune:
        builds.update(initial=build(*opt.initial), cuda=build(*opt.cuda))
    trials = [t for suite in opt.suite for t in workloads(suite)]
    if len({t.label for t in trials}) != len(trials):
        raise ValueError("use distinct trial names")
    if opt.tune:
        trials = [replace(t, case=tuning_case(t.case)) for t in trials]
    opt.out.mkdir(parents=True)
    jobs = {t.label: list(programs(opt, t, chosen)) for t in trials}
    manifest = dict(command=shlex.join(sys.argv), builds=builds, cwd=str(Path.cwd()),
                    seed=opt.seed, cpus=opt.cpus, trials={})
    if opt.workers:
        manifest["selection"] = identity(opt.workers)
        with opt.workers.with_name("manifest.json").open() as f:
            history = json.load(f)
        if builds["cpu"]["sha256"] != history["builds"]["cpu"]["sha256"]:
            raise ValueError("CPU binary differs from the tuning run")
    for t in trials:
        records = []
        files = inputs(t.case)
        if opt.workers and history["trials"][t.label]["inputs"] != files:
            raise ValueError(f"inputs differ from tuning for {t.label}")
        for label, backend, workers, affinity in jobs[t.label]:
            args, env = invocation(builds[label]["path"], t.case, backend, workers,
                                   affinity, timestep=t.dt)
            settings = {k: v for k, v in env.items()
                        if k.startswith(("RMD_", "CUDA_")) or k == "PATH"}
            records.append(dict(build=label, command=shlex.join(args), env=settings))
        manifest["trials"][t.label] = dict(inputs=files, commands=records)
    with (opt.out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
    if not opt.tune:
        # Keep the first device compilation or cache load separate. Each
        # timed process still initializes a fresh CUDA context.
        startup = []
        for devices in opt.devices:
            for label in ("initial", "cuda"):
                first = replace(trials[0], case=replace(trials[0].case, warmup=1, steps=1))
                row = measure(builds[label]["path"], first.case, "cuda:" + devices, 1,
                              opt.cpus[0], timestep=first.dt)
                check(row, first, 1)
                startup.append(dict(row, build=label))
        save(opt.out / "startup.csv", startup)

    rng = Random(opt.seed)
    groups = defaultdict(list)
    writer = None
    with (opt.out / "trials.csv").open("x", newline="") as f:
        for rep in range(1, opt.repeats + 1):
            rng.shuffle(trials)
            for t in trials:
                group = jobs[t.label]
                # Rotate fixed randomized orders to balance early/late slots.
                if (rep - 1) % len(group) == 0:
                    rng.shuffle(group)
                group.append(group.pop(0))
                for label, backend, workers, affinity in group:
                    path = builds[label]["path"]
                    start = time.perf_counter_ns()
                    row = measure(path, t.case, backend, workers, affinity, timestep=t.dt)
                    elapsed = (time.perf_counter_ns() - start) / 1e9
                    check(row, t, workers)
                    row.update(rep=rep, trial=t.label, build=label, affinity=affinity,
                               process_s=elapsed)
                    groups[t.label, label, backend, workers].append(row)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                print(f"{rep}/{opt.repeats} {t.label}", flush=True)
    summary = [stats(groups[key]) for key in sorted(groups)]
    save(opt.out / "summary.csv", summary)
    if opt.tune:
        choices = defaultdict(list)
        for row in summary:
            choices[row["trial"], row["backend"]].append(row)
        save(opt.out / "workers.csv",
             [min(group, key=lambda x: (x["us_step"], int(x["workers"])))
              for group in choices.values()])


def arguments(parser, seed):
    """Common build checks for in-process timing and complete CLI replays."""
    parser.add_argument("out", type=Path)
    parser.add_argument("--cpu", nargs=2, metavar=("REV", "BIN"), required=True)
    parser.add_argument("--initial", nargs=2, metavar=("REV", "BIN"))
    parser.add_argument("--cuda", nargs=2, metavar=("REV", "BIN"))
    parser.add_argument("--devices", nargs="+", help="e.g. 0 0,1 for one and two GPUs")
    parser.add_argument("--cpus", required=True, help="ordered CPU IDs, comma separated")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--tune", type=int, nargs="+", help="candidate CPU worker counts")
    action.add_argument("--workers", type=Path, help="workers.csv from a tuning run")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=seed)
    opt = parser.parse_args()
    opt.cpus = [str(int(x)) for x in opt.cpus.split(",")]
    if len(opt.cpus) != len(set(opt.cpus)) or opt.repeats < 1:
        parser.error("supply distinct CPU IDs and a positive repeat count")
    if opt.tune:
        if opt.initial or opt.cuda or opt.devices:
            parser.error("--tune uses just --cpu")
        if (len(set(opt.tune)) != len(opt.tune)
                or not 1 <= min(opt.tune) <= max(opt.tune) <= len(opt.cpus)):
            parser.error("provide distinct positive worker counts with one CPU per worker")
    else:
        if not (opt.initial and opt.cuda and opt.devices):
            parser.error("a comparison requires --initial, --cuda and --devices")
        if len({gpu.label(x) for x in opt.devices}) != len(opt.devices):
            parser.error("provide distinct GPU configurations")
    return opt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", nargs="+", required=True,
                        choices=["public", "main", "held", "sustained"])
    run(arguments(parser, 103946))


if __name__ == "__main__":
    main()
