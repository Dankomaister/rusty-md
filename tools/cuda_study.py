"""Interleave unprofiled single-trajectory releases on a Linux host.

Run each family first with just --cpu and --cores, then with --confirm
pointing to the sweep directory and optional --alternate core order. For
MD the first sweep can also be from trajectory_comparison.py. Optionally
recheck the best placements at full duration with --finalists SWEEP CONFIRM.
For MD, --cross-check DIR retests each winner against placements that won
on the same system under another observation or integration schedule.
Supply the last selection directory as --workers for the release comparison. Every
build argument is a directory containing the preserved release executables.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from random import Random
import shlex
import statistics
import subprocess
import sys
import time

import script_comparison as cli
import trajectory_comparison as md

RESERVED = {"ramp.io", "stress.io", "exchange.rdf", "observations", "Fe147-late"}
COUNTERS = "output print step atoms neighbor_builds force_evaluations particle_edits to work.txt\n"


def trajectories(family):
    if family == "scaling":
        # Additional sizes explored during tuning. Each periodic supercell
        # has one list, integration clock and thermostat.
        for label, model, tile in [("carbon-4", "C", "2x2x1"), ("carbon-8", "C", "2x2x2"),
                                   ("fec-6", "FeC_set_5", "6x1x1"), ("nibn-8", "NiBN", "8x1x1"),
                                   ("fech-2", "FeCH", "2x1x1")]:
            yield md.Trial(label, md.Case("nep:" + model, 1000, "nhc", tile=tile, warmup=200)), False
        return
    for suite in ("main", "sustained", "held"):
        for trial in md.workloads(suite):
            yield trial, suite == "held"


def cases(o, stage):
    if o.family in ("md", "scaling"):
        for trial, held in trajectories(o.family):
            c = trial.case
            if stage == "sweep":
                c = md.tuning_case(c)
            elif stage == "confirm":
                limit = 5000 if c.system.startswith(("lj:", "morse:")) else 800
                c = replace(c, steps=min(c.steps, limit), warmup=min(c.warmup, limit // 4))
            yield replace(trial, case=c), held
    elif o.family == "script":
        # Deposition scripts embed the absolute slab path. For --match,
        # reference the timed input after checking it against a fresh slab.
        # Generate the scripts and all output in the new directory as usual.
        slab = o.out / "slab.xyz"
        cli.slab(slab)
        slab_root = o.out
        if getattr(o, "match", None):
            slab_root = Path(o.match[0]).resolve()
            if (slab_root / slab.name).read_bytes() != slab.read_bytes():
                raise ValueError("timed slab differs from the generated input")
        steps = 1000 if stage == "sweep" else 3000
        for label in cli.CASES:
            for case in cli.scripts(label, o.out, o.models, steps, slab_root=slab_root):
                with case.source.open("a") as source:
                    source.write(COUNTERS)
                yield case, label in RESERVED
    else:
        import cuda_growth
        for case in cuda_growth.windows(o.out, o.models, o.growth_inputs, stage, o.only):
            yield case, case.label in RESERVED


def name(case):
    if isinstance(case, cli.Script) and case.interval >= 0:
        return f"{case.label}-{case.interval}"
    return case.label


def inputs(case):
    if isinstance(case, md.Trial):
        return md.inputs(case.case)
    return [md.identity(p) for p in case.inputs]


def history(directory, binary, records):
    old = json.loads((directory / "manifest.json").read_text())
    if binary["sha256"] != old["builds"]["cpu"]["sha256"]:
        raise ValueError("the tuning run used a different frozen CPU binary")
    for trial, case in records.items():
        earlier = old["trials"][trial]
        if ([x["sha256"] for x in earlier["inputs"]] !=
                [x["sha256"] for x in case["inputs"]]):
            raise ValueError(f"{trial} inputs changed after worker selection")
    path = directory / "summary.csv"
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["build"] != "cpu":
                raise ValueError("expected a CPU tuning run")
            groups[row["trial"], row["backend"].lower()].append(row)
    for rows in groups.values():
        rows.sort(key=lambda r: (float(r["us_step"]), int(r["workers"])))
    return groups


def placement(row):
    affinity = tuple(map(int, row["affinity"].split(",")))
    if len(set(affinity)) != len(affinity) or len(affinity) != int(row["workers"]):
        raise ValueError("invalid frozen team size")
    return affinity


def quickest_script(rows):
    return min(rows, key=lambda r: (float(r["wall_s"]), int(r["workers"])))


def frozen_teams(family, rows):
    """Choose one placement per clock before collecting any comparison runs."""
    fast = placement(rows[0])  # history sorts by the sustained rate
    if family == "growth":
        return {"md": fast, "script": placement(quickest_script(rows))}
    return {family: fast}


def cross_check(tasks, previous):
    """Try the winning placements of related MD cases, keeping backends separate."""
    def group(case):
        return case.system, case.tile, case.params

    queues = defaultdict(list)
    for key, trial in tasks.items():
        queue = queues[group(trial.case)]
        for backend in ("portable", "avx512"):
            cpus = placement(previous[key, backend][0])
            job = ("cpu", backend, cpus)
            if job not in queue:
                queue.append(job)
    return {key: queues[group(t.case)].copy() for key, t in tasks.items()}


def jobs(o, case, previous, sweep=None):
    for backend in ("portable", "avx512"):
        rows = previous[name(case), backend] if previous is not None else []
        if o.workers:
            for cpus in dict.fromkeys(frozen_teams(o.family, rows).values()):
                yield "cpu", backend, cpus
                yield "cpu_fixed", backend, cpus
        elif sweep is not None:
            # A very short sweep can underrate a team that performs well on
            # a sustained segment, or miss a transient slow core entirely.
            first = sweep[name(case), backend]
            leaders = [first[0], *rows[:o.leaders]]
            if o.family == "growth":
                leaders.extend([quickest_script(first), quickest_script(rows)])
            for cpus in dict.fromkeys(map(placement, leaders)):
                yield "cpu", backend, cpus
        elif o.confirm:
            # Recheck the fastest three teams, the best team that fits
            # one CCD, and full occupancy in each specified core order.
            counts = {int(r["workers"]) for r in rows[:3]} | {len(o.cores)}
            half = [int(r["workers"]) for r in rows if int(r["workers"]) <= len(o.cores) // 2]
            if half:
                counts.add(half[0])
            for n in sorted(counts):
                yield "cpu", backend, o.cores[:n]
                if o.alternate and o.alternate[:n] != o.cores[:n]:
                    yield "cpu", backend, o.alternate[:n]
        else:
            for n in range(1, len(o.cores) + 1):
                yield "cpu", backend, o.cores[:n]
    if o.workers:
        for build in ("start", "corrected", "optimized"):
            yield build, f"cuda:{o.device}", o.cores[:1]
        if o.compare_fp64:
            yield "optimized_fp64", f"cuda:{o.device}", o.cores[:1]


def paired_jobs(tasks, queues):
    # RDF must leave all other output identical for a given team. Test
    # each team's companion as well, even if the fastest teams differ.
    for key, case in tasks.items():
        if isinstance(case, cli.Script) and case.interval >= 0:
            for other, paired in tasks.items():
                if key != other and case.label == paired.label:
                    for job in queues[other]:
                        if job not in queues[key]:
                            yield key, job


@contextmanager
def precision(build, policy):
    """Keep the caller's CUDA settings out of all reference launches."""
    key = "RMD_CUDA_PRECISION"
    saved = os.environ.pop(key, None)
    if build == "optimized":
        os.environ[key] = policy
    elif build == "optimized_fp64":
        os.environ[key] = "fp64"
    try:
        yield os.environ.get(key, "")
    finally:
        os.environ.pop(key, None)
        if saved is not None:
            os.environ[key] = saved


def measure(case, binary, backend, cpus, checks, rep, tag):
    os.sched_setaffinity(0, cpus)
    assert os.sched_getaffinity(0) == set(cpus)
    n = len(cpus)
    if isinstance(case, md.Trial):
        start = time.perf_counter_ns()
        data = md.measure(str(binary), case.case, backend, n, ",".join(map(str, cpus)),
                          timestep=case.dt)
        elapsed = (time.perf_counter_ns() - start) * 1e-9
        md.check(data, case, n)
        row = {k: data[k] for k in ("active", "atoms", "rebuilds", "entries", "final_kinetic",
                                    "setup_us", "first_run_us", "warmup")}
        row.update(steps=case.case.steps, dt_fs=case.dt, process_s=elapsed,
                   wall_s=case.case.steps * float(data["us_step"]) * 1e-6)
    elif isinstance(case, cli.Script):
        counters = case.source.with_name("work.txt")
        counters.unlink(missing_ok=True)
        data = cli.measure(case, binary, backend, n, checks, rep, tag, COUNTERS)
        row = {k: data[k] for k in ("steps", "dt_fs", "wall_s", "insertions", "deletions",
                                    "output_sha256", "rdf_sha256", "output_bytes")}
        step, atoms, builds, forces, edits = map(int, counters.read_text().split())
        assert step == case.steps and atoms == case.atoms + case.inserted - case.deleted
        # A group deletion removes both Ne atoms in one committed edit.
        commands = case.steps // 100 if case.label == "observations" else case.deleted
        assert edits == case.inserted + commands and forces == 1 + edits + step
        assert 1 + edits <= builds <= forces
        row.update(atoms=data["n0"], builds=builds, forces=forces, edits=edits)
        if tag:
            cmd = cli.command(case, binary, backend, n)
            start = time.perf_counter_ns()
            subprocess.run([*cmd[:-1], "--check", cmd[-1]], cwd=case.source.parent,
                           stdout=subprocess.DEVNULL, check=True)
            row["setup_us"] = (time.perf_counter_ns() - start) * .001
        else:
            row["setup_us"] = ""
    else:
        import cuda_growth
        row = cuda_growth.measure(case, binary, backend, cpus,
                                  f"{tag}-{backend}-{rep}" if tag and rep else None)
    if row["wall_s"] <= 0 or not math.isfinite(row["wall_s"]):
        raise ValueError("invalid elapsed time")
    us = 1e6 * row["wall_s"] / row["steps"]
    if "interval_s" in row:
        # Worker selection for the long growth run uses steady throughput.
        us = 1e6 * row["interval_s"] / (row["steps"] - row["warmup"])
    return dict(row, us_step=us, us_day_1fs=86.4 / us, us_day=86.4 * row["dt_fs"] / us)


def summary(group, repeats):
    assert len(group) == repeats
    out = {}
    for key in group[0]:
        if key in ("rep", "order", "begin_ns", "end_ns"):
            continue
        if key in ("wall_s", "interval_s", "process_s", "setup_us", "first_run_us",
                   "before_C", "after_C",
                   "us_step", "us_day", "us_day_1fs") and group[0][key] != "":
            values = [float(r[key]) for r in group]
            out[key] = statistics.median(values)
            out[key + "_mad"] = statistics.median(abs(x - out[key]) for x in values)
        else:
            values = {r[key] for r in group}
            if len(values) != 1:
                raise ValueError(f"{group[0]['trial']} {group[0]['build']} changed {key}: {values}")
            out[key] = values.pop()
    return dict(out, repeats=repeats)


def run(o):
    stage = "measure" if o.workers else "confirm" if o.confirm else "sweep"
    if o.finalists:
        stage = "finalists"
    if o.cross_check:
        stage = "cross-check"
    exe = "rmd-bench" if o.family in ("md", "scaling") else "rusty-md"
    releases = ("cpu", "cpu_fixed", "start", "corrected", "optimized") if o.workers else ("cpu",)
    builds = {key: md.identity(getattr(o, key) / exe) for key in releases}
    if o.compare_fp64:
        builds["optimized_fp64"] = builds["optimized"]
    o.out.mkdir(parents=True)
    records, tasks = {}, {}
    for case, held in cases(o, stage):
        key = name(case)
        if o.only and key not in o.only:
            continue
        tasks[key] = case
        record = dict(inputs=inputs(case), held=held)
        if isinstance(case, md.Trial):
            record.update(case=vars(case.case), dt=case.dt)
        else:
            record.update(source=md.identity(case.source), steps=case.steps)
        records[key] = record
    if not tasks or (o.only and set(tasks) != set(o.only)):
        raise ValueError("unknown or empty selection")
    path = o.workers or o.confirm or o.cross_check or (o.finalists and o.finalists[1])
    previous = history(path, builds["cpu"], records) if path else None
    sweep = history(o.finalists[0], builds["cpu"], records) if o.finalists else None
    if o.cross_check:
        queues = cross_check(tasks, previous)
    else:
        queues = {k: list(jobs(o, case, previous, sweep)) for k, case in tasks.items()}
    if any(not set(job[2]) <= set(o.cores) for q in queues.values() for job in q):
        raise ValueError("a selected placement exceeds the specified CPU set")
    controls = list(paired_jobs(tasks, queues))
    if not o.workers:
        for key, job in controls:
            queues[key].append(job)
        controls = []
    for key, group in queues.items():
        records[key]["jobs"] = group
    manifest = dict(command=shlex.join(sys.argv), builds=builds, cwd=str(Path.cwd()),
                    seed=o.seed, cores=o.cores, stage=stage, trials=records, controls=controls,
                    optimized_precision=o.optimized_precision if o.workers else None,
                    selection=md.identity(path / "summary.csv") if path else None,
                    sweep=md.identity(o.finalists[0] / "summary.csv") if o.finalists else None,
                    environment={k: v for k, v in os.environ.items()
                                 if k.startswith(("RMD_", "CUDA_"))})
    (o.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rng = Random(o.seed)
    checks, groups = defaultdict(dict), defaultdict(list)
    if controls:
        # Cross-check the companion at the frozen placement outside
        # timing. Keep an audit trail alongside the measured samples.
        matched = []
        for key, (build, backend, cpus) in controls:
            case = tasks[key]
            binary = Path(builds[build]["path"])
            check = checks[case.label, build, backend, cpus]
            with precision(build, o.optimized_precision):
                result = measure(case, binary, backend, cpus, check, 0, build)
            matched.append(dict(trial=key, build=build, backend=backend,
                                affinity=",".join(map(str, cpus)), **result))
        md.save(o.out / "companions.csv", matched)
    writer = None
    with (o.out / "raw.csv").open("x", newline="") as stream:
        order = 0
        for rep in range(o.repeats + 1):
            for key in rng.sample(list(tasks), len(tasks)):
                case, queue = tasks[key], queues[key]
                if rep == 0 or (rep - 1) % len(queue) == 0:
                    rng.shuffle(queue)
                queue.append(queue.pop(0))
                for build, backend, cpus in queue:
                    binary = Path(builds[build]["path"])
                    tag = build if o.workers else None
                    if (tag and o.family == "growth" and backend in ("avx512", "portable")
                            and cpus != placement(previous[key, backend][0])):
                        # The second placement produces its own frame and event files.
                        tag += "_script"
                    check = checks[case.label, build, backend, cpus]
                    if o.sensor:
                        before = int(o.sensor.read_text()) / 1000.
                    with precision(build, o.optimized_precision) as setting:
                        # Wall-clock brackets allow comparison with independent
                        # device telemetry. They include setup and validation.
                        # Keep the actual timers in the benchmark and drivers.
                        start = time.time_ns()
                        result = measure(case, binary, backend, cpus, check, rep, tag)
                        result.update(begin_ns=start, end_ns=time.time_ns())
                    if o.sensor:
                        result.update(before_C=before, after_C=int(o.sensor.read_text()) / 1000.)
                    row = dict(order=order, trial=key, selection=key, family=o.family,
                               held=records[key]["held"], rep=rep, build=build, backend=backend,
                               requested_precision=setting,
                               workers=len(cpus), affinity=",".join(map(str, cpus)), **result)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    order += 1
                    if rep:
                        groups[key, build, backend, cpus].append(row)
                print(f"{rep}/{o.repeats} {key}", flush=True)
    rows = [summary(groups[k], o.repeats) for k in sorted(groups)]
    md.save(o.out / "summary.csv", rows)
    if not o.workers:
        ranked = defaultdict(list)
        for row in rows:
            ranked[row["trial"], row["backend"]].append(row)
        md.save(o.out / "workers.csv",
                [min(group, key=lambda x: (x["us_step"], x["workers"]))
                 for group in ranked.values()])
        if o.family == "growth":
            md.save(o.out / "script-workers.csv",
                    [quickest_script(group) for group in ranked.values()])


def core_list(text):
    cpus = tuple(map(int, text.split(",")))
    if not cpus or len(set(cpus)) != len(cpus) or not set(cpus) <= os.sched_getaffinity(0):
        raise argparse.ArgumentTypeError("specify distinct available logical CPUs")
    return cpus


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["md", "script", "growth", "scaling"])
    p.add_argument("out", type=Path)
    p.add_argument("--cores", type=core_list, required=True)
    p.add_argument("--alternate", type=core_list)
    p.add_argument("--cpu", type=Path, required=True)
    for label in ("cpu-fixed", "start", "corrected", "optimized"):
        p.add_argument("--" + label, type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--optimized-precision", choices=("fp64", "mixed"), default="mixed")
    p.add_argument("--compare-fp64", action="store_true",
                   help="also interleave the optimized release with FP64 forced")
    p.add_argument("--models", type=Path, default=Path("assets/nep"))
    p.add_argument("--growth-inputs", type=Path)
    p.add_argument("--sensor", type=Path, help="optional hwmon temperature file in millidegrees C")
    phase = p.add_mutually_exclusive_group()
    phase.add_argument("--confirm", type=Path)
    phase.add_argument("--finalists", nargs=2, type=Path, metavar=("SWEEP", "CONFIRM"))
    phase.add_argument("--cross-check", type=Path, metavar="MD_FINALISTS")
    phase.add_argument("--workers", type=Path)
    p.add_argument("--leaders", type=int,
                   help="recheck this many confirmed placements per backend with --finalists (default 2)")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=513986)
    p.add_argument("--only", nargs="+")
    options = p.parse_args()
    if not __debug__ or options.repeats < 1:
        p.error("require Python assertions and at least one measured repetition")
    if options.cross_check and options.family != "md":
        p.error("--cross-check requires MD trajectories")
    if options.workers and not all((options.cpu_fixed, options.start,
                                    options.corrected, options.optimized)):
        p.error("need all five release directories")
    if options.compare_fp64 and (not options.workers or options.optimized_precision != "mixed"):
        p.error("--compare-fp64 requires a mixed release comparison")
    if options.leaders is None:
        options.leaders = 2
    elif not options.finalists or options.leaders < 1:
        p.error("--leaders requires --finalists and a positive count")
    if options.family == "growth" and options.growth_inputs is None:
        p.error("supply the checked growth snapshots with --growth-inputs")
    if options.alternate and set(options.alternate) != set(options.cores):
        p.error("--alternate must permute the same cores")
    options.out = options.out.resolve()
    options.models = options.models.resolve()
    run(options)
