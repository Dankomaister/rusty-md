"""Profile cuda_study workloads outside timing. The executable never changes.

Each MD case gets a concurrent replay trace and a separately traced diagnostic
with its own rebuild log. Only the diagnostic assigns kernels to rebuild steps.
Script totals include initialization, analysis, editing and all output.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from dataclasses import replace
from fnmatch import fnmatchcase
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import median
import subprocess
import sys

from benchmark import invocation
from cuda_resize import KICKS, drift_indices
from cuda_selection import require as check_device
from cuda_study import cases, inputs, md, measure, name
from cuda_trace import load, memory, read_rebuilds, summarize, totals

TOOLS = Path(__file__).resolve().parent

PHASES = {
    "setup": "lattice initialize configure check_input nep_prepare nep_check prepare_pair",
    "neighbors": "candidate_rows slab_index slab_rows neighbors",
    "pair_build": "slab_lj slab_morse",
    "geometry": "nep_geometry*",
    "project": "nep_bonds* nep_mono* nep_project_*",
    "network": ("nep_moments nep_invariants nep_neural nep_adjoint* nep_derivatives "
                "nep_radial_map nep_network_* nep_batch_*"),
    "backward": "nep_backward*",
    "refine": "nep_refine",
    "gather": "nep_assemble nep_assemble_groups nep_kick",
    "pairs": "lennard_jones* morse* screen_lj screen_morse",
    "integrate": "control ramp drift* kick refresh_kinetic finish* scale",
    "join": "join",
    "edits": "draw_region* place* commit_event plan_change pack_rows change_extent copy_rows",
    "analysis": ("cell_queries sampling_status measure peak rdf_index histogram replay_shells average commit_rdf "
                 "region_setup contains* publish isolate_rows isolate_edges observation scalar "
                 "predicate capture summary group_offsets moments"),
}


def phases(kernels, total):
    """Assign each whole kernel to one phase. Preserve measured gaps separately."""
    times = dict.fromkeys(PHASES, 0.)
    for row in kernels:
        key = row["kernel"]
        matches = [p for p, patterns in PHASES.items()
                   if any(fnmatchcase(key, pattern) for pattern in patterns.split())]
        if len(matches) != 1:
            raise ValueError(f"{key} has {len(matches)} phase assignments")
        times[matches[0]] += row["us_step"]
    if not math.isclose(sum(times.values()), total, rel_tol=1e-8):
        raise ValueError("phase times disagree with summed kernel activity")
    return times


def group(events, field):
    return [r for r in events if r["kind"] == field]


def intervals(active, launches):
    """Keep positive gaps and overlapping graph timestamps separate."""
    gap = overlap = pairs = internal = between = 0
    for i, current in enumerate(active):
        if current["end_ns"] <= current["start_ns"]:
            raise ValueError("invalid kernel duration")
        if not i:
            continue
        previous = active[i - 1]
        delta = current["start_ns"] - previous["end_ns"]
        if delta >= 0:
            gap += delta
            if previous["node"] and current["node"]:
                if previous["corr"] == current["corr"]:
                    internal += delta
                else:
                    between += delta
            continue
        # CUPTI's graph timestamp intervals can intersect even for
        # consecutive dependent nodes. Require unambiguous node order
        # and a common stream and launch, and account for every ns.
        if not (previous["end_ns"] < current["end_ns"]
                and previous["start_ns"] < current["start_ns"]
                and (i < 2 or active[i - 2]["end_ns"] <= current["start_ns"])
                and previous["node"] and current["node"] and previous["node"] != current["node"]
                and previous.get("corr") == current.get("corr") in launches
                and previous.get("stream") == current.get("stream") is not None):
            raise ValueError("ambiguous overlapping CUDA activities")
        pairs += 1
        overlap -= delta
    return gap / 1000, overlap / 1000, pairs, internal / 1000, between / 1000


def graph_activity(rows, api, launches):
    """Measure whole captures and identify replays by their ordered CUPTI nodes."""
    begin = None
    elapsed = 0
    for r in api:
        if r["name"].startswith("cuStreamBeginCapture"):
            if begin is not None:
                raise ValueError("overlapping stream captures")
            begin = r["start_ns"]
        if r["name"].startswith("cuStreamEndCapture"):
            if begin is None or r["end_ns"] < begin:
                raise ValueError("unmatched end of stream capture")
            elapsed += r["end_ns"] - begin
            begin = None
    if begin is not None:
        raise ValueError("incomplete stream capture")

    nodes = defaultdict(list)
    for r in rows:
        if r["kind"] == "kernel" and r["node"]:
            if r.get("corr") not in launches:
                raise ValueError("graph node without a matching launch")
            nodes[r["corr"]].append((r["node"], r["name"]))
    distinct = len({tuple(sequence) for sequence in nodes.values()})
    return dict(capture_span_us=elapsed / 1000,
                instantiate_us=sum(r["us"] for r in api if r["name"].startswith("cuGraphInstantiate")),
                kernel_sequences=distinct, repeated_sequences=len(nodes) - distinct)


def report(rows, active, peaks, device, steps):
    if not active or {r["device"] for r in active} != {device} or set(peaks) != {device}:
        raise ValueError(f"expected CUDA activity on device {device}")
    us = sum(r["us"] for r in active)
    span = (active[-1]["end_ns"] - active[0]["start_ns"]) / 1000
    api = group(rows, "api")
    copies, transfers = Counter(), Counter()
    for r in group(rows, "copy"):
        copies[r["name"]] += r["bytes"]
        transfers[r["name"]] += 1
    stages = ("cuStreamBeginCapture", "cuStreamEndCapture", "cuGraphInstantiate")
    graphs = [r for r in api if r["name"] == "cuGraphLaunch"]
    launches = {r["corr"] for r in graphs if r.get("corr")}
    if len(launches) != len(graphs):
        raise ValueError("missing or duplicate graph launch correlation")
    activity = graph_activity(rows, api, launches)
    gap, overlap, pairs, internal, between = intervals(active, launches)
    if abs(span - (us + gap - overlap)) > 1e-4:
        raise ValueError("kernel time, gaps and overlaps do not reconcile to the trace span")
    counts = dict(steps=steps, kernels=len(active), kernel_us_step=us / steps,
                  span_us_step=span / steps, gap_us_step=gap / steps,
                  within_graph_gap_us_step=internal / steps,
                  between_graph_gap_us_step=between / steps,
                  overlap_us_step=overlap / steps, overlapping_pairs=pairs,
                  graph_nodes=sum(bool(r["node"]) for r in active),
                  graphs=len(graphs), graph_api_us=sum(r["us"] for r in graphs),
                  captures=sum(r["name"].startswith("cuStreamBeginCapture") for r in api),
                  capture_us=sum(r["us"] for r in api if r["name"].startswith(stages)),
                  allocations=sum(r["name"] == "allocate" for r in group(rows, "memory")),
                  peak_bytes=peaks[device], sync=len(group(rows, "sync")),
                  HtoD=copies["HtoD"], DtoH=copies["DtoH"], DtoD=copies["DtoD"],
                  HtoD_calls=transfers["HtoD"], DtoH_calls=transfers["DtoH"],
                  DtoD_calls=transfers["DtoD"], **activity)
    times = defaultdict(list)
    for r in active:
        times[r["name"]].append(r["us"])
    kernels = [dict(kernel=k, calls=len(v), us_step=sum(v)/steps, median_us=median(v))
               for k, v in sorted(times.items(), key=lambda p: -sum(p[1]))]
    return counts, kernels


def trajectory(o, b, root, trial):
    c = replace(trial.case, steps=o.steps, warmup=o.warmup)
    trial = replace(trial, case=c)
    command, env = invocation(str(b), c, o.backend, 1, str(o.core), timestep=trial.dt)
    journal = root / "rebuilds"
    diagnostic = root / "diagnostic.csv"
    activity = root / "activity.csv"
    for path in (diagnostic, activity):
        flags = dict(env, RMD_REBUILD_STEPS=str(journal)) if path == diagnostic else env
        run = subprocess.run([TOOLS / "cuda-trace.sh", path, *command],
                             env=flags, capture_output=True, text=True)
        path.with_suffix(".out").write_text(run.stdout)
        path.with_suffix(".err").write_text(run.stderr)
        run.check_returncode()
        if path == diagnostic:
            with path.with_suffix(".summary").open("x") as f, redirect_stdout(f):
                summarize(load(path), o.warmup, o.steps, False, journal, True, same_run=path)
            markers = read_rebuilds(journal, o.warmup + o.steps)
            replay, = re.findall(r"diagnostic (\d+) steps, (\d+) rebuilds after setup, "
                                 r"final kinetic (\S+)", run.stderr)
        else:
            row, = csv.DictReader(io.StringIO(run.stdout))
            md.check(row, trial, 1)
            check_device(row, str(o.device))
    if (replay != (str(o.warmup + o.steps), str(len(markers)), row["final_kinetic"]) or
            int(row["rebuilds"]) != sum(s > o.warmup for s in markers)):
        raise ValueError(f"{trial.label} activity and stepwise replay differ")
    rows = load(activity)
    with activity.with_suffix(".summary").open("x") as f, redirect_stdout(f):
        # The exact replay is only needed for storage growth. Do not use
        # the replay's rebuild times to label ordinary steps in this trace.
        resumed = any(r["kind"] == "kernel" and not r["node"] and
                      r["name"] in KICKS for r in rows)
        if resumed:
            active, peaks = summarize(rows, o.warmup, o.steps, False, journal, True,
                                      diagnostic, c.interval)
        else:
            active, peaks = summarize(rows, o.warmup, o.steps, c.interval == "0", None, True)
    work = dict(rebuilds=row["rebuilds"], entries=row["entries"], edits=0, atoms=row["atoms"],
                warmup=o.warmup, dt_fs=row["dt_fs"], final_kinetic=row["final_kinetic"])
    return work, report(rows, active, peaks, o.device, o.steps)


def script(o, b, root, case, checks):
    path = root / "activity.csv"
    # Protocol cases take the binary's directory and append the CLI name.
    exe = root / "rusty-md"
    # Preserve the script harness's working directory, output and assertions.
    args = [str(TOOLS / "cuda-trace.sh"), str(path), str(b)]
    exe.write_text('#!/bin/sh\nexec ' + shlex.join(args) + ' "$@"\n')
    exe.chmod(0o700)
    row = measure(case, exe, o.backend, (o.core,), checks, 0, None)
    rows = load(path)
    active = group(rows, "kernel")
    with path.with_suffix(".summary").open("x") as f, redirect_stdout(f):
        totals(rows)
        peaks = memory(rows, True)
    if len(drift_indices(active)) < row["steps"]:
        raise ValueError("missing integration kernels from script trace")
    if o.family == "growth":
        from cuda_growth import FIELDS
        last = (case.source.parent / "diagnostics.txt").read_text().splitlines()[-1]
        builds = dict(zip(FIELDS, last.split(), strict=True))["builds"]
    else:
        builds = row["builds"]
    if int(builds) != row["builds"]:
        raise ValueError("script trace and final work record disagree")
    work = {k: row[k] for k in ("atoms", "dt_fs", "builds", "forces", "edits", "insertions",
                                "deletions", "output_bytes", "output_sha256", "rdf_sha256",
                                "warmup", "final_kinetic", "attempts") if k in row}
    work.update(rebuilds=builds, entries="", interval_rebuilds=row.get("rebuilds", ""))
    return work, report(rows, active, peaks, o.device, row["steps"])


def compare_scripts(directory, build, info, records):
    """Match complete script traces to every timed repetition of the same binary."""
    data = json.loads((directory / "manifest.json").read_text())
    if data["stage"] != "measure" or data["builds"][build]["sha256"] != info["binary"]["sha256"]:
        raise ValueError("trace and timing need the same measured release")
    path = directory / "raw.csv"
    runs = defaultdict(list)
    with path.open() as stream:
        for r in csv.DictReader(stream):
            if r["build"] == build:
                runs[r["trial"]].append(r)
    for record in records:
        key = record["trial"]
        trial = data["trials"][key]
        if (trial["source"]["sha256"] != info["sources"][key]["sha256"] or
                [x["sha256"] for x in trial["inputs"]] !=
                [x["sha256"] for x in info["inputs"][key]]):
            raise ValueError(f"{key} changed script or inputs")
        if not any(int(r["rep"]) > 0 for r in runs[key]):
            raise ValueError(f"{key} missing timing")
        for r in runs[key]:
            if (r["backend"] != f"cuda:{info['device']}" or
                    (r["requested_precision"] or "fp64") != record["policy"]):
                raise ValueError(f"{key} changed device or precision")
            for field in ("family", "held", "steps", "atoms", "dt_fs", "builds", "forces", "edits",
                          "insertions", "deletions", "output_bytes", "output_sha256", "rdf_sha256",
                          "warmup", "attempts", "final_kinetic", "rebuilds"):
                traced = "interval_rebuilds" if field == "rebuilds" else field
                if r.get(field, "") != str(record.get(traced, "")):
                    raise ValueError(f"{key} {build} trace changed {field} vs run {r['rep']}")
    return md.identity(path)


def process_memory(o, b, root, case, work, checks):
    """Run the same work without CUPTI and sample process memory through NVML."""
    dst = root / "memory"
    dst.mkdir()
    path = (dst / "samples.csv").resolve()
    exe = (dst / b.name).resolve()
    args = [sys.executable, "-B", str(TOOLS / "cuda_memory.py"), "--devices", str(o.device),
            "--interval-ms", "2", str(path), str(b)]
    exe.write_text('#!/bin/sh\nexec ' + shlex.join(args) + ' "$@"\n')
    exe.chmod(0o700)
    if isinstance(case, md.Trial):
        case = replace(case, case=replace(case.case, steps=o.steps, warmup=o.warmup))
        fields = ("atoms", "warmup", "rebuilds", "entries", "final_kinetic")
    else:
        fields = ("atoms", "builds", "forces", "edits", "output_bytes", "output_sha256", "rdf_sha256")
    row = measure(case, exe, o.backend, (o.core,), checks, 0, None)
    for k in fields:
        if str(row.get(k, "")) != str(work.get(k, "")):
            raise ValueError(f"{name(case)} NVML run changed {k}")
    with path.open() as stream:
        sizes = [int(r["used_bytes"]) for r in csv.DictReader(stream)]
    return dict(process_peak_bytes=max(sizes), memory_samples=sum(x > 0 for x in sizes),
                memory_sha256=md.identity(path)["sha256"])


def main(o):
    o.out.mkdir(parents=True)
    b = (o.release / ("rmd-bench" if o.family in ("md", "scaling") else "rusty-md")).resolve()
    o.backend = f"cuda:{o.device}"
    os.environ["RMD_CUDA_PRECISION"] = o.policy
    os.sched_setaffinity(0, [o.core])
    jobs = [(c, held) for c, held in cases(o, "measure") if (o.include_held or not held)
            and (not o.only or name(c) in o.only)]
    if not jobs or (o.only and set(o.only) != {name(c) for c, _ in jobs}):
        raise ValueError("unknown or reserved workloads")
    info = dict(command=shlex.join(sys.argv), binary=md.identity(b), device=o.device,
                inputs={name(c): inputs(c) for c, _ in jobs})
    if o.family in ("script", "growth"):
        info["sources"] = {name(c): md.identity(c.source) for c, _ in jobs}
    (o.out / "manifest.json").write_text(json.dumps(info, indent=2))
    calls, totals_by_case, breakdown, checks = [], [], [], defaultdict(dict)
    for case, held in jobs:
        key = name(case)
        root = o.out / ("trace-" + key)
        root.mkdir()
        if isinstance(case, md.Trial):
            result = trajectory(o, b, root, case)
        else:
            result = script(o, b, root, case, checks[case.label])
        work, (counts, stages) = result
        if o.memory:
            work.update(process_memory(o, b, root, case, work, checks[case.label]))
        fields = dict(family=o.family, trial=key, held=held, policy=o.policy)
        digest = md.identity(root / "activity.csv")["sha256"]
        totals_by_case.append(dict(**fields, **work, **counts, trace_sha256=digest))
        breakdown.append(dict(**fields, **phases(stages, counts["kernel_us_step"])))
        calls.extend(dict(**fields, **s) for s in stages)
        print(key, f"{counts['kernel_us_step']:.3f} kernel us/step",
              f"{counts['gap_us_step']:.3f} gap us/step",
              f"{counts['overlap_us_step']:.3f} overlap us/step", flush=True)
    if o.match:
        directory, build = o.match
        info["matched"] = compare_scripts(Path(directory), build, info, totals_by_case)
        (o.out / "manifest.json").write_text(json.dumps(info, indent=2))
    md.save(o.out / "activity.csv", totals_by_case)
    md.save(o.out / "kernels.csv", calls)
    md.save(o.out / "phases.csv", breakdown)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=["md", "script", "growth", "scaling"])
    p.add_argument("out", type=Path)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--models", type=Path, default=Path("assets/nep"))
    p.add_argument("--growth-inputs", type=Path)
    p.add_argument("--policy", choices=["fp64", "mixed"], default="fp64")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--core", type=int, default=0)
    p.add_argument("--steps", type=int, default=250, help="steps per MD profile")
    p.add_argument("--warmup", type=int, default=50, help="warmup per MD profile")
    p.add_argument("--include-held", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--match", nargs=2, metavar=("TIMINGS", "BUILD"),
                   help="check full scripts against this cuda_study.py release")
    p.add_argument("--memory", action="store_true",
                   help="repeat each workload outside CUPTI and sample process memory at 2 ms")
    options = p.parse_args()
    if not __debug__ or options.steps < 1 or options.warmup < 1:
        p.error("require Python assertions and positive step counts")
    if options.family == "growth" and options.growth_inputs is None:
        p.error("specify --growth-inputs")
    if options.match and options.family not in ("script", "growth"):
        p.error("--match requires a complete script trace")
    options.out = options.out.resolve()
    options.models = options.models.resolve()
    main(options)
