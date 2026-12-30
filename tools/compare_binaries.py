"""Interleave rmd-bench builds expected to do identical work.

Request one or more systems and their base step counts with --case.
Stdout is the same raw CSV as benchmark.py. Stderr reports the median
paired change in time, so negative numbers mean a shorter trajectory run.
"""
import argparse
import csv
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
import sys

import cuda_selection as gpu
from benchmark import Case, measure


def compare(programs, cases, backend, cpus, repeats, traces=None):
    rng = Random(89222)
    writer = None
    work = {}
    deltas = {key: [] for key in cases}
    for rep in range(1, repeats + 1):
        for case, n in rng.sample(cases, len(cases)):
            key = case, n
            placement = ",".join(cpus[:n])
            times = {}
            for label in rng.sample(list(programs), len(programs)):
                trace = None
                if traces:
                    trace = traces / f"{cases.index(key)}-{label}-{rep}.csv"
                row = measure(programs[label], case, backend, n, placement, trace=trace)
                counts = tuple(row[k] for k in ("active", "rebuilds", "entries", "final_kinetic"))
                if work.setdefault(key, counts) != counts:
                    raise ValueError(f"{key} work or final kinetic energy changed "
                                     f"from {work[key]} to {counts}")
                t = float(row["us_step"])
                if not isfinite(t) or t <= 0:
                    raise ValueError(f"invalid time for {key}")
                times[label] = t
                row.update(rep=rep, revision=label, cpus=placement)
                if trace:
                    if not trace.exists():
                        raise ValueError(f"{label} needs a profile-workers build")
                    row.update(trace=trace.name)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
            deltas[key].append(100 * (times["after"] / times["before"] - 1))

    for (case, n), changes in deltas.items():
        med = median(changes)
        mad = median(abs(x - med) for x in changes)
        print(f"{case.system} {backend} × {n} skin {case.skin} {case.steps} steps, "
              f"paired time change {med:+.2f}% (MAD {mad:.2f} pp)", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--historical", type=Path, help="also measure an older release")
    parser.add_argument("--traces", type=Path, help="write profile-workers traces to a new directory")
    parser.add_argument("--skins", nargs="+", type=float, default=[0.6])
    parser.add_argument("--ensemble", default="nve", help="rmd-bench ensemble specification")
    parser.add_argument("--case", nargs=2, action="append", required=True,
                        metavar=("SYSTEM", "STEPS"))
    parser.add_argument("--backend", choices=("portable", "avx512", "cuda"), default="portable")
    parser.add_argument("--devices", help="CUDA ordinal or list, e.g. 0 or 0,1")
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1])
    parser.add_argument("--cpus", help="comma-separated CPU IDs for Linux taskset")
    parser.add_argument("--repeats", type=int, default=7)
    opt = parser.parse_args()
    requested = gpu.requested(parser, opt.devices, [opt.backend])
    if requested:
        if opt.workers != [1] or opt.traces:
            parser.error("CUDA needs one host worker and uses CUPTI for tracing")
        opt.backend = requested
    cpus = opt.cpus.split(",") if opt.cpus else []
    if min(opt.workers + opt.multipliers + [opt.repeats]) < 1:
        parser.error("use positive worker counts, multipliers and repeats")
    if cpus and (len(cpus) < max(opt.workers) or len(set(cpus)) != len(cpus)):
        parser.error("provide distinct CPUs for every worker")
    if not all(isfinite(x) and x >= 0 for x in opt.skins):
        parser.error("use nonnegative finite skins")
    try:
        cases = [(Case(name, int(steps) * d, opt.ensemble, skin), n) for name, steps in opt.case
                 for n in opt.workers for d in opt.multipliers for skin in opt.skins]
    except ValueError:
        parser.error("expected an integer step count for each case")
    if any(case.steps < 1 for case, _ in cases) or len(set(cases)) != len(cases):
        parser.error("expected unique cases with positive step counts")
    programs = dict(before=opt.before.resolve(), after=opt.after.resolve())
    if opt.historical:
        programs["historical"] = opt.historical.resolve()
    if opt.traces:
        opt.traces.mkdir(parents=True)
    compare(programs, cases, opt.backend, cpus, opt.repeats, opt.traces)


if __name__ == "__main__":
    main()
