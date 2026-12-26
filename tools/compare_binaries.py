"""Interleave two rmd-bench builds expected to do identical NVE work.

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

from benchmark import Case, measure


def compare(programs, cases, backend, cpus, repeats):
    rng = Random(89222)
    writer = None
    work = {}
    deltas = {key: [] for key in cases}
    for rep in range(1, repeats + 1):
        for case, n in rng.sample(cases, len(cases)):
            key = case, n
            placement = ",".join(cpus[:n])
            times = {}
            for index in rng.sample([0, 1], 2):
                row = measure(programs[index], case, backend, n, placement)
                counts = tuple(row[k] for k in ("active", "rebuilds", "entries", "final_kinetic"))
                if work.setdefault(key, counts) != counts:
                    raise ValueError(f"{key} work or final kinetic energy changed "
                                     f"from {work[key]} to {counts}")
                t = float(row["us_step"])
                if not isfinite(t) or t <= 0:
                    raise ValueError(f"invalid time for {key}")
                times[index] = t
                row.update(rep=rep, revision=("before", "after")[index], cpus=placement)
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                sys.stdout.flush()
            deltas[key].append(100 * (times[1] / times[0] - 1))

    for (case, n), changes in deltas.items():
        med = median(changes)
        mad = median(abs(x - med) for x in changes)
        print(f"{case.system} {backend} × {n} {case.steps} steps, "
              f"paired time change {med:+.2f}% (MAD {mad:.2f} pp)", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--case", nargs=2, action="append", required=True,
                        metavar=("SYSTEM", "STEPS"))
    parser.add_argument("--backend", choices=("portable", "avx512"), default="portable")
    parser.add_argument("--workers", type=int, nargs="+", default=[1])
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1])
    parser.add_argument("--cpus", help="comma-separated CPU IDs for Linux taskset")
    parser.add_argument("--repeats", type=int, default=7)
    opt = parser.parse_args()
    cpus = opt.cpus.split(",") if opt.cpus else []
    if min(opt.workers + opt.multipliers + [opt.repeats]) < 1:
        parser.error("use positive worker counts, multipliers and repeats")
    if cpus and len(cpus) < max(opt.workers):
        parser.error("not enough CPUs to pin every worker")
    try:
        cases = [(Case(name, int(steps) * d), n) for name, steps in opt.case
                 for n in opt.workers for d in opt.multipliers]
    except ValueError:
        parser.error("expected an integer step count for each case")
    if any(case.steps < 1 for case, _ in cases) or len(set(cases)) != len(cases):
        parser.error("expected unique cases with positive step counts")
    compare((opt.before.resolve(), opt.after.resolve()), cases, opt.backend, cpus, opt.repeats)


if __name__ == "__main__":
    main()
