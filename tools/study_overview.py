"""Verify a three-revision timing summary and reproduce the time-change table.

The three revision prefixes name the start (S), correction (C) and optimization
(O) in that order. Compare medians within each setting before combining ratios.
The default expects the full --matrix plan. Use --occupancy for the separate
density and clusters sweeps on both CPU backends, or --sheets for the Gr/hBN
comparison. --complete includes all supplementary suites at their reported
worker counts. --work also reports how the ratios change when requiring equal
list counts, printed kinetic energy and active force workers in turn.
"""
import argparse
from collections import defaultdict
import csv
from math import isclose, isfinite
from statistics import geometric_mean
import sys

from study import MATRIX, SUITES


def group(suite, case):
    family = {"extra": "nep", "held-extra": "held"}.get(suite, suite)
    if family in ("held", "translated", "reserved", "held-final", "held-tilted"):
        kind = "pairs" if case.system.startswith(("lj:", "morse:")) else "NEP"
        return f"{family} {kind}"
    return family


def expected(matrix):
    # Include the benchmark driver's defaults explicitly to detect a change
    # of parameters across revisions or in a regenerated study.
    defaults = {"lj": "0.01032:3.405:8.5", "morse": "0.0108:1.55:3.8:8.5"}
    for suites, budgets in matrix:
        for suite in suites:
            for case in SUITES[suite]:
                params = case.params or defaults.get(case.system.split(":")[0], "")
                for n in budgets:
                    for cpu in ("Portable", "Avx512"):
                        yield (case.system, case.tile, params, cpu, n, case.ensemble,
                               case.skin, case.interval, case.warmup, case.steps), group(suite, case)


def collect(rows, prefixes, matrix=MATRIX, *, work=None):
    data = defaultdict(dict)
    for row in rows:
        key = (row["case"], row["tile"], row["pair"], row["backend"], int(row["workers"]),
               row["ensemble"], float(row["skin"]), row["output"], int(row["warmup"]),
               int(row["steps"]))
        rev = row["revision"]
        if rev in data[key]:
            raise ValueError(f"{key} duplicate row for {rev}")
        us = float(row["median_us_step"])
        builds = int(row["rebuilds"])
        # Both derived columns are printed to six decimal places.
        if not (isfinite(us) and us > 0 and 0 <= builds <= key[-1] and
                isclose(86.4 / us, float(row["median_us_day"]), rel_tol=0, abs_tol=5.1e-7) and
                isclose(100 * builds / key[-1], float(row["rebuild_pct"]),
                        rel_tol=0, abs_tol=5.1e-7)):
            raise ValueError(f"{key} invalid time, throughput or rebuild fraction")
        repeats, atoms = int(row["repeats"]), int(row["atoms"])
        active, entries = int(row["active"]), int(row["entries"])
        kinetic = float(row["final_kinetic"])
        if not (repeats > 0 and atoms > 0 and 1 <= active <= key[4] and entries >= 0
                and isfinite(kinetic) and kinetic >= 0):
            raise ValueError(f"{key} invalid work counts or kinetic energy")
        matched = atoms, row["cpus"], repeats
        counters = builds, entries, row["final_kinetic"], active
        data[key][rev] = us, matched, counters
    revisions = set().union(*data.values())
    matches = [[rev for rev in revisions if rev.startswith(p)] for p in prefixes]
    if any(len(m) != 1 for m in matches):
        raise ValueError(f"unmatched or ambiguous prefix in {prefixes} for {revisions}")
    order = [m[0] for m in matches]
    if len(order) != 3 or len(revisions) != 3 or set(order) != revisions:
        raise ValueError(f"specify three distinct revision prefixes for {revisions}")
    groups = defaultdict(lambda: defaultdict(list))
    for key, suite in expected(matrix):
        trial = data.pop(key, {})
        if trial.keys() != revisions or len({v[1] for v in trial.values()}) != 1:
            raise ValueError(f"{key} missing or mismatched trials")
        times = tuple(trial[r][0] for r in order)
        groups[suite][key[3]].append(times)
        if work is not None:
            # Nested subsets, always keeping the unfiltered comparison.
            work["All"].append(times)
            counts = [trial[r][2] for r in order]
            for i, label in enumerate(["Same builds and entries", "Also K", "Also active"], 2):
                if len({c[:i] for c in counts}) != 1:
                    break
                work[label].append(times)
    if data:
        raise ValueError(f"unexpected setting {next(iter(data))}")
    return groups


def changes(trials):
    for i, j in [(1, 0), (2, 0), (2, 1)]:
        ratio = geometric_mean(t[i] / t[j] for t in trials)
        yield f"{100 * (ratio - 1):+.2f}"
    yield str(sum(o < s for s, _, o in trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", help="output of summarize.py --relative-to START")
    parser.add_argument("prefix", nargs=3, metavar="REV")
    plan = parser.add_mutually_exclusive_group()
    plan.add_argument("--occupancy", action="store_true",
                      help="verify the separate density and clusters sweep at 1 and 8 workers")
    plan.add_argument("--sheets", action="store_true",
                      help="verify the separate periodic sheets at 1, 4 and 8 workers")
    plan.add_argument("--complete", action="store_true",
                      help="verify the matrix plus occupancy, training, sheets and fragments")
    parser.add_argument("--work", action="store_true",
                        help="include time changes at matching work counts")
    args = parser.parse_args()
    matrix = MATRIX
    if args.complete:
        matrix = [*MATRIX,
                  (("density", "clusters", "motifs", "mixtures", "shifts", "layers"), (1, 8)),
                  (("sheets", "fragments"), (1, 4, 8))]
    if args.occupancy:
        matrix = [(("density", "clusters"), (1, 8))]
    if args.sheets:
        matrix = [(("sheets",), (1, 4, 8))]
    work = defaultdict(list) if args.work else None
    with open(args.summary, newline="") as stream:
        groups = collect(csv.DictReader(stream), args.prefix, matrix, work=work)
    print("| Suite | N | P C/S | P O/S | P O/C | P wins | V C/S | V O/S | V O/C | V wins |")
    print("| --- |" + " ---: |" * 9)
    for name, cpus in groups.items():
        p, v = cpus["Portable"], cpus["Avx512"]
        print("|", " | ".join([name, str(len(p)), *changes(p), *changes(v)]), "|")
    trials = [t for cpus in groups.values() for series in cpus.values() for t in series]
    wins = sum(o < min(s, c) for s, c, o in trials)
    print(f"{wins}/{len(trials)} settings faster than both baselines", file=sys.stderr)
    if work:
        print("\n| Matched across all revisions | N | C/S | O/S | O/C | O beats S |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for label, subset in work.items():
            print("|", " | ".join([label, str(len(subset)), *changes(subset)]), "|")


if __name__ == "__main__":
    main()
