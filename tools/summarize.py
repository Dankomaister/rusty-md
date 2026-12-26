"""Summarize interleaved rusty-md benchmark CSV files without filtering outliers."""
import argparse
import csv
from math import isfinite
from statistics import median
import sys


def summarize(files, expected, relative_to=None):
    identity = ("case", "tile", "atoms", "pair", "backend", "workers", "cpus",
                "ensemble", "skin", "output", "warmup", "steps", "revision")
    checks = ("active", "rebuilds", "entries", "final_kinetic")
    groups = {}
    layouts = None
    paired = {}
    for filename in files:
        with open(filename, newline="") as file:
            reader = csv.DictReader(file)
            shuffled = "layout_seed" in (reader.fieldnames or [])
            if layouts is None:
                layouts = shuffled
                if layouts:
                    identity = (*identity[:-1], "layout_seed", "revision")
            elif layouts != shuffled:
                raise ValueError("keep shuffled layouts separate from normal throughput runs")
            for row in reader:
                key = tuple(row[k] for k in identity)
                check = tuple(row[k] for k in checks)
                first, times = groups.setdefault(key, (check, []))
                if first != check:
                    raise ValueError(f"{key} repeated runs disagree: {first} vs {check}")
                value = float(row["us_step"])
                if value <= 0 or not isfinite(value):
                    raise ValueError(f"invalid time in {row}")
                times.append(value)
                if relative_to:
                    reps = paired.setdefault(key, {})
                    rep = int(row["rep"])
                    if rep in reps:
                        raise ValueError(f"{key} repeat {rep} appears more than once")
                    reps[rep] = value

    extra = []
    if relative_to:
        matches = {key[-1] for key in groups if key[-1].startswith(relative_to)}
        if len(matches) != 1:
            raise ValueError(f"ambiguous or missing baseline {relative_to}: {matches}")
        baseline = matches.pop()
        extra = ["rebuild_pct", "paired_time_change_pct", "paired_mad_pp"]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([*identity, *checks, "repeats", "median_us_step", "mad_us_step",
                     "min_us_step", "max_us_step", "median_us_day", *extra])
    for key, (work, times) in groups.items():
        if expected and len(times) != expected:
            raise ValueError(f"{key} expected {expected} trials, found {len(times)}")
        med = median(times)
        mad = median(abs(t - med) for t in times)
        # rmd-bench prints six decimal places. With an even sample count
        # a median may lie halfway between two of those values.
        digits = 6 if len(times) % 2 else 7
        comparison = []
        if relative_to:
            values = paired[key]
            reference = paired.get((*key[:-1], baseline), {})
            if values.keys() != reference.keys():
                raise ValueError(f"{key} unmatched trials vs {baseline}")
            changes = [100 * (t / reference[i] - 1) for i, t in values.items()]
            center = median(changes)
            spread = median(abs(x-center) for x in changes)
            frequency = 100 * int(work[checks.index("rebuilds")]) / int(key[identity.index("steps")])
            comparison = [f"{x:.6f}" for x in (frequency, center, spread)]
        writer.writerow([*key, *work, len(times), f"{med:.{digits}f}", f"{mad:.{digits}f}",
                         f"{min(times):.6f}", f"{max(times):.6f}", f"{86.4/med:.6f}", *comparison])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--repeats", type=int, help="check the sample count of every group")
    parser.add_argument("--relative-to", metavar="PREFIX",
                        help="also report rebuild %% and paired time changes vs a revision")
    args = parser.parse_args()
    summarize(args.csv, args.repeats, args.relative_to)
