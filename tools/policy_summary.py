"""Verify and summarize old/new CLI trials produced by check_policies.py."""
import argparse
import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
import sys


KEY = "atoms workers steps backend bath policy".split()


def mad(values):
    center = median(values)
    return median(abs(x - center) for x in values)


def summarize(path):
    runs = defaultdict(dict)
    checks = {}
    with path.open() as file:
        for row in csv.DictReader(file):
            key = tuple(row[name] for name in KEY)
            pair = int(row["trial"]), row["binary"]
            duration = float(row["wall_us_step"])
            if pair in runs[key] or not (isfinite(duration) and duration > 0):
                raise ValueError(f"{path} invalid or duplicate measurement {key} {pair}")
            if checks.setdefault(key, row["sha256"]) != row["sha256"]:
                raise ValueError(f"{path} trajectory mismatch {key}")
            runs[key][pair] = duration
    if not runs:
        raise ValueError(f"{path} has no measurements")
    trials = max(t for values in runs.values() for t, _ in values)
    expected = {(i, build) for i in range(trials + 1) for build in ("old", "new")}
    for key, values in sorted(runs.items()):
        if trials < 1 or values.keys() != expected:
            raise ValueError(f"{path} missing warmup or incomplete pairs {key}")
        old, new = ([values[i, label] for i in range(1, trials + 1)] for label in ("old", "new"))
        changes = [100 * (y / x - 1) for x, y in zip(old, new)]
        stats = (median(old), median(new), mad(old), mad(new),
                 100 * (median(new) / median(old) - 1), median(changes), mad(changes))
        yield [*key, trials, *(f"{value:.7g}" for value in stats), checks[key]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path, nargs="+")
    args = parser.parse_args()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(KEY + ("pairs old_us_step new_us_step old_mad_us new_mad_us delta_pct "
                        "paired_delta_pct paired_mad_pct sha256").split())
    for path in args.tables:
        out.writerows(summarize(path))


if __name__ == "__main__":
    main()
