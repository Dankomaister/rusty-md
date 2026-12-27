"""Condense matched CPU audit runs. Time columns use microseconds."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys


def rows(src, filename):
    with (src / filename).open() as file:
        yield from csv.DictReader(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("measurement case backend workers baseline_us measured_us mad_us paired_speedup".split())

    def report(key, baseline, current, mad, speedup):
        writer.writerow([*key, *(f"{float(x):.7g}" for x in [baseline, current, mad, speedup])])

    for backend in ("portable", "avx512"):
        times = defaultdict(lambda: {"before": [], "after": []})
        for row in rows(args.data, backend + "-nve.csv"):
            key = "NVE_step", row["case"], backend, row["workers"]
            times[key][row["revision"]].append(float(row["us_step"]))
        for key, builds in sorted(times.items()):
            old, new = builds["before"], builds["after"]
            med = median(new)
            report(key, median(old), med, median(abs(t-med) for t in new),
                   median(a/b for a, b in zip(old, new, strict=True)))
    for row in rows(args.data, "reductions.csv"):
        key = row["analysis"], row["atoms"], row["backend"], 1
        report(key, row["baseline_us"], row["new_us"], row["mad_us"], row["paired_speedup"])
    trials = defaultdict(dict)
    for name in ("spatial", "rdf", "complete"):
        for row in rows(args.data, name + ".csv"):
            if name == "spatial":
                if row["action"] == "timer":
                    continue
                label = row["action"]
                case = row["shape"] + "_" + row["atoms"]
            elif name == "rdf":
                case = "_".join(row[k] for k in ("model", "cutoff_A", "bins", "mode"))
                label = name
            else:
                case, label = row["case"], "protocol_step"
            key = label, case, row["backend"], row["workers"]
            trials[key][row["build"]] = row
    for key, builds in trials.items():
        if key[0] == "protocol_step":
            old, row = builds["before"], builds["after"]
            report(key, old["us_step"], row["us_step"],
                   float(row["us_step"]) * float(row["mad_pct"]) / 100,
                   1/(1+float(row["paired_pct"])/100))
        else:
            old, row = builds["0"], builds["1"]
            report(key, old["median_us"], row["median_us"], row["mad_us"], row["paired_speedup"])


if __name__ == "__main__":
    main()
