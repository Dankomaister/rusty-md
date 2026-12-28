"""Summarize matched raw CSVs from the CPU review. All deltas are paired times."""
import argparse
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import median
import sys


KEYS = {
    "rdf": "series model backend workers cutoff_A bins mode samples",
    "spatial": "shape atoms backend workers action",
    "steps": "case backend workers active atoms ensemble skin steps rebuilds entries",
    "protocol": "series case backend workers dt_fs steps insertions deletions interval output_bytes",
}
REVISION = {"historical": "old", "before": "start", "after": "final"}


def stats(values):
    med = median(values)
    return [round(med, 4), round(median(abs(x-med) for x in values), 4)]


def summarize(kind, sources, output):
    keys = KEYS[kind].split()
    versions = ["start", "final"] if kind == "spatial" else ["old", "start", "final"]
    timed = kind in ("protocol", "steps")
    groups = defaultdict(lambda: defaultdict(dict))
    for path in sources:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if kind == "spatial" and row["action"] not in ("prism", "moments"):
                    continue
                if kind == "rdf":
                    row["series"] = path.name.removesuffix("-raw.csv")
                    row["model"] = row["model"].removeprefix("../models/")
                elif kind == "protocol":
                    # The no-RDF control is repeated within each cadence
                    # experiment. Keep it with its own randomized trial.
                    row["series"] = path.parent.name
                row["backend"] = row["backend"].lower()
                key = tuple(row[k] for k in keys)
                if kind == "steps":
                    version, trial = REVISION[row["revision"]], row["rep"]
                else:
                    version, trial = versions[int(row["build"])], row["trial"]
                us = float(row["us_step" if timed else "us"])
                if not isfinite(us) or us <= 0 or version in groups[key][trial]:
                    raise ValueError(f"duplicate or invalid sample {key}, {trial}, {version}")
                groups[key][trial][version] = us
    comparisons = [("final", "start")]
    if "old" in versions:
        comparisons += [("start", "old"), ("final", "old")]
    header = [*keys, "trials"]
    for v in versions:
        header.extend([f"{v}_us", f"{v}_mad_us"])
    for a, b in comparisons:
        header.extend([f"{a}_vs_{b}_pct", f"{a}_vs_{b}_mad_pp"])
    if timed:
        header.extend(["final_us_day", "final_1fs_us_day"])
    if kind == "protocol":
        controls = {key[:-2]: times for key, times in groups.items() if key[-2] == "0"}
        for v in versions:
            header.extend([f"{v}_rdf_cost_us_step", f"{v}_rdf_cost_mad_us_step"])
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    for key, times in sorted(groups.items()):
        results = [*key, len(times)]
        for v in versions:
            results.extend(stats([sample[v] for sample in times.values()]))
        for a, b in comparisons:
            results.extend(stats([100 * (t[a]/t[b] - 1) for t in times.values()]))
        if timed:
            dt = float(dict(zip(keys, key)).get("dt_fs", 1))
            rate = 86.4 / median(t["final"] for t in times.values())
            results.extend([round(dt * rate, 7), round(rate, 7)])
        if kind == "protocol":
            control = controls[key[:-2]]
            for v in versions:
                results.extend(stats([t[v] - control[i][v] for i, t in times.items()]))
        writer.writerow(results)


def phases(sources, output):
    # First take a median within each trial, then across trials.
    # Binning includes wrapping. Refresh applies to unrebuilt steps.
    keys = "case backend workers skin steps rebuilds".split()
    prep = "list binning wrapping rebasing packing search assembly balance layout".split()
    metrics = [*prep, "refresh", "compute", "reduce", "wall"]
    groups = defaultdict(list)
    for path in sources:
        with path.open() as stream:
            for row in csv.DictReader(stream):
                with (path.with_suffix("") / row["trace"]).open() as trace:
                    records = list(csv.DictReader(trace))
                builds = [r for r in records if int(r["rebuild"])]
                reuse = [r for r in records if not int(r["rebuild"])]
                if len(records) != int(row["steps"]) or len(builds) != int(row["rebuilds"]):
                    raise ValueError(f"{path} trace {row['trace']} has different work counts")
                values = []
                for field in metrics:
                    selected = builds if field in prep else reuse if field == "refresh" else records
                    values.append(median(int(r[field]) for r in selected)/1000 if selected else None)
                row["backend"] = row["backend"].lower()
                groups[(*[row[k] for k in keys], REVISION[row["revision"]])].append(values)
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow([*keys, "build", "trials", *(f"{k}_us" for k in metrics)])
    for key, values in sorted(groups.items()):
        writer.writerow([*key, len(values), *[round(median(v), 4) if None not in v else ""
                                              for v in zip(*values)]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=[*KEYS, "phases"])
    parser.add_argument("sources", nargs="+", type=Path)
    opt = parser.parse_args()
    if opt.kind == "phases":
        phases(opt.sources, sys.stdout)
    else:
        summarize(opt.kind, opt.sources, sys.stdout)
