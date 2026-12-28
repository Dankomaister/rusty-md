"""Summarize RMD_TRACE CSVs. All intervals are measured with Instant.

Each case reports the median of within-repeat means. Systematic worker
variation is estimated separately by taking each (step, worker)'s median
elapsed time across replicas before computing the per-step max-minus-mean.
It may include repeatable core and cache differences as well as workload.
"""
import argparse
import csv
from collections import defaultdict
from statistics import fmean, median


def records(paths):
    for number, path in enumerate(paths):
        with open(path, newline="") as stream:
            for record in csv.DictReader(stream):
                row = {k: int(v) for k, v in record.items()}
                yield (number, row["rep"]), row


def assignment(row):
    """Fields that must agree to compare the same work across traces."""
    keys = ("first", "centers", "edges", "packets", "radial_lanes",
            "angular_packets", "angular_lanes", "batches")
    return (row["step"], row["rebuild"], row["sampled"], row.get("packet_width"), row["active"],
            tuple((*(row[key + str(i)] for key in keys),
                   *(row.get(f"{field}{i}", 0) for field in
                     ("skipped_packets", "joined_packets", "direct_centers",
                      "grouped_centers", "radial_slots", "angular_slots")))
                  for i in range(row["active"])))


def summarize(paths, detailed, tails=False):
    groups = {False: defaultdict(list), True: defaultdict(list)}
    repeats = set()
    for window, r in records(paths):
        repeats.add(window)
        n = r["active"]
        delays = [r[f"delay{i}"] for i in range(n)]
        finish = [d + r[f"elapsed{i}"] for i, d in enumerate(delays)]
        r["start_lag"] = max(delays)
        r["join"] = r["compute"] - max(finish)
        r["gap"] = r["longest"] - r["mean"]
        r["other"] = r["wall"] - sum(r[k] for k in ("list", "refresh", "compute", "reduce"))
        for k in ("centers", "edges", "packets", "radial_lanes",
                  "angular_packets", "angular_lanes", "batches"):
            r[k] = sum(r[f"{k}{i}"] for i in range(n))
        for k in ("skipped_packets", "joined_packets", "direct_centers",
                  "grouped_centers", "radial_slots", "angular_slots"):
            r[k] = sum(r.get(f"{k}{i}", 0) for i in range(n))
        for k in ("forward", "moments", "invariants", "network", "backward"):
            r[k] /= n
        groups[bool(r["rebuild"])][window].append(r)
    if len({file for file, _ in repeats}) != len(paths):
        raise ValueError(f"one or more empty trace files in {paths}")
    print(*paths)
    for rebuilt, replicas in groups.items():
        if not replicas:
            continue
        first = next(iter(replicas.values()))

        # Changing CPU placement may affect timings. Never pool different
        # assignments, sample schedules or trajectories of neighbor lists.
        steps = [assignment(r) for r in first]
        if (replicas.keys() != repeats or
                any(steps != [assignment(r) for r in group] for group in replicas.values())):
            raise ValueError(f"{paths} has inconsistent rebuilds or work assignments")

        def avg(key):
            return median(fmean(r[key] for r in group) for group in replicas.values())

        def intervals(keys):
            return " ".join(f"{key}={avg(key) / 1000:.3f}" for key in keys.split())

        gaps = []
        for row, assignments in zip(first, zip(*replicas.values())):
            n = row["active"]
            t = [median(r[f"elapsed{i}"] for r in assignments) for i in range(n)]
            gaps.append(max(t) - fmean(t))
        print(f"  {'rebuild' if rebuilt else 'reuse'} × {len(first)} steps × {len(replicas)} repeats")
        print("    wall µs", intervals("wall list refresh compute reduce other"))
        if rebuilt:
            print("    list µs", intervals("binning packing search assembly balance layout"))
            for phase in ("wrapping", "rebasing"):
                if all(phase in r for group in replicas.values() for r in group) and avg(phase):
                    print("      within binning µs", intervals(phase))
        print("    work µs", intervals("mean longest gap start_lag join"),
              f"repeatable_gap={fmean(gaps) / 1000:.3f}")
        if tails:
            print("    pooled step timings in µs, median p95 p99 p99.9 max")
            for key in ("wall", "compute", "mean", "longest", "gap", "start_lag", "join"):
                times = sorted(r[key] for group in replicas.values() for r in group)
                # The nearest rank at 1 - 1/q is n - floor(n/q).
                ranks = [times[-1 - len(times) // q] for q in (20, 100, 1000)]
                print(f"      {key:<10}",
                      *(f"{v/1000:.3f}" for v in (median(times), *ranks, times[-1])))
        if first[0].get("packet_width", 8):
            print("    per worker µs", intervals("forward moments invariants network backward"))
        print(f"    counts per step    edges={avg('edges'):.1f} batches={avg('batches'):.1f}",
              end="")
        for key in ["radial", "angular"]:
            packets = avg("packets" if key == "radial" else "angular_packets")
            if packets:
                # Older files give only the maximum packet width.
                slots = avg(f"{key}_slots") or first[0].get("packet_width", 8) * packets
                occupancy = avg(f"{key}_lanes") / slots if slots else 0.
                print(f" {key}={packets:.1f} packets ({occupancy:.1%} live)", end="")
        for count in ("direct_centers", "grouped_centers"):
            if avg(count):
                print(f" {count}={avg(count):.1f}", end="")
        if avg("joined_packets"):
            print(f" joined={avg('joined_packets'):.1f}", end="")
        if avg("skipped_packets"):
            print(f" skipped={avg('skipped_packets'):.1f}", end="")
        print()
        if detailed:
            print("    worker means per step, elapsed µs then counts")
            for i in range(max(r["active"] for r in first)):
                print(f"      {i:<3} {avg('elapsed' + str(i)) / 1000:8.3f}",
                      *(f"{k}={avg(k+str(i)):.1f}" for k in
                        ["centers", "edges", "packets", "angular_packets", "batches"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+")
    parser.add_argument("--workers", action="store_true", help="show per-worker means too")
    parser.add_argument("--tails", action="store_true",
                        help="report step percentiles and maxima within each rebuild class")
    parser.add_argument("--combine", action="store_true",
                        help="pool repeats of the same work, e.g. rotating physical cores")
    args = parser.parse_args()
    if args.combine:
        summarize(args.traces, args.workers, args.tails)
    else:
        for trace in args.traces:
            summarize([trace], args.workers, args.tails)
