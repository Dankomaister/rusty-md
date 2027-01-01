"""Summarize CUPTI CSV from cuda-trace.sh, separately from wall-clock trials.

For fixed-population runs --warmup excludes the first integration steps.
--resident checks the uninterrupted portion of an unsampled trajectory.
--balanced requires matching device allocations and releases at process exit.
For --same-run pass --rebuilds with the file written by RMD_REBUILD_STEPS
in the traced execution. This includes the extra diagnostic synchronizations.
Only deterministic, identical replays can use a separate rebuild log.
If the single-GPU benchmark grows its neighbor allocation, also supply
the diagnostic CUPTI CSV with --stepwise and the requested --interval.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
from statistics import median

from cuda_resize import FINISHES, JOINED, KICKS, diagnostic_steps, drift_indices, reconcile

POLL = ("cuEventQuery", "cuStreamQuery", "cuMemGetInfo")


def load(path):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        for k in row.keys() - {"kind", "name"}:
            row[k] = int(row[k])
        row["us"] = (row["end_ns"] - row["start_ns"]) / 1000
    return sorted(rows, key=lambda x: (x["start_ns"], x["corr"]))


def totals(rows):
    for kind in ("copy", "memory", "sync", "set"):
        selected = [x for x in rows if x["kind"] == kind]
        for name, count in sorted(Counter(x["name"] for x in selected).items()):
            group = [x for x in selected if x["name"] == name]
            print(kind, name, count, "calls", sum(x["bytes"] for x in group), "bytes")
    for name, n in sorted(Counter(
            r["name"] for r in rows if r["kind"] == "api"
            and r["name"].startswith(("cuLaunch", "cuGraph", "cuStreamSynchronize", *POLL))).items()):
        print(name, n)


def memory(rows, balanced=False):
    live = defaultdict(dict)
    peaks = Counter()
    for r in rows:
        if r["kind"] == "memory":
            device = r["device"]
            allocations = live[device]
            address = r["address"]
            if r["name"] == "allocate":
                if balanced and address in allocations:
                    raise ValueError(f"duplicate live allocation {r}")
                allocations[address] = r["bytes"]
                peaks[device] = max(peaks[device], sum(allocations.values()))
            else:
                previous = allocations.pop(address, None)
                if balanced and previous != r["bytes"]:
                    raise ValueError(f"unmatched release {r}, recorded size {previous}")
    if balanced and not peaks:
        raise ValueError("no device allocations recorded")
    for device, count in sorted(peaks.items()):
        print(f"device {device} peak tracked CUDA allocations {count} bytes ({count / 2**20:.3f} MiB)")
        if balanced and live[device]:
            raise ValueError(f"device {device} has {len(live[device])} unmatched allocations")
    return peaks


def read_rebuilds(path, steps):
    """Check absolute indices, including the diagnostic warmup steps."""
    numbers = list(map(int, path.read_text().split()))
    if numbers != sorted(set(numbers)) or any(not 1 <= i <= steps for i in numbers):
        raise ValueError("expected strictly increasing rebuild steps in the traced run")
    return set(numbers)


def check_resident(rows, begin, end):
    """Check both ends of a host operation crossing into the window."""
    for r in rows:
        kind, name = r["kind"], r["name"]
        if kind == "sync":
            # A stream wait is an ordering edge on the device. Host
            # synchronization may start early and return after the window.
            bad = name != "wait" and begin <= r["end_ns"] < end
        elif kind in {"copy", "memory"} or (kind == "api" and name.startswith(POLL)):
            bad = r["start_ns"] < end and (r["start_ns"] >= begin or r["end_ns"] > begin)
        else:
            continue
        if bad:
            raise ValueError(f"intermediate host operation {r}")


def check_binding(activity, rebuilds):
    stamp = Path(f"{activity}.work")
    expected = [line.split()[0] for line in stamp.read_text().splitlines()]
    actual = []
    for path in (activity, rebuilds):
        with path.open("rb") as file:
            actual.append(hashlib.file_digest(file, "sha256").hexdigest())
    if actual != expected:
        raise ValueError("activity and rebuild log do not match the recorded execution")


def summarize(rows, warmup, expected, resident, rebuilds, balanced=False,
              stepwise=None, interval=None, same_run=None):
    kernels = [x for x in rows if x["kind"] == "kernel"]
    if not kernels:
        raise ValueError("no kernel records")
    print("full trace")
    totals(rows)
    peaks = memory(rows, balanced)
    drifts = drift_indices(kernels)
    growth = {}
    builds = None
    if same_run is not None:
        if expected is None or rebuilds is None or stepwise is not None or interval is not None:
            raise ValueError("--same-run needs --steps and --rebuilds without --stepwise or --interval")
        check_binding(same_run, rebuilds)
        builds = read_rebuilds(rebuilds, warmup + expected)
        drifts, growth = diagnostic_steps(rows, warmup + expected, builds)
        print("diagnostic steps", len(drifts), "same-run rebuilds", len(builds),
              "resumed", sorted(growth))
    elif stepwise is not None:
        if expected is None or interval is None or rebuilds is None:
            raise ValueError("--stepwise needs --steps, --interval and --rebuilds")
        diagnostic = load(stepwise)
        if balanced:
            print("stepwise trace")
            memory(diagnostic, True)
        builds = read_rebuilds(rebuilds, warmup + expected)
        drifts, growth = reconcile(rows, diagnostic, warmup, expected, interval, builds)
        for event in growth.values():
            print(f"resize step {event.step} target {event.target} masked {event.masked} "
                  f"allocated {event.allocated} released {event.released} "
                  f"HtoD {event.uploaded} DtoH {event.downloaded} "
                  f"stepwise DtoH {event.replay_downloaded} bytes")
    elif interval is not None:
        raise ValueError("--interval is only used with --stepwise")
    elif drifts and kernels[drifts[0]]["node"] and any(
            x["name"] in KICKS and not x["node"] for x in kernels):
        raise ValueError("resumed step found, supply the matching --stepwise trace")
    if expected is not None and len(drifts) != warmup + expected:
        raise ValueError(f"{len(drifts)} drifts, expected {warmup + expected}")
    if not drifts and not resident:
        active = kernels
    else:
        if not 0 <= warmup < len(drifts):
            raise ValueError("invalid warmup or no integration")
        if kernels[drifts[warmup]]["name"] in JOINED:
            raise ValueError("warmup ends inside a combined finish and drift")
        # No setup/teardown activity belongs to the steady interval. Include
        # NHC's first control node and the final velocity scale. For programs
        # with edits the per-kernel report includes all intervening work.
        def bounds(step):
            start = drifts[step]
            if start and kernels[start - 1]["name"] == "control":
                start -= 1
            end = drifts[step + 1] if step + 1 < len(drifts) else len(kernels)
            resume = growth.get(step + 1)
            # Charge a combined node once, to the step it completes.
            # Recovery replaces that completion with a direct kick and
            # finish, including the cost of any masked graph nodes.
            if kernels[start]["name"] in JOINED:
                start += 1
            if end < len(kernels) and kernels[end]["name"] in JOINED:
                end += 1
            search = resume.kick if resume else drifts[step] + 1
            stop = next((i for i in range(search, end)
                         if kernels[i]["name"] in FINISHES), None)
            if stop is None:
                raise ValueError(f"no completion for step {step + 1}")
            if stop + 1 < end and kernels[stop + 1]["name"] == "scale":
                stop += 1
            return start, stop

        first, _ = bounds(warmup)
        _, last = bounds(len(drifts) - 1)
        active = kernels[first:last + 1]
        begin, end = active[0]["start_ns"], active[-1]["end_ns"]
        # A driver call can enqueue a completion read far ahead of the
        # actual copy. Use device timestamps for copies and completed
        # synchronizations. Host polling only appears in the API stream.
        interval = [r for r in rows if begin <= r["start_ns"] < end
                    and (r["kind"] != "api" or r["name"].startswith(POLL))]
        print("integration window", len(drifts) - warmup, "steps")
        totals(interval)
        if resident:
            check_resident(rows, begin, end)
        if rebuilds is not None:
            if builds is None:
                builds = read_rebuilds(rebuilds, len(drifts))
            phases = defaultdict(list)
            for i in range(warmup, len(drifts)):
                start, stop = bounds(i)
                us = (kernels[stop]["end_ns"] - kernels[start]["start_ns"]) / 1000
                name = "rebuild" if i + 1 in builds else "ordinary"
                phases["resize" if i + 1 in growth else name].append(us)
            for name, times in phases.items():
                print(name, len(times), f"GPU median {median(times):.3f} us")
    print("name device launches median_us total_us regs local_bytes blocks threads graph_nodes")
    groups = defaultdict(list)
    for x in active:
        groups[x["name"], x["device"]].append(x)
    for (name, device), values in sorted(groups.items(), key=lambda p: -sum(x["us"] for x in p[1])):
        us = [x["us"] for x in values]
        print(name, device, len(values), f"{median(us):.3f}", f"{sum(us):.3f}",
              *(max(x[k] for x in values) for k in ("regs", "local", "blocks", "threads")),
              sum(x["node"] != 0 for x in values))
    return active, peaks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--resident", action="store_true")
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--rebuilds", type=Path)
    parser.add_argument("--same-run", action="store_true", help="use the traced diagnostic's own log")
    parser.add_argument("--stepwise", type=Path, help="trace of the RMD_REBUILD_STEPS replay")
    parser.add_argument("--interval", help="benchmark OUTPUT argument, e.g. 0, 100 or full:4")
    args = parser.parse_args()
    summarize(load(args.trace), args.warmup, args.steps, args.resident, args.rebuilds,
              args.balanced, args.stepwise, args.interval, args.trace if args.same_run else None)
