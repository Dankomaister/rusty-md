"""Test whether long worker times follow the assigned rows or the CPU.

Supply a fixed-placement trace with one or more repeats, then a separate
one-repeat trace for each cyclic rotation, starting at rotation zero. In
rotation k, worker i must use CPU (i+k) modulo N in the original CPU list.
All N workers must be active. Use the same binary and simulation settings.
"""
import argparse
from collections import defaultdict
from statistics import fmean, median

from phase_report import assignment, records


def read(fixed, rotated):
    n = len(rotated)
    tasks = {}
    classes = defaultdict(list)
    times = defaultdict(dict)
    for window, row in records([fixed, *rotated]):
        step = row["step"]
        if row["active"] != n:
            raise ValueError(f"expected {n} active workers for all {n} rotations")
        key = assignment(row)
        if step not in tasks:
            tasks[step] = key
            classes[row["rebuild"]].append(step)
        if tasks[step] != key:
            raise ValueError(f"assignment mismatch at step {step}")
        if step in times[window]:
            raise ValueError(f"duplicate step {step} in window {window}")
        times[window][step] = tuple(row[f"elapsed{i}"] for i in range(n))
    runs = defaultdict(list)
    for (file, _), trial in times.items():
        if trial.keys() != tasks.keys():
            raise ValueError(f"incomplete trace in file {file}")
        runs[file].append(trial)
    if not runs[0] or any(len(runs[i]) != 1 for i in range(1, n + 1)):
        raise ValueError("need a fixed trace and exactly one repeat per rotation")
    tests = [runs[i][0] for i in range(1, n + 1)]
    for rebuild, steps in sorted(classes.items()):
        yield rebuild, steps, runs[0], tests


def score(steps, fixed, rotated):
    workers = range(len(rotated))
    # Use only the fixed runs for selection. A constant prediction controls
    # for persistent differences between roles, such as the caller's work.
    typical = {s: [median(t[s][i] for t in fixed) for i in workers] for s in steps}
    constant = max(workers, key=lambda i: sum(t[i] for t in typical.values()))
    gaps = []
    for s, row in typical.items():
        slow = max(workers, key=row.__getitem__)
        for k, trial in enumerate(rotated):
            elapsed = trial[s]
            avg = fmean(elapsed)
            # Each selected assignment visits every core once. The selected
            # core executes every assignment once, including the caller's.
            on_core = (slow - k) % len(rotated)
            gaps.append((max(elapsed) - avg, elapsed[slow] - avg,
                         elapsed[on_core] - avg, elapsed[constant] - avg))
    return tuple(fmean(values) / 1000 for values in zip(*gaps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed")
    parser.add_argument("rotated", nargs="+")
    args = parser.parse_args()
    print("Mean excess over the simultaneous worker mean in µs on separate rotations")
    for built, steps, train, test in read(args.fixed, args.rotated):
        gap, worker, core, fixed = score(steps, train, test)
        print(f"{'rebuild' if built else 'reuse'} × {len(steps)} steps × {len(test)} rotations",
              f"max={gap:.3f} same_assignment={worker:.3f} same_cpu={core:.3f}",
              f"constant_worker={fixed:.3f}")
