"""Audit the raw single-trajectory study and emit per-case release rates and targets.

Supply one or more completed cuda_study.py --workers directories. Growth
views share repetitions whenever the two clocks selected the same team.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median

from cuda_study import frozen_teams, history, md

RELEASES = ("portable", "portable_fixed", "avx512", "avx512_fixed",
            "start", "corrected", "optimized_fp64", "optimized")
# Keep the actual trajectory work beside every rate. Missing fields mean
# the workload does not report that counter. In growth, builds covers the
# whole script and rebuilds covers the interval between flushed records.
WORK = ("warmup", "active", "builds", "rebuilds", "entries", "forces", "edits",
        "insertions", "deletions", "attempts", "output_bytes", "final_kinetic")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def save(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timings(directory):
    data = json.loads((directory / "manifest.json").read_text())
    require(data["stage"] == "measure", f"{directory} is not a release comparison")
    require(data["builds"].get("optimized_fp64") == data["builds"]["optimized"],
            "include the retained FP64 control with --compare-fp64")
    selection = Path(data["selection"]["path"])
    require(md.identity(selection)["sha256"] == data["selection"]["sha256"],
            "worker results changed after the comparison")
    choices = history(selection.parent, data["builds"]["cpu"], data["trials"])
    groups = defaultdict(list)
    with (directory / "raw.csv").open() as stream:
        raw = list(csv.DictReader(stream))
    require(raw, f"no samples in {directory}")
    family = raw[0]["family"]
    views = ("md", "script") if family == "growth" else (family,)
    for i, row in enumerate(raw):
        trial, backend, build = row["trial"], row["backend"], row["build"]
        require(int(row["order"]) == i and row["family"] == family, f"{trial} order")
        record = data["trials"][trial]
        require(str(record["held"]) == row["held"], f"{trial} workload split")
        cpus = list(map(int, row["affinity"].split(",")))
        require(len(set(cpus)) == len(cpus) == int(row["workers"]), f"{trial} affinity")
        require([build, backend, cpus] in record["jobs"], f"unplanned {trial} launch")
        selected = views
        if build in ("cpu", "cpu_fixed"):
            teams = frozen_teams(family, choices[trial, backend])
            selected = [k for k, affinity in teams.items() if affinity == tuple(cpus)]
            require(selected, f"{trial} changed {backend} placement")
            label = backend + ("_fixed" if build == "cpu_fixed" else "")
        else:
            require(backend.startswith("cuda:") and backend[5:].isdigit() and len(cpus) == 1,
                    f"{trial} expected exactly one physical CUDA ordinal")
            label = build
        setting = {"optimized": data["optimized_precision"], "optimized_fp64": "fp64"}.get(build, "")
        require(row["requested_precision"] == setting, f"{trial} changed policy")
        require(label in RELEASES, f"unexpected build {label}")
        for view in selected:
            groups[trial, view, label].append(row)
    require(set(groups) == {(t, v, r) for t in data["trials"] for v in views for r in RELEASES},
            "incomplete comparison")
    require(len({r["backend"] for r in raw if r["build"] == "optimized"}) == 1 and
            len({r["backend"] for r in raw if r["backend"].startswith("cuda:")}) == 1,
            "changed CUDA devices")
    return family, raw, groups


def clock(row, view):
    elapsed = float(row["wall_s"])
    steps = int(row["steps"])
    if row["family"] == "growth" and view == "md":
        span = float(row["interval_s"])
        require(0 < span < elapsed, "invalid flushed interval")
        elapsed = span
        steps -= int(row["warmup"])
    require(math.isfinite(elapsed) and elapsed > 0 and steps > 0, "invalid duration")
    return steps, elapsed


def summarize(rows, label, view, repeats):
    first = rows[0]
    key = first["trial"]
    require(sorted(int(x["rep"]) for x in rows) == list(range(repeats + 1)),
            f"{key} missing warmup or measurement for {label}")
    # Work must repeat within a deterministic build. Never require a different
    # precision policy or worker count to follow the same chaotic trajectory.
    for field in ("steps", "dt_fs", "atoms", "workers", "affinity",
                  "output_sha256", "rdf_sha256", *WORK):
        require(len({r.get(field) for r in rows}) == 1, f"{key} changed {field} in {label}")
    group = [r for r in rows if int(r["rep"]) > 0]
    steps = clock(first, view)[0]
    dt = float(first["dt_fs"])
    require(math.isfinite(dt) and dt > 0, f"{key} invalid timestep")
    result = dict(view=view, family=first["family"], trial=key, held=first["held"],
                  release=label, workers=first["workers"], affinity=first["affinity"],
                  steps=steps, dt_fs=dt, atoms=first["atoms"], repeats=repeats)
    result.update((k, first.get(k, "")) for k in WORK)
    elapsed = [clock(x, view)[1] for x in group]
    us = [1e6 * x / steps for x in elapsed]
    if first["family"] != "growth" or view == "md":
        require(all(math.isclose(x, float(r["us_step"]), rel_tol=1e-10)
                    for x, r in zip(us, group, strict=True)), f"{key} rate disagrees with clock")
    quantities = dict(wall_s=elapsed, us_step=us, us_day=[86.4 * dt / x for x in us],
                      us_day_1fs=[86.4 / x for x in us])
    for column in ("setup_us", "first_run_us", "before_C", "after_C"):
        quantities[column] = [float(r[column]) for r in group if r.get(column)]
    for column, values in quantities.items():
        require(len(values) in (0, repeats) and all(math.isfinite(x) for x in values),
                f"{key} incomplete {column}")
        center = median(values) if values else ""
        result[column] = center
        result[column + "_mad"] = median(abs(x - center) for x in values) if values else ""
    return result


def comparison(by_release):
    require(set(by_release) == set(RELEASES), "missing reference or GPU release")
    for field in ("family", "view", "trial", "steps", "warmup", "dt_fs", "atoms", "held", "repeats"):
        require(len({r[field] for r in by_release.values()}) == 1, f"unmatched {field}")
    ref, gpu = (by_release[k] for k in ("avx512", "optimized"))
    target = ref["wall_s"] / 2
    ratio = ref["wall_s"] / gpu["wall_s"]
    older = by_release["corrected"]
    change = gpu["wall_s"] / older["wall_s"] - 1
    noise = 2 * max(older["wall_s_mad"], gpu["wall_s_mad"]) / older["wall_s"]
    row = {k: ref[k] for k in ("view", "family", "trial", "held", "atoms", "steps", "dt_fs")}
    return dict(row, avx_workers=ref["workers"], avx_affinity=ref["affinity"],
                avx_s=ref["wall_s"], target_s=target, actual_s=gpu["wall_s"],
                speedup=ratio, hit=ratio >= 2., gap_s=max(0., gpu["wall_s"] - target),
                cuda_factor_needed=max(1., gpu["wall_s"] / target),
                avx_us_step=ref["us_step"], target_us_step=ref["us_step"] / 2.,
                cuda_us_step=gpu["us_step"], cuda_mad_us=gpu["us_step_mad"],
                cuda_us_day=gpu["us_day"], cuda_us_day_1fs=gpu["us_day_1fs"],
                vs_start=by_release["start"]["wall_s"] / gpu["wall_s"],
                vs_corrected=older["wall_s"] / gpu["wall_s"],
                vs_forced_fp64=by_release["optimized_fp64"]["wall_s"] / gpu["wall_s"],
                regression=change > max(.03, noise))


def table(targets, out):
    """Keep the per-case goal and both clocks visible without opening a spreadsheet."""
    print("# Single-GPU target by workload\n", file=out)
    print("All elapsed times are medians in seconds for the indicated number of steps. "
          "The target is half the frozen AVX-512 time. Speedup is AVX-512 time divided "
          "by CUDA time. A check mark requires at least 2× before rounding. "
          "The final column compares corrected CUDA with optimized CUDA.\n", file=out)
    for view, caption in (("md", "MD intervals"), ("script", "Complete scripts"),
                          ("scaling", "Supplemental MD sizes")):
        for held, split in (("False", "Tuning"), ("True", "Held out")):
            rows = [r for r in targets if (r["view"], r["held"]) == (view, held)]
            if not rows:
                continue
            print(f"## {caption} · {split}\n", file=out)
            print(f"{sum(r['hit'] for r in rows)} of {len(rows)} reached 2×.\n", file=out)
            print("| Workload | Initial N | Steps | dt (fs) | AVX-512 | Target | CUDA | "
                  "Speedup | Hit | Corrected CUDA / new |", file=out)
            print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                  file=out)
            for r in rows:
                print(f"| `{r['trial']}` | {r['atoms']} | {r['steps']} | {r['dt_fs']:g} | "
                      f"{r['avx_s']:.5f} | {r['target_s']:.5f} | {r['actual_s']:.5f} | "
                      f"{r['speedup']:.4f}× | {'✓' if r['hit'] else 'No'} | "
                      f"{r['vs_corrected']:.3f}× |", file=out)
            print(file=out)


def main(out, directories, repeats):
    rates, targets, seen = [], [], set()
    out.mkdir(parents=True)
    for directory in directories:
        family, raw, groups = timings(directory)
        require(family not in seen, f"duplicate family {family}")
        seen.add(family)
        save(out / (family + "-raw.csv"), raw)
        for key, view in sorted({(k, v) for k, v, _ in groups}):
            records = {r: summarize(groups[key, view, r], r, view, repeats) for r in RELEASES}
            targets.append(comparison(records))
            rates.extend(records.values())
    save(out / "rates.csv", rates)
    save(out / "targets.csv", targets)
    with (out / "targets.md").open("x") as stream:
        table(targets, stream)
    counts = Counter((r["view"], r["held"]) for r in targets)
    for (view, held), n in sorted(counts.items()):
        group = [r for r in targets if (r["view"], r["held"]) == (view, held)]
        print(view, "held" if held == "True" else "tuning",
              f"{sum(x['hit'] for x in group)}/{n} reached 2x",
              f"{sum(x['regression'] for x in group)} material regressions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("directories", type=Path, nargs="+")
    p.add_argument("--repeats", type=int, default=5)
    options = p.parse_args()
    if options.repeats < 1:
        p.error("specify at least one measured repetition")
    main(options.out, options.directories, options.repeats)
