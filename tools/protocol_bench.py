"""Interleave full rusty-md CLI processes and API controls on fixed Linux CPUs.

Run from the repository root. See docs/SCRIPT_BENCHMARKS.md for the method.
"""
import argparse
import csv
import hashlib
from itertools import product
from math import isclose, isfinite
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns


MODES = ("api", "plain", "thermo", "analysis", "io")
FIXED = ("carbon", "sparse")
# Each new protocol follows its control in a group. Shuffle groups and interleave
# members in each repetition. Include the old binary for all compatible cases.
GROUPS = (("carbon", "ramp", "flat-nhc"), ("sparse",), ("growth", "stress"),
          ("hold", "production"), ("svr", "sine", "flat-svr"))
NEW = {"production": "hold", "ramp": "carbon", "sine": "svr", "flat-nhc": "carbon", "flat-svr": "svr"}
FILES = ("thermo.txt", "rdf.txt", "msd.txt", "movie.xyz")


def cli_args(backend, workers):
    if backend.startswith("cuda:"):
        return ["--backend", "cuda", "--devices", backend[5:]]
    return ["--backend", backend, "--workers", str(workers)]


def trial_key(backend, build, *case):
    # Different kernel revisions may group floating-point operations
    # differently. Require identical histories across all runs, APIs
    # and observation policies within each device build.
    key = backend, *case
    return (*key, build) if backend.startswith("cuda:") else key


def slab(path):
    # Five conventional bcc layers. The surface normal is periodic with a vacuum gap.
    a = 2.86
    with path.open("x") as f:
        print(160, file=f)
        print(f'Lattice="{4*a} 0 0 0 {4*a} 0 0 0 40" Properties=species:S:1:pos:R:3', file=f)
        for i, j, k, shift in product(range(4), range(4), range(5), (0, 0.5)):
            print("Fe", a*(i+shift), a*(j+shift), a*(k+shift)+2, file=f)


class Protocol:
    def __init__(self, models, root, name, mode, steps):
        self.name, self.mode, self.steps = name, mode, steps
        self.warm = 1000 if name in {"hold", "production"} else 0
        deposition = name in {"growth", "stress"}
        iron = "FeC" if (models / "FeC").is_dir() else "FeC_set_5"
        folder = models / (iron if deposition else "FeCH" if name == "sparse" else "C")
        self.xyz = root / "slab.xyz" if deposition else folder / "model.xyz"
        self.fit = folder / "nep.txt"
        self.dt = 2 if deposition else 0.25 if name == "sparse" else 0.5
        with self.xyz.open() as f:
            self.initial = int(f.readline())
        self.thermostat = "svr" if name in {"sparse", "svr", "sine", "flat-svr"} or deposition else "nhc"
        self.identity = {"flat-svr": "svr", "flat-nhc": "carbon"}.get(name, name)
        self.insertions = steps // (500 if name == "growth" else 5) if deposition else 0
        self.deletions = steps // 1000 if name == "growth" else self.insertions
        if name == "exchange":
            self.insertions = self.deletions = steps // 10
        self.key = f"{name}.{mode}"

    def setup(self):
        def quote(p):
            return '"' + str(p).replace('\\', '\\\\').replace('"', '\\"') + '"'

        deposition = self.name in {"growth", "stress"}
        temp = 700 if deposition else 300
        skin = " skin 1.0 A" if deposition else ""
        lines = [f"system xyz {quote(self.xyz)}{skin} temperature {temp} K seed 4815",
                 f"potential nep4 {quote(self.fit)}", f"timestep {self.dt} fs"]
        target = f"{temp} K"
        if self.name == "ramp":
            target = "300 K to 1300 K over 1 ps"
        if self.name in {"sine", "flat-svr", "flat-nhc"}:
            amplitude = 30 if self.name == "sine" else 0
            lines.append(f"let dynamic drive = 300 + {amplitude} * sin(2 * pi * time / 500)")
            target = "drive K"
        seed = " seed 507" if self.thermostat == "svr" else ""
        lines.append(f"ensemble nvt {self.thermostat} temperature {target} tau 100 fs{seed}")
        if self.warm:
            lines.append(f"run {self.warm} steps")
            if self.name == "production":
                lines.append("ensemble nve")
        if self.name == "growth":
            lines += [
                "let dynamic site = step / 500 - 1",
                "let dynamic sx = 1.43 + 2.86 * ((3 * site) % 4)",
                "let dynamic sy = 1.43 + 2.86 * (floor(site / 2) % 4)",
                "modify insert C at sx sy 21 A velocity 0 0 -0.015 A/fs every 500 steps",
                "modify delete id id(160) every 1000 steps",
            ]
        elif self.name == "stress":
            lines += ["modify insert C at 2 2 25 A every 5 steps",
                      "modify delete id last_id every 5 steps"]
        return lines

    def script(self):
        lines = self.setup()
        if self.mode in {"thermo", "analysis"}:
            lines.append("compute value total as energy every 100 steps")
        if self.mode in {"analysis", "io"}:
            lines += ["compute rdf bins 128 cutoff 7 A as g every 100 steps",
                      "compute msd as d every 100 steps"]
        if self.mode == "io":
            lines += ["output thermo to thermo.txt every 100 steps",
                      "output result g to rdf.txt every 500 steps",
                      "output result d to msd.txt every 500 steps",
                      "output xyz to movie.xyz every 1000 steps"]
        lines += [f"run {self.steps} steps",
                  "output print step atoms total temperature last_id x(id(0)) vz(id(0))"]
        if self.mode in {"analysis", "io"}:
            lines.append("output print g.samples d.samples g[20] d")
        return "\n".join(lines) + "\n"

    def count(self, i):
        if self.name == "exchange":
            return self.initial - (i // 5) % 2
        return self.initial + (i // 500 - i // 1000 if self.name == "growth" else 0)

    def verify_files(self, root, state, checks, key, build, compare_msd):
        digest, nbytes = hashlib.sha256(), 0
        tables = []
        for name in FILES:
            data = (root / name).read_bytes()
            nbytes += len(data)
            lines = data.decode().splitlines()
            if compare_msd and name == "msd.txt":
                for i, line in enumerate(lines):
                    check_displacement(checks, (*key, "msd", i), build, line)
            else:
                digest.update(data)
            tables.append(lines)
        thermo, rdf, msd, xyz = tables
        assert len(thermo) == self.steps // 100
        for i, row in enumerate(thermo, 1):
            step, time, count, temp, kinetic, potential, total = map(float, row.split())
            assert step == self.warm + i * 100 and time == step * self.dt
            assert count == self.count(i * 100) and temp > 0 and isfinite(total)
            assert total == potential + kinetic
        assert (total, temp) == tuple(map(float, state[2:4]))
        for data, key, bins in [(rdf, "g", 128), (msd, "d", 1)]:
            assert len(data) == self.steps // 500 * bins
            for i, row in enumerate(data):
                vals = row.split()
                elapsed = (i // bins + 1) * 500
                step = self.warm + elapsed
                assert int(vals[0]) == step and float(vals[1]) == step * self.dt
                assert vals[2] == key and int(vals[3]) == elapsed // 100
                assert float(vals[4]) == step * self.dt and float(vals[5]) == elapsed * self.dt
                assert int(vals[6]) == (self.count(elapsed) if key == "g" else self.initial)
                if key == "g":
                    assert int(vals[7]) == i % bins and float(vals[8]) == (i % bins + 0.5)*7/bins
                assert isfinite(float(vals[-1])) and float(vals[-1]) >= 0
        rows = iter(xyz)
        for i in range(1000, self.steps + 1, 1000):
            count, header = int(next(rows)), next(rows).split()
            assert count == self.count(i) and f"Step={self.warm+i}" in header
            assert "id:I:1" in " ".join(header) and float(header[-1].split("=")[1]) == (self.warm+i)*self.dt
            ids = []
            for j in range(count):
                fields = next(rows).split()
                assert len(fields) == 9 and all(isfinite(float(x)) for x in fields[1:-1])
                ids.append(int(fields[-1]))
                if j == 0 and i == self.steps:
                    assert (float(fields[1]), float(fields[6])) == tuple(map(float, state[5:7]))
            expected = list(range(1, self.initial + 1))
            if self.name == "growth":
                expected.extend(range(self.initial + i // 1000 + 1, self.initial + i // 500 + 1))
            assert ids == expected
        assert next(rows, None) is None
        return nbytes, digest.digest()

    def run(self, build, backend, workers, root, checks, compare_msd=False):
        if self.mode == "api":
            cmd = [build / "protocol-api", backend, workers, self.xyz, self.fit, str(self.dt),
                   self.thermostat, str(self.steps)]
        else:
            cmd = [build / "rusty-md", *cli_args(backend, workers), self.key + ".rmd"]
        for file in FILES:
            (root / file).unlink(missing_ok=True)
        start = perf_counter_ns()
        out = subprocess.check_output(cmd, cwd=root)
        wall = (perf_counter_ns() - start) * 1e-9
        # All checks and file reads are outside the timed interval.
        lines = out.decode().splitlines()
        state = lines[0].split()
        assert int(state[0]) == self.steps + self.warm and int(state[1]) == self.count(self.steps)
        assert len(state) == 7 and all(isfinite(float(s)) for s in state)
        key = trial_key(backend, build, self.identity)
        assert checks.setdefault(key, state) == state, (key, checks[key], state)
        if self.mode in {"analysis", "io"}:
            g, d, shell, msd = map(float, lines[1].split())
            assert g == d == self.steps // 100 and isfinite(shell + msd)
            if compare_msd:
                check_displacement(checks, (*key, "analysis"), build, lines[1])
            else:
                assert checks.setdefault((*key, "analysis"), lines[1]) == lines[1]
        size = 0
        if self.mode == "io":
            size, digest = self.verify_files(root, state, checks, key, build, compare_msd)
            assert checks.setdefault((*key, "files"), digest) == digest, key
        bare = float(lines[1]) if self.mode == "api" else None
        assert bare is None or 0 < bare <= wall
        return wall, bare, size


def check_displacement(checks, key, build, line):
    """Same-build repeats are exact. Only the MSD sum order changed between builds."""
    assert checks.setdefault((*key, build), line) == line
    prefix, result = line.rsplit(" ", 1)
    original, expected = checks.setdefault(key, (prefix, float(result)))
    assert original == prefix and isclose(float(result), expected, rel_tol=5e-13), (key, line, expected)


def report(writer, case, backend, workers, build, runs, base):
    steps = case.steps + case.warm
    wall = [r[0] for r in runs]
    med = median(wall)
    mad = median(abs(x - med) for x in wall)
    changes = [100 * (x / b[0] - 1) for x, b in zip(wall, base)]
    paired = median(changes) if changes else 0
    paired_mad = median(abs(x - paired) for x in changes) if changes else 0
    samples = case.steps // 100 if case.mode in {"io", "analysis"} else 0
    io = case.mode == "io"
    us = med * 1e6 / steps
    bare = [r[1] * 1e6 / steps for r in runs] if case.mode == "api" else []
    writer.writerow([case.key, backend, workers, build, len(wall), steps, case.dt, case.initial,
                     case.insertions, case.deletions, samples, samples if io else 0,
                     case.steps // 500 if io else 0, case.steps // 1000 if io else 0, runs[0][2],
                     f"{med:.6f}", f"{us:.3f}", f"{86.4 * case.dt/us:.6f}", f"{100 * mad/med:.3f}",
                     NEW.get(case.name, "before") if changes else "",
                     f"{paired:.3f}" if changes else "", f"{paired_mad:.3f}" if changes else "",
                     f"{median(bare):.3f}" if bare else "",
                     f"{median(abs(x - median(bare)) for x in bare):.3f}" if bare else ""])
    sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="release directory with rusty-md and protocol-api")
    parser.add_argument("--before", type=Path, help="corresponding baseline release directory")
    parser.add_argument("--models", type=Path, required=True, help="parent of C, FeCH and FeC (or FeC_set_5)")
    parser.add_argument("--backend", nargs="+", required=True, choices=["portable", "avx512", "cuda"])
    parser.add_argument("--devices", default="0", help="CUDA device ordinal or list, e.g. 0,1")
    parser.add_argument("--cpus", required=True, help="comma-separated physical CPUs, one per worker")
    parser.add_argument("--cases", nargs="+", choices=sum(GROUPS, ()))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--emit", type=Path, help="only generate inputs in a new directory")
    parser.add_argument("--raw", type=Path, help="optional new file for individual measurements")
    parser.add_argument("--compare-msd", action="store_true",
                        help="allow 5e-13 relative roundoff for cross-build MSD values only")
    opt = parser.parse_args()
    if not __debug__:
        parser.error("output validation requires Python assertions")
    if opt.steps < 1000 or opt.steps % 1000 or opt.repeats < 1:
        parser.error("use positive repeats and a positive multiple of 1000 steps")
    cpus = set(map(int, opt.cpus.split(",")))
    builds = {"after": opt.build.resolve()}
    if opt.before:
        builds["before"] = opt.before.resolve()
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        root = Path(tmp).resolve()
        if opt.emit:
            root = opt.emit.resolve()
            root.mkdir()
        slab(root / "slab.xyz")
        cases = []
        for group in GROUPS:
            jobs = []
            for name in group:
                if opt.cases and name not in opt.cases:
                    continue
                for mode in opt.modes:
                    if name not in FIXED and mode != "io":
                        continue
                    case = Protocol(opt.models.resolve(), root, name, mode, opt.steps)
                    jobs.append(case)
                    if mode != "api":
                        (root / (case.key + ".rmd")).write_text(case.script())
            if jobs:
                cases.append(jobs)
        if not cases:
            parser.error("no protocols match the selected modes")
        if opt.emit:
            return

        os.sched_setaffinity(0, cpus)
        assert os.sched_getaffinity(0) == cpus
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow("case backend workers build pairs steps dt_fs N0 insert delete rdf_msd thermo "
                        "results xyz bytes median_s us_step us_day mad_pct control paired_pct paired_mad_pp "
                        "bare_us_step bare_mad_us".split())
        raw = opt.raw.open("x") if opt.raw else None
        if raw:
            raw_rows = csv.writer(raw, lineterminator="\n")
            raw_rows.writerow("case backend build rep wall_s bare_s bytes".split())
        rng = Random(88421)
        checks = {}
        for name in opt.backend:
            backend = f"cuda:{opt.devices}" if name == "cuda" else name
            workers = "1" if name == "cuda" else str(len(cpus))
            for group in cases:
                records = {case: {k: [] for k in builds if k == "after" or case.name not in NEW}
                           for case in group}
                for rep in range(opt.repeats + 1):
                    for case in rng.sample(group, len(group)):
                        trials = records[case]
                        order = list(trials)
                        if rep % 2:
                            order.reverse()
                        for k in order:
                            row = case.run(builds[k], backend, workers, root, checks, opt.compare_msd)
                            if rep:
                                trials[k].append(row)
                                if raw:
                                    raw_rows.writerow([case.key, backend, k, rep, row[0], row[1] or "", row[2]])
                                    raw.flush()
                for case, trials in records.items():
                    for k, runs in trials.items():
                        base = []
                        if k == "after":
                            base = trials.get("before", [])
                            if case.name in NEW:
                                for control, values in records.items():
                                    if control.mode == "io" and control.name == NEW[case.name]:
                                        base = values["after"]
                        report(writer, case, backend, workers, k, runs, base)
        if raw:
            raw.close()


if __name__ == "__main__":
    main()
