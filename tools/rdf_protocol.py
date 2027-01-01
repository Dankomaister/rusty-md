"""Interleave full CLI trajectories with identical real I/O, plus optional RDF."""
import argparse
import csv
from hashlib import sha256
from itertools import product
from math import isfinite
import os
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter_ns

from protocol_bench import Protocol, cli_args, slab, trial_key


def exchange(case, rdf):
    # Alternate edits in the moving carbon crystal. Request each sample
    # immediately after an edit, before any other observation or MD step.
    lines = case.setup()
    sample = ["    compute sample g"] if rdf else []
    if rdf:
        # Defer the automatic observation past the run. Only explicit samples count.
        lines.append(f"{rdf} every {case.steps + 1} steps")
    lines += [f"for pair in 0..{case.steps // 10} {{",
              "    run 5 steps",
              "    let site = id(atoms - 1)"]
    lines += [f"    let saved_{q} = {q}(site)" for q in ("x", "y", "z", "vx", "vy", "vz")]
    lines += ["    modify delete id site", *sample,
              "    run 5 steps",
              "    modify insert C at saved_x saved_y saved_z A "
              "velocity saved_vx saved_vy saved_vz A/fs", *sample]
    if rdf:
        lines.append("    if step % 500 == 0 {output result g to rdf.txt}")
    lines += ["    if step % 100 == 0 {output thermo to thermo.txt}",
              "    if step % 1000 == 0 {output xyz to movie.xyz}",
              "}"]
    return lines


def script(case, interval):
    radius, bins = (4, 80) if case.name == "sparse" else (7, 128)
    rdf = f"compute rdf bins {bins} cutoff {radius} A as g" if interval else None
    if case.name == "exchange":
        lines = exchange(case, rdf)
    else:
        lines = case.setup()
        if rdf:
            lines += [f"{rdf} every {interval} steps",
                      "output result g to rdf.txt every 500 steps"]
        lines += ["output thermo to thermo.txt every 100 steps",
                  "output xyz to movie.xyz every 1000 steps",
                  f"run {case.steps} steps"]
    lines.append("output print step atoms total temperature last_id x(id(0)) vz(id(0))")
    return "\n".join(lines) + "\n", radius, bins


def measure(binary, backend, workers, root, case, interval, checks, suffix=""):
    text, radius, bins = script(case, interval)
    source = root / f"{case.name}-{interval}.rmd"
    source.write_text(text + suffix)
    thermo, xyz, rdf = [root / f for f in ("thermo.txt", "movie.xyz", "rdf.txt")]
    for path in (thermo, xyz, rdf):
        path.unlink(missing_ok=True)
    cmd = [binary, *cli_args(backend, workers), source.name]
    start = perf_counter_ns()
    state = subprocess.check_output(cmd, cwd=root)
    ns = perf_counter_ns() - start
    # Compare dynamics with/without RDF in every interleaved build.
    key = trial_key(backend, binary, case.name, workers)
    last = state.split()
    assert len(last) == 7 and all(isfinite(float(x)) for x in last)
    assert int(last[0]) == case.steps and int(last[1]) == case.count(case.steps)
    rows = thermo.read_text().splitlines()
    assert len(rows) == case.steps // 100
    for i, row in enumerate(rows, 1):
        s, t, n, temp, k, u, e = map(float, row.split())
        assert s == i*100 and t == s*case.dt and n == case.count(i*100)
        assert temp > 0 and isfinite(e) and k + u == e
    assert (e, temp) == tuple(map(float, last[2:4]))
    with xyz.open() as stream:
        for i in range(1000, case.steps + 1, 1000):
            count = int(next(stream))
            assert count == case.count(i) and f"Step={i}" in next(stream).split()
            ids = [int(next(stream).split()[-1]) for _ in range(count)]
            expected = list(range(1, case.initial + 1))
            if case.name == "growth":
                expected.extend(range(case.initial + i//1000 + 1, case.initial + i//500 + 1))
            elif case.name == "exchange":
                expected[-1] += i // 10
            assert ids == expected
        assert next(stream, None) is None
    digest = sha256(state + thermo.read_bytes() + xyz.read_bytes()).hexdigest()
    assert checks.setdefault(key, digest) == digest, (cmd, "trajectory mismatch")
    size = xyz.stat().st_size + thermo.stat().st_size
    rdf_hash = ""
    if interval:
        rows = rdf.read_text().splitlines()
        assert len(rows) == bins * (case.steps // 500)
        for i, row in enumerate(rows):
            step = 500 * (1 + i // bins)
            f = row.split()
            assert int(f[0]) == step and float(f[1]) == step * case.dt
            assert f[2] == "g" and int(f[3]) == step // interval
            assert float(f[4]) == float(f[5]) == step * case.dt
            assert int(f[6]) == case.count(step) and int(f[7]) == i % bins
            assert float(f[8]) == (i % bins + 0.5) * radius / bins
            assert isfinite(float(f[-1])) and float(f[-1]) >= 0
        rdf_hash = sha256(rdf.read_bytes()).hexdigest()
        assert checks.setdefault((*key, interval), rdf_hash) == rdf_hash, (cmd, "RDF mismatch")
        size += rdf.stat().st_size
    return ns, ns / (1e3*case.steps), size, digest, rdf_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path, nargs="+", help="release directories, oldest first")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory for inputs and measurements")
    parser.add_argument("--cpus", required=True, help="comma-separated physical CPU numbers")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--backend", required=True, nargs="+", choices=["portable", "avx512", "cuda"])
    parser.add_argument("--devices", default="0", help="CUDA device ordinal or list, e.g. 0,1")
    parser.add_argument("--cases", nargs="+", choices=["carbon", "sparse", "growth", "stress", "exchange"],
                        default=["carbon", "sparse", "growth"])
    parser.add_argument("--steps", default=1000, type=int)
    parser.add_argument("--repeats", default=9, type=int)
    parser.add_argument("--interval", default=100, type=int, help="RDF period in steps")
    opt = parser.parse_args()
    if not __debug__:
        parser.error("output validation requires Python assertions")
    cpus = list(map(int, opt.cpus.split(",")))
    if opt.steps < 1 or opt.steps % 1000 or opt.interval <= 0 or 500 % opt.interval:
        parser.error("steps must be a positive multiple of 1000 and the interval must divide 500")
    if "exchange" in opt.cases and opt.interval != 5:
        parser.error("exchange samples after each alternating carbon edit, use --interval 5")
    cpu_backends = [b for b in opt.backend if b != "cuda"]
    workers = opt.workers if cpu_backends else [1]
    if min(workers + [opt.repeats]) < 1 or max(workers) > len(cpus) or len(set(cpus)) != len(cpus):
        parser.error("give each worker a distinct core and request positive counts")
    root = opt.out.resolve()
    root.mkdir(parents=True)
    slab(root / "slab.xyz")
    builds = [p.resolve() / "rusty-md" for p in opt.builds]
    trials = list(product(opt.cases, cpu_backends, workers))
    if "cuda" in opt.backend:
        trials.extend((case, f"cuda:{opt.devices}", 1) for case in opt.cases)
    variants = list(product((0, opt.interval), range(len(builds))))
    checks = {}
    rng = Random(32717)
    with (root / "raw.csv").open("x") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow("case backend workers dt_fs steps insertions deletions interval trial build "
                        "wall_ns us_step output_bytes trajectory_sha256 rdf_sha256".split())
        for trial in range(-1, opt.repeats):
            for name, backend, n in rng.sample(trials, len(trials)):
                os.sched_setaffinity(0, cpus[:n])
                case = Protocol(opt.models.resolve(), root, name, "plain", opt.steps)
                for interval, build in rng.sample(variants, len(variants)):
                    result = measure(builds[build], backend, n, root, case, interval, checks)
                    if trial >= 0:
                        writer.writerow([name, backend, n, case.dt, case.steps, case.insertions,
                                         case.deletions, interval, trial, build, *result])
                        out.flush()


if __name__ == "__main__":
    main()
