"""Interleaved end-to-end CLI trials including setup, trajectory and file I/O.

Use --tune for CPU worker selection and --workers to compare those teams
with the two CUDA releases. Specify the path to each rusty-md executable.
Use a fresh directory. Repetition zero is a warmup excluded from the summary.
"""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import statistics
import subprocess
import sys
import time

from protocol_bench import FILES, Protocol, cli_args, slab
import rdf_protocol
from trajectory_comparison import arguments, build, identity, save


ROOT = Path(__file__).resolve().parents[1]
CASES = ("carbon.io", "sparse.io", "ramp.io", "sine.io", "production.io",
         "growth.io", "stress.io", "carbon.rdf", "sparse.rdf", "growth.rdf",
         "exchange.rdf", "feedback", "observations")


@dataclass(frozen=True)
class Script:
    label: str
    interval: int
    source: Path
    inputs: tuple[Path, ...]
    steps: int
    dt: float
    atoms: int
    inserted: int
    deleted: int
    protocol: Protocol | None = None


def scripts(label, root, models, steps, *, slab_root=None):
    name, _, mode = label.partition(".")
    if mode:
        case = Protocol(models, slab_root or root, name, "io" if mode == "io" else "plain", steps)
        intervals = (0, 5 if name == "exchange" else 100) if mode == "rdf" else (-1,)
        for period in intervals:
            if mode == "io":
                text, key = case.script(), case.key
            else:
                text, key = rdf_protocol.script(case, period)[0], f"{name}-{period}"
            path = root / (key + ".rmd")
            path.write_text(text)
            yield Script(label, period, path, (case.fit, case.xyz), steps + case.warm,
                         case.dt, case.initial, case.insertions, case.deletions, case)
        return
    xyz = ROOT / "examples/argon-fcc.xyz"
    quoted = '"' + str(xyz).replace("\\", "\\\\").replace('"', '\\"') + '"'
    path = root / f"{name}.rmd"
    if name == "feedback":
        setup = (ROOT / "examples/fixed.rmd").read_text().split("output print", 1)[0]
        path.write_text(setup.replace("argon-fcc.xyz", quoted) +
                        "compute value temperature as measured every 1 step\n"
                        "ensemble nvt svr temperature (35 + (measured.samples and measured > 33))"
                        " K tau 100 fs seed 42\n"
                        f"run {5 * steps} steps\n"
                        "output print step temperature potential measured measured.samples\n")
        yield Script(label, -1, path, (xyz,), 5 * steps, 1., 108, 0, 0)
    else:
        text = (ROOT / "tools/observation_stress.rmd").read_text()
        path.write_text(text.replace("../examples/argon-fcc.xyz", quoted)
                        .replace("25000 steps", f"{steps // 2} steps"))
        yield Script(label, -1, path, (xyz,), steps, 0.5, 108, steps // 50, steps // 50)


def command(script, binary, backend, workers):
    return [str(binary), *cli_args(backend, workers), script.source.name]


def measure(script, binary, backend, workers, checks, rep, label, suffix=""):
    root, case = script.source.parent, script.protocol
    rdf = ""
    if case and script.interval == -1:
        wall, _, size = case.run(binary.parent, backend, str(workers), root, checks)
        output = FILES
        state = hashlib.sha256(b"".join((root / p).read_bytes() for p in FILES)).hexdigest()
    elif case:
        ns, _, size, state, rdf = rdf_protocol.measure(
            binary, backend, workers, root, case, script.interval, checks, suffix)
        wall = ns * 1e-9
        output = ["movie.xyz", "thermo.txt"] + (["rdf.txt"] if rdf else [])
    else:
        cmd = command(script, binary, backend, workers)
        start = time.perf_counter_ns()
        data = subprocess.check_output(cmd, cwd=root)
        wall = (time.perf_counter_ns() - start) * 1e-9
        rows = data.decode().splitlines()
        last = rows[-1].split()
        assert all(math.isfinite(float(x)) for line in rows for x in line.split())
        n = script.steps
        if script.label == "feedback":
            assert len(rows) == 1 and len(last) == 5 and int(last[0]) == int(last[-1]) == n
            assert 0 < float(last[1]) == float(last[3])
        else:
            assert len(rows) == n // 1000 + 1
            assert list(map(int, last)) == [n, 108, 108 + n // 50, n, n // 5, n // 7,
                                           n // 3, n // 9, n // 9, n // 2]
        state = hashlib.sha256(data).hexdigest()
        assert checks.setdefault("hash", state) == state
        output, size = ["stdout.txt"], len(data)
        (root / "stdout.txt").write_bytes(data)

    if rep == 1 and label:
        dest = root / "samples" / f"{script.label}-{script.interval}-{label}-{backend}"
        dest.mkdir(parents=True)
        for name in output:
            shutil.copyfile(root / name, dest / name)
    us = 1e6 * wall / script.steps
    return dict(case=script.label, interval=script.interval, backend=backend, workers=workers,
                rep=rep, steps=script.steps, dt_fs=script.dt, n0=script.atoms,
                insertions=script.inserted, deletions=script.deleted, wall_s=wall,
                us_step=us, us_day=86.4 * script.dt / us, us_day_1fs=86.4 / us,
                output_bytes=size, output_sha256=state, rdf_sha256=rdf)


def selections(options, manifest):
    cpus = manifest["cpus"]
    if options.tune:
        return {}
    tuning = json.loads(options.workers.with_name("manifest.json").read_text())
    if (tuning["builds"]["cpu"]["sha256"] != manifest["builds"]["cpu"]["sha256"]
            or tuning["cpus"] != cpus):
        raise ValueError("the CPU binary or affinity differs from the tuning run")
    manifest["selection"] = identity(options.workers)
    selected = {}
    with options.workers.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["case"], row["backend"]
            count = int(row["workers"])
            if key in selected or not 1 <= count <= len(cpus):
                raise ValueError(f"invalid or duplicate worker selection {key}")
            selected[key] = count
    # Paths change in the fresh output directory and tuning runs can be
    # shorter. Require the exact same models and initial structures.
    previous = {(r["label"], r["interval"]): [f["sha256"] for f in r["inputs"][1:]]
                for r in tuning["records"]}
    for r in manifest["records"]:
        key = r["label"], r["interval"]
        if previous[key] != [f["sha256"] for f in r["inputs"][1:]]:
            raise ValueError(f"changed inputs since tuning for {key}")
    return selected


def variants(options, selected, case):
    for backend in ("portable", "avx512"):
        for n in options.tune or [selected[case, backend]]:
            yield "cpu", backend, n
    for devices in options.devices or ():
        for label in ("initial", "cuda"):
            yield label, f"cuda:{devices}", 1


def summarize(rows, repeats):
    assert len(rows) == repeats
    assert len({(r["output_sha256"], r["rdf_sha256"]) for r in rows}) == 1
    summary = rows[0].copy()
    del summary["rep"]
    for k in ("wall_s", "us_step", "us_day", "us_day_1fs"):
        m = statistics.median(r[k] for r in rows)
        summary[k] = m
        summary[k + "_mad"] = statistics.median(abs(r[k] - m) for r in rows)
    summary["n"] = repeats
    return summary


def run(opt):
    builds = {"cpu": build(*opt.cpu)}
    if not opt.tune:
        builds.update(initial=build(*opt.initial), cuda=build(*opt.cuda))
    binaries = {key: Path(info["path"]) for key, info in builds.items()}
    if any(p.name != "rusty-md" for p in binaries.values()):
        raise ValueError("supply the rusty-md CLI executable in each release directory")
    root, models = opt.out.resolve(), opt.models.resolve()
    root.mkdir(parents=True)
    slab(root / "slab.xyz")
    cpus = list(map(int, opt.cpus))
    manifest = dict(command=shlex.join(sys.argv), builds=builds, cpus=cpus, steps=opt.steps,
                    cases=opt.cases, repeats=opt.repeats, seed=opt.seed, records=[])
    scripts_by_case = {name: list(scripts(name, root, models, opt.steps)) for name in opt.cases}
    for group in scripts_by_case.values():
        for script in group:
            manifest["records"].append(dict(
                label=script.label, interval=script.interval, cwd=str(root),
                inputs=[identity(path) for path in (script.source, *script.inputs)]))
    selected = selections(opt, manifest)
    jobs = defaultdict(list)
    manifest["runs"] = []
    for name, group in scripts_by_case.items():
        for script in group:
            for label, backend, n in variants(opt, selected, name):
                cmd = command(script, binaries[label], backend, n)
                jobs[name].append((script, label, backend, n))
                manifest["runs"].append(dict(case=name, interval=script.interval, build=label,
                                             cpus=cpus[:n], command=shlex.join(cmd)))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2))
    rng = random.Random(opt.seed)
    checks, groups = defaultdict(dict), defaultdict(list)
    with (root / "raw.csv").open("x", newline="") as out:
        writer = None
        for rep in range(opt.repeats + 1):
            for name in rng.sample(opt.cases, len(opt.cases)):
                print(f"{rep}/{opt.repeats} {name}", flush=True)
                for script, label, backend, n in rng.sample(jobs[name], len(jobs[name])):
                    os.sched_setaffinity(0, cpus[:n])
                    assert os.sched_getaffinity(0) == set(cpus[:n])
                    key = name, label, backend, n
                    row = measure(script, binaries[label], backend, n, checks[key], rep,
                                  None if opt.tune else label)
                    row["build"] = label
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    if rep:
                        groups[*key, script.interval].append(row)
    summary = [summarize(groups[k], opt.repeats) for k in sorted(groups)]
    save(root / "summary.csv", summary)
    if opt.tune:
        wins = defaultdict(list)
        for row in summary:
            # Keep each RDF/no-RDF pair on the same tuned team.
            if row["interval"] != 0:
                wins[row["case"], row["backend"]].append(row)
        save(root / "workers.csv", [min(rows, key=lambda x: (x["wall_s"], x["workers"]))
                                    for rows in wins.values()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("assets/nep"))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--steps", type=int, default=1000)
    opt = arguments(parser, 16739)
    if not __debug__:
        parser.error("output validation requires Python assertions")
    if len(set(opt.cases)) != len(opt.cases) or opt.steps < 1 or opt.steps % 1000:
        parser.error("use distinct cases and a positive multiple of 1000 steps")
    run(opt)


if __name__ == "__main__":
    main()
