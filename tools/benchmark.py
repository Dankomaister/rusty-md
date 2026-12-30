"""Interleaved trajectory measurements. Run in the repository root.

Stdout is raw CSV. Stderr includes median absolute deviations and throughput.
The optional baselines come from local Git history. All builds are offline.
"""
import argparse
import csv
from dataclasses import dataclass, replace
import io
from math import isfinite
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
import tarfile
import tempfile

import cuda_selection as gpu


@dataclass(frozen=True)
class Case:
    system: str
    steps: int
    ensemble: str = "nve"
    skin: float = 0.6
    interval: str = "100"
    tile: str = "1x1x1"
    params: str = ""
    warmup: int = 50


LJ = "lj:orthorhombic/Ar_500"
MORSE = "morse:triclinic/Ar_500"
FE = "nep:FeC_set_5"
BULK = Case("lj:triclinic/Ar_500", 5000, tile="2x2x1")
SUITES = {
    "smoke": [Case(LJ, 100), Case(FE, 10)],
    "main": [Case(LJ, 15000), Case(MORSE, 10000), BULK, Case(FE, 1200),
             Case("nep:C", 800), Case("nep:NiBN", 1600), Case("nep:YC", 2200)],
    "scaling": [Case(LJ, 15000), BULK, Case(FE, 1200), Case("nep:C", 800)],
    # Longer NVT segments expose sustained rates and changes in
    # list lifetime as the systems evolve beyond their initial states.
    "sustained": [Case(LJ, 1_000_000, "svr"), Case("nep:C", 50_000, "svr"),
                  Case("nep:FeCH", 20_000, "svr")],
    "controls": [Case(law, steps, ensemble, interval=output)
                 for law, steps in [(MORSE, 10000), ("nep:YC", 2200)]
                 for ensemble, output in [("nve", "0"), ("nve", "full:1"),
                                          ("nhc", "100"), ("svr", "100")]],
    "variants": [Case(LJ, 1200, skin=0.), Case(LJ, 12000, skin=1.2),
                 Case(MORSE, 10000, params="0.0097:1.75:3.72:6.4"),
                 Case("lj:triclinic/Ar_108", 20000, params="0.0099:3.32:10.4"),
                 Case(FE, 300, skin=0.), Case("nep:C", 800, skin=0.25),
                 Case("nep:NiBN_1", 1200)],
    "held": [Case("lj:triclinic/Ar_cluster_923", 10000),
             Case("morse:triclinic/Ar_cluster_923", 8000, params="0.009:1.42:3.68:7.6"),
             Case("nep:ReC", 600), Case("nep:FeCH", 160)],
    "extra": [Case("extra:" + name, 1200) for name in ("Si", "SiNW", "GaAs", "PbTe")],
    "held-extra": [Case("extra:LiH", 1200), Case("extra:Diamond", 750)],
}
BASE = {"portable": "95ea05ebbce04db133c90536179953e65a043593",
        "avx512": "219d2784688fc91f00417d877e2228cc5c70aa1e"}


def build(revision, source):
    dest = Path("target/benchmarks", revision).resolve()
    if revision != "current":
        # Use the same CLI and affinity protocol with both earlier libraries.
        archive = subprocess.check_output(["git", "archive", revision, "src",
                                           "Cargo.toml", "Cargo.lock", "build.rs"])
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(source, filter="data")
        # Final driver before the optional XYZ export, which relies
        # on System::write_xyz added after both historical revisions.
        driver = subprocess.check_output(["git", "show", "c59341f512921e5fed21141abde9c2273d438ce0:tools/bench.rs"], text=True)
        if revision == BASE["portable"]:
            driver = driver.replace('"avx512" => Backend::Avx512,', '')
        (source / "tools").mkdir()
        (source / "tools/bench.rs").write_text(driver)
        with (source / "Cargo.toml").open("a") as f:
            f.write("\n[features]\nprofile = []\n")
    subprocess.run(["cargo", "build", "--release", "--offline", "--locked",
                    "--bin", "rmd-bench", "--target-dir", dest], cwd=source, check=True)
    return dest / "release/rmd-bench"


def invocation(exe, case, backend, workers, placement, initial=None, trace=None, timestep=None):
    args = [exe, case.system, backend, str(workers), str(case.steps), "1", str(case.warmup),
            case.ensemble, str(case.skin), case.interval, case.tile]
    if case.params:
        args.append(case.params)
    env = os.environ.copy()
    env.pop("RMD_CPUS", None)
    env.pop("RMD_INITIAL_XYZ", None)
    env.pop("RMD_COUNTER_GATE", None)
    env.pop("RMD_TRACE", None)
    env.pop("RMD_REBUILD_STEPS", None)
    # This historical matrix and its reference replays use 1 fs throughout.
    # Leave optional setup columns out so mixed revisions share a CSV schema.
    env.pop("RMD_DT_FS", None)
    env.pop("RMD_COSTS", None)
    if timestep is not None:
        env["RMD_DT_FS"] = str(timestep)
        env["RMD_COSTS"] = "1"
    if initial:
        env["RMD_INITIAL_XYZ"] = str(initial)
    if placement:
        env["RMD_CPUS"] = placement
    if trace:
        env["RMD_TRACE"] = str(trace)
    return args, env


def measure(exe, case, backend, workers, placement, initial=None, trace=None, timestep=None):
    args, env = invocation(exe, case, backend, workers, placement, initial, trace, timestep)
    run = subprocess.run(args, text=True, capture_output=True, env=env)
    if run.returncode:
        sys.stderr.write(run.stderr)
        run.check_returncode()
    row, = csv.DictReader(io.StringIO(run.stdout))
    if backend.startswith("cuda:"):
        gpu.require(row, backend[5:])
    elif row["backend"].lower() != backend:
        raise ValueError(f"requested {backend} but measured {row['backend']}")
    return row


def compare_reference(opts, exe, case, label, initial_k100, reference):
    """Shuffle external and Rust trajectories on one core. Check K at 100 fs."""
    rng = Random(98126)
    samples = {label: [], "portable": []}
    if not opts.portable_only:
        samples["avx512"] = []
    error = 0.
    for _ in range(opts.repeats):
        for backend in rng.sample(list(samples), len(samples)):
            if backend == label:
                time, k = reference()
                if not isfinite(k) or abs(k - initial_k100) > 1e-10:
                    raise ValueError(f"kinetic energy differs at 100 fs, {initial_k100} vs {k}")
                error = max(error, abs(k - initial_k100))
            else:
                time = float(measure(exe, case, backend, 1, str(opts.cpu))["us_step"])
            if not isfinite(time) or time <= 0:
                raise ValueError(f"invalid time for {backend}")
            samples[backend].append(time)
    print(f"{case.system} max |dK| at 100 fs {error:.4g} eV")
    for backend, times in samples.items():
        med = median(times)
        mad = median(abs(t - med) for t in times)
        print(f"{case.system} {backend} {med:.3f} µs/step (MAD {mad:.3f}), "
              f"{86.4/med:.6f} µs/day, raw {times}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="+", choices=SUITES)
    parser.add_argument("--workers", type=int, nargs="+")
    parser.add_argument("--cpus", help="comma-separated CPU IDs, in order (Linux taskset)")
    parser.add_argument("--backend", choices=[*BASE, "cuda"], nargs="+", default=list(BASE))
    parser.add_argument("--devices", help="CUDA ordinal or list, e.g. 0 or 0,1")
    parser.add_argument("--cuda-binary", type=Path, default=Path("target/cuda/release/rmd-bench"),
                        help="CUDA executable built with tools/cuda-oxide.sh build --release")
    parser.add_argument("--baseline", action="store_true", help="also time first implementations")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--step-multiplier", type=int, default=1,
                        help="multiply the timed duration, keeping the 50-step warmup")
    opts = parser.parse_args()
    device = gpu.requested(parser, opts.devices, opts.backend)
    if opts.backend == ["cuda"] and (opts.workers not in (None, [1]) or opts.baseline):
        parser.error("CUDA needs one host worker. The historical baselines are CPU only")
    if opts.workers is None:
        opts.workers = [1] if opts.backend == ["cuda"] else [1, 8]
    if opts.step_multiplier <= 0:
        parser.error("step multiplier must be positive")
    cpus = opts.cpus.split(",") if opts.cpus else []
    if min(opts.workers) < 1 or opts.repeats < 1 or (cpus and len(cpus) < max(opts.workers)):
        parser.error("use positive worker counts and repeats, and enough CPUs if pinning")
    executables = {}
    if any(b in BASE for b in opts.backend):
        executables["current"] = build("current", Path("."))
    if device:
        if not opts.cuda_binary.is_file():
            parser.error(f"build the opt-in CUDA driver first: {opts.cuda_binary}")
        executables["cuda"] = opts.cuda_binary.resolve()
    if opts.baseline:
        for backend in opts.backend:
            if backend not in BASE:
                continue
            with tempfile.TemporaryDirectory() as root:
                rev = BASE[backend]
                executables[rev] = build(rev, Path(root))
    writer = None
    rng = Random(8635)
    cpu = [(rev, b) for b in opts.backend if b in BASE for rev in executables
           if rev in ("current", BASE[b])]
    counts = list(dict.fromkeys([*opts.workers, *([1] if device else [])]))
    for case in dict.fromkeys(c for suite in opts.suite for c in SUITES[suite]):
        case = replace(case, steps=case.steps * opts.step_multiplier)
        for workers in counts:
            variants = list(cpu) if workers in opts.workers else []
            if device and workers == 1:
                variants.append(("cuda", device))
            placement = ",".join(cpus[:workers])
            samples = {v: [] for v in variants}
            print(f"{case} × {workers}", file=sys.stderr)
            for rep in range(1, opts.repeats + 1):
                order = variants.copy()
                rng.shuffle(order)
                for rev, backend in order:
                    row = measure(executables[rev], case, backend, workers, placement)
                    row.update(rep=rep, revision=rev, cpus=placement)
                    samples[rev, backend].append(float(row["us_step"]))
                    if writer is None:
                        writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    sys.stdout.flush()
            for (rev, backend), times in samples.items():
                med = median(times)
                mad = median(abs(t - med) for t in times)
                print(f"  {backend} {rev[:7]} {med:.3f} µs/step (MAD {mad:.3f}), "
                      f"{86.4/med:.6f} µs/day", file=sys.stderr)


if __name__ == "__main__":
    main()
