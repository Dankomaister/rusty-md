"""Measure the standalone RDF driver on matched, interleaved release builds."""
import argparse
from contextlib import nullcontext
import csv
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys


def measure(binary, backend, cpus, path, radius, bins, samples, mode):
    xyz, law = (path, "lj") if path.is_file() else (path / "model.xyz", path / "nep.txt")
    args = ["taskset", "-c", ",".join(cpus), binary, backend, str(len(cpus)),
            xyz, law, str(radius), str(bins), str(samples), mode]
    us, value = map(float, subprocess.check_output(args).split())
    if not (us > 0 and isfinite(us) and isfinite(value)):
        raise ValueError(f"invalid measurement {us} {value}")
    return us, value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", nargs="+", type=Path, help="release directories, baseline first")
    parser.add_argument("--models", required=True, type=Path, help="directory with C and FeCH")
    parser.add_argument("--cpus", required=True, help="comma-separated physical CPU numbers")
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--backend", required=True, nargs="+", choices=["portable", "avx512", "cuda"])
    parser.add_argument("--devices", default="0", help="CUDA ordinal or list, e.g. 0,1")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--raw", type=Path, help="save individual timings and RDF checksums")
    parser.add_argument("--shuffle-seed", type=int, help="randomize build order within each trial")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--case", action="append", nargs=5,
                       metavar=("INPUT", "CUTOFF", "BINS", "MODE", "SAMPLES"),
                       help="override cases using NEP directories or XYZ files (zero-strength LJ)")
    suite.add_argument("--edit-control", action="store_true",
                        help="compare fixed, first and repeated post-edit samples with the same shells")
    opt = parser.parse_args()
    cpus = opt.cpus.split(",")
    if opt.backend == ["cuda"]:
        opt.workers = [1]
    if min(opt.workers + [opt.repeats]) < 1 or max(opt.workers) > len(set(cpus)):
        parser.error("use positive worker counts and repeats and give every worker a CPU")
    with opt.raw.open("x") if opt.raw else nullcontext() as output:
        compare(opt, cpus, output)


def compare(opt, cpus, output):
    fields = ["model", "backend", "workers", "cutoff_A", "bins", "mode", "samples"]
    raw = csv.writer(output, lineterminator="\n") if output else None
    if raw:
        raw.writerow([*fields, "trial", "build", "us", "checksum"])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([*fields, "build", "median_us", "mad_us", "paired_speedup"])
    cases = [(4, 80, "fixed"), (7, 68, "fixed"), (10, 240, "fixed"), (7, 128, "edit")]
    if opt.edit_control:
        cases = [(7, 128, mode) for mode in ("fixed", "edit", "warm-edit")]
    rng = Random(opt.shuffle_seed) if opt.shuffle_seed is not None else None
    workload = opt.case or [
        (model, r, h, mode, 12 if opt.edit_control or mode == "edit" or model == "FeCH" else 120)
        for model in ["C", "FeCH"] for r, h, mode in cases
    ]
    for model, radius, bins, mode, samples in workload:
        for name in opt.backend:
            backend = f"cuda:{opt.devices}" if name == "cuda" else name
            for workers in ([1] if name == "cuda" else opt.workers):
                case = [model, backend, workers, radius, bins, mode, samples]
                times = [[] for _ in opt.builds]
                reference = None
                # Discard one full pair in addition to the three warmup frames per process.
                for rep in range(-1, opt.repeats):
                    order = list(range(len(times)))
                    if rng:
                        rng.shuffle(order)
                    elif rep % 2:
                        order.reverse()
                    for i in order:
                        us, value = measure(opt.builds[i] / "rdf-bench", backend, cpus[:workers],
                                            opt.models / model, radius, bins, samples, mode)
                        if reference is None:
                            reference = value
                        if not isclose(reference, value, rel_tol=2e-12):
                            raise ValueError(f"{case} checksum changed {reference} -> {value}")
                        if rep >= 0:
                            times[i].append(us)
                            if raw:
                                raw.writerow([*case, rep, i, us, value])
                for i, series in enumerate(times):
                    med = median(series)
                    mad = median(abs(t - med) for t in series)
                    speedup = median(a/b for a, b in zip(times[0], series))
                    writer.writerow([*case, i, f"{med:.2f}", f"{mad:.2f}", f"{speedup:.2f}"])
                sys.stdout.flush()


if __name__ == "__main__":
    main()
