"""Check evolving benchmark configurations from the repository root.

Build target/check-frames and the two external reference executables as in
docs/VALIDATION.md. Override the LAMMPS executable with RMD_LMP. --compare
also requires exact reproduction of the printed trajectory checksums. If
the summary spans multiple executable layouts, check every layout. Use
that option only for matching sources, hardware and floating-point flags.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

import cuda_selection as gpu
from shape_cases import build_reference
from study import MATRIX, SUITES


def matching_rows(case, workers, rows):
    defaults = {"lj": "0.01032:3.405:8.5", "morse": "0.0108:1.55:3.8:8.5"}
    parameters = case.params or defaults.get(case.system.split(":")[0], "")
    return [
        r for r in rows if r["case"] == case.system and r["tile"] == case.tile
        and r["workers"] == str(workers)
        and r["ensemble"] == case.ensemble and float(r["skin"]) == case.skin
        and r["output"] == case.interval and int(r["warmup"]) == case.warmup
        and int(r["steps"]) == case.steps
        and parameters == r["pair"]
    ]


def verify(case, backend, fields, workers, rows):
    matches = [r for r in matching_rows(case, workers, rows) if r["backend"] == backend]
    if rows and "layout_seed" in rows[0]:
        count = max(int(r["layout_seed"]) for r in rows)
        seeds = sorted(int(r["layout_seed"]) for r in matches)
        if (not seeds or len(seeds) != count or len({r["cpus"] for r in matches}) != 1
                or any(i != x for i, x in enumerate(seeds, 1))):
            raise ValueError(f"{case.system} {backend} expected one row per layout and one placement")
    elif len(matches) != 1:
        raise ValueError(f"{case.system} {backend} has {len(matches)} matching rows")
    for r in matches:
        for name, key in [("K", "final_kinetic"), ("builds", "rebuilds"),
                          ("entries", "entries"), ("active", "active")]:
            if fields[name] != r[key]:
                raise ValueError(f"{case.system} {backend} {key} {fields[name]} vs {r[key]}")


def check_output(case, workers, rows, output, devices=None):
    allowed = {gpu.label(devices)} if devices else {"Portable", "Avx512"}
    seen = set()
    for line in output.splitlines():
        name, backend, count, label, *fields = gpu.fields(line)
        if (name != case.system.split(":")[1] or backend not in allowed
                or backend in seen or int(count) <= 0 or label != "frames"):
            raise ValueError(f"unexpected replay result {line}")
        seen.add(backend)
        values = dict(x.split("=") for x in fields)
        if devices:
            gpu.require(dict(backend=backend, **values), devices)
        if rows is not None:
            verify(case, backend, values, workers, rows)
    # Check that every requested backend ran, even on a different host.
    expected = allowed if devices else {"Portable"} if rows is None else {
        r["backend"] for r in matching_rows(case, workers, rows)
    }
    if not expected:
        raise ValueError(f"{case.system} has no matching rows")
    if not expected <= seen:
        raise ValueError(f"{case.system} missing replay results for {expected - seen}")


def settings(opts):
    if opts.matrix:
        for groups, budgets in MATRIX:
            for n in ([1] if opts.devices else budgets):
                if opts.workers in (None, n):
                    for group in groups:
                        yield group, n
        return
    groups = ("translated",) if opts.translated else ("held", "held-extra", "reserved")
    for group in ((opts.suite,) if opts.suite else groups):
        yield group, 8 if opts.workers is None else opts.workers


def check(job, rows, matrix, checker="target/check-frames", count_failed=False, initial=None,
          devices=None, diagnostics=None):
    group, workers, index, case, reference = job
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if devices:
        env["RMD_CUDA_REQUIRED"] = devices
    pair = case.system.startswith(("lj:", "morse:", "gas:"))
    helper = "tools/lammps_frame.py" if pair else reference
    if matrix and group in ("diagnostic", "flight", "imbalance", "channels", "basis"):
        env["RMD_FRAME_SWEEP"] = "1"
    if initial:
        case = replace(case, warmup=0, steps=0)
    if initial == "integer":
        helper = "tools/exact_frame.py"
        env["RMD_NEP_REFERENCE"] = str(reference)
    elif group in ("translated", "held-tilted", "held-offsets", "shifts"):
        helper = "tools/translated.py"
        env["RMD_IMAGE_LIMIT"] = case.system.rsplit("_", 1)[1]
    args = [checker, helper, "--study", "--output", case.interval,
            case.system, case.tile, case.ensemble, str(case.skin), str(workers),
            str(case.warmup), str(case.steps)]
    if case.params:
        args.append(case.params)
    if count_failed:
        env["RMD_COUNT_FAILED"] = "1"
    result = subprocess.run(args, text=True, env=env, stdout=subprocess.PIPE, stderr=diagnostics)
    if not count_failed:
        result.check_returncode()
    output = result.stdout
    check_output(case, workers, rows, output, devices)
    if initial and any(gpu.fields(line)[2] != "1" for line in output.splitlines()):
        raise ValueError(f"{case.system} expected just the initial state")
    failures = 0
    if count_failed:
        # A failed comparison must still fail the complete suite. Any other
        # child error stops immediately, including a nonfinite value.
        for line in output.splitlines():
            fields = dict(x.split("=") for x in gpu.fields(line)[4:])
            failures += int(fields["failed_frames"])
        if result.returncode != int(failures > 0):
            raise RuntimeError(f"unexpected checker exit {result.returncode} for {case.system}")
    prefix = f"{group} workers={workers} case={index} " if matrix else ""
    return "\n".join(prefix + line for line in output.splitlines()), failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checker", type=Path, default=Path("target/check-frames"),
                        help="frame checker linked against the revision under test")
    parser.add_argument("--devices", default=os.environ.get("RMD_CUDA_REQUIRED"),
                        help="require the selected CUDA ordinals and one host worker")
    parser.add_argument("--count-failed", action="store_true",
                        help="count every out-of-tolerance frame before exiting with an error")
    parser.add_argument("--jobs", type=int, default=1,
                        help="independent checker processes (each starts its own simulation)")
    parser.add_argument("--workers", type=int,
                        help="matrix subset or team size for a single suite (default 8)")
    category = parser.add_mutually_exclusive_group()
    category.add_argument("--matrix", action="store_true",
                          help="replay all suites at their study worker counts")
    category.add_argument("--suite", choices=SUITES,
                          help="check a different suite in place of the initial evaluation cases")
    category.add_argument("--translated", action="store_true",
                          help="check the translated suite in place of the held-out suites")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--compare", nargs=2, metavar=("SUMMARY", "REVISION"))
    scope.add_argument("--initial", choices=("default", "integer"),
                       help="only check initial states using the study references or exact "
                            "integer images and 90-digit pair sums")
    parser.add_argument("--reference", type=Path,
                        help="independent NEP executable for an optional suite")
    opts = parser.parse_args()
    if opts.devices is not None:
        gpu.ordinals(opts.devices)
        if opts.workers not in (None, 1):
            parser.error("CUDA frame replays require one host worker")
        opts.workers = 1
    if opts.reference and (not opts.suite or opts.suite in ("layers", "basis", "channels") or
                           not all(c.system.startswith(("extra:", "nep:"))
                                   for c in SUITES[opts.suite])):
        parser.error("--reference requires one NEP suite without special array limits")
    if opts.jobs < 1:
        parser.error("--jobs must be positive")
    rows = None
    if opts.compare:
        path, revision = opts.compare
        with open(path) as f:
            rows = [r for r in csv.DictReader(f) if r["revision"].startswith(revision)]
        if len({r["revision"] for r in rows}) != 1:
            parser.error("specify one revision present in the summary")
    jobs = list(settings(opts))
    if not jobs:
        parser.error("no matrix entries have the requested worker count")
    with tempfile.TemporaryDirectory() as work:
        expanded = None
        tasks = []
        for group, workers in jobs:
            reference = opts.reference or "target/reference/nep_reference"
            if group == "layers":
                reference = build_reference(Path(work), layers=True)
            if group in ("channels", "basis"):
                if expanded is None:
                    expanded = build_reference(Path(work))
                reference = expanded
            tasks.extend((group, workers, i, case, reference)
                         for i, case in enumerate(SUITES[group], 1))

        # Each child uses a private scratch directory. Keep stdout in
        # study order even when later cases finish first.
        diagnostics_lock = threading.Lock()

        def run(job):
            args = (job, rows, opts.matrix, opts.checker, opts.count_failed, opts.initial,
                    opts.devices)
            if opts.jobs == 1:
                return check(*args)
            # A single formatted line can take multiple writes. Spool each
            # process separately, including potentially long failure lists.
            with tempfile.TemporaryFile(mode="w+", errors="replace") as log:
                try:
                    return check(*args, diagnostics=log)
                finally:
                    log.seek(0)
                    with diagnostics_lock:
                        shutil.copyfileobj(log, sys.stderr)
                        sys.stderr.flush()

        total = 0
        with ThreadPoolExecutor(opts.jobs) as pool:
            for output, failures in pool.map(run, tasks):
                print(output, flush=True)
                total += failures
        if total:
            raise SystemExit(f"{total} failed frames")


if __name__ == "__main__":
    main()
