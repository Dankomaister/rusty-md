"""Require fresh CUPTI evidence for every production kernel on public inputs.

Build the CLI, benchmark and examples with the same tools/cuda-oxide.sh
release configuration. The output directory must be new. All drivers, PTX
images and launches in this check are required.
"""
import argparse
from collections import Counter
import csv
from fnmatch import fnmatchcase
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

import cuda_selection as gpu
from check_cuda_binary import launches

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


def operation_map(text, entries):
    """Every documented kernel pattern must match and every entry needs a row."""
    table = text.partition("## Operation inventory\n")[2].split("\n## ", 1)[0]
    operations = {name: [] for name in entries}
    for line in table.splitlines():
        if not line.startswith("| ") or line.startswith("| Operation |"):
            continue
        operation, _, _, kernels, tests, timings = map(str.strip, line.strip("|").split("|"))
        patterns = re.findall(r"`([\w*]+)`", kernels.split(" · ")[0])
        if not (patterns and tests and timings):
            raise ValueError(f"incomplete operation inventory for {operation}")
        for pattern in patterns:
            matched = [name for name in entries if fnmatchcase(name, pattern)]
            if not matched:
                raise ValueError(f"{operation} lists an unknown CUDA entry {pattern}")
            for name in matched:
                operations[name].append(operation)
    if missing := sorted(name for name, uses in operations.items() if not uses):
        raise ValueError(f"unlisted kernels in docs/COVERAGE.md: {missing}")
    return operations


def partition(label, counts, devices):
    """Account for each force evaluation in a single-potential trace."""
    root = min(devices)
    if {d for _, d in counts} != set(devices):
        raise ValueError(f"{label} incomplete or unexpected device set")
    # One row launch per rank, even on a list hit or an overflow retry.
    # Isolated selections filter completed rows and run on the primary.
    passes = counts["neighbors", root]
    families = {name for name, _ in counts if name in ("lennard_jones", "morse", "nep_geometry")}
    if not passes or len(families) != 1:
        raise ValueError(f"{label} expected force evaluations for one potential, got {families}")
    family, = families
    result = []
    for device in devices:
        primary = device == root
        steps = counts["drift", root] if primary else 0
        isolated = counts["isolate_rows", root] if primary else 0
        forces = passes + isolated
        joins = (len(devices) - 1) * passes if primary else 0
        finishes = forces if primary else 0
        stages = {"neighbors": passes, family: forces, "join": joins, "finish*": finishes,
                  "drift": steps, "kick": steps, "isolate_rows": isolated, "isolate_edges": isolated}
        if len(devices) > 1:
            stages["check_input"] = passes if primary else 0
        if family == "nep_geometry":
            stages.update({"nep_bonds*|nep_mono*": forces, "nep_moments": forces,
                           "nep_neural": forces, "nep_derivatives": forces,
                           "nep_backward*": forces, "nep_assemble": finishes})
            if any(k.startswith(("nep_invariants", "nep_adjoint")) for k, _ in counts):
                stages.update({"nep_invariants": forces, "nep_adjoint*": forces})
        for stage, expected in stages.items():
            observed = sum(n for (name, d), n in counts.items() if d == device
                           and any(fnmatchcase(name, k) for k in stage.split("|")))
            if observed != expected:
                raise ValueError(f"{label} GPU {device} expected {expected} {stage}, got {observed}")
        result.append((label, device, family, passes, isolated, forces, joins, finishes))
    return result


def check_peer_calls(trace, joins, peers):
    """Each peer contribution has a fork wait and a join wait."""
    with trace.open(newline="") as stream:
        api = Counter(row["name"] for row in csv.DictReader(stream) if row["kind"] == "api")
    for call, minimum in (("cuStreamWaitEvent", 2 * joins), ("cuCtxEnablePeerAccess", 2 * peers)):
        count = sum(n for name, n in api.items() if name.startswith(call))
        if count < minimum or (peers == 0 and count):
            raise ValueError(f"{trace} {call} count {count} for {peers} peers, {joins} joins")


def inventory(ptx, traces, devices, output):
    """Relate a verified module and its CUPTI records to the operation table."""
    entries = set(re.findall(r"^\.visible\s+\.entry\s+(\w+)\(", ptx.read_text(), re.M))
    operations = operation_map((ROOT / "docs/COVERAGE.md").read_text(), entries)
    activity = {trace.stem: launches(trace) for trace in traces}
    with output.with_name("partition.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["trace", "device", "force", "neighbors", "isolated",
                         "force_passes", "joins", "finishes"])
        for path in traces:
            counts = activity[path.stem]
            writer.writerows(partition(path.stem, counts, devices))
            check_peer_calls(path, counts["join", min(devices)], len(devices) - 1)
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["kernel", "device", "launches", "operations", "traces"])
        for name, uses in sorted(operations.items()):
            for device in devices:
                hits = {label: counts[name, device] for label, counts in activity.items()
                        if counts[name, device]}
                writer.writerow([name, device, sum(hits.values()), " | ".join(uses),
                                 " ".join(sorted(hits))])


def check_stream_reuse(activity, output, devices, repeats):
    """Successive setups must share the per-device owner of pooled streams."""
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        gpu.require(row, devices)
    if len(rows) != repeats or len({(r["final_kinetic"], r["entries"], r["rebuilds"])
                                    for r in rows}) != 1:
        raise ValueError(f"{output} has missing or inconsistent trajectories")
    with activity.open(newline="") as stream:
        api = Counter(r["name"] for r in csv.DictReader(stream) if r["kind"] == "api")
    expected = len(gpu.ordinals(devices))
    for name in ("cuDevicePrimaryCtxRetain", "cuStreamCreate"):
        calls = sum(n for k, n in api.items() if k.startswith(name))
        if calls != expected:
            raise ValueError(f"{activity} has {calls} calls to {name}, expected {expected}")


def check_draws(activity, shape, count):
    """Unchanged geometry should need one setup and one record per point."""
    with activity.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["start_ns"]))
    kernel = "draw_region_simple" if shape == "combined" else "draw_region"
    events = []
    for r in rows:
        if r["kind"] == "kernel" and r["name"] in ("region_setup", "draw_region",
                                                   "draw_region_simple"):
            events.append(r["name"])
        elif events and r["kind"] == "copy":
            events.append((r["name"], int(r["bytes"])))
    # Statistics requested by the client after the last point have
    # a separate readback. Exclude that suffix from the trace window.
    expected = ["region_setup"] + [kernel, ("DtoH", 32)] * count
    if events[:len(expected)] != expected or any(
            isinstance(e, str) for e in events[len(expected):]):
        raise ValueError(f"{activity} expected one setup and {count} point records, got {events}")


def check_trials(activity, output, devices):
    """Fixed-capacity rejections reuse installed programs and candidate storage."""
    with output.open(newline="") as stream:
        result, = csv.DictReader(stream)
    gpu.require(result, devices)
    if result["policy"] != "predicate" or result["atoms"] != "511":
        raise ValueError(f"{output} has unexpected trial arguments")
    with activity.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["start_ns"]))
    starts = [i for i, r in enumerate(rows)
              if r["kind"] == "kernel" and r["name"] == "plan_change"]
    if len(starts) != 35 or (result["warmup"], result["samples"]) != ("10", "25"):
        raise ValueError(f"{activity} expected 35 complete trials")
    # Drop setup, warmup and the final statistics request. From one
    # plan to the next, permit the next atom input, the current plan
    # and force status, and a single decision and error status record.
    for a, b in zip(starts[10:-1], starts[11:], strict=True):
        window = rows[a:b]
        copies = [(r["name"], int(r["bytes"])) for r in window
                  if r["kind"] == "copy" and r["name"] in ("DtoH", "HtoD")]
        if copies != [("DtoH", 16), ("DtoH", 16), ("DtoH", 48), ("HtoD", 72)]:
            raise ValueError(f"{activity} unexpected trial copies {copies}")
        if any(r["kind"] == "memory" for r in window):
            raise ValueError(f"{activity} allocated or freed memory between repeated trials")
        kernels = Counter(r["name"] for r in window if r["kind"] == "kernel")
        if any(kernels[k] != 1 for k in ("predicate", "summary", "scalar", "copy_rows")):
            raise ValueError(f"{activity} missing or repeated trial stages {kernels}")


def projection(directory, basis, mono):
    """Numerical controls for the wide basis and fourth optional invariant."""
    directory.mkdir()
    shutil.copyfile(FIXTURES / "synthetic/nep/C/model.xyz", directory / "model.xyz")
    # Eight radial and two angular channels, four degrees, three extra bands.
    inputs = 8 + 2 * (4 + 3)
    types, elements = (1, "C") if mono else (2, "C Si")
    count = types * 3 * (inputs + 2) + 1 + types**2 * 10 * basis
    with (directory / "nep.txt").open("x") as stream:
        print(f"nep4 {types} {elements}\ncutoff 4.65 3.75 0 0\nn_max 7 1", file=stream)
        print("basis_size", basis - 1, basis - 1, file=stream)
        print("l_max 4 2 0 1 1\nANN 3 0", file=stream)
        for k in range(count):
            print(f"{(k * 157 + 3) % 211 - 105}e-3", file=stream)
        stream.write("1\n" * inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--release", type=Path, default=Path(
        os.environ.get("CARGO_TARGET_DIR", ROOT / "target/cuda")) / "release")
    parser.add_argument("--cubin", type=Path, help="require the assembled CUDA image and disable PTX JIT")
    parser.add_argument("--arch", default=os.environ.get("CUDA_OXIDE_DEVICE_ARCH", "sm_80"))
    args = parser.parse_args()
    ids = gpu.ordinals(args.devices)
    d = args.out.resolve()
    d.mkdir(parents=True)
    exe = args.release.resolve()
    cli, bench = exe / "rusty-md", exe / "rmd-bench"
    api = [exe / "examples/feedback", exe / "examples/nep"]
    trace = ROOT / "tools/cuda-trace.sh"
    env = {k: v for k, v in os.environ.items() if not k.startswith("RMD_")}
    env["RMD_INPUTS"] = str(FIXTURES / "synthetic")
    regions = d / "region_bench"
    trials = d / "trial_bench"
    for driver in (regions, trials):
        subprocess.run([ROOT / "tools/cuda-driver.sh", f"tools/{driver.name}.rs", driver, exe],
                       cwd=ROOT, env=env, check=True)
    audit = [sys.executable, "-B", ROOT / "tools/check_cuda_binary.py", cli, bench, *api, regions, trials,
             "--arch", args.arch, "--devices", args.devices,
             "--single" if len(ids) == 1 else "--all"]
    if args.cubin:
        audit.extend(["--cubin", args.cubin.resolve()])
        env["CUDA_DISABLE_PTX_JIT"] = "1"
    selection = ["--backend", "cuda", "--devices", args.devices]
    traces = []

    def collect(label, *cmd, steady=0):
        output = d / f"{label}.out"
        activity = d / f"{label}.csv"
        command = [trace, activity, *cmd]
        print(shlex.join(map(str, command)), flush=True)
        with output.open("x") as out:
            subprocess.run(command, cwd=ROOT, env=env, stdout=out, check=True)
        summary = [sys.executable, "-B", ROOT / "tools/cuda_trace.py", activity, "--balanced"]
        if steady:
            summary.extend(["--warmup", "1", "--steps", str(steady), "--resident"])
        with (d / f"{label}.trace").open("x") as out:
            subprocess.run(summary, cwd=ROOT, env=env, stdout=out, check=True)
        audit.extend(["--trace", activity])
        traces.append(activity)
        return output

    for binary in api:
        collect(binary.name, binary, *selection)
    output = collect("trials", trials, f"cuda:{args.devices}", "1", "511", "25", "predicate")
    check_trials(d / "trials.csv", output, args.devices)
    # Exercise both the low-degree and general exact predicates. Require
    # every result to agree with the corresponding portable trajectory.
    for shape in ("combined", "ellipsoid"):
        for action in ("feedback", "draw", "insert"):
            label = f"{shape}-{action}"
            params = ["1", shape, "127", action, "25"]
            reference = subprocess.check_output(
                [regions, "portable", *params], cwd=ROOT, env=env, text=True)
            expected, = csv.DictReader(reference.splitlines())
            path = collect(label, regions, f"cuda:{args.devices}", *params)
            with path.open(newline="") as stream:
                row, = csv.DictReader(stream)
            gpu.require(row, args.devices)
            for key in ("operation", "shape", "atoms", "samples", "warmup",
                        "attempts_including_warmup", "target_k"):
                if row[key] != expected[key]:
                    raise ValueError(f"{label} differs in {key}: {row} vs {expected}")
            if not math.isclose(float(row["checksum"]), float(expected["checksum"]),
                                rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"{label} differs in checksum: {row} vs {expected}")
            if action == "draw":
                check_draws(d / f"{label}.csv", shape, int(row["samples"]) + int(row["warmup"]))
    # A balanced cuMemAlloc trace alone cannot detect lost stream handles.
    # This process builds and drops one independent trajectory at a time.
    repeats = 32
    result = collect("streams", bench, "lj:orthorhombic/Ar_108", f"cuda:{args.devices}",
                     "1", "4", str(repeats), "1", "nve", "0.6", "full:1")
    check_stream_reuse(d / "streams.csv", result, args.devices, repeats)
    # Force-only rows and rebuilding on every step select both screening
    # paths even on large devices. Keep the local row count per rank fixed.
    for law, geometry in [("lj", "orthorhombic"), ("morse", "triclinic")]:
        result = collect(law, bench, f"{law}:{geometry}/Ar_500", f"cuda:{args.devices}", "1",
                         "4", "1", "1", "nve", "0", "0", f"2x2x{len(ids)}")
        with result.open(newline="") as stream:
            row, = csv.DictReader(stream)
            gpu.require(row, args.devices)
    projections = [(basis, mono) for mono in (False, True) for basis in (9, 13, 17, 32)]
    for basis, mono in [(0, False), *projections]:
        name = (f"basis-{basis}" + ("-single" if mono else "")) if basis else "angular"
        fit = d / name if basis else FIXTURES / "angular"
        if basis:
            projection(fit, basis, mono)
        script = d / f"{name}.rmd"
        script.write_text(
            f'system xyz "{fit}/model.xyz" temperature 35 K seed 4815\n'
            f'potential nep4 "{fit}/nep.txt"\ntimestep 0.1 fs\nensemble nve\n'
            'run 2 steps\noutput thermo\n')
        collect(name, cli, *selection, script)
    script = d / "stress.rmd"
    source = (ROOT / "tools/observation_stress.rmd").read_text()
    source = source.replace("../examples/argon-fcc.xyz", f'"{ROOT}/examples/argon-fcc.xyz"')
    # Keep feedback, moving groups, isolated thermodynamics and all four
    # histories. Remove edits and intermediate I/O so the interval from
    # the second drift through completion must stay resident.
    resident = d / "resident.rmd"
    resident.write_text(source.split("modify insert Ne", 1)[0] +
                        "run 257 steps\noutput print step atoms t.samples isolated.samples "
                        "shear.samples g.samples d.samples dif.samples valid.samples\n")
    output = collect("resident", cli, *selection, resident, steady=256)
    if output.read_text().split() != "257 108 257 51 36 85 28 28 128".split():
        raise ValueError(f"{output} has unexpected resident sample counts")
    script.write_text(source.replace("25000 steps", "125 steps")
                      + "\noutput xyz select element Ar to selected.xyz\n")
    output = collect("stress", cli, *selection, script)
    if output.read_text().splitlines()[-1].split() != "250 109 113 250 50 35 83 27 27 125".split():
        raise ValueError(f"{output} has unexpected final counts")
    if (d / "selected.xyz").read_text().splitlines()[0] != "108":
        raise ValueError("the final selection did not contain every original atom")
    subprocess.run([*audit, "--extract", d / "embedded.ptx"], cwd=ROOT, env=env, check=True)
    inventory(d / "embedded.ptx", traces, ids, d / "inventory.tsv")


if __name__ == "__main__":
    main()
