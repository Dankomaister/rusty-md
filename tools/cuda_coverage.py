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
from cuda_resize import DRIFTS, JOINED, KICKS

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
    geometry = ("nep_geometry", "nep_geometry_factored")
    families = {name.removesuffix("_sample_kick").removesuffix("_kick") for name, _ in counts}
    families.intersection_update(("lennard_jones", "morse", *geometry))
    if not passes or len(families) != 1:
        raise ValueError(f"{label} expected force evaluations for one potential, got {families}")
    family, = families
    result = []
    for device in devices:
        primary = device == root
        steps = sum(counts[k, root] for k in DRIFTS) if primary else 0
        isolated = counts["isolate_rows", root] if primary else 0
        forces = passes + isolated
        joins = (len(devices) - 1) * passes if primary else 0
        finishes = forces if primary else 0
        stages = {"neighbors": passes, family: forces, "join": joins, "finish*": finishes,
                  "|".join(DRIFTS): steps, "|".join(KICKS): steps,
                  "isolate_rows": isolated, "isolate_edges": isolated}
        if label == "rdf-index":
            for name in ("rdf_index", "histogram", "replay_shells", "average", "commit_rdf"):
                stages[name] = steps
        if len(devices) > 1:
            stages["check_input"] = passes if primary else 0
        if family in geometry:
            stages["kick|nep_kick"] = steps
            # Each mixed trace requests a specific width and layout.
            # Require all stages on every rank, including isolated samples.
            both = label in ("batch-factored-64", "batch-factored-128")
            batched = both or label in ("batch-64", "batch-128")
            factored = both or label in ("factored-64", "factored-128")
            if factored != (family == "nep_geometry_factored"):
                raise ValueError(f"{label} unexpected radial geometry kernel on GPU {device}")
            # A resource-dependent small grid can keep all adjoints in
            # the block. The dedicated local fixtures must take this path.
            width = label.split("-")[-1]
            single = label in ("mixed-64", "mixed-128")
            local = label in ("local-64", "local-128") or (
                single and counts[f"nep_network_local_{width}", root] > 0)
            mixed = factored or batched or single or local
            full = 0 if mixed else forces
            narrow = forces if mixed else 0
            stages.update({"nep_bonds*|nep_mono*": full, "nep_moments": full,
                           "nep_radial_map": 2 * full if label == "radial-map" else 0,
                           "nep_neural": full, "nep_derivatives": full,
                           "nep_network_*|nep_batch_*": narrow, "nep_refine": narrow,
                           "nep_backward*": 0 if local else forces,
                           "nep_assemble|nep_assemble_groups|nep_kick": finishes})
            if mixed:
                # The batch fixtures repeat 216 sites five or three
                # times per rank. The primary assembles the entire cell.
                grouped = batched and (label.endswith("-64") or len(devices) > 1)
                stages["nep_assemble" if grouped else "nep_assemble_groups"] = 0
            if label == "radial-map":
                stages["nep_mono_8"] = full
            for operation in ("project", "backward"):
                separate = operation != "backward" or not local
                stages[f"nep_{operation}_mixed"] = narrow if separate and not factored else 0
                stages[f"nep_{operation}_factored"] = narrow if factored else 0
            if mixed:
                network = "batch_factored" if both else "batch" if batched else "network"
                if local:
                    network = "network_local"
                stages[f"nep_{network}_{width}"] = forces
            if any(k.startswith(("nep_invariants", "nep_adjoint")) for k, _ in counts):
                stages.update({"nep_invariants": full, "nep_adjoint*": full})
        else:
            # Every one-rank integrating force pass owns its kick.
            # Initial evaluations and isolated selections never kick.
            fused = steps if len(devices) == 1 else 0
            if fused > passes:
                raise ValueError(f"{label} excess fused kicks on GPU {device}")
            plain = family + "_kick"
            sample = family + "_sample_kick"
            stages[family] = forces - fused
            stages[plain + "|" + sample] = fused
            stages["kick"] = steps - fused
            if label == "streams" or label.startswith("solo-sample-"):
                stages[sample] = fused
            elif label in ("lj", "morse") or label.startswith("solo-"):
                stages[plain] = fused
            if label.startswith("solo-slab-"):
                law = "lj" if family == "lennard_jones" else "morse"
                if label != "solo-slab-" + law or not steps or passes != steps + 1 or isolated:
                    raise ValueError(f"{label} missing indexed {law} steps")
                stages.update({"slab_index": passes, "slab_rows": 1})
                # The initial force uses a separate screen only when
                # the grid fills a wave on the selected GPU.
                if counts["screen_" + law, device] > 1:
                    raise ValueError(f"{label} excess standalone screens")
                for kind in ("lj", "morse"):
                    stages["slab_" + kind] = steps if kind == law else 0
                    if kind != law:
                        stages["screen_" + kind] = 0
        if label.startswith("solo-small-"):
            ensemble = label.split("-")[-1]
            for name in JOINED:
                if bool(counts[name, device]) != (name == f"finish_drift_{ensemble}"):
                    raise ValueError(f"{label} unexpected combined step counts for {name}")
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
            ranks = [min(devices)] if path.stem.startswith("solo-") else devices
            writer.writerows(partition(path.stem, counts, ranks))
            check_peer_calls(path, counts["join", min(ranks)], len(ranks) - 1)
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


def projection(directory, basis, mono, hidden=3, radial=8):
    """Numerical controls for the wide basis and fourth optional invariant."""
    directory.mkdir()
    shutil.copyfile(FIXTURES / "synthetic/nep/C/model.xyz", directory / "model.xyz")
    # Two angular channels, four degrees and three extra bands.
    inputs = radial + 2 * (4 + 3)
    types, elements = (1, "C") if mono else (2, "C Si")
    count = types * hidden * (inputs + 2) + 1 + types**2 * (radial + 2) * basis
    with (directory / "nep.txt").open("x") as stream:
        print(f"nep4 {types} {elements}\ncutoff 4.65 3.75 0 0\nn_max {radial - 1} 1", file=stream)
        print("basis_size", basis - 1, basis - 1, file=stream)
        print(f"l_max 4 2 0 1 1\nANN {hidden} 0", file=stream)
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

    def collect(label, *cmd, steady=0, policy="fp64"):
        output = d / f"{label}.out"
        activity = d / f"{label}.csv"
        command = [trace, activity, *cmd]
        print(shlex.join(map(str, command)), flush=True)
        with output.open("x") as out:
            subprocess.run(command, cwd=ROOT, env=dict(env, RMD_CUDA_PRECISION=policy),
                           stdout=out, check=True)
        summary = [sys.executable, "-B", ROOT / "tools/cuda_trace.py", activity, "--balanced"]
        if steady:
            summary.extend(["--warmup", "1", "--steps", str(steady), "--resident"])
        with (d / f"{label}.trace").open("x") as out:
            subprocess.run(summary, cwd=ROOT, env=env, stdout=out, check=True)
        solo = label.startswith("solo-") and len(ids) > 1
        audit.extend(["--single-trace" if solo else "--trace", activity])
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
        # A primary with peers must wait for the other ranks before
        # kicking. Cover the two single-device kernels separately.
        primary = str(min(ids))
        result = collect("solo-" + law, bench, f"{law}:{geometry}/Ar_500", f"cuda:{primary}",
                         "1", "130", "1", "8", "nhc", "0.6", "0", "2x2x1")
        with result.open(newline="") as stream:
            row, = csv.DictReader(stream)
            gpu.require(row, primary)
        # Request full output on every step, even in the peer gate.
        result = collect("solo-sample-" + law, bench, f"{law}:{geometry}/Ar_500",
                         f"cuda:{primary}", "1", "12", "1", "3", "nve", "0.6", "full:1")
        with result.open(newline="") as stream:
            row, = csv.DictReader(stream)
            gpu.require(row, primary)
        # A diagonal zero-skin list folds the directed force screen into
        # the indexed row builder. The exact pass still owns the kick.
        result = collect("solo-slab-" + law, bench, f"{law}:orthorhombic/Ar_500",
                         f"cuda:{primary}", "1", "12", "1", "3", "nve", "0", "0", "1x1x1")
        with result.open(newline="") as stream:
            row, = csv.DictReader(stream)
            gpu.require(row, primary)
        with traces[-1].open(newline="") as stream:
            kernels = [r for r in csv.DictReader(stream) if r["kind"] == "kernel"]
        start = min(int(r["start_ns"]) for r in kernels if r["name"] in DRIFTS)
        if any(int(r["start_ns"]) >= start and r["name"] == "screen_" + law for r in kernels):
            raise ValueError(f"{law} standalone screen after the first drift")
    for ensemble in ("nhc", "nve", "svr"):
        result = collect(f"solo-small-{ensemble}", bench, "lj:orthorhombic/Ar_108",
                         f"cuda:{primary}", "1", "130", "1", "8", ensemble, "0.6", "0", "1x1x1")
        with result.open(newline="") as stream:
            row, = csv.DictReader(stream)
            gpu.require(row, primary)
    projections = [(f"basis-{b}" + ("-single" if mono else ""), b, mono, 8)
                   for mono in (False, True) for b in (9, 13, 17, 32)]
    projections.extend([("angular", 0, False, 8), ("radial-map", 7, True, 12)])
    for name, basis, mono, radial in projections:
        fit = d / name if basis else FIXTURES / "angular"
        if basis:
            projection(fit, basis, mono, radial=radial)
        script = d / f"{name}.rmd"
        script.write_text(
            f'system xyz "{fit}/model.xyz" temperature 35 K seed 4815\n'
            f'potential nep4 "{fit}/nep.txt"\ntimestep 0.1 fs\nensemble nve\n'
            'run 2 steps\noutput thermo\n')
        collect(name, cli, *selection, script)
    for width, hidden in ((64, 29), (128, 97)):
        fit = d / f"mixed-{width}"
        projection(fit, 9, False, hidden)
        # 216 sites per copy. Exercise both layouts with the same fit
        # regardless of how many ranks own the rows.
        n = (5 if width == 64 else 3) * len(ids)
        single = d / f"factored-{width}"
        projection(single, 8, True, hidden)
        for model in (fit, single):
            rows = (model / "model.xyz").read_text().splitlines()
            (model / "small.xyz").write_text("\n".join(["128", *rows[1:130]]) + "\n")
        # Two sites per rank fit even on one SM. Keep the 128-site
        # fixture too, since its layout can depend on the GPU.
        local = 2 * len(ids)
        rows = (fit / "model.xyz").read_text().splitlines()
        (fit / "local.xyz").write_text("\n".join([str(local), *rows[1:local + 2]]) + "\n")
        for layout, copies, model in (("mixed", 1, fit), ("local", 1, fit), ("batch", n, fit),
                                      ("factored", 1, single), ("batch-factored", n, single)):
            name = f"{layout}-{width}"
            script = d / f"{name}.rmd"
            xyz = model / ("small.xyz" if copies == 1 else "model.xyz")
            if layout == "local":
                xyz = model / "local.xyz"
            script.write_text(
                f'system xyz "{xyz}" repeat {copies} 1 1 temperature 35 K seed 4815\n'
                f'potential nep4 "{model}/nep.txt"\ntimestep 0.1 fs\nensemble nve\n'
                'run 2 steps\noutput thermo\n')
            collect(name, cli, *selection, script, policy="mixed")
    script = d / "stress.rmd"
    source = (ROOT / "tools/observation_stress.rmd").read_text()
    source = source.replace("../examples/argon-fcc.xyz", f'"{ROOT}/examples/argon-fcc.xyz"')
    # More than 1,024 sites in a diagonal box. A radius outside the
    # pair list requires the RDF program to build its own index.
    indexed = d / "rdf-index.rmd"
    indexed.write_text(source.split("group original", 1)[0].replace("repeat 3 3 3", "repeat 7 7 7") +
                       "ensemble nve\ncompute rdf bins 24 cutoff 9 A as g every 1 step\n"
                       "run 13 steps\noutput print step atoms g.samples\n")
    output = collect("rdf-index", cli, *selection, indexed, steady=12)
    if output.read_text().split() != "13 1372 13".split():
        raise ValueError(f"{output} has unexpected indexed RDF sample counts")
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
