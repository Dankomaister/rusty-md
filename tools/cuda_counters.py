"""Record single-GPU CUPTI ranges or PC samples around rmd-bench's measured steps.

Run from the repository root with a release built by tools/cuda-oxide.sh.
Pass a fresh output directory and the complete rmd-bench arguments.
The profile builds use the release simulation library. Discard profiler timings.
"""
import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys


HOOK = """fn counter_gate(label: &str) -> Result<()> {
    unsafe extern "C" {
        fn measure_cuda_stamp(phase: usize);
        fn measure_cuda_begin(nodes: usize);
        fn measure_cuda_end();
    }
    let phase = match label {
        "warm" => 0,
        "ready" => 1,
        "done" => 2,
        _ => return Err("unrecognized boundary".into()),
    };
    let nodes = std::env::var("RMD_NODE_COUNT").map_or(Ok(0usize), |s| s.parse())?;
    // SAFETY: Exactly one repetition. The current context and benchmark
    // thread live through all three calls. No Rust pointers escape.
    unsafe {
        let activity = std::env::var("RMD_COUNTER_GATE").as_deref() == Ok("activity");
        if nodes > 0 || activity {
            measure_cuda_stamp(phase);
        }
        if activity {
            return Ok(());
        }
        if phase == 2 {
            measure_cuda_end();
        } else if phase == usize::from(nodes == 0) {
            // CUPTI kernel replay needs to start before graph capture.
            measure_cuda_begin(nodes);
        }
    }
    Ok(())
}
"""


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_images(out, release, client):
    """Audit the benchmark and counter client against the same release."""
    audit = [sys.executable, "tools/check_cuda_binary.py", "--extract", out / "device.ptx"]
    cubin = release / "rusty_md.cubin"
    images = {}
    if cubin.is_file():
        audit += ["--cubin", cubin]
        images["cubin_sha256"] = digest(cubin)
    subprocess.run([*audit, client, release / "rmd-bench"], check=True)
    return images


def build(out, release, kit):
    src = Path(__file__).with_suffix(".cpp")
    bench = Path("tools/bench.rs").read_text()
    pos = bench.index("fn counter_gate(label: &str)")
    require(bench[pos:].count("fn ") == 1 and
            bench.index('counter_gate("ready")') < bench.index("sim.run_samples(") <
            bench.index('counter_gate("done")') < pos, "check the benchmark measurement boundaries")
    # Keep both the production source and the archived binary untouched.
    warm = "        sim.advance(warmup)?;"
    require(bench[:pos].count(warm) == 1, "check the benchmark warmup boundary")
    hooked = bench[:pos].replace(warm, '        if gated { counter_gate("warm")? }\n' + warm)
    (out / "client.rs").write_text(hooked + HOOK)
    obj = out / "profile.o"
    exe = out / "client"
    lib = kit / "lib64"
    samples = kit / "extras/CUPTI/samples"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                    "-O2", "-fPIC", "-isystem", kit / "include", "-isystem", samples / "common",
                    "-isystem", samples / "range_profiling", "-c", src, "-o", obj], check=True)
    subprocess.run(["rustc", "+1.99.1", "--edition", "2024", "-O", "--cfg", 'feature="cuda"',
                    "-Dwarnings", "-L", f"dependency={release}/deps", "--extern",
                    f"rusty_md={release}/librusty_md.rlib", "-L", f"native={lib}",
                    "-C", f"link-arg={obj}", "-C", "link-arg=-lstdc++", "-C", "link-arg=-lcuda",
                    "-C", "link-arg=-lcupti", "-C", f"link-arg=-Wl,-rpath,{lib}",
                    out / "client.rs", "-o", exe], check=True)
    return exe


def trajectory(text, args):
    rows = [line for line in text.splitlines() if line.startswith(("case,tile,", args[0] + ","))]
    result, = csv.DictReader(rows)
    require(result["backend"] == f"Cuda([{int(args[1][5:])}])" and
            result["active"] == result["workers"] == result["rep"] == "1" and
            int(result["steps"]) == int(args[3]) and math.isfinite(float(result["final_kinetic"])),
            "benchmark did not complete the requested CUDA workload")
    skip = {"us_step", "us_day", "us_day_1fs", "setup_us", "first_run_us"}
    return {k: v for k, v in result.items() if k not in skip}


def pc_results(prefix, stderr, ptx):
    report, = [line for line in stderr.splitlines() if line.startswith("samples,")]
    total, locations, extra, dropped, other = map(int, report.split(",")[1:])
    # CUPTI includes non-user samples in totalSamples without PC records.
    require(total > other >= 0 and not (extra or dropped), "incomplete PC samples")
    user_samples = total - other
    entries = set(re.findall(r"^\.visible\s+\.entry\s+(\w+)\(", ptx.read_text(), re.M))
    counts = collections.Counter()
    subset = collections.Counter()
    with prefix.with_suffix(".csv").open() as f:
        for record in csv.DictReader(f):
            kernel = record["kernel"]
            reason = record["reason"]
            number = int(record["count"])
            require(kernel in entries and number > 0, "unexpected sampled program or count")
            key = (int(record["crc"]), kernel, int(record["offset"]), reason.removesuffix("_not_issued"))
            table = subset if reason.endswith("_not_issued") else counts
            table[key] += number
    require(len({key[0] for key in counts}) == 1, "samples from multiple modules")
    require(sum(counts.values()) == user_samples and len({key[:3] for key in counts}) == locations,
            "PC file does not reconcile with the hardware summary")
    require(all(n <= counts[k] for k, n in subset.items()), "invalid scheduler subset")
    by_kernel = collections.Counter()
    for (_, kernel, _, _), n in counts.items():
        by_kernel[kernel] += n
    return dict(samples=user_samples, non_user=other, all_samples=total, locations=locations,
                not_issued=sum(subset.values()), kernels=by_kernel)


def node_plan(path, stderr, device, timed=None):
    from cuda_trace import load
    marks = [line.split(",")[1:] for line in stderr.splitlines() if line.startswith("phase,")]
    require([int(i) for i, _ in marks] == [0, 1, 2], "missing activity boundaries")
    events = load(path)
    # The activity process issues this driver query exactly at each
    # boundary. Use the submitting API correlation, independent of GPU
    # timestamp interpolation at the end of a synchronization.
    start, middle, end = [q["corr"] for q in events if q["kind"] == "api" and q["name"] == "cuCtxGetApiVersion"]
    require(start < middle < end, "invalid activity boundaries")
    launches = {q["corr"] for q in events if q["kind"] == "api" and q["name"].startswith(("cuGraphLaunch", "cuLaunchKernel"))}
    rows = []
    replay_streams = set()
    for event in events:
        if event["kind"] != "kernel" or not start < event["corr"] < end:
            continue
        require(event["corr"] in launches, "missing launch")
        require(event["device"] == device and event["blocks"] > 0 and event["threads"] > 0,
                "unexpected kernel launch")
        if timed is None:
            require(event["end_ns"] > event["start_ns"], "missing duration")
        elif event["name"] == "WaitNs":
            # CUPTI may insert one synchronization kernel per range on
            # a private stream while collecting node counters.
            require(event["blocks"] == event["threads"] == 1 and not event["node"],
                    "unexpected replay kernel")
            replay_streams.add(event["stream"])
            continue
        else:
            # Kernel replay can omit timestamps. Identity, phase and
            # dimensions still come from this counter pass's own trace.
            require(event["end_ns"] > event["start_ns"] or
                    event["start_ns"] == event["end_ns"] == 0, "invalid replay timestamps")
        rows.append(dict(index=len(rows), phase="warmup" if event["corr"] < middle else "steps",
                         kernel=event["name"], stream=event["stream"], blocks=event["blocks"],
                         threads=event["threads"], registers=event["regs"], active_us=event["us"]))
    require(len({q["stream"] for q in rows}) == 1 and rows[0]["stream"] not in replay_streams
            and rows[-1]["phase"] == "steps" and
            [q["phase"] for q in rows] == sorted((q["phase"] for q in rows), reverse=True),
            "expected one active stream including measured launches")
    if timed is not None:
        require(len(rows) == len(timed), "replay launch count changed")
        for event, baseline in zip(rows, timed, strict=True):
            for key in ("phase", "kernel", "blocks", "threads", "registers"):
                require(event[key] == baseline[key], f"replay {key} changed at {event['index']}")
            event["activity_us"] = baseline["active_us"]
            del event["active_us"]
    return rows


BLOCKS, WARPS = "sm__ctas_launched.sum", "sm__warps_launched.sum"


def decode_nodes(lines, plan, names):
    # This CUPTI version uses ordinal range names. Check every grid against
    # a separate trace of the same benchmark with no counters enabled.
    records = []
    size = len(names) + 1
    require(len(lines) == len(plan) * size, "activity and counter range counts disagree")
    for i, event in enumerate(plan):
        header, *fields = lines[i * size:(i + 1) * size]
        require(header == f"node,{i},{i}", "unexpected range label or ordinal")
        pairs = [line.split(",")[1:] for line in fields]
        require([k for k, _ in pairs] == names, "incomplete counter pass")
        values = {k: float(v) for k, v in pairs}
        require(all(map(math.isfinite, values.values())), "non-finite kernel counter")
        require(values[BLOCKS] == event["blocks"] and
                values[WARPS] == event["blocks"] * ((event["threads"] + 31) // 32),
                f"grid mismatch at kernel {i} ({event['kernel']})")
        records.append(dict(event, **values))
    return records


def range_results(prefix, stderr, device, group, plan=None):
    meta, = [line for line in stderr.splitlines() if line.startswith("profiler,")]
    _, ordinal, chip, passes = meta.split(",")
    require(int(ordinal) == device and passes == "1", "unexpected device or multiple passes")
    lines = [line for line in stderr.splitlines() if line.startswith(("measured,", "node,"))]
    for suffix in (".config", ".available", ".data"):
        require(prefix.with_suffix(suffix).stat().st_size, f"missing {suffix} image")
    if plan is not None:
        records = decode_nodes(lines, plan, group.split(","))
        filename = prefix.with_suffix(".csv")
        with filename.open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
        return dict(chip=chip, metrics=group.split(","), launches=len(records), table=filename.name)
    items = [line.split(",")[1:] for line in lines]
    require([key for key, _ in items] == group.split(","), "missing or unexpected metrics")
    results = {key: float(value) for key, value in items}
    require(all(map(math.isfinite, results.values())), "non-finite counter")
    return dict(chip=chip, metrics=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pc", action="store_true", help="collect instruction samples")
    parser.add_argument("--metrics", action="append", default=[], help="one comma-separated group per pass")
    parser.add_argument("--nodes", action="append", default=[],
                        help="per-launch metric group including warmup, for short runs")
    parser.add_argument("--release", type=Path, default=Path("target/cuda/release"))
    parser.add_argument("output", type=Path)
    parser.add_argument("bench", nargs=argparse.REMAINDER, help="SYSTEM cuda:N 1 STEPS 1 [WARMUP ...]")
    opt = parser.parse_args()
    args = opt.bench
    require(len(args) >= 5 and re.fullmatch(r"cuda:\d+", args[1]) and args[2] == args[4] == "1",
            "expected one device, worker and repetition: SYSTEM cuda:N 1 STEPS 1 [WARMUP ...]")
    device = int(args[1][5:])
    require(opt.pc or opt.metrics or opt.nodes, "request --pc, --metrics or --nodes")
    for group in opt.metrics + opt.nodes:
        names = group.split(",")
        require(all(re.fullmatch(r"[a-z0-9]+__[a-z0-9_.]+", n) for n in names)
                and len(set(names)) == len(names), f"invalid metric group {group}")
    env = dict(os.environ, RMD_COSTS="1")
    for name in ("RMD_COUNTER_GATE", "RMD_NODE_COUNT", "RMD_INITIAL_XYZ", "RMD_REBUILD_STEPS", "RMD_TRACE"):
        env.pop(name, None)
    kit = Path(env.get("CUDA_TOOLKIT_PATH") or env.get("CUDA_HOME") or "/usr/local/cuda")
    release = opt.release.resolve()
    program = release / "rmd-bench"
    require(program.is_file() and (release / "librusty_md.rlib").is_file(), "build the CUDA release first")
    require((kit / "extras/CUPTI/samples/range_profiling/range_profiling.h").is_file(),
            "set CUDA_TOOLKIT_PATH to the CUDA toolkit with CUPTI samples")
    out = opt.output.resolve()
    out.mkdir(parents=True)
    exe = build(out, release, kit)
    images = check_images(out, release, exe)
    inputs = {k: env[k] for k in ("RMD_INPUTS", "RMD_DT_FS", "RMD_CUDA_PRECISION",
                                  "CUDA_VISIBLE_DEVICES", "CUDA_DISABLE_PTX_JIT",
                                  "CUDA_FORCE_PTX_JIT", "CUDA_CACHE_DISABLE") if k in env}
    results = dict(arguments=args, environment=inputs, benchmark_sha256=digest(program),
                   ptx_sha256=digest(out / "device.ptx"), passes=[], **images)
    modes = [(f"range-{i}", m) for i, m in enumerate(opt.metrics)]
    if opt.pc:
        modes.append(("pc", "pc"))
    plan = None
    if opt.nodes:
        modes.append(("activity", "activity"))
        for i, group in enumerate(opt.nodes):
            names = list(dict.fromkeys([BLOCKS, WARPS, *group.split(",")]))
            modes.append((f"nodes-{i}", ",".join(names)))
    for name, mode in [("reference", None), *modes]:
        prefix = out / name
        variables = dict(env, RMD_COUNTER_GATE=mode, RMD_COUNTER_RAW=str(prefix)) if mode else env
        command = [exe if mode else program, *args]
        if mode == "activity":
            command = ["tools/cuda-trace.sh", out / "activity.csv", *command]
        if plan is not None:
            variables["RMD_NODE_COUNT"] = str(len(plan))
            command = ["tools/cuda-trace.sh", prefix.with_suffix(".activity.csv"), *command]
        run = subprocess.run(command, env=variables, capture_output=True, text=True)
        prefix.with_suffix(".out").write_text(run.stdout)
        prefix.with_suffix(".log").write_text(run.stderr)
        require(not run.returncode, f"{name} exited with {run.returncode}\n{run.stderr}\n{run.stdout}")
        row = trajectory(run.stdout, args)
        if not mode:
            results["trajectory"] = row
            continue
        require(row == results["trajectory"], f"{name} changed the trajectory result")
        if mode == "activity":
            plan = node_plan(out / "activity.csv", run.stderr, device)
            continue
        seen = [line for line in run.stderr.splitlines() if line.startswith("device,")]
        require(seen == [f"device,{device}"], f"{name} context mismatch")
        observed = (node_plan(prefix.with_suffix(".activity.csv"), run.stderr, device, plan)
                    if plan is not None else None)
        rec = (pc_results(prefix, run.stderr, out / "device.ptx") if mode == "pc"
               else range_results(prefix, run.stderr, device, mode, observed))
        print(name, json.dumps(rec))
        results["passes"].append(dict(name=name, **rec))
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"CUDA counters: {error}")
