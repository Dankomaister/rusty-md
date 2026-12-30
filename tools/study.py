"""Interleave complete MD trajectories from local Git revisions or binaries.

Run from the root with Python 3.12+. Revisions use the working tree's bench.rs
so they all support explicit temperatures and the same placement/timing code.
Summarize stdout via tools/summarize.py. Timings are never filtered.
--matrix selects the settings and worker counts in docs/STUDY.md. Generate
the optional inputs before using it.

With ELF LLD, --layouts N pairs runs within link seeds 1 through N. This
changes executable placement and keeps the release build separate. For example

    python3 tools/study.py nep --workers 1 --cpus 0 --backend avx512 \
        --rev d37b91a --rev HEAD --layouts 12 --factor .15 --repeats 4
"""
import argparse
import csv
from dataclasses import replace
import io
from math import isfinite
from pathlib import Path
from random import Random
import shutil
from statistics import geometric_mean, median
import subprocess
import sys
import tarfile
import tempfile

import cuda_selection as gpu
from benchmark import Case, FE, LJ, MORSE, measure
from dilute import cluster_cases, density_cases
from motifs import mixture_cases, motif_cases, shift_cases
from shape_cases import CHANNELS, ORDERS, layer_cases
from translated import LIMITS


SUITES = {
    "diagnostic": [Case(FE, 4000, f"nhc:{t}:100", warmup=1000) for t in (300, 1300)],
    "pairs": [Case(LJ, 30000), Case(MORSE, 16000),
              Case("lj:triclinic/Ar_500", 10000, tile="2x2x1")],
    "nep": [Case(FE, 1800), Case("nep:C", 1200), Case("nep:NiBN", 2500),
            Case("nep:YC", 4000), Case("nep:FeC_set_10", 1600),
            Case("nep:FeCH", 400), Case("nep:C", 500, tile="2x2x1")],
    "extra": [Case(f"extra:{x}", 1800) for x in ("Si", "SiNW", "GaAs", "Diamond")],
    "channels": [Case(f"extra:channels_{n}", 600, "nve:40") for n in CHANNELS],
    "basis": [Case(f"extra:basis_{n}", 600, "nve:40") for n in ORDERS],
    "mixed": [Case("extra:mix_" + x, steps) for x, steps in
              [("FeC_set_5", 1500), ("GaAs", 1600), ("FeCH", 350), ("NiBN", 2200)]],
    "imbalance": [Case("extra:work_" + x, 350, "nve:50") for x in ("C", "Si", "GaAs")],
    "renewal": [Case(FE, 1500, skin=0.), Case("nep:C", 800, skin=0.),
                Case("nep:NiBN", 2500, "svr:900:100", skin=0.35),
                Case("nep:YC", 3000, "nhc:1000:100", skin=0.3),
                Case(LJ, 3000, skin=0.)],
    # Keep the quench at exactly 100 fs. The small gas and LJ cases run
    # longer to resolve the sub-microsecond cost of ordinary coupling.
    "thermostat": [Case("gas:3000", 100, method, warmup=0)
                   for method in ("nve:75", "nhc:300:10:75", "nhc:300:100:75")] +
                  [Case(system, steps, method) for method in ("nve", "nhc")
                   for system, steps in [("gas:48", 50000),
                                         ("lj:orthorhombic/Ar_48", 50000)]] +
                  [Case(LJ, 30000, "nhc")],
    "sampling": [Case(system, steps, interval=output)
                 for system, steps in [(LJ, 10000), (MORSE, 6000), (FE, 900)]
                 for output in ("0", "1", "full:1")],
    "held": [Case("lj:orthorhombic/Ar_cluster_923", 18000, "nve:29", skin=0.75,
                  params="0.011:3.37:9.25"),
             Case("morse:triclinic/Ar_108", 15000, "svr:28:85", tile="3x2x1",
                  params="0.0105:1.6:3.74:7.85"),
             Case("nep:FeC_set_7", 1600, "nhc:950:100", tile="2x1x1", warmup=300),
             Case("nep:ReC", 650, "nve:420", tile="2x1x1", skin=0.45),
             Case("nep:NiBN_1", 1400, "svr:510:70", tile="3x1x1")],
    "held-extra": [Case("extra:PbTe", 900, "nhc:450", tile="2x2x1"),
                   Case("extra:LiH", 1500, "nve:275", tile="2x1x1")],
    "dilute": [Case(f"{law}:dilute/{name}", 3000, f"nve:{temperature}")
               for name, temperature in [("separated", 20), ("layers", 8),
                                         ("shuffled", 8), ("few", 15), ("encounters", 120)]
               for law in ("lj", "morse")],
    "translated": [Case(f"{law}:dilute/far_{shape}_{limit}",
                        4500 if skin else 1250, skin=skin)
                   for limit in LIMITS
                   for law, shape in [("lj", "orthorhombic"), ("morse", "triclinic")]
                   for skin in (0.6, 0.)] +
                  [Case(f"extra:far_{name}_{limit}", 540)
                   for limit in LIMITS for name in ("C", "FeC_set_5")],
    "held-tilted": [
        Case("lj:dilute/tilt_Ar_108_13", 3200, "nve:22", skin=0., params="0.011:3.37:8.25"),
        Case("morse:dilute/tilt_Ar_cluster_561_2001", 1700, "nve:18", skin=0.),
        Case("morse:dilute/tilt_Ar_cluster_923_5", 3000, "svr:40:75", skin=0.12),
        Case("lj:dilute/tilt_Ar_500_712", 2500, "nhc:35:100", skin=0.2),
        Case("extra:tilt_FeC_set_6_17", 900, "svr:730:100", skin=0.08),
        Case("extra:tilt_YC_50", 860, "nhc:500:100", skin=0.18),
        Case("extra:tilt_NiBN_1_4", 740, "nve:225", skin=0.),
    ],
    "held-balance": [
        Case("nep:FeC_set_3", 680, "svr:850:80", skin=0.45, tile="2x2x1"),
        Case("nep:FeC_set_1", 620, "nhc:410:115", skin=0.75, tile="3x1x1"),
        Case("nep:ReC", 1100, "nhc:650:85", skin=0.44),
        Case("nep:NiBN_1", 810, "svr:360:65", skin=0.62, tile="1x2x2"),
        Case("extra:PbTe", 1250, "nve:210", skin=0.8, tile="2x1x2"),
        Case("extra:LiH", 820, "nhc:350:80", skin=0.46, tile="1x1x3"),
        Case("nep:C", 760, "svr:550:65", skin=0.48, tile="1x1x2"),
        Case("nep:YC", 940, "nve:285", skin=0.78, tile="3x2x1"),
    ],
    "held-sparse": [
        Case("lj:dilute/staggered", 6200, "nve:17", skin=0.42, params="0.0105:3.38:8.73"),
        Case("morse:dilute/ordered", 3700, "nhc:23:80", skin=0.5, params="0.01082:1.55:3.77:8.63"),
        Case("lj:dilute/crossing", 2900, "svr:28:95", skin=0.77),
        Case("morse:dilute/triangles", 4900, "nve:30", skin=0.65),
        Case("lj:dilute/trimers", 4600, "nhc:22:90", skin=0.55, params="0.0101:3.415:8.15"),
        Case("morse:dilute/trios", 2900, "svr:29:60", skin=0.8, params="0.0098:1.66:3.815:7.92"),
        Case("lj:dilute/moving", 4100, "nve:112", skin=0.56),
        Case("morse:dilute/caged", 3800, "svr:12:85", skin=0.58),
        Case("lj:dilute/crystal", 2500, "nve:25", skin=0.64),
    ],
    "rings": [Case(f"extra:ring_{name}", 840, "svr:120:50")
              for name in ("NiBN", "FeC_set_5", "GaAs", "YC", "FeCH", "C")],
    "held-rings": [
        Case("extra:tilt_ring_FeC_set_2", 1300, "svr:200:80", skin=0.8),
        Case("extra:tilt_ring_NiBN_1", 800, "nve:75", skin=0.5),
        Case("extra:tilt_ring_PbTe", 900, "nhc:120:100"),
        Case("extra:tilt_ring_ReC", 900, "svr:350:100", skin=0.48),
    ],
    "held-materials": [
        Case("extra:bent_HfO2", 510, "svr:90:75", skin=0.45),
        Case("extra:fluorite_HfO2", 190, "nhc:700:80", skin=0.5),
        Case("extra:slab_ZrO2", 280, "nve:210"),
        Case("extra:water", 290, "svr:120:60", skin=0.35),
        Case("extra:hydroxides", 620, "nve:35"),
        Case("extra:mixed_anions", 320, "svr:150:60", skin=0.5),
        Case("extra:flake_BN", 320, "nhc:300:100"),
        Case("extra:flake_C", 310, "nve:200", skin=0.52),
        Case("extra:tetra_PdCuNiP", 440, "svr:190:100"),
        Case("extra:alloy_PdCuNiP", 210, "nhc:400:100", skin=0.37),
        Case("extra:silica", 285, "nve:30"),
        Case("extra:bipyramid_Al2O3", 240, "svr:210:70", skin=0.47),
    ],
    "sheets": [
        Case("extra:sheet_C", 1000, "nve:200", skin=0.52, warmup=250),
        Case("extra:sheet_BN", 1000, "nhc:300:100", warmup=250),
        Case("extra:sheet_stack", 1000, "svr:450:100", warmup=250),
    ],
    "fragments": [
        Case("lj:dilute/edge_147", 1750, "nve:22", skin=0.),
        Case("morse:dilute/adjacent_561", 3000, "svr:21:75", skin=0.45),
        Case("extra:adjacent_FeC", 1000, "nhc:380:85", warmup=200),
        Case("extra:edge_FeC", 1000, "nve:415", skin=0.5, warmup=200),
        Case("extra:translated_ReC", 500, "svr:450:100", skin=0.42, warmup=150),
        Case("lj:dilute/split_layers", 2500, "nve:8", skin=0.55),
    ],
    "held-offsets": [
        Case("morse:dilute/tilt_Ar_cluster_147_19", 2850, "nve:26", skin=0.),
        Case("lj:dilute/tilt_Ar_108_19171", 2210, "nhc:42:50", skin=0.),
        Case("lj:dilute/tilt_Ar_cluster_55_2250171", 4100, "svr:14:55", skin=0.11),
        Case("morse:dilute/tilt_Ar_500_301", 1150, "nve:30", skin=0.),
    ],
    # Larger matrices get shorter runs to bound total sweep time.
    "layers": [Case("extra:" + name, max(3, min(270, round(850000/(d*h+1200)))),
                    "nve:70", warmup=3)
               for name, _, _, h, _, d in layer_cases()],
    # Optional NEP packet and periodic translation trials.
    "motifs": [Case("extra:" + name, 400, "svr:90:75") for name, *_ in motif_cases()],
    "mixtures": [Case("extra:" + name, 260, "svr:60:100") for name, *_ in mixture_cases()],
    "shifts": [Case(f"{law}:dilute/{name}", 2400, "nve:8", skin=0.)
               for name, *_ in shift_cases() for law in ("lj", "morse")],
    # Optional occupancy sweeps for the list traversal experiments.
    "density": [Case(f"{law}:dilute/{name}", 3150, "nve:8")
                for name, *_ in density_cases() for law in ("lj", "morse")],
    "clusters": [Case(f"{law}:dilute/{name}", 2000, "nve:8")
                 for name, *_ in cluster_cases() for law in ("lj", "morse")],
    "flight": [Case("extra:flight_" + x, 1500, "nve:50") for x in ("C", "NiBN", "GaAs")],
    "held-final": [
        Case("lj:dilute/sprinkle", 4500, "svr:27:55", skin=0.45, params="0.00984:3.385:7.89"),
        Case("morse:dilute/band", 4800, "nhc:16:80", skin=0.7, params="0.011:1.75:3.71:8.25"),
        Case("lj:dilute/approach", 2500, "nve:98", skin=0.4, params="0.011:3.4:8.4"),
        Case("morse:triclinic/Ar_cluster_147", 5500, "nve:31", tile="3x2x1",
             skin=0.7, params="0.009:1.43:3.81:7.6"),
        Case("nep:FeC_set_9", 780, "svr:475:95", tile="2x1x2"),
        Case("nep:NiBN", 670, "nhc:675:100", tile="1x3x2"),
        Case("extra:cloud_FeC_set_4", 700, "svr:425:100", skin=0.55),
        Case("extra:cloud_YC", 1200, "nhc:375:90", tile="1x1x2", skin=0.75),
    ],
    "reserved": [Case("lj:triclinic/Ar_cluster_561", 7800, "svr:42:65", tile="1x1x2",
                      params="0.0111:3.375:8.17", skin=0.55),
                 Case("morse:orthorhombic/Ar_108", 6100, "nhc:38:90", tile="2x3x2",
                      params="0.0113:1.28:3.64:8.1", skin=0.4),
                 Case("nep:FeC_set_8", 900, "nve:625", tile="1x2x1"),
                 Case("nep:YC", 1000, "nhc:415:70", tile="2x1x2"),
                 Case("lj:dilute/vapor", 3600, "nve:280", skin=0.75),
                 Case("morse:dilute/slab", 4000, "svr:125:75")],
}


# Draw repeats within each of these groups, in order. Restarting the
# shuffle for each group makes a stand-alone rerun use the same order.
SCALING = (1, 2, 4, 8, 16)
MATRIX = [
    (("diagnostic",), (8,)),
    (("pairs",), SCALING),
    (("nep", "extra"), SCALING),
    (("held", "held-extra"), SCALING),
    (("thermostat",), (1, 8)),
    (("mixed", "imbalance", "renewal", "sampling"), (1, 8)),
    (("channels", "basis"), (1,)),
    (("dilute",), (1, 8)),
    (("translated",), (1, 8)),
    (("reserved",), SCALING),
    (("held-final",), (1, 4, 8, 16)),
    (("flight",), (1, 8)),
    (("held-tilted",), (1, 4, 8)),
    (("held-sparse",), (1, 4, 8)),
    (("held-balance",), (1, 4, 8, 16)),
    (("held-rings",), (1, 4, 8)),
    (("held-materials",), (1, 4, 8)),
    (("held-offsets",), (1, 4, 8)),
]


def trials(groups, opts, pairs):
    for group in groups:
        rng = Random(opts.seed)
        order = [(job, i) for job in group for i in range(opts.layouts or 1)]
        for rep in range(1, opts.repeats + 1):
            for job, i in rng.sample(order, len(order)):
                yield rep, job, i, rng.sample(pairs, len(pairs))


def build(rev, layouts):
    commit = subprocess.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", rev + "^{commit}"],
        text=True).strip()
    dest = Path("target/study", commit).resolve()
    if layouts:
        # Keep shuffled binaries separate from the throughput build.
        dest /= "layouts"
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.check_output(["git", "archive", commit, "src", "build.rs",
                                           "Cargo.toml", "Cargo.lock", "tools/bench.rs"])
        with tarfile.open(fileobj=io.BytesIO(archive)) as files:
            files.extractall(tmp, filter="data")
        # Historical CPU revisions predate the device setup and scalar
        # callback APIs. Use the reviewed 0.2.1 driver for that interface.
        driver = (Path("tools/bench.rs").read_text() if Path(tmp, "src/device.rs").exists()
                  else subprocess.check_output(
                      ["git", "show", "7768e437bad8b92242a9860e434146187a464154:tools/bench.rs"],
                      text=True))
        # The two numerical baselines predate the lighter tracing
        # feature. Both gates stay off in these throughput builds.
        if "profile-workers" not in Path(tmp, "Cargo.toml").read_text():
            driver = driver.replace('feature = "profile-workers"', 'feature = "profile"')
        Path(tmp, "tools/bench.rs").write_text(driver)
        args = ["--release", "--offline", "--locked", "--bin", "rmd-bench", "--target-dir", dest]
        program = dest / "release/rmd-bench"
        if not layouts:
            subprocess.run(["cargo", "build", *args], cwd=tmp, check=True)
            return commit, [program]
        programs = []
        for seed in range(1, layouts + 1):
            subprocess.run(["cargo", "rustc", *args, "--",
                            f"-Clink-arg=-Wl,--shuffle-sections=.text.*={seed}"],
                           cwd=tmp, check=True)
            path = dest / f"rmd-bench-{seed}"
            shutil.copy2(program, path)
            programs.append(path)
    return commit, programs


def report_layouts(jobs, pairs, samples, count):
    """Compare within each layout before summarizing across link seeds."""
    for label, _ in pairs[1:]:
        print(f"Change in wall time for {label} vs {pairs[0][0]}", file=sys.stderr)
        by_seed = [[] for _ in range(count)]
        for job in jobs:
            reference = samples[job, pairs[0][0]][1]
            candidate = samples[job, label][1]
            ratios = [median(y) / median(x) for x, y in zip(reference, candidate)]
            for dest, ratio in zip(by_seed, ratios):
                dest.append(ratio)
            wins = sum(r < 1 for r in ratios)
            print(f"  {job} {median(ratios)-1:+.2%}, {wins}/{count} layouts faster", file=sys.stderr)
        changes = [geometric_mean(r) - 1 for r in by_seed]
        center = median(changes)
        mad = median(abs(x-center) for x in changes)
        print("  Geometric means by layout", *(f"{x:+.2%}" for x in changes), file=sys.stderr)
        print(f"  Median {center:+.2%}, MAD {100*mad:.2f} percentage points", file=sys.stderr)


def slower_cases(path, labels, cpus, within=0., include=None):
    """Repeat regressions, optionally adding narrow wins and earlier settings.

    Read the complete physical settings from summarize.py. This also keeps
    the exact pair parameters even if the driver defaults have changed.
    """
    if len(labels) < 2:
        raise ValueError("confirmation needs baselines followed by the candidate")
    if not 0 <= within <= 100:
        raise ValueError("confirmation margin must be between 0 and 100 percent")

    def setting(row):
        if "layout_seed" in row:
            raise ValueError("confirmation needs an ordinary throughput summary")
        n = int(row["workers"])
        if n < 1 or (cpus and len(cpus) < n) or ",".join(cpus[:n]) != row["cpus"]:
            raise ValueError("confirmation requires the original CPU placements")
        case = Case(row["case"], int(row["steps"]), row["ensemble"], float(row["skin"]),
                    row["output"], row["tile"], row["pair"], int(row["warmup"]))
        return case, n, gpu.argument(row["backend"]), row["cpus"]

    times = {}
    with open(path, newline="") as stream:
        for row in csv.DictReader(stream):
            label = row["revision"]
            if label not in labels:
                continue
            job = setting(row)
            medians = times.setdefault(job, {})
            t = float(row["median_us_step"])
            if label in medians or not isfinite(t) or t <= 0:
                raise ValueError(f"duplicate or invalid timing for {job} at {label}")
            medians[label] = t
    if not times or any(m.keys() != set(labels) for m in times.values()):
        raise ValueError("missing or unmatched revisions in the input summary")
    earlier = set()
    if include:
        with open(include, newline="") as stream:
            earlier = {setting(row) for row in csv.DictReader(stream)}
        if not earlier or not earlier.issubset(times):
            raise ValueError("additional settings must appear in the confirmation summary")
    # Keep the original order and run overlapping selections only once.
    limit = 1. - within / 100.
    return [job for job, m in times.items() if job in earlier
            or m[labels[-1]] > limit * min(m[label] for label in labels[:-1])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", nargs="*", metavar="SUITE", help=", ".join(SUITES))
    parser.add_argument("--matrix", action="store_true",
                        help="run the complete comparison including all held-out cases")
    parser.add_argument("--confirm", metavar="SUMMARY",
                        help="rerun cases in this summary where the last revision's median "
                             "was slower than a baseline, instead of specifying suites")
    parser.add_argument("--confirm-within", type=float, metavar="PERCENT",
                        help="also repeat improvements smaller than this percentage "
                             "against the faster baseline (0 to 100)")
    parser.add_argument("--include-settings", metavar="SUMMARY",
                        help="also confirm these settings from a previous summary")
    parser.add_argument("--rev", action="append", default=[], help="repeat for each Git revision")
    parser.add_argument("--layouts", type=int, default=0, metavar="N",
                        help="compare revisions at N shuffled text layouts using ELF LLD")
    parser.add_argument("--binary", nargs=2, action="append", default=[], metavar=("LABEL", "PATH"))
    parser.add_argument("--workers", type=int, nargs="+")
    parser.add_argument("--backend", choices=("portable", "avx512", "cuda"), nargs="+")
    parser.add_argument("--devices", help="CUDA ordinal or list, e.g. 0 or 0,1. Use --binary for CUDA")
    parser.add_argument("--cpus", help="comma-separated physical CPUs, first p used at budget p")
    parser.add_argument("--placement", action="append", metavar="CPUS",
                        help="repeat to compare explicit CPU lists, one worker per CPU")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=6491)
    parser.add_argument("--factor", type=float, default=1., help="scale steps, keeping warmup")
    opts = parser.parse_args()
    if opts.layouts and (opts.binary or opts.confirm or len(opts.rev) < 2 or opts.layouts < 1):
        parser.error("--layouts needs a positive count, at least two revisions and explicit suites")
    if not opts.confirm and (opts.confirm_within is not None or opts.include_settings):
        parser.error("--confirm-within and --include-settings require --confirm")
    if opts.confirm_within is not None and not 0 <= opts.confirm_within <= 100:
        parser.error("--confirm-within must be between 0 and 100 percent")
    cpus = opts.cpus.split(",") if opts.cpus else []
    if opts.placement and (opts.cpus or opts.workers or opts.confirm):
        parser.error("--placement specifies its own affinity and worker counts")
    if opts.matrix and (opts.suite or opts.confirm or opts.workers or opts.placement or opts.layouts):
        parser.error("--matrix sets its own suites and worker counts for ordinary release builds")
    if opts.confirm:
        if opts.suite or opts.factor != 1. or opts.workers or opts.backend:
            parser.error("--confirm reads suites, steps, workers and backends from the summary")
    elif not opts.matrix and (not opts.suite or not all(s in SUITES for s in opts.suite)):
        parser.error("specify valid suites, --matrix or --confirm")
    if opts.repeats < 1:
        parser.error("repeats must be positive")
    if opts.factor <= 0 or not isfinite(opts.factor):
        parser.error("factor must be finite and positive")
    backends = opts.backend or ["portable", "avx512"]
    device = gpu.requested(parser, opts.devices, backends)
    if device and (not opts.binary or opts.rev):
        parser.error("use --binary LABEL PATH for each release built by tools/cuda-oxide.sh")
    if backends == ["cuda"] and opts.workers not in (None, [1]):
        parser.error("CUDA needs one host worker")
    plan = MATRIX if opts.matrix else [(opts.suite, opts.workers or [8])]
    groups = []
    for suites, workers in plan:
        placements = [(len(p.split(",")), p) for p in (opts.placement or [])]
        cpu = [b for b in backends if b != "cuda"]
        if not placements and cpu:
            placements = [(n, ",".join(cpus[:n])) for n in workers]
        if device and opts.placement and any(n != 1 for n, _ in placements):
            parser.error("give CUDA one host CPU per explicit placement")
        if suites and any(n < 1 or (cpus and len(cpus) < n) for n, _ in placements):
            parser.error("positive workers and enough CPUs if pinning")
        runs = [(n, b, p) for n, p in placements for b in cpu]
        if device:
            runs.extend((1, device, p) for p in (opts.placement or [",".join(cpus[:1])]))
        groups.append([(replace(c, steps=max(1, round(c.steps * opts.factor))), n, b, p)
                       for s in suites for c in SUITES[s] for n, b, p in runs])
    jobs = [job for group in groups for job in group]
    if len(set(jobs)) != len(jobs):
        parser.error("duplicate benchmark settings")
    if not opts.rev and not opts.binary:
        opts.rev = ["HEAD"]
    pairs = [build(rev, opts.layouts) for rev in opts.rev]
    pairs.extend((label, [Path(path).resolve()]) for label, path in opts.binary)
    if len(dict(pairs)) != len(pairs):
        parser.error("duplicate revisions or labels")
    if opts.confirm:
        jobs = slower_cases(opts.confirm, [label for label, _ in pairs], cpus,
                            opts.confirm_within or 0., opts.include_settings)
        groups = [jobs]
        print(f"confirming {len(jobs)} settings", file=sys.stderr)
    for label, paths in pairs:
        print(label, *paths, file=sys.stderr)
    writer = None
    samples = {}
    count = opts.layouts or 1
    for rep, job, i, order in trials(groups, opts, pairs):
        case, n, backend, placement = job
        for label, programs in order:
            row = measure(programs[i], case, backend, n, placement)
            t = float(row["us_step"])
            if not isfinite(t) or t <= 0 or not isfinite(float(row["final_kinetic"])):
                raise ValueError(f"invalid measurements {row}")
            key = job, label
            work = tuple(row[k] for k in ("active", "rebuilds", "entries", "final_kinetic"))
            if key not in samples:
                samples[key] = work, [[] for _ in range(count)]
            check, times = samples[key]
            if work != check:
                raise ValueError(f"{key} repeated runs disagree: {check} vs {work}")
            times[i].append(t)
            row.update(rep=rep, revision=label, cpus=placement)
            if opts.layouts:
                row.update(layout_seed=i+1)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
    if opts.layouts:
        report_layouts(jobs, pairs, samples, count)
        return
    for job in jobs:
        case, n, backend, placement = job
        location = f" on {placement}" if placement else ""
        print(f"{case.system} {case.tile} {backend} ×{n}{location} {case.ensemble} {case.steps} steps",
              file=sys.stderr)
        for label, _ in pairs:
            work, (times,) = samples[job, label]
            med = median(times)
            mad = median(abs(t - med) for t in times)
            print(f"  {label[:10]} {med:.4f} ± {mad:.4f} µs/step, {86.4/med:.6g} µs/day, "
                  f"{int(work[1])/case.steps:.2%} builds ({work[1]})", file=sys.stderr)


if __name__ == "__main__":
    main()
