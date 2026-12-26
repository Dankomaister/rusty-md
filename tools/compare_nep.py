"""One-core comparison with the direct NEP_CPU evaluator, using Linux taskset."""
import argparse
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile

import benchmark


def compare(opts, exe, cwd, case):
    cpu = str(opts.cpu)
    file = cwd / "initial.xyz"
    start = benchmark.measure(exe, replace(case, steps=50), "portable", 1, cpu, file)
    fit = Path("assets/nep", case.system.split(":")[1], "nep.txt")

    def reference():
        cmd = ["taskset", "-c", cpu, opts.reference, fit, file, "--time", str(case.steps)]
        text = subprocess.check_output(cmd, text=True)
        time, k100, _ = map(float, text.splitlines()[-1].split())
        return time, k100

    benchmark.compare_reference(opts, exe, case, "NEP_CPU", float(start["final_kinetic"]),
                                reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("target/reference/nep_bench"))
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--portable-only", action="store_true")
    options = parser.parse_args()
    binary = benchmark.build("current", Path("."))
    for name in ("FeC_set_5", "C", "YC"):
        with tempfile.TemporaryDirectory() as work:
            workload = benchmark.Case("nep:" + name, 150, skin=0., interval="full:1")
            compare(options, binary, Path(work), workload)
