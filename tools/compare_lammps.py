"""Optional one-core comparison with a serial LAMMPS OPT build on Linux."""
import argparse
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import tempfile

import benchmark
import lammps_reference as ref


def lammps(lmp, cwd, cpu, case):
    law = case.system.split(":")[0]
    (cwd / "input").write_text(ref.commands(law, "/opt") + f"""timestep 1
fix integrate all nve
thermo 100
thermo_style custom step pe ke
thermo_modify norm no format float %.17g
compute_modify thermo_temp extra/dof 0
timer loop
run 50 post no
run {case.steps} pre no
""")
    text = subprocess.check_output(["taskset", "-c", cpu, lmp, "-log", "none",
                                    "-in", "input"], cwd=cwd, text=True)
    wall = re.findall(r"Loop time of (\S+) on 1 procs", text)
    kinetic = next(float(line.split()[2]) for line in text.splitlines()
                   if line.split()[:1] == ["100"] and len(line.split()) == 3)
    return 1e6 * float(wall[-1]) / case.steps, kinetic


def compare(opts, exe, cwd, case):
    cpu = str(opts.cpu)
    file = cwd / "initial.xyz"
    start = benchmark.measure(exe, replace(case, steps=50), "portable", 1, cpu, file)
    xyz = file.read_text().splitlines()
    box, rotate = ref.restricted(xyz)
    atoms = []
    for line in xyz[2:]:
        symbol, *values = line.split()
        # System::write_xyz writes position, velocity, mass, then atom ID.
        assert symbol == "Ar" and float(values[6]) == 39.948
        p = rotate(list(map(float, values[:3])))
        v = rotate(list(map(float, values[3:6])))
        atoms.append((p, v))
    ref.write_config(cwd, box, atoms)
    benchmark.compare_reference(opts, exe, case, "lammps", float(start["final_kinetic"]),
                                lambda: lammps(opts.lmp.resolve(), cwd, cpu, case))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lmp", type=Path, default=Path("target/reference/lammps/opt/lmp"))
    parser.add_argument("--cpu", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--portable-only", action="store_true")
    options = parser.parse_args()
    binary = benchmark.build("current", Path("."))
    for workload in benchmark.SUITES["main"][:2]:
        with tempfile.TemporaryDirectory() as work:
            compare(options, binary, Path(work), workload)
