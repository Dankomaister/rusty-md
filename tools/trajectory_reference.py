#!/usr/bin/env python3
"""Independent NVE trajectories using NEP_CPU and staggered velocities."""
from math import cos, sin, sqrt
from pathlib import Path
from os import getenv
from subprocess import run
from sys import argv
from tempfile import TemporaryDirectory

MASS = {"O": 15.999, "Si": 28.085, "C": 12.011, "Fe": 55.845}
EV = 1.602176634e-19
KB = 1.380649e-23 / EV
KINETIC = 1.66053906892e-27 * (1e-10 / 1e-15)**2 / EV


def trajectory(executable, directory, steps, dt, temp, output="tests/fixtures/nep"):
    source = Path(directory)
    with (source / "model.xyz").open() as f:
        n = int(f.readline())
        header = f.readline()
        atoms = [f.readline().split() for _ in range(n)]
    symbols = [atom[0] for atom in atoms]
    masses = [MASS[sym] for sym in symbols for _ in range(3)]
    x = [float(v) for atom in atoms for v in atom[1:4]]
    # Deliberately independent of the Rust thermal velocity stream.
    v0 = [sqrt(KB * temp / (m * KINETIC)) * (cos(k*0.473) + sin(k*4.11))
          for k, m in enumerate(masses)]
    dest = Path(output) / (source.name + ".traj")
    with TemporaryDirectory() as work, dest.open("w") as out:
        xyz, result = Path(work) / "step.xyz", Path(work) / "forces"
        print(steps, dt, file=out)
        for i in range(0, 3*n, 3):
            print(*v0[i:i+3], file=out)
        for step in range(steps + 1):
            with xyz.open("w") as stream:
                print(n, file=stream)
                stream.write(header)
                for i, sym in enumerate(symbols):
                    print(sym, *x[3*i:3*i+3], file=stream)
            run([executable, source / "nep.txt", xyz, result], check=True)
            data = list(map(float, result.read_text().split()))
            assert len(data) == 10 + 3*n
            force = data[10:]
            impulse = [f * dt / (KINETIC * m) for f, m in zip(force, masses)]
            if step == 0:
                half = [v - 0.5*dv for v, dv in zip(v0, impulse)]
            future = [v + dv for v, dv in zip(half, impulse)]
            velocities = [(a + b)/2 for a, b in zip(half, future)]
            kinetic = 0.5 * KINETIC * sum(m * v**2 for m, v in zip(masses, velocities))
            print(kinetic, *data[:10], file=out)
            if step == steps:
                for i in range(0, 3*n, 3):
                    print(*x[i:i+3], *velocities[i:i+3], *force[i:i+3], file=out)
                break
            half = future
            x = [p + dt * v for p, v in zip(x, half)]
    print(dest)


if __name__ == "__main__":
    exe = argv[1] if len(argv) > 1 else "target/reference/nep_reference"
    trajectory(exe, "tests/fixtures/angular", 32, 0.1, 150)
    if getenv("RMD_SUPPLIED"):
        trajectory(exe, "assets/nep/C", 40, 0.5, 300)
        trajectory(exe, "assets/nep/FeC_set_5", 24, 0.5, 300)
    else:
        root = Path("tests/fixtures/synthetic")
        trajectory(exe, root / "nep/C", 40, 0.5, 450, root / "refs")
        trajectory(exe, root / "nep/FeC", 24, 0.5, 600, root / "refs")
