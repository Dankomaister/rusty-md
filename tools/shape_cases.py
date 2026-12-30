"""Generate synthetic NEP4 dimension sweeps for the optional study suites.

The deterministic weights mimic the parameter layout in tests/shapes.rs.
The standard and large-layer sweeps share one carbon configuration. The
short-row tests use separated clusters. The projection checks also use
perturbed FCC lattices. All weights are nonphysical numerical probes.
"""
import argparse
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

CHANNELS = range(1, 17)
ORDERS = [*range(1, 17), 19, 23, 29, 32]


# Padding and cache stress, including both ends of the supported range.
# Each tuple gives the radial width, angular width and neuron count.
LAYERS = ((1, 1, 1), (3, 5, 5), (11, 12, 19), (9, 21, 21), (11, 3, 39),
          (16, 29, 47), (32, 12, 51), (17, 7, 217), (24, 11, 513),
          (30, 17, 255), (31, 23, 479), (32, 31, 769), (32, 32, 1024))


def layer_cases():
    for nr, na, hidden in LAYERS:
        degree, bands = ("8 2 1 1 1 1 1", 14) if hidden > 128 else ("1 0 0", 1)
        title = f"layer_{nr}_{na}_{hidden}"
        yield title, nr, na, hidden, degree, nr + bands * na


def write_case(name, weights, frame, folder=Path()):
    directory = folder / "assets" / "extra" / name
    directory.mkdir(exist_ok=True, parents=True)
    for filename, data in [("nep.txt", weights), ("model.xyz", frame)]:
        file = directory / filename
        if not file.exists():
            with file.open("xb") as output:
                output.write(data)
        elif file.read_bytes() != data:
            raise ValueError(f"{file} differs from generated file")


def generate_layers():
    carbon = Path("assets/nep/C/model.xyz").read_bytes()
    cycle = [f"{(i*157+3)%211-105}e-4\n" for i in range(211)]
    for name, nr, na, hidden, degree, width in layer_cases():
        header = (f"nep4 1 C\ncutoff 4.65 3.75 0 0\nn_max {nr-1} {na-1}\n"
                  f"basis_size 7 7\nl_max {degree}\nANN {hidden} 0\n")
        n = hidden * (width + 2) + 1 + (nr + na)*8
        values = "".join(cycle)*(n//211) + "".join(cycle[:n%211])
        weights = (header + values + "1\n"*width).encode()
        write_case(name, weights, carbon)


def generate(name, angular, basis):
    hidden = 57
    radial = 8
    width = radial + 6 * angular
    params = hidden * (width + 2) + 1 + (radial + angular) * basis
    with io.StringIO() as out:
        print("nep4 1 C", file=out)
        print("cutoff 4.65 3.75 0 0", file=out)
        print("n_max", radial - 1, angular - 1, file=out)
        print("basis_size", basis - 1, basis - 1, file=out)
        print("l_max 4 2 0 1", file=out)
        print("ANN", hidden, 0, file=out)
        for k in range(params):
            print(f"{(k * 157 + 3) % 211 - 105}e-3", file=out)
        out.write("1\n" * width)
        write_case(name, out.getvalue().encode(), Path("assets/nep/C/model.xyz").read_bytes())


def dense_rows(n, cells):
    """Jitter an FCC lattice. Repeat the geometry with and without helium."""
    from itertools import product
    from random import Random
    rand = Random(582491 + n)
    spacing = 3.43
    side = spacing * cells
    fraction = 0.07 + (n % 3) * .10
    frame = [str(4 * cells**3),
             f'Lattice="{side} 0 0 0 {side} 0 0 0 {side}" Properties=species:S:1:pos:R:3 pbc="T T T"']
    for cube in product(range(cells), repeat=3):
        for offset in [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]:
            elem = "He" if rand.random() < fraction else "C"
            position = [f"{spacing * (i + j + rand.uniform(-.005, .005)):.15g}"
                        for i, j in zip(cube, offset)]
            frame.append(" ".join([elem, *position]))
    return frame


def short_environments(folder, *, projections=False):
    """Cover sparse neighborhoods and wide projections independently of the fits."""
    # Triclinic, with alternating bond lengths, inactive neighbors and
    # crossings. Seventeen copies leave a tail after two batches of eight.
    from random import Random
    rand = Random(82901)
    points = []
    for cluster in range(17):
        z = 9 + 17 * cluster
        for i in range(2 + cluster % 3):
            # Asymmetric set, some negative coordinates by construction.
            x, y = ((0., 0.), (2.1, 0.), (-1., 2.8), (-1., -2.35))[i]
            points.append((x, y, z))
        points.extend([(18., 8., z), (18., 11.6 + cluster/30, z),
                       (21., 10.1, z), (19., 10.3, z + 2.3)])
    frame = [str(len(points)),
             'Lattice="35 0 0 0 24 0 2 -1 289" Properties=species:S:1:pos:R:3 pbc="T T T"']
    frame += ["C " + " ".join(str(x + rand.uniform(-.06, .06)) for x in p) for p in points]

    cases = []

    def store(name, rows, weights):
        write_case(name, weights, ("\n".join(rows) + "\n").encode(), folder)
        cases.append(name)

    for n in range(1, 33):
        mixed = projection_weights(n, mono=False)
        if not projections:
            store(f"short_{n}", frame, mixed)
            continue
        mono = projection_weights(n, mono=True)
        store(f"sparse_{n}", frame, mono)
        for cells in (4, 5):
            dense = dense_rows(n, cells)
            store(f"mix_{n}_{cells}", dense, mixed)
            carbon = [row.replace("He ", "C ") for row in dense]
            store(f"dense_{n}_{cells}", carbon, mono)
    return cases


def degree_cases(folder):
    """Isolate all nine angular degrees at short and long basis widths."""
    for n in (8, 15):
        mixed = dense_rows(n, 4)
        carbon = [row.replace("He ", "C ") for row in mixed]
        for degree in range(9):
            for types, rows in [(1, carbon), (2, mixed)]:
                weights = projection_weights(n, mono=types == 1, degree=degree)
                name = f"degree_{degree}_{n}_{types}"
                write_case(name, weights, ("\n".join(rows) + "\n").encode(), folder)
                yield name


def projection_weights(n, *, mono, degree=None):
    """Match C-C parameters across the one- and two-species models."""
    nr, na, hidden = 33 - n, n, 8 + n
    br, ba = 1 + (13*n) % 32, 1 + (21*n) % 32
    # The reference's scaler array holds at most 140 values.
    if degree is not None:
        angular, bands = f"{degree} 0 0", degree
    elif n <= 8:
        angular, bands = "8 2 1 1 1 1 1", 14
    elif n <= 16:
        angular, bands = "4 2 1 1", 7
    else:
        angular, bands = "3 2 0", 4
    width = nr + na*bands
    assert width <= 140 and na*bands <= 128
    params = hidden*(width + 2) + 1 + nr*br + na*ba
    with io.StringIO() as out:
        # The reference bins by the maximum radial cutoff. Keep this at
        # least as large as the longest angular range even in pure carbon.
        if mono:
            print("nep4 1 C", file=out)
            print("cutoff 5.13", 5.13 if n % 2 else 3.65, 8, 8, file=out)
        else:
            print("nep4 2 He C", file=out)
            print("cutoff 5.13 5.13", *([3.65, 5.13] if n % 2 else [5.13, 3.65]), 8, 8, file=out)
        print("n_max", nr - 1, na - 1, file=out)
        print("basis_size", br - 1, ba - 1, file=out)
        print("l_max", angular, file=out)
        print("ANN", hidden, 0, file=out)
        network = hidden*(width + 2)
        if not mono:
            out.write("0\n" * network)
        for k in range(params):
            # C-C is last in each block of ordered species pairs.
            if not mono and k > network:
                out.write("0\n0\n0\n")
            print(f"{(k * 157 + 3) % 211 - 105}e-3", file=out)
        out.write("1\n" * width)
        return out.getvalue().encode()


def build_reference(folder, *, sparse=False, layers=False):
    """Raise fixed array lengths in a private copy of pinned NEP_CPU."""
    repo = Path("target/reference/NEP_CPU")
    rev = "9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa"
    archive = subprocess.check_output(["git", "-C", repo, "archive", rev, "src"])
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(folder, filter="data")
    src = folder / "src"
    header = src / "nep_utilities.h"
    text = header.read_text()
    dim, angular = (140, 128) if sparse else (8 + 6 * max(CHANNELS), 6 * max(CHANNELS))
    if layers:
        dim, angular = 480, 448
        reader = src / "nep.h"
        fields = reader.read_text()
        if fields.count("q_scaler[140]") != 1:
            raise ValueError(f"Unexpected descriptor scaler declaration in {reader}")
        reader.write_text(fields.replace("q_scaler[140]", "q_scaler[480]"))
    for symbol, old, size in (("MAX_NUM_N", 17, max(ORDERS)),
                              ("MAX_DIM", 103, dim),
                              ("MAX_DIM_ANGULAR", 90, angular),
                              ("MAX_NEURON", 120, 1024 if layers else 120)):
        original = f"const int {symbol} = {old};"
        if text.count(original) != 1:
            raise ValueError(f"{symbol} declaration not found in {header}")
        text = text.replace(original, f"const int {symbol} = {size};")
    header.write_text(text)
    program = folder / "nep_reference"
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                    "-ffp-contract=off", "-I", src, "tools/nep_reference.cpp",
                    src / "nep.cpp", src / "ewald_nep.cpp", src / "neighbor_nep.cpp",
                    "-o", program], check=True)
    return program


def validate(*, sparse=False, layers=False, projections=False, degrees=False, devices=None):
    if devices is None:
        subprocess.run(["cargo", "build", "--release", "--lib", "--locked", "--offline",
                        "--target-dir", "target"], check=True)
    else:
        subprocess.run(["tools/cuda-oxide.sh", "build", "--release"], check=True)
    env = os.environ.copy()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        reference = build_reference(folder, sparse=sparse or projections or degrees, layers=layers)
        validator = folder / "check-frames"
        if devices is None:
            env.pop("RMD_CUDA_REQUIRED", None)
            subprocess.run(["rustc", "--edition=2024", "-O", "tools/check_frames.rs",
                            "--extern", "rusty_md=target/release/librusty_md.rlib",
                            "-o", validator], check=True)
        else:
            subprocess.run(["tools/cuda-driver.sh", "tools/check_frames.rs", validator], check=True)
            env["RMD_CUDA_REQUIRED"] = devices
        cases = [f"channels_{n}" for n in CHANNELS] + [f"basis_{n}" for n in ORDERS]
        if layers:
            for name, *_ in layer_cases():
                subprocess.run([validator, reference, "--study", f"extra:{name}", "1x1x1",
                                "nve:70", "0.6", "1", "0", "2"], check=True, env=env)
            return
        if projections or degrees:
            env["RMD_FRAME_SWEEP"] = "1"
            probes = short_environments(folder, projections=True) if projections else []
            if degrees:
                probes.extend(degree_cases(folder))
            for name in probes:
                subprocess.run([validator, reference, "--study", "--dt", "0.1",
                                f"extra:{name}", "1x1x1", "nve:10", "0.6", "1", "1", "8"],
                               cwd=folder, check=True, env=env)
            return
        if sparse:
            cases = short_environments(folder)
        subprocess.run([validator, reference, "--shapes", *cases],
                       cwd=folder if sparse else None, check=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true",
                        help="also check moving frames against the pinned NEP_CPU checkout")
    parser.add_argument("--short", action="store_true",
                        help="independently validate 32 sparse projections in temporary storage")
    parser.add_argument("--projections", action="store_true",
                        help="check 160 one- and two-species cases, ten frames each, in temporary storage")
    parser.add_argument("--degrees", action="store_true",
                        help="check all nine angular degrees at two basis sizes for one and two species")
    parser.add_argument("--layers", action="store_true",
                        help="generate 13 synthetic networks for the optional layers suite")
    parser.add_argument("--devices", default=os.environ.get("RMD_CUDA_REQUIRED"),
                        help="require the listed CUDA devices for validation")
    args = parser.parse_args()
    if args.devices is not None:
        if not args.devices.strip():
            parser.error("--devices requires a nonempty device list")
        if not (args.validate or args.short or args.projections or args.degrees):
            parser.error("--devices requires --validate, --short, --projections or --degrees")
    if args.layers:
        generate_layers()
        if args.validate:
            validate(layers=True, devices=args.devices)
    if args.short:
        validate(sparse=True, devices=args.devices)
    if args.projections or args.degrees:
        validate(projections=args.projections, degrees=args.degrees, devices=args.devices)
    if not (args.layers or args.short or args.projections or args.degrees):
        for n in CHANNELS:
            generate(f"channels_{n}", n, 8)
        for n in ORDERS:
            generate(f"basis_{n}", 6, n)
        if args.validate:
            validate(devices=args.devices)
