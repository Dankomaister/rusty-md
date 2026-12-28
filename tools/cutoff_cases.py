"""Generate disposable NEP search controls. Never use these variants for physics."""
import argparse
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def variants(source, root):
    lines = (source / "nep.txt").read_text().splitlines(keepends=True)
    elements = lines[0].split()[2:]
    header = next(i for i, line in enumerate(lines) if line.startswith("cutoff "))
    _, radial, angular, nr, na = lines[header].split()
    r, a = float(radial), float(angular)
    for mode in ["original", "ulp", "angular", "mixed"]:
        directory = root / "nep" / f"{source.name}-{mode}"
        directory.mkdir(parents=True)
        shutil.copyfile(source / "model.xyz", directory / "model.xyz")
        if mode == "original":
            shutil.copyfile(source / "nep.txt", directory / "nep.txt")
            continue
        limits = []
        for i in range(len(elements)):
            outer, inner = r, a
            if mode == "ulp" and i == 0:
                outer = math.nextafter(r, 0)
            if mode == "mixed":
                outer -= 1.5 * (i % 3) / 2
            if mode in ("angular", "mixed"):
                inner -= 0.5 * (i % 3)
            limits.extend([str(outer), str(inner)])
        lines[header] = " ".join(["cutoff", *limits, nr, na]) + "\n"
        (directory / "nep.txt").write_text("".join(lines))

    # Small tilted cell with multiple images and up to 24 species.
    tilted = root / "nep" / f"{source.name}-tilted"
    tilted.mkdir()
    shutil.copyfile(root / "nep" / f"{source.name}-mixed" / "nep.txt", tilted / "nep.txt")
    with (tilted / "model.xyz").open("x") as f:
        print(24, file=f)
        print('Lattice="4.5 0 0 1 6.75 0 -0.75 0.5 9" Properties=species:S:1:pos:R:3', file=f)
        for i in range(24):
            print(elements[-1 - i % len(elements)], 2.25 * (i % 2) + (i % 3) / 32,
                  2.25 * (i // 2 % 3), 2.25 * (i // 6) - (i % 5) / 64, file=f)


def wide(root):
    # Exercise gathers beyond two SIMD registers with a seeded analytic
    # network. Keep the fixture writer and its inputs in a temporary tree.
    import fixture_corpus as synthetic
    elements = "B C N O Y Si Ti H Al Fe Co Ni Cu Zn Ga Ge Zr Ag"
    with TemporaryDirectory() as work:
        synthetic.ROOT = Path(work)
        synthetic.network("Broad", elements, 11, 7055, zbl=True)
        model = Path(work) / "nep" / "Broad"
        sites = list(synthetic.fcc((2, 2, 2), 4.5))
        atoms = [(elements.split()[i % 18], p) for i, p in enumerate(sites)]
        synthetic.xyz(model / "model.xyz", synthetic.cubic(9), atoms)
        variants(model, root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory outside the source tree")
    parser.add_argument("models", nargs="+", type=Path, help="uniform NEP input directories")
    parser.add_argument("--wide", action="store_true", help="include an 18-species synthetic model")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    for model in args.models:
        variants(model, args.output)
    if args.wide:
        wide(args.output)
