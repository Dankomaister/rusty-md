#!/usr/bin/env python3
"""Move individual atoms by exact lattice products, rounding only the result.

Run without arguments in the repository root to generate the translated
trajectory inputs. check_holdouts.py uses this script with --translated,
--suite held-tilted, --suite held-offsets and --suite shifts to undo the
initial translations on each stored frame before external evaluation.
"""
from fractions import Fraction
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


LIMITS = (3, 4, 10_000_000)
# Extra translations for the optional 500-atom vacuum study in motifs.py.
SHIFT_LIMITS = (3, 4, 34, 777, 25_000, 10_000_000)
# Source, image bound and shear coefficient s for the unimodular
# basis a+s*b, b+s*c, c. Only apply nonzero shear to diagonal cells.
TILTED = (
    ("triclinic/Ar_108", 13, 0),
    ("triclinic/Ar_cluster_561", 2001, 0),
    ("triclinic/Ar_cluster_923", 5, 0),
    ("orthorhombic/Ar_500", 712, 1),
    ("FeC_set_6", 17, 1),
    ("YC", 50, 0),
    ("NiBN_1", 4, 1),
    ("triclinic/Ar_cluster_147", 19, 0),
    ("orthorhombic/Ar_108", 19171, -1),
    ("triclinic/Ar_cluster_55", 2250171, 0),
    ("orthorhombic/Ar_500", 301, -1),
)


def image(i, limit):
    # A few recently crossed atoms, then a widespread mix of short or
    # very long translations. Preserve a fraction of the original sites.
    keep_original = i % 211 != 0 if limit == 3 else i % 7 == 0
    if keep_original:
        return (0, 0, 0)
    key = 17*i*i + 37*i + 1337
    return tuple(key * j % (2*limit + 1) - limit for j in (1, 3, 5))


def move(source, limit, sign, *, shear=0):
    lines = source.read_text().splitlines()
    limits = set(LIMITS + SHIFT_LIMITS).union(n for _, n, _ in TILTED)
    if limit not in limits or len(lines) != int(lines[0]) + 2:
        raise ValueError(f"invalid translation or frame in {source}")
    cell = re.search('Lattice="([^"]+)"', lines[1])
    if not cell:
        raise ValueError(f"missing lattice in {source}")
    h = [Fraction(float(x)) for x in cell.group(1).split()]
    if len(h) != 9:
        raise ValueError("expected three lattice vectors")
    if shear:
        # The source cells used here are diagonal. Check that the new
        # basis vectors still have exact binary64 representations.
        h = [x + shear*y for x, y in zip(h[:6], h[3:], strict=True)] + h[6:]
        if any(float(x) != x for x in h):
            raise ValueError(f"basis change would round a coefficient in {source}")
        lines[1] = (lines[1][:cell.start(1)] + " ".join(repr(float(x)) for x in h)
                    + lines[1][cell.end(1):])
    new = lines[:2]
    for i, line in enumerate(lines[2:]):
        symbol, x, y, z, *rest = line.split()
        m = image(i, limit)
        p = []
        for k, v in enumerate((x, y, z)):
            shift = sum(n*a for n, a in zip(m, h[k::3]))
            p.append(repr(float(Fraction(float(v)) + sign*shift)))
        new.append(" ".join([symbol, *p, *rest]))
    return "\n".join(new) + "\n"


def save(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"refusing to replace {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)


def generate():
    assets = Path("assets")
    for limit in LIMITS:
        for shape in ("orthorhombic", "triclinic"):
            src = assets / "models" / shape / "Ar_500.xyz"
            out = assets / "models" / "dilute" / f"far_{shape}_{limit}.xyz"
            save(out, move(src, limit, 1).encode())
        for name in ("C", "FeC_set_5"):
            src = assets / "nep" / name
            out = assets / "extra" / f"far_{name}_{limit}"
            save(out / "model.xyz", move(src / "model.xyz", limit, 1).encode())
            save(out / "nep.txt", (src / "nep.txt").read_bytes())

    for name, limit, shear in TILTED:
        label = f"tilt_{Path(name).name}_{limit}"
        if "/" in name:
            src = assets / "models" / f"{name}.xyz"
            out = assets / "models" / "dilute" / f"{label}.xyz"
        else:
            src = assets / "nep" / name / "model.xyz"
            out = assets / "extra" / label / "model.xyz"
            save(out.with_name("nep.txt"), src.with_name("nep.txt").read_bytes())
        save(out, move(src, limit, 1, shear=shear).encode())


def reference(spec, source, output):
    # The reference code receives the current binary64 positions modulo
    # the original integer translation, preserving subsequent motion.
    frame = move(Path(source), int(os.environ["RMD_IMAGE_LIMIT"]), -1)
    with tempfile.TemporaryDirectory() as work:
        if spec.startswith(("lj:", "morse:")):
            from lammps_frame import evaluate, row
            values = evaluate(spec, frame.splitlines(), Path(work))
            Path(output).write_text(row(*values))
        else:
            path = Path(work) / "model.xyz"
            path.write_text(frame)
            subprocess.run(["target/reference/nep_reference", spec, path, output], check=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        generate()
    elif len(sys.argv) == 4:
        reference(*sys.argv[1:])
    elif sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
    else:
        raise SystemExit("usage: translated.py [SPEC FRAME OUTPUT]")
