"""Generate optional trials for sparsely occupied NEP rows and cell translations.

Run after extra_models.py. Uses only the tuning fits. The disconnected
molecules are scheduling and numerical stress inputs. The fits may be
far outside their training domain. In particular some GaAs clusters
have severe close encounters. See docs/EXPERIMENTS.md.
"""
from itertools import product
from math import cos, pi, sin, sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from cluster_gas import save
from translated import SHIFT_LIMITS, move, save as save_frame


# Source of weights, species sequence, bond scale (Å).
MODELS = [
    ("nep/YC", ["C", "Y", "C"], 2.5),
    ("extra/GaAs", ["Ga", "As"], 2.43),
    ("extra/SiNW", ["Si"], 2.37),
    ("nep/NiBN", ["N", "B", "Ni"], 2.15),
    ("nep/FeC_set_5", ["Fe", "C"], 2.16),
    ("extra/Si", ["Si"], 2.33),
    ("nep/C", ["C"], 1.46),
    ("extra/Diamond", ["C"], 1.53),
]
GRIDS = {2: (8, 6, 5), 3: (8, 5, 4), 4: (6, 6, 5), 6: (5, 4, 4), 8: (5, 4, 3)}
CELLS = {
    "diag": (76.951, 0., 0., 0., 86.7, 0., 0., 0., 65.4),
    "flat": (74., 0., 0., 0., 78., 0., 0., 0., 84.),
    "tri": (75.516, 0., 0., 12.435, 78.625, 0., -16.33, 9.613, 89.224),
    "dyad": (75., 0., 0., 12., 76., 0., -16., 9., 83.),
    "tilt": (63.829, 17.245, 4.298, -5.486, 60.895, 12.784, 3.349, 9.137, 72.813),
}


def motif_cases():
    for m, (model, _, _) in enumerate(MODELS):
        for size in GRIDS:
            yield f"pilot_{model.split('/')[1]}_{size}", m, size


def shift_cases():
    for cell in CELLS:
        for i in SHIFT_LIMITS:
            yield f"pilot_shift_{cell}_{i}", cell, i


def molecule(n):
    if n == 2:
        return [(0, 0, 0), (1, 0, 0)]
    if n == 3:
        return [(0, 0, 0), (1, 0, 0), (.30, sqrt(.91), 0)]
    if n == 4:
        return [(i/sqrt(8), j/sqrt(8), k/sqrt(8))
                for i, j, k in product([1, -1], repeat=3) if i*j*k == 1]
    if n == 6:
        return [v for v in product([0., -1/sqrt(2), 1/sqrt(2)], repeat=3)
                if sum(x != 0 for x in v) == 1]
    if n == 8:
        return list(product([-.5, .5], repeat=3))
    shape = {12: (3, 2, 2), 18: (3, 3, 2), 36: (3, 3, 4)}[n]
    return product(*([i - (w-1)*.5 for i in range(w)] for w in shape))


def mixture_cases():
    mixture = [2]*60 + [3]*44 + [4]*30 + [6]*20 + [8]*15 + [18]*7 + [36]*4
    for m, (model, _, _) in enumerate(MODELS):
        suffix = Path(model).name
        for n in (12, 18, 36):
            yield f"cloud_{suffix}_{n}", m, [n]*(648//n), False
        for shuffle in (False, True):
            yield f"blend_{suffix}_{'r' if shuffle else 'g'}", m, mixture, shuffle


def generate(key, m, sizes, shuffle=None):
    model, symbols, spacing = MODELS[m]
    if shuffle is None:
        n = sizes
        grid, pitch, offset, noise = GRIDS[n], 20, (8, 10, 9), .02
        rng = Random(4232 + m*325 + n)
        sizes = [n] * (grid[0]*grid[1]*grid[2])
        shuffle = (m + n) % 2
        symbols = symbols[:n]
    else:
        grid, pitch, offset, noise = (6, 6, (len(sizes)+35)//36), 24., (12.,)*3, .015
        rng = Random(8823 + m*143 + len(sizes))
    points = []
    for (i, j, k), n in zip(product(*(range(v) for v in grid)), sizes):
        theta, phi = rng.random()*2*pi, rng.random()*2*pi
        center = [pitch*t + o for t, o in zip((i, j, k), offset)]
        for index, (x, y, z) in enumerate(molecule(n)):
            x, y = x*cos(theta) - y*sin(theta), x*sin(theta) + y*cos(theta)
            y, z = y*cos(phi) - z*sin(phi), y*sin(phi) + z*cos(phi)
            symbol = symbols[(i + j + k + index) % len(symbols)]
            p = [a + u*spacing + rng.uniform(-noise, noise) for a, u in zip(center, (x, y, z))]
            points.append([symbol, *p])
    if shuffle:
        rng.shuffle(points)
    assert len(points) == sum(sizes)
    a, b, c = [pitch*i for i in grid]
    save(key, Path("assets")/model, f"{a} 0 0 0 {b} 0 0 0 {c}", points)


def translate(frame):
    source = Path("assets/models/orthorhombic/Ar_500.xyz")
    lines = source.read_text().splitlines()
    points = []
    for row in lines[2:]:
        el, *xyz = row.split()
        points.append(" ".join([el] + [f"{float(x)+16.:.15g}" for x in xyz[:3]]))
    for name, cell, amount in shift_cases():
        h = " ".join(map(str, CELLS[cell]))
        header = f'Lattice="{h}" Properties=species:S:1:pos:R:3 pbc="T T T"'
        frame.write_text("\n".join([str(len(points)), header, *points]) + "\n")
        save_frame(Path("assets/models/dilute")/(name + ".xyz"), move(frame, amount, 1).encode())


if __name__ == "__main__":
    for job in [*motif_cases(), *mixture_cases()]:
        generate(*job)
    with TemporaryDirectory() as work:
        translate(Path(work)/"template.xyz")
