"""Supplementary checks with eight NEP4 fits from the pinned nep-data tree.

Use from the repository root. See extra_models.py for provenance and the
download policy. All coordinates here are illustrative benchmarks.
The isolated motifs intentionally give the models
environments outside their normal domain. Do not infer material properties.
"""
import argparse
from itertools import product
from math import cos, pi, sin, sqrt
from random import Random

from cluster_gas import save
from extra_models import load_fit


# The first geometry for a fit also stores the weights for the generator.
FITS = {
    "bent_HfO2": ("2023_Zhang_HfO2",
                  "bc341981f74632859b461a6c8fd9bd6b30aa1747f7750ac10fb66eb969ff3d65"),
    "water": ("2025_Xu_NEP-MB-pol",
              "70b5fa54c185bc75f0ae9cea408f7db77d5d021069c48b77966fc9a7d84eb4aa"),
    "hydroxides": ("2025_Li_ICOF-10n-M",
                   "0fca1dfeb1c48c138dc9b2c0a62f980f6fdd4fe14ac2ff96acdd54ab105ccb72"),
    "flake_BN": ("2025_Liang_Gr_Hbn",
                 "cce00ea8e9d893fb0d3248d7cd2b20ba57752a811264ce859cab173aa80d22ab"),
    "tetra_PdCuNiP": ("2023_Zhao_PdCuNiP",
                      "aec2bc972783f58e523c90574a96ebaad6b37a29bc3853e16099d4d43af96ad8"),
    "silica": ("2023_Liang_SiO2",
               "8d9e129686f0f0d6d314b7fe4d33c32805c9a5f8750b57f11589feee758c6f5b"),
    "bipyramid_Al2O3": ("2025_Yang_Al2O3_ZrO2/Al2O3",
                       "f6f39a9648fd82d9667d40911e703545fee7ab167653d1df7997641d78d0d1b3"),
    "slab_ZrO2": ("2025_Yang_Al2O3_ZrO2/ZrO2",
                  "ca036257431b01d01e1a24829678446ce3b7c3f560f76b8dbafb4f4fba0f146a"),
}


def diagonal(sides):
    a, b, c = sides
    return f"{a} 0 0 0 {b} 0 0 0 {c}"


def motifs(rng, name, model, shape, *templates):
    """Place finite clusters with varied orientations and ordering in vacuum."""
    atoms = []
    for index, cell in enumerate(product(*map(range, shape))):
        theta, phi = (rng.uniform(-pi, pi) for _ in range(2))
        center = [20*i + 10 + rng.uniform(-0.2, 0.2) for i in cell]
        for species, x, y, z in templates[index % len(templates)]:
            x, y = x*cos(theta) - y*sin(theta), x*sin(theta) + y*cos(theta)
            y, z = y*cos(phi) - z*sin(phi), y*sin(phi) + z*cos(phi)
            atoms.append((species, *(p+v+rng.uniform(-0.005, 0.005)
                                     for p, v in zip(center, (x, y, z), strict=True))))
    rng.shuffle(atoms)
    save(name, model, diagonal(20*n for n in shape), atoms)


def ring(symbols, radius, z=0.):
    return [(s, radius*cos(a), radius*sin(a), z)
            for i, s in enumerate(symbols) for a in [2*pi*i/len(symbols)]]


def bent(a, b, length, angle):
    half = angle*pi/360
    return [(a, 0., 0., 0.)] + [(b, length*cos(half), k*length*sin(half), 0.) for k in (-1, 1)]


def crystal(rng, name, model, side, dims, elements, *, oxide=False, vacuum=0.):
    # Conventional FCC sites. Fluorite has additional O at all tetrahedral sites.
    atoms = []
    basis = [(x/2, y/2, z/2, None) for x, y, z in product(range(2), repeat=3)
             if (x+y+z) % 2 == 0]
    if oxide:
        basis.extend((*r, "O") for r in product((0.25, 0.75), repeat=3))
    for cell in product(*map(range, dims)):
        for x, y, z, s in basis:
            point = [side*(i+v)+rng.uniform(-0.025, 0.025)
                     for i, v in zip(cell, (x, y, z), strict=True)]
            point[2] += vacuum/2
            atoms.append((s or rng.choice(elements), *point))
    a, b, c = [n*side for n in dims]
    save(name, model, diagonal((a, b, c+vacuum)), atoms)


def generate():
    rng = Random(337102)
    model = {name: load_fit(name, folder, digest) for name, (folder, digest) in FITS.items()}
    oxide = model["bent_HfO2"]
    motifs(rng, "bent_HfO2", oxide, (7, 5, 5), bent("Hf", "O", 1.94, 110.))
    crystal(rng, "fluorite_HfO2", oxide, 5.12, (4, 4, 4), ["Hf"], oxide=True)
    crystal(rng, "slab_ZrO2", model["slab_ZrO2"], 5.1, (4, 5, 2), ["Zr"],
            oxide=True, vacuum=22.)
    motifs(rng, "water", model["water"], (9, 8, 6), bent("O", "H", 0.958, 104.5))

    alkali = model["hydroxides"]
    motifs(rng, "hydroxides", alkali, (5, 4, 4),
           [("O", 0., 0., 0.), ("H", 0.975, 0., 0.), ("Li", -1.96, 0.05, 0.)],
           [("O", 0., 0., 0.), ("H", 0.975, 0., 0.), ("Na", -2.29, -0.02, 0.)])
    ions = [("Li", -0.2, 0., -1.71), ("Na", 0.2, 0., 1.99)]
    motifs(rng, "mixed_anions", alkali, (5, 5, 5),
           ring("OOO", 1.29) + [("C", 0., 0., 0.)] + ions,
           ring("OOO", 1.38) + [("B", 0., 0., 0.), ("H", 2.35, 0., 0.)] + ions)
    # A finite flake of fused hexagons in the plane.
    for name, pair, side, shape in [("flake_BN", "BN", 1.45, (4, 5, 3)),
                                    ("flake_C", "CC", 1.42, (4, 4, 4))]:
        core = ring(pair*3, side)
        cap = [(s, x+side*1.5, y+side*sqrt(3)/2, z)
               for i, (s, x, y, z) in enumerate(core) if i not in (3, 4)]
        motifs(rng, name, model["flake_BN"], shape, core+cap)

    alloy = model["tetra_PdCuNiP"]
    sites = [(i, j, k) for i, j, k in product((-1, 1), repeat=3) if i*j*k == 1]
    tetra = [(s, *(u*2.52/sqrt(8) for u in v))
             for s, v in zip(["Cu", "Ni", "P", "Pd"], sites, strict=True)]
    motifs(rng, "tetra_PdCuNiP", alloy, (6, 6, 4), tetra)
    crystal(rng, "alloy_PdCuNiP", alloy, 3.78, (6, 5, 6),
            ["Pd"]*4 + ["Cu"]*3 + ["Ni", "P", "P"])
    # Disconnected edge-sharing pairs of SiO4 tetrahedra.
    d = 1.64/sqrt(3)
    silica = [("Si", s*2*d, 0., 0.) for s in (-1, 1)]
    silica += [("O", 0., v*d, v*d) for v in (-1, 1)]
    silica += [("O", s*3*d, v*d, -v*d) for s, v in product((-1, 1), repeat=2)]
    motifs(rng, "silica", model["silica"], (6, 3, 5), silica)
    bp = ring("OOO", 1.39) + [("Al", 0., 0., v*1.18) for v in (-1, 1)]
    motifs(rng, "bipyramid_Al2O3", model["bipyramid_Al2O3"], (6, 5, 6), bp)


def sheets():
    """Periodic counterpart of the isolated C and BN motifs, with one mixed stack."""
    model = load_fit("flake_BN", *FITS["flake_BN"])
    for name, ny, distance, layers in [
        ("sheet_C", 16, 1.42, [("CC", 20., 0)]),
        ("sheet_BN", 15, 1.45, [("BN", 20., 0)]),
        ("sheet_stack", 15, (1.42 + 1.45)/2, [("BN", 18.3, 0), ("CC", 21.7, 1)]),
    ]:
        nx = 20
        a = sqrt(3)*distance
        cell = f"{nx*a} 0 0 {ny*a/2} {ny*1.5*distance} 0 0 0 40"
        atoms = [(species, a*(i+j/2), distance*(1.5*j+shift+site), z)
                 for basis, z, shift in layers
                 for i, j in product(range(nx), range(ny))
                 for site, species in enumerate(basis)]
        save(name, model, cell, atoms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheets", action="store_true",
                        help="generate only the three periodic Gr/hBN systems")
    if parser.parse_args().sheets:
        sheets()
    else:
        generate()
