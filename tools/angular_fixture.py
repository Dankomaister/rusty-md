"""Generate a small NEP4 stress case. These synthetic weights have no physical meaning."""
from pathlib import Path
from random import Random

rng = Random(9348)
types, radial, angular, width = 4, 4, 3, 11
dim = radial + (8 + 6) * angular
ann = types * width * (dim + 2) + 1
coefficients = types * types * (radial * 6 + angular * 5)
with Path("tests/fixtures/angular/nep.txt").open("w") as out:
    print("nep4_zbl 4 O Y Si C", file=out)
    print("zbl 0.9 1.7", file=out)
    print("cutoff 5.3 4.4 6 4.9 5.6 3.9 4.1 3.1 1 1", file=out)
    print("n_max 3 2", file=out)
    print("basis_size 5 4", file=out)
    print("l_max 8 2 1 1 1 1 1", file=out)
    print("ANN 11 0", file=out)
    for _ in range(ann + coefficients):
        print(f"{rng.uniform(-0.45, 0.45):.12g}", file=out)
    for _ in range(dim):
        print(f"{rng.uniform(0.5, 1.5):.12g}", file=out)
