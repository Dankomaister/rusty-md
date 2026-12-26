"""Optional benchmark inputs, separate from the offline build and test corpus.

Run from the repository root. Download only the indicated NEP4 weights from
https://gitlab.com/brucefan1983/nep-data (see that project's README for the
individual publications). The distorted conventional cells are generated
locally, with illustrative lengths in Å. They are performance workloads.
"""
import argparse
import hashlib
from itertools import product
import os
from pathlib import Path
from random import Random
import subprocess
from urllib.request import urlopen


REVISION = "face5eed17366eb366cd507714adc48142da5d21"
ROOT = Path("assets/extra")
REF = Path("target/reference/extra")
# Name, upstream directory, SHA-256, conventional cell, species and spacing.
MODELS = [
    ("Si", "2024_Wu_C_Si_GaAs_PbTe/Si",
     "6ea495f9725cea638cf11fb80a8045ea93251de807636777d28ce41187d48f54",
     "diamond", ("Si", "Si"), 5.43),
    ("SiNW", "2025_Xu_NEP-SiNWs",
     "0ec3506fb2efcaaccf3c3f8ccc5d711304f3dedccdf93ede5af645e0544851ab",
     "diamond", ("Si", "Si"), 5.43),
    ("GaAs", "2024_Wu_C_Si_GaAs_PbTe/GaAs/01-NEP/train",
     "5767ed67874e0c0c50caf08cb43e40a48fe988acdf146ef018b237d551db9f00",
     "zincblende", ("Ga", "As"), 5.65),
    ("PbTe", "2024_Wu_C_Si_GaAs_PbTe/PbTe",
     "5e42d9e3f936ba5095d6e55c57bbe56423f1c737ee57fd84a0df3003b6f4635b",
     "rocksalt", ("Pb", "Te"), 6.46),
    ("LiH", "2024_Ying_LiH",
     "a946f431d73cd3d8f10d8b0c28c1741ccaab690988801c738132208625a2aa52",
     "rocksalt", ("Li", "H"), 4.08),
    ("Diamond", "2024_Fan_C_GAP2020",
     "add6b3f64fdd3cecebb3aae511816fe4183e4c4a22b058f108f3f0ea1c531623",
     "diamond", ("C", "C"), 3.566),
]


def crystal(structure, symbols, a):
    """3 × 3 × 3 conventional cells, grouped by sublattice."""
    rng = Random(762314)
    size = 3 * a
    lattice = f"{size} 0 0 0 {size} 0 0 0 {size}"
    lines = ["216", f'Lattice="{lattice}" Properties=species:S:1:pos:R:3']
    offset = 0.5 if structure == "rocksalt" else 0.25
    for sub, symbol in enumerate(symbols):
        for cell in product(range(3), repeat=3):
            for site in product(range(2), repeat=3):
                if sum(site) % 2:
                    continue
                xyz = [
                    a * (c + 0.5 * s + sub * offset) + rng.uniform(-0.02, 0.02)
                    for c, s in zip(cell, site)
                ]
                lines.append(symbol + " " + " ".join(f"{x:.12f}" for x in xyz))
    return ("\n".join(lines) + "\n").encode()


def write_new(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"{path} differs from generated file")
    else:
        path.write_bytes(data)


def load_fit(name, folder, digest):
    """Reuse verified local weights or download and check a single NEP4 file."""
    base = ROOT / name
    base.mkdir(parents=True, exist_ok=True)
    weights = base / "nep.txt"
    url = f"https://gitlab.com/brucefan1983/nep-data/-/raw/{REVISION}/{folder}/nep.txt"
    print(f"{base}  {url}", flush=True)
    if weights.exists():
        data = weights.read_bytes()
    else:
        with urlopen(url, timeout=60) as response:
            data = response.read(1 << 20)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected SHA-256 for {weights}")
    write_new(weights, data)
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true",
                        help="also check with NEP_CPU built by tools/reference.sh")
    args = parser.parse_args()
    for name, folder, digest, cell, species, a in MODELS:
        base = load_fit(name, folder, digest)
        weights, xyz = base / "nep.txt", base / "model.xyz"
        write_new(xyz, crystal(cell, species, a))
        if args.verify:
            REF.mkdir(parents=True, exist_ok=True)
            subprocess.run(["target/reference/nep_reference", weights, xyz,
                            REF / f"{name}.ref"], check=True)
    if args.verify:
        subprocess.run(["cargo", "test", "--offline", "--test", "nep",
                        "independent_nep_cpu_references", "--", "--nocapture"],
                       env=dict(os.environ, RMD_EXTRA_REFERENCES=str(REF)), check=True)


if __name__ == "__main__":
    main()
