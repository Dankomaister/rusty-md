"""Generate shuffled NEP inputs for study.py's mixed suite.

Use the supplied FeC set 5, NiBN and FeCH and the optional GaAs crystal
from extra_models.py. Only the order of the atoms changes. Benchmark
thermalization will then assign the same seed in the new order.
"""
from pathlib import Path
from random import Random
import shutil


def generate(source):
    n, header, *atoms = (source / "model.xyz").read_text().splitlines()
    if len(atoms) != int(n):
        raise ValueError(f"{source} must contain exactly one complete frame")
    Random(147273).shuffle(atoms)
    directory = Path("assets/extra", "mix_" + source.name)
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "nep.txt", directory / "nep.txt")
    (directory / "model.xyz").write_text("\n".join([n, header, *atoms]) + "\n")


if __name__ == "__main__":
    for model in ["nep/FeC_set_5", "nep/NiBN", "nep/FeCH", "extra/GaAs"]:
        generate(Path("assets", model))
