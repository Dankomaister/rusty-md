"""Assemble the pinned release PTX once, before linking the CUDA clients.

This optional Linux build keeps the original module, adds a target-specific
cubin with the pinned OXIDEART layout, and links fresh programs. cuda-host
selects the cubin first. Only the copies in the new directory gain a cubin.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

from check_cuda_binary import bundle, ptx_payload


ROOT = Path(__file__).resolve().parents[1]


def add_cubin(section, cubin):
    """Extend one standalone .oxart section from the pinned compiler.

    See oxide-artifacts::build_artifact_blob at the locked revision.
    The two record tables precede aligned payloads and symbol strings.
    Offsets are relative to the start of this one bundle. Preserve all
    compile policy bits and entry metadata, including non-kernel symbols.
    """
    ptx, record, entries = bundle(section)
    if (not section.startswith(b"OXIDEART") or len(section) != struct.unpack_from("<I", section, 12)[0]
            or not cubin.startswith(b"\x7fELF")):
        raise ValueError("expected one complete artifact section and an ELF cubin")
    data, length, name, size = struct.unpack_from("<IIIH", section, record + 4)
    if (name != record + 24 * (entries + 1) or name + size > data
            or section[name:name + size] != b"rusty_md.ptx" or data % 8):
        raise ValueError("unexpected PTX name or alignment")
    symbols = (data + length + 7) & ~7
    second = record + 24
    out = bytearray(section[:second] + bytes(24) + section[second:symbols])
    struct.pack_into("<H", out, 20, 2)
    struct.pack_into("<III", out, record + 4, data + 24, length, name + 24)

    def append(blob):
        pos = len(out)
        out.extend(blob)
        out.extend(bytes(-len(out) % 8))
        return pos

    filename = b"rusty_md.cubin"
    label = append(filename)
    code = append(cubin)
    struct.pack_into("<H2xIIIH", out, second, 0x200, code, len(cubin), label, len(filename))
    shift = len(out) - symbols
    for i in range(entries):
        field = second + 24 * (i + 1) + 12
        pos, size = struct.unpack_from("<IH", out, field)
        if pos < symbols or pos + size > len(section):
            raise ValueError("unexpected entry name location")
        struct.pack_into("<I", out, field, pos + shift)
    out.extend(section[symbols:])
    struct.pack_into("<I", out, 12, len(out))
    if ptx_payload(out, cubin) != ptx:
        raise ValueError("original PTX changed during assembly")
    return out


def library(release, dest, image, cubin):
    # Only the compiler's relocatable artifact object changes, before
    # final linking. Never update a section in a linked executable.
    name = "librusty_md.rlib"
    archive = dest / name
    shutil.copyfile(release / name, archive)
    members = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
    objects = [s for s in members if s.endswith(".embed.o")]
    if len(objects) != 1 or not re.fullmatch(r"rusty_md\.[\w.]+\.embed\.o", objects[0]):
        raise ValueError("expected one CUDA artifact object in the library")
    member = objects[0]
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        obj = folder / member
        obj.write_bytes(subprocess.check_output(["ar", "p", archive, member]))
        art = folder / "module.oxart"
        subprocess.run(["objcopy", "--dump-section", f".oxart={art}", obj, folder / "copy.o"],
                       check=True)
        section = art.read_bytes()
        if ptx_payload(section) != image:
            raise ValueError("PTX mismatch between release program and release library")
        art.write_bytes(add_cubin(section, cubin))
        subprocess.run(["objcopy", "--update-section", f".oxart={art}", obj], check=True)
        subprocess.run(["ar", "rsD", archive, obj], check=True)
    (dest / "deps").symlink_to(release / "deps", target_is_directory=True)


def package(release, dest, arch, assembler):
    import tomllib

    if not re.fullmatch(r"sm_\d+[af]?", arch):
        raise ValueError("supply a CUDA target such as sm_89")
    if not assembler.is_file():
        raise FileNotFoundError(f"{assembler} is missing, check CUDA_TOOLKIT_PATH")
    dest.mkdir(parents=True)
    ptx = dest / "rusty_md.ptx"
    cubin = dest / "rusty_md.cubin"
    audit = [sys.executable, "-B", ROOT / "tools/check_cuda_binary.py", "--arch", arch]
    subprocess.run([*audit, "--extract", ptx, release / "rusty-md", release / "rmd-bench"],
                   check=True)
    subprocess.run([assembler, "--version"], check=True)
    with (dest / "ptxas.log").open("x") as log:
        # Match cargo-oxide --no-fmad even if a future PTX instruction
        # omits its rounding modifier. Explicit fused operations stay fused.
        subprocess.run([assembler, "-v", "--fmad=false", "-arch=" + arch, "-o", cubin, ptx],
                       stderr=log, check=True)
    library(release, dest, ptx.read_bytes(), cubin.read_bytes())
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    (dest / "examples").mkdir()
    clients = [("src/main.rs", dest / "rusty-md"), ("tools/bench.rs", dest / "rmd-bench")]
    clients.extend((f"examples/{name}.rs", dest / "examples" / name)
                   for name in ("argon", "nep", "continuity", "feedback"))
    for source, output in clients:
        subprocess.run([ROOT / "tools/cuda-driver.sh", source, output, dest],
                       env=dict(os.environ, CARGO_PKG_VERSION=version), check=True)
    binaries = [path for _, path in clients]
    subprocess.run([*audit, "--cubin", cubin, *binaries], check=True)
    with (dest / "sha256sums").open("x") as out:
        for path in [ptx, cubin, dest / "librusty_md.rlib", *binaries]:
            print(sha256(path.read_bytes()).hexdigest(), path.relative_to(dest), sep="  ", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for this architecture")
    parser.add_argument("--arch", required=True, help="native target, such as sm_89")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output directory")
    if not re.fullmatch(r"sm_\d+[af]?", args.arch):
        parser.error("supply a CUDA target such as sm_89")
    kit = Path(os.environ.get("CUDA_TOOLKIT_PATH", os.environ.get("CUDA_HOME", "/usr/local/cuda")))
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target/cuda")).resolve()
    env = dict(os.environ, CARGO_TARGET_DIR=str(target), CUDA_OXIDE_DEVICE_ARCH=args.arch)
    subprocess.run([ROOT / "tools/cuda-oxide.sh", "build", "--release"], env=env, check=True)
    package(target / "release", args.out.resolve(), args.arch, kit.resolve() / "bin/ptxas")


if __name__ == "__main__":
    main()
