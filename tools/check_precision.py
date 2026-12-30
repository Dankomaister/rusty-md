"""Independent close-contact checks with a local, pinned NEP_CPU tree.

Run at the repo root. Keep all generated reference sources in target/.
The precision experiment is for NEP4 potential evaluation only.
"""
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

import cuda_selection as gpu

REV = '9bc09df9fb96dc0bf3facad6b34ce02deeaf1ffa'
MODEL = '5767ed67874e0c0c50caf08cb43e40a48fe988acdf146ef018b237d551db9f00'
ROOT = Path('target/reference/precision').resolve()
FILES = ('nep.cpp', 'neighbor_nep.cpp', 'ewald_nep.cpp')


def promote(name, source):
    # Keep double model inputs (std::stod) and the original normalization
    # constants. Accumulate in wider registers, including the XYZ wrapper.
    code = re.sub(r'\bdouble\b', 'Real', source)
    if name == 'nep_reference.cpp':
        # Parsing XYZ directly into long double would change the experiment.
        code = code.replace('std::string name;', 'std::string name; double a,b,c;')
        code = code.replace('x[i] >> x[n+i] >> x[2*n+i]', 'a >> b >> c')
        end = 'throw std::runtime_error("invalid row");'
        code = code.replace(end, end + ' x[i]=a; x[n+i]=b; x[2*n+i]=c;')
        code = code.replace('std::setprecision(17)', 'std::setprecision(23)')
        code = code.replace('n, 0.0)', 'n, 0.0L)').replace('u.end(), 0.0)', 'u.end(), 0.0L)')
        if 'x[i]=a;' not in code or '>> a >> b >> c' not in code:
            raise RuntimeError('XYZ reader has changed')
    names = ('acos', 'tanh', 'cos', 'sin', 'pow', 'log', 'sqrt', 'exp', 'floor', 'fabs', 'abs')
    return ('#include <cmath>\n#include <cfloat>\nusing Real=long double;\n'
            'static_assert(LDBL_MANT_DIG > DBL_MANT_DIG);\n'
            + ''.join(f'using std::{s};\n' for s in names) + code)


def build(tree):
    files = [*FILES, 'nep.h', 'nep_utilities.h', 'neighbor_nep.h', 'ewald_nep.h', 'dftd3para.h']
    src = {s: subprocess.check_output(['git', '-C', tree, 'show', f'{REV}:src/{s}']).decode()
           for s in files}
    src['nep_reference.cpp'] = Path('tools/nep_reference.cpp').read_text()
    for mode in ('stock', 'in_cell', 'extended'):
        d = ROOT / mode
        d.mkdir(exist_ok=True, parents=True)
        for name, text in src.items():
            if mode == 'extended':
                text = promote(name, text)
            if mode == 'in_cell' and name == 'neighbor_nep.cpp':
                anchor = '    applyPbcOne(sx);'
                if text.count(anchor) != 1:
                    raise RuntimeError('unexpected image convention')
                text = text.replace(anchor, '''    if (sx >= 0. && sx <= 1. && sy >= 0. && sy <= 1. &&
        sz >= 0. && sz <= 1.) continue;
''' + anchor)
            (d / name).write_text(text)
        subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17',
                        '-O2' if mode == 'extended' else '-O3', '-ffp-contract=off',
                        'nep_reference.cpp', *FILES, '-o', 'reference'], cwd=d, check=True)


def check(program, fixtures, snapshots=(), devices=None):
    env = os.environ.copy()
    if devices is not None:
        gpu.ordinals(devices)
        env["RMD_CUDA_REQUIRED"] = devices
    model = Path('assets/extra/GaAs/nep.txt')
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL:
        raise RuntimeError('expected GaAs from tools/extra_models.py')
    inputs = [(f'GaAs_{n}', fixtures / f'GaAs_{n}.xyz') for n in range(1, 5)]
    inputs.extend((f'contact_{i}', path) for i, path in enumerate(snapshots, 1))
    for name, path in inputs:
        job = ROOT / 'assets' / 'extra' / name
        job.mkdir(exist_ok=True, parents=True)
        fit = shutil.copyfile(model, job / 'nep.txt')
        xyz = shutil.copyfile(path, job / 'model.xyz')
        print(name, 'input', path, flush=True)
        # The gap check rules out periodic bonds in the original cell.
        # A larger power-of-two cell makes fractional rescaling exact.
        lines = xyz.read_text().splitlines()
        points = [list(map(float, s.split()[1:4])) for s in lines[2:]]
        if (len(points) != int(lines[0]) or not points or
                any(len(p) != 3 or not all(map(math.isfinite, p)) for p in points)):
            raise ValueError("invalid XYZ positions")
        lattice = re.search(r'Lattice="([^"]+)"', lines[1])
        if not lattice:
            raise ValueError("missing XYZ lattice")
        cell = list(map(float, lattice.group(1).split()))
        if len(cell) != 9 or any(x for j, x in enumerate(cell) if j % 4):
            raise ValueError('expected an axis-aligned cell')
        for coords, length in zip(zip(*points), cell[::4], strict=True):
            # The pinned GaAs fit has both cutoffs at 6 Å.
            if not (0 <= min(coords) and max(coords) < 256 and 0 < length <= 256
                    and max(coords) - min(coords) < length - 6):
                raise ValueError('need an isolated cluster inside the padded cell')
        enlarged = job / 'padded.xyz'
        lines[1] = lines[1].replace(lattice.group(0), 'Lattice="256 0 0 0 256 0 0 0 256"')
        enlarged.write_text('\n'.join(lines) + '\n')

        def values(mode, frame):
            out = job / 'values'
            subprocess.run([ROOT / mode / 'reference', fit, frame, out], check=True)
            data = list(map(float, out.read_text().split()))
            if len(data) != 10 + 3 * len(points) or not all(map(math.isfinite, data)):
                raise RuntimeError('invalid reference')
            return data

        reference = values('extended', xyz)
        for mode, frame in [('stock', xyz), ('stock', enlarged), ('in_cell', xyz)]:
            data = values(mode, frame)
            error = max(abs(a - b) / ((1e-8 if i < 10 else 1e-9) + 1e-10 * abs(b))
                        for i, (a, b) in enumerate(zip(data, reference, strict=True)))
            print(name, mode, frame.name, 'peak fraction of tolerance', f'{error:.5g}', flush=True)
            # The stock/original measurement diagnoses reference error.
            if (mode != 'stock' or frame != xyz) and error > 1:
                raise RuntimeError('roundoff control failed')
        for mode in ('in_cell', 'extended'):
            output = subprocess.check_output(
                [program, ROOT / mode / 'reference', '--study', 'extra:' + name,
                 '1x1x1', 'nve:80', '0.6', '1', '0', '0'], cwd=ROOT, env=env, text=True)
            if devices is not None:
                line, = output.splitlines()
                case, backend, count, label, *fields = gpu.fields(line)
                if (case, count, label) != (name, "1", "frames"):
                    raise ValueError(f"unexpected {mode} checker result {line}")
                gpu.require(dict(backend=backend, **dict(x.split("=", 1) for x in fields)), devices)
            print(output, end="", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tree', type=Path, default=Path('target/reference/NEP_CPU'))
    parser.add_argument('--frames', type=Path, default=Path('target/check-frames'))
    parser.add_argument('--devices', default=os.environ.get('RMD_CUDA_REQUIRED'),
                        help='require the selected CUDA ordinals for every reference comparison')
    parser.add_argument('--fixtures', type=Path, default=Path('tests/fixtures/contacts'))
    parser.add_argument('--reuse', action='store_true', help='use existing reference executables')
    parser.add_argument('--inspect', type=Path, nargs='+', default=[],
                        help='also check captured, isolated GaAs XYZ frames with this fit')
    args = parser.parse_args()
    if not args.reuse:
        build(args.tree)
    check(args.frames.resolve(), args.fixtures, args.inspect, args.devices)
