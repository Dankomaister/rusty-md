"""Interleave isolated measurement timings against two offline release libraries."""
import argparse
from contextlib import nullcontext
import csv
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--backends', nargs='+', default=['portable', 'avx512'],
                        choices=['portable', 'avx512', 'cuda'])
    parser.add_argument('--raw', type=Path, help='save individual timings and readings')
    parser.add_argument('--drivers', action='store_true',
                        help='paths are prebuilt timing executables (required with CUDA)')
    parser.add_argument('--devices', default='0', help='CUDA ordinal or list, e.g. 0,1')
    parser.add_argument('--supplied', action='store_true',
                        help='use identical input velocities across changes to seeded initialization')
    args = parser.parse_args()
    if 'cuda' in args.backends and not args.drivers:
        parser.error('CUDA requires --drivers and executables from tools/cuda-driver.sh')
    if args.repeats < 1:
        parser.error('use a positive repeat count')
    with args.raw.open('x') if args.raw else nullcontext() as output:
        compare(args, output)


def compare(args, output):
    raw = csv.writer(output, lineterminator='\n') if output else None
    if raw:
        raw.writerow(['backend', 'atoms', 'analysis', 'samples', 'trial', 'build', 'us', 'reading'])
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['backend', 'atoms', 'analysis', 'samples', 'baseline_us', 'new_us',
                     'mad_us', 'paired_speedup'])
    with tempfile.TemporaryDirectory() as work:
        if args.drivers:
            binaries = [p.resolve() for p in [args.old, args.new]]
        else:
            binaries = [Path(work) / label for label in ('old', 'new')]
            for path, binary in zip([args.old, args.new], binaries):
                subprocess.run(['rustc', '--edition=2024', '-O', '--extern',
                                f'rusty_md={path}', 'tools/observable_bench.rs', '-o', binary], check=True)
        for kind in args.backends:
            backend = f'cuda:{args.devices}' if kind == 'cuda' else kind
            for atoms in (9, 108, 913, 4099):
                samples = max(250, 1_000_000 // atoms)
                times = {}
                reference = {}
                for repeat in range(-1, args.repeats):
                    for i in ((0, 1) if repeat % 2 else (1, 0)):
                        command = [binaries[i], backend, str(atoms), str(samples)]
                        if args.supplied:
                            command.append('supplied')
                        result = subprocess.check_output(command, text=True)
                        readings = [row.split() for row in result.splitlines()]
                        if [row[0] for row in readings] != ['msd', 'diffusion', 'viscosity']:
                            raise ValueError(f'{backend} {atoms} unexpected measurements')
                        for name, duration, reading in readings:
                            us, value = float(duration), float(reading)
                            if not (us > 0 and isfinite(us) and isfinite(value)):
                                raise ValueError(f'{backend} {atoms} {name} invalid timing or reading')
                            if not isclose(reference.setdefault(name, value), value, rel_tol=5e-12):
                                raise ValueError(f'{backend} {atoms} {name} reading changed')
                            if repeat >= 0:
                                times.setdefault(name, ([], []))[i].append(us)
                                if raw:
                                    raw.writerow([backend, atoms, name, samples, repeat, i, us, value])
                for name, (old, new) in times.items():
                    med = median(new)
                    writer.writerow([backend, atoms, name, samples, median(old), med,
                                     round(median(abs(x-med) for x in new), 7),
                                     round(median(a/b for a, b in zip(old, new)), 2)])
                sys.stdout.flush()


if __name__ == '__main__':
    main()
