"""Interleave per-operation costs with the same samples and CPU budget."""
import argparse
import csv
from math import isclose
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('libraries', nargs='+', type=Path)
    parser.add_argument('--cpus', required=True)
    parser.add_argument('--workers', type=int, nargs='+', default=[1, 4])
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--backend', nargs='+', default=['portable', 'avx512'],
                        choices=['portable', 'avx512', 'cuda'])
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--images', action='store_true',
                        help='test independent lattice translations in two additional clouds')
    parser.add_argument('--shuffle-seed', type=int, help='randomize build order within each trial')
    parser.add_argument('--drivers', action='store_true',
                        help='paths are prebuilt timing executables (required with CUDA)')
    parser.add_argument('--devices', default='0', help='CUDA ordinal or list, e.g. 0,1')
    args = parser.parse_args()
    if 'cuda' in args.backend and not args.drivers:
        parser.error('CUDA requires --drivers and executables from tools/cuda-driver.sh')
    rng = Random(args.shuffle_seed) if args.shuffle_seed is not None else None
    raw = args.raw.open('x') if args.raw else None
    if raw:
        log = csv.writer(raw, lineterminator='\n')
        log.writerow('shape atoms backend workers trial build action us checksum attempts'.split())
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['shape', 'atoms', 'backend', 'workers', 'samples', 'action', 'build',
                     'median_us', 'mad_us', 'paired_speedup'])
    cpus = list(map(int, args.cpus.split(',')))
    if args.backend == ['cuda']:
        args.workers = [1]
    assert max(args.workers) <= len(set(cpus))
    with tempfile.TemporaryDirectory() as work:
        if args.drivers:
            binaries = [p.resolve() for p in args.libraries]
        else:
            binaries = [Path(work) / f'bench{i}' for i in range(len(args.libraries))]
            for lib, binary in zip(args.libraries, binaries):
                subprocess.run(['rustc', '--edition=2024', '-O', '--extern', f'rusty_md={lib}',
                                'tools/spatial_bench.rs', '-o', binary], check=True)
        cases = [('compact', 73, 600), ('tilted', 513, 90), ('compact', 2049, 25)]
        if args.images:
            cases = [('compact-images', 127, 100), ('tilted-images', 391, 30)]
        for shape, atoms, samples in cases:
            for kind in args.backend:
                backend = f'cuda:{args.devices}' if kind == 'cuda' else kind
                for workers in ([1] if kind == 'cuda' else args.workers):
                    os.sched_setaffinity(0, set(cpus[:workers]))
                    times, checks = {}, {}
                    for trial in range(-1, args.repeats):
                        order = list(range(len(binaries)))
                        if rng:
                            rng.shuffle(order)
                        elif not trial % 2:
                            order.reverse()
                        for i in order:
                            cmd = [binaries[i], backend, str(workers), str(atoms), str(samples), shape]
                            output = subprocess.check_output(cmd, text=True)
                            for row in output.splitlines():
                                name, cost, checksum, attempts = row.split()
                                value = float(checksum)
                                ref, draws = checks.setdefault(name, (value, attempts))
                                if not isclose(value, ref, rel_tol=5e-13) or draws != attempts:
                                    raise ValueError(f'{cmd} {name} changed results or attempts')
                                if trial >= 0:
                                    times.setdefault(name, [[] for _ in binaries])[i].append(float(cost))
                                    if raw:
                                        log.writerow([shape, atoms, backend, workers, trial, i, name,
                                                      cost, checksum, attempts])
                    for name, results in times.items():
                        for i, series in enumerate(results):
                            med = median(series)
                            writer.writerow([shape, atoms, backend, workers, samples, name, i, med,
                                             round(median(abs(x-med) for x in series), 7),
                                             round(median(a/b for a, b in zip(results[0], series)), 2)])
                    sys.stdout.flush()
    if raw:
        raw.close()


if __name__ == '__main__':
    main()
