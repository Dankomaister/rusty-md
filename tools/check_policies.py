"""Interleave complete LJ trajectories. Compare exact CLI and extended XYZ bytes."""
import argparse
import csv
import hashlib
import itertools
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--devices', default='0', help='CUDA device list')
    parser.add_argument('--repeat', type=int, default=3, help='FCC cells per side')
    parser.add_argument('--backends', nargs='+', default=['portable', 'avx512'])
    args = parser.parse_args()
    binaries = {'old': args.old.resolve(), 'new': args.new.resolve()}
    targets = {'constant': '35 K', 'ramp': f'35 K to 65 K over {args.steps//2} fs',
               'feedback': '(35 + sin(time / 100) + 0.02 * (35 - temperature)) K'}
    cases = list(itertools.product(args.backends, ['nhc', 'svr'], targets))
    checks = {}
    timings = {}
    rng = random.Random(4781)
    xyz = Path(__file__).resolve().parents[1] / 'examples' / 'argon-fcc.xyz'
    with tempfile.TemporaryDirectory() as tmp, args.csv.open('x') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['backend', 'bath', 'policy', 'workers', 'atoms', 'steps',
                         'trial', 'binary', 'wall_us_step', 'sha256'])
        script = Path(tmp) / 'bench.rmd'
        movie = Path(tmp) / 'movie.xyz'
        for trial in range(args.repeats + 1):
            rng.shuffle(cases)
            for backend, bath, policy in cases:
                key = (backend, bath, policy)
                seed = ' seed 7301' if bath == 'svr' else ''
                count = ' '.join([str(args.repeat)] * 3)
                script.write_text(f'''system xyz "{xyz}" repeat {count} temperature 35 K seed 4815
potential lj epsilon 0.01032 eV sigma 3.405 A cutoff 8.5 A
timestep 1 fs
ensemble nvt {bath} temperature {targets[policy]} tau 100 fs{seed}
output print step temperature target_temperature kinetic potential pressure every 40 steps
output xyz to movie.xyz every 250 steps
run {args.steps//3} steps
run {args.steps - args.steps//3} steps
output xyz to movie.xyz
''')
                order = list(binaries)
                rng.shuffle(order)
                for label in order:
                    selection = (['--devices', args.devices] if backend == 'cuda'
                                 else ['--workers', str(args.workers)])
                    cmd = [binaries[label], '--backend', backend, *selection, script]
                    start = perf_counter_ns()
                    report = subprocess.check_output(cmd)
                    cost = (perf_counter_ns() - start) / (1000 * args.steps)
                    digest = hashlib.sha256(report + movie.read_bytes()).hexdigest()
                    movie.unlink()
                    if checks.setdefault(key, digest) != digest:
                        raise ValueError(f'changed trajectory {key} {label}')
                    workers = 1 if backend == 'cuda' else args.workers
                    writer.writerow([*key, workers, args.repeat**3 * 4, args.steps,
                                     trial, label, cost, digest])
                    out.flush()
                    if trial:
                        timings.setdefault((*key, label), []).append(cost)
    for key in sorted(cases):
        old, new = (median(timings[(*key, label)]) for label in binaries)
        print(*key, f'{old:.3f} {new:.3f} us/step, {100 * (new/old - 1):+.1f}%')


if __name__ == '__main__':
    main()
