"""Measure and verify a single Fe-C window using the private nucleation corpus.

The optional study lives next to the repository's private assets. Reuse its
reference implementation of the placement stream and its archived state
hashes, including all rejected position draws. This module is only imported
for the two growth cases.
"""
import csv
from dataclasses import dataclass
import hashlib
from itertools import chain
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

from protocol_bench import cli_args

STUDY = Path(__file__).resolve().parents[1] / "studies/nucleation"
if not all((STUDY / path).is_file() for path in ("run.py", "validate.py", "results/states.csv")):
    raise SystemExit("Growth timing requires the separate nucleation study and its archived states. "
                     "For a self-contained moving region example, run examples/regions.rmd.")
sys.path.insert(0, str(STUDY))
from run import FIELDS, MODEL, digest, pin, protocol
from validate import check_event, frames, near


@dataclass(frozen=True)
class Window:
    label: str
    iron: int
    carbon: int
    source: Path
    inputs: tuple[Path, Path]
    steps: int
    warm: int


def windows(root, models, states, stage, only=None):
    warm, steps = {"sweep": (500, 1500), "confirm": (1000, 5000), "finalists": (5000, 205000),
                   "measure": (5000, 205000)}[stage]
    with (STUDY / "results/states.csv").open() as f:
        archived = {(int(r["iron"]), int(r["carbon"])): r["sha256"]
                    for r in csv.DictReader(f)}
    model = models / "FeC_set_5/nep.txt"
    assert digest(model) == MODEL
    for iron, carbon, label in [(55, 0, "Fe55-early"), (147, 499, "Fe147-late")]:
        if only and label not in only:
            continue
        directory = root / label
        directory.mkdir()
        state = states / f"Fe{iron}" / f"step-{100000 * carbon}.xyz"
        assert digest(state) == archived[iron, carbon]
        os.symlink(state.resolve(), directory / "start.xyz")
        os.symlink(model.resolve(), directory / "nep.txt")
        source = directory / "run.rmd"
        body = protocol("production").replace("run 100 ns", f"run {steps} steps")
        source.write_text(body.replace("every 5000 steps", f"every {warm} steps"))
        yield Window(label, iron, carbon, source, (state, model), steps, warm)


def verify(case, directory, table):
    iron, carbon = case.iron, case.carbon
    [(origin, first)] = frames(directory / "start.xyz", iron)
    assert origin == carbon * 100000 and len(first) == iron + carbon
    edits = case.steps // 100000
    events = (directory / "events.txt").read_text().splitlines() if edits else []
    assert len(events) == edits
    attempts = []
    trajectory = chain(frames(directory / "initial.xyz", iron),
                       frames(directory / "trajectory.xyz", iron))
    assert len(table) == case.steps // case.warm + 1
    for i, ((step, atoms), row) in enumerate(zip(trajectory, table, strict=True)):
        k = step // 100000
        assert step == i * case.warm == row["step"] and row["time_fs"] == 2 * step
        assert row["dt_fs"] == 2 and row["skin_A"] == 1 and row["target"] == 1500
        assert row["atoms"] == len(atoms) == iron + carbon + k
        assert row["fe_count"] == iron and row["c_count"] == carbon + k
        assert row["forces"] == 1 + step + k and row["edits"] == k
        assert row["temperature"] > 0 and all(map(math.isfinite, row.values()))
        center = atoms[:iron, :3].mean(axis=0)
        rg = np.sqrt(np.mean(np.sum((atoms[:iron, :3] - center)**2, axis=1)))
        radius = 0.5 * math.sqrt(5 / 3) * rg
        for axis, ref in zip("xyz", center, strict=True):
            near(row["c" + axis], ref)
        near(row["rg"], rg)
        near(row["radius"], radius)
        if step == 0:
            assert np.array_equal(atoms, first)
        elif step % 100000 == 0:
            event = check_event(events[k - 1].split(), k, row, atoms, iron,
                                center, radius, existing=carbon)
            attempts.append(event["attempts"])
    return attempts


def measure(case, binary, backend, cpus, name):
    directory = case.source.parent
    files = ["diagnostics.txt", "initial.xyz", "trajectory.xyz", "events.txt"]
    for file in files:
        (directory / file).unlink(missing_ok=True)
    cmd = [binary, *cli_args(backend, str(len(cpus))), case.source.name]
    data, times = [], []
    start = time.perf_counter_ns()
    with subprocess.Popen(cmd, cwd=directory, stdout=subprocess.PIPE) as child:
        for line in child.stdout:
            times.append(time.perf_counter_ns() - start)
            if len(times) == 1 and not backend.startswith("cuda:"):
                pin(child.pid, cpus)
            data.append(line)
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, cmd)
    stop = time.perf_counter_ns() - start
    (directory / "diagnostics.txt").write_bytes(b"".join(data))
    table = [dict(zip(FIELDS, map(float, line.split()), strict=True)) for line in data]
    attempts = verify(case, directory, table)
    assert all(t1 < t2 for t1, t2 in zip(times, times[1:]))
    stamp = hashlib.sha256()
    size = 0
    if name:
        dest = directory / "samples" / name
        dest.mkdir(parents=True)
        (dest / "elapsed-ns.txt").write_text("".join(f"{t}\n" for t in times))
    for file in files:
        path = directory / file
        if not attempts and not path.exists():
            assert file == "events.txt"
            continue
        stamp.update(path.read_bytes())
        size += path.stat().st_size
        if name:
            shutil.copyfile(path, dest / file)
    return dict(steps=case.steps, dt_fs=2., atoms=case.iron + case.carbon, wall_s=stop * 1e-9,
                setup_us=times[0] * .001, warmup=case.warm, interval_s=(times[-1] - times[1]) * 1e-9,
                builds=int(table[-1]["builds"]), forces=int(table[-1]["forces"]),
                edits=int(table[-1]["edits"]),
                rebuilds=int(table[-1]["builds"] - table[1]["builds"]), output_bytes=size,
                final_kinetic=table[-1]["kinetic"], insertions=len(attempts), deletions=0,
                attempts=",".join(map(str, attempts)), output_sha256=stamp.hexdigest())
