"""Negative controls for the untimed matched-state validator."""
import itertools
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from cuda_contacts import cells, sparse, verify as verify_contacts
from cuda_matrix import Case, cases, kernels, printed, scaled, verify
from cuda_study import trajectories


class MatrixTests(unittest.TestCase):
    def test_scaling_uses_the_timed_supercells_including_edits(self):
        primary = list(trajectories("md"))
        self.assertEqual((len(primary), sum(h for _, h in primary)), (38, 8))
        sizes = {"carbon-4": 864, "carbon-8": 1728, "fec-6": 1302,
                 "nibn-8": 1400, "fech-2": 4836}
        if os.environ.get("RMD_SUPPLIED"):
            assets = Path(__file__).resolve().parents[1] / "assets"
        else:
            # The population check reads just the XYZ count. Supply the
            # untiled counts independently of the expected supercell sizes.
            temp = TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            assets = Path(temp.name)
            for name, count in [("C", 216), ("FeC_set_5", 217), ("NiBN", 175), ("FeCH", 2418)]:
                folder = assets / "nep" / name
                folder.mkdir(parents=True)
                (folder / "model.xyz").write_text(f"{count}\n")
        jobs = list(cases(SimpleNamespace(suite="scaling", assets=assets)))
        self.assertEqual([j.label for j in jobs], list(sizes))
        for case, (trial, held) in zip(jobs, trajectories("scaling"), strict=True):
            self.assertFalse(held)
            self.assertEqual((case.label, case.tile, case.steps), (trial.label, trial.case.tile, 1200))
            stages = [("initial", 0), *(("moving", (1 << i) - 1) for i in range(1, 11)),
                      ("moving", 1200), ("delete", 1200), ("restore", 1200)]
            rows = [dict(stage=s, step=t, comparison=c, atoms=sizes[case.label] - (s == "delete"),
                         u_limit=.01, w_limit=.02, f_limit=.03, violations=0)
                    for s, t in stages for c in ("portable-oracle", "cuda-portable", "cuda-oracle")]
            verify(rows, case)
            rows[-4]["atoms"] += 1
            with self.assertRaisesRegex(ValueError, "population"):
                verify(rows, case)

    def test_packed_contacts_remain_separated_across_periodic_boundaries(self):
        pair = [("C", 42., 5., 1.), ("Si", 49.2, 5., 1.)]
        atoms, = cells([pair] * 128)
        self.assertEqual(len(atoms), 256)
        self.assertEqual([a[0] for a in atoms], ["C", "Si"] * 128)
        for i in range(0, 256, 2):
            self.assertAlmostEqual(atoms[i + 1][1] - atoms[i][1], 7.2)
        self.assertAlmostEqual(atoms[0][1] + 128 - atoms[15][1], 8.8)
        with self.assertRaises(ValueError):
            list(cells([pair] * 129))
        with self.assertRaises(ValueError):
            list(cells([[*pair, ("C", 50., 5., 1.)]] * 128))

    def test_sparse_batches_repeat_then_mix_periodic_groups(self):
        batches = sparse(["C", "Si"])
        frame = next(batches)
        self.assertEqual(frame, next(sparse(["C", "Si"])))
        self.assertEqual(len(frame), 192 * 4)
        for i, cell in enumerate(itertools.product(range(8), range(6), range(4))):
            for j, (element, *point) in enumerate(frame[4*i:4*i+4]):
                self.assertEqual(element, frame[j][0])
                for x, offset, expected in zip(point, cell, frame[j][1:]):
                    self.assertLess(abs(x - 16 * offset), 4.5)
                    self.assertAlmostEqual(x - 16 * offset, expected)
        mixed = next(itertools.islice(batches, 19, None))
        self.assertGreater(len({round(atom[1], 6) for atom in mixed[:96]}), 4)

    def test_require_every_snapshot_and_both_references(self):
        paths = [(Path("a.xyz"), 4), (Path("b.xyz"), 5)]
        rows = [dict(stage=str(i), atoms=n, step=0, comparison=pair, violations=0,
                     u_limit=.01, w_limit=.02, f_limit=.03)
                for i, (_, n) in enumerate(paths, 1)
                for pair in ("portable-oracle", "cuda-portable", "cuda-oracle")]
        verify_contacts(rows, paths)
        for change in (dict(stage="1"), dict(atoms=4), dict(comparison="cuda-portable"),
                       dict(step=1), dict(u_limit=float("nan")), dict(w_limit=1.1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify_contacts([*rows[:-1], {**rows[-1], **change}], paths)

    def test_strain_rescales_the_full_cell_and_all_sites(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "fixture.xyz"
            path.write_text('2\nLattice="1 2 3 6 0 -2 -1 0 1"\nC 4 0 -2\nFe 1 1 1\n')
            actual = scaled(Path(d), "strain", path, .5).read_text().splitlines()
            self.assertEqual(actual[0], "2")
            self.assertIn('Lattice="0.5 1.0 1.5 3.0 0.0 -1.0 -0.5 0.0 0.5"', actual[1])
            self.assertEqual(actual[2:], ["C 2.0 0.0 -1.0", "Fe 0.5 0.5 0.5"])

    def test_check_values_from_live_trajectory_against_independent_evaluator(self):
        row = dict(stage="initial", comparison="cuda-oracle", atoms=50,
                   oracle_U=-100., oracle_peak=10.)
        other = dict(row, stage="delete", atoms=49)
        case = Case("window", None, None, saved=(-100.00025, 10.00035))
        printed(case, [row, other], "mixed")
        self.assertAlmostEqual(row["printed_u_limit"], 5 / 6)
        self.assertGreater(row["printed_peak_limit"], .9)
        self.assertEqual(other["printed_peak_limit"], "")
        with self.assertRaises(ValueError):
            printed(case, [row, other], "fp64")
        for value in [(-100.00031, 10.), (-100., 10.00038), (-100., float("nan"))]:
            with self.assertRaises(ValueError):
                printed(Case("x", None, None, saved=value), [row], "mixed")

    def test_require_the_whole_network_on_every_device(self):
        with TemporaryDirectory() as folder:
            trace = Path(folder) / "trace.csv"

            def check(a, b):
                trace.write_text("kind,device,name\n" + "".join(
                    f"kernel,{d},{k}\n" for d, group in [(1, a), (3, b)] for k in group))
                return kernels(trace, [1, 3])

            full = ["nep_geometry", "nep_network_64", "nep_project_mixed",
                    "nep_backward_mixed", "nep_refine"]
            self.assertEqual(check(full, full), "nep_network_64")
            for width in (64, 128):
                name = f"nep_network_local_{width}"
                local = [full[0], name, full[2], full[-1]]
                self.assertEqual(check(local, local), name)
                for bad in (full, local[:-1], [*local, "nep_backward_mixed"],
                            [*local, "nep_backward_factored"], [*local, "nep_backward_short"]):
                    with self.assertRaises(ValueError):
                        check(local, bad)
                with self.assertRaises(ValueError):
                    wrong = ["nep_geometry_factored", name, "nep_project_factored", full[-1]]
                    check(wrong, wrong)
            batch = [full[0], "nep_batch_64", *full[2:]]
            self.assertEqual(check(batch, batch), "nep_batch_64")
            single = ["nep_geometry_factored", full[1], "nep_project_factored",
                      "nep_backward_factored", "nep_refine"]
            self.assertEqual(check(single, single), "nep_network_64")
            factored = [single[0], "nep_batch_factored_64", *single[2:]]
            self.assertEqual(check(factored, factored), "nep_batch_factored_64")
            for edge in (2, 3):
                wrong = factored.copy()
                wrong[edge] = full[edge]
                with self.assertRaises(ValueError):
                    check(factored, wrong)
            for bad in ([single[0], batch[1], *single[2:]], [batch[0], factored[1], *batch[2:]],
                        [single[0], "nep_neural"]):
                with self.assertRaises(ValueError):
                    check(bad, bad)
            for bad in (batch, single, factored, [*full, "nep_batch_64"],
                        [*full, "nep_batch_factored_64"]):
                with self.assertRaises(ValueError):
                    check(full, bad)
            for name in full:
                for bad in ([k for k in full if k != name], [*full, name]):
                    with self.assertRaises(ValueError):
                        check(full, bad)
            for bad in ([], [*full, "nep_neural"],
                        [full[0], "nep_network_128", *full[2:]], [full[0], "nep_neural"]):
                with self.assertRaises(ValueError):
                    check(full, bad)

    def test_require_all_observations_and_the_fd_control(self):
        case = Case("test", None, None, steps=4, derivatives=True)
        pair = ["portable-oracle", "cuda-portable", "cuda-oracle"]
        stages = [("initial", 0), ("moving", 1), ("moving", 3), ("moving", 4),
                  ("delete", 4), ("restore", 4)]
        checks = [*itertools.product(stages, pair), (stages[0], "cuda-fd"), (stages[0], "oracle-fd")]
        rows = [dict(stage=s, step=t, comparison=c, u_limit=.01, w_limit=.02,
                     f_limit=.03, violations=0) for (s, t), c in checks]
        verify(rows, case)
        for k in range(len(rows)):
            with self.assertRaises(ValueError):
                verify(rows[:k] + rows[k + 1:], case)
        with self.assertRaises(ValueError):
            verify([*rows, rows[-1]], case)
        for value in (float("nan"), -1, 1.01):
            with self.assertRaises(ValueError):
                verify([dict(rows[0], f_limit=value), *rows[1:]], case)


if __name__ == "__main__":
    unittest.main()
