"""Integrity checks for the five-release timing driver."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from cuda_study import (cli, cross_check, frozen_teams, history, jobs, md, paired_jobs, placement,
                        precision, summary)


class StudyTests(unittest.TestCase):
    def test_related_trials_recheck_all_winners_on_independent_queues(self):
        tasks = dict(short=md.Trial("short", md.Case("nep:a", 500, "nve")),
                     long=md.Trial("long", md.Case("nep:a", 20000, "svr")),
                     tiled=md.Trial("tiled", md.Case("nep:a", 500, "nve", tile="2x1x1")))
        first, other, larger = [dict(workers=2, affinity=x) for x in ("0,1", "1,0", "2,3")]
        history = {(name, "portable"): [first] for name in tasks}
        history.update({("short", "avx512"): [first, larger], ("long", "avx512"): [other],
                        ("tiled", "avx512"): [larger]})
        queues = cross_check(tasks, history)
        self.assertEqual(queues["short"], [("cpu", "portable", (0, 1)),
                                           ("cpu", "avx512", (0, 1)),
                                           ("cpu", "avx512", (1, 0))])
        self.assertEqual(queues["long"], queues["short"])
        self.assertIsNot(queues["long"], queues["short"])
        self.assertEqual(queues["tiled"], [("cpu", "portable", (0, 1)),
                                           ("cpu", "avx512", (2, 3))])

    def test_finalists_include_the_early_winner_and_confirmed_leaders_once(self):
        case = SimpleNamespace(label="trial")
        options = SimpleNamespace(workers=None, family="md", leaders=2)
        a, b, c = (dict(workers=2, affinity=x) for x in ("0,1", "2,3", "3,2"))
        first = {("trial", "avx512"): [a], ("trial", "portable"): [b]}
        second = {("trial", "avx512"): [c, b], ("trial", "portable"): [b, a]}
        self.assertEqual(list(jobs(options, case, second, first)), [
            ("cpu", "portable", (2, 3)), ("cpu", "portable", (0, 1)),
            ("cpu", "avx512", (0, 1)), ("cpu", "avx512", (3, 2)), ("cpu", "avx512", (2, 3))])
        options.leaders = 3
        second["trial", "avx512"].append(dict(workers=1, affinity="2"))
        self.assertIn(("cpu", "avx512", (2,)), jobs(options, case, second, first))
        for invalid in ("1,1", "1", "0,1,2"):
            with self.assertRaises(ValueError):
                placement(dict(workers=2, affinity=invalid))

    def test_growth_teams_freeze_each_clock_and_share_identical_placements(self):
        case = SimpleNamespace(label="trial")
        options = SimpleNamespace(workers=True, family="growth", device=0, cores=(0, 1, 2),
                                  compare_fp64=True)
        a, b, c = [dict(workers=2, affinity=x, wall_s=str(w))
                   for x, w in (("0,1", 11), ("1,0", 10), ("0,2", 9))]
        self.assertEqual(frozen_teams("growth", [a, b]), {"md": (0, 1), "script": (1, 0)})
        times = {("trial", "avx512"): [a, b, c], ("trial", "portable"): [b, a]}
        selected = list(jobs(options, case, times))
        for build in ("cpu", "cpu_fixed"):
            self.assertEqual([x[1:] for x in selected if x[0] == build], [
                ("portable", (1, 0)), ("avx512", (0, 1)), ("avx512", (0, 2))])
        self.assertEqual(sum(r[1] == "cuda:0" for r in selected), 4)
        options.workers = None
        options.leaders = 2
        self.assertIn(("cpu", "avx512", (0, 2)), jobs(options, case, times, times))

    def test_only_the_optimized_release_inherits_the_chosen_policy(self):
        key = "RMD_CUDA_PRECISION"
        original = os.environ.get(key)
        with precision("optimized", "mixed"):
            self.assertEqual(os.environ[key], "mixed")
            with precision("optimized_fp64", "mixed") as requested:
                self.assertEqual(requested, "fp64")
            self.assertEqual(os.environ[key], "mixed")
            for build in ("start", "corrected", "cpu", "cpu_fixed"):
                with precision(build, "mixed") as requested:
                    self.assertNotIn(key, os.environ)
                    self.assertEqual(requested, "")
            self.assertEqual(os.environ[key], "mixed")
        self.assertEqual(os.environ.get(key), original)

    def test_rdf_and_plain_trials_have_independent_teams_and_matching_controls(self):
        labels = ["sample.rdf-0", "sample.rdf-100"]
        cases = {k: cli.Script("sample.rdf", n, Path("."), (), 1000, 1., 8, 0, 0)
                 for k, n in zip(labels, (0, 100))}
        common = ("cpu", "portable", (1,))
        fast = [("cpu", "avx512", tuple(range(n))) for n in (2, 4)]
        jobs = {k: [common, job] for k, job in zip(labels, fast)}
        self.assertEqual(list(paired_jobs(cases, jobs)),
                         [(labels[0], fast[1]), (labels[1], fast[0])])
        self.assertEqual(jobs[labels[0]], [common, fast[0]])
        self.assertEqual(jobs[labels[1]], [common, fast[1]])

    def test_worker_selection_requires_the_frozen_executable_and_inputs(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            cpu = dict(sha256="original")
            trials = {"x": dict(inputs=[dict(sha256="model"), dict(sha256="cell")])}
            (folder / "manifest.json").write_text(json.dumps(
                dict(builds=dict(cpu=cpu), trials=trials)))
            md.save(folder / "summary.csv", [
                dict(trial="x", build="cpu", backend="Avx512", workers=n, us_step=t)
                for n, t in [(2, 1.4), (4, 1.2), (8, 1.3)]])
            ranked = history(folder, cpu, trials)
            self.assertEqual(ranked["x", "avx512"][0]["workers"], "4")
            with self.assertRaisesRegex(ValueError, "CPU binary"):
                history(folder, dict(sha256="fixed"), trials)
            trials["x"]["inputs"].reverse()
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                history(folder, cpu, trials)

    def test_replay_checks_are_local_to_each_build_and_team(self):
        base = dict(trial="x", build="corrected", affinity="1,2", steps=20, rebuilds=4,
                    final_kinetic=2., output_sha256="hash")
        rows = [dict(base, us_step=t, begin_ns=i * 1000, end_ns=i * 1000 + 500)
                for i, t in enumerate((10., 11., 55.))]
        self.assertNotIn("begin_ns", summary(rows, 3))
        self.assertNotIn("end_ns", summary(rows, 3))
        self.assertEqual(summary(rows, 3)["us_step"], 11.)
        self.assertEqual(summary(rows, 3)["us_step_mad"], 1.)
        for k, v in dict(rebuilds=3, final_kinetic=2.1, output_sha256="other",
                         steps=19, affinity="2,1").items():
            with self.assertRaisesRegex(ValueError, k):
                summary([*rows[:2], dict(rows[2], **{k: v})], 3)
        newer = [dict(r, build="optimized", rebuilds=3, final_kinetic=2.1) for r in rows]
        self.assertEqual(summary(newer, 3)["rebuilds"], 3)


if __name__ == "__main__":
    unittest.main()
