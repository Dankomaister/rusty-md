"""The objective compares frozen AVX to CUDA on equal-duration runs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cuda_results import RELEASES, comparison, md, summarize, timings


def samples(factor=1.):
    return [dict(family="growth", trial="case", workers=4, atoms=55, dt_fs=2, held="False",
                 affinity="0,1,2,3", steps=205000, warmup=5000, interval_s=span * factor,
                 wall_s=(span + 2.) * factor, us_step=5. * span * factor, rep=i, rebuilds=142)
            for i, span in enumerate([20., 4., 3., 6.])]


class RateTests(unittest.TestCase):
    def test_growth_audit_splits_the_frozen_teams_before_taking_medians(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            earlier = root / "frozen"
            earlier.mkdir()
            cpu = dict(sha256="frozen")
            job = dict(inputs=[], held=False, jobs=[])
            raw, ranked = [], []
            for backend in ("portable", "avx512"):
                for n in (1, 2):
                    ranked.append(dict(trial="case", backend=backend, build="cpu", workers=n,
                                       affinity="0,1" if n == 2 else "0", us_step=3-n, wall_s=n))
                    job["jobs"].extend([[b, backend, list(range(n))] for b in ("cpu", "cpu_fixed")])
            job["jobs"].extend([[b, "cuda:0", [0]] for b in RELEASES[4:]])
            for build, backend, team in job["jobs"]:
                setting = {"optimized_fp64": "fp64", "optimized": "mixed"}.get(build, "")
                for sample in samples(len(team)):
                    raw.append(dict(sample, order=len(raw), build=build, backend=backend,
                                    workers=len(team), affinity=",".join(map(str, team)),
                                    requested_precision=setting))
            md.save(earlier / "summary.csv", ranked)
            md.save(root / "raw.csv", raw)
            data = dict(stage="measure", optimized_precision="mixed", trials=dict(case=job),
                        selection=md.identity(earlier / "summary.csv"),
                        builds=dict(cpu=cpu, optimized="release", optimized_fp64="release"))
            for path in (root, earlier):
                (path / "manifest.json").write_text(json.dumps(data))
            groups = timings(root)[2]
            for label in RELEASES:
                for view in ("md", "script"):
                    samples_for_clock = groups["case", view, label]
                    expected = "2" if label in RELEASES[:4] and view == "md" else "1"
                    self.assertEqual(summarize(samples_for_clock, label, view, 3)["workers"],
                                     expected)

    def test_growth_uses_both_clocks_and_excludes_warmup(self):
        md = summarize(samples(), "optimized", "md", 3)
        script = summarize(samples(), "optimized", "script", 3)
        self.assertEqual(md["wall_s"], 4.)
        self.assertEqual(md["steps"], 200000)
        self.assertEqual(md["us_step"], 20.)
        self.assertEqual(md["us_step_mad"], 5.)
        self.assertAlmostEqual(md["us_day_1fs"], 4.32)
        self.assertAlmostEqual(md["us_day"], 8.64)
        self.assertEqual(script["steps"], 205000)
        self.assertEqual(script["wall_s"], 6.)
        self.assertAlmostEqual(script["us_step"], 6e6 / 205000)

    def test_ratio_uses_the_frozen_avx_build_and_real_duration(self):
        scale = dict(avx512=2., avx512_fixed=.5, optimized=1., start=3.5)
        rows = {k: summarize(samples(scale.get(k, 1.)), k, "md", 3) for k in RELEASES}
        result = comparison(rows)
        self.assertTrue(result["hit"])
        self.assertEqual(result["speedup"], 2.)
        self.assertEqual(result["target_s"], 4.)
        rows["optimized"] = summarize(samples(1.25), "optimized", "md", 3)
        miss = comparison(rows)
        self.assertFalse(miss["hit"])
        self.assertEqual(miss["speedup"], 1.6)
        self.assertEqual(miss["gap_s"], 1.)
        self.assertEqual(miss["cuda_factor_needed"], 1.25)
        rows["avx512"]["steps"] -= 1
        with self.assertRaises(ValueError):
            comparison(rows)

    def test_reject_stale_work_and_missing_samples(self):
        raw = samples()
        for bad in (raw[1:], [*raw, raw[-1]], [*raw[:3], dict(raw[-1], rebuilds=143)],
                    [*raw[:3], dict(raw[-1], interval_s=9.)]):
            with self.assertRaises(ValueError):
                summarize(bad, "avx512", "md", 3)

    def test_equal_warmup_and_duration_can_have_distinct_trajectories(self):
        rates = {}
        for i, label in enumerate(RELEASES):
            runs = [dict(r, builds=170+i, rebuilds=150+i, final_kinetic=12.+i,
                         attempts="3,5", insertions=2) for r in samples()]
            rates[label] = summarize(runs, label, "script", 3)
            self.assertEqual(rates[label]["builds"], 170+i)
            self.assertEqual(rates[label]["rebuilds"], 150+i)
            self.assertEqual(rates[label]["final_kinetic"], 12.+i)
            self.assertEqual(rates[label]["attempts"], "3,5")
            self.assertEqual(rates[label]["entries"], "")
        self.assertEqual(comparison(rates)["speedup"], 1.)
        rates["optimized"]["warmup"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched warmup"):
            comparison(rates)


if __name__ == "__main__":
    unittest.main()
