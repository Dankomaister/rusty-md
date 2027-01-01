"""Profile windows and full-process counts are deliberately different."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from check_cuda_binary import SOURCE
from cuda_stages import compare_scripts, graph_activity, md, phases, report
from cuda_study import cases, name


def kernel(name, start, duration):
    return dict(kind="kernel", device=0, name=name, start_ns=start*1000,
                end_ns=(start + duration)*1000, us=duration, node=0)


class ActivityTests(unittest.TestCase):
    def test_matched_profile_reuses_slab_without_changing_the_timed_directory(self):
        models = Path(__file__).resolve().parents[1] / "tests/fixtures/synthetic/nep"
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            timed, trace = root / "timed inputs", root / "trace"
            timed.mkdir()
            trace.mkdir()
            opts = SimpleNamespace(family="script", out=timed, models=models)
            runs = {name(c): c for c, _ in cases(opts, "measure")}
            original = {f.name: f.read_bytes() for f in timed.iterdir()}
            opts.out, opts.match = trace, (str(timed), "optimized")
            traced = {name(c): c for c, _ in cases(opts, "measure")}
            for key in ("growth.io", "stress.io", "growth.rdf-0", "growth.rdf-100"):
                case = traced[key]
                self.assertEqual(case.source.parent, trace)
                self.assertEqual(case.source.read_bytes(), runs[key].source.read_bytes())
                self.assertEqual(case.inputs, runs[key].inputs)
                self.assertEqual(case.protocol.xyz, timed / "slab.xyz")
            self.assertEqual(original, {f.name: f.read_bytes() for f in timed.iterdir()})
            (timed / "slab.xyz").write_bytes(original["slab.xyz"] + b"\n")
            opts.out = root / "retry"
            opts.out.mkdir()
            with self.assertRaisesRegex(ValueError, "slab"):
                list(cases(opts, "measure"))

    def test_trace_matches_its_own_timed_release_and_both_growth_clocks(self):
        trial = dict(source=dict(sha256="script"), inputs=[dict(sha256="model")])
        info = dict(binary=dict(sha256="release"), device=0,
                    sources={"window": trial["source"]}, inputs={"window": trial["inputs"]})
        manifest = dict(stage="measure", trials={"window": trial},
                        builds={"optimized": info["binary"]})
        common = dict(family="growth", trial="window", held=False, steps=20, builds=9,
                      output_sha256="movie", atoms=50, edits=2, forces=23)
        actual = dict(common, policy="mixed", interval_rebuilds=7, rebuilds=9)
        timed = dict(common, backend="cuda:0", requested_precision="mixed", rebuilds=7)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "manifest.json").write_text(json.dumps(manifest))
            raw = root / "raw.csv"
            md.save(raw, [dict(timed, build="start", rep=1, output_sha256="other"),
                          dict(timed, build="optimized", rep=0),
                          dict(timed, build="optimized", rep=1)])
            self.assertEqual(compare_scripts(root, "optimized", info, [actual]), md.identity(raw))
            for change in (dict(output_sha256="other"), dict(policy="fp64"),
                           dict(interval_rebuilds=9), dict(forces=22), dict(builds=7)):
                with self.assertRaises(ValueError):
                    compare_scripts(root, "optimized", info, [dict(actual, **change)])
            with self.assertRaisesRegex(ValueError, "changed script"):
                compare_scripts(root, "optimized", dict(info, inputs={"window": []}), [actual])

    def test_account_for_each_device_entry_once(self):
        names = re.findall(r"#\[kernel\]\s*pub fn (\w+)\(", SOURCE.read_text())
        self.assertIn("nep_assemble", names)
        self.assertIn("nep_assemble_groups", names)
        kernels = [dict(kernel=k, us_step=1.) for k in names]
        result = phases(kernels, len(names))
        self.assertEqual(result["pair_build"], 2.)
        self.assertEqual(sum(result.values()), len(names))
        with self.assertRaisesRegex(ValueError, "disagree"):
            phases(kernels, len(names) + 1)
        with self.assertRaisesRegex(ValueError, "phase assignments"):
            phases([dict(kernel="untracked", us_step=1.)], 1.)

    def test_graph_totals_include_setup_but_only_charge_selected_kernels_to_steps(self):
        active = [dict(kernel("drift", 8, 1), node=17, corr=4),
                  dict(kernel("force", 10, 4), node=18, corr=4),
                  dict(kernel("drift", 15, 3), node=19, corr=4)]
        rows = [kernel("setup", 0, 7), *active, dict(kind="copy", name="DtoH", bytes=64),
                dict(kind="memory", name="allocate"), dict(kind="sync", name="wait"),
                dict(kind="api", name="cuStreamBeginCapture_v2", start_ns=20, us=2),
                dict(kind="api", name="cuStreamEndCapture", end_ns=5020, us=1),
                dict(kind="api", name="cuGraphInstantiateWithFlags", us=9),
                dict(kind="api", name="cuGraphLaunch", us=2, corr=4)]
        counts, kernels = report(rows, active, {0: 512}, 0, 2)
        self.assertEqual(counts["kernel_us_step"], 4)
        self.assertEqual(counts["gap_us_step"], 1)
        self.assertEqual(counts["graph_nodes"], 3)
        self.assertEqual(counts["graphs"], 1)
        self.assertEqual(counts["graph_api_us"], 2)
        self.assertEqual(counts["captures"], 1)
        self.assertEqual(counts["capture_us"], 12)
        self.assertEqual(counts["capture_span_us"], 5)
        self.assertEqual(counts["instantiate_us"], 9)
        self.assertEqual(counts["within_graph_gap_us_step"], 1)
        self.assertEqual(counts["peak_bytes"], 512)
        self.assertEqual(counts["DtoH"], 64)
        self.assertEqual(counts["DtoH_calls"], 1)
        self.assertEqual(counts["HtoD_calls"], 0)
        self.assertEqual([k["kernel"] for k in kernels], ["drift", "force"])
        self.assertEqual(kernels[0]["calls"], 2)
        self.assertEqual(kernels[0]["median_us"], 2)

    def test_graph_reuse_and_gaps_are_measured_at_launch_boundaries(self):
        active = [dict(kernel("force", 5 * i, 1), node=node, corr=100 + i)
                  for i, node in enumerate([20, 20, 41, 20])]
        calls = [dict(kind="api", name="cuGraphLaunch", us=1, corr=r["corr"]) for r in active]
        counts, _ = report(calls + active, active, {0: 512}, 0, 4)
        self.assertEqual(counts["kernel_sequences"], 2)
        self.assertEqual(counts["repeated_sequences"], 2)
        self.assertEqual(counts["within_graph_gap_us_step"], 0)
        self.assertEqual(counts["between_graph_gap_us_step"], 3)
        with self.assertRaisesRegex(ValueError, "matching launch"):
            report(calls[:-1] + active, active, {0: 512}, 0, 4)
        with self.assertRaisesRegex(ValueError, "duplicate graph launch"):
            report(calls + calls + active, active, {0: 512}, 0, 4)

    def test_capture_time_requires_complete_intervals(self):
        begin = dict(name="cuStreamBeginCapture", start_ns=50)
        end = dict(name="cuStreamEndCapture", end_ns=60)
        for calls in [[begin], [end], [begin, begin, end], [begin, dict(end, end_ns=40)]]:
            with self.assertRaisesRegex(ValueError, "capture"):
                graph_activity([], calls, set())

    def test_reject_ambiguous_intervals(self):
        x = kernel("drift", 12, 4)
        for events in [[], [x, kernel("other", 13, 5)], [dict(x, device=1)]]:
            with self.assertRaises(ValueError):
                report(events, events, {0: 512}, 0, 1)

    def test_graph_timestamp_intersection_requires_its_own_launch_and_order(self):
        a = dict(kernel("drift", 1, 6), corr=11, stream=8, node=17)
        b = dict(kernel("force", 6, 3), corr=11, stream=8, node=18)
        launch = dict(kind="api", name="cuGraphLaunch", us=3, corr=11)
        active = [a, b, kernel("kick", 13, 2)]
        counts, _ = report([launch, *active], active, {0: 512}, 0, 1)
        self.assertEqual(counts["kernel_us_step"], 11)
        self.assertEqual(counts["gap_us_step"], 4)
        self.assertEqual(counts["overlap_us_step"], 1)
        self.assertEqual(counts["overlapping_pairs"], 1)
        self.assertEqual(counts["span_us_step"], 14)
        for bad in [dict(b, node=0), dict(b, node=17), dict(b, corr=12), dict(b, stream=4),
                    dict(b, start_ns=1000), dict(b, end_ns=6900), dict(b, us=2)]:
            with self.assertRaises(ValueError):
                report([launch, a, bad], [a, bad], {0: 512}, 0, 1)
        with self.assertRaises(ValueError):
            report(active, active, {0: 512}, 0, 1)


if __name__ == "__main__":
    unittest.main()
