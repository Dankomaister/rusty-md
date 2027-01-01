"""The CUPTI reader can check queue accounting on a host without CUDA."""
from pathlib import Path
import hashlib
import tempfile
import unittest
from unittest.mock import patch

from cuda_counters import BLOCKS, WARPS, check_images, decode_nodes, node_plan, pc_results, range_results, trajectory
from cuda_resize import HISTORY, JOINED, diagnostic_steps, expansions, plan, reconcile
from cuda_trace import check_binding, check_resident, read_rebuilds


def trace(submitted, growth, size=256, read=16):
    rows = []

    def add(name, kind="kernel", node=0, volume=0):
        i = len(rows)
        rows.append(dict(kind=kind, name=name, node=node, device=0, bytes=volume, corr=42,
                         start_ns=2 * i + 1, end_ns=2 * i + 2))

    add("initialize")
    for step in range(1, submitted + 1):
        for j, kernel in enumerate(("drift", "neighbors", "kick", "finish"), 1):
            add(kernel, node=j)
        if step in growth:
            width = read[step] if isinstance(read, dict) else read
            for count in width if isinstance(width, tuple) else (width,):
                add("DtoH", "copy", volume=count)
            add("allocate", "memory", volume=size)
            add("release", "memory", volume=size // 2)
            add("HtoD", "copy", volume=12)
            add("neighbors")
            add("kick")
            add("finish")
            size *= 2
    return rows


class RecoveryTests(unittest.TestCase):
    def test_require_the_actual_rebuild_log(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "activity.csv"
            work = path.with_suffix(".steps")
            path.write_bytes(b"trace")
            work.write_bytes(b"3\n")
            Path(f"{path}.work").write_text("".join(
                hashlib.sha256(f.read_bytes()).hexdigest() + "  -\n" for f in (path, work)))
            check_binding(path, work)
            work.write_bytes(b"4\n")
            with self.assertRaises(ValueError):
                check_binding(path, work)
            work.write_bytes(b"3\n")
            path.write_bytes(b"other trace")
            with self.assertRaises(ValueError):
                check_binding(path, work)

    def test_diagnostic_rebuilds_cannot_come_from_batched_steps(self):
        rows = trace(8, {3})
        rows.extend({"kind": "api", "name": "cuGraphLaunch", "start_ns": 0} for _ in range(8))
        drifts, growth = diagnostic_steps(rows, 8, {3, 5})
        self.assertEqual(len(drifts), 8)
        self.assertEqual(growth[3].masked, 0)
        with self.assertRaises(ValueError):
            diagnostic_steps(rows, 8, {5})
        with self.assertRaises(ValueError):
            diagnostic_steps(rows[:-1], 8, {3, 5})

    def test_fused_nep_kick_and_sampled_resume(self):
        graph = trace(8, {4}, read=16 + 7 * 8)
        serial = trace(6, {2})
        for row in [*graph, *serial]:
            if row["name"] == "kick" and row["node"]:
                row["name"] = "nep_kick"
        for row in graph:
            if row["name"] == "finish" and row["node"]:
                row["name"] = "finish_nhc"
        drifts, growth = reconcile(graph, serial, 0, 6, 4, {2})
        self.assertEqual(len(drifts), 6)
        self.assertEqual(growth[2].masked, 2)

    def test_pair_kick_after_resize_is_the_only_completion_for_the_step(self):
        for name in ("lennard_jones_kick", "morse_kick",
                     "lennard_jones_sample_kick", "morse_sample_kick"):
            graph = trace(8, {4}, read=16 + 7 * 8)
            serial = trace(6, {2})
            for row in [*graph, *serial]:
                if row["name"] == "kick":
                    row["name"] = name
            drifts, growth = reconcile(graph, serial, 0, 6, 4, {2})
            self.assertEqual(len(drifts), 6)
            self.assertEqual(growth[2].masked, 2)

    def test_combined_nodes_are_one_finish_and_one_drift_even_after_growth(self):
        serial = trace(6, {2})
        for name in JOINED:
            graph = trace(8, {4}, read=16 + 7 * 8)
            # One graph submits four steps, but only two can complete.
            for step in (3, 2, 1):
                graph[4 * step]["name"] = name
                del graph[4 * step + 1]
            graph[1]["name"] = "drift_nhc" if name.endswith("_nhc") else "drift"
            drifts, growth = reconcile(graph, serial, 0, 6, 4, {2})
            self.assertEqual(drifts[:2], [1, 4])
            self.assertEqual(len(drifts), 6)
            self.assertEqual(growth[2].masked, 2)
            self.assertLess(growth[2].kick, drifts[2])
            launches = [dict(kind="api", name="cuGraphLaunch", start_ns=0) for _ in range(8)]
            with self.assertRaisesRegex(ValueError, "cannot combine"):
                diagnostic_steps(graph + launches, 8, {4})
            with self.assertRaisesRegex(ValueError, "cannot combine"):
                reconcile(serial, graph, 0, 8, 4, {4})
            for field, value in (("node", 0), ("corr", 99), ("name", "finish")):
                bad = list(graph)
                bad[4] = dict(graph[4], **{field: value})
                with self.assertRaises(ValueError):
                    expansions(bad)
            graph[1]["name"] = name
            with self.assertRaises(ValueError):
                expansions(graph)

    def test_two_interruptions_in_one_batch(self):
        rows = trace(219, {80, 152})
        serial = trace(80, {8, 13})
        drifts, growth = reconcile(rows, serial, 0, 80, 0, {8, 13})
        self.assertEqual(len(drifts), 80)
        self.assertEqual([g.masked for g in growth.values()], [72, 67])
        for step, event in growth.items():
            self.assertLess(drifts[step - 1], event.kick)
            self.assertLess(event.kick, drifts[step])
        self.assertEqual(growth[13].allocated, 512)

    def test_intervals_are_absolute_and_warmup_is_one_advance(self):
        self.assertEqual(plan(20, 3, 10, [10, 22], [8, 13]), [(8, 10), (13, 20)])
        self.assertEqual(plan(20, 16, 10, [16, 24], [8, 13]), [(8, 16), (13, 16)])
        self.assertEqual(plan(1, 0, 0, [1], [1]), [(1, 1)])

    def test_resized_final_step_and_observation_prefix(self):
        serial = trace(4, {4})
        for output, length in (("4", 72), ("full:4", 144), ("0", 16)):
            rows = trace(4, {4}, read=length)
            drifts, growth = reconcile(rows, serial, 0, 4, output, {4})
            self.assertEqual(len(drifts), 4)
            self.assertEqual(growth[4].masked, 0)
            self.assertEqual(growth[4].downloaded, length)
            self.assertEqual(growth[4].replay_downloaded, 16)

    def test_interrupted_observation_blocks(self):
        warmup = 3
        total = 3 * HISTORY + warmup
        # The first growth is in the unaligned prefix. The third is
        # in the remainder of the interrupted block and runs singly.
        resumes = [warmup + 1, HISTORY + 1, HISTORY + 2, 3 * HISTORY]
        masked = HISTORY - 1
        submitted = [resumes[0], 2 * HISTORY, resumes[2] + masked, resumes[3] + masked]
        serial = trace(total, resumes)
        for period, size in (("1", 56), ("full:1", 128)):
            single = 16 + size
            block = 16 + HISTORY * size
            widths = dict(zip(submitted, [single, block, single, block], strict=True))
            graph = trace(total + masked, submitted, read=widths)
            drifts, growth = reconcile(graph, serial, warmup, total - warmup, period, resumes)
            self.assertEqual(len(drifts), total)
            self.assertEqual([x.masked for x in growth.values()], [0, masked, 0, 0])
            for i, bad in [(0, block), (1, single), (2, block), (3, block - 8)]:
                with self.assertRaises(ValueError):
                    sizes = dict(widths)
                    sizes[submitted[i]] = bad
                    rows = trace(total + masked, submitted, read=sizes)
                    reconcile(rows, serial, warmup, total - warmup, period, resumes)
            old = trace(total, resumes, read=single)
            _, growth = reconcile(old, serial, warmup, total - warmup, period, resumes)
            self.assertEqual([x.masked for x in growth.values()], [0] * len(resumes))

    def test_incomplete_or_inconsistent_traces(self):
        for rows, serial in [
                (trace(5, {4}), trace(4, set())),
                (trace(6, {4}), trace(4, {3})),
                (trace(5, {4}), trace(4, {3}, size=512)),
                (trace(5, {4}), trace(4, {3}, read=24)),
                (trace(5, {4}), trace(4, {3})[:-2]),
                (trace(5, {4})[:-2], trace(4, {3}))]:
            with self.assertRaises(ValueError):
                reconcile(rows, serial, 0, 4, 0, {3})

    def test_missing_finish_and_ambiguous_starts(self):
        for records in (trace(4, {4}), trace(4, set())):
            with self.assertRaisesRegex(ValueError, "missing completion"):
                reconcile(records[:-1], records, 0, 4, 0, {4})
            records[2]["start_ns"] = records[1]["start_ns"]
            with self.assertRaisesRegex(ValueError, "ambiguous kernel order"):
                reconcile(records, records, 0, 4, 0, {4})

    def test_rebuild_indices_are_checked(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "builds"
            for bad in ("1 2 2", "0 1", "3 2", "1 5"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read_rebuilds(path, 4)
            path.write_text("1 2 4")
            self.assertEqual(read_rebuilds(path, 4), {1, 2, 4})

    def test_residency_checks_crossing_intervals(self):
        for kind, name in (("copy", "DtoH"), ("memory", "allocate"),
                           ("api", "cuMemGetInfo_v2"), ("sync", "stream")):
            event = dict(kind=kind, name=name, start_ns=4, end_ns=7)
            with self.assertRaisesRegex(ValueError, "intermediate host operation"):
                check_resident([event], 5, 10)
            check_resident([event], 8, 10)
            check_resident([event], 1, 4)
        check_resident([dict(kind="sync", name="wait", start_ns=1, end_ns=6)], 5, 10)
        check_resident([dict(kind="sync", name="stream", start_ns=2, end_ns=10)], 5, 10)
        with self.assertRaises(ValueError):
            check_resident([dict(kind="memory", name="release", start_ns=6, end_ns=6)], 5, 10)

    def test_unrelated_growth_and_mixed_devices(self):
        rows, serial = trace(5, {4}), trace(4, {3})
        with self.assertRaises(ValueError):
            reconcile(rows, serial, 0, 4, 0, set())
        serial[0]["device"] = 1
        with self.assertRaises(ValueError):
            reconcile(rows, serial, 0, 4, 0, {3})


class CounterTests(unittest.TestCase):
    def test_native_counter_client_and_benchmark_share_the_packaged_image(self):
        with tempfile.TemporaryDirectory() as folder, patch("cuda_counters.subprocess.run") as run:
            release = Path(folder)
            client = release / "client"
            out = release / "trace"
            self.assertEqual(check_images(out, release, client), {})
            audit, = run.call_args.args
            self.assertNotIn("--cubin", audit)
            self.assertEqual(audit[-2:], [client, release / "rmd-bench"])
            cubin = release / "rusty_md.cubin"
            cubin.write_bytes(b"native")
            self.assertEqual(check_images(out, release, client),
                             {"cubin_sha256": hashlib.sha256(b"native").hexdigest()})
            run.assert_called_with([*audit[:-2], "--cubin", cubin, *audit[-2:]], check=True)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.prefix = Path(folder.name) / "record"
        self.ptx = self.prefix.with_suffix(".ptx")
        self.ptx.write_text(".visible .entry drift(\n)\n")
        self.pc = self.prefix.with_suffix(".csv")
        self.pc.write_text("crc,kernel,offset,reason,count\n"
                           "314,drift,16,wait,7\n"
                           "314,drift,16,wait_not_issued,3\n"
                           "314,drift,32,selected,2\n")
        self.log = "samples,9,2,0,0,0"

    def test_not_issued_is_a_subset(self):
        data = pc_results(self.prefix, self.log, self.ptx)
        self.assertEqual((data["samples"], data["not_issued"], data["kernels"]), (9, 3, {"drift": 9}))
        mixed = pc_results(self.prefix, "samples,12,2,0,0,3", self.ptx)
        self.assertEqual((mixed["samples"], mixed["non_user"], mixed["all_samples"]), (9, 3, 12))
        self.assertEqual(mixed["kernels"], data["kernels"])
        self.pc.write_text(self.pc.read_text().replace("issued,3", "issued,8"))
        with self.assertRaises(ValueError):
            pc_results(self.prefix, self.log, self.ptx)

    def test_reject_incomplete_or_unrecognized_samples(self):
        for log in ("samples,8,2,0,0,0", "samples,9,1,0,0,0", "samples,9,2,1,0,0",
                    "samples,9,2,0,1,0", "samples,9,2,0,0,1", "samples,11,2,0,1,1",
                    "samples,8,2,0,0,-1", "samples,9,2,0,0,9"):
            with self.subTest(log=log), self.assertRaises(ValueError):
                pc_results(self.prefix, log, self.ptx)
        self.ptx.write_text(".visible .entry neighbors(\n")
        with self.assertRaises(ValueError):
            pc_results(self.prefix, self.log, self.ptx)

    def test_reject_bad_counter_passes(self):
        for ext in (".config", ".data", ".available"):
            self.prefix.with_suffix(ext).write_bytes(b"x")
        log = "profiler,0,AD106,1\nmeasured,sm__cycles_elapsed.avg,5"
        metric = "sm__cycles_elapsed.avg"
        self.assertEqual(range_results(self.prefix, log, 0, metric)["metrics"], {metric: 5.0})
        for bad in (log.replace("106,1", "106,2"), log.replace("0,AD", "1,AD"),
                    log.replace("avg,5", "avg,nan"), log.replace("avg", "sum")):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                range_results(self.prefix, bad, 0, metric)

        trace_path = self.prefix.with_suffix(".csv")
        trace_path.write_text("kind,name,start_ns,end_ns,corr,device,stream,blocks,threads,regs\n"
                              "kernel,configure,2,4,0,0,1,1,32,14\n"
                              "api,cuCtxGetApiVersion,5,6,1,-1,-1,0,0,0\n"
                              "api,cuGraphLaunch,8,9,2,-1,-1,0,0,0\n"
                              "kernel,drift,11,14,2,0,1,4,33,27\n"
                              "api,cuCtxGetApiVersion,14,15,3,-1,-1,0,0,0\n"
                              "api,cuLaunchKernel,16,19,4,-1,-1,0,0,0\n"
                              "kernel,drift,22,23,4,0,1,5,64,27\n"
                              "api,cuCtxGetApiVersion,26,27,5,-1,-1,0,0,0\n")
        stamps = "phase,0,9\nphase,1,20\nphase,2,24\n"
        plan = node_plan(trace_path, stamps, 0)
        self.assertEqual([x["phase"] for x in plan], ["warmup", "steps"])
        with self.assertRaises(ValueError):
            node_plan(trace_path, stamps.replace("phase,1", "phase,2"), 0)
        replay = trace_path.with_suffix(".activity.csv")
        # Range profiling suppresses the timing fields and may insert
        # private wait kernels. Validate the actual launch identities.
        original = trace_path.read_text()
        observed = original.replace("regs\n", "regs,node\n")
        observed = "\n".join(line if i == 0 else line + ",0"
                             for i, line in enumerate(observed.splitlines()))
        observed = observed.replace("11,14,2", "0,0,2").replace("22,23,4", "0,0,4")
        observed += "\nkernel,WaitNs,0,0,2,0,8,1,1,16,0\n"
        replay.write_text(observed)
        measured = node_plan(replay, stamps, 0, plan)
        self.assertEqual(measured[1]["activity_us"], plan[1]["active_us"])
        self.assertNotIn("active_us", measured[1])
        with self.assertRaises(ValueError):
            node_plan(replay, stamps, 0)
        for bad in (observed.replace("drift", "force"),
                    observed.replace("8,1,1,16", "1,1,1,16"),
                    observed.replace("5,64,27", "5,64,29"),
                    observed.replace("5,64,27", "5,62,27"),
                    observed.replace("WaitNs", "unrecognized")):
            replay.write_text(bad)
            with self.assertRaises(ValueError):
                node_plan(replay, stamps, 0, plan)
        names = [BLOCKS, WARPS]
        lines = ["node,0,0", f"measured,{BLOCKS},4", f"measured,{WARPS},8",
                 "node,1,1", f"measured,{BLOCKS},5", f"measured,{WARPS},10"]
        self.assertEqual(decode_nodes(lines, plan, names)[1][WARPS], 10)
        for bad in (lines[1:], lines + lines, lines[:3] * 2, lines[:-1] + [f"measured,{WARPS},5"],
                    lines[:4] + lines[1:2] + lines[5:], lines[:-1] + [f"measured,{WARPS},nan"]):
            with self.subTest(lines=bad), self.assertRaises(ValueError):
                decode_nodes(bad, plan, names)

    def test_compare_physics_and_ignore_timing(self):
        text = ("case,tile,backend,active,workers,steps,rep,final_kinetic,us_step,entries\n"
                "gas:1,1x1x1,Cuda([1]),1,1,50,1,0.2,38,77")
        args = ["gas:1", "cuda:1", "1", "50", "1"]
        row = trajectory(text, args)
        self.assertEqual(row, trajectory(text.replace(",38,", ",111,"), args))
        self.assertNotEqual(row, trajectory(text.replace("0.2", "0.5"), args))
        self.assertNotEqual(row, trajectory(text.replace(",77", ",78"), args))
        with self.assertRaises(ValueError):
            trajectory(text, ["gas:1", "cuda:0", "1", "50", "1"])


if __name__ == "__main__":
    unittest.main()
