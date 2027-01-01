"""Regression checks for CUDA artifacts and trace accounting, without a GPU."""
from collections import Counter
from pathlib import Path
import struct
import tempfile
import unittest

from check_cuda_binary import MARKER, primary_launches, ptx_payload
from cuda_coverage import check_peer_calls, operation_map, partition


def bundle(ptx, *, version=1, kind=0x100, offset=96):
    # One PTX payload followed by an aligned kernel name. The input
    # deliberately includes the magic string outside the bundle too.
    prefix = b"OXIDEART" + bytes(32)
    content = ptx + bytes(-len(ptx) % 8) + b"average\0"
    header = struct.pack("<8sHHIHHHHQ", b"OXIDEART", version, 32, 96 + len(content),
                         8, 5, 1, 1, 0)
    payload = struct.pack("<H2xII12x", kind, offset, len(ptx))
    entry = struct.pack("<H10xIH6x", 1, 96 + len(content) - 8, 7)
    return prefix + header + b"rusty-mdsm_89" + payload + entry + bytes(3) + content


class ArtifactTest(unittest.TestCase):
    def test_combined_boundaries_need_the_matching_kicks_and_finishes(self):
        counts = Counter({("neighbors", 0): 9, ("lennard_jones", 0): 1,
                          ("lennard_jones_kick", 0): 8, ("finish", 0): 1,
                          ("drift_nhc", 0): 1, ("finish_drift_nhc", 0): 7,
                          ("finish_scale_nhc", 0): 1})
        partition("solo-small-nhc", counts, [0])
        for key in counts:
            with self.assertRaises(ValueError):
                partition("solo-small-nhc", counts - Counter({key: 1}), [0])
        with self.assertRaises(ValueError):
            partition("solo-small-svr", counts, [0])

    def test_solo_trace_cannot_replace_peer_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "solo.csv"
            prefix = ("kind,name,device,start_ns,end_ns\n"
                      "kernel,morse_kick,2,1,2\nkernel,finish,2,3,4\n")
            path.write_text(prefix)
            self.assertEqual(primary_launches(path, [4, 2]), Counter({("morse_kick", 2): 1}))
            for bad in ("join,2", "finish,4", "morse_kick,0"):
                path.write_text(prefix + f"kernel,{bad},5,6\n")
                with self.assertRaises(ValueError):
                    primary_launches(path, [2, 4])

    def test_partition_requires_one_contribution_per_pass(self):
        counts = Counter({("neighbors", 2): 5, ("neighbors", 4): 5, ("join", 2): 5,
                          ("check_input", 2): 5, ("isolate_rows", 2): 2, ("isolate_edges", 2): 2,
                          ("morse", 2): 7, ("morse", 4): 5, ("finish", 2): 3,
                          ("finish_nve", 2): 4, ("drift", 2): 4, ("kick", 2): 4})
        self.assertEqual(partition("counts", counts, [2, 4]),
                         [("counts", 2, "morse", 5, 2, 7, 5, 7),
                          ("counts", 4, "morse", 5, 0, 5, 0, 0)])
        for key in counts:
            missing = counts.copy()
            missing[key] -= 1
            with self.assertRaises(ValueError, msg=key):
                partition("missing", missing, [2, 4])
        for key in (("finish", 4), ("finish", 2), ("morse", 4), ("drift", 4)):
            with self.assertRaises(ValueError, msg=key):
                partition("duplicate", counts + Counter({key: 1}), [2, 4])

    def test_pair_kick_requires_an_integrating_step_of_the_same_law(self):
        for label, law in (("lj", "lennard_jones"), ("morse", "morse")):
            kick = law + "_kick"
            counts = Counter({("neighbors", 0): 3, (law, 0): 2, (kick, 0): 2,
                              ("isolate_rows", 0): 1, ("isolate_edges", 0): 1,
                              ("finish", 0): 4, ("drift", 0): 2})
            partition(label, counts, [0])
            screened = Counter({("neighbors", 0): 3, (law, 0): 1, (kick, 0): 2,
                                ("finish", 0): 3, ("drift", 0): 2, ("slab_index", 0): 3,
                                ("slab_rows", 0): 1, ("slab_" + label, 0): 2})
            partition("solo-slab-" + label, screened, [0])
            screened["screen_" + label, 0] += 1
            partition("solo-slab-" + label, screened, [0])
            with self.assertRaises(ValueError):
                partition("solo-slab-" + label, counts, [0])
            with self.assertRaises(ValueError):
                partition("solo-slab-" + label,
                          screened + Counter({("screen_" + label, 0): 1}), [0])
            with self.assertRaises(ValueError):
                partition("streams", counts, [0])
            sample = law + "_sample_kick"
            observed = counts.copy()
            observed[kick, 0] = 0
            observed[sample, 0] = 2
            partition("streams", observed, [0])
            partition("solo-sample-" + label, observed, [0])
            with self.assertRaises(ValueError):
                partition(label, observed, [0])
            observed[kick, 0] += 1
            observed[sample, 0] -= 1
            partition("irregular", observed, [0])
            with self.assertRaises(ValueError):
                partition("streams", observed, [0])
            for other in ("lennard_jones_kick", "morse_kick", "nep_kick", "kick", law,
                          "lennard_jones_sample_kick", "morse_sample_kick"):
                if other != kick:
                    changed = counts.copy()
                    changed[kick, 0] -= 1
                    changed[other, 0] += 1
                    with self.assertRaises(ValueError, msg=(law, other)):
                        partition(label, changed, [0])
                    if other == "kick":
                        changed[law, 0] += 1
                        with self.assertRaises(ValueError):
                            partition("irregular", changed, [0])
                        with self.assertRaises(ValueError):
                            partition(label, changed, [0])

    def test_mixed_nep_requires_the_requested_width_and_all_stages(self):
        counts = Counter((k, 0) for k in (
            "neighbors", "nep_geometry", "nep_project_mixed", "nep_network_64",
            "nep_backward_mixed", "nep_refine", "nep_assemble", "finish"))
        partition("mixed-64", counts, [0])
        for key in counts:
            with self.assertRaises(ValueError):
                partition("mixed-64", counts - Counter({key: 1}), [0])
        for label in ("mixed-128", "batch-64", "factored-64", "nep"):
            with self.assertRaises(ValueError):
                partition(label, counts, [0])
        with self.assertRaises(ValueError):
            partition("mixed-64", counts + Counter({("nep_moments", 0): 1}), [0])
        counts["nep_geometry_factored", 0] = counts.pop(("nep_geometry", 0))
        with self.assertRaises(ValueError):
            partition("factored-64", counts, [0])
        for operation in ("project", "backward"):
            counts[f"nep_{operation}_factored", 0] = counts.pop((f"nep_{operation}_mixed", 0))
        partition("factored-64", counts, [0])
        for label in ("mixed-64", "factored-128", "batch-64", "nep"):
            with self.assertRaises(ValueError):
                partition(label, counts, [0])
        with self.assertRaises(ValueError):
            partition("factored-64", counts + Counter({("nep_geometry", 0): 1}), [0])

    def test_batch_nep_requires_one_matching_network(self):
        counts = Counter((k, 0) for k in (
            "neighbors", "nep_geometry", "nep_project_mixed", "nep_batch_128",
            "nep_backward_mixed", "nep_refine", "nep_assemble", "finish"))
        partition("batch-128", counts, [0])
        for label in ("mixed-128", "batch-64", "nep"):
            with self.assertRaises(ValueError):
                partition(label, counts, [0])
        for extra in ("nep_network_128", "nep_batch_128", "nep_batch_64", "nep_batch_factored_128"):
            with self.assertRaises(ValueError):
                partition("batch-128", counts + Counter({(extra, 0): 1}), [0])

    def test_local_network_owns_the_mixed_backward_pass(self):
        for width in (64, 128):
            name = f"nep_network_local_{width}"
            counts = Counter((k, 0) for k in (
                "neighbors", "nep_geometry", "nep_project_mixed", name,
                "nep_refine", "nep_assemble", "finish"))
            label = f"local-{width}"
            partition(label, counts, [0])
            partition(f"mixed-{width}", counts, [0])
            for key in counts:
                with self.assertRaises(ValueError):
                    partition(label, counts - Counter({key: 1}), [0])
            for extra in ("nep_backward_mixed", "nep_backward_factored",
                          f"nep_network_{width}", "nep_backward_short"):
                with self.assertRaises(ValueError):
                    partition(label, counts + Counter({(extra, 0): 1}), [0])
            with self.assertRaises(ValueError):
                partition(f"factored-{width}", counts, [0])
            split = counts.copy()
            split[f"nep_network_{width}", 0] = split.pop((name, 0))
            split["nep_backward_mixed", 0] = 1
            with self.assertRaises(ValueError):
                partition(label, split, [0])

    def test_batch_factored_requires_matching_geometry_edges_and_network(self):
        counts = Counter((k, 0) for k in (
            "neighbors", "nep_geometry_factored", "nep_project_factored", "nep_batch_factored_64",
            "nep_backward_factored", "nep_refine", "nep_assemble_groups", "finish"))
        partition("batch-factored-64", counts, [0])
        wrong = counts - Counter({("nep_assemble_groups", 0): 1})
        wrong["nep_assemble", 0] += 1
        with self.assertRaises(ValueError):
            partition("batch-factored-64", wrong, [0])
        for operation in ("project", "backward"):
            wrong = counts - Counter({(f"nep_{operation}_factored", 0): 1})
            wrong[f"nep_{operation}_mixed", 0] += 1
            with self.assertRaises(ValueError):
                partition("batch-factored-64", wrong, [0])
        for label in ("factored-64", "batch-64", "batch-factored-128", "nep"):
            with self.assertRaises(ValueError):
                partition(label, counts, [0])
        for key in counts:
            with self.assertRaises(ValueError):
                partition("batch-factored-64", counts - Counter({key: 1}), [0])

    def test_fused_kick_counts_once_for_each_of_two_stages(self):
        counts = Counter((k, 0) for k in (
            "neighbors", "nep_geometry", "nep_project_mixed", "nep_network_64",
            "nep_backward_mixed", "nep_refine", "drift", "nep_kick", "finish"))
        partition("mixed-64", counts, [0])
        for extra in ("kick", "nep_assemble", "nep_assemble_groups", "nep_kick"):
            with self.assertRaises(ValueError):
                partition("mixed-64", counts + Counter({(extra, 0): 1}), [0])

    def test_nep_force_needs_every_stage(self):
        counts = Counter((kernel, 0) for kernel in
                         ("neighbors", "nep_geometry", "nep_bonds_8", "nep_moments", "nep_neural",
                          "nep_invariants", "nep_derivatives", "nep_adjoint_2", "nep_backward_short",
                          "nep_assemble", "finish"))
        partition("nep", counts, [0])
        mono = counts.copy()
        mono["nep_mono_8", 0] = mono.pop(("nep_bonds_8", 0))
        for n in range(4):
            trial = mono + Counter({("nep_radial_map", 0): n})
            with self.assertRaises(ValueError):
                partition("radial-map", counts + Counter({("nep_radial_map", 0): n}), [0])
            if n == 2:
                partition("radial-map", trial, [0])
            else:
                with self.assertRaises(ValueError):
                    partition("radial-map", trial, [0])
            if n:
                with self.assertRaises(ValueError):
                    partition("nep", trial, [0])
        for key in counts:
            with self.assertRaises(ValueError, msg=key):
                partition("incomplete", counts - Counter({key: 1}), [0])

    def test_fork_and_join_wait_counts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.csv"
            for links, waits in [(2, 4), (1, 4), (2, 3)]:
                path.write_text("kind,name\n" + "api,cuCtxEnablePeerAccess\n" * links
                                + "api,cuStreamWaitEvent\n" * waits)
                if links == 2 and waits == 4:
                    check_peer_calls(path, 2, 1)
                else:
                    with self.assertRaises(ValueError):
                        check_peer_calls(path, 2, 1)
                with self.assertRaises(ValueError):
                    check_peer_calls(path, 0, 0)

    def test_inventory_covers_specializations_and_shared_kernels(self):
        table = ("## Operation inventory\n"
                 "| Force | CPU | SIMD | `bonds*`, `reduce` · Filter | pairs | bench |\n"
                 "| Kinetic | CPU | SIMD | `reduce` · Sum | dynamics | bench |\n")
        entries = {"bonds", "bonds_8", "reduce"}
        self.assertEqual(operation_map(table, entries),
                         {"bonds": ["Force"], "bonds_8": ["Force"], "reduce": ["Force", "Kinetic"]})
        for extra in [entries | {"unknown"}, {"reduce"}]:
            with self.assertRaises(ValueError):
                operation_map(table, extra)
        with self.assertRaises(ValueError):
            operation_map(table.replace("dynamics", ""), entries)

    def test_padding_and_adjacent_symbol(self):
        for version in (1, 2):
            for n in range(8):
                ptx = MARKER + b"8.5\n.target sm_89\n" + b"\n" * n
                self.assertEqual(ptx_payload(bundle(ptx, version=version)), ptx)

    def test_invalid_images_do_not_pass_on_the_strength_of_a_marker(self):
        valid = bundle(MARKER)
        for image in (MARKER, valid + valid, valid[:-1], bundle(MARKER, version=3),
                      bundle(MARKER, kind=0x200), bundle(MARKER, offset=80),
                      bundle(MARKER, offset=4096), bundle(MARKER + b"\0")):
            with self.assertRaises(ValueError):
                ptx_payload(image)


if __name__ == "__main__":
    unittest.main()
