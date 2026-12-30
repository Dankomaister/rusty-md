"""Regression checks for CUDA artifacts and trace accounting, without a GPU."""
from collections import Counter
from pathlib import Path
import struct
import tempfile
import unittest

from check_cuda_binary import MARKER, ptx_payload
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

    def test_nep_force_needs_every_stage(self):
        counts = Counter((kernel, 0) for kernel in
                         ("neighbors", "nep_geometry", "nep_bonds_8", "nep_moments", "nep_neural",
                          "nep_invariants", "nep_derivatives", "nep_adjoint_2", "nep_backward_short",
                          "nep_assemble", "finish"))
        partition("nep", counts, [0])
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
