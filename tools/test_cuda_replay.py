"""Controls for the untimed replay of release trajectories."""
import math
import unittest

from cuda_replay import check_work, compare, md, selected


class ReplayTests(unittest.TestCase):
    def test_require_the_measured_work_on_each_build(self):
        work = dict(active="3", atoms="4", entries="18", rebuilds="12",
                    final_kinetic="11.123456789012")
        check_work(work, work.copy())
        for key in work:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                check_work({**work, key: "0"}, work)

    def test_mixed_request_with_double_projection_gets_fp64_limits(self):
        case = md.Case("nep:test", 8)
        base = dict(nep_neural=8, nep_geometry=8)
        for kernel in ("nep_bonds", "nep_mono", "nep_bonds_8", "nep_mono_12"):
            self.assertEqual(selected(case, {**base, kernel: 8}, 3), "fp64")
            with self.assertRaises(ValueError):
                selected(case, {**base, kernel: 7}, 3)
        mixed = dict(nep_geometry_factored=8, nep_project_factored=8, nep_network_128=8,
                     nep_refine=8, nep_backward_factored=8)
        self.assertEqual(selected(case, mixed, 3), "mixed")
        for key in mixed:
            incomplete = mixed.copy()
            del incomplete[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                selected(case, incomplete, 3)
        with self.assertRaises(ValueError):
            selected(case, {**mixed, "nep_mono": 8}, 3)

    def test_pair_requires_its_own_force_kernel(self):
        for kind, kernel in (("lj", "lennard_jones"), ("morse", "morse")):
            case = md.Case(kind + ":test", 8)
            self.assertEqual(selected(case, {kernel + "_kick": 8}, 0), "pair")
            with self.assertRaises(ValueError):
                selected(case, {"kick": 8}, 0)

    def test_check_all_components_and_reject_nonfinite_inputs(self):
        zero = [0.] * 16
        limits = [4e-6] + [2e-5] * 9 + [1e-4] * 6
        self.assertEqual(compare(limits, zero, "mixed", 2)["violations"], 0)
        over = [math.nextafter(x, math.inf) for x in limits]
        self.assertEqual(compare(over, zero, "mixed", 2)["violations"], 16)
        self.assertEqual(compare(limits, zero, "fp64", 2)["violations"], 16)
        with self.assertRaisesRegex(ValueError, "component count"):
            compare(zero[:-1], zero[:-1], "mixed", 2)
        for x in (math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                compare(zero, [*zero[:-1], x], "pair", 2)
