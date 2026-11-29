import unittest
from unittest.mock import patch

import numpy as np

from interaction_generation import coarse_delivery, stable_refiner


class StableRefinerTests(unittest.TestCase):
    def setUp(self):
        self.literal = np.zeros((55, 3), dtype=np.float32)
        self.literal[[4, 5], 0] = (1.4, 1.7)
        self.literal[21] = [2e-12, -5e-8, 0.5]
        self.literal[22, 0] = 0.01
        self.serialized = self.literal.copy()
        self.serialized[4, 1:] = (8.6756915e-19, -4.3378456e-18)
        self.serialized[5, 1:] = (1.7391443e-18, -6.521791e-18)
        self.serialized[12, 1] = -0.

    def test_canonical_ingress_collapses_only_unresolvable_components(self):
        normalized, receipt = stable_refiner.canonical_pose(self.serialized)
        self.assertEqual(normalized.tobytes(), self.literal.tobytes())
        self.assertEqual(receipt["normalized_components"], [[4, 1], [4, 2], [5, 1], [5, 2], [12, 1]])
        self.assertEqual(normalized[21].tobytes(), self.serialized[21].tobytes())
        self.assertEqual(normalized[22].tobytes(), self.serialized[22].tobytes())
        self.assertNotEqual(normalized.tobytes(), self.serialized.tobytes())
        self.assertEqual(stable_refiner.canonical_pose(normalized)[0].tobytes(), normalized.tobytes())

    def test_same_solver_inputs_through_refine(self):
        t = np.array([0.12, -0.05, 0.0], dtype=np.float32)
        paired_calls = []

        def solver(body, verifier, cad, q, translation, contacts, *, mode, shared_graph_fallback):
            paired_calls.append((q.tobytes(), translation.tobytes(), tuple(contacts), mode))
            return dict(status="pass", q=q, t=translation, report={"status": "pass"})

        with patch.object(coarse_delivery, "_refine_once", solver):
            for pose in (self.literal, self.serialized):
                coarse_delivery.refine(None, None, None, pose, t, ("contact",), mode=coarse_delivery.PRESERVE)
            coarse_delivery.refine(None, None, None, self.literal, t, ("contact",))
        self.assertEqual(paired_calls[0], paired_calls[1])
        self.assertEqual(paired_calls[0][1], t.tobytes())
        self.assertEqual(paired_calls[0][3], coarse_delivery.PRESERVE)
        self.assertEqual(paired_calls[2][3], coarse_delivery.ALLOW_FALLBACK)

    def test_rejects_nonfinite_pose(self):
        self.serialized[0, 0] = np.inf
        with self.assertRaises(ValueError):
            stable_refiner.canonical_pose(self.serialized)

    def test_certified_jaw_ingress_can_restore_the_original_solve(self):
        closed_terminal = {"status": "fail", "certificate": "closed_terminal"}
        closed_ingress = {"status": "fail", "certificate": "closed_ingress"}
        physical = {"status": "pass", "certificate": "opened_terminal"}
        opened = self.literal.copy()
        opened[22, 0] = np.deg2rad(1.5)
        t = np.zeros(3, dtype=np.float32)
        graph = ("contact",)
        results = []
        for q, report in ((self.literal, closed_terminal), (opened, physical)):
            results.append(dict(status=report["status"], q=q, t=t, report=report, raw_report=closed_ingress,
                                trace=[], p15_trace=[], fallback_used=False))
        with (patch.object(coarse_delivery, "_refine_once", side_effect=results) as solve,
              patch.object(stable_refiner.jaw_cleanup, "clean",
                           side_effect=[(self.literal, closed_terminal, {"applied": False}),
                                        (opened, physical, {"applied": True})])):
            result = coarse_delivery.refine(None, None, None, self.literal, t, graph, mode=coarse_delivery.PRESERVE)
        self.assertEqual(solve.call_count, 2)
        self.assertEqual(solve.call_args.args[3].tobytes(), opened.tobytes())
        self.assertIs(result["raw_report"], closed_ingress)
        self.assertTrue(result["preserving_direct"])
        self.assertTrue(result["jaw_ingress_retry"]["selected"])
        self.assertAlmostEqual(result["max_nonroot_delta_deg"], 1.5 - np.rad2deg(.01), places=5)
