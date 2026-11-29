import unittest
from unittest.mock import Mock, patch

import numpy as np

from interaction_generation.coarse_delivery import refine


class DeliveryModeTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((55, 3), dtype=np.float32)
        self.t = np.zeros(3, dtype=np.float32)
        self.cad = Mock(closed=True)
        self.contacts = [{"role": "support", "samples": [1]}]

    def test_direct_disables_both_foundation_reseeds(self):
        certificate = {"status": "fail"}
        baseline = dict(status="fail", report=certificate, raw_report=certificate,
                        foundation=None, upper_init=None, q=self.q, t=self.t)
        with patch("interaction_generation.coarse_delivery.robust_refiner.refine", return_value=baseline) as old, \
             patch("interaction_generation.coarse_delivery.constrained_restart", return_value=(None, [])), \
             patch("interaction_generation.coarse_delivery.contact_graph_reseed") as reseed, \
             patch("interaction_generation.coarse_delivery.lift", return_value=(None, [])), \
             patch("interaction_generation.stable_refiner.jaw_cleanup.clean",
                   return_value=(self.q, certificate, {"applied": False})):
            result = refine(None, None, self.cad, self.q, self.t, self.contacts, mode="preserve")
            self.assertEqual(old.call_args.kwargs["config"].seat_fallback_starts, 0)
            reseed.assert_not_called()
            self.assertFalse(result["delivered"])

    def test_physical_success_is_separate_from_drift_policy(self):
        q = self.q.copy()
        q[10, 0] = np.deg2rad(31.)
        baseline = dict(status="pass", report={"status": "pass"}, foundation=None,
                        upper_init=None, q=q, t=self.t)
        with patch("interaction_generation.coarse_delivery.robust_refiner.refine", return_value=baseline):
            direct = refine(None, None, self.cad, self.q, self.t, self.contacts, mode="preserve")
            fallback = refine(None, None, self.cad, self.q, self.t, self.contacts, mode="allow_fallback")
        self.assertTrue(direct["physical_passed"])
        self.assertFalse(direct["delivered"])
        self.assertFalse(direct["preserving_direct"])
        self.assertTrue(fallback["delivered"])


if __name__ == "__main__":
    unittest.main()
