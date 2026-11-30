import unittest

import numpy as np

from interaction_generation import p4_stage2_pilot as pilot
from interaction_generation.p4_protection import CertifiedCandidate


class PilotTests(unittest.TestCase):
    def test_fixed_selection_and_repeatable_perturbations(self):
        self.assertEqual(len(pilot.CHAIRS), 2)
        self.assertEqual(len(pilot.PROBES), 6)
        q, t = np.zeros((55, 3), np.float32), np.zeros(3, np.float32)
        a, b = pilot.perturb(q, t, 'fixture', 5, 30)
        np.testing.assert_allclose(np.linalg.norm(b), .030, atol=1e-8)
        np.testing.assert_array_equal(a[22:], q[22:])
        self.assertEqual(a[4, 1:].tolist(), [0., 0.])
        self.assertAlmostEqual(np.rad2deg(np.sqrt(np.mean(np.sum(a[1:22] ** 2, axis=1)))), 5.)
        for original, duplicate in zip((a, b), pilot.perturb(q, t, 'fixture', 5, 30)):
            np.testing.assert_array_equal(original, duplicate)

    def test_protection_reports_index_into_one_shared_trajectory(self):
        q, t = np.zeros((55, 3), np.float32), np.zeros(3, np.float32)
        accepted = CertifiedCandidate(q, t, True, True)
        terminal = CertifiedCandidate(q, t, False, False)
        arms = pilot.select_arms([accepted, terminal], 'B0', 'P')
        self.assertEqual(arms['B0']['reason'], 'failed')
        self.assertEqual(arms['B0']['selected_step'], 1)
        self.assertEqual(arms['P']['selected_step'], 0)
        self.assertEqual(arms['P']['reason'], 'rollback_preserved')

    def test_support_split_and_forecast_boundaries(self):
        self.assertFalse(pilot.needs_support_split({'support_checks': 4, 'support_rejected': 4}))
        self.assertTrue(pilot.needs_support_split({'support_checks': 10, 'support_rejected': 3}))
        self.assertFalse(pilot.needs_support_split({'support_checks': 10, 'support_rejected': 2}))
        estimate = pilot.forecast(2., 4., 30, 100)
        self.assertEqual(estimate['total_budget_units'], 2224)
        self.assertEqual(estimate['independent_searches'], 1112)
        self.assertEqual(estimate['replaying_each_arm_serial_s'], 6672.)
        self.assertEqual(estimate['sharing_protection_pairs_serial_s'], 3336.)
        self.assertEqual(estimate['compact_receipts_estimated_bytes'], 72280)

    def test_support_denominators_and_admission_count(self):
        stats = pilot.support_stats(dict(support_checks=5, support_rejected=2, events=[{}] * 8))
        self.assertEqual(stats['admitted'], 3)
        self.assertEqual(stats['fraction_of_all_trials'], .25)
        self.assertEqual(stats['fraction_of_lp_checks'], .40)
        self.assertIsNone(pilot.support_stats({})['fraction_of_lp_checks'])


if __name__ == '__main__':
    unittest.main()
