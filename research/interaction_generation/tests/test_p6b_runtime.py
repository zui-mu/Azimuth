import unittest

import numpy as np

from interaction_generation.p6b_runtime import ARM_JOINTS, OFF, _splice_local, candidate_names, grouped_gate


class BraceRuntimeTests(unittest.TestCase):
    def test_visible_main_and_no_geometric_counterexample(self):
        def view(status):
            return dict(status=status)

        self.assertEqual(grouped_gate([view('pass'), view('insufficient_evidence')]), 'pass')
        self.assertEqual(grouped_gate([view('pass'), view('reject')]), 'reject')
        self.assertEqual(grouped_gate([view('insufficient_evidence'), view('pass')]),
                         'insufficient_evidence')

    def test_b_legacy_slots_and_closure_stay_within_existing_cap(self):
        a = candidate_names('A_clean_multi', False)
        b = candidate_names('A_plus_B_local', True)
        self.assertEqual(len(a), 4)
        self.assertEqual(len(b), 4)
        self.assertEqual(a[:2], b[:2])
        self.assertNotEqual(a[3], b[3])
        self.assertEqual(candidate_names('A_plus_B_local', False)[3], 'B_prior_unavailable')
        self.assertFalse(OFF.enabled)

    def test_b_local_edits_are_bounded_and_leave_other_chains_byte_identical(self):
        source = np.zeros((55, 3), dtype=np.float32)
        prior = np.ones_like(source)
        result = _splice_local(source, prior)
        other = np.setdiff1d(np.arange(len(source)), ARM_JOINTS)
        self.assertEqual(result[other].tobytes(), source[other].tobytes())
        angles = np.rad2deg(np.linalg.norm(result[list(ARM_JOINTS)], axis=1))
        np.testing.assert_allclose(angles, [20, 20, 25, 25], atol=1.e-5)
