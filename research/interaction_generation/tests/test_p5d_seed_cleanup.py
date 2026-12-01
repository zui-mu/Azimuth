import unittest

import numpy as np

from interaction_generation.p5d_seed_cleanup import free_shoulders, opened_shoulders, select_candidate


class SeedCleanupTests(unittest.TestCase):
    def test_only_declared_free_and_colliding_shoulders_move(self):
        active = free_shoulders([{'body_part': 'left_palm', 'role': 'touch'}], [(9, 16), (9, 17)])
        self.assertEqual(active, (1,))
        q = np.zeros((55, 3), dtype=np.float32)
        changed = opened_shoulders(q, active, 20.)
        np.testing.assert_array_equal(np.flatnonzero(np.any(q != changed, axis=1)), [17])
        self.assertAlmostEqual(float(np.rad2deg(changed[17, 2])), -20., places=5)

    def test_smaller_self_count_never_overrides_an_existing_pass(self):
        old = {'count': 10, 'proof': {'contacts': 'pass', 'support': 'pass'}}
        unsafe = {'count': 1, 'proof': {'contacts': 'fail', 'support': 'pass'}}
        safe = {'count': 2, 'proof': {'contacts': 'pass', 'support': 'pass'}}
        self.assertIs(select_candidate(old, [unsafe, safe]), safe)
        self.assertIs(select_candidate(old, [unsafe]), old)
