import unittest

import numpy as np

from interaction_generation.p5d_autopsy import depth_distribution, pair_comparison, region


class AutopsyTests(unittest.TestCase):
    def test_face_identity_distinguishes_persistent_and_new(self):
        result = pair_comparison({(1, 2): 1.}, {(1, 2): .1, (5, 7): .2})
        self.assertEqual((result['persistent'], result['new'], result['cleared']), (1, 1, 0))
        self.assertTrue(result['max_depth_reduced'])

    def test_histogram_thresholds_and_side_labels(self):
        self.assertEqual(depth_distribution(np.array([.2, .5, 1.]))['bins'], [.3333333333333333]*3)
        self.assertEqual(region(7, 10), 'distal_foot')
        self.assertEqual(region(4, 1), 'thigh×shin')
        self.assertEqual(region(22, 12), 'head×jaw')
