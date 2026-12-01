import unittest

import numpy as np

from interaction_generation.p6b_image_gate import measure


class BraceImageGateTests(unittest.TestCase):
    def test_local_warp_and_unknown_are_different(self):
        shape = (130, 180)
        cad = np.zeros(shape, bool)
        cad[36:111, 24:156] = True
        rim = np.zeros(shape, bool)
        rim[58, 35:145] = True
        clean = np.zeros((*shape, 3), np.uint8)
        clean[:] = 245
        clean[cad] = (78, 137, 192)
        clean[58:111, 24:156] = (38, 72, 105)
        empty_mask = np.zeros(shape, bool)
        normal = measure(clean, cad, rim, empty_mask)
        self.assertEqual(normal['status'], 'pass')
        warped = clean.copy()
        warped[58:72, 24:156] = clean[57, 38]
        displaced = measure(warped, cad, rim, empty_mask)
        self.assertEqual(displaced['status'], 'reject')
        self.assertGreater(displaced['local']['median_edge_px'], 6.)
        occluded = empty_mask.copy()
        occluded[45:75, 29:151] = True
        self.assertEqual(measure(clean, cad, rim, occluded)['status'], 'insufficient_evidence')
