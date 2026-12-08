import unittest

import numpy as np

from .visible_silhouette import visible_clay_mask


class VisibleMaskTests(unittest.TestCase):
    def test_shadow_and_blue_cad_excluded_but_hand_over_table_preserved(self):
        empty = np.full((30, 30, 3), 220, dtype=np.uint8)
        empty[8:18] = [65, 130, 198]
        rgb = empty.copy()
        rgb[1:6, 1:6] = [140, 140, 141]
        rgb[8:12, 2:7] = [71, 136, 207]
        rgb[11:16, 11:16] = [196, 174, 155]
        rgb[18:25, 15:23] = [177, 157, 140]
        actual = visible_clay_mask(rgb, empty)
        expected = np.zeros(rgb.shape[:2], dtype=bool)
        expected[11:16, 11:16] = True
        expected[18:25, 15:23] = True
        np.testing.assert_array_equal(actual, expected)
