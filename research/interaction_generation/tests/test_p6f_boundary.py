"""A table/person interface needs surface evidence on the correct side of the rim."""
import unittest

import numpy as np

from interaction_generation.p6e_rim import measure_rim


def person_behind_rim(offset, occluding_hand=False):
    shape = (180, 240)
    rgb = np.full((*shape, 3), 242, np.uint8)
    table = np.zeros(shape, bool)
    table[80:160, 16:224] = True
    rim = np.zeros(shape, bool)
    rim[80, 44:196] = True
    person = np.zeros(shape, bool)
    person[10:80+offset, 25:215] = True
    rgb[table] = [85, 135, 165]
    rgb[person] = [65, 59, 53]
    # A bright belt crosses the expected edge when the real tabletop is displaced.
    rgb[76:80, 25:215] = [148, 133, 126]
    hand = np.zeros(shape, bool)
    if occluding_hand:
        hand[63:90, 20:218] = True
        person |= hand
        rgb[hand] = [205, 151, 117]
    return rgb, table, rim, person, hand


class InterfaceTests(unittest.TestCase):
    def gate(self, offset=0, hand=False):
        rgb, table, rim, person, limb = person_behind_rim(offset, hand)
        return measure_rim(rgb, table, rim, person, tabletop=table, limb=limb)

    def test_person_behind_rim_valid(self):
        result = self.gate()
        self.assertEqual(result['status'], 'pass')
        self.assertGreaterEqual(result['local']['boundary_matched_pixels'], 100)
        self.assertLessEqual(result['local']['mean_edge_px'], 6)

    def test_person_behind_rim_warped(self):
        for shift in (10, 12):
            with self.subTest(shift=shift):
                result = self.gate(shift)
                self.assertEqual(result['status'], 'reject')
                self.assertGreater(result['local']['median_edge_px'], 6)
                self.assertLess(result['local']['inlier_fraction'], .25)

    def test_hand_covering_entire_rim_supplies_no_boundary(self):
        result = self.gate(0, True)
        self.assertEqual(result['status'], 'insufficient_evidence')
        self.assertEqual(result['local']['boundary_matched_pixels'], 0)

    def test_table_coloured_belt_inside_person_cannot_supply_a_rim(self):
        rgb, table, rim, person, limb = person_behind_rim(12)
        rgb[80:88, 25:215] = rgb[110, 100]
        result = measure_rim(rgb, table, rim, person, tabletop=table, limb=limb)
        self.assertEqual(result['status'], 'reject')
        self.assertEqual(result['local']['inlier_pixels'], 0)
