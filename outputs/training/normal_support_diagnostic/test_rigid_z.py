import unittest

from rigid_z import allowable_shift, candidate


class RigidVerticalInterval(unittest.TestCase):
    def test_feasible_shift_raises_both_feet_without_leaving_seat(self):
        result = allowable_shift([-2., -.9], -2., 1.)
        self.assertTrue(result["feasible"])
        self.assertAlmostEqual(result["feasible_shift_mm"][0], 1.9)
        self.assertAlmostEqual(result["feasible_shift_mm"][1], 4.)
        self.assertAlmostEqual(candidate(result["feasible_shift_mm"]), 1.901)

    def test_incompatible_feet_and_different_ground_minimum(self):
        result = allowable_shift([-6., 0.], -7., 0.)
        self.assertFalse(result["feasible"])
        self.assertIn("foot_height_difference", result["reasons"])
        self.assertIn("ground_vs_support", result["reasons"])

    def test_geometry_blocks_undetected_seat_footprint(self):
        result = allowable_shift([0.], 0., None)
        self.assertFalse(result["feasible"])
        self.assertEqual(result["reasons"], ["seat_footprint_missing"])

    def test_feet_window_and_seat_window_can_be_individually_valid(self):
        result = allowable_shift([1., 2.], 1., 7.)
        self.assertFalse(result["feasible"])
        self.assertIn("seat_vs_support", result["reasons"])

    def test_preserve_when_zero_inside_and_choose_nearest_negative(self):
        self.assertEqual(candidate([-1., 1.]), 0.)
        self.assertAlmostEqual(candidate([-4., -2.]), -2.001)


if __name__ == "__main__":
    unittest.main()
