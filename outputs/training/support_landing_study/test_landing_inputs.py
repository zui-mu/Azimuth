import unittest

from landing_inputs import worst_failures


class LandingInputSelectionTests(unittest.TestCase):
    def test_duplicate_pose_uses_largest_gap_across_treatments(self):
        archive = {
            "A": {"1": {"highest_expected_support_gap_mm": {"a": 90.}}},
            "B": {"1": {"highest_expected_support_gap_mm": {"a": 10., "b": 12.}}},
            "C": {"2": {"highest_expected_support_gap_mm": {"a": 20., "b": 10.}}}
        }
        self.assertEqual(worst_failures(archive), {"a": (20., "C", 2), "b": (12., "B", 1)})

    def test_equal_gap_uses_mode_and_seed_order(self):
        archive = {
            "C": {"1": {"highest_expected_support_gap_mm": {"a": 10.}}},
            "B": {"3": {"highest_expected_support_gap_mm": {"a": 10.}},
                  "2": {"highest_expected_support_gap_mm": {"a": 10.}}},
        }
        self.assertEqual(worst_failures(archive), {"a": (10., "B", 2)})


if __name__ == "__main__":
    unittest.main()
