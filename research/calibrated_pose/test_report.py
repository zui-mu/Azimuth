"""Scorecard contract independent of the expensive pose fitter."""

import unittest

from calibrated_pose.report import observation_totals, split_stats


class ScorecardTests(unittest.TestCase):
    def test_shared_observation_errors_and_root_relative_are_primary(self):
        rows = [{"split": "train", "arms": {
            "A": {"observation": {"restored": 2, "missing": 1, "error_gt_100mm": 1,
                                  "rows": [{"joint": "a", "restored": True, "error_mm": 10},
                                           {"joint": "b", "restored": True, "error_mm": 110},
                                           {"joint": "c", "restored": False, "error_mm": None}]},
                  "g1": {"pelvis_mm": 10, "joints21_mm": 20,
                         "joints21_root_relative_mm": 30, "mpjpe55_mm": 40}},
            "B": {"observation": {"restored": 2, "missing": 1, "error_gt_100mm": 0,
                                  "rows": [{"joint": "a", "restored": True, "error_mm": 20},
                                           {"joint": "b", "restored": True, "error_mm": 90},
                                           {"joint": "c", "restored": False, "error_mm": None}]},
                  "g1": {"pelvis_mm": 12, "joints21_mm": 15,
                         "joints21_root_relative_mm": 35, "mpjpe55_mm": 45}}}}]
        obs = observation_totals(rows, "train", "A")
        self.assertEqual(obs["total"], 3)
        self.assertEqual(obs["common_restored"], 2)
        self.assertEqual(obs["common_error_median_mm"], 60)
        self.assertAlmostEqual(obs["common_error_p90_mm"], 100)
        stats = split_stats(rows, "train", "A", "g1")
        self.assertEqual(stats["primary_root_relative21_median_mm"], 30)
        self.assertEqual(stats["mpjpe55_median_mm"], 40)


if __name__ == "__main__":
    unittest.main()
