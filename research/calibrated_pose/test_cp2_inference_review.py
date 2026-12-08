"""Small contract tests for the inference-only CP2 audit."""

import unittest

from calibrated_pose.cp2_inference_review import paired_matrix, reliability_summary


def receipt(case, pelvis):
    score = {"pelvis_mm": pelvis, "joints21_root_relative_mm": pelvis + 1,
             "mpjpe55_mm": pelvis + 2}
    return {"case": case, "g1": score, "contour": score, "failure": None}


class InferenceReviewTests(unittest.TestCase):
    def test_matrix_requires_identical_denominator(self):
        with self.assertRaisesRegex(ValueError, "denominator"):
            paired_matrix({"a": [receipt("p1", 1)], "b": [receipt("p2", 2)]}, ["p1"])

    def test_matrix_reports_completion_and_means(self):
        result = paired_matrix({"a": [receipt("p1", 2), receipt("p2", 4)]}, ["p1", "p2"])
        self.assertEqual(result["a"]["g1_completed"], 2)
        self.assertEqual(result["a"]["g1_pelvis_mean_mm"], 3)

    def test_reliability_excludes_invalid_slots(self):
        import numpy as np
        result = reliability_summary(np.array([.8, .4]), np.array([.8, .1]),
                                     np.array([True, False]))
        self.assertEqual(result["valid_slots"], 1)
        self.assertEqual(result["ratio"]["median"], 1.0)


if __name__ == "__main__":
    unittest.main()
