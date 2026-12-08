"""Contracts for fixed-support checkpoint-2 fidelity experiment."""

import unittest

import numpy as np

from azimuth.geometry import look_at
from calibrated_pose.cp2_fidelity import apply_fidelity_offsets, fixed_refit_joint, refit_or_raw, select_checkpoint
from calibrated_pose.contract import ObservationContract


class FixedSupportTests(unittest.TestCase):
    def test_zero_offset_reuses_raw_triangulation_exactly(self):
        raw = {"left_knee": {"point_m": [1., 2., 3.], "support": ["a", "b"]}}
        xy = np.zeros((2, 1, 2))
        result = refit_or_raw([], xy, xy.copy(), np.ones((2, 1)),
                              np.ones((2, 1), dtype=bool), raw, ["left_knee"])
        self.assertIs(result, raw)

    def test_inference_ignores_learned_reliability_and_caps_offset(self):
        valid = np.ones((1, 12), dtype=bool)
        pixels = np.zeros((1, 12, 2), dtype=float)
        conf = np.full((1, 12), .7)
        contract = ObservationContract.identity([object()], pixels, conf, valid)
        frame = {"axis_valid": True, "sign_valid": True,
                 "length_px": 100., "up": np.array([0., -1.]),
                 "right": np.array([1., 0.])}
        prediction = np.full((1, 12, 3), [0., 1., -20.])
        updated = apply_fidelity_offsets(contract, [frame], prediction)
        self.assertAlmostEqual(updated.uv_px[0, 0, 0], 10.)
        np.testing.assert_allclose(updated.final_reliability, conf)

    def test_corrected_pixels_keep_raw_support_pair(self):
        point = np.array([0.1, 0.1, 0.9])
        cameras = [look_at(str(i), pos, (0, 0, 0.9)) for i, pos in
                   enumerate(((2, 0, 1.5), (0, 2, 1.5), (-2, 0, 1.5)))]
        pixels = {c.id: c.project(point)[0] for c in cameras}
        pixels["2"] = pixels["2"] + np.array([300, 0])
        before = fixed_refit_joint(cameras, pixels, {c.id: .8 for c in cameras}, ["0", "1"])
        pixels["0"] = pixels["0"] + np.array([4, 0])
        after = fixed_refit_joint(cameras, pixels, {c.id: .8 for c in cameras}, ["0", "1"])
        self.assertEqual(before["support"], ["0", "1"])
        self.assertEqual(after["support"], ["0", "1"])
        self.assertNotEqual(before["point_m"], after["point_m"])

    def test_missing_support_never_filled(self):
        self.assertEqual(fixed_refit_joint([], {}, {}, [])["status"], "insufficient_views")


class SelectionTests(unittest.TestCase):
    def test_incomplete_checkpoint_cannot_win(self):
        scores = {0: {"completed": 20, "pelvis_median": 50, "relative21_median": 50,
                      "max_relative21_regression": 0},
                  50: {"completed": 19, "pelvis_median": 1, "relative21_median": 1,
                       "max_relative21_regression": 0}}
        self.assertEqual(select_checkpoint(scores, 50, 50), 0)

    def test_large_pose_regression_can_outweigh_median_gain(self):
        scores = {0: {"completed": 20, "pelvis_median": 50, "relative21_median": 50,
                      "max_relative21_regression": 0},
                  50: {"completed": 20, "pelvis_median": 40, "relative21_median": 40,
                       "max_relative21_regression": 40}}
        self.assertEqual(select_checkpoint(scores, 50, 50), 0)


if __name__ == "__main__":
    unittest.main()
