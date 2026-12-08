"""Checkpoint-2 observation-calibration contract tests."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "code", ROOT / "research"):
    sys.path.insert(0, str(path))

from calibrated_pose.cp2 import (  # noqa: E402
    SharedCalibrator, apply_predictions, group_folds, simple_offset,
)
from calibrated_pose.contract import ObservationContract  # noqa: E402
from azimuth.geometry import look_at  # noqa: E402
from video_guided_pose.observations.keypoints import POINT_NAMES  # noqa: E402


class Checkpoint2Tests(unittest.TestCase):
    def setUp(self):
        cameras = [look_at(str(i), (3 * np.cos(i), 3 * np.sin(i), 1.5), (0, 0, 1))
                   for i in range(3)]
        uv = np.full((3, len(POINT_NAMES), 2), 100.0)
        conf = np.full((3, len(POINT_NAMES)), 0.8)
        valid = np.ones((3, len(POINT_NAMES)), dtype=bool)
        self.contract = ObservationContract.identity(cameras, uv, conf, valid)

    def test_group_folds_keep_source_family_together(self):
        rows = [{"pose_id": name, "source_family": family} for name, family in
                (("a", "x"), ("a2", "x"), ("b", "y"), ("c", "z"))]
        folds = group_folds(rows, 2)
        self.assertEqual(len(folds), 2)
        self.assertTrue(any({"a", "a2"}.issubset(set(fold)) for fold in folds))

    def test_zero_model_is_identity(self):
        model = SharedCalibrator()
        prediction = model(torch.zeros((2, 26)))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 963)
        self.assertTrue(torch.equal(prediction, torch.zeros_like(prediction)))

    def test_simple_offset_is_train_only_mean(self):
        local = np.array([[[[0.1, 0.02]]], [[[0.2, 0.04]]]])
        mask = np.ones_like(local, dtype=bool)
        mean = simple_offset(local, mask)
        np.testing.assert_allclose(mean[0], [0.15, 0.03])

    def test_invalid_axis_and_lateral_conflict_cannot_move_pixel(self):
        frames = [{"axis_valid": True, "sign_valid": False,
                   "length_px": 100.0, "up": np.array([0., -1.]),
                   "right": np.array([1., 0.])} for _ in range(3)]
        pred = np.zeros((3, len(POINT_NAMES), 3))
        pred[..., 0] = 0.1
        pred[..., 1] = 0.2
        updated = apply_predictions(self.contract, frames, pred, offset=True, weight=True)
        np.testing.assert_allclose(updated.uv_px[0, 0], [100., 90.])
        np.testing.assert_allclose(updated.final_reliability, self.contract.raw_confidence)
        frames[1] = {**frames[1], "axis_valid": False}
        updated = apply_predictions(self.contract, frames, pred, offset=True, weight=False)
        np.testing.assert_allclose(updated.uv_px[1], self.contract.uv_px[1])


if __name__ == "__main__":
    unittest.main()
