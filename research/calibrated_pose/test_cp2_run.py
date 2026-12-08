"""Selection and inference isolation for checkpoint 2."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT / "code", ROOT / "research"):
    sys.path.insert(0, str(path))

from calibrated_pose.cp2_run import choose_step, validate_protocol, infer_runtime  # noqa: E402
from calibrated_pose.cp2 import SharedCalibrator  # noqa: E402
from calibrated_pose.contract import ObservationContract  # noqa: E402
from azimuth.geometry import look_at  # noqa: E402
from video_guided_pose.observations.keypoints import POINT_NAMES  # noqa: E402
import numpy as np


class RunnerTests(unittest.TestCase):
    def test_choose_step_uses_oof_only_and_earliest_tie(self):
        curves = {0: {"oof_mean_px": 15.0, "development_mean_px": 1.0},
                  50: {"oof_mean_px": 10.0, "development_mean_px": 50.0},
                  150: {"oof_mean_px": 10.0, "development_mean_px": 2.0}}
        self.assertEqual(choose_step(curves), 50)

    def test_protocol_rejects_overlap(self):
        protocol = {"folds": {"0": ["a"], "1": ["a"]}, "training_poses": 2}
        with self.assertRaises(ValueError):
            validate_protocol(protocol)

    def test_runtime_inference_needs_no_truth(self):
        cameras = [look_at(str(i), (3 * np.cos(i * 2), 3 * np.sin(i * 2), 1.5), (0, 0, 1))
                   for i in range(3)]
        point = np.array([0., 0., 1.])
        uv = np.stack([np.tile(camera.project(point)[0], (len(POINT_NAMES), 1))
                       for camera in cameras])
        conf = np.full((3, len(POINT_NAMES)), 0.8)
        valid = np.ones(conf.shape, dtype=bool)
        contract = ObservationContract.identity(cameras, uv, conf, valid)
        output = infer_runtime(contract, np.zeros((0, 3)), np.zeros((0, 3), dtype=int),
                               SharedCalibrator().state_dict())
        np.testing.assert_array_equal(output.uv_px, contract.uv_px)
        np.testing.assert_array_equal(output.final_reliability, contract.final_reliability)


if __name__ == "__main__":
    unittest.main()
