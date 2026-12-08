"""Stage 1 unit tests: unified observation contract."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from azimuth.geometry import look_at  # noqa: E402
from calibrated_pose.contract import ObservationContract  # noqa: E402
from video_guided_pose.geometry.coarse import triangulate  # noqa: E402
from video_guided_pose.observations.keypoints import JOINT_IDS, POINT_NAMES  # noqa: E402


def synthetic(views=3):
    cameras = [look_at(f"c{i}", (4 * np.cos(a), 4 * np.sin(a), 1.2), (0, 0, 0.9))
               for i, a in enumerate(np.linspace(0, 2 * np.pi, views, endpoint=False))]
    point = np.array([-0.1, 0.35, 1.05])
    uv = np.zeros((views, len(POINT_NAMES), 2))
    confidence = np.zeros((views, len(POINT_NAMES)))
    valid = np.ones((views, len(POINT_NAMES)), dtype=bool)
    for i, camera in enumerate(cameras):
        pixel, _ = camera.project(point + np.array([0.0, 0.0, 0.02 * i]))
        uv[i] = pixel
        confidence[i] = 0.6 + 0.1 * i
    return cameras, uv, confidence, valid


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.cameras, self.uv, self.confidence, self.valid = synthetic()
        self.contract = ObservationContract.identity(self.cameras, self.uv,
                                                    self.confidence, self.valid)

    def test_identity_triangulation_matches_confidence_weights(self):
        results_contract = triangulate(self.cameras, self.uv,
                                       self.contract.final_reliability,
                                       self.contract.effective_valid())
        results_reference = triangulate(self.cameras, self.uv, self.confidence, self.valid)
        self.assertEqual(set(results_contract), set(results_reference))
        for name in POINT_NAMES:
            self.assertEqual(results_contract[name]["status"], results_reference[name]["status"])
            self.assertEqual(results_contract[name]["support"], results_reference[name]["support"])
            if results_contract[name]["point_m"] is not None:
                np.testing.assert_array_equal(np.asarray(results_contract[name]["point_m"]),
                                              np.asarray(results_reference[name]["point_m"]))

    def test_reliability_reaches_triangulation_and_fit(self):
        results = triangulate(self.cameras, self.uv, self.contract.final_reliability,
                              self.contract.effective_valid())
        base_targets = self.contract.fitting_targets(results)
        # Pick a joint whose first camera is actually used, so one weight reaches both consumers.
        camera_index, joint = None, None
        for index, name in enumerate(POINT_NAMES):
            support = results[name]["support"]
            if support and self.cameras[0].id in support:
                camera_index, joint = 0, index
                break
        self.assertIsNotNone(joint, "no joint supported by the first camera")
        reliability = self.contract.final_reliability.copy()
        reliability[camera_index, joint] *= 0.25
        modified = self.contract.with_reliability(reliability)
        modified_targets = modified.fitting_targets(results)

        def row_weight(targets, camera_index, joint_index):
            mask = (targets.camera_indices == camera_index) & (targets.joint_indices == joint_index)
            self.assertTrue(bool(mask.any()))
            return float(targets.weights[mask][0])

        joint_id = JOINT_IDS[joint]
        self.assertAlmostEqual(row_weight(modified_targets, camera_index, joint_id)
                               / row_weight(base_targets, camera_index, joint_id), 0.25, places=12)
        # Hip factor is applied exactly once regardless of reliability.
        hip = POINT_NAMES.index("left_hip")
        hip_support = results["left_hip"]["support"]
        if hip_support:
            index = [camera.id for camera in self.cameras].index(hip_support[0])
            self.assertAlmostEqual(row_weight(base_targets, index, JOINT_IDS[hip])
                                   / float(self.confidence[index, hip]), 0.12, places=6)
        shoulder = POINT_NAMES.index("left_shoulder")
        shoulder_support = results["left_shoulder"]["support"]
        if shoulder_support:
            index = [camera.id for camera in self.cameras].index(shoulder_support[0])
            self.assertAlmostEqual(row_weight(base_targets, index, JOINT_IDS[shoulder])
                                   / float(self.confidence[index, shoulder]), 1.0, places=6)
        # A reliability change must also change the triangulation weight.
        changed = triangulate(self.cameras, self.uv, modified.final_reliability,
                              modified.effective_valid())
        self.assertNotEqual(changed[POINT_NAMES[joint]]["point_m"],
                            results[POINT_NAMES[joint]]["point_m"])

    def test_uniform_scale_is_normalization_invariant(self):
        results = triangulate(self.cameras, self.uv, self.contract.final_reliability,
                              self.contract.effective_valid())
        targets = self.contract.fitting_targets(results)
        scaled = self.contract.with_reliability(self.contract.final_reliability * 4.0)
        scaled_targets = scaled.fitting_targets(results)
        joints = torch.zeros((55, 3), dtype=torch.float32, requires_grad=True)
        base = targets.loss(joints)
        base.backward(retain_graph=True)
        base_grad = joints.grad.clone()
        joints.grad = None
        other = torch.zeros((55, 3), dtype=torch.float32, requires_grad=True)
        scaled_loss = scaled_targets.loss(other)
        scaled_loss.backward()
        self.assertEqual(float(base.detach()), float(scaled_loss.detach()))
        self.assertTrue(torch.equal(base_grad, other.grad))

    def test_zero_reliability_is_treated_as_not_observed(self):
        reliability = np.zeros_like(self.confidence)
        contract = self.contract.with_reliability(reliability)
        results = triangulate(self.cameras, self.uv, contract.final_reliability,
                              contract.effective_valid())
        self.assertTrue(all(row["status"] == "insufficient_views" for row in results.values()))
        with self.assertRaises(ValueError):
            contract.fitting_targets(results)
        self.assertEqual(contract.receipt()["zero_reliability_valid_slots"],
                         int(self.valid.sum()))

    def test_insufficient_support_is_deterministic(self):
        valid = self.valid.copy()
        valid[1:] = False
        contract = ObservationContract.identity(self.cameras, self.uv, self.confidence, valid)
        results = triangulate(self.cameras, self.uv, contract.final_reliability,
                              contract.effective_valid())
        self.assertTrue(all(row["status"] == "insufficient_views" for row in results.values()))


if __name__ == "__main__":
    unittest.main()
