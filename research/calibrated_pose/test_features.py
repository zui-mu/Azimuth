"""Stage 3 unit tests: local torso frame and leave-one-view-out contract."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "code", ROOT / "research"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from calibrated_pose.contract import ObservationContract  # noqa: E402
from calibrated_pose.features import (  # noqa: E402
    AXIS_MIN_LENGTH_PX,
    contract_frames,
    frame_coordinates,
    offset_coordinates,
    offset_pixels,
    cad_depth_feature,
    depth_sigma_mm,
    leave_one_view_out,
    torso_frame,
)
from video_guided_pose.observations.keypoints import POINT_NAMES  # noqa: E402

_U = {name: index for index, name in enumerate(POINT_NAMES)}


def base_uv(scale=1.0, flip_x=False, flip_y=False):
    uv = np.zeros((len(POINT_NAMES), 2))
    uv[_U["left_hip"]] = [600.0, 500.0]
    uv[_U["right_hip"]] = [700.0, 500.0]
    uv[_U["left_shoulder"]] = [600.0, 200.0]
    uv[_U["right_shoulder"]] = [700.0, 200.0]
    uv = 640.0 + (uv - 640.0) * scale
    if flip_x:
        uv[:, 0] = 1280.0 - uv[:, 0]
    if flip_y:
        uv[:, 1] = 720.0 - uv[:, 1]
    return uv


class TorsoFrameTests(unittest.TestCase):
    def setUp(self):
        self.valid = np.ones(len(POINT_NAMES), dtype=bool)

    def test_roundtrip_is_orthonormal_and_matches_axis(self):
        frame = torso_frame(base_uv(), self.valid)
        self.assertTrue(frame["axis_valid"] and frame["sign_valid"])
        self.assertAlmostEqual(float(frame["up"] @ frame["up"]), 1.0, places=12)
        self.assertAlmostEqual(float(frame["right"] @ frame["right"]), 1.0, places=12)
        self.assertAlmostEqual(float(frame["up"] @ frame["right"]), 0.0, places=12)
        self.assertAlmostEqual(frame["up"][0], 0.0, places=12)
        self.assertAlmostEqual(frame["up"][1], -1.0, places=12)
        along, across = frame_coordinates(frame, [640.0, 200.0])
        self.assertAlmostEqual(along, 1.0, places=9)
        self.assertAlmostEqual(across, -10.0 / 300.0, places=9)
        delta = np.array([4.0, -7.0])
        np.testing.assert_allclose(offset_pixels(frame, offset_coordinates(frame, delta)), delta, atol=1e-10)

    def test_inverted_subject_keeps_a_valid_frame(self):
        frame = torso_frame(base_uv(flip_y=True), self.valid)
        self.assertTrue(frame["axis_valid"])
        self.assertAlmostEqual(frame["up"][1], 1.0, places=12)
        self.assertTrue(np.isfinite(frame["up"]).all() and np.isfinite(frame["right"]).all())
        self.assertAlmostEqual(float(frame["up"] @ frame["right"]), 0.0, places=12)

    def test_mirror_rule_is_documented_not_assumed(self):
        upright = torso_frame(base_uv(), self.valid)
        mirrored = torso_frame(base_uv(flip_x=True), self.valid)
        # right = (-up_y, up_x) depends only on the vertical axis, so a horizontal
        # mirror leaves both axes unchanged; the anatomical lateral sign flips,
        # which is the correct reading for a view from the other side.
        np.testing.assert_allclose(mirrored["up"], upright["up"], atol=1e-12)
        np.testing.assert_allclose(mirrored["right"], upright["right"], atol=1e-12)
        self.assertTrue(upright["sign_valid"] and mirrored["sign_valid"])
        self.assertNotEqual(upright["faces_camera"], mirrored["faces_camera"])

    def test_zero_length_axis_is_invalid_without_nan(self):
        uv = base_uv()
        uv[_U["left_shoulder"]] = uv[_U["left_hip"]]
        uv[_U["right_shoulder"]] = uv[_U["right_hip"]]
        frame = torso_frame(uv, self.valid)
        self.assertFalse(frame["axis_valid"])
        self.assertEqual(frame["reason"], "axis_too_short")
        self.assertLess(frame["length_px"], AXIS_MIN_LENGTH_PX)
        with self.assertRaises(ValueError):
            frame_coordinates(frame, [0, 0])

    def test_symmetric_shoulders_mark_sign_unknown(self):
        uv = base_uv()
        uv[_U["left_shoulder"]] = [650.0, 200.0]
        uv[_U["right_shoulder"]] = [650.0, 200.0]
        frame = torso_frame(uv, self.valid)
        self.assertTrue(frame["axis_valid"])
        self.assertFalse(frame["sign_valid"])

    def test_conflicting_shoulder_and_hip_lateral_signs_mask_across_only(self):
        uv = base_uv()
        uv[_U["left_shoulder"]], uv[_U["right_shoulder"]] = (
            uv[_U["right_shoulder"]].copy(), uv[_U["left_shoulder"]].copy())
        frame = torso_frame(uv, self.valid)
        self.assertTrue(frame["axis_valid"])
        self.assertFalse(frame["sign_valid"])
        self.assertEqual(frame["reason"], "lateral_conflict")
        for changed in (uv, base_uv(flip_y=True), base_uv(flip_x=True)):
            local = torso_frame(changed, self.valid)
            delta = np.array([6.0, -4.0])
            np.testing.assert_allclose(offset_pixels(local, offset_coordinates(local, delta)),
                                       delta, atol=1e-10)


class CadDepthTests(unittest.TestCase):
    def test_runtime_camera_jacobian_provides_depth_uncertainty(self):
        from azimuth.geometry import look_at
        cameras = [look_at("a", (0, -3, 1), (0, 0, 1)),
                   look_at("b", (3, 0, 1), (0, 0, 1))]
        sigma = depth_sigma_mm(cameras, [0, 0, 1], cameras[0])
        self.assertIsNotNone(sigma)
        self.assertGreater(sigma, 0)
        self.assertIsNone(depth_sigma_mm(cameras[:1], [0, 0, 1], cameras[0]))

    def test_signed_depth_and_missing_cad(self):
        from azimuth.geometry import look_at
        camera = look_at("front", (0, -3, 1), (0, 0, 1))
        vertices = np.array([[-1, -1, 0], [1, -1, 0], [1, -1, 2], [-1, -1, 2]])
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        pixel = camera.project([0, 0, 1])[0]
        behind = cad_depth_feature(camera, pixel, [0, 0, 1], vertices, faces, 10.0)
        front = cad_depth_feature(camera, pixel, [0, -2, 1], vertices, faces, 10.0)
        self.assertTrue(behind["valid"])
        self.assertAlmostEqual(behind["delta_mm"], 1000.0, places=6)
        self.assertTrue(behind["confidently_behind"])
        self.assertAlmostEqual(front["delta_mm"], -1000.0, places=6)
        self.assertFalse(front["confidently_behind"])
        self.assertFalse(cad_depth_feature(camera, pixel, None, vertices, faces, 10.0)["valid"])
        self.assertFalse(cad_depth_feature(camera, pixel, [0, 0, 1], vertices + [20, 0, 0], faces, 10.0)["valid"])


class LeaveOneOutTests(unittest.TestCase):
    def test_table03_bad_pair_cannot_label_good_view(self):
        from video_guided_pose.observations.keypoints import load_observations
        case = ROOT / "outputs/training/agent_runs/l5-three-view-wholebody-20261207T061238Z/runtime/manual_table_numbered_03/observations/observations.json"
        cameras, uv, conf, valid = load_observations(case, expected_views=3)
        contract = ObservationContract.identity(cameras, uv, conf, valid)
        row = leave_one_view_out(contract, 1, "right_shoulder")
        self.assertEqual(row["status"], "degenerate_predictor")
        self.assertIsNone(row["residual_px"])
        self.assertLess(row["effective_angle_deg"], 10.0)
        self.assertGreater(row["raw_residual_px"], 200.0)

    def test_degenerate_predictor_is_marked_unknown(self):
        from azimuth.geometry import look_at

        # Views 0 and 1 are nearly collinear with the point, so the predicting
        # pair is degenerate and the residual must be withheld.
        cameras = [look_at("c0", (0, 4, 1.0), (0, 0, 0.9)),
                   look_at("c1", (0.05, 4.0, 1.0), (0, 0, 0.9)),
                   look_at("c2", (4, 0, 1.0), (0, 0, 0.9))]
        point = np.array([0.0, 0.0, 1.0])
        uv = np.zeros((3, len(POINT_NAMES), 2))
        confidence = np.ones((3, len(POINT_NAMES)))
        valid = np.ones((3, len(POINT_NAMES)), dtype=bool)
        for index, camera in enumerate(cameras):
            uv[index] = camera.project(point)[0]
        contract = ObservationContract.identity(cameras, uv, confidence, valid)
        row = leave_one_view_out(contract, 2, "right_shoulder")
        self.assertEqual(row["status"], "degenerate_predictor")
        self.assertIsNone(row["residual_px"])
        self.assertEqual(sorted(row["predicting_pair"]), ["c0", "c1"])

    def test_healthy_predictor_reports_residual_and_epipolar(self):
        from azimuth.geometry import look_at

        cameras = [look_at("c0", (0, 4, 1.0), (0, 0, 0.9)),
                   look_at("c1", (4, 0, 1.0), (0, 0, 0.9)),
                   look_at("c2", (3, 3, 1.0), (0, 0, 0.9))]
        point = np.array([0.0, 0.0, 1.0])
        uv = np.zeros((3, len(POINT_NAMES), 2))
        confidence = np.ones((3, len(POINT_NAMES)))
        valid = np.ones((3, len(POINT_NAMES)), dtype=bool)
        for index, camera in enumerate(cameras):
            uv[index] = camera.project(point)[0]
        contract = ObservationContract.identity(cameras, uv, confidence, valid)
        row = leave_one_view_out(contract, 2, "right_shoulder")
        self.assertEqual(row["status"], "observed")
        self.assertLess(row["residual_px"], 1e-6)
        self.assertIsNotNone(row["epipolar_px"])
        self.assertLess(row["epipolar_px"], 1e-3)
        frames = contract_frames(contract)
        self.assertEqual(frames["views_total"], 3)


if __name__ == "__main__":
    unittest.main()
