"""Contracts for the inference-only CP2 fidelity diagnosis."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from azimuth.geometry import look_at
from calibrated_pose.contract import ObservationContract
from calibrated_pose.cp2 import apply_predictions
from calibrated_pose.cp2_fidelity_diagnose import (
    DISTAL, TORSO, bone_diagnostics, exact_root_only, joint_score, merge_results,
    mix_contract, reliability_contract, write_json_once,
)
from video_guided_pose.observations.keypoints import POINT_NAMES


class PartitionTests(unittest.TestCase):
    def test_groups_are_disjoint_and_complete(self):
        self.assertEqual(len(TORSO), 4)
        self.assertEqual(len(DISTAL), 8)
        self.assertEqual(set(TORSO) | set(DISTAL), set(POINT_NAMES))
        self.assertFalse(set(TORSO) & set(DISTAL))

    def test_merge_only_replaces_named_joints(self):
        base = {name: {"point_m": [1.0, 2.0, 3.0], "support": ["a"]} for name in POINT_NAMES}
        donor = {name: {"point_m": [9.0, 9.0, 9.0], "support": ["b"]} for name in POINT_NAMES}
        merged = merge_results(base, donor, TORSO)
        for name in POINT_NAMES:
            expected = [9.0, 9.0, 9.0] if name in TORSO else [1.0, 2.0, 3.0]
            self.assertEqual(merged[name]["point_m"], expected)
        self.assertEqual(base[TORSO[0]]["point_m"], [1.0, 2.0, 3.0])


def contract_with(pixels):
    pixels = np.asarray(pixels, dtype=float).reshape(1, len(POINT_NAMES), 2)
    confidence = np.full((1, len(POINT_NAMES)), 0.7)
    valid = np.ones((1, len(POINT_NAMES)), dtype=bool)
    return ObservationContract.identity([object()], pixels, confidence, valid)


class ContractTests(unittest.TestCase):
    def test_mix_contract_only_changes_group_columns(self):
        base = contract_with(np.zeros((len(POINT_NAMES), 2)))
        donor_pixels = np.full((len(POINT_NAMES), 2), 7.0)
        donor = contract_with(donor_pixels)
        mixed = mix_contract(base, donor, TORSO)
        for index, name in enumerate(POINT_NAMES):
            expected = 7.0 if name in TORSO else 0.0
            np.testing.assert_allclose(mixed.uv_px[:, index], expected)

    def test_bounded_reliability_matches_apply_predictions(self):
        contract = contract_with(np.zeros((len(POINT_NAMES), 2)))
        prediction = np.zeros((1, len(POINT_NAMES), 3))
        prediction[..., 2] = np.linspace(-4.0, 4.0, len(POINT_NAMES))
        frames = [{"axis_valid": False, "sign_valid": False}]
        ours = reliability_contract(contract, frames, prediction)
        theirs = apply_predictions(contract, frames, prediction, offset=False, weight=True)
        np.testing.assert_allclose(ours.final_reliability, theirs.final_reliability)
        expected = np.clip(contract.raw_confidence
                           * (0.25 + 1.5 / (1 + np.exp(-prediction[..., 2]))), 0.05, 1.0)
        np.testing.assert_allclose(ours.final_reliability, expected)


class MetricTests(unittest.TestCase):
    def test_root_relative_removes_a_common_shift(self):
        truth = {"joints": np.zeros((55, 3))}
        joints = np.zeros((55, 3))
        joints[0] = [0.1, 0.0, 0.0]
        joints[1:22] = joints[0]
        metrics = joint_score(joints, truth)
        self.assertAlmostEqual(metrics["pelvis_mm"], 100.0)
        self.assertAlmostEqual(metrics["relative21_mm"], 0.0)

    def test_exact_root_only_uses_candidate_pelvis(self):
        truth_joints = np.zeros((55, 3))
        base = truth_joints.copy()
        base[1:22] = [0.01, 0.0, 0.0]
        candidate = base.copy()
        candidate[0] = [0.02, 0.0, 0.0]
        value = exact_root_only(base, candidate, {"joints": truth_joints})
        expected = np.linalg.norm(np.array([0.02, 0.0, 0.0])
                                  - np.array([0.01, 0.0, 0.0])) * 1000.0
        self.assertAlmostEqual(value, expected, places=6)

    def test_bone_diagnostics_reports_length_error(self):
        truth = {"joints": np.zeros((55, 3))}
        from video_guided_pose.observations.keypoints import JOINT_IDS
        offset = 0.5
        truth["joints"][JOINT_IDS[POINT_NAMES.index("left_shoulder")]] = [0.0, 0.0, 0.0]
        truth["joints"][JOINT_IDS[POINT_NAMES.index("left_elbow")]] = [offset, 0.0, 0.0]
        tri = {name: {"point_m": None} for name in POINT_NAMES}
        tri["left_shoulder"] = {"point_m": [0.0, 0.0, 0.0]}
        tri["left_elbow"] = {"point_m": [offset + 0.1, 0.0, 0.0]}
        rows = {row["bone"]: row for row in bone_diagnostics(tri, truth)}
        self.assertAlmostEqual(rows["left_shoulder-left_elbow"]["error_mm"], 100.0)


class GeometryTests(unittest.TestCase):
    def test_epipolar_distance_vanishes_for_true_correspondence(self):
        from calibrated_pose.features import epipolar_distance
        point = np.array([0.1, 0.05, 1.2])
        first = look_at("a", (2.0, 0.0, 1.5), (0.0, 0.0, 1.0))
        second = look_at("b", (0.0, 2.0, 1.5), (0.0, 0.0, 1.0))
        pixel_a = first.project(point)[0]
        pixel_b = second.project(point)[0]
        self.assertLess(epipolar_distance(first, second, pixel_a, pixel_b), 1e-6)


class OneShotTests(unittest.TestCase):
    def test_one_shot_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            write_json_once(path, {"value": 1})
            with self.assertRaises(FileExistsError):
                write_json_once(path, {"value": 2})


if __name__ == "__main__":
    unittest.main()
