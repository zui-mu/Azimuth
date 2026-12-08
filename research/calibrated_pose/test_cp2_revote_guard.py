"""Contracts for the bounded revote guard and its promotion gates."""

import unittest
from types import SimpleNamespace

import numpy as np

from azimuth.geometry import look_at
from calibrated_pose.cp2_revote_guard import (
    choose_hip, decide, evaluate_gate, guarded_triangulation, structural_arm_gap,
    summarize_arm,
)
from video_guided_pose.observations.keypoints import POINT_NAMES

CAMS = [SimpleNamespace(id="c0"), SimpleNamespace(id="c1"), SimpleNamespace(id="c2")]


def result(status="observed", support=("c0", "c1"), parallax=80.0, point=(0.0, 0.0, 0.0)):
    return {"status": status, "support": list(support), "parallax_deg": parallax,
            "point_m": None if status != "observed" else list(point)}


class ArmGapTests(unittest.TestCase):
    def test_two_missing_arm_landmarks_is_structural(self):
        raw = {name: result() for name in POINT_NAMES}
        raw["left_shoulder"] = result(status="insufficient_views", support=(), parallax=None)
        raw["left_elbow"] = result(status="insufficient_views", support=(), parallax=None)
        gap, missing = structural_arm_gap(raw)
        self.assertTrue(gap)
        self.assertEqual(set(missing), {"left_shoulder", "left_elbow"})

    def test_single_missing_arm_landmark_is_not_structural(self):
        raw = {name: result() for name in POINT_NAMES}
        raw["right_elbow"] = result(status="insufficient_views", support=(), parallax=None)
        gap, missing = structural_arm_gap(raw)
        self.assertFalse(gap)
        self.assertEqual(missing, ["right_elbow"])


class DecideTests(unittest.TestCase):
    def setUp(self):
        self.rel = np.full((3, len(POINT_NAMES)), 0.7)

    def test_parallax_collapse_blocks(self):
        raw = result(parallax=80.0)
        full = result(parallax=70.0)
        allowed, reason, _ = decide("left_hip", raw, full, 1, False, CAMS, self.rel, 6)
        self.assertFalse(allowed)
        self.assertEqual(reason, "parallax_collapse")

    def test_parallax_gain_allows(self):
        raw = result(parallax=20.0)
        full = result(parallax=80.0)
        allowed, reason, _ = decide("left_hip", raw, full, 1, False, CAMS, self.rel, 6)
        self.assertTrue(allowed)
        self.assertEqual(reason, "allowed")

    def test_structural_gap_blocks_every_joint(self):
        allowed, reason, _ = decide("left_hip", result(), result(), 1, True, CAMS,
                                    self.rel, 6)
        self.assertFalse(allowed)
        self.assertEqual(reason, "structural_arm_gap")

    def test_tier2_blocks_low_reliability_big_jump(self):
        raw = result(parallax=60.0, point=(0.0, 0.0, 0.0))
        full = result(parallax=60.0, point=(0.25, 0.0, 0.0))  # 250 mm jump
        rel = np.full((3, len(POINT_NAMES)), 0.3)
        self.assertTrue(decide("left_hip", raw, full, 1, False, CAMS, rel, 6)[0])
        allowed, reason, _ = decide("left_hip", raw, full, 2, False, CAMS, rel, 6)
        self.assertFalse(allowed)
        self.assertEqual(reason, "tier2_unreliable_jump")

    def test_tier2_ignores_high_reliability(self):
        raw = result(parallax=60.0, point=(0.0, 0.0, 0.0))
        full = result(parallax=60.0, point=(0.25, 0.0, 0.0))
        rel = np.full((3, len(POINT_NAMES)), 0.6)
        self.assertTrue(decide("left_hip", raw, full, 2, False, CAMS, rel, 6)[0])

    def test_tier2_ignores_three_view_support(self):
        raw = result(parallax=60.0, support=("c0", "c1", "c2"), point=(0.0, 0.0, 0.0))
        full = result(parallax=60.0, support=("c0", "c1", "c2"), point=(0.3, 0.0, 0.0))
        rel = np.full((3, len(POINT_NAMES)), 0.3)
        self.assertTrue(decide("left_hip", raw, full, 2, False, CAMS, rel, 6)[0])

    def test_unobserved_raw_never_gains_a_point(self):
        raw = result(status="insufficient_views", support=(), parallax=None)
        allowed, reason, _ = decide("left_hip", raw, result(), 2, False, CAMS, self.rel, 6)
        self.assertFalse(allowed)
        self.assertEqual(reason, "raw_unobserved")

    def test_failed_revote_blocks(self):
        allowed, reason, _ = decide("left_hip", result(), result(status="low_parallax",
                                                                 support=(), parallax=None),
                                    1, False, CAMS, self.rel, 6)
        self.assertFalse(allowed)
        self.assertEqual(reason, "revote_failed")


def synthetic_case(offset_px):
    point = np.array([0.05, 0.02, 1.2])
    cameras = [look_at(str(i), pos, (0.0, 0.0, 1.0)) for i, pos in
               enumerate(((2.0, 0.0, 1.5), (0.0, 2.0, 1.5), (-2.0, 0.0, 1.5)))]
    uv = np.zeros((3, len(POINT_NAMES), 2))
    valid = np.ones((3, len(POINT_NAMES)), dtype=bool)
    for view, camera in enumerate(cameras):
        uv[view] = camera.project(point)[0]
    corrected = uv.copy()
    corrected[0, :, 0] += offset_px
    return cameras, uv, np.full((3, len(POINT_NAMES)), 0.8), corrected


class GuardedTriangulationTests(unittest.TestCase):
    POINT = np.array([0.05, 0.02, 1.2])

    def test_zero_offset_keeps_raw_result_and_allows(self):
        cameras, uv, conf, corrected = synthetic_case(0.0)
        valid = np.ones(uv.shape[:2], dtype=bool)
        results, decisions = guarded_triangulation(
            cameras, uv, conf, valid, corrected, conf, valid, conf, tier=2)
        for name in POINT_NAMES:
            self.assertEqual(decisions[name]["reason"], "allowed")
            self.assertEqual(results[name]["support"], ["0", "1", "2"])
            np.testing.assert_allclose(results[name]["point_m"], self.POINT, atol=1e-6)

    def test_structural_gap_keeps_raw_support(self):
        cameras, uv, conf, corrected = synthetic_case(30.0)
        valid = np.ones(uv.shape[:2], dtype=bool)
        for blocked in ("left_shoulder", "left_elbow"):
            valid[:, POINT_NAMES.index(blocked)] = False
        results, decisions = guarded_triangulation(
            cameras, uv, conf, valid, corrected, conf, valid, conf, tier=1)
        for name in POINT_NAMES:
            if name in ("left_shoulder", "left_elbow"):
                self.assertIsNone(results[name]["point_m"])
                continue
            self.assertEqual(decisions[name]["reason"], "structural_arm_gap")
            self.assertEqual(len(results[name]["support"]), 3)

    def test_blocked_joint_keeps_raw_support_and_allowed_takes_revote(self):
        from video_guided_pose.geometry.coarse import triangulate
        cameras, uv, conf, corrected = synthetic_case(30.0)
        valid = np.ones(uv.shape[:2], dtype=bool)
        raw = triangulate(cameras, uv, conf, valid)
        results, decisions = guarded_triangulation(
            cameras, uv, conf, valid, corrected, conf, valid, conf, tier=2)
        for name in POINT_NAMES:
            if decisions[name]["allowed"]:
                self.assertEqual(results[name]["support"], decisions[name]["revote_support"])
            else:
                self.assertEqual(results[name]["support"], raw[name]["support"])
            self.assertEqual(len(decisions[name]["raw_support"]), len(raw[name]["support"]))


class HipSelectionTests(unittest.TestCase):
    def test_lower_objective_wins(self):
        scores = {0.12: {"pelvis_median": 40.0, "relative21_median": 40.0},
                  1.0: {"pelvis_median": 30.0, "relative21_median": 30.0}}
        self.assertEqual(choose_hip(scores), 1.0)

    def test_tie_prefers_frozen_default(self):
        scores = {0.12: {"pelvis_median": 35.0, "relative21_median": 35.0},
                  1.0: {"pelvis_median": 35.0, "relative21_median": 35.0}}
        self.assertEqual(choose_hip(scores), 0.12)


def stage(pelvis, rel21, abs55, max_reg=0.0, n=20):
    return {"completed": n, "pelvis_median": pelvis, "pelvis_mean": pelvis,
            "relative21_median": rel21, "relative21_mean": rel21,
            "absolute55_median": abs55, "absolute55_mean": abs55,
            "improved": 0, "regressed": 0, "max_regression_mm": max_reg}


class GateTests(unittest.TestCase):
    def setUp(self):
        self.base = {"g1": stage(50.0, 50.0, 45.0), "contour": stage(35.0, 35.0, 33.0),
                     "bad_points": 54}
        self.dev_base = {"g1": stage(50.0, 50.0, 38.0),
                         "contour": stage(21.0, 30.0, 25.0), "bad_points": 10}

    def test_fully_passing_arm_is_promoted(self):
        arm = {"g1": stage(40.0, 40.0, 44.0, max_reg=20.0),
               "contour": stage(28.0, 28.0, 32.0, max_reg=18.0), "bad_points": 50}
        dev = {"g1": stage(40.0, 40.0, 37.0),
               "contour": stage(20.0, 30.0, 24.0), "bad_points": 9}
        gate = evaluate_gate(arm, self.base, dev, self.dev_base)
        self.assertTrue(gate["promotion"], gate)

    def test_contour_long_tail_blocks_promotion(self):
        arm = {"g1": stage(40.0, 40.0, 44.0, max_reg=20.0),
               "contour": stage(28.0, 28.0, 32.0, max_reg=163.43), "bad_points": 50}
        dev = {"g1": stage(40.0, 40.0, 37.0),
               "contour": stage(20.0, 30.0, 24.0), "bad_points": 9}
        gate = evaluate_gate(arm, self.base, dev, self.dev_base)
        self.assertFalse(gate["long_tail"])
        self.assertFalse(gate["promotion"])

    def test_no_contour_long_tail_blocks_promotion(self):
        arm = {"g1": stage(40.0, 40.0, 44.0, max_reg=30.0),
               "contour": stage(28.0, 28.0, 32.0, max_reg=18.0), "bad_points": 50}
        dev = {"g1": stage(40.0, 40.0, 37.0),
               "contour": stage(20.0, 30.0, 24.0), "bad_points": 9}
        gate = evaluate_gate(arm, self.base, dev, self.dev_base)
        self.assertFalse(gate["long_tail"])

    def test_development_regression_blocks_promotion(self):
        arm = {"g1": stage(40.0, 40.0, 44.0, max_reg=20.0),
               "contour": stage(28.0, 28.0, 32.0, max_reg=18.0), "bad_points": 50}
        dev = {"g1": stage(40.0, 40.0, 37.0),
               "contour": stage(20.0, 40.0, 24.0), "bad_points": 9}
        gate = evaluate_gate(arm, self.base, dev, self.dev_base)
        self.assertFalse(gate["development_safe"])

    def test_bad_point_floor_blocks_promotion(self):
        arm = {"g1": stage(40.0, 40.0, 44.0, max_reg=20.0),
               "contour": stage(28.0, 28.0, 32.0, max_reg=18.0), "bad_points": 60}
        dev = {"g1": stage(40.0, 40.0, 37.0),
               "contour": stage(20.0, 30.0, 24.0), "bad_points": 9}
        gate = evaluate_gate(arm, self.base, dev, self.dev_base)
        self.assertFalse(gate["floor"])


class ArbitrationTests(unittest.TestCase):
    def test_argmax_picks_the_higher_iou(self):
        from calibrated_pose.cp2_revote_guard import arbitrate
        self.assertEqual(arbitrate({"R0": 0.60, "A2-T1": 0.65}), "A2-T1")

    def test_tie_falls_back_to_anchor(self):
        from calibrated_pose.cp2_revote_guard import arbitrate
        self.assertEqual(arbitrate({"R0": 0.70, "A2-T1": 0.70 + 1e-9}), "R0")

    def test_clearly_lower_candidate_falls_back(self):
        from calibrated_pose.cp2_revote_guard import arbitrate
        self.assertEqual(arbitrate({"R0": 0.6073, "A2-T1": 0.5557}), "R0")

    def test_missing_anchor_raises(self):
        from calibrated_pose.cp2_revote_guard import arbitrate
        with self.assertRaises(ValueError):
            arbitrate({"A2-T1": 0.6})


class ViewBudgetTests(unittest.TestCase):
    def test_hip_joint_ids_match_the_smplx_mapping(self):
        from calibrated_pose.cp2_revote_guard import HIP_JOINTS
        from video_guided_pose.observations.keypoints import JOINT_IDS, POINT_NAMES
        self.assertEqual(HIP_JOINTS["left_hip"], JOINT_IDS[POINT_NAMES.index("left_hip")])
        self.assertEqual(HIP_JOINTS["right_hip"], JOINT_IDS[POINT_NAMES.index("right_hip")])
        self.assertEqual(sorted(HIP_JOINTS.values()), [1, 2])

    def _targets(self, weights, joints):
        import torch

        class T:
            pass
        t = T()
        t.weights = torch.tensor(weights, dtype=torch.float32)
        t.joint_indices = torch.tensor(joints, dtype=torch.long)
        return t

    def test_three_hip_views_are_scaled_to_two(self):
        from calibrated_pose.cp2_revote_guard import HIP_JOINTS, apply_view_budget
        left, right = HIP_JOINTS["left_hip"], HIP_JOINTS["right_hip"]
        # left_hip has three slots, right_hip two, elbow untouched.
        targets = self._targets([0.5, 0.5, 0.5, 0.4, 0.4, 0.9],
                                [left, left, left, right, right, 18])
        report = apply_view_budget(targets)
        self.assertEqual(report["left_hip"]["n_views"], 3)
        self.assertAlmostEqual(report["left_hip"]["factor"], 2 / 3)
        self.assertAlmostEqual(report["left_hip"]["weight_after"], 1.0, places=5)
        self.assertEqual(report["right_hip"]["n_views"], 2)
        self.assertAlmostEqual(report["right_hip"]["weight_after"],
                               report["right_hip"]["weight_before"], places=6)
        self.assertAlmostEqual(float(targets.weights[5]), 0.9, places=6)

    def test_two_views_is_a_noop(self):
        from calibrated_pose.cp2_revote_guard import HIP_JOINTS, apply_view_budget
        left, right = HIP_JOINTS["left_hip"], HIP_JOINTS["right_hip"]
        targets = self._targets([0.5, 0.5, 0.4, 0.4], [left, left, right, right])
        before = targets.weights.clone()
        apply_view_budget(targets)
        np.testing.assert_allclose(targets.weights.numpy(), before.numpy(), rtol=0, atol=0)

    def test_zero_weight_slots_do_not_count(self):
        from calibrated_pose.cp2_revote_guard import HIP_JOINTS, apply_view_budget
        left, right = HIP_JOINTS["left_hip"], HIP_JOINTS["right_hip"]
        targets = self._targets([0.5, 0.5, 0.0, 0.4, 0.4], [left, left, left, right, right])
        report = apply_view_budget(targets)
        self.assertEqual(report["left_hip"]["n_views"], 2)

    def test_global_sum_is_reported(self):
        from calibrated_pose.cp2_revote_guard import HIP_JOINTS, apply_view_budget
        left, right = HIP_JOINTS["left_hip"], HIP_JOINTS["right_hip"]
        targets = self._targets([0.5, 0.5, 0.3, 0.4, 0.4], [left, left, left, right, right])
        report = apply_view_budget(targets)
        self.assertLess(report["_global"]["weight_sum_after"],
                        report["_global"]["weight_sum_before"])


class FrozenProtocolTests(unittest.TestCase):
    def test_guard2_arms_are_declared_consistently(self):
        from calibrated_pose.cp2_revote_guard import GUARD2_ARMS
        by_id = {arm["id"]: arm for arm in GUARD2_ARMS}
        self.assertEqual(set(by_id), {"R0", "A2-T1", "M1", "B_norm", "M2"})
        self.assertTrue(by_id["M1"]["eligible_for_promotion"])
        self.assertTrue(by_id["B_norm"]["eligible_for_promotion"])
        self.assertFalse(by_id["M2"]["eligible_for_promotion"])
        self.assertFalse(by_id["R0"]["eligible_for_promotion"])
        self.assertEqual(by_id["M1"]["candidate_pool"], ["R0", "A2-T1"])
        self.assertEqual(by_id["M2"]["candidate_pool"], ["R0", "A2-parallax"])
        self.assertFalse(any(arm["id"] == "B_min" for arm in GUARD2_ARMS))


class SummaryTests(unittest.TestCase):
    def test_regression_tracks_the_baseline(self):
        base = {"a": {"g1": {"pelvis_mm": 10.0, "relative21_mm": 10.0, "absolute55_mm": 10.0}}}
        rows = [{"case": "a", "g1": {"pelvis_mm": 8.0, "relative21_mm": 12.0,
                                     "absolute55_mm": 9.0}}]
        record = summarize_arm(rows, base, stages=("g1",))
        self.assertEqual(record["g1"]["improved"], 0)
        self.assertEqual(record["g1"]["regressed"], 1)
        self.assertAlmostEqual(record["g1"]["max_regression_mm"], 2.0)


if __name__ == "__main__":
    unittest.main()
