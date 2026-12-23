"""Course-5 solver improvement unit tests (dual plantar, adaptive upper, ranking)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import numpy as np
import torch

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))

from azimuth.core.assets import asset_path, configure_asset_root
from azimuth.prediction.unified import axis_angle_to_matrix
from azimuth.solver.policy import FOOT, IMPROVED, LEGACY, UPPER, resolve_policy
from azimuth.solver.refiner import geometry_refiner as gr
from azimuth.solver.refiner import lower_refiner as lr
from azimuth.solver.refiner import upper_refiner as ur
from azimuth.solver.refiner.geometry_refiner import candidate_rank
from azimuth.solver.refiner.lower_refiner import (
    _classify_intent, _dual_side_candidates, _dual_use_mask, _foot_lateral_axis,
    _intent_components, _pitch_angles, plantar_quality,
)


def _evidence(points_xyz, valid=(True, True, True, True), confidence=(0.9, 0.9, 0.9, 0.9)):
    points = torch.tensor(points_xyz, dtype=torch.float32)
    return {
        "foot_xyz_m": points,
        "foot_valid": torch.tensor(valid, dtype=torch.bool),
        "foot_confidence": torch.tensor(confidence, dtype=torch.float32),
    }


def _asset():
    return json.loads((COURSE_ROOT / "examples/furniture/armchair_high/furniture.json").read_text(encoding="utf-8"))


class PlantarQualityTests(unittest.TestCase):
    def test_heel_valid_forefoot_floating(self):
        floor = torch.tensor([[0.001, 0.022], [0.001, 0.001]], dtype=torch.float32)
        lift = torch.tensor([False, False])
        planted = torch.tensor([True, True])
        known = torch.tensor([True, True])
        q = plantar_quality(floor, lift, planted, known)
        self.assertFalse(bool(q["planted_pass"][0]))
        self.assertTrue(bool(q["planted_pass"][1]))
        self.assertAlmostEqual(float(q["planted_violation_m"][0]), 0.014, places=6)
        self.assertAlmostEqual(float(q["tilt_gap_m"][0]), 0.021, places=6)
        self.assertEqual(q["intent_status"], ["PLANTED", "PLANTED"])

    def test_forefoot_valid_heel_floating(self):
        floor = torch.tensor([[0.022, 0.001], [0.001, 0.001]], dtype=torch.float32)
        q = plantar_quality(floor, torch.tensor([False, False]), torch.tensor([True, True]),
                            torch.tensor([True, True]))
        self.assertFalse(bool(q["planted_pass"][0]))
        self.assertAlmostEqual(float(q["planted_violation_m"][0]), 0.014, places=6)
        self.assertAlmostEqual(float(q["heel_gap_m"][0]), 0.022, places=6)

    def test_both_regions_planted_pass_and_lift_threshold(self):
        floor = torch.tensor([[0.002, 0.004], [0.016, 0.015]], dtype=torch.float32)
        q = plantar_quality(floor, torch.tensor([False, True]), torch.tensor([True, False]),
                            torch.tensor([True, True]))
        self.assertTrue(bool(q["planted_pass"][0]))
        self.assertTrue(bool(q["lift_pass"][1]))
        self.assertEqual(q["intent_status"], ["PLANTED", "LIFTED"])
        floor_bad = torch.tensor([[0.002, 0.004], [0.016, 0.014]], dtype=torch.float32)
        q2 = plantar_quality(floor_bad, torch.tensor([False, True]), torch.tensor([True, False]),
                             torch.tensor([True, True]))
        self.assertFalse(bool(q2["lift_pass"][1]))
        self.assertAlmostEqual(float(q2["lift_violation_m"][1]), 0.001, places=6)


class FootIntentTests(unittest.TestCase):
    def setUp(self):
        configure_asset_root(None)
        self.asset = _asset()

    def test_lift_conflict_protects_lift_and_missing_low_confidence_not_planted(self):
        floor = torch.tensor([0.030, 0.001], dtype=torch.float32)
        gaps = floor
        asset = self.asset
        # Clear unilateral lift left; visual confirms; network probability conflicts.
        points = [
            [-0.1, 0.3, asset["floor_z"] + 0.030], [-0.1, 0.4, asset["floor_z"] + 0.032],
            [0.1, 0.3, asset["floor_z"] + 0.002], [0.1, 0.4, asset["floor_z"] + 0.003],
        ]
        parts = _intent_components(gaps, _evidence(points), asset, torch.tensor([0.9, 0.1]))
        details = _classify_intent(parts, gaps)
        self.assertEqual(details[0]["state"], "LIFTED")
        self.assertTrue(details[0]["conflict_lift_vs_ground"])
        self.assertEqual(details[1]["state"], "PLANTED")
        # Missing/low-confidence visual evidence must not become PLANTED.
        parts_missing = _intent_components(gaps, _evidence(points, valid=(False, False, False, False),
                                                           confidence=(0.0, 0.0, 0.0, 0.0)), asset, None)
        details_missing = _classify_intent(parts_missing, gaps)
        self.assertEqual([row["state"] for row in details_missing], ["LIFTED", "UNCERTAIN"])
        parts_low = _intent_components(torch.tensor([0.005, 0.022]), _evidence(points, valid=(False, False, False, False)),
                                       asset, torch.tensor([0.2, 0.2]))
        self.assertEqual([row["state"] for row in _classify_intent(parts_low, torch.tensor([0.005, 0.022]))],
                         ["UNCERTAIN", "LIFTED"])

    def test_single_side_lift_other_planted_soft_combined(self):
        asset = self.asset
        gaps = torch.tensor([0.0049, 0.0284], dtype=torch.float32)
        points = [
            [-0.1, 0.3, asset["floor_z"] + 0.0066], [-0.1, 0.4, asset["floor_z"] + 0.013],
            [0.1, 0.3, asset["floor_z"] + 0.028], [0.1, 0.4, asset["floor_z"] + 0.041],
        ]
        parts = _intent_components(gaps, _evidence(points), asset, torch.tensor([0.55, 0.0003]))
        details = _classify_intent(parts, gaps)
        self.assertEqual(details[0]["state"], "PLANTED")
        self.assertTrue(details[0]["soft_combined"])
        self.assertEqual(details[1]["state"], "LIFTED")
        planted = torch.tensor([True, False])
        lift = torch.tensor([False, True])
        use, _ = _dual_use_mask(torch.tensor([[0.0091, 0.0049], [0.0284, 0.0414]]), lift, planted,
                                torch.tensor([True, True]), torch.tensor([False, False]),
                                edge_active=True, strict_window=False)
        self.assertEqual(use.tolist(), [True, False])


class RotationAndFallbackTests(unittest.TestCase):
    def test_ankle_pitch_direction_and_angle_clip(self):
        stations = torch.tensor([[[0.0, 0.0, 0.005], [0.0, 0.2, 0.020]],
                                 [[0.0, 0.0, 0.005], [0.0, 0.2, 0.020]]], dtype=torch.float32)
        lateral = _foot_lateral_axis(stations, 0)
        self.assertAlmostEqual(float(lateral[0]), 1.0, places=6)
        gaps = torch.tensor([0.005, 0.020])
        theta = math.atan2(float(gaps[0] - gaps[1]), 0.2)
        self.assertLess(theta, 0.0)
        rotation = axis_angle_to_matrix(torch.tensor(lateral * theta, dtype=torch.float32))
        moved = rotation @ torch.tensor([0.0, 0.2, 0.0])
        self.assertLess(float(moved[2]), 0.0)
        angles = _pitch_angles(theta, 12.0)
        self.assertTrue(all(abs(math.degrees(a)) <= 12.0 + 1e-6 for a in angles))
        self.assertIn(0.0, [round(math.degrees(a), 6) for a in angles])
        self.assertTrue(any(a < 0 for a in angles))

    def test_unreachable_ik_returns_no_candidate_safely(self):
        class UnreachableDecoder:
            def targets(self, pose, translation):
                knee = torch.zeros(1, 2, 3)
                ankle = torch.zeros(1, 2, 3)
                frame = torch.eye(3).expand(1, 2, 3, 3).clone()
                return knee, ankle, frame

            def __call__(self, pose, translation, ankle, frame, *, knee_hint=None):
                return pose.clone(), torch.zeros((len(pose), 2), dtype=torch.bool)

        stations = torch.tensor([[[0.0, 0.0, 0.005], [0.0, 0.2, 0.020]],
                                 [[0.0, 0.0, 0.005], [0.0, 0.2, 0.020]]], dtype=torch.float32)
        floor = torch.tensor([[0.005, 0.020], [0.005, 0.020]], dtype=torch.float32)
        pose = torch.zeros(55, 3)
        translation = torch.zeros(3)
        rows, info = _dual_side_candidates(UnreachableDecoder(), None, pose, translation, floor,
                                           stations, _asset(), 0, intent_state="PLANTED")
        self.assertEqual(rows, [])
        self.assertEqual(info["local_candidates_valid"], 0)
        self.assertGreater(info["local_candidates_rejected"], 0)


class UpperAdaptiveTests(unittest.TestCase):
    def _fake_model(self):
        body = types.SimpleNamespace(model_to_chair=torch.eye(3))

        def fake_body(pose, translation):
            joints = torch.zeros(55, 3)
            joints[:, 0] = pose[:, 0]
            return torch.zeros(10475, 3), joints

        body.model_to_chair = torch.eye(3)
        return types.SimpleNamespace(body=body, body_fn=fake_body)

    def _fake_upper(self, contact_legacy=True, contact=True):
        hand = {
            "state": "thigh", "contact": contact, "contact_legacy": contact_legacy,
            "all_clear": True, "self_triangle_pairs": {}, "thigh_patches": 2,
            "thigh_gap_mm": [2.0, 3.0, 4.0], "hand_thigh_penetration_mm": 0.0,
            "furniture_triangle_counts": {}, "contact_residual_mm": 1.0, "rail": {},
        }
        free_hand = {
            "state": "free", "contact": False, "contact_legacy": False, "all_clear": True,
            "self_triangle_pairs": {}, "thigh_patches": 0, "thigh_gap_mm": [None] * 3,
            "hand_thigh_penetration_mm": 0.0, "furniture_triangle_counts": {},
            "contact_residual_mm": 0.0, "rail": {},
        }
        physics = {
            "intersecting_triangles_by_component": {}, "components_enclosed_by_human_mesh": [],
            "ground_penetration_mm": 0.0, "maximum_sampled_penetration_mm": 0.0,
            "sampled_penetration_mm_by_component": {},
            "seat_gap_mm": {"left": 1.0, "right": 1.0},
            "feet_gap_mm": {"left": {"heel": 1.0, "forefoot": 1.0},
                            "right": {"heel": 1.0, "forefoot": 1.0}},
        }
        return {"hands": {"left": hand, "right": free_hand}, "physics": physics,
                "deficit": (0 if contact else 1, 0, 0, 0.0), "all_contacts_clear": True}

    def _patch_upper_env(self, fake_model, before, solve_side_effect):
        profile_calls = {"count": 0}

        def profile(q, t, asset, route, **kwargs):
            profile_calls["count"] += 1
            return before, torch.zeros(1, 10475, 3), torch.zeros(1, 55, 3)

        fake_model.body = fake_model.body_fn
        fake_model._post_refine_geometry = types.SimpleNamespace(
            body=fake_model.body, profile=profile)
        patches = [
            mock.patch.object(ur, "_fixed_wrist_swivel", return_value=None),
            mock.patch.object(ur, "_solve_ranked", side_effect=solve_side_effect),
        ]
        return patches

    def _trials(self, count, pose):
        trials = []
        for index in range(count):
            trial = pose.clone()
            trial[16, 0] += 0.01 * (index + 1)
            detail = {"target_mm": [0.0, 0.0, 0.0], "swivel_deg": 0.0,
                      "world_wrist_rotation_vector_deg": [0.0, 0.0, 0.0],
                      "coarse_cad_penetration_mm": 0.0, "coarse_torso_penetration_mm": 0.0,
                      "coarse_thigh_penetration_mm": 0.0, "coarse_second_palm_deficit_mm": 0.0}
            trials.append((0.0, trial, detail))
        return trials

    def test_adaptive_budget_helpers(self):
        self.assertEqual(ur._adaptive_exact_limit(48, LEGACY, True), 5)
        self.assertEqual(ur._adaptive_exact_limit(48, IMPROVED, True), 48)
        self.assertEqual(ur._adaptive_exact_limit(48, IMPROVED, False), 24)
        rows = []
        for index in range(8):
            detail = {"coarse_cad_penetration_mm": 0.0 if index < 4 else 2.0,
                      "coarse_thigh_penetration_mm": 0.0 if index < 3 else 1.0,
                      "coarse_second_palm_deficit_mm": float(index), "target_mm": [index * 20.0, 0.0, 0.0],
                      "swivel_deg": 0.0}
            rows.append((0.0, index, detail))
        ordered = ur._diverse_tail(rows)
        self.assertEqual(len(ordered), len(rows))
        self.assertEqual(ordered[0][1], 0)
        self.assertEqual({row[1] for row in ordered}, set(range(8)))

    def test_sixth_candidate_can_succeed_after_first_five_fail(self):
        fake_model = self._fake_model()
        pose = torch.zeros(55, 3)
        translation = torch.zeros(3)
        before = self._fake_upper(contact=False)
        trials = self._trials(7, pose)

        def solve_ranked(*args, **kwargs):
            return trials, {"geometry_candidates": 7, "ik_trials": 10, "bounded_trials": 7,
                            "unique_candidate_count": 7, "proxy_ranked_count": 7,
                            "nomination_ms": 0.0, "proxy_ik_ms": 0.0}

        probe_calls = {"count": 0}

        def probe(model, geometry, base, trial, trans, asset, route, i, **kwargs):
            probe_calls["count"] += 1
            hand_bad = {"contact": False, "contact_legacy": False, "all_clear": True,
                        "self_triangle_pairs": {}, "furniture_triangle_counts": {},
                        "contact_residual_mm": 30.0, "thigh_gap_mm": [20.0, 20.0, 20.0],
                        "thigh_patches": 0, "hand_thigh_penetration_mm": 0.0, "rail": {}, "state": "thigh"}
            if probe_calls["count"] < 6:
                return {"hand": hand_bad, "surface": torch.zeros(1, 10475, 3),
                        "joints": torch.zeros(1, 55, 3), "after": None, "refined_v": None,
                        "refined_j": None, "rejection_key": "contact",
                        "veto": None, "metric": (True, 0, 0, 30.0)}
            return {"hand": {**hand_bad, "contact": True, "contact_legacy": True},
                    "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                    "after": before, "refined_v": torch.zeros(1, 10475, 3),
                    "refined_j": torch.zeros(1, 55, 3), "rejection_key": None,
                    "veto": None, "metric": (False, 0, 0, 1.0)}

        patches = self._patch_upper_env(fake_model, before, solve_ranked)
        patches.append(mock.patch.object(ur, "_exact_probe", side_effect=probe))
        for patch in patches:
            patch.start()
        try:
            pose_before = pose.clone()
            q, trace = ur.refine_upper(fake_model, pose, translation, _asset(), None, [1, 2], policy=IMPROVED)
            self.assertEqual(trace["moves"][0]["exact_tried"], 6)
            self.assertEqual(trace["moves"][0]["first_feasible_rank"], 6)
            self.assertTrue(trace["moves"][0]["applied"])
            self.assertEqual(trace["moves"][0]["exact_search_budget"], 48)
            self.assertTrue(torch.equal(pose, pose_before))
            # Determinism: same script yields identical result.
            probe_calls["count"] = 0
            q2, trace2 = ur.refine_upper(fake_model, pose, translation, _asset(), None, [1, 2], policy=IMPROVED)
            self.assertTrue(torch.equal(q, q2))
            self.assertEqual(trace["moves"][0]["exact_tried"], trace2["moves"][0]["exact_tried"])
        finally:
            for patch in reversed(patches):
                patch.stop()

    def test_budget_exhaustion_and_local_refinement_recovery(self):
        fake_model = self._fake_model()
        pose = torch.zeros(55, 3)
        translation = torch.zeros(3)
        before = self._fake_upper(contact=False)
        # 60 failing initial candidates: exact budget must stop at 48.
        trials = self._trials(60, pose)

        def solve_ranked(*args, **kwargs):
            return trials, {"geometry_candidates": 60, "ik_trials": 60, "bounded_trials": 60,
                            "unique_candidate_count": 60, "proxy_ranked_count": 60,
                            "nomination_ms": 0.0, "proxy_ik_ms": 0.0}

        bad_hand = {"contact": False, "contact_legacy": False, "all_clear": True,
                    "self_triangle_pairs": {}, "furniture_triangle_counts": {},
                    "contact_residual_mm": 5.0, "thigh_gap_mm": [6.0, 7.0, 8.0],
                    "thigh_patches": 1, "hand_thigh_penetration_mm": 3.0, "rail": {}, "state": "thigh"}

        def fail_probe(model, geometry, base, trial, trans, asset, route, i, **kwargs):
            return {"hand": bad_hand, "surface": torch.zeros(1, 10475, 3),
                    "joints": torch.zeros(1, 55, 3), "after": None, "refined_v": None,
                    "refined_j": None, "rejection_key": "contact",
                    "veto": None, "metric": (True, 0, 0, 5.0)}

        patches = self._patch_upper_env(fake_model, before, solve_ranked)
        patches += [
            mock.patch.object(ur, "_exact_probe", side_effect=fail_probe),
            mock.patch.object(ur, "_local_refinement_trials", return_value=[]),
        ]
        for patch in patches:
            patch.start()
        try:
            _, trace = ur.refine_upper(fake_model, pose, translation, _asset(), None, [1, 2], policy=IMPROVED)
            move = trace["moves"][0]
            self.assertEqual(move["exact_tried"], 48)
            self.assertFalse(move["applied"])
            self.assertEqual(move["rejection_counts"].get("contact"), 48)
        finally:
            for patch in reversed(patches):
                patch.stop()

        # Local refinement around near-miss succeeds using remaining exact budget.
        trials_small = self._trials(5, pose)
        local_trial = pose.clone()
        local_trial[16, 2] += 0.02
        local_detail = {"target_mm": [1.0, 2.0, 3.0], "swivel_deg": 0.0,
                        "world_wrist_rotation_vector_deg": [0.0, 0.0, 0.0],
                        "coarse_cad_penetration_mm": 0.0, "coarse_torso_penetration_mm": 0.0,
                        "coarse_thigh_penetration_mm": 0.0, "coarse_second_palm_deficit_mm": 0.0,
                        "local_refinement": True}

        def solve_small(*args, **kwargs):
            return trials_small, {"geometry_candidates": 5, "ik_trials": 5, "bounded_trials": 5,
                                  "unique_candidate_count": 5, "proxy_ranked_count": 5,
                                  "nomination_ms": 0.0, "proxy_ik_ms": 0.0}

        def local_probe(model, geometry, base, trial, trans, asset, route, i, **kwargs):
            if torch.equal(trial, local_trial):
                return {"hand": {**bad_hand, "contact": True, "contact_legacy": True,
                                 "thigh_patches": 3, "contact_residual_mm": 1.0},
                        "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                        "after": before, "refined_v": torch.zeros(1, 10475, 3),
                        "refined_j": torch.zeros(1, 55, 3), "rejection_key": None,
                        "veto": None, "metric": (False, 0, 0, 1.0)}
            return {"hand": bad_hand, "surface": torch.zeros(1, 10475, 3),
                    "joints": torch.zeros(1, 55, 3), "after": None, "refined_v": None,
                    "refined_j": None, "rejection_key": "body_self_intersection",
                    "veto": None, "metric": (False, 0, 21, 5.0)}

        patches = self._patch_upper_env(fake_model, before, solve_small)
        patches += [
            mock.patch.object(ur, "_exact_probe", side_effect=local_probe),
            mock.patch.object(ur, "_local_refinement_trials", return_value=[(0.0, local_trial, local_detail)]),
        ]
        for patch in patches:
            patch.start()
        try:
            _, trace = ur.refine_upper(fake_model, pose, translation, _asset(), None, [1, 2], policy=IMPROVED)
            move = trace["moves"][0]
            self.assertTrue(move["applied"])
            self.assertEqual(move["exact_tried"], 6)
            self.assertEqual(move["local_refinement_checked"], 1)
            self.assertTrue(move.get("local_refinement"))
        finally:
            for patch in reversed(patches):
                patch.stop()


class RankingAndPurityTests(unittest.TestCase):
    def _geometry(self, feet_right):
        return {
            "intersecting_triangles_by_component": {},
            "components_enclosed_by_human_mesh": [],
            "ground_penetration_mm": 0.0,
            "maximum_sampled_penetration_mm": 0.0,
            "sampled_penetration_mm_by_component": {},
            "seat_gap_mm": {"left": 1.0, "right": 1.0},
            "feet_gap_mm": {"left": {"heel": 1.0, "forefoot": 1.0}, "right": feet_right},
        }

    def _upper(self):
        return {
            "hands": {
                "left": {"state": "free", "contact": False, "contact_legacy": False,
                         "self_triangle_pairs": {}, "contact_residual_mm": 0.0},
                "right": {"state": "free", "contact": False, "contact_legacy": False,
                          "self_triangle_pairs": {}, "contact_residual_mm": 0.0},
            },
            "deficit": (0, 0, 0, 0.0), "all_contacts_clear": True,
        }

    def _plantar(self, right_heal, right_fore, right_pass):
        return {"sides": [
            {"side": "left", "intended_state": "LIFTED", "support_status": "PASS",
             "support_violation_mm": 0.0, "tilt_gap_mm": 1.0},
            {"side": "right", "intended_state": "PLANTED",
             "support_status": "PASS" if right_pass else "FAIL",
             "support_violation_mm": max(0.0, right_fore - 8.0, -0.1 - right_heal),
             "tilt_gap_mm": abs(right_heal - right_fore)},
        ]}

    def test_planted_foot_improvement_beats_zero_motion_candidate(self):
        motion_a = {"root_xy_mm": 0.0, "root_z_mm": 0.0, "joint_max_deg": 0.0, "joint_median_deg": 0.0,
                    "wrist_mm": [0.0, 0.0], "elbow_mm": [0.0, 0.0]}
        motion_b = {**motion_a, "joint_max_deg": 5.0}
        geom_a = self._geometry({"heel": 5.0, "forefoot": 22.0})
        geom_b = self._geometry({"heel": 1.0, "forefoot": 3.0})
        plantar_a = self._plantar(5.0, 22.0, False)
        plantar_b = self._plantar(1.0, 3.0, True)
        visual = {"status": "available", "robust_mean_px": 10.0}
        rank_a = candidate_rank(geom_a, self._upper(), motion_a, policy=IMPROVED, plantar=plantar_a, visual=visual)
        rank_b = candidate_rank(geom_b, self._upper(), motion_b, policy=IMPROVED, plantar=plantar_b, visual=visual)
        self.assertLess(rank_b, rank_a)
        foot_rank_a = candidate_rank(geom_a, self._upper(), motion_a, policy=FOOT, plantar=plantar_a)
        foot_rank_b = candidate_rank(geom_b, self._upper(), motion_b, policy=FOOT, plantar=plantar_b)
        self.assertLess(foot_rank_b, foot_rank_a)
        legacy_rank_a = candidate_rank(geom_a, self._upper(), motion_a, policy=LEGACY)
        legacy_rank_b = candidate_rank(geom_b, self._upper(), motion_b, policy=LEGACY)
        # Legacy ranking has no trusted foot term, so larger motion loses despite better support.
        self.assertLess(legacy_rank_a, legacy_rank_b)

    def test_copy_prediction_does_not_alias_baseline(self):
        tensors = {
            "pose": torch.ones(55, 3), "translation": torch.ones(3), "packed": torch.ones(69),
            "vertices": torch.ones(10475, 3), "joints": torch.ones(55, 3),
            "trace": {"route": [1, 2]},
        }
        copied = gr._copy_prediction(tensors)
        copied["pose"].zero_()
        self.assertTrue(torch.equal(tensors["pose"], torch.ones(55, 3)))
        self.assertNotEqual(copied["pose"].data_ptr(), tensors["pose"].data_ptr())

    def test_policy_resolution_and_seat_min_rule(self):
        self.assertIs(resolve_policy("legacy"), LEGACY)
        self.assertIs(resolve_policy("improved"), IMPROVED)
        with self.assertRaises(ValueError):
            resolve_policy("unknown")
        # A side seat gap above 5 mm does not fail the historical min-gap seat gate.
        geometry = self._geometry({"heel": 1.0, "forefoot": 1.0})
        geometry["seat_gap_mm"] = {"left": 2.0, "right": 9.7}
        rank = candidate_rank(geometry, self._upper(), {"root_xy_mm": 0.0, "root_z_mm": 0.0,
                                                        "joint_max_deg": 0.0, "joint_median_deg": 0.0,
                                                        "wrist_mm": [0.0, 0.0], "elbow_mm": [0.0, 0.0]},
                              policy=IMPROVED, plantar=self._plantar(1.0, 1.0, True))
        self.assertEqual(rank[0][0], 0)


if __name__ == "__main__":
    unittest.main()
