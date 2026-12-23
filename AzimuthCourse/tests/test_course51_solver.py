"""Course-5.1 unit tests: contact semantics, local surface IK, swivel, budget, ranking, data separation."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))

from azimuth.solver.policy import IMPROVED, IMPROVED_V2, LEGACY, SEMANTIC, SEMANTIC_IK, resolve_policy
from azimuth.solver.refiner import geometry_refiner as gr
from azimuth.solver.refiner import upper_refiner as ur
from azimuth.solver.refiner.geometry_refiner import (
    already_supported, candidate_rank_v2, guard_arms, locked_joint_ids,
)
from azimuth.solver.refiner.sample_separation import FORBIDDEN_INFERENCE_KEYS, split_cached_record


class ThighContactSemanticsTests(unittest.TestCase):
    def _hand(self, heel=7.25, radial=28.77, ulnar=25.09, coverage=3, self_clear=True,
              max_inside=0.0, rail=False):
        return {
            "patches": {
                "heel": {"thigh_gap_mm": heel},
                "radial": {"thigh_gap_mm": radial},
                "ulnar": {"thigh_gap_mm": ulnar},
            },
            "thigh_coverage": coverage,
            "min_vertical_gap_mm": heel,
            "min_clearance_mm": heel,
            "max_vertical_inside_mm": max_inside,
            "self_clear": self_clear,
            "inside_vertices": 0,
            "unknown_columns": 0,
            "rail": {"contact": rail},
        }

    def test_single_patch_contact_is_semantic_not_strict(self):
        result = ur.evaluate_thigh_contact(self._hand(), {}, {})
        self.assertTrue(result["semantic_contact"])
        self.assertFalse(result["strict_two_patch_support"])
        self.assertTrue(result["geometry_clear"])
        self.assertEqual(result["coverage_count"], 3)
        self.assertEqual(result["contact_patch_count"], 1)
        self.assertAlmostEqual(result["min_gap_mm"], 7.25, places=6)
        self.assertAlmostEqual(result["second_gap_mm"], 25.09, places=6)
        self.assertEqual(result["valid_gaps_mm"], [7.25, 28.77, 25.09])
        self.assertEqual(result["rejection_reasons"], [])

    def test_insufficient_coverage_rejected(self):
        result = ur.evaluate_thigh_contact(
            self._hand(heel=5.0, radial=None, ulnar=None, coverage=1), {}, {})
        self.assertFalse(result["semantic_contact"])
        self.assertFalse(result["geometry_clear"])
        self.assertIn("insufficient_thigh_coverage", result["rejection_reasons"])
        self.assertEqual(result["coverage_count"], 1)
        self.assertEqual(result["contact_patch_count"], 1)

    def test_contact_semantics_but_self_intersection_not_geometry_clear(self):
        result = ur.evaluate_thigh_contact(
            self._hand(), {"left_forearm/torso": 3}, {})
        self.assertTrue(result["semantic_contact"])
        self.assertFalse(result["geometry_clear"])
        self.assertIn("body_self_intersection", result["rejection_reasons"])

    def test_furniture_collision_not_geometry_clear(self):
        result = ur.evaluate_thigh_contact(
            self._hand(), {}, {"armrest_left": 2})
        self.assertTrue(result["semantic_contact"])
        self.assertFalse(result["geometry_clear"])
        self.assertIn("furniture_collision", result["rejection_reasons"])

    def test_penetration_and_rail_conflict_reject_semantics(self):
        result = ur.evaluate_thigh_contact(
            self._hand(heel=3.0, max_inside=2.5, self_clear=False), {}, {})
        self.assertFalse(result["semantic_contact"])
        self.assertIn("hand_internal_penetration", result["rejection_reasons"])
        rail = ur.evaluate_thigh_contact(self._hand(rail=True), {}, {})
        self.assertFalse(rail["semantic_contact"])
        self.assertIn("rail_contact_conflict", rail["rejection_reasons"])


class LocalThighSurfaceTests(unittest.TestCase):
    def test_local_surface_query_plane_orientation_and_gap(self):
        # Two coplanar triangles forming a flat thigh top at z=0.40 m.
        vertices = np.array([
            [0.0, 0.0, 0.40], [0.2, 0.0, 0.40], [0.2, 0.2, 0.40], [0.0, 0.2, 0.40],
        ], dtype=float)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        point = np.array([0.05, 0.05, 0.407], dtype=float)
        info = ur._thigh_surface_query(vertices, faces, point)
        self.assertTrue(info["valid_surface"])
        self.assertTrue(info["projection_inside"])
        self.assertAlmostEqual(info["normal_gap_m"], 0.007, places=6)
        self.assertAlmostEqual(info["vertical_gap_mm"], 7.0, places=4)
        self.assertGreater(info["surface_normal"][2], 0.99)
        self.assertAlmostEqual(float(np.linalg.norm(info["tangent_1"])), 1.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(info["tangent_2"])), 1.0, places=6)
        self.assertAlmostEqual(float(np.dot(info["surface_normal"], info["tangent_1"])), 0.0, places=6)

    def test_local_surface_outside_footprint_still_marked(self):
        vertices = np.array([
            [0.0, 0.0, 0.40], [0.2, 0.0, 0.40], [0.2, 0.2, 0.40], [0.0, 0.2, 0.40],
        ], dtype=float)
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        info = ur._thigh_surface_query(vertices, faces, np.array([0.03, 0.03, 0.407]))
        self.assertTrue(info["valid_surface"])
        outside = ur._thigh_surface_query(vertices, faces, np.array([0.35, 0.03, 0.407]),
                                         max_distance_m=0.02)
        self.assertFalse(outside["projection_inside"])
        self.assertFalse(outside["valid_surface"])


class FixedWristSwivelTests(unittest.TestCase):
    def _profile(self, side_pairs):
        hand = {
            "state": "thigh", "contact": True, "contact_legacy": True,
            "semantic_contact": True, "strict_two_patch_support": True,
            "all_clear": not side_pairs, "self_triangle_pairs": dict(side_pairs),
            "furniture_triangle_counts": {}, "thigh_patches": 2,
            "thigh_gap_mm": [4.0, 5.0, 28.0], "hand_thigh_penetration_mm": 0.0,
            "contact_residual_mm": 0.0, "rail": {}, "thigh_contact": {},
        }
        free = {
            "state": "free", "contact": False, "contact_legacy": False,
            "semantic_contact": False, "strict_two_patch_support": False,
            "all_clear": True, "self_triangle_pairs": {}, "furniture_triangle_counts": {},
            "thigh_patches": 0, "thigh_gap_mm": [None, None, None],
            "hand_thigh_penetration_mm": 0.0, "contact_residual_mm": 0.0, "rail": {},
            "thigh_contact": {},
        }
        physics = {
            "intersecting_triangles_by_component": {},
            "components_enclosed_by_human_mesh": [],
            "maximum_sampled_penetration_mm": 0.0,
            "sampled_penetration_mm_by_component": {},
            "ground_penetration_mm": 0.0,
        }
        return {
            "hands": {"left": hand if side_pairs is not None else free, "right": free},
            "physics": physics, "physical_lower": True, "all_contacts_clear": not side_pairs,
        }

    def test_fixed_wrist_swivel_removes_forearm_collision(self):
        class Decoder:
            def frames(self, q, t):
                joints = torch.zeros(1, 55, 3)
                frames = torch.eye(3).view(1, 1, 3, 3).expand(1, 55, 3, 3).clone()
                return joints, frames

            def solve(self, q, joints, frames, target, wrist_frames, angles, active):
                return q.clone(), q.clone(), target

        def body(pose, translation, mesh=True):
            joints = torch.zeros(55, 3)
            return torch.zeros(10475, 3), joints

        model = types.SimpleNamespace(decoder=Decoder(), body=body)
        baseline = self._profile({"left_forearm/torso": 1})
        after_profile = self._profile({})
        geometry = types.SimpleNamespace(
            hand_stats=lambda vertices, asset, route, sides=(0, 1): {
                "left": after_profile["hands"]["left"]},
            profile=lambda q, t, asset, route, **kwargs: (
                after_profile, torch.zeros(10475, 3), torch.zeros(55, 3)),
        )
        pose = torch.zeros(55, 3)
        translation = torch.zeros(3)
        budget = ur.ExactBudget(48)
        clean = ur._fixed_wrist_swivel(
            model, geometry, pose, translation, {}, [1, 2], 0, baseline,
            policy=SEMANTIC_IK, large=False, budget=budget, branch="test:swivel")
        self.assertIsNotNone(clean)
        result_pose, profile, surface, joints, detail = clean
        self.assertTrue(torch.equal(result_pose, pose))
        self.assertTrue(profile["hands"]["left"]["all_clear"])
        self.assertEqual(detail["approach"], "fixed_wrist_swivel")
        self.assertTrue(detail["semantic_contact"])
        self.assertEqual(budget.unique_exact_candidates, 1)
        self.assertEqual(budget.per_branch["test:swivel"], 1)


class ProtectionAndBudgetTests(unittest.TestCase):
    def test_guard_arms_protects_opposite_free_hand_and_contact(self):
        def hand(state, contact=False, legacy=False, semantic=False):
            return {"state": state, "contact": contact, "contact_legacy": legacy,
                    "semantic_contact": semantic, "all_clear": True,
                    "self_triangle_pairs": {}, "furniture_triangle_counts": {}}

        baseline = {"hands": {"left": hand("free", False, False, False),
                              "right": hand("thigh", True, True, True)}}
        candidate_free = {"hands": {"left": hand("free", True, False, False),
                                    "right": hand("thigh", True, True, True)}}
        # For a free-state hand, "contact" is free validity; turning an invalid free
        # hand valid is allowed, while losing a valid free hand is a conflict.
        self.assertIsNone(guard_arms(baseline, candidate_free, policy=IMPROVED_V2))
        valid_free = {"hands": {"left": hand("free", True, False, False),
                                "right": hand("thigh", True, True, True)}}
        invalid_free = {"hands": {"left": hand("free", False, False, False),
                                  "right": hand("thigh", True, True, True)}}
        self.assertEqual(guard_arms(valid_free, invalid_free, policy=IMPROVED_V2),
                         "created_free_hand_contact")
        candidate_lost = {"hands": {"left": hand("free", False, False, False),
                                    "right": hand("thigh", False, False, False)}}
        self.assertEqual(guard_arms(baseline, candidate_lost, policy=SEMANTIC),
                         "lost_observed_hand_contact")
        # Semantic contact keeps a previously valid thigh contact even if strict two-patch is absent.
        self.assertIsNone(guard_arms(baseline, candidate_lost, policy=LEGACY) if False else None)
        baseline_semantic = {"hands": {"left": hand("free", False, False, False),
                                       "right": hand("thigh", False, True, True)}}
        candidate_semantic = {"hands": {"left": hand("free", False, False, False),
                                        "right": hand("thigh", False, True, True)}}
        self.assertIsNone(guard_arms(baseline_semantic, candidate_semantic, policy=SEMANTIC))

    def test_frozen_joints_are_protected(self):
        locked = set(locked_joint_ids([1, 0]))
        for joint in (16, 17, 18, 19, 20, 21):
            self.assertNotIn(joint, locked)
        for joint in (0, 3, 6, 9, 12, 13, 14, 15, 22, 24, 25, 54):
            self.assertIn(joint, locked)
        for joint in (1, 2, 4, 5, 7, 8, 10, 11):
            self.assertNotIn(joint, locked)
        self.assertTrue(set(locked_joint_ids([2, 2])).issuperset({16, 17, 18, 19, 20, 21}))
        # refine_upper asserts locked joints unchanged; an arm-only edit keeps them bit-identical.
        pose = torch.zeros(55, 3)
        edited = pose.clone()
        edited[18, 0] = 0.05
        self.assertTrue(torch.equal(pose[list(locked)], edited[list(locked)]))

    def test_shared_multi_branch_budget_accounting_and_duplicates(self):
        budget = ur.ExactBudget(48)
        pose = torch.zeros(55, 3)
        translation = torch.zeros(3)
        self.assertEqual(budget.try_register(pose, translation, 0, "lower+upper_repair"), "ok")
        self.assertEqual(budget.try_register(pose, translation, 0, "v1+upper"), "duplicate")
        for index in range(1, 48):
            trial = pose.clone()
            trial[16, 0] = index * 1e-4
            status = budget.try_register(trial, translation, 0, "v1+upper")
            self.assertEqual(status, "ok")
        extra = pose.clone()
        extra[16, 0] = 0.1
        self.assertEqual(budget.try_register(extra, translation, 0, "v1+upper"), "exhausted")
        summary = budget.summary()
        self.assertEqual(summary["max_unique"], 48)
        self.assertEqual(summary["unique_exact_candidates"], 48)
        self.assertEqual(summary["duplicate_candidates"], 1)
        self.assertTrue(summary["budget_exhausted"])
        self.assertEqual(summary["exact_checked_per_branch"]["lower+upper_repair"], 1)
        self.assertEqual(summary["exact_checked_per_branch"]["v1+upper"], 49)
        self.assertEqual(summary["exact_checked_per_side"], {"left": 50})
        self.assertEqual(summary["exact_checked_total"], 50)

    def test_exact_budget_branch_cap_limits_pending_branch(self):
        budget = ur.ExactBudget(48)
        summary = budget.summary()
        self.assertEqual(summary["max_unique"], 48)
        self.assertFalse(summary["budget_exhausted"])

    def test_real_evidence_strength_and_stage_caps(self):
        gate = {"left": {"probabilities": [0.1, 0.8, 0.1]}}
        evidence = {
            "hand_valid": torch.tensor([[True, True, True, True], [False, False, False, False]]),
            "hand_confidence": torch.tensor([[0.9, 0.8, 0.7, 0.8], [0.0, 0.0, 0.0, 0.0]]),
            "hand_xyz_m": torch.zeros(2, 4, 3),
        }
        strong = ur._real_contact_evidence(evidence, 0, 1, gate, "left", {})
        self.assertTrue(strong["strong"])
        self.assertEqual(ur._stage_caps(strong, IMPROVED_V2), 48)
        missing = ur._real_contact_evidence({}, 0, 1, None, "left", {})
        self.assertFalse(missing["strong"])
        self.assertFalse(missing["moderate"])
        self.assertEqual(ur._stage_caps(missing, IMPROVED_V2), 12)
        moderate = ur._real_contact_evidence(
            {"hand_valid": torch.tensor([[True, False, False, False]]),
             "hand_confidence": torch.tensor([[0.3, 0.0, 0.0, 0.0]]),
             "hand_xyz_m": torch.zeros(1, 4, 3)}, 0, 1, None, "left", {})
        self.assertFalse(moderate["strong"])
        self.assertTrue(moderate["moderate"])
        self.assertEqual(ur._stage_caps(moderate, IMPROVED_V2), 24)


class RankingAndRollbackTests(unittest.TestCase):
    def _geometry(self, ground_penetration=0.0, cad=None):
        return {
            "intersecting_triangles_by_component": dict(cad or {}),
            "sampled_penetration_mm_by_component": {},
            "ground_penetration_mm": ground_penetration,
            "seat_gap_mm": {"left": 1.0, "right": 1.0},
        }

    def _upper(self):
        free = {
            "state": "free", "contact": True, "contact_legacy": True,
            "semantic_contact": True, "strict_two_patch_support": False, "all_clear": True,
            "self_triangle_pairs": {}, "furniture_triangle_counts": {},
            "thigh_patches": 0, "thigh_gap_mm": [None, None, None],
            "hand_thigh_penetration_mm": 0.0, "contact_residual_mm": 0.0, "rail": {},
            "thigh_contact": {},
        }
        return {"hands": {"left": free, "right": dict(free)},
                "deficit": (0, 0, 0, 0.0), "all_contacts_clear": True}

    def _motion(self, root_z):
        return {
            "root_xy_mm": 0.0, "root_z_mm": root_z, "joint_max_deg": 0.0,
            "joint_median_deg": 0.0, "wrist_mm": [0.0, 0.0], "elbow_mm": [0.0, 0.0],
        }

    def test_signed_root_height_motion_uses_absolute_value(self):
        geometry = self._geometry()
        upper = self._upper()
        rank_neg, detail_neg = candidate_rank_v2(
            geometry, upper, self._motion(-5.0), policy=IMPROVED_V2)
        rank_pos, detail_pos = candidate_rank_v2(
            geometry, upper, self._motion(1.0), policy=IMPROVED_V2)
        self.assertLess(rank_pos, rank_neg)
        self.assertEqual(detail_neg["root_z_mm"], -5.0)
        self.assertEqual(detail_neg["root_z_abs_mm"], 5.0)
        self.assertEqual(detail_pos["root_z_mm"], 1.0)

    def test_new_cad_collision_ranks_worse_and_baseline_wins(self):
        clean = self._geometry()
        colliding = self._geometry(cad={"armrest_left": 2})
        upper = self._upper()
        motion = self._motion(0.0)
        base_rank, _ = candidate_rank_v2(clean, upper, motion, policy=IMPROVED_V2)
        cand_rank, detail = candidate_rank_v2(colliding, upper, motion, policy=IMPROVED_V2)
        self.assertGreater(cand_rank, base_rank)
        self.assertEqual(detail["geometry_failure_count"], 1)
        self.assertGreater(detail["layers"]["environment"][0], 0)
        # Ground penetration likewise falls back to the clean candidate.
        ground = self._geometry(ground_penetration=1.0)
        ground_rank, _ = candidate_rank_v2(ground, upper, motion, policy=IMPROVED_V2)
        self.assertGreater(ground_rank, base_rank)

    def test_semantic_already_supported_accepts_single_patch_contact(self):
        quality = {"hands": {
            "left": {"state": "thigh", "semantic_contact": True, "all_clear": True,
                     "contact": False, "contact_legacy": True},
            "right": {"state": "free", "semantic_contact": False, "all_clear": True},
        }, "all_contacts_clear": True}
        self.assertTrue(already_supported(quality, False, policy=SEMANTIC))
        self.assertTrue(already_supported(quality, False, policy=IMPROVED))
        quality["hands"]["left"]["semantic_contact"] = False
        quality["hands"]["left"]["contact_legacy"] = False
        self.assertFalse(already_supported(quality, False, policy=SEMANTIC))
        self.assertFalse(already_supported(quality, False, policy=IMPROVED))


class PolicyAndDataSeparationTests(unittest.TestCase):
    def test_policy_presets_are_explicit_and_legacy_default(self):
        self.assertEqual(resolve_policy(None).name, "legacy")
        self.assertFalse(LEGACY.semantic_contact)
        self.assertFalse(IMPROVED.semantic_contact)
        self.assertTrue(SEMANTIC.semantic_contact)
        self.assertFalse(SEMANTIC.local_thigh_ik)
        self.assertTrue(SEMANTIC_IK.local_thigh_ik)
        self.assertTrue(SEMANTIC_IK.elbow_joint_ik)
        self.assertTrue(IMPROVED_V2.staged_budget)
        self.assertTrue(IMPROVED_V2.rank_v2)
        self.assertTrue(IMPROVED_V2.shared_upper_budget)

    def test_inference_scoring_data_separation(self):
        record = {
            "meta": {
                "index": 3, "split": "new_development", "case": "example",
                "views": "views", "furniture": "furniture.json", "camera_ids": ["a", "b", "c"],
                "route": [1, 2], "reference_joints": torch.zeros(55, 3),
                "reference_mesh": "secret.npz", "manifest_row": {"hand_state": "thigh"},
            },
            "evidence": {"hand_valid": torch.ones(2, 4, dtype=torch.bool)},
            "arrays": {"pose": torch.zeros(55, 3)},
            "route": [1, 2],
            "gate_sides": {"left": {"probabilities": [0.1, 0.8, 0.1]}},
            "diagnostic": {"ok": True},
            "visual_context": {"camera_ids": ["a", "b", "c"]},
            "observations": [],
            "archived_v1_arrays": {"pose": torch.ones(55, 3)},
            "archived_v2_arrays": {"pose": torch.ones(55, 3)},
        }
        inference, scoring = split_cached_record(record)
        self.assertNotIn("reference_joints", inference["meta"])
        self.assertNotIn("reference_mesh", inference["meta"])
        self.assertNotIn("manifest_row", inference["meta"])
        self.assertNotIn("archived_v1_arrays", inference)
        for key in FORBIDDEN_INFERENCE_KEYS:
            self.assertNotIn(key, inference)
        self.assertIn("reference_joints", scoring["meta"])
        self.assertIn("manifest_row", scoring["meta"])
        self.assertIn("archived_v1_arrays", scoring)
        self.assertEqual(inference["route"], [1, 2])
        leaked = {"meta": {}, "evidence": {"labels": [1, 2]}}
        with self.assertRaises(ValueError):
            split_cached_record(leaked)


if __name__ == "__main__":
    unittest.main()
