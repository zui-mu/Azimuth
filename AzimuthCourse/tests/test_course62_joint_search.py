"""Course-6.2 tests: unified runtime, stable lower scoring, joint beam orchestration."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))

from azimuth.runtime_config import apply_runtime_config, read_runtime_config, runtime_identity
from azimuth.solver.policy import JOINT_V4, STABLE_V4, resolve_policy
from azimuth.solver.refiner import geometry_refiner as gr
from azimuth.solver.refiner import lower_refiner as lr
from azimuth.solver.refiner import upper_refiner as ur


class RuntimeUnificationTests(unittest.TestCase):
    def test_default_config_applies_torch_and_opencv_threads_and_records_identity(self):
        cfg = apply_runtime_config(None)
        self.assertEqual(cfg["applied_threads"]["torch_threads"], 4)
        self.assertEqual(cfg["applied_threads"]["torch_interop_threads"], 1)
        self.assertEqual(cfg["applied_threads"]["opencv_threads"], 2)
        identity = runtime_identity()
        self.assertEqual(identity["torch_threads"], 4)
        self.assertEqual(identity["torch_interop_threads"], 1)
        self.assertEqual(identity["opencv_threads"], 2)
        self.assertEqual(identity["device"], "cpu")
        self.assertIn("torch", identity)
        self.assertIn("opencv", identity)

    def test_config_file_accepts_opencv_threads_and_rejects_unknown_fields(self):
        with tempfile.TemporaryDirectory(dir=COURSE_ROOT) as tmp:
            path = Path(tmp) / "runtime.json"
            path.write_text(json.dumps({"torch_threads": 4, "torch_interop_threads": 1, "opencv_threads": 2}), encoding="utf-8")
            parsed = read_runtime_config(path)
            self.assertEqual(parsed["settings"]["opencv_threads"], 2)
            path.write_text(json.dumps({"unknown": 1}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported runtime config"):
                read_runtime_config(path)
        apply_runtime_config(None)


class StablePlantarScoringTests(unittest.TestCase):
    def _score(self, **overrides):
        values = dict(pose=torch.zeros(55, 3), translation=torch.zeros(3), side=0,
                      heel_gap_m=0.0008, forefoot_gap_m=0.0008, target_gap_m=0.0008,
                      support_center_m=[0.0, 0.0], angle_max_deg=5.0,
                      knee_hint_offset_m=0.0, root_shift_m=0.0, intent_state="PLANTED",
                      candidate_id="a", center_shift_m=0.0001, ankle_motion_m=0.00001)
        values.update(overrides)
        return lr.score_plantar_candidate(**values)

    def test_near_equivalent_candidates_share_quantized_support_tier_and_tie_by_candidate_id(self):
        a = self._score(candidate_id="a", heel_gap_m=0.00081, forefoot_gap_m=0.00079)
        b = self._score(candidate_id="b", heel_gap_m=0.00079, forefoot_gap_m=0.00081)
        self.assertTrue(a["feasible"] and b["feasible"])
        self.assertEqual(a["stable_components"], b["stable_components"])
        ordered = sorted([b, a], key=lambda item: item["stable_rank_key"])
        self.assertEqual([item["candidate_id"] for item in ordered], ["a", "b"])

    def test_motion_visual_and_support_quality_drive_ranking_for_equivalent_support(self):
        base = self._score(candidate_id="z", angle_max_deg=5.0, center_shift_m=0.0001)
        smaller_motion = self._score(candidate_id="y", angle_max_deg=1.0, center_shift_m=0.0001)
        smaller_visual = self._score(candidate_id="x", angle_max_deg=5.0, center_shift_m=0.00001)
        self.assertLess(smaller_motion["stable_rank_key"], base["stable_rank_key"])
        self.assertLess(smaller_visual["stable_rank_key"], base["stable_rank_key"])

    def test_illegal_candidate_is_rejected_by_physical_check_not_equivalent_to_feasible(self):
        bad = self._score(candidate_id="bad", heel_gap_m=-0.001, forefoot_gap_m=0.0008)
        good = self._score(candidate_id="good")
        self.assertFalse(bad["feasible"])
        self.assertIn("heel_outside_plant_window", bad["hard_failure_reasons"])
        self.assertGreater(bad["stable_rank_key"], good["stable_rank_key"])
        self.assertLess(bad["plantar_residual_mm"], 0.0) if False else None
        self.assertGreater(bad["plantar_residual_mm"], 0.0)

    def test_beam_candidate_distinct_uses_actual_geometry_thresholds(self):
        pose = torch.zeros(55, 3)
        trans = torch.zeros(3)
        details = {"selected_target_gaps_mm": {"left": 0.8}}
        tiny = pose.clone(); tiny[1, 0] = 0.001  # 0.057 deg < 0.2 deg
        self.assertFalse(lr._beam_candidate_distinct(tiny, trans, details, [(pose, trans, details)]))
        clear = pose.clone(); clear[1, 0] = 0.05  # > 0.2 deg
        self.assertTrue(lr._beam_candidate_distinct(clear, trans, details, [(pose, trans, details)]))


class JointSearchOrchestrationTests(unittest.TestCase):
    def _fake_model(self):
        def body(pose, translation):
            joints = torch.zeros(55, 3)
            vertices = torch.zeros(10475, 3)
            return vertices, joints
        class Body:
            faces = torch.zeros((1, 3), dtype=torch.long)
            vertex_joints = None
            template = None
            model_to_chair = torch.eye(3)
            def __call__(self, pose, translation, mesh=True):
                return body(pose, translation)
        return types.SimpleNamespace(body=Body())

    def _candidates(self, poses):
        out = []
        for index, pose in enumerate(poses):
            trace = {"protecting_lift": [False, False], "confident_ground": [True, True],
                     "foot_intent": [{"side": "left", "state": "PLANTED", "enough_visual": True},
                                     {"side": "right", "state": "PLANTED", "enough_visual": True}],
                     "mode": "small_plantar_dual", "lower_candidate_id": f"cand{index}"}
            out.append({"pose": pose, "translation": torch.zeros(3), "trace": trace,
                        "candidate_id": f"cand{index}", "mode": "small_plantar_dual"})
        return out

    def _quality(self, score):
        hand = {"state": "thigh", "contact": score, "contact_legacy": score,
                "semantic_contact": score, "strict_two_patch_support": score, "all_clear": score,
                "self_triangle_pairs": {}, "furniture_triangle_counts": {},
                "thigh_patches": 2 if score else 0, "thigh_gap_mm": [1.0, 2.0, 30.0]}
        free = {**hand, "state": "free", "contact": True, "contact_legacy": True,
                "semantic_contact": False, "thigh_patches": 0, "thigh_gap_mm": [None] * 3}
        physics = {"intersecting_triangles_by_component": {},
                   "components_enclosed_by_human_mesh": [],
                   "sampled_penetration_mm_by_component": {}, "ground_penetration_mm": 0.0,
                   "seat_gap_mm": {"left": 1.0, "right": 1.0}}
        return {"hands": {"left": hand, "right": free}, "physics": physics,
                "all_contacts_clear": bool(score), "deficit": (0, 0, 0, 0.0)}

    def _run_joint(self, candidate_count, complete_mode):
        model = self._fake_model()
        refiner = gr.GeometryRefiner(model)
        baseline_pose = torch.zeros(55, 3)
        result = {"pose": baseline_pose, "translation": torch.zeros(3),
                  "vertices": torch.zeros(10475, 3), "joints": torch.zeros(55, 3),
                  "packed": torch.zeros(69), "trace": {"route": [1, 2]}}
        poses = [baseline_pose.clone() for _ in range(candidate_count)]
        for i, pose in enumerate(poses):
            pose[18, 0] = 0.01 * (i + 1)
        candidates = self._candidates(poses)
        calls = []

        def fake_lower(*args, **kwargs):
            return candidates, {"mode": "unchanged", "protecting_lift": [False, False],
                                "confident_ground": [True, True], "foot_intent": []}

        def fake_core(self, result, asset, evidence, *, policy=None, visual_context=None,
                      lower_override=None, call_quota=None, branch_prefix="", budgets=None):
            calls.append({"prefix": branch_prefix, "quota": call_quota,
                          "pose": None if lower_override is None else lower_override[0].clone(),
                          "budgets": budgets})
            pose = result["pose"].clone() if lower_override is None else lower_override[0].clone()
            tr = {"chosen": branch_prefix + "lower", "fallback_reason": None,
                  "frozen_hand_route": [1, 2], "applied_route": [1, 2],
                  "proposals": [], "hand_candidate_counts": {"left": {"branches": []}},
                  "candidate_ranks": [], "motion": {"root_xy_mm": 0.0, "root_z_mm": 0.0,
                                                     "joint_max_deg": 0.0, "joint_median_deg": 0.0,
                                                     "wrist_mm": [0.0, 0.0], "elbow_mm": [0.0, 0.0]},
                  "rejection_counts": {}, "lower": lower_override[2] if lower_override else {}}
            return {"pose": pose, "translation": result["translation"].clone(),
                    "packed": result["packed"].clone(),
                    "vertices": result["vertices"].clone(), "joints": result["joints"].clone(),
                    "trace": result["trace"], "refiner_trace": tr}

        def fake_quality(model_, pose, translation, asset, route, **kwargs):
            idx = int(round(float(pose[18, 0]) / 0.01)) if float(pose[18, 0]) > 0 else 0
            if complete_mode == "primary":
                score = True
            elif complete_mode == "alternate":
                score = idx >= 2
            else:
                score = False
            return self._quality(score)

        asset = {"armrests": {"left": {}, "right": {}}}
        patches = [
            mock.patch.object(gr, "validate_cad", return_value=None),
            mock.patch.object(lr, "refine_lower_candidates", side_effect=fake_lower),
            mock.patch.object(gr.GeometryRefiner, "_refine_core", new=fake_core),
            mock.patch.object(ur, "upper_quality", side_effect=fake_quality),
            mock.patch.object(gr, "candidate_rank_v2",
                              side_effect=lambda geometry, upper, motion, **kw: ((0,), {})),
            mock.patch.object(gr, "trace_motion", side_effect=lambda before, after, body: {
                "root_xy_mm": 0.0, "root_z_mm": 0.0, "joint_max_deg": 0.0,
                "joint_median_deg": 0.0, "wrist_mm": [0.0, 0.0], "elbow_mm": [0.0, 0.0]}),
            mock.patch.object(gr, "physical_metrics", return_value={
                "intersecting_triangles_by_component": {}, "components_enclosed_by_human_mesh": [],
                "sampled_penetration_mm_by_component": {}, "ground_penetration_mm": 0.0,
                "seat_gap_mm": {"left": 1.0, "right": 1.0}}),
            mock.patch.object(lr, "refine_lower", return_value=(baseline_pose, torch.zeros(3), {})),
        ]
        for patch in patches:
            patch.start()
        try:
            output = refiner.refine(result, asset, None, policy=JOINT_V4, visual_context=None)
        finally:
            for patch in reversed(patches):
                patch.stop()
        return output, calls

    def test_primary_complete_early_stops_and_beam_width_is_limited(self):
        output, calls = self._run_joint(5, "primary")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["quota"], JOINT_V4.joint_primary_cap)
        joint = output["refiner_trace"]["joint_search"]
        self.assertEqual(joint["lower_candidates_retained"], 3)
        self.assertEqual(joint["lower_candidates_expanded"], 1)
        self.assertEqual(joint["early_stop_reason"], "primary_complete")
        for key in ("selected_lower_candidate_id", "lower_candidates_generated",
                    "lower_candidates_retained", "lower_candidates_expanded",
                    "upper_branch_count", "exact_checked_total_per_hand",
                    "ordinary_exact_per_hand", "local_exact_per_hand",
                    "terminal_rejection_reasons", "selected_reason", "fallback_reason"):
            self.assertIn(key, joint)
        for key in ("refined_pose", "refined_translation", "refined_vertices", "refined_joints"):
            self.assertIn(key, output)

    def test_alternate_expansion_uses_own_lower_candidate_and_stops_on_complete(self):
        output, calls = self._run_joint(3, "alternate")
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(len(calls), 2)
        self.assertFalse(torch.equal(calls[0]["pose"], calls[1]["pose"]))
        self.assertIs(calls[0]["budgets"], calls[1]["budgets"])
        for budget in calls[0]["budgets"].values():
            self.assertEqual(budget.max_unique, 48)
        joint = output["refiner_trace"]["joint_search"]
        self.assertEqual(joint["lower_candidates_expanded"], 2)
        self.assertEqual(joint["early_stop_reason"], "alternate_complete")
        self.assertTrue(joint["selected_lower_candidate_id"].startswith("cand"))

    def test_single_lower_candidate_receives_full_budget_without_alternate_partition(self):
        output, calls = self._run_joint(1, "none")
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["quota"])
        joint = output["refiner_trace"]["joint_search"]
        self.assertEqual(joint["early_stop_reason"], "single_lower_candidate_full_budget")
        self.assertEqual(joint["lower_candidates_expanded"], 1)

    def test_policy_presets_are_explicit_and_legacy_defaults_remain(self):
        self.assertEqual(resolve_policy(None).name, "legacy")
        self.assertTrue(resolve_policy("stable_v4").stable_lower)
        self.assertTrue(resolve_policy("joint_v4").joint_lower_search)
        self.assertFalse(resolve_policy("improved_v3").stable_lower)
        self.assertEqual(resolve_policy("joint_v4").lower_beam_width, 3)
        self.assertEqual(resolve_policy("joint_v4").joint_primary_cap, 24)
        self.assertEqual(resolve_policy("joint_v4").joint_alternate_cap, 6 or 6)


if __name__ == "__main__":
    unittest.main()
