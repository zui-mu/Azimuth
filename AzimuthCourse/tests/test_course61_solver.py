"""Course-6.1 diagnostics, evaluation integrity, and improved_v3 budget tests."""
from __future__ import annotations

import json
import math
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
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

from azimuth.core.assets import configure_asset_root, asset_path
from azimuth.diagnostics.course61 import (
    EvaluationStore, arm_joint_max_per_side, mapping_state_sha256, unpack_body_output,
    validate_binding, sha256_file,
)
from azimuth.prediction.unified._core.contact_data import read
from azimuth.prediction.unified.runtime import UnifiedV1
from azimuth.solver.policy import IMPROVED_V2, IMPROVED_V3, resolve_policy
from azimuth.solver.refiner import upper_refiner as ur
from azimuth.solver.refiner.geometry_refiner import GeometryRefiner


def _asset():
    return json.loads((COURSE_ROOT / "examples/furniture/armchair_high/furniture.json").read_text(encoding="utf-8"))


class BodyContractAndMetricsTests(unittest.TestCase):
    def test_body_vertices_and_joints_are_unpacked_in_order(self):
        joints = torch.arange(55 * 3, dtype=torch.float32).reshape(55, 3)
        vertices = torch.zeros(10475, 3)
        model = types.SimpleNamespace(body=lambda pose, translation: (vertices, joints))
        v, j = unpack_body_output(model, torch.zeros(55, 3), torch.zeros(3))
        self.assertEqual(tuple(v.shape), (10475, 3))
        self.assertEqual(tuple(j.shape), (55, 3))
        self.assertTrue(torch.equal(j[[20, 21]], joints[[20, 21]]))
        self.assertTrue(torch.equal(j[[18, 19]], joints[[18, 19]]))

        bad = types.SimpleNamespace(body=lambda pose, translation: (joints, vertices))
        with self.assertRaises(ValueError):
            unpack_body_output(bad, torch.zeros(55, 3), torch.zeros(3))

    def test_arm_joint_max_per_side_uses_actual_left_right_indices(self):
        input_pose = torch.zeros(55, 3)
        output_pose = torch.zeros(55, 3)
        output_pose[18, 0] = math.pi / 2       # left elbow 90 deg
        output_pose[19, 0] = math.pi / 6       # right elbow 30 deg
        output_pose[20, 1] = math.pi / 4       # left wrist 45 deg (max stays 90)
        output_pose[21, 2] = math.pi / 3       # right wrist 60 deg (max should be 60)
        per_side = arm_joint_max_per_side(output_pose, input_pose)
        self.assertAlmostEqual(per_side[0], 90.0, places=2)
        self.assertAlmostEqual(per_side[1], 60.0, places=2)

    def test_free_free_route_skips_decoder_in_real_forward_path(self):
        configure_asset_root(None)
        model = UnifiedV1()
        asset = _asset()
        images = torch.zeros((3, 3, 120, 160), dtype=torch.uint8)
        cameras = torch.zeros((3, 16), dtype=torch.float32)
        evidence = {
            "foot_xyz_m": torch.zeros((4, 3)), "foot_valid": torch.zeros((4,), dtype=torch.bool),
            "hand_xyz_m": torch.zeros((2, 4, 3)), "hand_valid": torch.zeros((2, 4), dtype=torch.bool),
            "palm_normal": torch.zeros((2, 3)), "palm_normal_valid": torch.zeros((2,), dtype=torch.bool),
            "pelvis_z_m": torch.tensor(0.0), "pelvis_valid": torch.tensor(False),
            "foot_confidence": torch.zeros((4,)), "hand_confidence": torch.zeros((2, 4)),
            "palm_normal_confidence": torch.zeros((2,)), "pelvis_confidence": torch.tensor(0.0),
        }
        before_count = model.decoder_invocation_count
        result = model.predict_tensors(images, cameras, asset, evidence)
        self.assertEqual(result["trace"]["route"], [2, 2])
        self.assertEqual(model.decoder_invocation_count, before_count)
        self.assertEqual(tuple(result["vertices"].shape), (10475, 3))
        self.assertEqual(tuple(result["joints"].shape), (55, 3))


class EvaluationIntegrityTests(unittest.TestCase):
    def _row(self, index, binding):
        return {"index": index, **binding, "score": {"strict": True}}

    def test_full_result_immutable_under_local_rerun_and_rejects_bad_sets(self):
        results = COURSE_ROOT / "results"
        results.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results) as tmp:
            store = EvaluationStore(tmp)
            binding = {
                "case_uid": "case::views", "split": "new_development", "index": 0,
                "candidate_sha256": "a" * 64, "model_mapping_sha256": "b" * 64,
                "solver_policy": "improved_v3", "solver_config_sha256": "c" * 64,
                "input_identity": {"fingerprint": "f"}, "scorer_sha256": "d" * 64,
                "source_identity": {"x": "y"},
            }
            meta = {"expected_binding": {k: v for k, v in binding.items() if k not in ("index", "case_uid")},
                    "note": "test"}
            rows = [self._row(0, {**binding}), self._row(1, {**binding, "case_uid": "case::views1", "index": 1})]
            expected_binding = meta["expected_binding"]
            # For row 1 binding case_uid/index differs but validate_binding only checks listed fields.
            out = store.write_full("new_development", "test", rows, expected_indices=[0, 1], metadata=meta)
            full_manifest = Path(out["path"])
            before_manifest = sha256_file(full_manifest)
            before_case = sha256_file(full_manifest.parent / "000.json")
            local = store.write_local("new_development", "test", rows[0], meta)
            self.assertTrue(Path(local["path"]).is_file())
            self.assertEqual(sha256_file(full_manifest), before_manifest)
            self.assertEqual(sha256_file(full_manifest.parent / "000.json"), before_case)
            verified = store.verify_full("new_development", "test", [0, 1], expected_binding)
            self.assertTrue(verified["passed"])
            with self.assertRaises(FileExistsError):
                store.write_full("new_development", "test", rows, expected_indices=[0, 1], metadata=meta)
            for bad_rows, indices in (([rows[0]], [0, 1]), ([rows[0], rows[0]], [0, 1]),
                                      ([rows[0], rows[1], self._row(2, {**binding, "index": 2})], [0, 1])):
                with self.assertRaises(ValueError):
                    store.write_full("new_development", "bad", bad_rows, expected_indices=indices, metadata=meta)
            bad_row = {**rows[0], "candidate_sha256": "e" * 64}
            with self.assertRaises(ValueError):
                store.write_full("new_development", "bad_binding", [bad_row],
                                 expected_indices=[0], metadata=meta)


class ImprovedV3Tests(unittest.TestCase):
    def _fake_model(self):
        body = types.SimpleNamespace(model_to_chair=torch.eye(3))
        def fake_body(pose, translation):
            joints = torch.zeros(55, 3)
            joints[:, 0] = pose[:, 0]
            return torch.zeros(10475, 3), joints
        body.body = fake_body
        return types.SimpleNamespace(body=body)

    def _fake_upper(self):
        hand = {
            "state": "thigh", "contact": False, "contact_legacy": False, "all_clear": False,
            "self_triangle_pairs": {}, "thigh_patches": 1, "thigh_gap_mm": [2.0, 3.0, None],
            "hand_thigh_penetration_mm": 0.0, "furniture_triangle_counts": {},
            "contact_residual_mm": 10.0, "rail": {},
        }
        free_hand = {**hand, "state": "free", "contact": False, "all_clear": True,
                     "thigh_gap_mm": [None, None, None], "contact_residual_mm": 0.0}
        physics = {
            "intersecting_triangles_by_component": {}, "components_enclosed_by_human_mesh": [],
            "ground_penetration_mm": 0.0, "maximum_sampled_penetration_mm": 0.0,
            "sampled_penetration_mm_by_component": {},
            "seat_gap_mm": {"left": 1.0, "right": 1.0},
            "feet_gap_mm": {"left": {"heel": 1.0, "forefoot": 1.0},
                            "right": {"heel": 1.0, "forefoot": 1.0}},
        }
        return {"hands": {"left": hand, "right": free_hand}, "physics": physics,
                "deficit": (1, 0, 0, 0.0), "all_contacts_clear": False}

    def _trials(self, count, pose, prefix="ordinary"):
        trials = []
        for index in range(count):
            trial = pose.clone()
            trial[16, 0] += 0.0001 * (index + 1)
            detail = {"target_mm": [float(index), 0.0, 0.0], "swivel_deg": 0.0,
                      "world_wrist_rotation_vector_deg": [0.0, 0.0, 0.0],
                      "coarse_cad_penetration_mm": 0.0, "coarse_torso_penetration_mm": 0.0,
                      "coarse_thigh_penetration_mm": 0.0, "coarse_second_palm_deficit_mm": 0.0,
                      "local_refinement": prefix == "local"}
            trials.append((0.0, trial, detail))
        return trials

    def _patch_env(self, model, before, solve_side_effect):
        def profile(q, t, asset, route, **kwargs):
            return before, torch.zeros(1, 10475, 3), torch.zeros(1, 55, 3)
        model.body = model.body.body
        model._post_refine_geometry = types.SimpleNamespace(body=model.body, profile=profile)
        return [
            mock.patch.object(ur, "_fixed_wrist_swivel", return_value=None),
            mock.patch.object(ur, "_solve_ranked", side_effect=solve_side_effect),
        ]

    def test_v3_allocates_local_budget_in_stages(self):
        model = self._fake_model()
        pose, translation = torch.zeros(55, 3), torch.zeros(3)
        before = self._fake_upper()
        ordinary = self._trials(80, pose, "ordinary")
        local_counter = {"n": 0}
        def local_trials(*args, **kwargs):
            local_counter["n"] += 1
            base = self._trials(40, pose, "local")
            a = local_counter["n"]
            rows = []
            for j, (_, trial, detail) in enumerate(base):
                t = trial.clone(); t[18, 0] += 0.0001 * (a * 20 + j)
                rows.append((0.0, t, dict(detail)))
            return rows
        def probe(model, geometry, base, trial, trans, asset, route, i, **kwargs):
            bad = {**before["hands"]["left"], "contact": False, "all_clear": False}
            return {"hand": bad, "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                    "after": None, "refined_v": None, "refined_j": None,
                    "rejection_key": "contact", "veto": None, "metric": (True, 0, 0, 10.0)}
        def solve_ranked(*args, **kwargs):
            return ordinary, {"geometry_candidates": 80, "ik_trials": 80, "bounded_trials": 80,
                              "unique_candidate_count": 80, "proxy_ranked_count": 80,
                              "nomination_ms": 0.0, "proxy_ik_ms": 0.0}
        patches = self._patch_env(model, before, solve_ranked)
        patches += [mock.patch.object(ur, "_exact_probe", side_effect=probe),
                    mock.patch.object(ur, "_local_refinement_trials", side_effect=local_trials),
                    mock.patch.object(ur, "_stage_caps", return_value=48)]
        for patch in patches: patch.start()
        try:
            budget = ur.ExactBudget(48)
            _, trace = ur.refine_upper(model, pose, translation, _asset(), None, [1, 2],
                                       policy=IMPROVED_V3, budgets={"left": budget})
            move = trace["moves"][0]
            self.assertEqual(move["ordinary_exact_checked"], 34)
            self.assertEqual(move["local_exact_checked"], 14)
            self.assertEqual(move["exact_tried"], 48)
            self.assertEqual(budget.unique_exact_candidates, 48)
            self.assertEqual([s["effective_stage_cap"] for s in move["stage_budget_log"]], [5, 12, 24, 48])
            self.assertGreater(move["local_refinement_candidates"], 0)
            self.assertTrue(any(block["seeds"] for block in move["local_seed_sources"]))
            self.assertTrue(all(s["local_attempted"] > 0 for s in move["stage_budget_log"][1:]))
        finally:
            for patch in reversed(patches): patch.stop()

    def test_v3_refunds_local_budget_when_no_local_possible(self):
        model = self._fake_model()
        pose, translation = torch.zeros(55, 3), torch.zeros(3)
        before = self._fake_upper()
        ordinary = self._trials(80, pose, "ordinary")
        def probe(model, geometry, base, trial, trans, asset, route, i, **kwargs):
            bad = {**before["hands"]["left"], "contact": False}
            return {"hand": bad, "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                    "after": None, "refined_v": None, "refined_j": None,
                    "rejection_key": "contact", "veto": None, "metric": (True, 0, 0, 10.0)}
        def solve_ranked(*args, **kwargs):
            return ordinary, {"geometry_candidates": 80, "ik_trials": 80, "bounded_trials": 80,
                              "unique_candidate_count": 80, "proxy_ranked_count": 80,
                              "nomination_ms": 0.0, "proxy_ik_ms": 0.0}
        patches = self._patch_env(model, before, solve_ranked)
        patches += [mock.patch.object(ur, "_exact_probe", side_effect=probe),
                    mock.patch.object(ur, "_local_refinement_trials", side_effect=AssertionError("should not call")),
                    mock.patch.object(ur, "_stage_caps", return_value=48)]
        for patch in patches: patch.start()
        try:
            budget = ur.ExactBudget(48)
            # Rail route has no local thigh refinement; unused local budget returns to ordinary.
            _, trace = ur.refine_upper(model, pose, translation, _asset(), None, [0, 2],
                                       policy=IMPROVED_V3, budgets={"left": budget})
            move = trace["moves"][0]
            self.assertEqual(move["ordinary_exact_checked"], 48)
            self.assertEqual(move["local_exact_checked"], 0)
            self.assertTrue(any(s["refunded_to_ordinary_attempted"] > 0 for s in move["stage_budget_log"]))
        finally:
            for patch in reversed(patches): patch.stop()

    def test_v3_shared_budget_across_branches_and_local_rescue(self):
        model = self._fake_model()
        pose, translation = torch.zeros(55, 3), torch.zeros(3)
        before = self._fake_upper()
        ordinary = self._trials(60, pose, "ordinary")
        local_ok = self._trials(1, pose, "local")[0]
        accepted_local = local_ok[1].clone(); accepted_local[20, 0] += 0.01
        local_ok = (0.0, accepted_local, dict(local_ok[2]))
        calls = {"n": 0}
        def probe(model, geometry, base, trial, trans, asset, route, i, **kwargs):
            if torch.equal(trial, accepted_local):
                return {"hand": {**before["hands"]["left"], "contact": True, "contact_legacy": True,
                                 "all_clear": True, "self_triangle_pairs": {}, "furniture_triangle_counts": {}},
                        "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                        "after": before, "refined_v": torch.zeros(1, 10475, 3),
                        "refined_j": torch.zeros(1, 55, 3), "rejection_key": None,
                        "veto": None, "metric": (False, 0, 0, 1.0)}
            bad = {**before["hands"]["left"], "contact": False, "all_clear": False}
            return {"hand": bad, "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                    "after": None, "refined_v": None, "refined_j": None,
                    "rejection_key": "contact", "veto": None, "metric": (True, 0, 0, 10.0)}
        def solve_ranked(*args, **kwargs):
            return ordinary, {"geometry_candidates": 60, "ik_trials": 60, "bounded_trials": 60,
                              "unique_candidate_count": 60, "proxy_ranked_count": 60,
                              "nomination_ms": 0.0, "proxy_ik_ms": 0.0}
        def local_trials(*args, **kwargs):
            calls["n"] += 1
            return [local_ok]
        patches = self._patch_env(model, before, solve_ranked)
        patches += [mock.patch.object(ur, "_exact_probe", side_effect=probe),
                    mock.patch.object(ur, "_local_refinement_trials", side_effect=local_trials)]
        for patch in patches: patch.start()
        try:
            budget = ur.ExactBudget(12)
            _, trace = ur.refine_upper(model, pose, translation, _asset(), None, [1, 2],
                                       policy=IMPROVED_V3, budgets={"left": budget})
            move = trace["moves"][0]
            self.assertTrue(move["applied"])
            self.assertTrue(move["accepted_via_local"])
            self.assertEqual(move["local_exact_checked"], 1)
            self.assertGreaterEqual(calls["n"], 1)
            self.assertLessEqual(budget.unique_exact_candidates, 12)
            # Shared hand budget must prevent a second branch from exceeding the total cap.
            _, trace2 = ur.refine_upper(model, pose, translation, _asset(), None, [1, 2],
                                        policy=IMPROVED_V3, budgets={"left": budget}, branch="second")
            self.assertLessEqual(budget.unique_exact_candidates, 12)
            self.assertLessEqual(trace2["moves"][0]["exact_tried"], 1)
        finally:
            for patch in reversed(patches): patch.stop()

    def test_improved_v2_preserves_old_ordinary_fill_behavior(self):
        model = self._fake_model()
        pose, translation = torch.zeros(55, 3), torch.zeros(3)
        before = self._fake_upper()
        ordinary = self._trials(60, pose, "ordinary")
        local = self._trials(10, pose, "local")
        def probe(model, geometry, base, trial, trans, asset, route, i, **kwargs):
            bad = {**before["hands"]["left"], "contact": False, "all_clear": False}
            return {"hand": bad, "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                    "after": None, "refined_v": None, "refined_j": None,
                    "rejection_key": "contact", "veto": None, "metric": (True, 0, 0, 10.0)}
        def solve_ranked(*args, **kwargs):
            return ordinary, {"geometry_candidates": 60, "ik_trials": 60, "bounded_trials": 60,
                              "unique_candidate_count": 60, "proxy_ranked_count": 60,
                              "nomination_ms": 0.0, "proxy_ik_ms": 0.0}
        patches = self._patch_env(model, before, solve_ranked)
        patches += [mock.patch.object(ur, "_exact_probe", side_effect=probe),
                    mock.patch.object(ur, "_local_refinement_trials", return_value=local),
                    mock.patch.object(ur, "_stage_caps", return_value=48)]
        for patch in patches: patch.start()
        try:
            budget = ur.ExactBudget(48)
            _, trace = ur.refine_upper(model, pose, translation, _asset(), None, [1, 2],
                                       policy=IMPROVED_V2, budgets={"left": budget})
            move = trace["moves"][0]
            self.assertEqual(move["ordinary_exact_checked"], 48)
            self.assertEqual(move["local_exact_checked"], 0)
            self.assertEqual(move["stage_budget_log"], [])
        finally:
            for patch in reversed(patches): patch.stop()


if __name__ == "__main__":
    unittest.main()
