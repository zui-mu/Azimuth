"""Course-7.1 release tests: explicit historical/training paths, solver edge guards."""
from __future__ import annotations

import os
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

from azimuth.core.assets import asset_path, configure_asset_root, course_root
from azimuth.diagnostics import course61
from azimuth.solver.policy import resolve_policy
from azimuth.solver.refiner import lower_refiner as lr
from azimuth.solver.refiner import upper_refiner as ur
from training.datasets import target_decoder_dataset as tdd


class IndependenceRegressionTests(unittest.TestCase):
    def test_course61_has_no_embedded_absolute_or_sealed_audit_paths(self):
        source = (COURSE_ROOT / "src/azimuth/diagnostics/course61.py").read_text(encoding="utf-8")
        self.assertNotIn("E:/Coding", source)
        self.assertNotIn("E:\\Coding", source)
        self.assertNotIn("outputs/local_audit", source)
        self.assertNotIn("azimuth-unified-contact-20261124T220408-0600", source)
        identity = course61.course61_source_identity()
        self.assertIn("src/azimuth/diagnostics/course61.py", identity)

    def test_course61_historical_paths_require_explicit_configuration(self):
        saved = {name: os.environ.pop(name, None) for name in (
            course61.ENV_SCORER, course61.ENV_INFERENCE_ROOT,
            course61.ENV_MANIFEST, course61.ENV_PROJECT_ROOT)}
        try:
            with self.assertRaises(FileNotFoundError):
                course61.load_scoring_class()
            with self.assertRaises(FileNotFoundError):
                course61.load_inference_case("new_development", 0)
            with self.assertRaises(FileNotFoundError):
                course61.load_manifest_map()
            case = {"case": "fixture", "meta": {"views": str(COURSE_ROOT / "examples/cases/fresh_rest")}}
            self.assertIn("examples/cases/fresh_rest", course61.case_uid(case))
        finally:
            for name, value in saved.items():
                if value is not None:
                    os.environ[name] = value

    def test_training_dataset_paths_use_discovery_or_explicit_override(self):
        source = (COURSE_ROOT / "training/datasets/target_decoder_dataset.py").read_text(encoding="utf-8")
        self.assertNotIn("20261124T220408-0600", source)
        self.assertNotIn("E:/Coding", source)
        paths = tdd.default_data_paths()
        self.assertTrue(paths["manifest"].is_file())
        self.assertTrue(paths["evidence_train"].is_file())
        self.assertTrue(paths["evidence_validation"].is_file())
        results = COURSE_ROOT / "results"
        results.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results) as tmp:
            root = Path(tmp)
            manifest = root / "data/manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text("{}", encoding="utf-8")
            explicit = tdd.default_data_paths(data_root=root, manifest_path=manifest,
                                               evidence_train_path=root / "train.pt",
                                               evidence_validation_path=root / "val.pt")
            self.assertEqual(explicit["root"], root.resolve())
            self.assertEqual(explicit["manifest"], manifest.resolve())
            self.assertEqual(explicit["evidence_train"], (root / "train.pt").resolve())
            with mock.patch.object(tdd, "project_root", side_effect=FileNotFoundError("no root")):
                with self.assertRaises(FileNotFoundError):
                    tdd.default_data_paths()

    def test_assets_manifest_furniture_path_is_course_local_not_historical_outputs(self):
        import json
        manifest = json.loads((COURSE_ROOT / "configs/assets_manifest.json").read_text(encoding="utf-8"))
        entry = manifest["assets"]["furniture.armchair_high_mesh"]
        self.assertFalse(entry["path"].startswith("outputs/"))
        self.assertEqual(entry.get("development_base"), "course")
        configure_asset_root(None)
        resolved = asset_path("furniture.armchair_high_mesh").resolve()
        self.assertTrue(resolved.is_relative_to(course_root().resolve()))


class SolverBoundaryTests(unittest.TestCase):
    def test_refine_upper_and_lower_reject_nonfinite_inputs(self):
        pose = torch.zeros(55, 3)
        pose[0, 0] = float("nan")
        asset = {"armrests": {"left": {}, "right": {}}, "collision_boxes": []}
        with self.assertRaises(ValueError):
            ur.refine_upper(None, pose, torch.zeros(3), asset, None, [2, 2],
                            policy=resolve_policy("obstacle_v5"))
        with self.assertRaises(ValueError):
            lr.refine_lower(None, {"pose": pose, "translation": torch.zeros(3)},
                            asset, None, policy=resolve_policy("stable_v4"))

    def test_obstacle_aware_upper_runs_when_ordinary_trials_are_empty(self):
        pose = torch.zeros(55, 3)
        translation = torch.zeros(3)
        before = {
            "hands": {
                "left": {
                    "state": "thigh", "contact": False, "contact_legacy": False,
                    "semantic_contact": False, "all_clear": False,
                    "self_triangle_pairs": {}, "furniture_triangle_counts": {"armrest_left": 1},
                    "thigh_patches": 1, "thigh_gap_mm": [2.0, 20.0, 20.0],
                    "hand_thigh_penetration_mm": 0.0, "contact_residual_mm": 10.0,
                    "rail": {},
                },
                "right": {
                    "state": "free", "contact": True, "contact_legacy": True,
                    "semantic_contact": False, "all_clear": True,
                    "self_triangle_pairs": {}, "furniture_triangle_counts": {},
                    "thigh_patches": 0, "thigh_gap_mm": [None, None, None],
                    "hand_thigh_penetration_mm": 0.0, "contact_residual_mm": 0.0,
                    "rail": {},
                },
            },
            "physics": {"intersecting_triangles_by_component": {}, "components_enclosed_by_human_mesh": [],
                        "ground_penetration_mm": 0.0, "maximum_sampled_penetration_mm": 0.0,
                        "sampled_penetration_mm_by_component": {}, "seat_gap_mm": {"left": 1.0, "right": 1.0}},
        }
        body = types.SimpleNamespace(faces=torch.zeros((1, 3), dtype=torch.long),
                                     model_to_chair=torch.eye(3), template=None)
        class Decoder:
            def frames(self, q, t):
                return torch.zeros(1, 55, 3), torch.zeros(1, 55, 3, 3)
        fake_geometry = types.SimpleNamespace(
            body=body,
            profile=lambda q, t, asset, route, **kwargs: (before, torch.zeros(1, 10475, 3), torch.zeros(1, 55, 3)))
        model = types.SimpleNamespace(body=body, decoder=Decoder(), _post_refine_geometry=fake_geometry)
        accepted_trial = pose.clone()
        accepted_trial[20, 0] = 0.01
        detail = {"target_mm": [0.0, 0.0, 0.0], "swivel_deg": 0.0,
                  "world_wrist_rotation_vector_deg": [0.0, 0.0, 0.0]}
        obstacle_calls = {}

        def fake_obstacle(model_, geometry_, q_, t_, anchor_q_, anchor_j_, route_, i_, large_,
                          seed_detail, best_hand, limit, **kwargs):
            obstacle_calls["seed"] = dict(seed_detail)
            return [(0.0, accepted_trial, {**detail, "obstacle_aware": True})], {
                "box": "armrest_left", "distance_mm": 1.0, "direction": [-1.0, 0.0, 0.0],
                "generated": 1}

        def fake_probe(model_, geometry_, base, trial, trans, asset, route, i, **kwargs):
            return {"hand": {**before["hands"]["left"], "semantic_contact": True, "all_clear": True,
                             "furniture_triangle_counts": {}},
                    "surface": torch.zeros(1, 10475, 3), "joints": torch.zeros(1, 55, 3),
                    "after": before, "refined_v": torch.zeros(1, 10475, 3),
                    "refined_j": torch.zeros(1, 55, 3), "rejection_key": None,
                    "veto": None, "metric": (False, 0, 0, 0.0), "contact_feasible": True}

        search = {"geometry_candidates": 0, "ik_trials": 0, "bounded_trials": 0,
                  "unique_candidate_count": 0, "proxy_ranked_count": 0,
                  "nomination_ms": 0.0, "proxy_ik_ms": 0.0}
        asset = {"armrests": {"left": {}, "right": {}}, "collision_boxes": []}
        with mock.patch.object(ur, "_solve_ranked", return_value=([], search)), \
                mock.patch.object(ur, "_obstacle_aware_trials", side_effect=fake_obstacle), \
                mock.patch.object(ur, "_exact_probe", side_effect=fake_probe), \
                mock.patch.object(ur, "_fixed_wrist_swivel", return_value=None), \
                mock.patch.object(ur, "_local_refinement_trials", return_value=[]), \
                mock.patch.object(ur, "_real_contact_evidence", return_value={}), \
                mock.patch.object(ur, "_stage_caps", return_value=48), \
                mock.patch.object(ur, "_physical_regression", return_value=None):
            out_pose, trace = ur.refine_upper(model, pose, translation, asset, None, [1, 2],
                                              policy=resolve_policy("obstacle_v5"))
        self.assertIn("seed", obstacle_calls)
        self.assertEqual(len(obstacle_calls["seed"]["target_mm"]), 3)
        move = trace["moves"][0]
        self.assertTrue(move["applied"])
        self.assertEqual(move["obstacle_aware_candidates_generated"], 1)
        self.assertEqual(move["obstacle_aware_checked"], 1)
        self.assertEqual(move["obstacle_aware_accepted"], 1)
        self.assertTrue(torch.equal(out_pose[20], accepted_trial[20]))


if __name__ == "__main__":
    unittest.main()
