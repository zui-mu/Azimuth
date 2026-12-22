"""Blender scene export contracts, mapping and negative controls."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))

from azimuth.core.assets import asset_entry, asset_path, configure_asset_root, digest
from azimuth.presentation.blender_export import BlenderExportError, find_blender, validate_inputs
from azimuth.presentation.scene_contract import (
    EXPECTED_SHAPES, FACE_COUNT, JOINT_COUNT, JOINT_NAMES, RESULT_ARRAYS, VERTEX_COUNT,
    axis_angle_to_matrix_numpy, edited_pose_for_bone, matrix_to_axis_angle_numpy,
    parse_obj, sha256_file, validate_furniture, validate_result_archive,
)


@contextmanager
def temp_dir():
    with tempfile.TemporaryDirectory(dir=COURSE_ROOT) as raw:
        yield Path(raw)


class BlenderContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_asset_root(None)

    def test_asset_identities_and_furniture_cues(self):
        for name in ("smplx_neutral", "blender.authoring_rig", "furniture.armchair_high_mesh"):
            path = asset_path(name)
            self.assertEqual(sha256_file(path), asset_entry(name)["sha256"])
        descriptor, vertices, faces, info = validate_furniture(
            COURSE_ROOT / "examples/furniture/armchair_high/furniture.json",
            asset_path("furniture.armchair_high_mesh"))
        self.assertEqual(info["vertex_count"], 144)
        self.assertEqual(info["quad_count"], 108)
        self.assertEqual(info["component_count"], 18)
        self.assertEqual(info["floor_z_m"], -0.45)
        self.assertEqual(info["seat_z_m"], 0.0)
        self.assertTrue(np.allclose(info["bounds_min_m"], [-0.288, -0.220, -0.450], atol=1e-4))
        self.assertTrue(np.allclose(info["bounds_max_m"], [0.288, 0.220, 0.414], atol=1e-4))
        self.assertEqual(descriptor["id"], "armchair_high")

    def test_rotation_formula_matches_torch_and_roundtrip(self):
        import torch
        from azimuth.prediction.unified._core.body import axis_angle_to_matrix as torch_aa
        rng = np.random.default_rng(37)
        angles = rng.normal(0, 0.8, size=(55, 3)).astype(np.float32)
        ours = axis_angle_to_matrix_numpy(angles.astype(np.float64))
        reference = torch_aa(torch.from_numpy(angles)).numpy()
        self.assertLess(float(np.abs(ours.astype(np.float32) - reference).max()), 1e-6)
        for matrix in (ours[0], ours[18], ours[25]):
            recovered = axis_angle_to_matrix_numpy(matrix_to_axis_angle_numpy(matrix))
            self.assertLess(float(np.abs(recovered - matrix).max()), 1e-6)

    def test_result_archive_validation_and_negative_controls(self):
        with temp_dir() as tmp:
            bad = tmp / "bad.npz"
            arrays = {name: np.zeros(shape, dtype=np.int32 if name == "faces" else np.float32)
                      for name, shape in EXPECTED_SHAPES.items()}
            np.savez_compressed(bad, **arrays)
            arrays["faces"] = np.full((FACE_COUNT, 3), -1, dtype=np.int64)
            np.savez_compressed(bad, **arrays)
            with self.assertRaises(ValueError):
                validate_result_archive(bad)
            good = tmp / "good.npz"
            arrays["faces"] = np.zeros((FACE_COUNT, 3), dtype=np.int64)
            np.savez_compressed(good, **arrays)
            loaded = validate_result_archive(good)
            self.assertEqual(set(loaded), set(RESULT_ARRAYS))
            arrays["v1_vertices"][0, 0] = np.nan
            np.savez_compressed(bad, **arrays)
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                validate_result_archive(bad)
            arrays["v1_vertices"][0, 0] = 0.0
            arrays["v1_joints"] = np.zeros((54, 3), dtype=np.float32)
            np.savez_compressed(bad, **arrays)
            with self.assertRaisesRegex(ValueError, "shape"):
                validate_result_archive(bad)

    def test_negative_controls_explicit_blender_and_input_identity(self):
        with self.assertRaisesRegex(BlenderExportError, "not found"):
            find_blender("missing-blender-does-not-exist.exe")
        with temp_dir() as tmp:
            run = tmp / "fake_run"
            run.mkdir()
            (run / "run.json").write_text(json.dumps({
                "status": "failed", "case": "fresh_rest", "input_identity": {"fingerprint": "x"}
            }), encoding="utf-8")
            with self.assertRaisesRegex(BlenderExportError, "successful inference"):
                validate_inputs(run)
            (run / "run.json").write_text(json.dumps({
                "status": "success", "case": "fresh_rest", "input_identity": {"fingerprint": "x"}
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing result archive"):
                validate_inputs(run)

    def test_furniture_wrong_mesh_rejected(self):
        with temp_dir() as tmp:
            bad = tmp / "furniture.obj"
            bad.write_text("# wrong\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_furniture(COURSE_ROOT / "examples/furniture/armchair_high/furniture.json", bad)


if __name__ == "__main__":
    unittest.main()
