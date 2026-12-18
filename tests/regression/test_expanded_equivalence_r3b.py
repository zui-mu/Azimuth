import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
spec = importlib.util.spec_from_file_location("compare_expanded_r3b", ROOT / "scripts/compare_expanded_r3b.py")
cmp_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmp_mod)


def write_outputs(root: Path, pose_val=1.0, mesh_val=2.0, method="image_geometry_fit", collision=True, seat=True):
    root.mkdir(parents=True, exist_ok=True)
    np.savez(
        root / "pose.npz",
        global_orient=np.zeros((1, 3), dtype=np.float32),
        body_pose=np.full((1, 63), pose_val, dtype=np.float32),
        jaw_pose=np.zeros((1, 3), dtype=np.float32),
        leye_pose=np.zeros((1, 3), dtype=np.float32),
        reye_pose=np.zeros((1, 3), dtype=np.float32),
        left_hand_pose=np.zeros((1, 45), dtype=np.float32),
        right_hand_pose=np.zeros((1, 45), dtype=np.float32),
        transl=np.zeros((1, 3), dtype=np.float32),
        betas=np.zeros((1, 10), dtype=np.float32),
        expression=np.zeros((1, 10), dtype=np.float32),
        model_to_chair=np.eye(3, dtype=np.float32),
        use_pca=np.array(False),
        flat_hand_mean=np.array(True),
    )
    np.savez_compressed(
        root / "mesh.npz",
        vertices=np.full((2, 3), mesh_val, dtype=np.float32),
        faces=np.array([[0, 1, 1]], dtype=np.int64),
        joints_m=np.zeros((55, 3), dtype=np.float32),
    )
    checks = {
        "method": method, "collision_free": collision, "seat_supported": seat,
        "initial": {"ground_penetration_mm": 0.99},
        "final": {"ground_penetration_mm": 0.0},
        "joint_drift_mm": 0.5, "image_error_px_before": 4.9, "image_error_px_after": 4.9,
        "image_observations": 28,
    }
    (root / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")


class StrictR3BComparatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3b_cmp_"))
        self.a = self.tmp / "a"
        self.b = self.tmp / "b"
        write_outputs(self.a)
        write_outputs(self.b)
        self.stdout = "{'model': 'expanded', 'collision_free': True, 'seat_supported': True}\n"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_final_outputs_exact_pass_and_container_metadata_recorded(self):
        res = cmp_mod.compare_final_outputs(self.a, self.b, self.stdout, self.stdout, 0, 0)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["max_abs_diff"], 0.0)
        self.assertTrue(res["checks_exact"])
        self.assertTrue(res["stdout_effective_exact"])
        self.assertTrue(res["exit_exact"])
        self.assertIn("container_file_sha_equal", res["pose"])
        self.assertIn("container_metadata_equal", res["mesh"])
        # uncompressed re-save changes container, arrays stay exact
        with np.load(self.b / "pose.npz", allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        np.savez_compressed(self.b / "pose.npz", **arrays)
        res2 = cmp_mod.compare_final_outputs(self.a, self.b, self.stdout, self.stdout, 0, 0)
        self.assertEqual(res2["status"], "PASS")
        self.assertTrue(res2["pose"]["container_file_sha_equal"] is False)
        self.assertEqual(res2["max_abs_diff"], 0.0)

    def test_array_shape_value_and_checks_field_failures(self):
        write_outputs(self.b, pose_val=1.25)
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.compare_final_outputs(self.a, self.b, self.stdout, self.stdout, 0, 0)
        write_outputs(self.b)
        p = self.b / "pose.npz"
        with np.load(p, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["transl"] = arrays["transl"].astype(np.float64)
        np.savez(p, **arrays)
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.compare_npz_file(self.a / "pose.npz", p, cmp_mod.REQUIRED_POSE_FIELDS, "pose")
        write_outputs(self.b)
        checks = json.loads((self.b / "checks.json").read_text(encoding="utf-8"))
        del checks["seat_supported"]
        (self.b / "checks.json").write_text(json.dumps(checks), encoding="utf-8")
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.compare_final_outputs(self.a, self.b, self.stdout, self.stdout, 0, 0)

    def test_stdout_and_exit_code_mismatch_raise(self):
        write_outputs(self.b)
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.compare_final_outputs(self.a, self.b, "no result line\n", self.stdout, 0, 0)
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.compare_final_outputs(self.a, self.b, self.stdout, self.stdout, 0, 2)
        other = "{'model': 'expanded', 'collision_free': True, 'seat_supported': False}\n"
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.compare_final_outputs(self.a, self.b, self.stdout, other, 0, 0)

    def test_missing_required_intermediate_rejected_even_if_final_equal(self):
        final = cmp_mod.compare_final_outputs(self.a, self.b, self.stdout, self.stdout, 0, 0)
        self.assertEqual(final["status"], "PASS")
        rows = []
        old_trace = {"meta": {}, "arrays": {}, "captures": {}}
        new_trace = {"meta": {"src/azimuth/perception/images.py::frames.0.ret": {"kind": "array", "array_key": "missing", "shape": [1], "dtype": "float32"}}, "arrays": {}, "captures": {}}
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.compare_meta_path(rows, "case", "input_frames", "images", old_trace, new_trace,
                                      "direct_arm_study.py::frames.0.ret", "src/azimuth/perception/images.py::frames.0.ret")
        # missing array payload with present metadata also fails
        snap = {"kind": "array", "array_key": "absent", "shape": [1], "dtype": "float32"}
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod.snap_array(snap, {}, "fixture")
        # empty required field cannot pass
        with self.assertRaises(cmp_mod.StrictComparisonError):
            cmp_mod._row_compare(rows, "case", "fixture", "field", snap, snap, old_trace, new_trace, "old", "new")

    def test_synthetic_decision_branches_new_runner(self):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONUTF8"] = "1"
        proc = subprocess.run([PY, "-B", "-X", "utf8", str(ROOT / "tests/regression/r3b_new_decision_fixture.py"), str(ROOT)],
                              cwd=str(ROOT), env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertEqual(out["unchanged"]["method"], "unchanged")
        self.assertEqual(out["unchanged"]["optimize_calls"], 0)
        self.assertEqual(out["vertical_clearance"]["method"], "vertical_clearance")
        self.assertEqual(out["image_geometry_fit"]["method"], "image_geometry_fit")
        self.assertEqual(out["unresolved"]["method"], "unresolved")
        self.assertEqual(out["unresolved"]["optimize_calls"], 1)
        self.assertEqual(out["tie_keeps_vertical"]["method"], "vertical_clearance")
        self.assertEqual(out["vertical_clearance"]["order"], ["initial", "optimize", "vertical", "image"])
        self.assertTrue(out["seat_false_collision_true"]["collision_free"])
        self.assertFalse(out["seat_false_collision_true"]["seat_supported"])
        self.assertTrue(out["boundary_joint5"])
        self.assertFalse(out["boundary_joint_over5"])
        self.assertFalse(out["boundary_image_over1p5"])

    def test_cli_output_location_rejections_before_assets(self):
        env = os.environ.copy()
        for key in ("PYTHONPATH", "AZIMUTH_ASSET_ROOT"):
            env.pop(key, None)
        env["PYTHONPATH"] = str(ROOT / "src")
        env["PYTHONUTF8"] = "1"
        proj = self.tmp / "project"
        proj.mkdir()
        existing = proj / "existing"
        existing.mkdir()
        case = self.tmp / "case"
        case.mkdir()
        proc = subprocess.run([PY, "-B", "-X", "utf8", "-m", "azimuth.cli.expanded", "--case", str(case),
                               "--destination", str(existing), "--project-root", str(proj)], cwd=str(proj), env=env,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("Choose a new output directory inside Azimuth", proc.stderr)
        proc2 = subprocess.run([PY, "-B", "-X", "utf8", "-m", "azimuth.cli.expanded", "--case", str(case),
                                "--destination", str(self.tmp / "outside"), "--project-root", str(proj)], cwd=str(proj), env=env,
                               capture_output=True, text=True)
        self.assertEqual(proc2.returncode, 2)
        self.assertIn("Choose a new output directory inside Azimuth", proc2.stderr)
        proc3 = subprocess.run([PY, "-B", "-X", "utf8", "-m", "azimuth.cli.expanded", "--case", str(case),
                                "--destination", str(proj / "new_out"), "--project-root", str(proj)], cwd=str(proj), env=env,
                               capture_output=True, text=True)
        self.assertEqual(proc3.returncode, 2)
        self.assertIn("Pass --asset-root or set AZIMUTH_ASSET_ROOT", proc3.stderr)


if __name__ == "__main__":
    unittest.main()
