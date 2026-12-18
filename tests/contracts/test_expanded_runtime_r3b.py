import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
ASSETS_MANIFEST_SHA = "d164d6014e46ce1dfcfdd11636fe431ef0f1861f676cb3433f64a97476814aec"


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def clean_env():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "AZIMUTH_ASSET_ROOT"):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    return env


class R3BRuntimeBoundaryContractTests(unittest.TestCase):
    def test_packaged_manifest_and_guard_boundary_pass(self):
        packaged = ROOT / "src/azimuth/runtime_assets.json"
        config = ROOT / "configs/architecture/expanded_runtime_assets.json"
        self.assertEqual(packaged.read_bytes(), config.read_bytes())
        import hashlib
        self.assertEqual(hashlib.sha256(packaged.read_bytes()).hexdigest(), ASSETS_MANIFEST_SHA)
        manifest = json.loads(packaged.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["assets"]), 13)
        guard = load_path("guard_r3b", ROOT / "scripts/check_architecture.py")
        failures, report = guard.check_r3b_runtime_boundary(ROOT)
        self.assertEqual(failures, [])
        self.assertTrue(report["import_origin_probe"]["azimuth_origin"].lower().endswith(os.path.join("src", "azimuth", "__init__.py").lower()))
        self.assertEqual(report["import_origin_probe"]["modules_outside_src_azimuth"], [])
        self.assertGreater(report["import_origin_probe"]["module_count"], 20)
        self.assertEqual(report["packaged_manifest_sha256"], ASSETS_MANIFEST_SHA)

    def test_guard_rejects_missing_packaged_manifest_and_legacy_wrapper(self):
        tmp = Path(tempfile.mkdtemp(prefix="az_r3b_guard_"))
        try:
            guard = load_path("guard_r3b_tmp", ROOT / "scripts/check_architecture.py")
            (tmp / "src/azimuth").mkdir(parents=True)
            failures, _ = guard.check_r3b_runtime_boundary(tmp)
            self.assertTrue(any("missing packaged runtime asset manifest" in f for f in failures))
            self.assertTrue(any("missing legacy/expanded/predict.py" in f for f in failures))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_real_import_origin_and_old_package_shadow_rejection(self):
        probe = (
            "import json, sys, importlib; from pathlib import Path; import azimuth; "
            "mods=[]\n"
            "for name in ['azimuth.core.math','azimuth.camera.io','azimuth.human.body','azimuth.furniture.chair',"
            "'azimuth.perception.images','azimuth.reconstruction.decoding','azimuth.refinement.refiner',"
            "'azimuth.verification.rules','azimuth.adapters.assets','azimuth.pipeline.expanded_inference','azimuth.cli.expanded']:\n"
            "    m=importlib.import_module(name); mods.append((name,str(Path(m.__file__).resolve())))\n"
            "print(json.dumps({'origin': str(Path(azimuth.__file__).resolve()), 'mods': mods}))\n"
        )
        env = clean_env()
        env["PYTHONPATH"] = str(ROOT / "src")
        with tempfile.TemporaryDirectory(prefix="az_r3b_cwd_") as cwd:
            proc = subprocess.run([PY, "-B", "-X", "utf8", "-c", probe], cwd=cwd, env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        expected = (ROOT / "src/azimuth").resolve()
        self.assertEqual(Path(data["origin"]).resolve(), expected / "__init__.py")
        for name, filename in data["mods"]:
            self.assertTrue(Path(filename).resolve().is_relative_to(expected), (name, filename))
        # old package taking precedence over new src causes direct new module execution to fail
        env_old = clean_env()
        env_old["PYTHONPATH"] = str(ROOT / "code")
        proc_old = subprocess.run([PY, "-B", "-X", "utf8", "-m", "azimuth.cli.expanded", "--help"], cwd=ROOT,
                                  env=env_old, capture_output=True, text=True)
        self.assertNotEqual(proc_old.returncode, 0)
        self.assertTrue("No module named" in proc_old.stderr or "azimuth.cli" in proc_old.stderr)
        # legacy wrapper bootstraps src even when old code path is on PYTHONPATH
        env_wrap = clean_env()
        env_wrap["PYTHONPATH"] = str(ROOT / "code")
        proc_wrap = subprocess.run([PY, "-B", "-X", "utf8", str(ROOT / "legacy/expanded/predict.py"), "--help"],
                                   cwd=ROOT, env=env_wrap, capture_output=True, text=True)
        self.assertEqual(proc_wrap.returncode, 0, proc_wrap.stderr)
        self.assertIn("--case", proc_wrap.stdout)
        self.assertIn("--destination", proc_wrap.stdout)

    def test_asset_resolver_rejects_missing_root_and_tampered_manifest(self):
        resolver = load_path("runtime_assets", ROOT / "src/azimuth/adapters/assets.py")
        tmp = Path(tempfile.mkdtemp(prefix="az_r3b_assets_"))
        try:
            with self.assertRaises(ValueError):
                resolver.RuntimeAssets(tmp / "does_not_exist")
            (tmp / "root").mkdir()
            packaged = ROOT / "src/azimuth/runtime_assets.json"
            bad = tmp / "runtime_assets_bad.json"
            bad.write_bytes(packaged.read_bytes() + b"\n")
            with self.assertRaises(ValueError) as cm:
                resolver.RuntimeAssets(tmp / "root", bad)
            self.assertIn("manifest identity changed", str(cm.exception))
            with self.assertRaises(ValueError):
                resolver.RuntimeAssets(tmp / "root", packaged)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class R3BNewRuntimeMathContracts(unittest.TestCase):
    def test_camera_validation_verification_and_codec_boundaries(self):
        script = r'''
import json, math, sys
import numpy as np
import torch
sys.path.insert(0, sys.argv[1])
from azimuth.camera.io import validate_camera, camera_vector
from azimuth.core.math import axis_angle_to_matrix, box_signed_distance
from azimuth.reconstruction.pose_codec import unpack_pose
from azimuth.verification.rules import clear, foot_heights, seat_gap, within_motion_budget, build_checks
out = {}
out["zero_rotation_identity"] = bool(torch.allclose(axis_angle_to_matrix(torch.zeros(3)), torch.eye(3)))
out["box_distance_inside"] = float(box_signed_distance(np.array([[0.0, 0.0, 0.0]]), {"min": [-1, -1, -1], "max": [1, 1, 1]})[0])
base = {"ground_penetration_mm": 0.0, "maximum_sampled_penetration_mm": 0.0,
        "intersecting_triangles_by_component": {"seat": 0}, "components_enclosed_by_human_mesh": [],
        "seat_gap_mm": {"left": 1.0, "right": 1.0}, "feet_gap_mm": {"left": {"heel": 10.0, "forefoot": 10.0}, "right": {"heel": 10.0, "forefoot": 10.0}}}
after = json.loads(json.dumps(base))
out["clear_true"] = bool(clear(base))
out["clear_false_penetration"] = bool(clear({**base, "ground_penetration_mm": 0.11}))
out["foot_heights"] = [float(x) for x in foot_heights(base).tolist()]
out["seat_gap"] = seat_gap(base)
out["budget_joint5"] = bool(within_motion_budget(base, after, 5.0, 1.5))
out["budget_joint_over5"] = bool(within_motion_budget(base, after, 5.0001, 1.5))
out["budget_image_over1p5"] = bool(within_motion_budget(base, after, 5.0, 1.5001))
out["budget_raised_change"] = bool(within_motion_budget(base, {**after, "feet_gap_mm": {"left": {"heel": 7.0, "forefoot": 7.0}, "right": {"heel": 10.0, "forefoot": 10.0}}}, 5.0, 1.0))
out["budget_foot_delta_over4"] = bool(within_motion_budget(base, {**after, "feet_gap_mm": {"left": {"heel": 14.001, "forefoot": 14.001}, "right": {"heel": 14.001, "forefoot": 14.001}}}, 5.0, 1.0))
p = torch.zeros(1, 69)
q, t = unpack_pose(p, torch.ones(55, 3)*7.0)
out["unpack_q_shape"] = list(q.shape)
out["unpack_fixed_value"] = float(q[0, 22, 0])
good_cam = {"id": "c1", "image": "images/c1.png", "width": 256, "height": 192,
            "K": [[100, 0, 128], [0, 100, 96], [0, 0, 1]], "R": np.eye(3).tolist(), "t": [0, 0, 0], "distortion": [0,0,0,0,0]}
out["camera_ok"] = len(camera_vector(validate_camera(dict(good_cam)))) == 16
bad = dict(good_cam); bad["R"] = [[2.0, 0, 0], [0, 1, 0], [0, 0, 1]]
try:
    validate_camera(bad); out["bad_camera_rejected"] = False
except ValueError as exc:
    out["bad_camera_rejected"] = "rotation" in str(exc)
checks = build_checks(after, base, "unchanged", 0.0, 2.0, 2.0, [type("O", (), {"weights": torch.tensor([1.0, 0.0])})()])
out["checks_keys"] = sorted(checks.keys())
print(json.dumps(out))
'''
        env = clean_env()
        env["PYTHONPATH"] = str(ROOT / "src")
        proc = subprocess.run([PY, "-B", "-X", "utf8", "-c", script, str(ROOT / "src")], cwd=str(ROOT), env=env,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(out["zero_rotation_identity"])
        self.assertEqual(out["box_distance_inside"], -1.0)
        self.assertTrue(out["clear_true"])
        self.assertFalse(out["clear_false_penetration"])
        self.assertEqual(out["foot_heights"], [10.0, 10.0])
        self.assertEqual(out["seat_gap"], 1.0)
        self.assertTrue(out["budget_joint5"])
        self.assertFalse(out["budget_joint_over5"])
        self.assertFalse(out["budget_image_over1p5"])
        self.assertFalse(out["budget_raised_change"])
        self.assertFalse(out["budget_foot_delta_over4"])
        self.assertEqual(out["unpack_q_shape"], [1, 55, 3])
        self.assertEqual(out["unpack_fixed_value"], 7.0)
        self.assertTrue(out["camera_ok"])
        self.assertTrue(out["bad_camera_rejected"])
        self.assertEqual(out["checks_keys"], sorted(["method", "collision_free", "initial", "final", "seat_supported", "joint_drift_mm", "image_error_px_before", "image_error_px_after", "image_observations"]))


if __name__ == "__main__":
    unittest.main()
