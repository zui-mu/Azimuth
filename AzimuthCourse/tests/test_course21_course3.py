"""Course-2.1 and Course-3 delivery fixes and demo presentation checks."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

from packaging.requirements import Requirement

from azimuth.core.asset_preparation import copy_standalone_assets, standalone_plan
from azimuth.core.assets import AssetError, AssetResolver, configure_asset_root, course_root, digest
from azimuth.contracts import project_root, validate_output_path
from azimuth.report import generate_report
from azimuth.runtime_config import configure_torch_runtime, read_runtime_config
from azimuth.visualization import LEFT_JOINTS, RIGHT_JOINTS, project_furniture_points
from training.config import load_training_config, validate_fields


@contextmanager
def temp_dir():
    with tempfile.TemporaryDirectory(dir=COURSE_ROOT) as raw:
        yield Path(raw)


class Course21Course3(unittest.TestCase):
    def test_requirements_parse_and_installed_versions(self):
        lines = (COURSE_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 4)
        self.assertFalse(any("\\n" in line for line in lines))
        for line in lines:
            requirement = Requirement(line)
            self.assertIn(requirement.name, ("torch", "numpy", "opencv-contrib-python", "Pillow"))
            version = importlib.metadata.version(requirement.name)
            self.assertTrue(requirement.specifier.contains(version, prereleases=True),
                            f"{requirement} vs installed {version}")

    def test_asset_layouts_share_ids_and_reject_missing_without_fallback(self):
        with temp_dir() as tmp:
            layout_files = {
                "dev/models/local.pt": b"local-bytes",
                "dev/human/SMPLX.npz": b"template-bytes",
                "dev/det/met/one.onnx": b"one",
                "dev/det/met/two.onnx": b"two",
                "dev/det/met/config.json": b"{}",
                "dev/det/met/constants.json": b"[]",
                "dev/det/met/palms.json": b"{}",
            }
            for rel, data in layout_files.items():
                path = tmp / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            entries = {}
            mapping = {
                "unified.local": ("local.pt", "assets/models/local.pt", "dev/models/local.pt"),
                "smplx_neutral": ("SMPLX.npz", "assets/human/SMPLX.npz", "dev/human/SMPLX.npz"),
                "unified.yolox_l": ("one.onnx", "assets/detectors/yolox_l.onnx", "dev/det/met/one.onnx"),
                "unified.dwpose": ("two.onnx", "assets/detectors/dw.onnx", "dev/det/met/two.onnx"),
                "unified.config": ("config.json", "assets/metadata/config.json", "dev/det/met/config.json"),
                "unified.local_constants": ("constants.json", "assets/metadata/local_constants.json", "dev/det/met/constants.json"),
                "unified.palm_regions": ("palms.json", "assets/metadata/palm_regions.json", "dev/det/met/palms.json"),
            }
            for logical, (name, course_rel, dev_rel) in mapping.items():
                data = (tmp / dev_rel).read_bytes()
                entries[logical] = {
                    "path": dev_rel.removeprefix("dev/"), "course_path": course_rel, "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            manifest = {"assets": entries}
            dev = AssetResolver(tmp / "dev", manifest, mode="development")
            self.assertEqual(dev.path("unified.local"), (tmp / "dev/models/local.pt").resolve())
            self.assertEqual(digest(dev.path("unified.local")), entries["unified.local"]["sha256"])
            standalone_root = tmp / "standalone"
            copied = copy_standalone_assets(tmp / "dev", standalone_root, manifest=manifest, execute=True)
            self.assertTrue(copied["executed"])
            standalone = AssetResolver(standalone_root, manifest, mode="standalone")
            files = standalone.unified_files()
            self.assertEqual(files.local, (standalone_root / "assets/models/local.pt").resolve())
            self.assertEqual(files.yolox, (standalone_root / "assets/detectors/yolox_l.onnx").resolve())
            self.assertEqual(files.dwpose, (standalone_root / "assets/detectors/dw.onnx").resolve())
            (standalone_root / "assets/models/local.pt").unlink()
            with self.assertRaisesRegex(AssetError, "missing"):
                standalone.path("unified.local")
            # Standalone must not silently fall back to development layout.
            with self.assertRaises(AssetError):
                standalone.path("unified.local")
            self.assertTrue(standalone_plan(manifest=manifest)["assets"])

    def test_standalone_verify_missing_is_reported_by_cli(self):
        import subprocess
        p = subprocess.run([sys.executable, "-B", "main.py", "--verify-only", "--asset-mode", "standalone"],
                           cwd=COURSE_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Course asset missing", p.stderr)
        self.assertIn("expected standalone file", p.stderr)
        self.assertIn("assets", p.stderr)

    def test_output_path_boundaries_and_no_results_prerequisite(self):
        root = project_root(course_root())
        with temp_dir() as tmp:
            good = tmp / "new-output"
            self.assertEqual(validate_output_path(good), good.resolve())
            good.mkdir()
            with self.assertRaisesRegex(ValueError, "already exists"):
                validate_output_path(good)
            sealed = root / "outputs/local_audit/course-1-extraction-20261222T034517Z/new-output"
            with self.assertRaisesRegex(ValueError, "sealed"):
                validate_output_path(sealed)
            outside = root.parent / "azimuth-outside-output"  # TEMP may be inside the project
            with self.assertRaisesRegex(ValueError, "project root"):
                validate_output_path(outside)

    def test_runtime_config_is_applied_and_unknown_fields_rejected(self):
        with temp_dir() as tmp:
            config = tmp / "runtime.json"
            config.write_text(json.dumps({"torch_threads": 4, "torch_interop_threads": 1}), encoding="utf-8")
            parsed = read_runtime_config(config)
            self.assertTrue(parsed["applied"])
            self.assertEqual(parsed["settings"], {"torch_threads": 4, "torch_interop_threads": 1})
            configure_torch_runtime(torch_threads=4, torch_interop_threads=1)
            configure_torch_runtime(torch_threads=4, torch_interop_threads=1)
            config.write_text(json.dumps({"batch_size": 999}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported runtime config"):
                read_runtime_config(config)
            config.write_text(json.dumps({"torch_threads": "four"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "positive integer"):
                read_runtime_config(config)

    def test_training_yaml_is_consumed_and_unknown_fields_rejected(self):
        expected = {
            "contact_gate.yaml": "Contact Gate config features",
            "local_correction.yaml": "Local",
            "pose_regression.yaml": "Pose Regression",
            "target_decoder.yaml": "Target Decoder",
        }
        for name in expected:
            path = COURSE_ROOT / "configs/training" / name
            config, meta = load_training_config(path)
            self.assertIsInstance(config, dict)
            self.assertEqual(len(meta["sha256"]), 64)
        config, _ = load_training_config(COURSE_ROOT / "configs/training/contact_gate.yaml")
        result = validate_fields(config, consumed=("features", "order", "seed"),
                                 metadata=tuple(k for k in config if k not in ("features", "order", "seed")),
                                 required=("features", "order", "seed"))
        self.assertIn("features", result["consumed_fields"])
        bad = dict(config)
        bad["not_a_real_field"] = 1
        with self.assertRaisesRegex(ValueError, "Unsupported training config"):
            validate_fields(bad, consumed=("features",), metadata=tuple(config))

    def test_projection_uses_registered_camera_once_and_anatomical_sides(self):
        self.assertFalse(LEFT_JOINTS & RIGHT_JOINTS)
        self.assertIn(20, LEFT_JOINTS)
        self.assertIn(21, RIGHT_JOINTS)
        K = [[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]]
        R = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        t = [0., 0., 2.0]
        camera = {"id": "cam", "K": K, "R": R, "t": t, "width": 640, "height": 480}
        points = [[0., 0., 0.], [0.2, -0.1, 0.1]]
        projected = project_furniture_points(points, camera)
        self.assertAlmostEqual(projected[0][0], 320.0, places=6)
        self.assertAlmostEqual(projected[0][1], 240.0, places=6)
        self.assertAlmostEqual(projected[1][0], 320.0 + 500.0 * 0.2 / 2.1, places=6)
        self.assertAlmostEqual(projected[1][1], 240.0 - 500.0 * 0.1 / 2.1, places=6)

    def test_offline_report_contains_no_external_or_absolute_paths(self):
        with temp_dir() as tmp:
            case = tmp / "fresh_rest"
            (case / "visualization").mkdir(parents=True)
            (case / "run.json").write_text(json.dumps({"status": "success"}), encoding="utf-8")
            (case / "metrics.json").write_text(json.dumps({
                "current_measured": {"v1": {}, "refined": {}, "geometry_checks": {"scope": "test"}},
                "historical_equivalent": {"status": "NOT_EVALUATED"},
                "independent_score": {"status": "NOT_EVALUATED"},
                "evidence_insufficient": [],
            }), encoding="utf-8")
            (case / "prediction_summary.json").write_text(json.dumps({
                "refinement_applied": True, "model_usage": {}, "decision": {}}), encoding="utf-8")
            (case / "decision.json").write_text(json.dumps({
                "chosen": "lower+upper", "mode": "small", "frozen_hand_route": [1, 1],
                "applied_route": [1, 1], "proposals": []}), encoding="utf-8")
            report = generate_report(tmp, {"fresh_rest": case}, single_case=True)
            text = report.read_text(encoding="utf-8")
            self.assertIn("项目介绍", text)
            self.assertIn("自训练模型说明", text)
            self.assertIn("NOT_EVALUATED", text)
            self.assertNotRegex(text, r"[A-Za-z]:[\\/]")
            self.assertNotRegex(text, r"https?://")
            self.assertNotIn("C:\\Users", text)


if __name__ == "__main__":
    unittest.main()
