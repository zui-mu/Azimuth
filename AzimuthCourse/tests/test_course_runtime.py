"""Course-1 input, asset, isolation, and non-overwrite contract tests."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))

from contextlib import contextmanager


@contextmanager
def temp_course_dir():
    """Create a test directory without requiring a pre-existing results/ folder."""
    with tempfile.TemporaryDirectory(dir=COURSE_ROOT) as raw:
        yield Path(raw)


from azimuth.contracts import validate_case_inputs, validate_output_path
from azimuth.core.assets import (AssetError, AssetStore, asset_hash, asset_path,
                                 configure_asset_root, course_root, digest,
                                 get_asset_root, verify_all_assets)
from azimuth.runtime_config import configure_torch_runtime, read_runtime_config
from azimuth.prediction.unified.manifest import verify_manifest
from azimuth.prediction.unified._core.contact_data import read_triplet
from azimuth.pipeline import run_case


FROZEN = {
    "unified.local": "c74fa3b275f9ea84bbef1a77293bdbb9cdd26e6e0f93da518fddc0b2b941b474",
    "unified.regress900": "b016cdfe0aec36228da304d2b0766f367de6409119038e967f01aa6d48f0837f",
    "unified.gate_240": "b00ebb5f4af91cb4b42c3b18127a3838fae1f1d77af7b009307dd8064a6158a8",
    "unified.decoder_30": "7c287b6d069f08bad3f2fbafcbd9276047c10e8c58e4ea10452db7f7722b7454",
}


class CourseRuntimeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_asset_root(None)

    def test_manifest_and_four_weight_identities(self):
        manifest = verify_manifest()
        self.assertTrue(manifest["files"])
        for name, expected in FROZEN.items():
            path = asset_path(name)
            self.assertEqual(digest(path), expected)
            self.assertEqual(asset_hash(name), expected)
        self.assertEqual(len(verify_all_assets()), 12)

    def test_missing_and_wrong_hash_are_rejected(self):
        with temp_course_dir() as tmp:
            payload = tmp / "fixture.txt"
            correct = b"course-asset\n"
            manifest_path = tmp / "manifest.json"
            manifest = {"assets": {"fixture": {
                "path": "fixture.txt", "bytes": len(correct),
                "sha256": hashlib.sha256(correct).hexdigest()}}}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            store = AssetStore(tmp, manifest_path)
            with self.assertRaisesRegex(AssetError, "missing"):
                store.verify()
            wrong = b"course-asset!"
            payload.write_bytes(wrong)
            manifest["assets"]["fixture"]["bytes"] = len(correct)
            manifest["assets"]["fixture"]["sha256"] = hashlib.sha256(correct).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(AssetError, "mismatch"):
                AssetStore(tmp, manifest_path).verify()
            manifest["assets"]["fixture"]["sha256"] = hashlib.sha256(wrong).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertIn("fixture", AssetStore(tmp, manifest_path).verify())
            manifest["assets"]["fixture"]["sha256"] = hashlib.sha256(b"other").hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(AssetError, "mismatch"):
                AssetStore(tmp, manifest_path).verify()
            payload.write_bytes(correct)
            manifest["assets"]["fixture"]["sha256"] = hashlib.sha256(correct).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertIn("fixture", AssetStore(tmp, manifest_path).verify())

    def test_invalid_inputs_are_rejected(self):
        with temp_course_dir() as tmp:
            case = tmp / "fresh_rest"
            shutil.copytree(COURSE_ROOT / "examples" / "cases" / "fresh_rest", case)
            furniture = COURSE_ROOT / "examples" / "furniture" / "armchair_high" / "furniture.json"
            views, cad = validate_case_inputs(case, furniture)
            self.assertEqual(views.name, "fresh_rest")
            (case / "images" / "01_main.png").unlink()
            with self.assertRaisesRegex(ValueError, "RGB image is missing"):
                validate_case_inputs(case, furniture)
            shutil.copyfile(COURSE_ROOT / "examples" / "cases" / "fresh_rest" /
                            "images" / "01_main.png", case / "images" / "01_main.png")
            cameras = json.loads((case / "cameras.json").read_text(encoding="utf-8-sig"))
            cameras[1]["id"] = cameras[0]["id"]
            (case / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                validate_case_inputs(case, furniture)
            shutil.copyfile(COURSE_ROOT / "examples" / "cases" / "fresh_rest" /
                            "cameras.json", case / "cameras.json")
            registration = json.loads((case / "registration.json").read_text(encoding="utf-8-sig"))
            registration["furniture"] = "wrong-furniture"
            (case / "registration.json").write_text(json.dumps(registration), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differ"):
                read_triplet(case, furniture)

    def test_asset_root_missing_rejected(self):
        with temp_course_dir() as raw:
            saved = get_asset_root()
            try:
                configure_asset_root(raw)
                with self.assertRaisesRegex(AssetError, "missing"):
                    asset_path("unified.local")
            finally:
                configure_asset_root(saved)

    def test_output_directory_is_not_overwritten(self):
        with temp_course_dir() as raw:
            output = raw / "existing"
            output.mkdir()
            with self.assertRaisesRegex(ValueError, "already exists"):
                run_case(COURSE_ROOT / "examples" / "cases" / "fresh_rest",
                         COURSE_ROOT / "examples" / "furniture" / "armchair_high" / "furniture.json",
                         output)

    def test_course_source_has_no_historical_imports(self):
        forbidden = {"unified_v1", "geometry_refiner", "research", "outputs", "training", "code"}
        for path in (COURSE_ROOT / "src").rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    roots = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    roots = {node.module.split(".")[0]} if node.module and node.level == 0 else set()
                else:
                    continue
                self.assertFalse(roots & forbidden, f"{path}: forbidden import {roots}")
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("sys.path.append", text)

    def test_isolated_subprocess_imports_only_course_package(self):
        code = """
import json, pathlib, sys
course = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(course / 'src'))
import azimuth.pipeline
import azimuth.prediction.unified.runtime
import azimuth.prediction.unified.frontend
import azimuth.solver.refiner.geometry_refiner
origin = pathlib.Path(azimuth.pipeline.__file__).resolve()
assert course.resolve() in origin.parents, origin
bad = []
for name, module in list(sys.modules.items()):
    path = getattr(module, '__file__', None)
    if not path:
        continue
    resolved = pathlib.Path(path).resolve()
    if name in ('azimuth', 'src.azimuth') or name.startswith('azimuth.'):
        if course.resolve() not in resolved.parents:
            bad.append((name, str(resolved)))
    if name.split('.')[0] in ('unified_v1', 'geometry_refiner', 'research'):
        bad.append((name, str(resolved)))
print(json.dumps({'bad': bad, 'pipeline': str(origin)}))
"""
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        completed = subprocess.run([sys.executable, "-B", "-c", code, str(COURSE_ROOT)],
                                   cwd=COURSE_ROOT, env=env, check=True,
                                   capture_output=True, text=True)
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(result["bad"], [])
        self.assertIn("AzimuthCourse", result["pipeline"])


if __name__ == "__main__":
    unittest.main()
