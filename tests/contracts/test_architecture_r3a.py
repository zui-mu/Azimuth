import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_architecture", ROOT / "scripts/check_architecture.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class StrictFormalModuleFixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3a_guard_"))
        self.config = guard.load_json(ROOT / "configs/architecture/modules.json")
        src = self.tmp / "src/azimuth"
        (src / "core").mkdir(parents=True)
        (src / "camera").mkdir(parents=True)
        (src / "core/__init__.py").write_text('"""core init"""\n', encoding="utf-8")
        (self.tmp / "src/azimuth/__init__.py").write_text('"""root init"""\n', encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_legal_relative_import_and_package_initializer_dependency(self):
        (self.tmp / "src/azimuth/camera/foo.py").write_text("from ..core import helper\nfrom . import util\n", encoding="utf-8")
        failures, report = guard.scan_formal_module_graph(self.tmp, self.config)
        self.assertEqual(failures, [])
        deps = report["package_init_dependencies"]["src/azimuth/camera/foo.py"]
        self.assertIn("src/azimuth/core/__init__.py", deps)
        self.assertIn("src/azimuth/__init__.py", deps)
        self.assertIn("src/azimuth/core/__init__.py", report["package_init_files"])

    def test_forbidden_relative_import_and_dynamic_literal_import_fail(self):
        (self.tmp / "src/azimuth/camera/foo.py").write_text("from ..human import x\nimport importlib\nimportlib.import_module('azimuth.human')\n", encoding="utf-8")
        failures, _ = guard.scan_formal_module_graph(self.tmp, self.config)
        self.assertTrue(any("forbidden module dependency camera->human" in f for f in failures), failures)
        self.assertTrue(any("forbidden dynamic module dependency camera->human" in f for f in failures), failures)

    def test_unguarded_non_literal_dynamic_import_fails(self):
        (self.tmp / "src/azimuth/camera/foo.py").write_text("def load(name):\n    return __import__(name)\n", encoding="utf-8")
        failures, _ = guard.scan_formal_module_graph(self.tmp, self.config)
        self.assertTrue(any("unguarded non-literal" in f for f in failures), failures)

    def test_forbidden_import_roots_and_scoring_detected_in_ast_and_dynamic(self):
        text = "import importlib\nimportlib.import_module('azimuth.training.pose_net')\n__import__('outputs.training.x')\n"
        kinds = {f["kind"] for f in guard.find_forbidden_references(text)}
        self.assertIn("forbidden_dynamic_import", kinds)

    def test_unknown_component_and_escape_relative_import_fail(self):
        (self.tmp / "src/azimuth/camera/foo.py").write_text("import azimuth.mystery\n", encoding="utf-8")
        failures, _ = guard.scan_formal_module_graph(self.tmp, self.config)
        self.assertTrue(any("unknown target module dependency mystery" in f for f in failures), failures)
        (self.tmp / "src/azimuth/camera/foo.py").write_text("from ... import x\n", encoding="utf-8")
        failures, _ = guard.scan_formal_module_graph(self.tmp, self.config)
        self.assertTrue(any("relative import escapes package root" in f for f in failures), failures)


class RuntimeManifestGuardFixtureTests(unittest.TestCase):
    def test_current_repository_runtime_manifests_pass_and_tamper_expected_rejected(self):
        failures, report = guard.check_runtime_manifests(ROOT)
        self.assertEqual(failures, [], failures)
        self.assertGreater(report["asset_count"], 0)
        self.assertGreater(report["source_count"], 0)
        self.assertTrue(report["package_init_in_source_manifest"]["code/azimuth/__init__.py"])
        self.assertTrue(report["package_init_in_source_manifest"]["code/azimuth/training/__init__.py"])
        fails_bad_asset, _ = guard.check_runtime_manifests(ROOT, expected_asset_sha="0" * 64, expected_source_sha=guard.EXPECTED_RUNTIME_SOURCE_MANIFEST_SHA256)
        self.assertTrue(any("runtime asset manifest sha256 changed" in f for f in fails_bad_asset))
        fails_bad_source, _ = guard.check_runtime_manifests(ROOT, expected_asset_sha=guard.EXPECTED_RUNTIME_ASSET_MANIFEST_SHA256, expected_source_sha="0" * 64)
        self.assertTrue(any("runtime source manifest sha256 changed" in f for f in fails_bad_source))


if __name__ == "__main__":
    unittest.main()
