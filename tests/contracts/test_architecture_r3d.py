import ast
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class R3DArchitectureGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = load_path("r3d_guard", ROOT / "scripts/check_architecture.py")

    def test_guard_r3d_registry_and_replay_safety_pass_on_repo(self):
        failures, report = self.guard.check_r3d_outputs_registry(ROOT)
        self.assertEqual(failures, [])
        self.assertEqual(report["registry_total"], 403)
        self.assertEqual(report["migrated_experiments"], 3)
        self.assertEqual(report["migrated_symbols"], 5)
        self.assertEqual(report["migrated_test_methods"], 7)
        self.assertEqual(report["portable_cases"], 8)
        safe_failures, safe_report = self.guard.check_r3d_replay_safety(ROOT)
        self.assertEqual(safe_failures, [])
        self.assertIn("replay_safety.py", safe_report["safe_tools"])
        self.assertIn("expanded_portable_cases.py", safe_report["safe_tools"])

    def test_contract_classification_corrections_and_migrated_ownership(self):
        registry = json.loads((ROOT / "configs/architecture/outputs_python_registry.json").read_text(encoding="utf-8"))
        entries = {e["path"]: e for e in registry["entries"]}
        self.assertEqual(len(registry["entries"]), 403)
        self.assertEqual(len(entries), 403)
        render = entries["outputs/training/arm_local_image_study/render_test.py"]
        self.assertNotEqual(render["primary_category"], "unit_or_regression_test")
        self.assertFalse(render["has_unittest_testcase"])
        self.assertIn("import_time_side_effect", render["roles"])
        for p in ("outputs/training/foot_gradient_study/check_gradient.py", "outputs/training/support_margin_study/check_margin.py"):
            self.assertEqual(entries[p]["primary_category"], "unit_or_regression_test")
            self.assertEqual(entries[p]["migration_status"], "test_semantics_migrated_r3d")
            self.assertTrue(entries[p]["has_unittest_testcase"])
        vertical = entries["outputs/training/support_vertical_study/vertical_loss.py"]
        self.assertEqual(vertical["migration_status"], "symbols_migrated_r3d")
        self.assertIn("support_height_loss", vertical["new_symbols"])
        self.assertEqual(registry["summary"]["migrated_symbol_count"], 5)
        self.assertEqual(registry["summary"]["migrated_test_semantics_count"], 7)
        self.assertEqual(registry["summary"]["pending_runtime_verification_count"], 52)
        self.assertNotEqual(registry["summary"]["not_migrated_files"], 0)
        self.assertEqual(registry["summary"]["change_kind_counts"]["targeted_correction"], 4)
        target_test = ROOT / "tests/regression/test_legacy_repro_losses.py"
        self.assertTrue(target_test.is_file())
        tree = ast.parse(target_test.read_text(encoding="utf-8"))
        methods = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")}
        self.assertEqual(len(methods), 10)
        for required in ("test_fixed_heel_and_forefoot_get_vertical_correction_on_both_sides",
                         "test_horizontal_drift_and_motion_of_changing_foot_give_zero_loss",
                         "test_rejects_wrong_pad_shape_or_moving_side_count",
                         "test_split_head_preserves_initial_predictions",
                         "test_forward_stays_equal_and_backward_keeps_only_lifted_leg",
                         "test_gradient_corrects_low_and_high_with_zero_inside",
                         "test_raised_feet_excluded_without_suppressing_both_planted"):
            self.assertIn(required, methods)
        for mod in ("experiments/legacy_repro/support_vertical_study/vertical_loss.py",
                    "experiments/legacy_repro/foot_gradient_study/gradient_components.py",
                    "experiments/legacy_repro/support_margin_study/margin_components.py"):
            self.assertTrue((ROOT / mod).is_file())
            text = (ROOT / mod).read_text(encoding="utf-8")
            self.assertNotIn("outputs/", text)
            self.assertNotIn("sys.path", text)

    def test_guard_detects_stage_prefix_whitelist_regression_and_tampered_registry(self):
        tmp = Path(tempfile.mkdtemp(prefix="az_r3d_guard_tmp_"))
        try:
            scripts = tmp / "scripts"
            scripts.mkdir(parents=True)
            for name in ("replay_safety.py", "expanded_portable_cases.py", "run_expanded_r3c.py",
                         "compare_expanded_r3c.py", "prepare_expanded_compact_assets.py", "r3c_safety.py",
                         "classify_outputs_python_r3d.py", "verify_migrated_legacy_symbols.py"):
                shutil.copy2(ROOT / "scripts" / name, scripts / name)
            with open(scripts / "replay_safety.py", "a", encoding="utf-8") as f:
                f.write('\n# architecture-r3c- legacy allowlist regression\n')
            failures, _ = self.guard.check_r3d_replay_safety(tmp)
            self.assertTrue(any("stage audit prefix whitelist" in x for x in failures), failures)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        tmp_repo = Path(tempfile.mkdtemp(prefix="az_r3d_registry_repo_"))
        try:
            outputs = sorted(subprocess.run(["git", "-C", str(ROOT), "ls-files", "outputs/**/*.py"], check=True, capture_output=True, text=True).stdout.splitlines())
            for rel in outputs:
                dest = tmp_repo / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dest)
            for rel in ("configs/architecture/outputs_python_rules.json", "configs/architecture/outputs_python_registry.json",
                        "configs/architecture/expanded_portable_cases.json", "tests/regression/test_legacy_repro_losses.py"):
                dest = tmp_repo / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dest)
            shutil.copytree(ROOT / "experiments/legacy_repro", tmp_repo / "experiments/legacy_repro")
            for d in ("src/azimuth/camera", "src/azimuth/perception", "src/azimuth/pipeline", "src/azimuth/cli",
                      "src/azimuth/adapters", "experiments", "training", "tests", "legacy", "legacy/expanded",
                      "scripts", "docs", "outputs"):
                (tmp_repo / d).mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-q"], cwd=tmp_repo, check=True)
            subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=tmp_repo, check=True)
            subprocess.run(["git", "config", "user.email", "r3d@example.invalid"], cwd=tmp_repo, check=True)
            subprocess.run(["git", "config", "user.name", "R3D"], cwd=tmp_repo, check=True)
            subprocess.run(["git", "add", "-A"], cwd=tmp_repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "fixture"], cwd=tmp_repo, check=True)
            reg_path = tmp_repo / "configs/architecture/outputs_python_registry.json"
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            for entry in reg["entries"]:
                entry["git_blob"] = subprocess.run(["git", "-C", str(tmp_repo), "rev-parse", f"HEAD:{entry['path']}"],
                                                   check=True, capture_output=True, text=True).stdout.strip()
            reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            subprocess.run(["git", "add", "-A"], cwd=tmp_repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "fixture-blobs"], cwd=tmp_repo, check=True)
            before, report = self.guard.check_r3d_outputs_registry(tmp_repo)
            self.assertEqual(before, [], report)
            original = reg_path.read_text(encoding="utf-8")
            reg["entries"][1]["path"] = reg["entries"][0]["path"]
            reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            after, _ = self.guard.check_r3d_outputs_registry(tmp_repo)
            self.assertTrue(any("duplicate paths" in x for x in after), after)
            self.assertTrue(any("path set mismatch" in x for x in after), after)
            reg = json.loads(original)
            reg["entries"][0]["target_directory"] = "not/a/real/target/"
            reg_path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            after2, _ = self.guard.check_r3d_outputs_registry(tmp_repo)
            self.assertTrue(any("target directory missing" in x for x in after2), after2)
        finally:
            shutil.rmtree(tmp_repo, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
