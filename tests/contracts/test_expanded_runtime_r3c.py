import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_src_isolated(name, path):
    saved_path = sys.path[:]
    saved_modules = {k: v for k, v in sys.modules.items() if k == "azimuth" or k.startswith("azimuth.")}
    for k in list(saved_modules):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(ROOT / "src"))
    try:
        return load_path(name, path)
    finally:
        for k in [k for k in list(sys.modules) if k == "azimuth" or k.startswith("azimuth.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path


COMPACT_PATH = ROOT / "configs/architecture/expanded_runtime_compact_v1.json"
OLD_PATH = ROOT / "src/azimuth/runtime_assets.json"


class R3CManifestAndAssetResolverTests(unittest.TestCase):
    def setUp(self):
        self.resolver = load_path("r3c_assets", ROOT / "src/azimuth/adapters/assets.py")
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3c_assets_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_legacy_and_compact_manifest_identities_are_explicit_and_disjoint(self):
        legacy = self.resolver.parse_runtime_manifest(OLD_PATH)
        compact = self.resolver.parse_runtime_manifest(COMPACT_PATH)
        self.assertEqual(legacy["variant"], "legacy-13")
        self.assertEqual(compact["variant"], "compact-10")
        self.assertEqual(len(legacy["entries"]), 13)
        self.assertEqual(len(compact["entries"]), 10)
        self.assertEqual(compact["manifest_sha256"], "53fda25c2b6b97cf80bbb2827a7b0dfd13881d3a62c8c0412ea06b7793729241")
        legacy_ids = {e["logical_id"] for e in legacy["entries"]}
        compact_ids = {e["logical_id"] for e in compact["entries"]}
        self.assertFalse(legacy_ids & compact_ids)
        for entry in compact["entries"]:
            self.assertNotIn("outputs/training", entry["path"])
            self.assertFalse(entry["path"].startswith("outputs/"))
        self.assertEqual(self.resolver.ROLE_MAP["legacy-13"]["lower_encoder"], "lower_encoder")
        self.assertEqual(self.resolver.ROLE_MAP["compact-10"]["lower_encoder"], "weights.lower_encoder")
        self.assertEqual(self.resolver.ROLE_MAP["compact-10"]["neutral_template"], "human.neutral_template")
        for key in ("manifest_id", "manifest_version", "stage", "asset_count"):
            self.assertIn(key, compact["manifest"])
        compact_doc = json.loads(COMPACT_PATH.read_text(encoding="utf-8"))
        self.assertTrue(all("outputs/training" not in e["path"] for e in compact_doc["assets"]))
        self.assertNotIn("geometry_weights", {e["logical_id"] for e in compact["entries"]})
        self.assertNotIn("upper_landmark_weights", {e["logical_id"] for e in compact["entries"]})
        self.assertNotIn("pose_mesh_contact_stage4", {e["logical_id"] for e in compact["entries"]})

    def test_tampered_or_mixed_compact_manifest_rejected(self):
        with self.assertRaises(ValueError) as cm:
            self.resolver.parse_runtime_manifest(self.tmp / "missing.json")
        self.assertIn("manifest is missing", str(cm.exception))
        tampered = self.tmp / "tampered.json"
        tampered.write_bytes(COMPACT_PATH.read_bytes() + b"\n")
        with self.assertRaises(ValueError) as cm:
            self.resolver.parse_runtime_manifest(tampered)
        self.assertIn("manifest identity changed", str(cm.exception))
        doc = json.loads(COMPACT_PATH.read_text(encoding="utf-8"))
        doc["assets"][0]["logical_id"] = "smplx_neutral_template"
        raw = json.dumps(doc).encode("utf-8")
        with self.assertRaises(ValueError) as cm:
            self.resolver._parse_manifest(raw, self.resolver.EXPECTED_COMPACT_MANIFEST_SHA256, tampered)
        self.assertIn("Invalid or duplicate runtime asset logical id", str(cm.exception))
        doc = json.loads(COMPACT_PATH.read_text(encoding="utf-8"))
        doc["assets"][0]["path"] = "../escape.npz"
        raw = json.dumps(doc).encode("utf-8")
        with self.assertRaises(ValueError) as cm:
            self.resolver._parse_manifest(raw, self.resolver.EXPECTED_COMPACT_MANIFEST_SHA256, tampered)
        self.assertIn("Invalid runtime asset relative path", str(cm.exception))

    def test_resolver_fails_closed_without_silent_legacy_fallback(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError) as cm:
            self.resolver.RuntimeAssets(empty, COMPACT_PATH)
        self.assertIn("Runtime asset missing: human.neutral_template", str(cm.exception))
        with self.assertRaises(ValueError):
            self.resolver.RuntimeAssets(self.tmp / "does_not_exist", OLD_PATH)
        tampered = self.tmp / "bad.json"
        tampered.write_bytes(COMPACT_PATH.read_bytes() + b" ")
        with self.assertRaises(ValueError) as cm:
            self.resolver.RuntimeAssets(empty, tampered)
        self.assertIn("manifest identity changed", str(cm.exception))


class R3CCheckpointValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loading = load_src_isolated("r3c_model_loading", ROOT / "src/azimuth/reconstruction/model_loading.py")
        model = cls.loading.FullBodyNet(cls.loading.EXPECTED_INPUT_FEATURES)
        torch.manual_seed(7)
        cls.state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        cls.normal = {
            "fixed": torch.zeros(55, 3, dtype=torch.float32),
            "mean": torch.zeros(69, dtype=torch.float32),
            "scale": torch.ones(69, dtype=torch.float32),
        }
        cls.ckpt = {"state": cls.state, "normal": cls.normal, "input_features": 2384, "step": 600}

    def test_strict_valid_checkpoint_constructs_eval_float32_model(self):
        model, normal = self.loading.validate_expanded_checkpoint(self.ckpt, expected_step=600)
        self.assertFalse(model.training)
        self.assertEqual(model.view[0].in_features, 2384)
        self.assertEqual(model.head[-1].out_features, 69)
        self.assertEqual(set(normal), {"fixed", "mean", "scale"})
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, self.state[key]))
            self.assertEqual(value.dtype, torch.float32)
            self.assertEqual(value.device.type, "cpu")

    def test_invalid_checkpoint_fields_rejected(self):
        bad = {**self.ckpt, "input_features": 1186}
        with self.assertRaises(ValueError):
            self.loading.validate_expanded_checkpoint(bad, expected_step=600)
        with self.assertRaises(ValueError):
            self.loading.validate_expanded_checkpoint({**self.ckpt, "step": 300}, expected_step=600)
        for bad_normal in (
            {k: v for k, v in self.normal.items() if k != "fixed"},
            {**self.normal, "mean": self.normal["mean"][:-1]},
            {**self.normal, "scale": torch.tensor([float("nan")] + [1.0] * 68)},
            {**self.normal, "fixed": self.normal["fixed"].double()},
        ):
            with self.assertRaises(ValueError):
                self.loading.validate_expanded_checkpoint({**self.ckpt, "normal": bad_normal}, expected_step=600)
        missing = {**self.state}
        missing.pop("head.2.weight")
        with self.assertRaises(ValueError):
            self.loading.validate_expanded_checkpoint({**self.ckpt, "state": missing}, expected_step=600)
        extra = {**self.state, "unexpected.weight": torch.zeros_like(self.state["head.2.weight"])}
        with self.assertRaises(ValueError):
            self.loading.validate_expanded_checkpoint({**self.ckpt, "state": extra}, expected_step=600)
        with self.assertRaises(ValueError):
            self.loading.validate_expanded_checkpoint({"state": self.state, "normal": self.normal, "input_features": 2384}, expected_step=600)


class R3CDecisionBindingTests(unittest.TestCase):
    def setUp(self):
        self.selection = load_src_isolated("r3c_selection", ROOT / "src/azimuth/pipeline/expanded_selection.py")
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3c_decision_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, name, obj):
        p = self.tmp / name
        p.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        return p

    def _assets(self, outcome_path, decision_path):
        class FakeAssets:
            def read_json_role(self, role):
                return json.loads(outcome_path.read_text(encoding="utf-8"))
            def path_role(self, role):
                return decision_path
        return FakeAssets()

    def test_valid_and_invalid_expanded_selection_binding(self):
        decision = self._write("decision.json", {"selected": "expanded"})
        sha = hashlib.sha256(decision.read_bytes()).hexdigest()
        outcome = self._write("outcome.json", {"selected": "expanded", "recommended": "expanded", "decision_sha256": sha})
        self.assertEqual(self.selection.validate_decision_binding(self._assets(outcome, decision))["recommended"], "expanded")
        bad_decision = self.tmp / "decision_changed.json"
        bad_decision.write_bytes(decision.read_bytes() + b" ")
        with self.assertRaises(ValueError) as cm:
            self.selection.validate_decision_binding(self._assets(outcome, bad_decision))
        self.assertIn("decision has changed", str(cm.exception))
        wrong = self._write("outcome_wrong.json", {"selected": "expanded", "recommended": "source", "decision_sha256": sha})
        with self.assertRaises(ValueError):
            self.selection.validate_decision_binding(self._assets(wrong, decision))
        source_decision = self._write("decision_source.json", {"selected": "source"})
        sha2 = hashlib.sha256(source_decision.read_bytes()).hexdigest()
        matched_out = self._write("outcome_source.json", {"selected": "expanded", "recommended": "expanded", "decision_sha256": sha2})
        with self.assertRaises(ValueError):
            self.selection.validate_decision_binding(self._assets(matched_out, source_decision))
        with self.assertRaises(ValueError):
            self.selection.load_model("source", self._assets(outcome, decision))


class R3CSafetyGuardTests(unittest.TestCase):
    def test_safe_output_root_rejections_leave_existing_files_unchanged(self):
        safety = load_path("r3c_safety", ROOT / "scripts/r3c_safety.py")
        tmp = Path(tempfile.mkdtemp(prefix="az_r3c_safety_"))
        try:
            src_root = tmp / "repo"
            (src_root / "outputs/local_audit/architecture-r3b-demo").mkdir(parents=True)
            (src_root / "src").mkdir()
            old = src_root / "outputs/local_audit/architecture-r3b-demo/keep.txt"
            old.write_text("frozen\n", encoding="utf-8")
            before = old.read_bytes()
            existing = tmp / "existing"
            existing.mkdir()
            with self.assertRaises(safety.ReplaySafetyError):
                safety.validate_new_output_root(existing, src_root)
            fresh_audit = src_root / "outputs/local_audit/architecture-demo-active"
            fresh_audit.mkdir(parents=True)
            (fresh_audit / "protocol_test.json").write_text("{}\n", encoding="utf-8")
            fresh = fresh_audit / "run1"
            self.assertTrue(str(safety.validate_new_output_root(fresh, src_root)).lower().endswith("run1"))
            with self.assertRaises(safety.ReplaySafetyError):
                safety.validate_new_output_root(src_root / "outputs/local_audit/architecture-r3b-demo/new", src_root)
            with self.assertRaises(safety.ReplaySafetyError):
                safety.refuse_historical_audit_target(src_root / "outputs/local_audit/architecture-r3b-demo/new", src_root)
            with self.assertRaises(safety.ReplaySafetyError):
                safety.validate_new_output_root(tmp / "parent/../escape", src_root)
            self.assertEqual(old.read_bytes(), before)
            self.assertFalse((src_root / "outputs/local_audit/architecture-r3b-demo/new").exists())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_guard_r3c_runtime_assets_pass_and_detect_tamper(self):
        guard = load_path("r3c_guard", ROOT / "scripts/check_architecture.py")
        failures, report = guard.check_r3c_runtime_assets(ROOT)
        self.assertEqual(failures, [])
        self.assertEqual(report["compact_manifest_sha256"], guard.EXPECTED_COMPACT_RUNTIME_MANIFEST_SHA256)
        self.assertEqual(report["compact_asset_count"], 10)
        self.assertEqual(len(report["safe_replay_scripts"]), 3)
        tmp = Path(tempfile.mkdtemp(prefix="az_r3c_guard_"))
        try:
            for rel in (
                "configs/architecture/expanded_runtime_compact_v1.json",
                "configs/architecture/expanded_runtime_assets.json",
                "src/azimuth/adapters/assets.py",
                "scripts/run_expanded_r3c.py",
                "scripts/prepare_expanded_compact_assets.py",
                "scripts/r3c_safety.py",
            ):
                dest = tmp / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes((ROOT / rel).read_bytes())
            tampered = tmp / "configs/architecture/expanded_runtime_compact_v1.json"
            tampered.write_bytes(tampered.read_bytes() + b"\n")
            fails, _ = guard.check_r3c_runtime_assets(tmp)
            self.assertTrue(any("compact runtime asset manifest sha256 changed" in f for f in fails), fails)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
