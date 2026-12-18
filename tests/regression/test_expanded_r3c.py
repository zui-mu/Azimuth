import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class R3CSemanticComparatorTests(unittest.TestCase):
    def setUp(self):
        self.cmp = load_path("r3c_cmp", ROOT / "scripts/compare_expanded_r3c.py")
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3c_cmp_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_latest_ret_meta_uses_semantic_latest_call_not_fixed_index(self):
        trace = {"meta": {
            "src/azimuth/reconstruction/model_loading.py::load_geometry_model.0.ret": {"tag": "first"},
            "src/azimuth/reconstruction/model_loading.py::load_geometry_model.1.ret": {"tag": "last"},
            "src/azimuth/reconstruction/model_loading.py::load_geometry_model.0.local.normal": {"tag": "local"},
        }}
        key = self.cmp._latest_ret_meta(trace, "load_geometry_model")
        self.assertEqual(key, "src/azimuth/reconstruction/model_loading.py::load_geometry_model.1.ret")
        self.assertIsNone(self.cmp._latest_ret_meta(trace, "load_expanded_checkpoint"))

    def test_required_missing_intermediate_fails_even_with_matching_branch(self):
        old = self.tmp / "old/traces/case1"
        new = self.tmp / "new/traces/case1"
        for d in (old, new):
            d.mkdir(parents=True)
            ep = {"key_call_counts": {"src/azimuth/refinement/refiner.py::Refiner.optimize": 0},
                  "checks": {"method": "unchanged"}}
            (d / "execution_paths.json").write_text(json.dumps(ep), encoding="utf-8")
            (d / "intermediates.json").write_text(json.dumps({"captures": {}, "capture_meta": {}}), encoding="utf-8")
        with self.assertRaises(self.cmp.StrictComparisonError) as cm:
            self.cmp.compare_case_semantic("case1", old, new, "C0")
        self.assertIn("missing required intermediate capture", str(cm.exception))
        self.assertEqual(sorted(self.cmp.ALLOWED_REMOVED["C1"]), ["initial_geometry_model_load"])
        self.assertEqual(sorted(self.cmp.ALLOWED_REMOVED["C6"]), sorted(["initial_geometry_model_load", "discarded_upper_landmark_locator", "discarded_stage4_arm_fusion", "remaining_geometry_weights_load"]))

    def test_empty_required_capture_sequence_never_passes(self):
        rows = []
        old = {"meta": {}, "arrays": {}, "captures": {}}
        new = {"meta": {}, "arrays": {}, "captures": {}}
        with self.assertRaises(self.cmp.StrictComparisonError):
            self.cmp._compare_scalar_sequence(rows, "case1", "C0", "decision_trace_sequences", "clear", old, new,
                                              "src/azimuth/verification/rules.py::clear")
        with self.assertRaises(self.cmp.StrictComparisonError):
            self.cmp._compare_scalar_sequence(rows, "case1", "C0", "decision_trace_sequences", "within_motion_budget",
                                              old, new, "src/azimuth/verification/rules.py::within_motion_budget",
                                              allow_empty_na=True, branch_triggered=True)


class R3CSafeReplayToolTests(unittest.TestCase):
    def setUp(self):
        self.tool = load_path("r3c_safe_tool", ROOT / "scripts/run_expanded_r3c.py")
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3c_tool_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_manifest_document_detects_both_identities_and_rejects_mixed_or_tampered(self):
        old = self.tool.load_manifest_document(ROOT / "configs/architecture/expanded_runtime_assets.json")
        compact = self.tool.load_manifest_document(ROOT / "configs/architecture/expanded_runtime_compact_v1.json")
        self.assertEqual(old["variant"], "legacy-13")
        self.assertEqual(compact["variant"], "compact-10")
        self.assertEqual(len(old["entries"]), 13)
        self.assertEqual(len(compact["entries"]), 10)
        bad = self.tmp / "bad_manifest.json"
        bad.write_bytes((ROOT / "configs/architecture/expanded_runtime_compact_v1.json").read_bytes() + b"\n")
        with self.assertRaises(self.tool.ReplaySafetyError):
            self.tool.load_manifest_document(bad)
        mixed = json.loads((ROOT / "configs/architecture/expanded_runtime_compact_v1.json").read_text(encoding="utf-8"))
        mixed["assets"][0]["logical_id"] = "smplx_neutral_template"
        mixed_path = self.tmp / "mixed.json"
        mixed_path.write_text(json.dumps(mixed) + "\n", encoding="utf-8")
        with self.assertRaises(self.tool.ReplaySafetyError):
            self.tool.load_manifest_document(mixed_path)
        escape = json.loads((ROOT / "configs/architecture/expanded_runtime_compact_v1.json").read_text(encoding="utf-8"))
        escape["assets"][0]["path"] = "../escape.npz"
        escape_path = self.tmp / "escape.json"
        escape_path.write_text(json.dumps(escape) + "\n", encoding="utf-8")
        with self.assertRaises(self.tool.ReplaySafetyError):
            self.tool.load_manifest_document(escape_path)

    def test_trace_tool_forwards_explicit_asset_manifest_and_r3c_capture_rule(self):
        trace_text = (ROOT / "scripts/trace_expanded_src.py").read_text(encoding="utf-8")
        self.assertIn('parser.add_argument("--asset-manifest"', trace_text)
        self.assertIn('argv += ["--asset-manifest"', trace_text)
        self.assertIn("load_expanded_checkpoint", trace_text)
        self.assertIn("asset_relative_path", trace_text)


if __name__ == "__main__":
    unittest.main()
