import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import expanded_portable_cases as portable  # noqa: E402
import compare_expanded_r3c as compare  # noqa: E402
import replay_safety  # noqa: E402


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def make_fixture(base):
    input_root = base / "inputs"
    input_root.mkdir()
    cases = []
    for idx, lid in enumerate(portable.FROZEN_CASE_IDS):
        cdir = input_root / "cases" / lid
        cdir.mkdir(parents=True)
        cam = json.dumps({"case": lid}).encode("utf-8")
        (cdir / "cameras.json").write_bytes(cam)
        images = []
        for j in range(3):
            name = f"view_{j}.png"
            data = f"{lid}-{j}".encode("utf-8")
            (cdir / name).write_bytes(data)
            images.append({"camera_id": f"cam_{j}", "image": name, "sha256": sha_bytes(data)})
        cases.append({
            "logical_id": lid, "kind": "real", "style": "plain",
            "action_lineage": f"lineage_{idx % 5}", "relative_directory": f"cases/{lid}",
            "cameras_relative_path": "cameras.json", "camera_sha256": sha_bytes(cam), "images": images,
        })
    doc = {
        "schema_version": 1, "stage": "R3-D", "expected_case_count": 8,
        "expected_case_ids": list(portable.FROZEN_CASE_IDS),
        "logical_case_ids": list(portable.FROZEN_CASE_IDS),
        "distinct_action_lineages": [f"lineage_{i}" for i in range(5)],
        "source_manifest_identity": {"kind": "fixture", "sha256": "0" * 64},
        "reference_or_answer_inputs_allowed": False, "cases": cases,
    }
    manifest = base / "portable_cases.json"
    manifest.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc, manifest, input_root


class R4AToolCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r4a_tools_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _assert_both_reject(self, manifest, input_root, label):
        with self.assertRaises(replay_safety.ReplaySafetyError):
            portable.load_and_validate_manifest(manifest, input_root)
        with self.assertRaises(replay_safety.ReplaySafetyError):
            portable.normalize_fixed_cases_for_replay(manifest, input_root)
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(SCRIPTS / "expanded_portable_cases.py"),
             "validate", "--manifest", str(manifest), "--input-root", str(input_root)],
            cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(proc.returncode, 2, f"{label}: {proc.stdout} {proc.stderr}")
        self.assertIn("PORTABLE_CASES_REJECTED", proc.stdout)

    def test_portable_validate_cli_and_replay_use_same_strict_rules(self):
        base = self.tmp / "fixture"
        base.mkdir()
        doc, manifest, input_root = make_fixture(base)
        portable.load_and_validate_manifest(manifest, input_root)
        self.assertEqual(len(portable.normalize_fixed_cases_for_replay(manifest, input_root)), 8)
        valid_proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(SCRIPTS / "expanded_portable_cases.py"),
             "validate", "--manifest", str(manifest), "--input-root", str(input_root)],
            cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(valid_proc.returncode, 0, valid_proc.stdout + valid_proc.stderr)
        self.assertIn('"valid": true', valid_proc.stdout)
        lid = portable.FROZEN_CASE_IDS[0]
        cdir = input_root / "cases" / lid
        extra_ref = cdir / "reference" / "pose.npz"
        extra_ref.parent.mkdir(parents=True)
        extra_ref.write_bytes(b"answer")
        self._assert_both_reject(manifest, input_root, "extra_reference_file")
        extra_ref.unlink()
        extra_ref.parent.rmdir()
        extra_note = cdir / "notes.txt"
        extra_note.write_text("unexpected\n", encoding="utf-8")
        self._assert_both_reject(manifest, input_root, "extra_file")
        extra_note.unlink()
        image_path = cdir / "view_0.png"
        original = image_path.read_bytes()
        image_path.write_bytes(original + b"tamper")
        self._assert_both_reject(manifest, input_root, "tampered_image")
        image_path.write_bytes(original)
        camera_path = cdir / "cameras.json"
        original_cam = camera_path.read_bytes()
        camera_path.unlink()
        self._assert_both_reject(manifest, input_root, "missing_cameras")
        camera_path.write_bytes(original_cam)
        portable.load_and_validate_manifest(manifest, input_root)
        # identity / hash / order rejection also shared
        mutated = json.loads(json.dumps(doc))
        mutated["cases"][1]["logical_id"] = mutated["cases"][0]["logical_id"]
        bad_manifest = base / "bad_manifest.json"
        bad_manifest.write_text(json.dumps(mutated), encoding="utf-8")
        with self.assertRaises(replay_safety.ReplaySafetyError):
            portable.load_and_validate_manifest(bad_manifest, input_root)
        with self.assertRaises(replay_safety.ReplaySafetyError):
            portable.normalize_fixed_cases_for_replay(bad_manifest, input_root)
        bad_proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(SCRIPTS / "expanded_portable_cases.py"),
             "validate", "--manifest", str(bad_manifest), "--input-root", str(input_root)],
            cwd=str(ROOT), capture_output=True, text=True)
        self.assertEqual(bad_proc.returncode, 2)

    def test_comparison_rows_keep_execution_group_profile_stage_and_run_id(self):
        repo = self.tmp / "repo"
        (repo / "src").mkdir(parents=True)
        active = repo / "outputs/local_audit/architecture-r4a-demo"
        active.mkdir(parents=True)
        (active / "protocol_r4a.json").write_text("{}\n", encoding="utf-8")
        old_group = repo / "old_group"
        new_group = repo / "new_group"
        for group, stage, execution_group, run_id in (
            (old_group, "R3-B", "C0_baseline", "old_run"),
            (new_group, "R4-A", "B_legacy_compact", "r4a_B_case"),
        ):
            (group / "traces").mkdir(parents=True)
            for lid in portable.FROZEN_CASE_IDS:
                tdir = group / "traces" / lid
                tdir.mkdir(parents=True)
                summary = {"stage": stage, "group": execution_group, "execution_group": execution_group,
                           "comparison_profile": "C6", "case_id": lid, "run_id": run_id,
                           "trace_tool_contract_version": "R3-B-trace-contract-v1"}
                (tdir / "run_result.json").write_text(json.dumps(summary), encoding="utf-8")
                ep = {**summary, "key_call_counts": {"src/azimuth/refinement/refiner.py::Refiner.optimize": 0},
                      "checks": {"method": "unchanged"}}
                (tdir / "execution_paths.json").write_text(json.dumps(ep), encoding="utf-8")
                (tdir / "intermediates.json").write_text(json.dumps({"captures": {}, "capture_meta": {}}), encoding="utf-8")
        output_dir = active / "comparison_output"
        with self.assertRaises(compare.StrictComparisonError):
            compare.compare_group(old_group, new_group, "C6", list(portable.FROZEN_CASE_IDS),
                                  output_dir=output_dir, source_root=repo)
        self.assertTrue(output_dir.is_dir())
        with open(output_dir / "intermediate_equivalence.csv", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames
            rows = list(reader)
        for field in ("stage", "execution_group", "comparison_profile", "case_id", "run_id",
                      "old_stage", "old_execution_group", "old_run_id"):
            self.assertIn(field, headers)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["stage"], "R4-A")
        self.assertEqual(row["execution_group"], "B_legacy_compact")
        self.assertEqual(row["comparison_profile"], "C6")
        self.assertEqual(row["group"], "C6")
        self.assertEqual(row["case_id"], portable.FROZEN_CASE_IDS[0])
        self.assertEqual(row["run_id"], "r4a_B_case")
        self.assertEqual(row["old_stage"], "R3-B")
        self.assertEqual(row["old_execution_group"], "C0_baseline")
        self.assertEqual(row["old_run_id"], "old_run")
        summary = json.loads((output_dir / "intermediate_equivalence_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["comparison_profile"], "C6")
        self.assertEqual(summary["execution_groups"], ["B_legacy_compact"])
        first_diff = json.loads((output_dir / "first_difference.json").read_text(encoding="utf-8"))
        self.assertEqual(first_diff["comparison_profile"], "C6")

    def test_trace_context_legacy_fallback_distinguishes_stage_and_group(self):
        trace_dir = self.tmp / "groups" / "legacy_group" / "traces" / "case_x"
        trace_dir.mkdir(parents=True)
        (trace_dir / "run_result.json").write_text(json.dumps({"stage": "R3-B", "group": "A_cli_compact", "run_id": "old"}), encoding="utf-8")
        (trace_dir / "execution_paths.json").write_text(json.dumps({}), encoding="utf-8")
        ctx = compare._trace_context(trace_dir)
        self.assertEqual(ctx["stage"], "R3-B")
        self.assertEqual(ctx["execution_group"], "A_cli_compact")
        self.assertEqual(ctx["run_id"], "old")
        rows = [{"group": "C6"}]
        compare._enrich_rows(rows, "case_x", trace_dir, trace_dir, "C6")
        self.assertEqual(rows[0]["comparison_profile"], "C6")
        self.assertEqual(rows[0]["stage"], "R3-B")
        self.assertEqual(rows[0]["execution_group"], "A_cli_compact")


if __name__ == "__main__":
    unittest.main()
