import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import replay_safety  # noqa: E402
import expanded_portable_cases as portable  # noqa: E402
import run_expanded_r3c  # noqa: E402
import compare_expanded_r3c  # noqa: E402


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def make_portable_fixture(base: Path):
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
    manifest_path = base / "portable_cases.json"
    manifest_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc, manifest_path, input_root


class R3DReplaySafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r3d_safety_"))
        self.junctions = []

    def tearDown(self):
        for j in self.junctions:
            try:
                os.rmdir(j)
            except OSError:
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _repo_fixture(self):
        repo = self.tmp / "repo"
        (repo / "src").mkdir(parents=True)
        local = repo / "outputs/local_audit"
        sealed = local / "architecture-any-sealed"
        sealed.mkdir(parents=True)
        (sealed / "protocol_old.json").write_text("{}\n", encoding="utf-8")
        (sealed / "handoff.json").write_text("{}\n", encoding="utf-8")
        keep = sealed / "keep.txt"
        keep.write_bytes(b"frozen\n")
        active = local / "architecture-any-active"
        active.mkdir()
        (active / "protocol_r3d.json").write_text("{}\n", encoding="utf-8")
        return repo, sealed, keep, active

    def test_generic_safety_active_audit_and_sealed_history_rejection(self):
        repo, sealed, keep, active = self._repo_fixture()
        before = keep.read_bytes()
        active_run = active / "run_new"
        self.assertTrue(str(replay_safety.validate_new_output_root(active_run, repo)).endswith("run_new"))
        seeded_new = sealed / "new_run"
        with self.assertRaises(replay_safety.ReplaySafetyError):
            replay_safety.validate_new_output_root(seeded_new, repo)
        with self.assertRaises(replay_safety.ReplaySafetyError):
            replay_safety.validate_new_output_root(sealed / "nested" / "run", repo)
        self.assertEqual(keep.read_bytes(), before)
        self.assertFalse(seeded_new.exists())
        self.assertFalse((sealed / "nested").exists())
        existing = active / "already_exists"
        existing.mkdir()
        with self.assertRaises(replay_safety.ReplaySafetyError):
            replay_safety.validate_new_output_root(existing, repo)
        with self.assertRaises(replay_safety.ReplaySafetyError):
            replay_safety.validate_new_output_root(active_run, repo, active_audit_root=sealed)
        with self.assertRaises(replay_safety.ReplaySafetyError):
            replay_safety.validate_new_output_root(active / ".." / "architecture-any-sealed" / "escape", repo)
        with self.assertRaises(replay_safety.ReplaySafetyError):
            replay_safety.validate_new_output_root(repo / "src/new_run", repo)
        with self.assertRaises(replay_safety.ReplaySafetyError):
            replay_safety.refuse_historical_audit_target(sealed / "new_run", repo)
        outside = self.tmp / "outside"
        outside.mkdir()
        self.assertTrue(str(replay_safety.validate_new_output_root(outside / "new", repo)).endswith("new"))

        real = self.tmp / "real_parent"
        real.mkdir()
        link = self.tmp / "junction_parent"
        try:
            import _winapi
            _winapi.CreateJunction(str(real), str(link))
            self.junctions.append(link)
            with self.assertRaises(replay_safety.ReplaySafetyError):
                replay_safety.validate_new_output_root(link / "run", repo)
        except (ImportError, AttributeError, OSError):
            pass

    def test_compare_write_protection_and_fail_before_creation(self):
        repo, sealed, keep, active = self._repo_fixture()
        (repo / "experiments").mkdir()
        old = repo / "old_group"
        new = repo / "new_group"
        for g in (old, new):
            (g / "traces").mkdir(parents=True)
            for lid in portable.FROZEN_CASE_IDS:
                (g / "traces" / lid).mkdir(parents=True)
        existing = self.tmp / "existing_out"
        existing.mkdir()
        marker = existing / "keep.txt"
        marker.write_text("do-not-change\n", encoding="utf-8")
        before = marker.read_bytes()
        with self.assertRaises(replay_safety.ReplaySafetyError):
            compare_expanded_r3c.compare_group(old, new, "C6", list(portable.FROZEN_CASE_IDS), output_dir=existing, source_root=repo)
        self.assertEqual(marker.read_bytes(), before)
        sealed_out = sealed / "cmp_out"
        with self.assertRaises(replay_safety.ReplaySafetyError):
            compare_expanded_r3c.compare_group(old, new, "C6", list(portable.FROZEN_CASE_IDS), output_dir=sealed_out, source_root=repo)
        self.assertFalse(sealed_out.exists())
        dup_out = active / "compare_out"
        bad_ids = [portable.FROZEN_CASE_IDS[0]] * 8
        with self.assertRaises(compare_expanded_r3c.StrictComparisonError):
            compare_expanded_r3c.compare_group(old, new, "C6", bad_ids, output_dir=dup_out, source_root=repo)
        self.assertFalse(dup_out.exists())

    def test_portable_manifest_and_input_fixture_validation_negatives(self):
        base = self.tmp / "fixture"
        base.mkdir()
        doc, manifest, input_root = make_portable_fixture(base)
        cases = portable.validate_manifest_document(doc)
        self.assertEqual([c["logical_id"] for c in cases], list(portable.FROZEN_CASE_IDS))
        normalized = portable.normalize_fixed_cases_for_replay(manifest, input_root)
        self.assertEqual(len(normalized), 8)
        first_lid = portable.FROZEN_CASE_IDS[0]
        extra = input_root / "cases" / first_lid / "reference" / "pose.npz"
        extra.parent.mkdir(parents=True)
        extra.write_bytes(b"answer")
        with self.assertRaises(replay_safety.ReplaySafetyError):
            portable.normalize_fixed_cases_for_replay(manifest, input_root)
        extra.unlink()
        extra.parent.rmdir()
        img_path = input_root / "cases" / first_lid / "view_0.png"
        original_img = img_path.read_bytes()
        img_path.write_bytes(original_img + b"tamper")
        with self.assertRaises(replay_safety.ReplaySafetyError):
            portable.normalize_fixed_cases_for_replay(manifest, input_root)
        img_path.write_bytes(original_img)
        for mutation in ("duplicate_id", "missing_case", "escape_image", "wrong_expected"):
            bad = json.loads(json.dumps(doc))
            if mutation == "duplicate_id":
                bad["cases"][1]["logical_id"] = bad["cases"][0]["logical_id"]
            elif mutation == "missing_case":
                bad["cases"] = bad["cases"][:-1]
            elif mutation == "escape_image":
                bad["cases"][0]["images"][0]["image"] = "../escape.png"
            else:
                bad["expected_case_ids"] = list(reversed(bad["expected_case_ids"]))
            with self.assertRaises(replay_safety.ReplaySafetyError):
                portable.validate_manifest_document(bad)

    def test_run_replay_rejects_missing_assets_before_creating_run_root(self):
        repo, sealed, keep, active = self._repo_fixture()
        empty_assets = self.tmp / "empty_assets"
        empty_assets.mkdir()
        run_root = active / "rejected_run"
        rc = run_expanded_r3c.main([
            "--source-root", str(ROOT),
            "--asset-root", str(empty_assets),
            "--asset-manifest", str(ROOT / "configs/architecture/expanded_runtime_compact_v1.json"),
            "--fixed-cases", str(ROOT / "configs/architecture/expanded_portable_cases.json"),
            "--input-root", str(ROOT),
            "--run-root", str(run_root),
            "--audit-root", str(active),
        ])
        self.assertEqual(rc, 2)
        self.assertFalse(run_root.exists())
        self.assertEqual(keep.read_bytes(), b"frozen\n")


if __name__ == "__main__":
    unittest.main()
