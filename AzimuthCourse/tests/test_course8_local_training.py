"""Course-8 Local training contracts: data isolation, sampling, updates and checkpoint guards."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

COURSE_ROOT = Path(__file__).resolve().parents[1]
if str(COURSE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT / "src"))
if str(COURSE_ROOT) not in sys.path:
    sys.path.insert(0, str(COURSE_ROOT))

from azimuth.core.assets import asset_path, configure_asset_root
from azimuth.prediction.unified._core.local_calibration import (
    constants_equivalent, validate_local_checkpoint,
)
from training.datasets.local_correction_dataset import (
    batch_with_targets, dataset_stats, fit_constants, hand_pairs, load_rows,
    physical_pairs, sample_batch_indices, validate_split_identity, verification_rows,
)
from training.losses.local_correction_loss import supervision
from training.models.local_correction import ResidualModel


def _fixture_rows(count, start=0, *, overlap_family=False):
    rows = verification_rows(count=count, seed=37 + start)
    output = []
    for index, row in enumerate(rows):
        identifier = f"fixture_{start + index}"
        item = dict(row)
        item.update({
            "id": identifier, "anchor": f"fixture_anchor_{start + index}",
            "family": "shared_family" if overlap_family and start == 0 else f"fixture_family_{start + index}",
            "pose_anchor": f"pose_{start + index}", "numeric_pose_sha256": f"pose_hash_{start + index}",
            "images": [], "inputs": [],
        })
        output.append(item)
    return output


def _write_split(root, rows):
    for row in rows:
        (root / f"{row['id']}.json").write_text(json.dumps(row), encoding="utf-8")


class LocalTrainingDataTests(unittest.TestCase):
    def test_real_fixture_load_and_constants_train_only(self):
        rows = _fixture_rows(8, start=10)
        constants = fit_constants(rows)
        self.assertEqual(constants["n_train"], 8)
        self.assertEqual(constants["seed"], 37)
        self.assertEqual(constants["pelvis_fit_banks"], ["bench", "bed"])
        self.assertEqual(set(constants["offsets"]), {"world", "local"})
        stats = dataset_stats(rows)
        self.assertEqual(stats["rows"], 8)
        validation = _fixture_rows(4, start=200)
        overlap = validate_split_identity(rows, validation)
        self.assertTrue(all(not value for value in overlap.values()))
        with self.assertRaises(ValueError):
            validate_split_identity(rows, _fixture_rows(4, start=10, overlap_family=True))

    def test_sampling_pair_order_matches_historical_protocol(self):
        rows = _fixture_rows(32)
        pairs = [(0, 3), (1, 4), (2, 5)]
        palm_pairs = [(6, 7), (8, 9), (10, 11)]
        left = np.random.default_rng(37)
        right = np.random.default_rng(37)
        static_ids = right.choice(len(rows), size=16, replace=False).tolist()
        for group in (pairs, palm_pairs):
            for group_i in right.choice(len(group), size=2, replace=False):
                static_ids.extend(index for index in group[group_i] if index not in static_ids)
        positions = {source: place for place, source in enumerate(static_ids)}
        static_pairs = [(positions[a], positions[b]) for a, b in pairs if a in positions and b in positions]
        static_palm = [(positions[a], positions[b]) for a, b in palm_pairs if a in positions and b in positions]
        ids, batch_pairs, batch_palm = sample_batch_indices(left, len(rows), pairs, palm_pairs, 16)
        self.assertEqual(ids, static_ids)
        self.assertEqual(batch_pairs, static_pairs)
        self.assertEqual(batch_palm, static_palm)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertGreaterEqual(len(ids), 16)

    def test_missing_masks_and_nonfinite_loss_rejection(self):
        rows = _fixture_rows(2)
        constants = fit_constants(_fixture_rows(8, start=10))
        packed = batch_with_targets(rows, constants, mode="world_constant")
        packed["target"]["foot_m"][0] = float("nan")
        packed["coverage"]["hand_m"][0, 0] = False
        model = ResidualModel("local")
        with torch.no_grad():
            predictions = model(packed)
        loss, parts = supervision(predictions, packed, weights={
            "foot_m": 1.0, "hand_m": 1.0, "palm_normal": 0.35, "pelvis_z_m": 0.65,
            "foot_pair_vertical": 0.45, "hand_pairs": 0.25})
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(parts["foot_count"], 8)
        packed["target"]["foot_m"][1] = torch.nan
        with torch.no_grad():
            predictions = model(packed)
        loss, _ = supervision(predictions, packed, weights={
            "foot_m": 1.0, "hand_m": 1.0, "palm_normal": 0.35, "pelvis_z_m": 0.65,
            "foot_pair_vertical": 0.45, "hand_pairs": 0.25})
        self.assertTrue(torch.isfinite(loss))

    def test_feature_schema_matches_kernel(self):
        schema = json.loads((COURSE_ROOT / "configs/training/local_feature_schema.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(item["length"] for item in schema["feature_order"]), 211)
        self.assertEqual(sum(item["split_length"] for item in schema["outputs"]), 43)
        self.assertEqual(schema["network"]["parameter_count"], sum(p.numel() for p in ResidualModel("local").parameters()))


class LocalCheckpointAndInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure_asset_root(None)

    def test_formal_checkpoint_validation_and_invalid_candidates(self):
        constants = json.loads(asset_path("unified.local_constants").read_text(encoding="utf-8-sig"))
        original = torch.load(asset_path("unified.local"), map_location="cpu", weights_only=True)
        payload, meta = validate_local_checkpoint(asset_path("unified.local"),
                                                  expected_constants=constants, expected_mode="local")
        self.assertEqual(meta["kind"], "legacy_formal")
        self.assertEqual(meta["parameter_count"], 34027)
        self.assertEqual(meta["sha256"], hashlib.sha256(asset_path("unified.local").read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory(dir=COURSE_ROOT / "results") as raw:
            path = Path(raw) / "bad.pt"
            bad = {**original, "mode": "world"}
            torch.save(bad, path)
            with self.assertRaises(ValueError):
                validate_local_checkpoint(path, expected_constants=constants, expected_mode="local")
            bad = {**original, "constants": {**constants, "seed": 38}}
            torch.save(bad, path)
            with self.assertRaises(ValueError):
                validate_local_checkpoint(path, expected_constants=constants, expected_mode="local")
            bad = {**original, "model_state": {**original["model_state"],
                                              "network.0.weight": original["model_state"]["network.0.weight"].reshape(-1)}}
            torch.save(bad, path)
            with self.assertRaises(ValueError):
                validate_local_checkpoint(path, expected_constants=constants, expected_mode="local")
            bad = {**original, "model_state": {key: value.clone() for key, value in original["model_state"].items()}}
            bad["model_state"]["network.3.weight"][0, 0] = float("nan")
            torch.save(bad, path)
            with self.assertRaises(ValueError):
                validate_local_checkpoint(path, expected_constants=constants, expected_mode="local")
            candidate = {**original, "schema": "course8_local_checkpoint_v1",
                         "input_size": 211, "hidden_widths": [96, 96], "output_dim": 43,
                         "bounded_caps": {"foot_m": 0.015, "hand_m": 0.025,
                                          "palm_normal": 0.35, "pelvis_z_m": 0.015},
                         "seed": 37}
            torch.save(candidate, path)
            checked, meta = validate_local_checkpoint(path, expected_constants=constants, expected_mode="local")
            self.assertEqual(meta["kind"], "course8_local_candidate")
            self.assertEqual(meta["parameter_count"], 34027)
            wrong = {**candidate, "output_dim": 42}
            torch.save(wrong, path)
            with self.assertRaises(ValueError):
                validate_local_checkpoint(path, expected_constants=constants, expected_mode="local")

    def test_constants_equivalence_ignores_only_receipt_paths(self):
        constants = json.loads(asset_path("unified.local_constants").read_text(encoding="utf-8-sig"))
        other = json.loads(json.dumps(constants))
        other["train_receipts"][0]["path"] = "another-mounted-project/path.json"
        self.assertTrue(constants_equivalent(other, constants))
        other["offsets"]["local"]["foot_m"][0][0] += 1e-3
        self.assertFalse(constants_equivalent(other, constants))

    def test_formal_local_weight_and_default_inference_protection(self):
        configure_asset_root(None)
        from azimuth.core.assets import digest
        self.assertEqual(digest(asset_path("unified.local")),
                         "c74fa3b275f9ea84bbef1a77293bdbb9cdd26e6e0f93da518fddc0b2b941b474")
        constants = json.loads(asset_path("unified.local_constants").read_text(encoding="utf-8-sig"))
        _, meta = validate_local_checkpoint(asset_path("unified.local"),
                                            expected_constants=constants, expected_mode="local")
        self.assertEqual(meta["kind"], "legacy_formal")
        from main import build_parser
        self.assertIsNone(build_parser().parse_args(["--case", "fresh_rest"]).local_checkpoint)

    def test_training_switch_defaults_closed(self):
        env = os.environ.copy()
        env.pop("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING", None)
        completed = subprocess.run(
            [sys.executable, "-B", "-m", "training.train_local", "--fit",
             "--train", "missing", "--validation", "missing", "--out-dir", "missing"],
            cwd=COURSE_ROOT, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING", completed.stdout + completed.stderr)

    @unittest.skipUnless(os.environ.get("AZIMUTH_COURSE_REAL_TEST") == "1" and
                         os.environ.get("AZIMUTH_COURSE_AUTHORIZE_REAL_TRAINING") == "1",
                         "Separate real training authorization required")
    def test_real_training_update_checkpoint_and_resume(self):
        from azimuth.contracts import project_root
        results = project_root() / "outputs/experiments" / os.environ["AZIMUTH_COURSE_RUN_ID"]
        with tempfile.TemporaryDirectory(dir=results) as raw:
            root = Path(raw)
            train_dir, val_dir = root / "train", root / "val"
            train_dir.mkdir(); val_dir.mkdir()
            train_rows = _fixture_rows(8, start=10)
            val_rows = _fixture_rows(4, start=200)
            _write_split(train_dir, train_rows)
            _write_split(val_dir, val_rows)
            constraints = root / "constants"
            env = os.environ.copy()
            protocol = root.parent / "protocol.json"
            env["AZIMUTH_PROJECT_ROOT"] = str(project_root())
            cmd_const = [sys.executable, "-B", "-m", "training.train_local", "--fit-constants",
                         "--data-root", str(project_root()),
                         "--train", str(train_dir), "--out-dir", str(constraints)]
            subprocess.run(cmd_const, cwd=COURSE_ROOT, env=env, check=True, capture_output=True, text=True)
            out = root / "short"
            cmd = [sys.executable, "-B", "-m", "training.train_local", "--fit", "--protocol", str(protocol), "--data-root", str(project_root()),
                   "--train", str(train_dir), "--validation", str(val_dir),
                   "--constants", str(constraints / "constants.json"),
                   "--out-dir", str(out), "--steps", "1", "--validate-every", "1"]
            completed = subprocess.run(cmd, cwd=COURSE_ROOT, env=env, check=True,
                                       capture_output=True, text=True, timeout=120)
            summary = json.loads(completed.stdout[completed.stdout.index("{"):])
            self.assertEqual(summary["optimizer_steps"], 1)
            self.assertEqual(summary["executed_optimizer_steps"], 1)
            self.assertGreater(summary["changed_parameter_count"], 0)
            self.assertTrue((out / "best.pt").is_file())
            self.assertTrue((out / "last.pt").is_file())
            self.assertTrue((out / "progress.jsonl").is_file())
            first = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
            constants = json.loads((constraints / "constants.json").read_text(encoding="utf-8"))
            checked, meta = validate_local_checkpoint(out / "best.pt", expected_constants=constants,
                                                      expected_mode="local", require_candidate=True)
            self.assertEqual(meta["step"], 1)
            resumed = root / "resumed"
            cmd_resume = [sys.executable, "-B", "-m", "training.train_local", "--fit", "--protocol", str(protocol), "--data-root", str(project_root()),
                          "--train", str(train_dir), "--validation", str(val_dir),
                          "--constants", str(constraints / "constants.json"),
                          "--out-dir", str(resumed), "--steps", "2", "--validate-every", "1",
                          "--resume", str(out / "last.pt")]
            completed = subprocess.run(cmd_resume, cwd=COURSE_ROOT, env=env, check=True,
                                       capture_output=True, text=True, timeout=120)
            summary2 = json.loads(completed.stdout[completed.stdout.index("{"):])
            self.assertEqual(summary2["start_step"], 2)
            self.assertEqual(summary2["executed_optimizer_steps"], 1)
            self.assertEqual(summary2["steps"], 2)
            self.assertTrue((resumed / "best.pt").is_file())
            second = torch.load(resumed / "last.pt", map_location="cpu", weights_only=True)
            self.assertEqual(second["step"], 2)
            self.assertFalse(torch.equal(first["model_state"]["network.0.weight"],
                                         second["model_state"]["network.0.weight"]))


if __name__ == "__main__":
    unittest.main()
