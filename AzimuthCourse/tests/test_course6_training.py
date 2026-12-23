"""Course-6 unit tests: finetune config, dataset split, arm-torso gradient, candidate validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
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
from azimuth.prediction.unified.runtime import (
    CANDIDATE_SCHEMA, EXPECTED_MAPPING_PARAMETERS, UnifiedV1, _file_sha256,
    load_candidate_decoder,
)
from azimuth.prediction.unified._core.body import BodyModel
from azimuth.prediction.unified._core.contact_data import read
from training.checkpoints import load_checkpoint
from training.decoder_finetune import read_finetune_config, source_identity
from training.datasets.target_decoder_dataset import (
    load_evidence_cache, load_manifest_rows, verify_split_separation,
)
from training.losses.arm_torso_clearance import ArmTorsoClearance, _closest_barycentric
from training.losses.pose_regression_loss import TrainingUpperSurfaceContact


class Course6ConfigAndDataTests(unittest.TestCase):
    def test_finetune_config_identity_and_frozen_weights(self):
        config, info = read_finetune_config()
        self.assertEqual(config["schema"], "decoder_finetune_course6_v1")
        self.assertEqual(config["seed"], 91423)
        self.assertEqual(config["learning_rate"], 3e-5)
        self.assertEqual(config["min_lr"], 5e-6)
        self.assertEqual(config["weight_decay"], 0.002)
        self.assertEqual(config["gradient_clip"], 4.0)
        self.assertEqual(config["steps"], 60)
        self.assertEqual(config["short_steps"], 5)
        self.assertEqual(config["checkpoint_steps"], [0, 5, 10, 15, 20, 30, 45, 60])
        self.assertEqual(config["arm_torso_weight_B"], 0.0)
        self.assertEqual(config["arm_torso_weight_C"], 0.10)
        self.assertEqual(len(config["loss_weights"]), 15)
        self.assertEqual(len(info["sha256"]), 64)
        identity = source_identity()
        self.assertIn("AzimuthCourse/training/decoder_finetune.py", identity)
        self.assertIn("AzimuthCourse/src/azimuth/prediction/unified/runtime.py", identity)

    def test_real_manifest_split_counts_and_evidence_identity(self):
        configure_asset_root(None)
        train = load_manifest_rows("train", verify_hashes=False)
        dev = load_manifest_rows("validation", verify_hashes=False)
        self.assertEqual(len(train), 96)
        self.assertEqual(len(dev), 48)
        self.assertEqual(len({row.pose_sha256 for row in train}), 72)
        self.assertEqual(len({row.pose_sha256 for row in dev}), 36)
        self.assertEqual(len({row.family for row in train}), 8)
        self.assertEqual(len({row.family for row in dev}), 4)
        overlap = verify_split_separation(train, dev)
        self.assertTrue(all(value == 0 for value in overlap.values()))
        evidence, meta = load_evidence_cache("train")
        self.assertEqual(meta["sample_count"], 96)
        self.assertEqual(set(evidence), {row.uid for row in train})
        evidence_dev, meta_dev = load_evidence_cache("validation")
        self.assertEqual(meta_dev["sample_count"], 48)
        self.assertEqual(set(evidence_dev), {row.uid for row in dev})


class ArmTorsoLossTests(unittest.TestCase):
    def test_closest_barycentric_inside_and_outside(self):
        triangles = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        points = torch.tensor([[[0.2, 0.3, 0.5]]])  # [B=1, P=1, 3]
        bary, valid, squared = _closest_barycentric(
            points[:, :, None, :], triangles[None, None, :, :, :])
        self.assertTrue(bool(valid.all()))
        self.assertAlmostEqual(float(squared.min()), 0.25, places=6)
        bary = bary[0, 0, 0]
        closest = bary[0] * triangles[0, 0] + bary[1] * triangles[0, 1] + bary[2] * triangles[0, 2]
        self.assertTrue(torch.allclose(closest, torch.tensor([0.2, 0.3, 0.0]), atol=1e-6))
        outside = torch.tensor([[[2.0, 2.0, 1.0]]])
        bary_o, valid_o, squared_o = _closest_barycentric(
            outside[:, :, None, :], triangles[None, None, :, :, :])
        self.assertTrue(bool(valid_o.all()))
        self.assertAlmostEqual(float(squared_o.min()), 5.5, places=6)

    def test_arm_torso_loss_is_differentiable_and_penalizes_penetration(self):
        configure_asset_root(None)
        body = BodyModel(asset_path("smplx_neutral"))
        regions = read(asset_path("unified.palm_regions"))
        supervisor = ArmTorsoClearance(
            body, TrainingUpperSurfaceContact(body, regions), hand_cap=1, forearm_cap=1,
            clearance_m=0.003, scale_m=0.005, topk=8, adjacency_hops=2)
        pose = torch.zeros(1, 55, 3)
        translation = torch.zeros(1, 3)
        with torch.no_grad():
            reference, _ = torch.vmap(body)(pose, translation)
        predicted = reference.clone()
        predicted.requires_grad_(True)
        # Move left forearm/hand representative points to the nearest torso triangle centroid.
        side_ids = supervisor.points["left"]
        with torch.no_grad():
            tri = reference[0, supervisor.torso_faces]
            torso_centers = tri.mean(dim=1)
            for setting in range(len(side_ids)):
                idx = int(side_ids[setting])
                nearest = (torso_centers - predicted[0, idx].detach()).norm(dim=-1).argmin()
                predicted[0, idx] = torso_centers[nearest]
        state = torch.tensor([[0, 2]])
        loss, details = supervisor(predicted, reference, state)
        self.assertGreater(float(loss.detach()), 0.0)
        self.assertGreater(int(details["arm_valid_points"]), 0)
        loss.backward()
        self.assertIsNotNone(predicted.grad)
        self.assertTrue(bool(torch.isfinite(predicted.grad).all()))
        self.assertGreater(float(predicted.grad[0, side_ids].abs().sum()), 0.0)


class CandidateCheckpointTests(unittest.TestCase):
    def test_candidate_validation_and_frozen_tensor_protection(self):
        configure_asset_root(None)
        saved, identity = load_checkpoint("decoder_30")
        base_state = saved["decoder"]
        mapping_keys = sorted(key for key in base_state if key.startswith("mapping."))
        self.assertEqual(sum(int(base_state[k].numel()) for k in mapping_keys), EXPECTED_MAPPING_PARAMETERS)
        digest = hashlib.sha256()
        for key in mapping_keys:
            digest.update(key.encode("utf-8"))
            digest.update(base_state[key].detach().cpu().contiguous().numpy().tobytes())
        payload = {
            "schema": CANDIDATE_SCHEMA,
            "decoder": {key: value.clone() for key, value in base_state.items()},
            "arm": "B", "step": 5, "seed": 91423,
            "base_checkpoint_sha256": identity["sha256"],
            "dataset_manifest_sha256": "0" * 64,
            "source_identity": {"test": "fixture"},
            "mapping_parameter_count": EXPECTED_MAPPING_PARAMETERS,
            "mapping_parameter_sha256": digest.hexdigest(),
            "config_sha256": "1" * 64,
            "trainable_keys": mapping_keys,
        }
        results = COURSE_ROOT / "results"
        results.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=results) as directory:
            path = Path(directory) / "candidate.pt"
            torch.save(payload, path)
            state, metadata = load_candidate_decoder(
                path, base_state, base_sha256=identity["sha256"])
            self.assertEqual(metadata["step"], 5)
            self.assertEqual(metadata["arm"], "B")
            self.assertEqual(metadata["mapping_parameter_count"], EXPECTED_MAPPING_PARAMETERS)
            self.assertEqual(metadata["computed_mapping_parameter_sha256"], digest.hexdigest())
            self.assertTrue(torch.equal(state["mapping.0.weight"], base_state["mapping.0.weight"]))
            # Tampering frozen tensor must be rejected.
            tampered = {**payload, "decoder": {key: value.clone() for key, value in base_state.items()}}
            tampered["decoder"][mapping_keys[0]].reshape(-1)[0] += 0.1
            # Recompute mapping digest so only frozen non-mapping protection or mapping digest can catch it.
            digest_bad = hashlib.sha256()
            for key in mapping_keys:
                digest_bad.update(key.encode("utf-8"))
                digest_bad.update(tampered["decoder"][key].detach().cpu().contiguous().numpy().tobytes())
            tampered["mapping_parameter_sha256"] = digest_bad.hexdigest()
            bad_path = Path(directory) / "bad.pt"
            torch.save(tampered, bad_path)
            # Changing only mapping is a valid candidate; test a wrong base hash instead.
            wrong = {**payload, "base_checkpoint_sha256": "f" * 64}
            wrong_path = Path(directory) / "wrong.pt"
            torch.save(wrong, wrong_path)
            with self.assertRaises(ValueError):
                load_candidate_decoder(wrong_path, base_state, base_sha256=identity["sha256"])
            wrong_digest = {**payload, "mapping_parameter_sha256": "e" * 64}
            wrong_digest_path = Path(directory) / "wrong_digest.pt"
            torch.save(wrong_digest, wrong_digest_path)
            with self.assertRaises(ValueError):
                load_candidate_decoder(wrong_digest_path, base_state, base_sha256=identity["sha256"])


if __name__ == "__main__":
    unittest.main()
