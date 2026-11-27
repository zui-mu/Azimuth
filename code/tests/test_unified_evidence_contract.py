"""Contract tests using synthetic RGB and tensor evidence without model weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image
import torch

from unified_v1 import UnifiedV1, evidence_fingerprint, load_evidence_cache, save_evidence_cache, validate_evidence

CAD_PATH = Path(__file__).resolve().parents[2] / "model" / "chair.json"
READY_FINGERPRINT = "a" * 64


def _evidence():
    return {
        "foot_xyz_m": torch.zeros(4, 3),
        "foot_valid": torch.ones(4, dtype=torch.bool),
        "foot_confidence": torch.full((4,), .8),
        "hand_xyz_m": torch.zeros(2, 4, 3),
        "hand_valid": torch.ones(2, 4, dtype=torch.bool),
        "hand_confidence": torch.full((2, 4), .8),
        "palm_normal": torch.tensor([[0., 0., 1.], [0., 0., 1.]]),
        "palm_normal_valid": torch.ones(2, dtype=torch.bool),
        "palm_normal_confidence": torch.full((2,), .8),
        "pelvis_z_m": torch.tensor(.6),
        "pelvis_valid": torch.tensor(True),
        "pelvis_confidence": torch.tensor(.8),
    }


def _registered_triplet(directory):
    views = directory / "views"
    images = views / "images"
    images.mkdir(parents=True)
    cameras = []
    for i, name in enumerate(("a", "b", "c")):
        image = f"images/{name}.png"
        Image.new("RGB", (16, 12), (i * 20, 50, 100)).save(views / image)
        cameras.append(dict(id=name, image=image, width=16, height=12,
                            K=[[18, 0, 8], [0, 18, 6], [0, 0, 1]],
                            R=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                            t=[i * .1, 0, 2], distortion=[0] * 5))
    (views / "cameras.json").write_text(json.dumps(cameras), encoding="utf-8")
    furniture = directory / "chair.json"
    furniture.write_bytes(CAD_PATH.read_bytes())
    return views, furniture


class EvidenceContractTests(unittest.TestCase):
    def test_legacy_evidence_is_rejected_with_replay_guidance(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "legacy.pt"
            torch.save({"evidence": {"sample": _evidence()}}, cache)

            with self.assertRaisesRegex(ValueError, "omit --cache"):
                load_evidence_cache(cache, "sample")

    def test_wrong_cache_key_fails_with_actionable_error(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "keyed.pt"
            save_evidence_cache(cache, _evidence(), READY_FINGERPRINT, "sample")

            with self.assertRaisesRegex(ValueError, "no entry.*different-case"):
                load_evidence_cache(cache, "different-case")

    def test_cache_round_trips_tensor_bytes_and_source(self):
        evidence = _evidence()
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "evidence.pt"
            save_evidence_cache(cache, evidence, READY_FINGERPRINT, "sample")
            restored = load_evidence_cache(cache, "sample", expected_fingerprint=READY_FINGERPRINT)
            self.assertEqual(set(restored), set(evidence))
            self.assertTrue(all(torch.equal(restored[key], value) for key, value in evidence.items()))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_evidence_cache(cache, "sample", expected_fingerprint="b" * 64)
            with self.assertRaises(FileExistsError):
                save_evidence_cache(cache, evidence, READY_FINGERPRINT)

    def test_multicase_cache_needs_an_explicit_key(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "evidence.pt"
            save_evidence_cache(cache, _evidence(), READY_FINGERPRINT, "first")
            payload = torch.load(cache, weights_only=True)
            payload["entries"]["second"] = {**payload["entries"]["first"], "source_fingerprint": "b" * 64}
            torch.save(payload, cache)

            with self.assertRaisesRegex(ValueError, "requires --cache-key"):
                load_evidence_cache(cache)
            second = load_evidence_cache(cache, "second", expected_fingerprint="b" * 64)
            self.assertEqual(second.cache_key, "second")

    def test_loader_rejects_malformed_evidence_even_with_valid_source_metadata(self):
        with TemporaryDirectory() as directory:
            cache = Path(directory) / "evidence.pt"
            save_evidence_cache(cache, _evidence(), READY_FINGERPRINT)
            payload = torch.load(cache, weights_only=True)
            payload["entries"][None]["evidence"]["foot_valid"] = torch.ones(4)
            torch.save(payload, cache)

            with self.assertRaisesRegex(ValueError, "foot_valid"):
                load_evidence_cache(cache, expected_fingerprint=READY_FINGERPRINT)

    def test_file_prediction_rejects_unbound_and_reordered_evidence(self):
        model = object.__new__(UnifiedV1)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            views, furniture = _registered_triplet(directory)
            cache = directory / "bound.pt"
            fingerprint = evidence_fingerprint(views, furniture)
            save_evidence_cache(cache, _evidence(), fingerprint)
            loaded = load_evidence_cache(cache)

            with self.assertRaisesRegex(ValueError, "load_evidence_cache"):
                model.predict(views, furniture, evidence=dict(loaded))
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                model.predict(views, furniture, camera_ids=("b", "a", "c"), evidence=loaded)

    def test_fingerprint_changes_for_each_bound_source_input(self):
        with TemporaryDirectory() as directory:
            views, furniture = _registered_triplet(Path(directory))
            baseline = evidence_fingerprint(views, furniture)
            self.assertEqual(evidence_fingerprint(views, furniture, ("a", "b", "c")), baseline)
            self.assertNotEqual(evidence_fingerprint(views, furniture, ("b", "a", "c")), baseline)

            updated = views / "images/a.png"
            original = updated.read_bytes()
            Image.new("RGB", (16, 12), (1, 50, 100)).save(updated)
            self.assertNotEqual(evidence_fingerprint(views, furniture), baseline)
            updated.write_bytes(original)

            updated = views / "cameras.json"
            original = updated.read_text(encoding="utf-8")
            cameras = json.loads(original)
            cameras[0]["t"][0] = .02
            updated.write_text(json.dumps(cameras), encoding="utf-8")
            self.assertNotEqual(evidence_fingerprint(views, furniture), baseline)
            updated.write_text(original, encoding="utf-8")

            updated = views / "registration.json"
            updated.write_text(json.dumps(dict(
                furniture=None,
                world_from_furniture=[[1, 0, 0, .1], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
            )), encoding="utf-8")
            self.assertNotEqual(evidence_fingerprint(views, furniture), baseline)
            updated.unlink()

            cad = json.loads(furniture.read_text(encoding="utf-8"))
            cad["floor_z"] -= .01
            furniture.write_text(json.dumps(cad), encoding="utf-8")
            self.assertNotEqual(evidence_fingerprint(views, furniture), baseline)

    def test_rejects_invalid_field_shape_dtype_values_and_mask(self):
        for key, value in (
            ("manual_annotation", torch.tensor(0.)),
            ("foot_xyz_m", torch.zeros(1, 4, 3)),
            ("hand_xyz_m", torch.zeros(2, 4, 3, dtype=torch.float64)),
            ("hand_valid", torch.ones(2, 4)),
            ("foot_confidence", torch.full((4,), 1.01)),
            ("palm_normal", torch.full((2, 3), torch.inf)),
            ("pelvis_z_m", torch.tensor(torch.nan)),
            ("pelvis_valid", torch.tensor(False)),
        ):
            with self.subTest(field=key), self.assertRaises(ValueError):
                validate_evidence({**_evidence(), key: value})
        evidence = _evidence()
        del evidence["foot_confidence"]
        with self.assertRaises(ValueError):
            validate_evidence(evidence)

    def test_malformed_registration_fails_as_invalid_input(self):
        with TemporaryDirectory() as directory:
            views, furniture = _registered_triplet(Path(directory))
            (views / "registration.json").write_text(
                '{"furniture": null, "world_from_furniture": [1]}', encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "registration"):
                evidence_fingerprint(views, furniture)

    def test_structurally_valid_tensor_edit_is_detected_at_public_prediction(self):
        model = object.__new__(UnifiedV1)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            views, furniture = _registered_triplet(directory)
            cache = directory / "bound.pt"
            save_evidence_cache(cache, _evidence(), evidence_fingerprint(views, furniture))
            loaded = load_evidence_cache(cache)
            loaded["foot_xyz_m"][0, 0] = .01

            with self.assertRaisesRegex(ValueError, "payload SHA-256"):
                model.predict(views, furniture, evidence=loaded)
