import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
PY = sys.executable
_SAVED_SYS_PATH = None
_SAVED_AZIMUTH_MODULES = None
_G = {}


def setUpModule():
    global _SAVED_SYS_PATH, _SAVED_AZIMUTH_MODULES
    _SAVED_SYS_PATH = sys.path[:]
    _SAVED_AZIMUTH_MODULES = {k: v for k, v in sys.modules.items() if k == "azimuth" or k.startswith("azimuth.")}
    for key in list(_SAVED_AZIMUTH_MODULES):
        sys.modules.pop(key, None)
    sys.path.insert(0, str(ROOT / "src"))
    from azimuth.camera.calibration import (
        CalibratedImage, CalibratedViewSet, load_calibrated_view_set, load_camera_records,
        validate_calibrated_images_bindings, validate_expanded_camera_view_set,
    )
    from azimuth.camera.crop import crop_for_camera
    from azimuth.camera.io import load_case_cameras, load_case_camera_bundle
    from azimuth.perception.images import frames, observations
    from azimuth.pipeline.expanded_inference import encode_tokens, predict_case, run_expanded
    _G.update({
        "CalibratedImage": CalibratedImage, "CalibratedViewSet": CalibratedViewSet,
        "load_calibrated_view_set": load_calibrated_view_set, "load_camera_records": load_camera_records,
        "validate_calibrated_images_bindings": validate_calibrated_images_bindings,
        "validate_expanded_camera_view_set": validate_expanded_camera_view_set,
        "crop_for_camera": crop_for_camera, "load_case_cameras": load_case_cameras,
        "load_case_camera_bundle": load_case_camera_bundle, "frames": frames, "observations": observations,
        "encode_tokens": encode_tokens, "predict_case": predict_case, "run_expanded": run_expanded,
    })


def tearDownModule():
    if _SAVED_AZIMUTH_MODULES is not None:
        for key in [k for k in list(sys.modules) if k == "azimuth" or k.startswith("azimuth.")]:
            sys.modules.pop(key, None)
        sys.modules.update(_SAVED_AZIMUTH_MODULES)
    if _SAVED_SYS_PATH is not None:
        sys.path[:] = _SAVED_SYS_PATH


def make_png(path, width=64, height=48, color=(10, 20, 30), fmt="PNG"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color).save(path, format=fmt)


def record(camera_id, image="images/cam.png", width=64, height=48, **extra):
    item = {
        "id": camera_id, "image": image, "width": width, "height": height,
        "K": [[50.0, 0.0, 32.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]],
        "R": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        "t": [0.0, 0.0, 2.0], "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    item.update(extra)
    return item


class CameraIdentityBindingR4B61Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r4b61_identity_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _case(self, name, ids, *, image_subdir="images", missing_distortion=False,
              missing_input_frame=False, extra_metadata=False, order=None):
        ids = list(ids if order is None else order)
        case = self.tmp / name
        (case / image_subdir).mkdir(parents=True, exist_ok=True)
        records = []
        for idx, camera_id in enumerate(ids):
            image = f"{image_subdir}/{camera_id}.png"
            make_png(case / image, color=(idx * 31 % 255, idx * 17 % 255, idx * 7 % 255))
            rec = record(camera_id, image=image)
            if missing_distortion:
                rec.pop("distortion")
            if missing_input_frame:
                rec.pop("input_frame", None)
            if extra_metadata:
                rec["capture"] = {"split": "test", "index": idx}
            records.append(rec)
        (case / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
        return case, records

    def _bundle(self, name="case"):
        case, records = self._case(name, ["cam_c", "cam_a", "cam_b"], image_subdir="nested/views")
        bundle = _G["load_case_camera_bundle"](case)
        return case, records, bundle

    def _read_count(self, fn):
        actual = Path.read_bytes
        reads = []
        def proxy(path):
            reads.append(str(path.resolve()))
            return actual(path)
        with mock.patch.object(Path, "read_bytes", new=proxy):
            result = fn()
        return result, reads

    def test_positive_original_historical_eight_cases(self):
        G = _G
        root = Path(os.environ.get(
            "AZIMUTH_PORTABLE_CASES_DIR",
            ROOT / "outputs/local_audit/architecture-r3d-20261216T121702Z/portable_inputs/cases"))
        if not root.is_dir():
            self.skipTest("local historical portable cases unavailable")
        cases = sorted(path for path in root.iterdir() if path.is_dir())
        self.assertEqual(len(cases), 8)
        for case in cases:
            with self.subTest(case=case.name):
                bundle = G["load_case_camera_bundle"](case)
                records = bundle.to_records()
                self.assertEqual(len(bundle), 3)
                self.assertEqual(len(G["validate_calibrated_images_bindings"](case, records, bundle)), 3)
                self.assertEqual(tuple(G["frames"](case, records, images=bundle).shape), (3, 3, 144, 192))
                self.assertEqual(tuple(G["observations"](case, records, images=bundle)[0].shape), (3, 3, 144, 192))

    def test_positive_legacy_missing_fields_nested_deepcopy_and_internal_reuse(self):
        G = _G
        case, records = self._case(
            "legacy", ["cam_c", "cam_a", "cam_b"], image_subdir="nested/views",
            missing_distortion=True, missing_input_frame=True, extra_metadata=True)
        loaded = G["load_case_cameras"](case)
        self.assertEqual([item["id"] for item in loaded], ["cam_a", "cam_b", "cam_c"])
        self.assertTrue(all("distortion" not in item for item in loaded))
        self.assertTrue(all("input_frame" not in item for item in loaded))
        self.assertTrue(all("capture" in item for item in loaded))

        bundle = G["load_case_camera_bundle"](case)
        self.assertIsInstance(bundle, G["CalibratedViewSet"])
        self.assertEqual(len(bundle), 3)
        self.assertEqual([item.camera_id for item in bundle.views], ["cam_a", "cam_b", "cam_c"])
        self.assertTrue(all(isinstance(item, G["CalibratedImage"]) for item in bundle))
        self.assertTrue(all(item.input_frame == "furniture" for item in bundle.views))
        self.assertTrue(all(item.distortion == (0.0, 0.0, 0.0, 0.0, 0.0) for item in bundle.views))
        self.assertEqual([item["id"] for item in bundle.to_records()], ["cam_a", "cam_b", "cam_c"])

        original_records = bundle.to_records()
        self.assertEqual(len(G["validate_calibrated_images_bindings"](case, original_records, bundle)), 3)
        frames_with_views = G["frames"](case, original_records, images=bundle)
        obs_with_views = G["observations"](case, original_records, images=bundle)
        frames_direct = G["frames"](case, original_records)
        obs_direct = G["observations"](case, original_records)
        self.assertTrue(torch.equal(frames_with_views, frames_direct))
        for left, right in zip(obs_with_views, obs_direct):
            self.assertTrue(torch.equal(left, right))
        self.assertEqual(tuple(frames_with_views.shape), (3, 3, 144, 192))

        # A deep copy with the same normalized calibration is equivalent.
        deep = copy.deepcopy(original_records)
        self.assertEqual(len(G["validate_calibrated_images_bindings"](case, deep, bundle)), 3)
        self.assertTrue(torch.equal(G["frames"](case, deep, images=bundle), frames_with_views))

        # Missing distortion and explicit zero distortion normalize to the same identity.
        explicit = copy.deepcopy(original_records)
        for item in explicit:
            item.setdefault("distortion", [0.0, 0.0, 0.0, 0.0, 0.0])
            item.setdefault("input_frame", "furniture")
        self.assertEqual(len(G["validate_calibrated_images_bindings"](case, explicit, bundle)), 3)

        # A returned record copy is not a retained mutable reference to the snapshot.
        returned = bundle.to_records()
        returned[0]["K"][0][0] += 1.0
        self.assertEqual(len(G["validate_calibrated_images_bindings"](case, original_records, bundle)), 3)
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](case, returned, bundle)
        with self.assertRaises((AttributeError, TypeError)):
            bundle.views[0].K = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def test_positive_internal_binding_reads_each_image_once_and_reuses_views(self):
        G = _G
        case, _ = self._case("reads", ["cam_a", "cam_b", "cam_c"])
        bundle, reads = self._read_count(lambda: G["load_case_camera_bundle"](case))
        self.assertEqual(len(reads), 3)
        self.assertTrue(all(Path(path).is_relative_to(case.resolve()) for path in reads))
        records = bundle.to_records()
        read_again = []
        actual = Path.read_bytes
        def proxy(path):
            read_again.append(str(path.resolve()))
            return actual(path)
        with mock.patch.object(Path, "read_bytes", new=proxy):
            frames_out = G["frames"](case, records, images=bundle)
            obs_out = G["observations"](case, records, images=bundle)
            G["validate_calibrated_images_bindings"](case, records, bundle)
        self.assertEqual(read_again, [])
        self.assertEqual(tuple(frames_out.shape), (3, 3, 144, 192))
        self.assertEqual(tuple(obs_out[1].shape), (3, 3, 144, 192))

    def test_positive_generic_multi_view_reorder_subset_new_set_identity(self):
        G = _G
        ids = ["view_d", "view_b", "view_a", "view_c"]
        case, _ = self._case("generic", ids, image_subdir="views")
        records = G["load_camera_records"](case, strict=False)
        self.assertEqual([item["id"] for item in records], ids)
        bundle = G["load_calibrated_view_set"](case, records)
        self.assertEqual(len(bundle), 4)
        self.assertEqual(tuple(G["frames"](case, records, images=bundle).shape), (4, 3, 144, 192))
        self.assertEqual(tuple(G["observations"](case, records, images=bundle)[0].shape), (4, 3, 144, 192))
        self.assertEqual(len(G["validate_calibrated_images_bindings"](case, records, bundle)), 4)
        reordered = [records[3], records[0], records[2], records[1]]
        reordered_bundle = G["load_calibrated_view_set"](case, reordered)
        self.assertNotEqual(reordered_bundle.identity_sha256, bundle.identity_sha256)
        self.assertEqual(tuple(G["frames"](case, reordered, images=reordered_bundle).shape), (4, 3, 144, 192))
        subset = [records[2], records[0]]
        subset_bundle = G["load_calibrated_view_set"](case, subset)
        self.assertNotEqual(subset_bundle.identity_sha256, bundle.identity_sha256)
        self.assertEqual(tuple(G["frames"](case, subset, images=subset_bundle).shape), (2, 3, 144, 192))
        self.assertEqual(tuple(G["observations"](case, subset, images=subset_bundle)[0].shape), (2, 3, 144, 192))
        with self.assertRaises(ValueError):
            G["validate_expanded_camera_view_set"](case, subset, subset_bundle)

    def test_positive_legal_reload_recalibration_and_explicit_new_identity(self):
        G = _G
        case, _ = self._case("rebind", ["cam_a", "cam_b", "cam_c"])
        old_bundle = G["load_case_camera_bundle"](case)
        old_records = old_bundle.to_records()
        temp = self.tmp / "rebind_copy"
        shutil.copytree(case, temp)
        old_bundle_same_root = G["load_case_camera_bundle"](temp)
        old_records_same_root = old_bundle_same_root.to_records()
        raw = json.loads((temp / "cameras.json").read_text(encoding="utf-8"))
        raw[0]["K"][0][0] *= 1.02
        raw[0]["K"][1][1] *= 1.02
        raw[0]["id"] = "cam_a_recalibrated"
        (temp / "cameras.json").write_text(json.dumps(raw), encoding="utf-8")
        new_bundle = G["load_case_camera_bundle"](temp)
        new_records = new_bundle.to_records()
        self.assertNotEqual(new_bundle.identity_sha256, old_bundle_same_root.identity_sha256)
        self.assertEqual(len(G["validate_calibrated_images_bindings"](temp, new_records, new_bundle)), 3)
        self.assertEqual(tuple(G["frames"](temp, new_records, images=new_bundle).shape), (3, 3, 144, 192))
        self.assertEqual(tuple(G["observations"](temp, new_records, images=new_bundle)[0].shape), (3, 3, 144, 192))
        # Old snapshot and new records cannot be mixed, including on the same case root.
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](temp, new_records, old_bundle_same_root)
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](temp, old_records_same_root, new_bundle)
        self.assertEqual(len(G["validate_calibrated_images_bindings"](case, old_records, old_bundle)), 3)

    def test_negative_joint_identity_mutations_and_old_new_or_cross_case_mix(self):
        G = _G
        case, _ = self._case("mutations", ["cam_a", "cam_b", "cam_c"], extra_metadata=True)
        bundle = G["load_case_camera_bundle"](case)
        records = bundle.to_records()
        other_case, _ = self._case("other_case", ["cam_a", "cam_b", "cam_c"])
        other_bundle = G["load_case_camera_bundle"](other_case)
        old_bundle = bundle

        def mutate_id(items):
            items[0]["id"] = "renamed"

        def mutate_k(items):
            items[0]["K"][0][0] += 1.0

        def mutate_r(items):
            items[0]["R"][0][1] = 0.001

        def mutate_t(items):
            items[0]["t"][0] += 0.01

        def mutate_distortion(items):
            items[0]["distortion"][0] = 0.1

        def mutate_frame(items):
            items[0]["input_frame"] = "world"

        def mutate_nested(items):
            items[1]["K"][1][1] += 1.0

        def mutate_image(items):
            items[0]["image"] = items[1]["image"]

        def mutate_extra(items):
            items[0]["capture"]["index"] += 1

        mutations = [("id", mutate_id), ("K", mutate_k), ("R", mutate_r), ("t", mutate_t),
                     ("distortion", mutate_distortion), ("input_frame", mutate_frame),
                     ("nested_array", mutate_nested), ("image_ref", mutate_image),
                     ("extra_metadata", mutate_extra)]
        for label, mutate in mutations:
            with self.subTest(mutation=label):
                changed = copy.deepcopy(records)
                mutate(changed)
                reads = []
                actual = Path.read_bytes
                def proxy(path):
                    reads.append(str(path.resolve()))
                    return actual(path)
                with mock.patch.object(Path, "read_bytes", new=proxy):
                    with self.assertRaises(ValueError):
                        G["validate_calibrated_images_bindings"](case, changed, bundle)
                    with self.assertRaises(ValueError):
                        G["frames"](case, changed, images=bundle)
                    with self.assertRaises(ValueError):
                        G["observations"](case, changed, images=bundle)
                self.assertEqual(reads, [], f"mutation {label} read image files before rejection")
        # Old/new calibration mix and cross-case view set mix.
        reordered = [copy.deepcopy(records[2]), copy.deepcopy(records[0]), copy.deepcopy(records[1])]
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](case, reordered, bundle)
        with self.assertRaises(ValueError):
            G["frames"](case, reordered, images=bundle)
        with self.assertRaises(ValueError):
            G["observations"](case, reordered, images=bundle)
        swapped = copy.deepcopy(records)
        swapped[0]["image"], swapped[1]["image"] = swapped[1]["image"], swapped[0]["image"]
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](case, swapped, bundle)
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](other_case, records, bundle)
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](case, records, other_bundle)
        with self.assertRaises(ValueError):
            G["frames"](case, records, images=other_bundle)
        with self.assertRaises(ValueError):
            G["validate_expanded_camera_view_set"](other_case, records, old_bundle)
        # Arbitrary tuple/list injection is rejected; loader-issued set only.
        with self.assertRaises(ValueError):
            G["validate_calibrated_images_bindings"](case, records, tuple(bundle.views))
        with self.assertRaises(ValueError):
            G["frames"](case, records, images=list(bundle.views))

    def test_negative_forged_content_and_untrusted_objects_rejected(self):
        G = _G
        case, _ = self._case("forged", ["cam_a", "cam_b", "cam_c"])
        bundle = G["load_case_camera_bundle"](case)
        view = bundle.views[0]
        fake_rgb = b"\x01" * len(view.rgb_bytes)
        with self.assertRaises(ValueError):
            G["CalibratedImage"](
                path=view.path, relative_path=view.relative_path, width=view.width, height=view.height,
                format="PNG", rgb_bytes=fake_rgb, file_sha256="0" * 64,
                rgb_sha256=__import__("hashlib").sha256(fake_rgb).hexdigest(),
                camera_id=view.camera_id, case_root=view.case_root, K=view.K, R=view.R, t=view.t,
                distortion=view.distortion, input_frame=view.input_frame,
                has_distortion=view.has_distortion, has_input_frame=view.has_input_frame,
                extra_json=view.extra_json, calibration_sha256=view.calibration_sha256,
                identity_sha256=view.identity_sha256)
        with self.assertRaises(ValueError):
            G["CalibratedViewSet"](case_root=view.case_root, views=(view,),
                                   identity_sha256=bundle.identity_sha256)
        fake_bundle = type("FakeBundle", (object,), {
            "case_root": bundle.case_root, "views": bundle.views,
            "identity_sha256": bundle.identity_sha256, "to_records": lambda self: bundle.to_records(),
        })()
        records = bundle.to_records()
        for fn in (
            lambda: G["validate_calibrated_images_bindings"](case, records, fake_bundle),
            lambda: G["frames"](case, records, images=fake_bundle),
            lambda: G["observations"](case, records, images=fake_bundle),
        ):
            with self.assertRaises(ValueError):
                fn()

    def _spy_refiner(self):
        calls = []
        class Spy:
            def __getattr__(self, name):
                calls.append(name)
                raise AssertionError(f"refiner attribute {name} accessed before validation")
        return Spy(), calls

    def test_negative_expanded_set_errors_and_zero_consumer_calls(self):
        G = _G
        case, _ = self._case("expanded", ["cam_a", "cam_b", "cam_c"])
        records = G["load_case_cameras"](case)
        validate = G["validate_expanded_camera_view_set"]

        def invalid_generic(ids, *, frame_world=False, reorder=None, count=None):
            subset = [copy.deepcopy(item) for item in records if item["id"] in ids]
            if reorder is not None:
                by_id = {item["id"]: item for item in subset}
                subset = [copy.deepcopy(by_id[cid]) for cid in reorder]
            if frame_world:
                subset[0]["input_frame"] = "world"
            bundle = G["load_calibrated_view_set"](case, subset)
            return subset, bundle

        scenarios = {}
        scenarios["two_cameras"] = invalid_generic(["cam_a", "cam_b"])
        scenarios["world_frame"] = invalid_generic(["cam_a", "cam_b", "cam_c"], frame_world=True)
        scenarios["reordered"] = invalid_generic(["cam_a", "cam_b", "cam_c"], reorder=["cam_c", "cam_a", "cam_b"])
        for label, (bad_records, bad_bundle) in scenarios.items():
            with self.subTest(scenario=label):
                self.assertIsInstance(bad_bundle, G["CalibratedViewSet"])
                with self.assertRaises(ValueError):
                    validate(case, bad_records, bad_bundle)
                spy, calls = self._spy_refiner()
                out = self.tmp / f"out_{label}"
                with self.assertRaises(ValueError):
                    G["predict_case"](spy, case, out, "unused", case_bundle=bad_bundle)
                self.assertEqual(calls, [])
                self.assertFalse(out.exists())
                with self.assertRaises(ValueError):
                    G["encode_tokens"](None, case, bad_records, "unused", images=bad_bundle)
                # tuple/list case_bundle is never accepted.
                with self.assertRaises(ValueError):
                    G["predict_case"](spy, case, out, "unused", case_bundle=(bad_records, bad_bundle))
                self.assertEqual(calls, [])
                self.assertFalse(out.exists())

        # Raw disk cases with wrong camera count / duplicate IDs / duplicate images / world frame.
        def write_raw(name, records_payload, image_ids):
            raw = self.tmp / name
            (raw / "images").mkdir(parents=True, exist_ok=True)
            for cid in image_ids:
                make_png(raw / "images" / f"{cid}.png")
            (raw / "cameras.json").write_text(json.dumps(records_payload), encoding="utf-8")
            return raw
        two_case = write_raw("raw_two", [record("a", "images/a.png"), record("b", "images/b.png")], ["a", "b"])
        four_case = write_raw("raw_four", [record(cid, f"images/{cid}.png") for cid in "abcd"], list("abcd"))
        dup_id_case = write_raw("raw_dup_id", [record("a", "images/a.png"), record("a", "images/b.png"), record("c", "images/c.png")], list("abc"))
        dup_img_case = write_raw("raw_dup_img", [record("a", "images/a.png"), record("b", "images/a.png"), record("c", "images/a.png")], ["a"])
        world_case = write_raw("raw_world", [record("a", "images/a.png", input_frame="world"), record("b", "images/b.png"), record("c", "images/c.png")], list("abc"))
        for label, bad_case in [("two_raw", two_case), ("four_raw", four_case), ("dup_id", dup_id_case),
                                 ("dup_img", dup_img_case), ("world_raw", world_case)]:
            with self.subTest(raw_case=label):
                with self.assertRaises(ValueError):
                    G["load_case_cameras"](bad_case)
                out = self.tmp / f"raw_out_{label}"
                with self.assertRaises(ValueError):
                    G["run_expanded"](bad_case, out, self.tmp / "empty_assets")
                self.assertFalse(out.exists())

        # Mixed view sets: a bundle from another case cannot be consumed as this case.
        other_case, _ = self._case("expanded_other", ["cam_a", "cam_b", "cam_c"])
        other_bundle = G["load_case_camera_bundle"](other_case)
        with self.assertRaises(ValueError):
            validate(case, records, other_bundle)
        with self.assertRaises(ValueError):
            G["predict_case"](self._spy_refiner()[0], case, self.tmp / "mixed_out", "unused", case_bundle=other_bundle)
        self.assertFalse((self.tmp / "mixed_out").exists())
        # Public generic loader accepts legal non-three-view input.
        generic_three = G["load_calibrated_view_set"](case, records[:2])
        self.assertEqual(len(generic_three), 2)
        self.assertEqual(tuple(G["frames"](case, records[:2], images=generic_three).shape), (2, 3, 144, 192))
        self.assertEqual(tuple(G["observations"](case, records[:2], images=generic_three)[0].shape), (2, 3, 144, 192))

        # CLI and legacy wrapper reject an invalid expanded set before asset loading/output.
        empty = self.tmp / "empty_assets"; empty.mkdir()
        env = os.environ.copy(); env["PYTHONPATH"] = str(ROOT / "src"); env["PYTHONUTF8"] = "1"
        cli_out = self.tmp / "cli_out"; legacy_out = self.tmp / "legacy_out"
        cli = subprocess.run([
            PY, "-B", "-X", "utf8", "-m", "azimuth.cli.expanded", "--case", str(two_case),
            "--destination", str(cli_out), "--asset-root", str(empty), "--project-root", str(self.tmp),
        ], cwd=str(self.tmp), env=env, capture_output=True, text=True)
        env_legacy = env.copy(); env_legacy.pop("PYTHONPATH", None)
        legacy = subprocess.run([
            PY, "-B", "-X", "utf8", str(ROOT / "legacy/expanded/predict.py"), "--case", str(two_case),
            "--destination", str(legacy_out), "--asset-root", str(empty), "--project-root", str(self.tmp),
        ], cwd=str(self.tmp), env=env_legacy, capture_output=True, text=True)
        self.assertNotEqual(cli.returncode, 0)
        self.assertNotIn("runtime asset missing", cli.stderr.lower())
        self.assertFalse(cli_out.exists())
        self.assertNotEqual(legacy.returncode, 0)
        self.assertNotIn("runtime asset missing", legacy.stderr.lower())
        self.assertFalse(legacy_out.exists())


if __name__ == "__main__":
    unittest.main()
