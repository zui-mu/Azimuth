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
        CalibratedImage, load_calibrated_images, load_camera_records,
        validate_calibrated_image, validate_calibrated_images_bindings,
    )
    from azimuth.camera.crop import crop_for_camera
    from azimuth.camera.io import camera_vector, load_case_cameras, load_case_camera_bundle
    from azimuth.perception.images import frames, image_tensor, normalize, observations
    from azimuth.pipeline.expanded_inference import predict_case
    _G.update({
        "CalibratedImage": CalibratedImage, "load_calibrated_images": load_calibrated_images,
        "load_camera_records": load_camera_records, "validate_calibrated_image": validate_calibrated_image,
        "validate_calibrated_images_bindings": validate_calibrated_images_bindings,
        "crop_for_camera": crop_for_camera, "camera_vector": camera_vector,
        "load_case_cameras": load_case_cameras, "load_case_camera_bundle": load_case_camera_bundle,
        "frames": frames, "image_tensor": image_tensor, "normalize": normalize,
        "observations": observations, "predict_case": predict_case,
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


class CameraImageBoundaryR4B5Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="az_r4b5_img_"))
        self._link_paths = []

    def tearDown(self):
        for path in reversed(self._link_paths):
            try:
                if path.is_dir() and not path.is_symlink():
                    os.rmdir(path)
                elif path.exists() or path.is_symlink():
                    path.unlink()
            except OSError:
                pass
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _case(self, name, records, setup_images=None):
        case = self.tmp / name
        (case / "images").mkdir(parents=True, exist_ok=True)
        if setup_images is not None:
            setup_images(case)
        (case / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
        return case

    def _valid_three_case(self, name="valid", image_subdir="images", missing_distortion=False):
        ids = ["cam_b", "cam_a", "cam_c"]
        records = []
        for idx, camera_id in enumerate(ids):
            image = f"{image_subdir}/{camera_id}.png" if image_subdir else f"{camera_id}.png"
            records.append(record(camera_id, image=image))
            if missing_distortion:
                records[-1].pop("distortion")
        def setup(case):
            for idx, camera_id in enumerate(ids):
                image = f"{image_subdir}/{camera_id}.png" if image_subdir else f"{camera_id}.png"
                make_png(case / image, color=(idx * 50 % 255, idx * 20 % 255, idx * 10 % 255))
        return self._case(name, records, setup), records

    def _outside_case(self, name="escape"):
        outside = self.tmp / f"{name}_outside"
        for idx in range(3):
            make_png(outside / f"ext_{idx}.png", color=(100 + idx, 2, 3))
        records = [record(f"cam_{idx}", f"../{outside.name}/ext_{idx}.png") for idx in range(3)]
        case = self._case(name, records)
        return case, records, outside

    def _assert_rejects_without_outside_read(self, fn, outside_files=()):
        outside_values = {os.path.normcase(str(Path(p).resolve())) for p in outside_files}
        opened, read_paths = [], []
        real_open, real_read = Image.open, Path.read_bytes
        def open_proxy(fp, *args, **kwargs):
            opened.append(os.path.normcase(str(Path(fp).resolve())) if isinstance(fp, (str, os.PathLike)) else None)
            return real_open(fp, *args, **kwargs)
        def read_proxy(path):
            read_paths.append(os.path.normcase(str(path.resolve())))
            return real_read(path)
        with mock.patch("PIL.Image.open", side_effect=open_proxy), mock.patch.object(Path, "read_bytes", new=read_proxy):
            with self.assertRaises(ValueError):
                fn()
        touched = set(read_paths) | {p for p in opened if p is not None}
        self.assertFalse(touched & outside_values, f"outside image was read/opened: {touched & outside_values}")

    def test_negative_relative_absolute_windows_unc_and_noncontract_paths(self):
        case, records, outside = self._outside_case("path_variants")
        variants = [
            "../path_variants_outside/ext_0.png",
            str((outside / "ext_0.png").resolve()),
            "C:\\Windows\\win.ini", "C:/Windows/win.ini", "C:outside.png",
            "\\\\server\\share\\outside.png", "//server/share/outside.png",
            "/outside.png", ".\\images\\cam.png", "images\\cam.png",
            "images//cam.png", "images/./cam.png", "images/../images/cam.png",
            "./images/cam.png", "", None,
        ]
        for variant in variants:
            with self.subTest(variant=variant):
                bad_records = [dict(records[0], image=variant)] + [dict(r) for r in records[1:]]
                (case / "cameras.json").write_text(json.dumps(bad_records), encoding="utf-8")
                self._assert_rejects_without_outside_read(
                    lambda: _G["load_case_cameras"](case), [outside / "ext_0.png"])
                self._assert_rejects_without_outside_read(
                    lambda: _G["load_camera_records"](case, strict=False), [outside / "ext_0.png"])
                self._assert_rejects_without_outside_read(
                    lambda: _G["frames"](case, bad_records), [outside / "ext_0.png"])
                self._assert_rejects_without_outside_read(
                    lambda: _G["observations"](case, bad_records), [outside / "ext_0.png"])
                self._assert_rejects_without_outside_read(
                    lambda: _G["validate_calibrated_image"](case, bad_records[0]), [outside / "ext_0.png"])
                self._assert_rejects_without_outside_read(
                    lambda: _G["load_camera_records"](case, strict=False, check_images=False),
                    [outside / "ext_0.png"])

    def test_negative_missing_format_corrupt_size_and_duplicate_bindings(self):
        G = _G
        def setup_missing(case):
            make_png(case / "images" / "b.png"); make_png(case / "images" / "c.png")
        missing_case = self._case("missing", [record("a", "images/missing.png"), record("b", "images/b.png"), record("c", "images/c.png")], setup_missing)
        for fn in (lambda: G["load_case_cameras"](missing_case), lambda: G["validate_calibrated_image"](missing_case, record("a", "images/missing.png"))):
            with self.assertRaises(ValueError):
                fn()

        def setup_jpeg(case):
            for cid in "abc": make_png(case / "images" / f"{cid}.png", fmt="JPEG")
        jpeg_case = self._case("jpeg", [record(cid, image=f"images/{cid}.png") for cid in "abc"], setup_jpeg)
        with self.assertRaises(ValueError):
            G["load_case_cameras"](jpeg_case)
        with self.assertRaises(ValueError):
            G["frames"](jpeg_case, [record(cid, image=f"images/{cid}.png") for cid in "abc"])

        def setup_corrupt(case):
            for cid in "abc": (case / "images" / f"{cid}.png").write_bytes(b"not-a-png")
        corrupt_case = self._case("corrupt", [record(cid, image=f"images/{cid}.png") for cid in "abc"], setup_corrupt)
        with self.assertRaises(ValueError):
            G["load_case_cameras"](corrupt_case)
        with self.assertRaises(ValueError):
            G["observations"](corrupt_case, [record(cid, image=f"images/{cid}.png") for cid in "abc"])

        def setup_small(case):
            for cid in "abc": make_png(case / "images" / f"{cid}.png", width=32, height=24)
        size_case = self._case("size", [record(cid, image=f"images/{cid}.png") for cid in "abc"], setup_small)
        with self.assertRaises(ValueError):
            G["load_case_cameras"](size_case)
        with self.assertRaises(ValueError):
            G["validate_calibrated_image"](size_case, record("a", "images/a.png"))

        def setup_abc(case):
            for cid in "abc": make_png(case / "images" / f"{cid}.png")
        dup_ids = self._case("dup_ids", [record("dup", "images/a.png"), record("dup", "images/b.png"), record("c", "images/c.png")], setup_abc)
        with self.assertRaises(ValueError):
            G["load_case_cameras"](dup_ids)
        with self.assertRaises(ValueError):
            G["frames"](dup_ids, [record("dup", "images/a.png"), record("dup", "images/b.png"), record("c", "images/c.png")])
        dup_images = self._case("dup_images", [record("a", "images/a.png"), record("b", "images/a.png"), record("c", "images/a.png")], setup_abc)
        with self.assertRaises(ValueError):
            G["load_case_cameras"](dup_images)
        with self.assertRaises(ValueError):
            G["observations"](dup_images, [record("a", "images/a.png"), record("b", "images/a.png"), record("c", "images/a.png")])

        legacy_missing_distortion = [record(cid, image=f"images/{cid}.png") for cid in "abc"]
        for item in legacy_missing_distortion:
            item.pop("distortion")
        missing_distortion_case = self._case("missing_distortion", legacy_missing_distortion, setup_abc)
        with self.assertRaises(ValueError):
            G["load_camera_records"](missing_distortion_case, strict=True)
        self.assertEqual([r["id"] for r in G["load_case_cameras"](missing_distortion_case)], ["a", "b", "c"])

    def test_negative_symlink_file_and_junction_external_references(self):
        G = _G
        outside = self.tmp / "link_outside"
        for idx in range(3): make_png(outside / f"ext_{idx}.png")
        link_root = self.tmp / "link_case"
        (link_root / "images").mkdir(parents=True)
        make_png(link_root / "images" / "b.png"); make_png(link_root / "images" / "c.png")
        link_path = link_root / "images" / "a.png"
        try:
            os.symlink(outside / "ext_0.png", link_path)
            self._link_paths.append(link_path)
        except OSError as exc:
            self.skipTest(f"file symlink unavailable on this platform: {type(exc).__name__}: {exc}")
        records = [record("a", "images/a.png"), record("b", "images/b.png"), record("c", "images/c.png")]
        (link_root / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
        self._assert_rejects_without_outside_read(lambda: G["load_case_cameras"](link_root), [outside / "ext_0.png"])
        self._assert_rejects_without_outside_read(lambda: G["frames"](link_root, records), [outside / "ext_0.png"])
        self._assert_rejects_without_outside_read(lambda: G["observations"](link_root, records), [outside / "ext_0.png"])

    def test_negative_junction_intermediate_and_case_root(self):
        G = _G
        try:
            import _winapi
        except ImportError:
            self.skipTest("Windows junction API unavailable")
        outside = self.tmp / "junc_outside"
        for idx in range(3): make_png(outside / f"ext_{idx}.png")
        case = self.tmp / "junc_case"
        (case / "images").mkdir(parents=True)
        linked_dir = case / "linked"
        try:
            _winapi.CreateJunction(str(outside), str(linked_dir))
            self._link_paths.append(linked_dir)
        except OSError as exc:
            self.skipTest(f"directory junction unavailable: {type(exc).__name__}: {exc}")
        records = [record(f"cam_{idx}", f"linked/ext_{idx}.png") for idx in range(3)]
        (case / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
        self._assert_rejects_without_outside_read(lambda: G["load_case_cameras"](case), [outside / f"ext_{idx}.png" for idx in range(3)])
        self._assert_rejects_without_outside_read(lambda: G["frames"](case, records), [outside / f"ext_{idx}.png" for idx in range(3)])
        self._assert_rejects_without_outside_read(lambda: G["observations"](case, records), [outside / f"ext_{idx}.png" for idx in range(3)])
        root_link = self.tmp / "junc_root_link"
        try:
            _winapi.CreateJunction(str(case), str(root_link))
            self._link_paths.append(root_link)
        except OSError as exc:
            self.skipTest(f"case-root junction unavailable: {type(exc).__name__}: {exc}")
        self._assert_rejects_without_outside_read(lambda: G["load_case_cameras"](root_link), [outside / f"ext_{idx}.png" for idx in range(3)])
        # A junction occupying the cameras.json path is rejected before reading it.
        cfg_case = self.tmp / "junc_cfg"
        (cfg_case / "images").mkdir(parents=True)
        for cid in "abc": make_png(cfg_case / "images" / f"{cid}.png")
        cfg_outside = self.tmp / "junc_cfg_outside"
        cfg_outside.mkdir()
        try:
            _winapi.CreateJunction(str(cfg_outside), str(cfg_case / "cameras.json"))
            self._link_paths.append(cfg_case / "cameras.json")
        except OSError as exc:
            self.skipTest(f"cameras.json junction unavailable: {type(exc).__name__}: {exc}")
        self._assert_rejects_without_outside_read(lambda: G["load_camera_records"](cfg_case), [])

    def test_symlink_cameras_json_rejected_before_read(self):
        G = _G
        case = self.tmp / "cfg_link_case"
        (case / "images").mkdir(parents=True)
        for cid in "abc": make_png(case / "images" / f"{cid}.png")
        outside_cfg = self.tmp / "outside_cameras.json"
        outside_cfg.write_text(json.dumps([record(cid, f"images/{cid}.png") for cid in "abc"]), encoding="utf-8")
        try:
            os.symlink(outside_cfg, case / "cameras.json")
            self._link_paths.append(case / "cameras.json")
        except OSError as exc:
            self.skipTest(f"file symlink unavailable on this platform: {type(exc).__name__}: {exc}")
        self._assert_rejects_without_outside_read(lambda: G["load_case_cameras"](case), [])
        self._assert_rejects_without_outside_read(lambda: G["load_camera_records"](case, strict=False), [])

    def test_direct_frames_observations_and_mutation_are_validated(self):
        G = _G
        case, records, outside = self._outside_case("direct_bypass")
        outside_files = [outside / "ext_0.png"]
        self._assert_rejects_without_outside_read(lambda: G["frames"](case, records), outside_files)
        self._assert_rejects_without_outside_read(lambda: G["observations"](case, records), outside_files)
        valid_case, valid_records = self._valid_three_case("mutated")
        loaded = G["load_case_cameras"](valid_case)
        loaded[0]["image"] = "../direct_bypass_outside/ext_0.png"
        self._assert_rejects_without_outside_read(lambda: G["frames"](valid_case, loaded), outside_files)
        self._assert_rejects_without_outside_read(lambda: G["observations"](valid_case, loaded), outside_files)
        third = self._valid_three_case("mutated_bundle")
        case_bundle = G["load_case_camera_bundle"](third[0])
        records_bundle = case_bundle.to_records()
        images = case_bundle
        read_paths = []
        real_read = Path.read_bytes
        def read_proxy(path):
            read_paths.append(path)
            return real_read(path)
        with mock.patch.object(Path, "read_bytes", new=read_proxy):
            frames_out = G["frames"](third[0], records_bundle, images=images)
            obs_out = G["observations"](third[0], records_bundle, images=images)
        self.assertEqual(read_paths, [])
        self.assertEqual(tuple(frames_out.shape), (3, 3, 144, 192))
        self.assertEqual(tuple(obs_out[0].shape), (3, 3, 144, 192))
        self.assertEqual(tuple(obs_out[1].shape), (3, 3, 144, 192))
        records_bundle[0]["image"] = "images/cam_b.png"
        with self.assertRaises(ValueError):
            G["frames"](third[0], records_bundle, images=images)
        with self.assertRaises(ValueError):
            G["observations"](third[0], records_bundle, images=images)

    def test_positive_legacy_three_view_nested_missing_distortion_tensors_and_reads(self):
        G = _G
        case, records = self._valid_three_case("positive", image_subdir="nested/views", missing_distortion=True)
        loaded = G["load_case_cameras"](case)
        self.assertEqual([r["id"] for r in loaded], ["cam_a", "cam_b", "cam_c"])
        self.assertTrue(all("distortion" not in r for r in loaded))
        read_paths = []
        real_read = Path.read_bytes
        def read_proxy(path):
            read_paths.append(str(path.resolve()))
            return real_read(path)
        with mock.patch.object(Path, "read_bytes", new=read_proxy):
            case_bundle = G["load_case_camera_bundle"](case)
            records_bundle = case_bundle.to_records()
            images = case_bundle
        self.assertEqual(len(case_bundle), 3)
        self.assertEqual(len(records_bundle), 3)
        self.assertTrue(all(isinstance(binding, G["CalibratedImage"]) for binding in images))
        self.assertTrue(all(binding.format == "PNG" for binding in images))
        self.assertEqual(len(read_paths), 3)
        self.assertTrue(all(Path(p).is_relative_to(case.resolve()) for p in read_paths))
        with mock.patch.object(Path, "read_bytes", new=read_proxy):
            read_paths.clear()
            frames_out = G["frames"](case, records_bundle, images=images)
            obs_out = G["observations"](case, records_bundle, images=images)
        self.assertEqual(read_paths, [])
        expected_full = []
        expected_lower = []
        expected_cameras = []
        expected_crop_cameras = []
        for rec in records_bundle:
            bounds = G["crop_for_camera"](rec)
            left, top, right, bottom = bounds
            with Image.open(case / rec["image"]) as picture:
                rgb = picture.convert("RGB")
                expected_full.append(torch.from_numpy(np.array(rgb.resize((192, 144), Image.Resampling.LANCZOS)).transpose(2, 0, 1).copy()))
                expected_lower.append(torch.from_numpy(np.array(rgb.crop(bounds).resize((192, 144), Image.Resampling.LANCZOS)).transpose(2, 0, 1).copy()))
            k = np.asarray(rec["K"], dtype=float)
            expected_cameras.append(torch.tensor(np.r_[
                np.asarray(rec["R"]).flatten(), rec["t"],
                k[0, 0] / rec["width"], k[1, 1] / rec["height"],
                k[0, 2] / rec["width"], k[1, 2] / rec["height"],
            ], dtype=torch.float32))
            crop_transform = np.array([[1.0, 0.0, -left], [0.0, 1.0, -top], [0.0, 0.0, 1.0]])
            cropped_k = crop_transform @ k
            expected_crop_cameras.append(torch.tensor(np.r_[
                np.asarray(rec["R"]).flatten(), rec["t"],
                cropped_k[0, 0] / (right - left), cropped_k[1, 1] / (bottom - top),
                cropped_k[0, 2] / (right - left), cropped_k[1, 2] / (bottom - top),
            ], dtype=torch.float32))
        expected_full = torch.stack(expected_full)
        expected_lower = torch.stack(expected_lower)
        expected_cameras = torch.stack(expected_cameras)
        expected_crop_cameras = torch.stack(expected_crop_cameras)
        self.assertTrue(torch.equal(frames_out, expected_full))
        self.assertTrue(torch.equal(obs_out[0], expected_full))
        self.assertTrue(torch.equal(obs_out[1], expected_lower))
        self.assertTrue(torch.equal(obs_out[2], expected_cameras))
        self.assertTrue(torch.equal(obs_out[3], expected_crop_cameras))
        normalized = G["normalize"](frames_out)
        self.assertTrue(torch.equal(normalized, expected_full.float().div_(127.5).sub_(1.)))
        self.assertEqual(len(G["validate_calibrated_images_bindings"](case, records_bundle, images)), 3)
        self.assertEqual(G["validate_calibrated_image"](case, records_bundle[0]), (case / records_bundle[0]["image"]).resolve())

    def test_invalid_case_rejected_before_predict_case_cli_and_legacy_output(self):
        G = _G
        case, records, outside = self._outside_case("cli_bypass")
        out_dir = self.tmp / "new_output"
        with self.assertRaises(ValueError):
            G["predict_case"](None, case, out_dir, "unused-lower-encoder")
        self.assertFalse(out_dir.exists())
        empty_assets = self.tmp / "empty_assets"
        empty_assets.mkdir()
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["PYTHONPATH"] = str(ROOT / "src")
        env["PYTHONUTF8"] = "1"
        cli = subprocess.run([
            PY, "-B", "-X", "utf8", "-m", "azimuth.cli.expanded",
            "--case", str(case), "--destination", str(out_dir), "--asset-root", str(empty_assets),
            "--project-root", str(self.tmp),
        ], cwd=str(self.tmp), env=env, capture_output=True, text=True)
        self.assertNotEqual(cli.returncode, 0)
        self.assertIn("camera image path", cli.stderr.lower())
        self.assertNotIn("runtime asset missing", cli.stderr.lower())
        self.assertFalse(out_dir.exists())
        env_legacy = env.copy(); env_legacy.pop("PYTHONPATH", None)
        legacy = subprocess.run([
            PY, "-B", "-X", "utf8", str(ROOT / "legacy/expanded/predict.py"),
            "--case", str(case), "--destination", str(out_dir), "--asset-root", str(empty_assets),
            "--project-root", str(self.tmp),
        ], cwd=str(self.tmp), env=env_legacy, capture_output=True, text=True)
        self.assertNotEqual(legacy.returncode, 0)
        self.assertIn("camera image path", legacy.stderr.lower())
        self.assertNotIn("runtime asset missing", legacy.stderr.lower())
        self.assertFalse(out_dir.exists())


if __name__ == "__main__":
    unittest.main()
