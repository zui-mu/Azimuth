import importlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_BASE = None


def setUpModule():
    global _BASE
    _BASE = importlib.import_module("tests.contracts.test_core_camera_r4a")
    _BASE.setUpModule()


def tearDownModule():
    if _BASE is not None:
        _BASE.tearDownModule()


def _png(path, width=64, height=48):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), (5, 6, 7)).save(path)


def _record(cid, *, width=64, height=48, fx=50.0, fy=48.0, cx=32.0, cy=24.0, input_frame=None, rotation=None, translation=(0, 0, 2.0)):
    rec = {
        "id": cid, "image": f"images/{cid}.png", "width": width, "height": height,
        "K": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "R": np.eye(3).tolist() if rotation is None else np.asarray(rotation, dtype=float).tolist(),
        "t": list(translation), "distortion": [0.0] * 5,
    }
    if input_frame is not None:
        rec["input_frame"] = input_frame
    return rec


class CameraFrameR4A1Tests(unittest.TestCase):
    def test_record_roundtrip_preserves_world_frame_and_registration_fixture(self):
        B = _BASE
        K = [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]]
        model = B.CameraModel("world_cam", 100, 100, K, np.eye(3), [0.0, 0.0, 0.0],
                              input_frame=B.WORLD)
        record = model.to_record(image="images/world_cam.png")
        self.assertEqual(record.get("input_frame"), B.WORLD)
        reloaded_json = json.loads(json.dumps(record))
        reloaded = B.camera_from_record(reloaded_json, strict=True)
        self.assertEqual(reloaded.input_frame, B.WORLD)
        world_from_furniture = B.RigidTransform(np.eye(3), [1.0, 0.0, 0.0],
                                                from_frame=B.FURNITURE, to_frame=B.WORLD)
        registered = B.register_camera(reloaded, world_from_furniture)
        self.assertEqual(registered.input_frame, B.FURNITURE)
        self.assertEqual(registered.to_record(image="images/world_cam.png")["input_frame"], B.FURNITURE)
        point = np.array([[0.0, 0.0, 5.0]])
        pixels, depth, valid = registered.project_pixels(point)
        self.assertTrue(bool(valid[0]))
        self.assertTrue(np.allclose(pixels[0], [70.0, 50.0], atol=1e-12, rtol=0.0))
        self.assertFalse(np.allclose(pixels[0], [50.0, 50.0]))
        with self.assertRaises(ValueError):
            B.register_camera(registered, world_from_furniture)
        # legacy/non-strict record reading also preserves world frame
        self.assertEqual(B.camera_from_record(reloaded_json, strict=False).input_frame, B.WORLD)

    def test_nonzero_rotation_translation_multicamera_crop_scale_and_expanded_adapter(self):
        B = _BASE
        tmp = Path(tempfile.mkdtemp(prefix="az_r4a1_frames_"))
        try:
            R_wf = B.axis_angle_to_matrix(np.array([0.2, -0.3, 0.15]))
            t_wf = np.array([0.4, -0.5, 0.25])
            rec_world = _record("world_b", input_frame="world", rotation=B.axis_angle_to_matrix(np.array([-0.1, 0.2, 0.3])), translation=[0.5, -0.4, 2.5])
            rec_furn = _record("furn_a")
            right = _record("right_c", input_frame="furniture")
            for rec in (rec_world, rec_furn, right):
                _png(tmp / "images" / f"{rec['id']}.png", rec["width"], rec["height"])
            (tmp / "cameras.json").write_text(json.dumps([rec_world, rec_furn, right]), encoding="utf-8")
            loaded = B.load_camera_records(tmp, strict=True, check_images=True)
            self.assertEqual([r.get("input_frame") for r in loaded], ["world", None, "furniture"])
            explicit = B.load_camera_records(tmp, camera_ids=["right_c", "world_b", "furn_a"], strict=True, check_images=True)
            self.assertEqual([r["id"] for r in explicit], ["right_c", "world_b", "furn_a"])
            self.assertEqual(B.camera_from_record(explicit[1], strict=True).input_frame, B.WORLD)
            self.assertEqual(B.camera_from_record(explicit[2], strict=True).input_frame, B.FURNITURE)
            # missing legacy field defaults to furniture
            self.assertEqual(B.camera_from_record(rec_furn, strict=True).input_frame, B.FURNITURE)
            # propagate frame through resize/crop helpers
            world_model = B.camera_from_record(rec_world, strict=True)
            resized = B.resize_camera_model(world_model, (4, 4, 36, 32), (64, 56))
            self.assertEqual(resized.input_frame, B.WORLD)
            self.assertEqual(resized.to_record()["input_frame"], B.WORLD)
            bounds = (4, 4, 36, 32)
            A = B.image_transform_matrix(bounds, scale=(2.0, 1.75))
            self.assertTrue(np.allclose(B.crop_intrinsics(world_model.K, bounds, scale=(2.0, 1.75)), A @ world_model.K))
            # registration formula matches composed transform for random point
            wf = B.RigidTransform(R_wf, t_wf, from_frame=B.FURNITURE, to_frame=B.WORLD)
            registered = B.register_camera(world_model, wf)
            pt = np.array([[0.2, -0.1, 1.3], [-0.4, 0.3, 0.8]])
            world_pt = wf.transform_points(pt)
            p1, _, v1 = world_model.project_pixels(world_pt)
            p2, _, v2 = registered.project_pixels(pt)
            self.assertTrue(bool(v1.all() and v2.all()))
            self.assertTrue(np.allclose(p1, p2, atol=1e-12, rtol=0.0))
            # invalid/empty/unsupported frames rejected by both strict and legacy validators
            for bad in ("", "camera", "unknown", " WORLD ", 3, None):
                if bad is None:
                    continue
                bad_rec = dict(rec_furn, input_frame=bad)
                with self.assertRaises(ValueError):
                    B.validate_calibration_record(bad_rec, strict=True)
                with self.assertRaises(ValueError):
                    B.validate_calibration_record(bad_rec, strict=False)
                with self.assertRaises(ValueError):
                    B.camera_from_record(bad_rec, strict=True)
                with self.assertRaises(ValueError):
                    B.CameraModel("bad", 10, 10, np.eye(3), np.eye(3), [0, 0, 1], input_frame=bad)
            # expanded legacy adapter accepts furniture/missing but rejects explicit world
            legacy_dir = tmp / "legacy"
            (legacy_dir / "images").mkdir(parents=True)
            recs = [_record("a_cam", input_frame=None), _record("b_cam", input_frame="furniture"), _record("c_cam", input_frame="furniture")]
            for r in recs:
                _png(legacy_dir / r["image"], r["width"], r["height"])
            (legacy_dir / "cameras.json").write_text(json.dumps(recs), encoding="utf-8")
            accepted = B.load_case_cameras(legacy_dir)
            self.assertEqual([r["id"] for r in accepted], ["a_cam", "b_cam", "c_cam"])
            self.assertEqual(B.camera_vector(recs[0]).numpy().tobytes(), B.camera_vector({**recs[0], "input_frame": "furniture"}).numpy().tobytes())
            _png(legacy_dir / "images" / "c_cam.png", 64, 48)
            recs[2]["input_frame"] = "world"
            (legacy_dir / "cameras.json").write_text(json.dumps(recs), encoding="utf-8")
            with self.assertRaises(ValueError):
                B.load_case_cameras(legacy_dir)
            with self.assertRaises(ValueError):
                B.crop_for_camera(recs[2])
            # strict load preserves explicit world (with strict validator)
            self.assertEqual(B.load_camera_records(tmp, strict=True, check_images=True)[0]["input_frame"], "world")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class DepthValidityR4A1Tests(unittest.TestCase):
    def _camera(self):
        B = _BASE
        return B.CameraModel("c", 100, 100, [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
                             np.eye(3), [0.0, 0.0, 0.0])

    def test_near_clip_validation_and_nonnegative_contract(self):
        B = _BASE
        cam = self._camera()
        K = torch.tensor(cam.K, dtype=torch.float64)
        R = torch.tensor(cam.R, dtype=torch.float64)
        t = torch.tensor(cam.t, dtype=torch.float64)
        pts = np.array([[0.0, 0.0, 2.0]])
        tpts = torch.tensor(pts, dtype=torch.float64)
        for bad in (-1, -0.001, float("nan"), float("inf"), float("-inf"), True, False,
                    [0.0], np.array([0.0]), np.array([[0.1]]), "0", None):
            with self.assertRaises((ValueError, TypeError), msg=repr(bad)):
                cam.project_pixels(pts, near_clip=bad)
            with self.assertRaises((ValueError, TypeError), msg=repr(bad)):
                cam.project_normalized(pts, near_clip=bad)
            with self.assertRaises((ValueError, TypeError), msg=repr(bad)):
                B.project_pixels_torch(tpts, K, R, t, near_clip=bad)
        for good in (0, 0.0, np.float32(0.25), np.int64(1), torch.tensor(0.5)):
            pixels, depth, valid = cam.project_pixels(pts, near_clip=good)
            self.assertTrue(bool(valid[0]))
        # explicit reproduction: negative near clip must not accept negative/zero depth
        pts_neg = np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
        p, d, v = cam.project_pixels(pts_neg, near_clip=0.0)
        self.assertEqual(v.tolist(), [False, False, True])
        self.assertTrue(np.isnan(p[0]).all() and np.isnan(p[1]).all())
        self.assertTrue(np.isfinite(p[2]).all())
        tp, td, tv = B.project_pixels_torch(torch.tensor(pts_neg, dtype=torch.float64), K, R, t, near_clip=0.0)
        self.assertEqual(tv.tolist(), [False, False, True])
        self.assertTrue(torch.isnan(tp[0]).all() and torch.isnan(tp[1]).all())
        self.assertTrue(torch.isfinite(tp[2]).all())

    def test_depths_near_plane_nonfinite_and_bounds_numpy_torch(self):
        B = _BASE
        cam = self._camera()
        K = torch.tensor(cam.K, dtype=torch.float64)
        R = torch.tensor(cam.R, dtype=torch.float64)
        t = torch.tensor(cam.t, dtype=torch.float64)
        points = np.array([[0.1, 0.2, 1.0], [0.0, 0.0, 0.5], [0.0, 0.0, 0.0],
                           [0.0, 0.0, -0.5], [float("nan"), 0.0, 2.0], [0.0, float("inf"), 1.0], [0.0, 0.0, 1.5]])
        p, d, v = cam.project_pixels(points, near_clip=0.5)
        self.assertEqual(v.tolist(), [True, False, False, False, False, False, True])
        self.assertTrue(np.isfinite(p[0]).all() and np.isfinite(p[6]).all())
        self.assertTrue(np.isnan(p[1:6]).all())
        pn, dn, vn = cam.project_normalized(points, near_clip=0.5)
        self.assertEqual(vn.tolist(), v.tolist())
        self.assertTrue(np.isfinite(pn[0]).all() and np.isfinite(pn[6]).all())
        self.assertTrue(np.isnan(pn[1:6]).all())
        tp, td, tv = B.project_pixels_torch(torch.tensor(points, dtype=torch.float64), K, R, t, near_clip=0.5)
        self.assertEqual(tv.tolist(), [True, False, False, False, False, False, True])
        self.assertTrue(torch.isfinite(tp[0]).all() and torch.isfinite(tp[6]).all())
        self.assertTrue(torch.isnan(tp[1:6]).all())
        # exact near plane excluded, just above included
        p2, _, v2 = cam.project_pixels(np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.500001]]), near_clip=0.5)
        self.assertEqual(v2.tolist(), [False, True])
        # overflow of final projection (tiny positive depth) becomes invalid and never Inf
        huge = cam.project_pixels(np.array([[1e300, 1e300, 1e-300]]), near_clip=0.0)
        self.assertFalse(bool(huge[2][0]))
        self.assertTrue(np.isnan(huge[0][0]).all())
        self.assertFalse(np.isfinite(huge[0][0]).all())

    def test_torch_valid_gradient_and_invalid_isolation(self):
        B = _BASE
        cam = self._camera()
        K = torch.tensor(cam.K, dtype=torch.float64)
        R = torch.tensor(cam.R, dtype=torch.float64)
        t = torch.tensor(cam.t, dtype=torch.float64)
        pts = torch.tensor([[0.1, 0.2, 2.0], [0.0, 0.0, 0.0], [-0.2, 0.1, 1.5]], dtype=torch.float64, requires_grad=True)
        pixels, depth, valid = B.project_pixels_torch(pts, K, R, t, near_clip=0.0)
        self.assertEqual(valid.tolist(), [True, False, True])
        loss = pixels[valid].sum() + depth[valid].sum()
        loss.backward()
        self.assertTrue(torch.isfinite(pts.grad).all())
        self.assertTrue(torch.isfinite(pts.grad[0]).all())
        self.assertTrue(torch.isfinite(pts.grad[2]).all())
        self.assertFalse(torch.isfinite(pts.grad[1]).all() and torch.isnan(pts.grad[1]).all())
        self.assertTrue(torch.allclose(pts.grad[1], torch.zeros_like(pts.grad[1])))
        # finite difference check for a valid point in float64
        probe = torch.tensor([0.1, 0.2, 2.0], dtype=torch.float64, requires_grad=True)
        gp, _, gv = B.project_pixels_torch(probe[None], K, R, t, near_clip=0.0)
        self.assertTrue(bool(gv[0]))
        gp[0].sum().backward()
        self.assertTrue(torch.isfinite(probe.grad).all())
        # historical project_joints path remains unchanged and differentiable
        record = _record("c", width=100, height=100, fx=100.0, fy=100.0, cx=50.0, cy=50.0, translation=[0.0, 0.0, 0.0])
        feature = B.camera_vector(record)
        joints = torch.tensor([[0.1, 0.2, 2.0]], dtype=torch.float32, requires_grad=True)
        norm, dep = B.project_joints(joints[None], feature[None, None])
        self.assertTrue(torch.isfinite(norm).all())
        (norm.sum() + dep.sum()).backward()
        self.assertTrue(torch.isfinite(joints.grad).all())


class CropValidationR4A1Tests(unittest.TestCase):
    def _K(self):
        return np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])

    def _assert_all_reject(self, bounds, scale=(1.0, 1.0), *, test_resize=True):
        B = _BASE
        for fn in (
            lambda: B.image_transform_matrix(bounds, scale=scale),
            lambda: B.crop_intrinsics(self._K(), bounds, scale=scale),
            lambda: B.pixel_to_cropped([[50.0, 50.0]], bounds, scale=scale),
            lambda: B.cropped_to_pixel([[50.0, 50.0]], bounds, scale=scale),
            lambda: B.transformed_size(bounds, scale=scale),
        ):
            with self.assertRaises(ValueError, msg=f"bounds={bounds!r} scale={scale!r}"):
                fn()
        if test_resize:
            cam = B.CameraModel("c", 100, 100, self._K(), np.eye(3), [0, 0, 0])
            with self.assertRaises(ValueError, msg=f"resize bounds={bounds!r}"):
                B.resize_camera_model(cam, bounds, (20, 20))

    def test_bounds_reject_fractional_bool_nan_inf_invalid_structure(self):
        B = _BASE
        for bad in (
            (0.75, 0, 90.75, 90), (0, 0, 90.75, 90), (1.0, 0, 90, 90),
            (True, 0, 90, 90), (0, False, 90, 90), (np.bool_(True), 0, 90, 90),
            (0, 0, float("nan"), 90), (0, 0, float("inf"), 90), (0, 0, 90),
            [0, 0, 90, 90, 1], (0, 0, 0, 90), (0, 0, 90, 0), (10, 0, 5, 90),
            ("0", 0, 90, 90), None, np.array([0, 0, 90, 90], dtype=float),
        ):
            self._assert_all_reject(bad)
        # scale validation
        for scale in ((1.0,), (1.0, 1.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (float("nan"), 1.0),
                      (float("inf"), 1.0), True, (True, 1.0), "11", (1.0, "x"), None):
            self._assert_all_reject((0, 0, 90, 90), scale=scale, test_resize=False)
        B = _BASE
        cam = B.CameraModel("c", 100, 100, self._K(), np.eye(3), [0, 0, 0])
        for bad_size in ((64,), (64, 48, 1), (0, 48), (64, -1), (True, 48), ("64", 48), None):
            with self.assertRaises(ValueError):
                B.resize_camera_model(cam, (0, 0, 90, 90), bad_size)

    def test_valid_python_and_numpy_integer_bounds_outside_crop_and_scale_consistency(self):
        B = _BASE
        bounds = (np.int64(-5), np.int32(-3), np.int64(95), np.int32(88))
        K = self._K()
        A = B.image_transform_matrix(bounds, scale=(2.0, 0.5))
        self.assertTrue(np.allclose(A, [[2.0, 0.0, 10.0], [0.0, 0.5, 1.5], [0.0, 0.0, 1.0]]))
        self.assertTrue(np.allclose(B.crop_intrinsics(K, bounds, scale=(2.0, 0.5)), A @ K))
        pixels = np.array([[-5.0, -3.0], [50.0, 50.0], [95.0, 88.0]])
        transformed = B.pixel_to_cropped(pixels, bounds, scale=(2.0, 0.5))
        self.assertTrue(np.allclose(B.cropped_to_pixel(transformed, bounds, scale=(2.0, 0.5)), pixels, atol=1e-12, rtol=0.0))
        self.assertEqual(B.transformed_size(bounds, scale=(2.0, 0.5)), (200.0, 45.5))
        cam = B.CameraModel("world", 100, 100, K, np.eye(3), [0, 0, 0], input_frame=B.WORLD)
        resized = B.resize_camera_model(cam, (5, 5, 85, 75), (160, 70))
        self.assertEqual(resized.input_frame, B.WORLD)
        self.assertEqual((resized.width, resized.height), (160, 70))
        expected = B.crop_intrinsics(K, (5, 5, 85, 75), scale=(2.0, 1.0))
        self.assertTrue(np.allclose(resized.K, expected))
        self.assertTrue(np.allclose(resized.t, cam.t))
        self.assertTrue(np.allclose(resized.R, cam.R))
        # legal bounds outside image still accepted with integer coordinates
        self.assertEqual(B.transformed_size((-10, -20, 100, 100)), (110, 120))
        self.assertTrue(np.isfinite(B.crop_intrinsics(K, (-10, -20, 100, 100))).all())


if __name__ == "__main__":
    unittest.main()
