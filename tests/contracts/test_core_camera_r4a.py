import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
_SAVED_SYS_PATH = None
_SAVED_AZIMUTH_MODULES = None


def _install_r4a_runtime():
    global _SAVED_SYS_PATH, _SAVED_AZIMUTH_MODULES
    global camera_from_record, load_camera_records, look_at_camera, normalized_camera_feature, register_camera, validate_calibration_record
    global EXPANDED_LOWER_CROP_POLICY, calibrated_crop, crop_for_camera, crop_intrinsics, cropped_to_pixel, image_transform_matrix, pixel_bounds_from_projected, pixel_to_cropped, resize_camera_model, transformed_size
    global camera_vector, load_case_cameras, validate_camera
    global CameraModel, project_normalized_torch, project_pixels_torch
    global project_joints
    global backproject_pixel, camera_center, ray_from_pixel
    global CAMERA_OPENCV, FURNITURE, MODEL_TO_CHAIR, NATIVE, NORMALIZED_IMAGE, PIXEL, WORLD
    global degrees_to_radians, furniture_pelvis_from_native, furniture_to_native, meters_to_millimeters, millimeters_to_meters, native_to_furniture, native_to_furniture_vectors, radians_to_degrees, validate_frame
    global math_axis_angle_to_matrix
    global axis_angle_to_matrix, compose_rotations, quaternion_to_rotation_matrix, rotation_error, rotation_matrix_to_axis_angle, rotation_matrix_to_quaternion
    global RigidTransform, rotation_change_of_basis
    _SAVED_SYS_PATH = sys.path[:]
    _SAVED_AZIMUTH_MODULES = {k: v for k, v in sys.modules.items() if k == "azimuth" or k.startswith("azimuth.")}
    for k in list(_SAVED_AZIMUTH_MODULES):
        sys.modules.pop(k, None)
    sys.path.insert(0, str(SRC))
    from azimuth.camera.calibration import (
        camera_from_record, load_camera_records, look_at_camera, normalized_camera_feature,
        register_camera, validate_calibration_record,
    )
    from azimuth.camera.crop import (
        EXPANDED_LOWER_CROP_POLICY, calibrated_crop, crop_for_camera, crop_intrinsics, cropped_to_pixel,
        image_transform_matrix, pixel_bounds_from_projected, pixel_to_cropped, resize_camera_model,
        transformed_size,
    )
    from azimuth.camera.io import camera_vector, load_case_cameras, validate_camera
    from azimuth.camera.model import CameraModel, project_normalized_torch, project_pixels_torch
    from azimuth.camera.projection import project_joints
    from azimuth.camera.rays import backproject_pixel, camera_center, ray_from_pixel
    from azimuth.core.coordinates import (
        CAMERA_OPENCV, FURNITURE, MODEL_TO_CHAIR, NATIVE, NORMALIZED_IMAGE, PIXEL, WORLD,
        degrees_to_radians, furniture_pelvis_from_native, furniture_to_native,
        meters_to_millimeters, millimeters_to_meters, native_to_furniture,
        native_to_furniture_vectors, radians_to_degrees, validate_frame,
    )
    from azimuth.core.math import axis_angle_to_matrix as math_axis_angle_to_matrix
    from azimuth.core.rotations import (
        axis_angle_to_matrix, compose_rotations, quaternion_to_rotation_matrix,
        rotation_error, rotation_matrix_to_axis_angle, rotation_matrix_to_quaternion,
    )
    from azimuth.core.transforms import RigidTransform, rotation_change_of_basis


def setUpModule():
    _install_r4a_runtime()


def tearDownModule():
    for k in [k for k in list(sys.modules) if k == "azimuth" or k.startswith("azimuth.")]:
        sys.modules.pop(k, None)
    if _SAVED_AZIMUTH_MODULES:
        sys.modules.update(_SAVED_AZIMUTH_MODULES)
    if _SAVED_SYS_PATH is not None:
        sys.path[:] = _SAVED_SYS_PATH


def make_png(path, width, height, fmt="PNG"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), (10, 20, 30)).save(path, format=fmt)


def make_record(camera_id="cam_a", *, width=320, height=240, fx=300.0, fy=280.0, cx=150.0, cy=110.0,
                rotation=None, translation=(0.0, 0.0, 3.0), skew=0.0, distortion=None, image=None):
    if rotation is None:
        rotation = np.eye(3)
    record = {
        "id": camera_id,
        "image": image if image is not None else f"images/{camera_id}.png",
        "width": width,
        "height": height,
        "K": [[fx, skew, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "R": np.asarray(rotation, dtype=float).tolist(),
        "t": list(translation),
        "distortion": list(distortion if distortion is not None else [0.0] * 5),
    }
    return record


class CoreCoordinateAndTransformTests(unittest.TestCase):
    def test_frames_units_and_frozen_native_mapping(self):
        for frame in (NATIVE, FURNITURE, WORLD, CAMERA_OPENCV):
            self.assertEqual(validate_frame(frame), frame)
        for frame in (PIXEL, NORMALIZED_IMAGE):
            self.assertEqual(validate_frame(frame, image=True), frame)
        with self.assertRaises(ValueError):
            validate_frame("unknown")
        with self.assertRaises(ValueError):
            validate_frame(PIXEL)
        with self.assertRaises(ValueError):
            validate_frame(NATIVE, image=True)
        self.assertAlmostEqual(float(meters_to_millimeters(1.25)), 1250.0)
        self.assertAlmostEqual(float(millimeters_to_meters(1250.0)), 1.25)
        self.assertAlmostEqual(float(radians_to_degrees(math.pi)), 180.0)
        self.assertAlmostEqual(float(degrees_to_radians(180.0)), math.pi)
        with self.assertRaises(ValueError):
            meters_to_millimeters([0.0, float("nan")])
        matrix = MODEL_TO_CHAIR.astype(float)
        self.assertTrue(np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12, rtol=0.0))
        self.assertAlmostEqual(float(np.linalg.det(matrix)), 1.0)
        point = np.array([1.0, 2.0, 3.0])
        self.assertTrue(np.allclose(native_to_furniture(point), [-1.0, 3.0, 2.0], rtol=0.0, atol=0.0))
        self.assertTrue(np.allclose(furniture_to_native(native_to_furniture(point)), point, rtol=0.0, atol=0.0))
        self.assertTrue(np.allclose(native_to_furniture_vectors(point), [-1.0, 3.0, 2.0]))
        rest = np.array([0.0, 0.95, 0.0])
        translation = np.array([0.0, 0.0, 0.2])
        pelvis = furniture_pelvis_from_native(rest, translation)
        expected = np.array([0.0, 0.2, 0.95])
        self.assertTrue(np.allclose(pelvis, expected))
        self.assertFalse(np.allclose(pelvis, native_to_furniture(rest) + translation))
        with self.assertRaises(ValueError):
            native_to_furniture([1.0, 2.0])
        with self.assertRaises(ValueError):
            furniture_pelvis_from_native(rest, [0.0, float("inf"), 0.0])

    def test_rigid_transform_points_vectors_compose_inverse_and_homogeneous(self):
        angle_x = np.array([[1.0, 0.0, 0.0],
                            [0.0, math.cos(0.4), -math.sin(0.4)],
                            [0.0, math.sin(0.4), math.cos(0.4)]])
        angle_z = np.array([[math.cos(0.7), -math.sin(0.7), 0.0],
                            [math.sin(0.7), math.cos(0.7), 0.0],
                            [0.0, 0.0, 1.0]])
        first = RigidTransform(angle_x, [1.0, -2.0, 0.5], from_frame=FURNITURE, to_frame=WORLD)
        second = RigidTransform(angle_z, [0.3, 0.4, -1.2], from_frame=WORLD, to_frame="camera_opencv")
        composed = second.compose(first)
        self.assertEqual(composed.from_frame, FURNITURE)
        self.assertEqual(composed.to_frame, "camera_opencv")
        self.assertEqual(composed.name, "camera_opencv_from_furniture")
        self.assertTrue(np.allclose(composed.rotation, angle_z @ angle_x))
        self.assertTrue(np.allclose(composed.translation, angle_z @ np.array([1.0, -2.0, 0.5]) + np.array([0.3, 0.4, -1.2])))
        points = np.array([[0.2, 0.4, -0.1], [1.0, 2.0, 3.0]])
        direct = second.transform_points(first.transform_points(points))
        self.assertTrue(np.allclose(composed.transform_points(points), direct, atol=1e-12, rtol=0.0))
        vectors = np.array([[0.1, 0.2, 0.3], [-0.5, 0.25, 1.0]])
        self.assertTrue(np.allclose(composed.transform_vectors(vectors), vectors @ (angle_z @ angle_x).T))
        self.assertTrue(np.allclose(second.transform_vectors(vectors), vectors @ angle_z.T))
        self.assertFalse(np.allclose(first.transform_vectors(points), first.transform_points(points)))
        recovered = composed.inverse().transform_points(composed.transform_points(points))
        self.assertTrue(np.allclose(recovered, points, atol=1e-12, rtol=0.0))
        self.assertFalse(np.allclose(first.compose(second).rotation, composed.rotation) if first.from_frame == "camera_opencv" else False)
        homogeneous = composed.to_homogeneous()
        self.assertEqual(homogeneous.shape, (4, 4))
        self.assertTrue(np.allclose(RigidTransform.from_homogeneous(homogeneous).matrix, homogeneous))
        identity = RigidTransform.identity(from_frame=FURNITURE, to_frame=FURNITURE)
        self.assertTrue(np.allclose(identity.rotation, np.eye(3)))
        self.assertTrue(np.allclose(identity.translation, np.zeros(3)))
        torch_points = torch.tensor(points, dtype=torch.float64, requires_grad=True)
        torch_out = composed.transform_points(torch_points)
        self.assertEqual(torch_out.shape, points.shape)
        self.assertTrue(torch.allclose(torch_out, torch.tensor(direct, dtype=torch.float64)))
        with self.assertRaises(ValueError):
            RigidTransform(angle_x, [0, 0, 0], from_frame=FURNITURE, to_frame=WORLD).compose(
                RigidTransform(angle_z, [0, 0, 0], from_frame="camera_opencv", to_frame=NATIVE))

    def test_rigid_transform_validation_and_basis_change(self):
        reflection = np.diag([1.0, 1.0, -1.0])
        with self.assertRaises(ValueError):
            RigidTransform(reflection, [0, 0, 0])
        with self.assertRaises(ValueError):
            RigidTransform(np.diag([2.0, 1.0, 1.0]), [0, 0, 0])
        with self.assertRaises(ValueError):
            RigidTransform(np.eye(3) + 1e-3, [0, 0, 0])
        with self.assertRaises(ValueError):
            RigidTransform(np.eye(3), [0, 0])
        with self.assertRaises(ValueError):
            RigidTransform(np.eye(3), [0, float("nan"), 0])
        bad_h = np.eye(4)
        bad_h[3, 0] = 1.0
        with self.assertRaises(ValueError):
            RigidTransform.from_homogeneous(bad_h)
        with self.assertRaises(ValueError):
            RigidTransform.identity(from_frame=FURNITURE, to_frame=WORLD)
        angle = 0.5
        rotation_x = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(angle), -math.sin(angle)], [0.0, math.sin(angle), math.cos(angle)]])
        rotation_z = np.array([[math.cos(0.3), -math.sin(0.3), 0.0], [math.sin(0.3), math.cos(0.3), 0.0], [0.0, 0.0, 1.0]])
        transformed = rotation_change_of_basis(rotation_x, rotation_z)
        self.assertTrue(np.allclose(transformed, rotation_z.T @ rotation_x @ rotation_z))
        old_vector = np.array([0.2, -0.4, 0.9])
        new_vector = rotation_z.T @ old_vector
        self.assertTrue(np.allclose(rotation_z @ (transformed @ new_vector), rotation_x @ old_vector))
        with self.assertRaises(ValueError):
            rotation_change_of_basis(rotation_x, np.diag([1.0, 1.0, -1.0]))


class CoreRotationTests(unittest.TestCase):
    def test_axis_angle_zero_batch_gradients_and_math_compatibility(self):
        for dtype in (np.float64, np.float32):
            zero = np.zeros((2, 3), dtype=dtype)
            result = axis_angle_to_matrix(zero)
            self.assertEqual(result.dtype, dtype)
            self.assertEqual(result.shape, (2, 3, 3))
            self.assertTrue(np.allclose(result, np.tile(np.eye(3), (2, 1, 1)), atol=1e-7, rtol=0.0))
        angles = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64, requires_grad=True)
        matrix = axis_angle_to_matrix(angles)
        self.assertTrue(torch.allclose(matrix, torch.as_tensor(math_axis_angle_to_matrix(angles.detach().numpy()), dtype=torch.float64)))
        matrix.sum().backward()
        self.assertTrue(torch.isfinite(angles.grad).all())
        zero_angles = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        zero_matrix = axis_angle_to_matrix(zero_angles)
        self.assertTrue(torch.allclose(zero_matrix, torch.eye(3, dtype=torch.float64), atol=1e-12, rtol=0.0))
        zero_matrix.sum().backward()
        self.assertTrue(torch.isfinite(zero_angles.grad).all())
        probe = torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(axis_angle_to_matrix, (probe,), eps=1e-6, atol=1e-5, rtol=1e-4))
        with self.assertRaises(ValueError):
            axis_angle_to_matrix(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            axis_angle_to_matrix(np.array([float("nan"), 0.0, 0.0]))

    def test_rotation_roundtrip_axes_pi_and_batch(self):
        rng = np.random.default_rng(20261216)
        axes = rng.normal(size=(25, 3))
        axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
        angles = rng.uniform(0.0, math.pi, size=(25, 1))
        vectors = axes * angles
        special = np.array([[0.0, 0.0, 0.0], [1e-12, 0.0, 0.0], [math.pi, 0.0, 0.0],
                            [0.0, math.pi - 1e-7, 0.0], [0.0, 0.0, -math.pi], [math.pi / 2, 0.0, 0.0]])
        all_vectors = np.vstack((special, vectors))
        matrices = axis_angle_to_matrix(all_vectors)
        recovered = rotation_matrix_to_axis_angle(matrices)
        rebuilt = axis_angle_to_matrix(recovered)
        max_matrix_error = float(np.max(np.abs(rebuilt - matrices)))
        self.assertLessEqual(max_matrix_error, 1e-10)
        max_angle_error = float(np.max(rotation_error(matrices, rebuilt)))
        self.assertLessEqual(max_angle_error, 1e-10)
        batched = axis_angle_to_matrix(vectors.reshape(5, 5, 3))
        self.assertEqual(batched.shape, (5, 5, 3, 3))
        self.assertTrue(np.allclose(quaternion_to_rotation_matrix(rotation_matrix_to_quaternion(matrices)) @ np.swapaxes(matrices, -1, -2),
                                    np.eye(3), atol=1e-10, rtol=0.0))
        torch_vectors = torch.tensor(vectors[:8], dtype=torch.float64)
        torch_matrices = axis_angle_to_matrix(torch_vectors)
        torch_rebuilt = axis_angle_to_matrix(rotation_matrix_to_axis_angle(torch_matrices))
        self.assertLessEqual(float((torch_rebuilt - torch_matrices).abs().max()), 1e-10)
        f32 = axis_angle_to_matrix(vectors[:8].astype(np.float32))
        f32_back = axis_angle_to_matrix(rotation_matrix_to_axis_angle(f32))
        self.assertLessEqual(float(np.max(np.abs(f32_back - f32))), 1e-5)

    def test_quaternion_semantics_signs_and_invalid_inputs(self):
        q = np.array([0.5, -0.5, 0.5, 0.5])
        matrix = quaternion_to_rotation_matrix(q)
        negated = quaternion_to_rotation_matrix(-q)
        self.assertTrue(np.allclose(matrix, negated, atol=1e-15, rtol=0.0))
        self.assertTrue(np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12, rtol=0.0))
        self.assertAlmostEqual(float(np.linalg.det(matrix)), 1.0)
        scalar_last = quaternion_to_rotation_matrix([q[1], q[2], q[3], q[0]], scalar_first=False)
        self.assertTrue(np.allclose(matrix, scalar_last, atol=1e-15, rtol=0.0))
        scaled = quaternion_to_rotation_matrix(q * 3.5)
        self.assertTrue(np.allclose(matrix, scaled, atol=1e-15, rtol=0.0))
        recovered = rotation_matrix_to_quaternion(matrix)
        self.assertTrue(np.allclose(quaternion_to_rotation_matrix(recovered), matrix, atol=1e-12, rtol=0.0))
        recovered_last = rotation_matrix_to_quaternion(matrix, scalar_first=False)
        self.assertTrue(np.allclose(recovered_last, [recovered[1], recovered[2], recovered[3], recovered[0]]))
        torch_matrix = torch.tensor(matrix, dtype=torch.float64)
        torch_q = rotation_matrix_to_quaternion(torch_matrix)
        self.assertIsInstance(torch_q, torch.Tensor)
        self.assertEqual(torch_q.shape, (4,))
        self.assertTrue(torch.allclose(quaternion_to_rotation_matrix(torch_q), torch_matrix, atol=1e-10, rtol=0.0))
        batch = np.stack([q, -q, recovered])
        self.assertEqual(quaternion_to_rotation_matrix(batch).shape, (3, 3, 3))
        for bad in ([0.0, 0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0, 0.0], [1.0, 0.0, 0.0]):
            with self.assertRaises(ValueError):
                quaternion_to_rotation_matrix(bad)
        for bad_matrix in (np.diag([1.0, 1.0, -1.0]), np.diag([2.0, 1.0, 1.0]), np.full((3, 3), np.nan)):
            with self.assertRaises(ValueError):
                rotation_matrix_to_axis_angle(bad_matrix)
            with self.assertRaises(ValueError):
                rotation_matrix_to_quaternion(bad_matrix)
        with self.assertRaises(ValueError):
            rotation_matrix_to_axis_angle(np.eye(2))

    def test_compose_rotations_and_rotation_error(self):
        rx = axis_angle_to_matrix(np.array([0.4, 0.0, 0.0]))
        ry = axis_angle_to_matrix(np.array([0.0, -0.3, 0.0]))
        self.assertTrue(np.allclose(compose_rotations(rx, ry), rx @ ry))
        self.assertFalse(np.allclose(rx @ ry, ry @ rx))
        self.assertLessEqual(float(rotation_error(rx, rx)), 1e-12)
        self.assertAlmostEqual(float(rotation_error(rx, ry)), float(rotation_error(ry, rx)))
        opposite = axis_angle_to_matrix(np.array([math.pi, 0.0, 0.0]))
        self.assertAlmostEqual(float(rotation_error(np.eye(3), opposite)), math.pi, places=12)
        with self.assertRaises(ValueError):
            compose_rotations()


class CameraModelGeometryTests(unittest.TestCase):
    def test_projection_pixels_normalized_depth_and_validity(self):
        camera = CameraModel("c", 100, 50, [[100.0, 0.0, 10.0], [0.0, 200.0, 20.0], [0.0, 0.0, 1.0]],
                             np.eye(3), [0.0, 0.0, 0.0])
        point = np.array([1.0, 2.0, 4.0])
        pixels, depth, valid = camera.project_pixels(point)
        self.assertTrue(bool(valid))
        self.assertEqual(pixels.shape, (2,))
        self.assertAlmostEqual(float(depth), 4.0)
        self.assertTrue(np.allclose(pixels, [35.0, 120.0]))
        normalized, ndepth, nvalid = camera.project_normalized(point)
        self.assertTrue(bool(nvalid))
        self.assertTrue(np.allclose(normalized, [0.35, 2.4]))
        self.assertTrue(np.allclose(camera.pixels_to_normalized(pixels), normalized))
        self.assertTrue(np.allclose(camera.normalized_to_pixels(normalized), pixels))
        self.assertTrue(np.allclose(camera.projection_matrix(), camera.K @ np.column_stack((camera.R, camera.t))))
        points = np.array([[1.0, 2.0, 4.0], [1.0, 2.0, 0.0], [1.0, 2.0, -2.0],
                           [float("nan"), 0.0, 1.0], [0.0, 0.0, float("inf")]])
        pix, dep, val = camera.project_pixels(points)
        self.assertEqual(val.tolist(), [True, False, False, False, False])
        self.assertTrue(np.isfinite(pix[0]).all())
        self.assertTrue(np.isnan(pix[1:]).all())
        self.assertEqual(float(dep[2]), -2.0)
        pix_near, _, val_near = camera.project_pixels(np.array([1.0, 2.0, 0.2]), near_clip=0.25)
        self.assertFalse(bool(val_near))
        self.assertTrue(np.isnan(pix_near).all())
        with self.assertRaises(ValueError):
            camera.project_pixels(np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            camera.project_pixels(point, near_clip=float("nan"))

    def test_rays_backprojection_center_and_z_vs_range_depth(self):
        rotation = axis_angle_to_matrix(np.array([0.2, -0.3, 0.1]))
        translation = np.array([0.5, -1.0, 3.0])
        camera = CameraModel("c", 320, 240, [[300.0, 0.0, 160.0], [0.0, 280.0, 120.0], [0.0, 0.0, 1.0]], rotation, translation)
        center = camera.camera_center()
        self.assertTrue(np.allclose(center, -rotation.T @ translation, atol=1e-14, rtol=0.0))
        self.assertTrue(np.allclose(camera_center(camera), center))
        point = np.array([0.3, 0.4, 0.2])
        pixels, depth_z, valid = camera.project_pixels(point)
        self.assertTrue(bool(valid))
        origin, direction = ray_from_pixel(camera, pixels)
        self.assertTrue(np.allclose(origin, center))
        self.assertAlmostEqual(float(np.linalg.norm(direction)), 1.0)
        rel = point - origin
        self.assertLessEqual(float(np.linalg.norm(np.cross(rel, direction))), 1e-12)
        recovered_z = backproject_pixel(camera, pixels, float(depth_z), depth_kind="z")
        self.assertTrue(np.allclose(recovered_z, point, atol=1e-12, rtol=0.0))
        depth_range = float(np.linalg.norm(point - center))
        self.assertNotAlmostEqual(depth_range, float(depth_z), places=3)
        recovered_range = backproject_pixel(camera, pixels, depth_range, depth_kind="range")
        self.assertTrue(np.allclose(recovered_range, point, atol=1e-11, rtol=0.0))
        for bad_depth in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                camera.backproject_pixel(pixels, bad_depth)
        with self.assertRaises(ValueError):
            camera.backproject_pixel(pixels, 1.0, depth_kind="euclidean")
        with self.assertRaises(ValueError):
            camera.ray_from_pixel([1.0])

    def test_skew_and_distortion_strict_and_legacy_semantics(self):
        base = make_record(skew=0.25)
        strict = validate_calibration_record(base, strict=True, allow_skew=True)
        self.assertEqual(strict["K"][0][1], 0.25)
        camera = camera_from_record(base)
        pixels, _, valid = camera.project_pixels(np.array([0.2, 0.3, 2.0]))
        self.assertTrue(bool(valid))
        self.assertAlmostEqual(float(pixels[0]), (300.0 * 0.2 + 0.25 * 0.3) / 5.0 + 150.0)
        with self.assertRaises(ValueError):
            validate_calibration_record(base, strict=True, allow_skew=False)
        with self.assertRaises(ValueError):
            normalized_camera_feature(base, strict=True)
        self.assertEqual(camera_vector(base).shape, (16,))
        distorted = make_record(distortion=[0.1, 0.0, 0.0, 0.0, 0.0])
        self.assertIs(validate_camera(distorted), distorted)
        with self.assertRaises(ValueError):
            validate_calibration_record(distorted, strict=True)
        with self.assertRaises(ValueError):
            CameraModel("d", 320, 240, distorted["K"], distorted["R"], distorted["t"], distortion=distorted["distortion"])
        with self.assertRaises(ValueError):
            normalized_camera_feature(distorted, strict=True)

    def test_camera_model_and_rotation_validation_errors(self):
        with self.assertRaises(ValueError):
            CameraModel("", 10, 10, np.eye(3), np.eye(3), [0, 0, 0])
        with self.assertRaises(ValueError):
            CameraModel("c", 0, 10, np.eye(3), np.eye(3), [0, 0, 0])
        with self.assertRaises(ValueError):
            CameraModel("c", 10, 10, np.eye(3), np.diag([1.0, 1.0, -1.0]), [0, 0, 0])
        with self.assertRaises(ValueError):
            CameraModel("c", 10, 10, np.eye(3), np.eye(3), [[0], [0], [0]])
        with self.assertRaises(ValueError):
            CameraModel("c", 10, 10, [[1, 0, 0], [0.1, 1, 0], [0, 0, 1]], np.eye(3), [0, 0, 0])
        with self.assertRaises(ValueError):
            CameraModel("c", 10, 10, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], np.eye(3), [0, 0, 0], image="../escape.png")

    def test_numpy_torch_projection_pairing_and_differentiability(self):
        rotation = axis_angle_to_matrix(np.array([0.15, -0.25, 0.3]))
        record = make_record(rotation=rotation, translation=[0.4, -0.2, 2.5])
        camera = camera_from_record(record)
        points = np.array([[0.1, -0.2, 0.3], [0.5, 0.2, 0.1]])
        pixels, depth, valid = camera.project_pixels(points)
        normalized, _, _ = camera.project_normalized(points)
        feature = camera_vector(record)
        torch_points = torch.tensor(points, dtype=torch.float32, requires_grad=True)
        torch_cam = feature[None, None]
        normalized_t, depth_t = project_joints(torch_points[None], torch_cam)
        self.assertTrue(torch.isfinite(normalized_t).all())
        self.assertLessEqual(float(np.max(np.abs(normalized_t.detach().numpy()[0, 0] - normalized))), 1e-5)
        (normalized_t.sum() + depth_t.sum()).backward()
        self.assertTrue(torch.isfinite(torch_points.grad).all())
        torch_pixels, torch_depth, torch_valid = project_pixels_torch(
            torch_points, torch.tensor(camera.K, dtype=torch.float32),
            torch.tensor(camera.R, dtype=torch.float32), torch.tensor(camera.t, dtype=torch.float32))
        self.assertTrue(bool(torch_valid.all()))
        self.assertLessEqual(float(np.max(np.abs(torch_pixels.detach().numpy() - pixels))), 0.01)
        self.assertLessEqual(float(np.max(np.abs(torch_depth.detach().numpy() - depth))), 1e-4)
        negative_depth_point = camera.R.T @ (np.array([0.0, 0.0, -1.0]) - camera.t)
        deeper_negative_point = camera.R.T @ (np.array([0.0, 0.0, -2.0]) - camera.t)
        invalid_points = torch.tensor(np.stack((negative_depth_point, deeper_negative_point)), dtype=torch.float32)
        inv_pixels, _, inv_valid = project_pixels_torch(
            invalid_points, torch.tensor(camera.K, dtype=torch.float32),
            torch.tensor(camera.R, dtype=torch.float32), torch.tensor(camera.t, dtype=torch.float32))
        self.assertFalse(bool(inv_valid.any()))
        self.assertTrue(torch.isnan(inv_pixels).all())

    def test_look_at_degenerate_and_regular_views(self):
        for position, aim in (
            ((0.0, 3.0, 0.5), (0.0, 0.0, 0.5)),
            ((0.0, 2.0, 4.0), (0.0, 0.0, 0.0)),
            ((0.0, 0.0, -4.0), (0.0, 0.0, 0.0)),
            ((0.0, 0.0, 4.0), (0.0, 0.0, 0.0)),
            ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0)),
        ):
            camera = look_at_camera("c", position, aim, width=1280, height=720, focal_length=950)
            self.assertTrue(np.isfinite(camera.R).all())
            self.assertTrue(np.allclose(camera.R @ camera.R.T, np.eye(3), atol=1e-12, rtol=0.0))
            self.assertAlmostEqual(float(np.linalg.det(camera.R)), 1.0)
            forward = np.asarray(aim, dtype=float) - np.asarray(position, dtype=float)
            forward /= np.linalg.norm(forward)
            self.assertTrue(np.allclose(camera.R[2], forward))
        top1 = look_at_camera("c", (0.0, 0.0, 4.0), (0.0, 0.0, 0.0))
        top2 = look_at_camera("c", (0.0, 0.0, 4.0), (0.0, 0.0, 0.0))
        self.assertTrue(np.array_equal(top1.R, top2.R))
        with self.assertRaises(ValueError):
            look_at_camera("c", (1.0, 2.0, 3.0), (1.0, 2.0, 3.0))
        with self.assertRaises(ValueError):
            look_at_camera("c", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), up=(0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            look_at_camera("c", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), focal_length=0)

    def test_world_to_furniture_registration_formula_and_double_registration(self):
        camera_rotation = axis_angle_to_matrix(np.array([0.2, 0.1, -0.4]))
        camera_translation = np.array([0.5, 0.2, 3.0])
        world_record = make_record("world_cam", rotation=camera_rotation, translation=camera_translation)
        base_camera = camera_from_record(world_record)
        world_camera = CameraModel(base_camera.camera_id, base_camera.width, base_camera.height,
                                   base_camera.K, base_camera.R, base_camera.t, image=base_camera.image,
                                   input_frame=WORLD)
        world_from_furniture = RigidTransform(
            axis_angle_to_matrix(np.array([-0.1, 0.3, 0.2])), [1.0, -0.5, 0.25],
            from_frame=FURNITURE, to_frame=WORLD)
        furniture_camera = register_camera(world_camera, world_from_furniture)
        expected_rotation = world_camera.R @ world_from_furniture.rotation
        expected_translation = world_camera.R @ world_from_furniture.translation + world_camera.t
        self.assertTrue(np.allclose(furniture_camera.R, expected_rotation))
        self.assertTrue(np.allclose(furniture_camera.t, expected_translation))
        self.assertEqual(furniture_camera.input_frame, FURNITURE)
        points = np.array([[0.2, 0.4, 0.1], [-0.3, 0.5, 0.2]])
        world_points = world_from_furniture.transform_points(points)
        direct_pixels, _, _ = world_camera.project_pixels(world_points)
        registered_pixels, _, _ = furniture_camera.project_pixels(points)
        self.assertTrue(np.allclose(direct_pixels, registered_pixels, atol=1e-12, rtol=0.0))
        with self.assertRaises(ValueError):
            register_camera(furniture_camera, world_from_furniture)
        wrong_transform = RigidTransform(np.eye(3), [0, 0, 0], from_frame=WORLD, to_frame=FURNITURE)
        with self.assertRaises(ValueError):
            register_camera(world_camera, wrong_transform)

    def test_strict_loader_order_count_and_image_binding(self):
        tmp = Path(tempfile.mkdtemp(prefix="az_r4a_cams_"))
        try:
            order = ["zeta", "alpha", "mid"]
            records = []
            for idx, cam_id in enumerate(order):
                make_png(tmp / "images" / f"{cam_id}.png", 64, 48)
                rec = make_record(cam_id, width=64, height=48, fx=50.0, fy=48.0, cx=32.0, cy=24.0)
                records.append(rec)
            (tmp / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
            loaded = load_camera_records(tmp, strict=True)
            self.assertEqual([r["id"] for r in loaded], order)
            explicit = load_camera_records(tmp, camera_ids=["mid", "zeta", "alpha"], strict=True)
            self.assertEqual([r["id"] for r in explicit], ["mid", "zeta", "alpha"])
            sorted_loaded = load_camera_records(tmp, sort_by_id=True, strict=True)
            self.assertEqual([r["id"] for r in sorted_loaded], sorted(order))
            # General camera loader does not force exactly three views.
            subset_records = [records[1]]
            (tmp / "one.json").write_text(json.dumps(subset_records[0]), encoding="utf-8")
            (tmp / "one").mkdir()
            (tmp / "one" / "images").mkdir()
            shutil.copy2(tmp / "images" / "alpha.png", tmp / "one" / "images" / "alpha.png")
            (tmp / "one" / "cameras.json").write_text(json.dumps(subset_records), encoding="utf-8")
            self.assertEqual(len(load_camera_records(tmp / "one", strict=True)), 1)
            with self.assertRaises(ValueError):
                load_camera_records(tmp, camera_ids="zeta", strict=True)
            with self.assertRaises(ValueError):
                load_camera_records(tmp, camera_ids=["zeta", "zeta", "alpha"], strict=True)
            with self.assertRaises(ValueError):
                load_camera_records(tmp, camera_ids=["zeta", "alpha"], strict=True)
            duplicate_path = json.loads(json.dumps(records))
            duplicate_path[1]["image"] = duplicate_path[0]["image"]
            (tmp / "cameras.json").write_text(json.dumps(duplicate_path), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_camera_records(tmp, strict=True)
            missing = json.loads(json.dumps(records))
            missing[0]["image"] = "images/missing.png"
            (tmp / "cameras.json").write_text(json.dumps(missing), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_camera_records(tmp, strict=True)
            wrong_size = json.loads(json.dumps(records))
            wrong_size[0]["width"] = 65
            (tmp / "cameras.json").write_text(json.dumps(wrong_size), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_camera_records(tmp, strict=True)
            bad_format = tmp / "images" / "mid.png"
            Image.new("RGB", (64, 48)).save(bad_format, format="JPEG")
            (tmp / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_camera_records(tmp, strict=True)
            make_png(bad_format, 64, 48)
            escape = json.loads(json.dumps(records))
            escape[0]["image"] = "../outside.png"
            (tmp / "cameras.json").write_text(json.dumps(escape), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_camera_records(tmp, strict=True)
            (tmp / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
            loaded_standard = load_camera_records(tmp, strict=True, expected_image_directory="images")
            self.assertEqual(len(loaded_standard), 3)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_legacy_loader_and_validation_compatibility(self):
        tmp = Path(tempfile.mkdtemp(prefix="az_r4a_legacy_"))
        try:
            order = ["z_cam", "a_cam", "m_cam"]
            records = []
            for cam_id in order:
                make_png(tmp / "images" / f"{cam_id}.png", 32, 24)
                record = make_record(cam_id, width=32, height=24, fx=40.0, fy=40.0, cx=16.0, cy=12.0)
                record.pop("distortion")
                records.append(record)
            (tmp / "cameras.json").write_text(json.dumps(records), encoding="utf-8")
            legacy = load_case_cameras(tmp)
            self.assertEqual([r["id"] for r in legacy], sorted(order))
            self.assertNotIn("distortion", legacy[0])
            with self.assertRaises(ValueError):
                validate_calibration_record(records[0], strict=True)
            bad_rotation = make_record("bad", rotation=np.diag([2.0, 1.0, 1.0]))
            with self.assertRaises(ValueError) as cm:
                validate_camera(bad_rotation)
            self.assertIn("rotation", str(cm.exception))
            with self.assertRaises(ValueError):
                validate_camera({"id": "x"})
            with self.assertRaises(ValueError):
                validate_camera(make_record("x", width=0))
            with self.assertRaises(ValueError):
                validate_camera(make_record("x", translation=[0.0, 0.0]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_crop_intrinsics_scaling_pixel_roundtrip_and_resize_consistent(self):
        K = np.array([[300.0, 0.2, 150.0], [0.0, 280.0, 110.0], [0.0, 0.0, 1.0]])
        bounds = (20, 10, 180, 130)
        scale = (2.0, 0.5)
        transform = image_transform_matrix(bounds, scale=scale)
        self.assertEqual(transform.shape, (3, 3))
        new_k = crop_intrinsics(K, bounds, scale=scale)
        self.assertTrue(np.allclose(new_k, transform @ K))
        pixels = np.array([[20.0, 10.0], [100.0, 70.0], [180.0, 130.0]])
        transformed = pixel_to_cropped(pixels, bounds, scale=scale)
        expected_transformed = np.column_stack(((pixels[:, 0] - 20.0) * 2.0, (pixels[:, 1] - 10.0) * 0.5))
        self.assertTrue(np.allclose(transformed, expected_transformed))
        back = cropped_to_pixel(transformed, bounds, scale=scale)
        self.assertTrue(np.allclose(back, pixels, atol=1e-12, rtol=0.0))
        self.assertEqual(transformed_size(bounds, scale=scale), (320, 60))
        record = make_record("scale_cam", width=320, height=240, fx=300.0, fy=280.0, cx=150.0, cy=110.0)
        camera = camera_from_record(record)
        resized = resize_camera_model(camera, bounds, (320, 60))
        self.assertEqual((resized.width, resized.height), (320, 60))
        point = np.array([0.3, 0.2, 3.0])
        original_pixels, _, valid = camera.project_pixels(point)
        self.assertTrue(bool(valid))
        resized_pixels, _, resized_valid = resized.project_pixels(point)
        self.assertTrue(bool(resized_valid))
        expected_pixels = pixel_to_cropped(original_pixels, bounds, scale=(320 / 160, 60 / 120))
        self.assertTrue(np.allclose(resized_pixels, expected_pixels, atol=1e-10, rtol=0.0))
        for bad_bounds in ((10, 10, 10, 20), (10, 10, 20), ("a", 0, 10, 10)):
            with self.assertRaises(ValueError):
                crop_intrinsics(K, bad_bounds)
        with self.assertRaises(ValueError):
            crop_intrinsics(K, bounds, scale=(0, 1))
        with self.assertRaises(ValueError):
            pixel_to_cropped([[float("nan"), 1.0]], bounds)
        with self.assertRaises(ValueError):
            crop_intrinsics(np.eye(2), bounds)

    def test_expanded_crop_policy_bounds_and_feature_bytes(self):
        self.assertEqual(EXPANDED_LOWER_CROP_POLICY, "expanded_fixed_chair_leg_work_volume")
        record = make_record("expanded_cam", width=256, height=192, fx=200.0, fy=200.0, cx=128.0, cy=96.0,
                             rotation=np.eye(3), translation=[0.0, 0.0, 1.5])
        bounds = crop_for_camera(record)
        self.assertEqual(len(bounds), 4)
        torch_volume = torch.tensor(np.array([[x, y, z] for x in (-0.32, 0.32) for y in (-0.06, 0.73) for z in (-0.46, 0.08)], dtype=np.float32))
        xy, depths = project_joints(torch_volume[None], camera_vector(record)[None, None])
        alt_bounds = pixel_bounds_from_projected(xy[0, 0].numpy(), depths[0, 0].numpy(), 256, 192)
        self.assertEqual(bounds, alt_bounds)
        expected_k = np.asarray(record["K"], dtype=float).copy()
        left, top, right, bottom = bounds
        expected_k[0, 2] -= left
        expected_k[1, 2] -= top
        expected = camera_vector(dict(record, K=expected_k, width=right - left, height=bottom - top))
        actual = calibrated_crop(record, bounds)
        self.assertEqual(expected.dtype, actual.dtype)
        self.assertEqual(expected.numpy().tobytes(), actual.numpy().tobytes())
        behind = make_record("behind", width=64, height=48, translation=[0.0, 0.0, -10.0])
        self.assertEqual(crop_for_camera(behind), (0, 0, 64, 48))
        small = make_record("far", width=64, height=48, fx=50.0, fy=50.0, cx=32.0, cy=24.0, translation=[0, 0, 100.0])
        self.assertEqual(crop_for_camera(small), (0, 0, 64, 48))
        self.assertEqual(pixel_bounds_from_projected(np.array([[0.5, 0.5]]), np.array([0.01]), 64, 48), (0, 0, 64, 48))


class R4AArchitectureGuardTests(unittest.TestCase):
    def test_guard_r4a_passes_and_detects_forbidden_dependency(self):
        import importlib.util
        ROOT = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location("r4a_guard", ROOT / "scripts/check_architecture.py")
        guard = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(guard)
        failures, report = guard.check_r4a_core_camera(ROOT)
        self.assertEqual(failures, [])
        self.assertEqual(report["required_modules"], 10)
        tmp = Path(tempfile.mkdtemp(prefix="az_r4a_guard_"))
        try:
            for rel in ("src/azimuth/core/coordinates.py", "src/azimuth/core/rotations.py", "src/azimuth/core/transforms.py",
                        "src/azimuth/core/math.py", "src/azimuth/camera/model.py", "src/azimuth/camera/calibration.py",
                        "src/azimuth/camera/projection.py", "src/azimuth/camera/rays.py", "src/azimuth/camera/crop.py",
                        "src/azimuth/camera/io.py"):
                dest = tmp / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dest)
            with open(tmp / "src/azimuth/camera/model.py", "a", encoding="utf-8") as f:
                f.write("\nimport azimuth.human.body\n")
            tampered, _ = guard.check_r4a_core_camera(tmp)
            self.assertTrue(any("forbidden azimuth dependency azimuth.human" in x for x in tampered), tampered)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
