"""Metric OpenCV pinhole camera model and Torch normalized projection adapter."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from azimuth.core.coordinates import FURNITURE, validate_frame

CAMERA_VECTOR_DIM = 16


def _finite_matrix(value, shape, name):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {name}")
    return array


def _validate_proper_rotation(rotation, name="R", atol=1e-6):
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=atol, rtol=0.0):
        raise ValueError(f"Invalid {name}: expected proper rotation")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=atol, rtol=0.0):
        raise ValueError(f"Invalid {name}: expected proper rotation")
    return rotation


def _validate_near_clip(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("near_clip must be a finite non-negative scalar")
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool or value.ndim != 0:
            raise ValueError("near_clip must be a finite non-negative scalar")
        try:
            number = float(value.item())
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("near_clip must be a finite non-negative scalar") from exc
    else:
        array = np.asarray(value)
        if array.ndim != 0 or array.dtype.kind not in "fiu":
            raise ValueError("near_clip must be a finite non-negative scalar")
        number = float(array)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError("near_clip must be a finite non-negative scalar")
    return number


class CameraModel:
    """Pinhole camera mapping input-frame points via X_camera = R @ X + t."""

    def __init__(self, camera_id, width, height, K, R, t, *, distortion=None, image=None,
                 input_frame=FURNITURE, rotation_atol=1e-6):
        if not isinstance(camera_id, str) or not camera_id:
            raise ValueError("Invalid camera id")
        if type(width) is not int or type(height) is not int or width < 1 or height < 1:
            raise ValueError("Invalid camera dimensions")
        if image is not None:
            if not isinstance(image, str) or not image or "\\" in image:
                raise ValueError("Invalid camera image path")
            rel = Path(image)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Camera image path must be relative without parent traversal")
        validate_frame(input_frame)
        k = _finite_matrix(K, (3, 3), "K")
        rotation = _validate_proper_rotation(_finite_matrix(R, (3, 3), "R"), "R", rotation_atol)
        translation = _finite_matrix(t, (3,), "t")
        distortion_array = np.zeros(5, dtype=float) if distortion is None else _finite_matrix(distortion, (5,), "distortion")
        if np.any(distortion_array != 0.0):
            raise ValueError("Pinhole camera model does not support nonzero lens distortion")
        if k[0, 0] <= 0 or k[1, 1] <= 0:
            raise ValueError("Invalid pinhole intrinsics")
        if not np.allclose(k[2], (0.0, 0.0, 1.0), atol=1e-8, rtol=0.0) or abs(k[1, 0]) > 1e-8:
            raise ValueError("Invalid pinhole intrinsics")
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.K = k
        self.R = rotation
        self.t = translation
        self.distortion = distortion_array
        self.image = image
        self.input_frame = input_frame

    @property
    def name(self):
        return f"camera_from_{self.input_frame}"

    def projection_matrix(self):
        return self.K @ np.column_stack((self.R, self.t))

    def camera_center(self):
        return -self.R.T @ self.t

    def to_camera(self, points):
        array = np.asarray(points, dtype=float)
        if array.ndim < 1 or array.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3)")
        return array @ self.R.T + self.t

    def project_pixels(self, points, *, near_clip=0.0):
        array = np.asarray(points, dtype=float)
        if array.ndim < 1 or array.shape[-1] != 3:
            raise ValueError("points must have shape (..., 3)")
        near_clip_value = _validate_near_clip(near_clip)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            camera_points = array @ self.R.T + self.t
            depth = camera_points[..., 2]
            valid = (np.isfinite(camera_points).all(axis=-1) & np.isfinite(depth)
                     & (depth > 0.0) & (depth > near_clip_value))
            safe_depth = np.where(valid, depth, 1.0)
            homogeneous = camera_points @ self.K.T
            pixels = homogeneous[..., :2] / safe_depth[..., None]
            valid = valid & np.isfinite(pixels).all(axis=-1)
            pixels = np.where(valid[..., None], pixels, np.nan)
        return pixels, depth, valid

    def project_normalized(self, points, *, near_clip=0.0):
        pixels, depth, valid = self.project_pixels(points, near_clip=near_clip)
        normalized = pixels / np.array([self.width, self.height], dtype=float)
        return normalized, depth, valid

    def pixels_to_normalized(self, pixels):
        array = np.asarray(pixels, dtype=float)
        if array.ndim < 1 or array.shape[-1] != 2 or not np.isfinite(array).all():
            raise ValueError("pixels must be finite with shape (..., 2)")
        return array / np.array([self.width, self.height], dtype=float)

    def normalized_to_pixels(self, normalized):
        array = np.asarray(normalized, dtype=float)
        if array.ndim < 1 or array.shape[-1] != 2 or not np.isfinite(array).all():
            raise ValueError("normalized coordinates must be finite with shape (..., 2)")
        return array * np.array([self.width, self.height], dtype=float)

    def ray_from_pixel(self, pixel):
        array = np.asarray(pixel, dtype=float)
        if array.shape != (2,) or not np.isfinite(array).all():
            raise ValueError("pixel must be a finite (2,) coordinate")
        try:
            local = np.linalg.solve(self.K, np.array([array[0], array[1], 1.0], dtype=float))
        except np.linalg.LinAlgError as exc:
            raise ValueError("Camera intrinsics are singular") from exc
        direction = self.R.T @ local
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ValueError("Ray direction is degenerate")
        return self.camera_center(), direction / norm

    def backproject_pixel(self, pixel, depth, *, depth_kind="z"):
        if depth_kind not in ("z", "range"):
            raise ValueError("depth_kind must be 'z' or 'range'")
        try:
            depth_value = float(depth)
        except (TypeError, ValueError) as exc:
            raise ValueError("depth must be a finite positive scalar") from exc
        if not np.isfinite(depth_value) or depth_value <= 0.0:
            raise ValueError("depth must be a finite positive scalar")
        array = np.asarray(pixel, dtype=float)
        if array.shape != (2,) or not np.isfinite(array).all():
            raise ValueError("pixel must be a finite (2,) coordinate")
        try:
            local = np.linalg.solve(self.K, np.array([array[0], array[1], 1.0], dtype=float))
        except np.linalg.LinAlgError as exc:
            raise ValueError("Camera intrinsics are singular") from exc
        if depth_kind == "z":
            camera_point = local * depth_value
        else:
            norm = np.linalg.norm(local)
            if not np.isfinite(norm) or norm <= 1e-12:
                raise ValueError("Ray direction is degenerate")
            camera_point = (local / norm) * depth_value
        return self.R.T @ (camera_point - self.t)

    def to_record(self, *, image=None):
        record = {
            "id": self.camera_id,
            "image": image if image is not None else self.image,
            "width": self.width,
            "height": self.height,
            "K": self.K.tolist(),
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "distortion": self.distortion.tolist(),
            "input_frame": self.input_frame,
        }
        return record


def split_camera_vector_torch(cameras):
    rotation = cameras[..., :9].reshape(*cameras.shape[:-1], 3, 3)
    translation = cameras[..., 9:12]
    focal = cameras[..., 12:14]
    principal_point = cameras[..., 14:16]
    return rotation, translation, focal, principal_point


def project_normalized_torch(joints, cameras):
    """Project BxJx3 input-frame joints to BxVxJx2 normalized coordinates."""
    rotation, translation, focal, principal_point = split_camera_vector_torch(cameras)
    camera_points = torch.einsum('bvcd,bjd->bvjc', rotation, joints) + translation[:, :, None]
    depth = camera_points[..., 2]
    epsilon = 1e-6
    safe_depth = torch.where(depth < 0, depth.clamp_max(-epsilon), depth.clamp_min(epsilon))
    pixels = focal[:, :, None] * (camera_points[..., :2] / safe_depth[..., None]) + principal_point[:, :, None]
    return pixels, depth


def project_pixels_torch(points, K, R, t, *, near_clip=0.0):
    """Differentiable pixel projection for full intrinsics/extrinsics tensors."""
    if points.shape[-1] != 3:
        raise ValueError("points must have shape (..., 3)")
    near_clip_value = _validate_near_clip(near_clip)
    camera_points = torch.einsum('ij,...j->...i', R, points) + t
    depth = camera_points[..., 2]
    base_valid = (torch.isfinite(camera_points).all(dim=-1) & torch.isfinite(depth)
                  & (depth > 0.0) & (depth > near_clip_value))
    safe_depth = torch.where(base_valid, depth, torch.ones_like(depth))
    homogeneous = torch.einsum('ij,...j->...i', K, camera_points)
    pixels = homogeneous[..., :2] / safe_depth[..., None]
    valid = base_valid & torch.isfinite(pixels).all(dim=-1)
    nan = torch.full_like(pixels, float('nan'))
    pixels = torch.where(valid[..., None], pixels, nan)
    return pixels, depth, valid


__all__ = [
    "CAMERA_VECTOR_DIM", "CameraModel", "split_camera_vector_torch",
    "project_normalized_torch", "project_pixels_torch",
]
