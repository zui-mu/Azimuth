"""Generic crop/scale camera geometry and the expanded-specific lower-body crop policy."""

from __future__ import annotations

from itertools import product

import numpy as np
import torch

EXPANDED_LOWER_WORK_VOLUME_M = ((-0.32, 0.32), (-0.06, 0.73), (-0.46, 0.08))
EXPANDED_LOWER_CROP_POLICY = "expanded_fixed_chair_leg_work_volume"


def _validate_bounds(bounds):
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 4:
        raise ValueError("bounds must be (left, top, right, bottom)")
    values = []
    for value in bounds:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError("bounds must contain integer pixel values (not bool or float)")
        values.append(int(value))
    left, top, right, bottom = values
    if right <= left or bottom <= top:
        raise ValueError("bounds must have positive width and height")
    return left, top, right, bottom


def _validate_scale(scale):
    if isinstance(scale, np.ndarray):
        if scale.ndim != 1 or scale.shape[0] != 2:
            raise ValueError("scale must be a pair of finite positive numbers")
        items = list(scale)
    elif isinstance(scale, (tuple, list)):
        if len(scale) != 2:
            raise ValueError("scale must be a pair of finite positive numbers")
        items = list(scale)
    else:
        raise ValueError("scale must be a pair of finite positive numbers")
    converted = []
    for value in items:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError("scale must be a pair of finite positive numbers")
        array = np.asarray(value)
        if array.ndim != 0 or array.dtype.kind not in "fiu":
            raise ValueError("scale must be a pair of finite positive numbers")
        number = float(array)
        if not np.isfinite(number) or number <= 0.0:
            raise ValueError("scale must be a pair of finite positive numbers")
        converted.append(number)
    return converted[0], converted[1]


def image_transform_matrix(bounds, scale=(1.0, 1.0)):
    left, top, right, bottom = _validate_bounds(bounds)
    scale_x, scale_y = _validate_scale(scale)
    return np.array([[scale_x, 0.0, -scale_x * left],
                     [0.0, scale_y, -scale_y * top],
                     [0.0, 0.0, 1.0]], dtype=float)


def crop_intrinsics(K, bounds, *, scale=(1.0, 1.0)):
    intrinsics = np.asarray(K, dtype=float)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("K must be a finite 3x3 matrix")
    transform = image_transform_matrix(bounds, scale=scale)
    return transform @ intrinsics


def pixel_to_cropped(pixels, bounds, *, scale=(1.0, 1.0)):
    array = np.asarray(pixels, dtype=float)
    if array.ndim < 1 or array.shape[-1] != 2 or not np.isfinite(array).all():
        raise ValueError("pixels must be finite with shape (..., 2)")
    transform = image_transform_matrix(bounds, scale=scale)
    homogeneous = np.concatenate((array, np.ones(array.shape[:-1] + (1,), dtype=float)), axis=-1)
    transformed = homogeneous @ transform.T
    return transformed[..., :2]


def cropped_to_pixel(pixels, bounds, *, scale=(1.0, 1.0)):
    array = np.asarray(pixels, dtype=float)
    if array.ndim < 1 or array.shape[-1] != 2 or not np.isfinite(array).all():
        raise ValueError("pixels must be finite with shape (..., 2)")
    transform = image_transform_matrix(bounds, scale=scale)
    inverse = np.linalg.inv(transform)
    homogeneous = np.concatenate((array, np.ones(array.shape[:-1] + (1,), dtype=float)), axis=-1)
    transformed = homogeneous @ inverse.T
    return transformed[..., :2]


def transformed_size(bounds, *, scale=(1.0, 1.0)):
    left, top, right, bottom = _validate_bounds(bounds)
    sx, sy = _validate_scale(scale)
    width = (right - left) * sx
    height = (bottom - top) * sy
    if float(width).is_integer() and float(height).is_integer():
        return int(width), int(height)
    return float(width), float(height)


def resize_camera_model(camera, bounds, output_size):
    from azimuth.camera.model import CameraModel
    if not isinstance(camera, CameraModel):
        raise ValueError("camera must be a CameraModel")
    left, top, right, bottom = _validate_bounds(bounds)
    if not isinstance(output_size, (tuple, list)) or len(output_size) != 2:
        raise ValueError("output_size must be (width, height)")
    out_w, out_h = output_size
    for value in (out_w, out_h):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("output_size must contain positive integers")
    out_w, out_h = int(out_w), int(out_h)
    scale = (out_w / (right - left), out_h / (bottom - top))
    k = crop_intrinsics(camera.K, bounds, scale=scale)
    return CameraModel(camera.camera_id, out_w, out_h, k, camera.R, camera.t,
                       distortion=camera.distortion, image=camera.image, input_frame=camera.input_frame)


def pixel_bounds_from_projected(projected, depth, width, height, *, margin=4, min_size=24, near_clip=0.05):
    points = np.asarray(projected, dtype=float)
    depths = np.asarray(depth, dtype=float)
    if points.ndim < 1 or points.shape[-1] != 2 or not np.isfinite(points).all():
        raise ValueError("projected points must be finite with shape (..., 2)")
    if not np.isfinite(depths).all() or points.shape[:-1] != depths.shape:
        raise ValueError("depth must be finite and match projected point shape")
    if type(width) is not int or type(height) is not int or width < 1 or height < 1:
        raise ValueError("Invalid image dimensions")
    if np.any(depths <= near_clip):
        return (0, 0, width, height)
    pixels = points.reshape(-1, 2) * np.array([width, height], dtype=float)
    a = np.floor(pixels.min(axis=0) - margin).astype(int)
    b = np.ceil(pixels.max(axis=0) + margin).astype(int)
    bounds = (max(0, int(a[0])), max(0, int(a[1])), min(width, int(b[0])), min(height, int(b[1])))
    if bounds[2] - bounds[0] < min_size or bounds[3] - bounds[1] < min_size:
        return (0, 0, width, height)
    return bounds


def _bounds_from_torch_projection(xy, depths, width, height):
    if bool((depths <= .05).any()):
        return (0, 0, width, height)
    px = xy[0, 0] * torch.tensor([width, height])
    a = (px.amin(0) - 4).floor().to(torch.int32)
    b = (px.amax(0) + 4).ceil().to(torch.int32)
    bounds = (max(0, int(a[0])), max(0, int(a[1])), min(width, int(b[0])), min(height, int(b[1])))
    if bounds[2] - bounds[0] < 24 or bounds[3] - bounds[1] < 24:
        return (0, 0, width, height)
    return bounds


def expanded_lower_crop_bounds(record):
    from azimuth.camera.calibration import require_furniture_camera_frame
    from azimuth.camera.io import camera_vector
    from azimuth.camera.projection import project_joints
    require_furniture_camera_frame(record)
    volume = torch.tensor(list(product(*EXPANDED_LOWER_WORK_VOLUME_M)))
    xy, depth = project_joints(volume[None], camera_vector(record)[None, None])
    return _bounds_from_torch_projection(xy, depth, record["width"], record["height"])


def crop_for_camera(record):
    return expanded_lower_crop_bounds(record)


def calibrated_crop(record, bounds):
    from azimuth.camera.calibration import crop_camera_feature
    return crop_camera_feature(record, bounds)


__all__ = [
    "EXPANDED_LOWER_WORK_VOLUME_M", "EXPANDED_LOWER_CROP_POLICY", "image_transform_matrix",
    "crop_intrinsics", "pixel_to_cropped", "cropped_to_pixel", "transformed_size",
    "resize_camera_model", "pixel_bounds_from_projected", "expanded_lower_crop_bounds",
    "crop_for_camera", "calibrated_crop",
]
