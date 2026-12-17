"""Coordinate frames, SI unit conversions and frozen native-to-furniture mapping."""

from __future__ import annotations

import numpy as np

NATIVE = "native"
FURNITURE = "furniture"
WORLD = "world"
CAMERA_OPENCV = "camera_opencv"

PIXEL = "pixel"
NORMALIZED_IMAGE = "normalized_image"
CROPPED_IMAGE = "cropped_image"

SPATIAL_FRAMES = frozenset({NATIVE, FURNITURE, WORLD, CAMERA_OPENCV})
IMAGE_FRAMES = frozenset({PIXEL, NORMALIZED_IMAGE, CROPPED_IMAGE})

MODEL_TO_CHAIR = np.array(
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32
)


def validate_frame(frame, *, image=False):
    if not isinstance(frame, str) or not frame:
        raise ValueError("Coordinate frame must be a non-empty string")
    allowed = IMAGE_FRAMES if image else SPATIAL_FRAMES
    if frame not in allowed:
        raise ValueError(f"Unknown coordinate frame: {frame!r}")
    return frame


def _scale_values(values, factor):
    if hasattr(values, "detach") and hasattr(values, "to"):
        return values * factor
    array = np.asarray(values, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Unit conversion requires finite values")
    return array * factor


def meters_to_millimeters(values):
    return _scale_values(values, 1000.0)


def millimeters_to_meters(values):
    return _scale_values(values, 0.001)


def radians_to_degrees(values):
    return _scale_values(values, 180.0 / np.pi)


def degrees_to_radians(values):
    return _scale_values(values, np.pi / 180.0)


def model_to_chair_matrix(dtype=np.float64):
    return np.asarray(MODEL_TO_CHAIR, dtype=dtype)


def _as_points(points, name="points"):
    array = np.asarray(points, dtype=float)
    if array.ndim < 1 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite values")
    return array


def native_to_furniture(points):
    """Map native SMPL-X points to furniture coordinates: (-x, z, y)."""
    array = _as_points(points, "native points")
    matrix = model_to_chair_matrix(np.float64)
    return array @ matrix.T


def furniture_to_native(points):
    array = _as_points(points, "furniture points")
    matrix = model_to_chair_matrix(np.float64)
    return array @ matrix


def native_to_furniture_vectors(vectors):
    """Map native displacement/rotation vectors without adding a translation."""
    array = _as_points(vectors, "native vectors")
    matrix = model_to_chair_matrix(np.float64)
    return array @ matrix.T


def furniture_pelvis_from_native(rest_pelvis_native, translation_native):
    """Compute furniture-frame pelvis position from rest position plus native translation."""
    rest = _as_points(rest_pelvis_native, "rest pelvis")
    if rest.shape != (3,):
        raise ValueError("rest pelvis must have shape (3,)")
    translation = _as_points(translation_native, "native translation")
    if translation.shape != (3,):
        raise ValueError("native translation must have shape (3,)")
    return native_to_furniture(rest + translation)


__all__ = [
    "NATIVE", "FURNITURE", "WORLD", "CAMERA_OPENCV", "PIXEL", "NORMALIZED_IMAGE", "CROPPED_IMAGE",
    "SPATIAL_FRAMES", "IMAGE_FRAMES", "MODEL_TO_CHAIR", "validate_frame", "meters_to_millimeters",
    "millimeters_to_meters", "radians_to_degrees", "degrees_to_radians", "model_to_chair_matrix",
    "native_to_furniture", "furniture_to_native", "native_to_furniture_vectors",
    "furniture_pelvis_from_native",
]
