"""Rigid SE(3) transforms with explicit source/target frame naming."""

from __future__ import annotations

import numpy as np
import torch

from azimuth.core.coordinates import validate_frame


def _validate_rotation(rotation, name="rotation", atol=1e-6):
    array = np.asarray(rotation, dtype=float)
    if array.shape != (3, 3) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite 3x3 matrix")
    if not np.allclose(array @ array.T, np.eye(3), atol=atol, rtol=0.0):
        raise ValueError(f"{name} must be orthogonal")
    if not np.isclose(np.linalg.det(array), 1.0, atol=atol, rtol=0.0):
        raise ValueError(f"{name} must have determinant +1")
    return array


def _validate_translation(translation):
    array = np.asarray(translation, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError("translation must be a finite vector with shape (3,)")
    return array


def _validate_points(points, name):
    if isinstance(points, torch.Tensor):
        if not points.is_floating_point():
            points = points.to(torch.float64)
        if points.ndim < 1 or points.shape[-1] != 3:
            raise ValueError(f"{name} must have shape (..., 3)")
        if not bool(torch.isfinite(points).all()):
            raise ValueError(f"{name} must be finite")
        return points, True
    array = np.asarray(points, dtype=float)
    if array.ndim < 1 or array.shape[-1] != 3:
        raise ValueError(f"{name} must have shape (..., 3)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array, False


class RigidTransform:
    """Mapping X_to = rotation @ X_from + translation."""

    def __init__(self, rotation, translation, *, from_frame=None, to_frame=None, atol=1e-6):
        self.rotation = _validate_rotation(rotation, "rotation", atol=atol)
        self.translation = _validate_translation(translation)
        if from_frame is not None:
            validate_frame(from_frame)
        if to_frame is not None:
            validate_frame(to_frame)
        self.from_frame = from_frame
        self.to_frame = to_frame

    @property
    def matrix(self):
        homogeneous = np.eye(4, dtype=float)
        homogeneous[:3, :3] = self.rotation
        homogeneous[:3, 3] = self.translation
        return homogeneous

    @property
    def name(self):
        if self.from_frame and self.to_frame:
            return f"{self.to_frame}_from_{self.from_frame}"
        return None

    @classmethod
    def identity(cls, *, from_frame=None, to_frame=None):
        if from_frame is not None and to_frame is not None and from_frame != to_frame:
            raise ValueError("identity transform requires matching from_frame and to_frame")
        if from_frame is not None and to_frame is None:
            to_frame = from_frame
        if to_frame is not None and from_frame is None:
            from_frame = to_frame
        return cls(np.eye(3), np.zeros(3), from_frame=from_frame, to_frame=to_frame)

    def inverse(self):
        rotation = self.rotation.T
        translation = -(rotation @ self.translation)
        return RigidTransform(rotation, translation, from_frame=self.to_frame, to_frame=self.from_frame)

    def compose(self, other):
        if not isinstance(other, RigidTransform):
            raise ValueError("compose requires a RigidTransform")
        if self.from_frame is not None and other.to_frame is not None and self.from_frame != other.to_frame:
            raise ValueError(f"cannot compose {self.name} with {other.name}: intermediate frames differ")
        rotation = self.rotation @ other.rotation
        translation = self.rotation @ other.translation + self.translation
        from_frame = other.from_frame
        to_frame = self.to_frame
        return RigidTransform(rotation, translation, from_frame=from_frame, to_frame=to_frame)

    def __matmul__(self, other):
        return self.compose(other)

    def transform_points(self, points):
        array, is_torch = _validate_points(points, "points")
        if is_torch:
            rotation = torch.as_tensor(self.rotation, dtype=array.dtype, device=array.device)
            translation = torch.as_tensor(self.translation, dtype=array.dtype, device=array.device)
            return array @ rotation.T + translation
        return array @ self.rotation.T + self.translation

    def transform_vectors(self, vectors):
        array, is_torch = _validate_points(vectors, "vectors")
        if is_torch:
            rotation = torch.as_tensor(self.rotation, dtype=array.dtype, device=array.device)
            return array @ rotation.T
        return array @ self.rotation.T

    def transform_normals(self, normals):
        return self.transform_vectors(normals)

    def to_homogeneous(self):
        return self.matrix.copy()

    @classmethod
    def from_homogeneous(cls, matrix, *, from_frame=None, to_frame=None, atol=1e-6):
        array = np.asarray(matrix, dtype=float)
        if array.shape != (4, 4) or not np.isfinite(array).all():
            raise ValueError("homogeneous transform must be a finite 4x4 matrix")
        if not np.allclose(array[3], [0.0, 0.0, 0.0, 1.0], atol=1e-8, rtol=0.0):
            raise ValueError("homogeneous transform bottom row must be [0, 0, 0, 1]")
        rotation = _validate_rotation(array[:3, :3], "rotation", atol=atol)
        return cls(rotation, array[:3, 3], from_frame=from_frame, to_frame=to_frame, atol=atol)


def rotation_change_of_basis(rotation, basis_from_new):
    """Express an active rotation in a new basis.

    ``basis_from_new`` maps new-basis coordinates to old-basis coordinates;
    its columns are the new basis vectors expressed in the old basis.
    Returns ``basis_from_new.T @ rotation @ basis_from_new``.
    """
    rotation_array = _validate_rotation(rotation, "rotation")
    basis_array = _validate_rotation(basis_from_new, "basis_from_new")
    return basis_array.T @ rotation_array @ basis_array


def identity_transform(*, from_frame=None, to_frame=None):
    return RigidTransform.identity(from_frame=from_frame, to_frame=to_frame)


def compose_transforms(first, second):
    return first.compose(second)


def invert_transform(transform):
    return transform.inverse()


__all__ = [
    "RigidTransform", "rotation_change_of_basis", "identity_transform",
    "compose_transforms", "invert_transform",
]
