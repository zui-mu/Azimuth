"""Rotation representations with NumPy and PyTorch backends."""

from __future__ import annotations

import numpy as np
import torch


def _is_torch(value):
    return isinstance(value, torch.Tensor)


def _as_numpy(value, name):
    if _is_torch(value):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be numeric")
    return array.astype(np.float64, copy=False)


def _validate_axis_angles(angles):
    if _is_torch(angles):
        if not angles.is_floating_point():
            raise ValueError("axis angles must be floating point")
        if angles.ndim < 1 or angles.shape[-1] != 3:
            raise ValueError("axis angles must have shape (..., 3)")
        if not bool(torch.isfinite(angles).all()):
            raise ValueError("axis angles must be finite")
        return angles
    array = np.asarray(angles)
    if array.dtype.kind not in "fiu":
        raise ValueError("axis angles must be numeric")
    if array.ndim < 1 or array.shape[-1] != 3:
        raise ValueError("axis angles must have shape (..., 3)")
    if not np.isfinite(array).all():
        raise ValueError("axis angles must be finite")
    if array.dtype.kind == "f":
        return array
    return array.astype(np.float64)


def axis_angle_to_matrix(angles):
    """Evaluate Rodrigues' formula with a finite derivative at zero angle."""
    if _is_torch(angles):
        angles = _validate_axis_angles(angles)
        x, y, z = angles.unbind(dim=-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1)
        skew = skew.reshape(*angles.shape[:-1], 3, 3)
        theta_over_pi = torch.linalg.vector_norm(angles, dim=-1, keepdim=True)[..., None] / torch.pi
        sine_term = torch.sinc(theta_over_pi)
        cosine_term = 0.5 * torch.sinc(0.5 * theta_over_pi).square()
        identity = torch.eye(3, dtype=angles.dtype, device=angles.device)
        return identity + sine_term * skew + cosine_term * (skew @ skew)
    array = _validate_axis_angles(angles)
    dtype = array.dtype if array.dtype == np.float32 else np.float64
    array = array.astype(dtype, copy=False)
    x, y, z = array[..., 0], array[..., 1], array[..., 2]
    zero = np.zeros_like(x)
    skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), axis=-1)
    skew = skew.reshape(*array.shape[:-1], 3, 3)
    theta_over_pi = np.linalg.norm(array, axis=-1, keepdims=True)[..., None] / np.pi
    sine_term = np.sinc(theta_over_pi)
    cosine_term = 0.5 * np.sinc(0.5 * theta_over_pi) ** 2
    identity = np.eye(3, dtype=dtype)
    return identity + sine_term * skew + cosine_term * (skew @ skew)


def _validate_rotation_matrices_numpy(matrix, name="rotation matrix"):
    array = _as_numpy(matrix, name)
    if array.shape[-2:] != (3, 3):
        raise ValueError(f"{name} must have shape (..., 3, 3)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    tolerance = 1e-5 if getattr(matrix, "dtype", None) == torch.float32 or (
        not _is_torch(matrix) and np.asarray(matrix).dtype == np.float32) else 1e-6
    eye = np.eye(3)
    if not np.allclose(array @ np.swapaxes(array, -1, -2), eye, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} must be orthogonal")
    if not np.allclose(np.linalg.det(array), 1.0, atol=tolerance, rtol=0.0):
        raise ValueError(f"{name} must have determinant +1")
    return array


def _matrix_to_quaternion_numpy(matrix):
    shape = matrix.shape[:-2]
    flat = matrix.reshape(-1, 3, 3)
    result = np.empty((flat.shape[0], 4), dtype=np.float64)
    for idx, r in enumerate(flat):
        trace = r[0, 0] + r[1, 1] + r[2, 2]
        if trace > 0.0:
            s = np.sqrt(trace + 1.0) * 2.0
            w = 0.25 * s
            x = (r[2, 1] - r[1, 2]) / s
            y = (r[0, 2] - r[2, 0]) / s
            z = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
        q = np.array([w, x, y, z], dtype=np.float64)
        q /= np.linalg.norm(q)
        if q[0] < 0:
            q = -q
        result[idx] = q
    return result.reshape(*shape, 4)


def _quaternion_to_matrix_numpy(quaternion, scalar_first=True):
    array = np.asarray(quaternion, dtype=np.float64)
    if array.ndim < 1 or array.shape[-1] != 4:
        raise ValueError("quaternion must have shape (..., 4)")
    if not np.isfinite(array).all():
        raise ValueError("quaternion must be finite")
    if scalar_first:
        w, x, y, z = array[..., 0], array[..., 1], array[..., 2], array[..., 3]
    else:
        x, y, z, w = array[..., 0], array[..., 1], array[..., 2], array[..., 3]
    norm = np.sqrt(w * w + x * x + y * y + z * z)
    if np.any(norm <= 1e-12):
        raise ValueError("quaternion norm must be positive")
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    rows = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    matrix = np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)
    return matrix


def _to_output_backend(array, template):
    if _is_torch(template):
        dtype = template.dtype if template.is_floating_point() else torch.float64
        return torch.as_tensor(array, dtype=dtype, device=template.device)
    if isinstance(template, np.ndarray) and template.dtype == np.float32:
        return np.asarray(array, dtype=np.float32)
    return np.asarray(array, dtype=np.float64)


def quaternion_to_rotation_matrix(quaternion, *, scalar_first=True):
    """Convert unit/nonunit quaternions to rotation matrices (q and -q equivalent)."""
    if _is_torch(quaternion):
        array = _as_numpy(quaternion, "quaternion")
    else:
        array = np.asarray(quaternion)
        if array.dtype.kind not in "fiu":
            raise ValueError("quaternion must be numeric")
    result = _quaternion_to_matrix_numpy(array, scalar_first=scalar_first)
    return _to_output_backend(result, quaternion)


def rotation_matrix_to_quaternion(matrix, *, scalar_first=True):
    """Convert proper rotations to canonical quaternions (w >= 0, scalar-first default)."""
    array = _validate_rotation_matrices_numpy(matrix)
    quaternion = _matrix_to_quaternion_numpy(array)
    if not scalar_first:
        quaternion = quaternion[..., [1, 2, 3, 0]]
    return _to_output_backend(quaternion, matrix)


def rotation_matrix_to_axis_angle(matrix):
    """Convert proper rotations to minimal axis-angle vectors with robust pi handling."""
    array = _validate_rotation_matrices_numpy(matrix)
    quaternion = _matrix_to_quaternion_numpy(array)
    w = quaternion[..., 0]
    vector = quaternion[..., 1:4]
    norm = np.linalg.norm(vector, axis=-1)
    angle = 2.0 * np.arctan2(norm, np.abs(w))
    safe_norm = np.where(norm > 1e-15, norm, 1.0)
    axis = np.where((norm > 1e-15)[..., None], vector / safe_norm[..., None], 0.0)
    result = axis * angle[..., None]
    return _to_output_backend(result, matrix)


def compose_rotations(*matrices):
    if not matrices:
        raise ValueError("compose_rotations requires at least one rotation matrix")
    arrays = []
    for matrix in matrices:
        if _is_torch(matrix):
            if matrix.shape[-2:] != (3, 3):
                raise ValueError("rotation matrix must have shape (..., 3, 3)")
            arrays.append(matrix)
        else:
            arr = np.asarray(matrix, dtype=float)
            if arr.shape[-2:] != (3, 3):
                raise ValueError("rotation matrix must have shape (..., 3, 3)")
            arrays.append(arr)
    result = arrays[0]
    for matrix in arrays[1:]:
        result = result @ matrix
    return result


def rotation_error(first, second):
    """Geometric angle in radians between two rotation matrices."""
    if _is_torch(first) or _is_torch(second):
        first_np = _as_numpy(first, "rotation matrix")
        second_np = _as_numpy(second, "rotation matrix")
        first_np = _validate_rotation_matrices_numpy(first_np)
        second_np = _validate_rotation_matrices_numpy(second_np)
        relative = first_np.T @ second_np if first_np.ndim == 2 else np.swapaxes(first_np, -1, -2) @ second_np
        quaternion = _matrix_to_quaternion_numpy(relative)
        angle = 2.0 * np.arctan2(np.linalg.norm(quaternion[..., 1:4], axis=-1), np.abs(quaternion[..., 0]))
        template = first if _is_torch(first) else second
        return _to_output_backend(angle, template)
    first_np = _validate_rotation_matrices_numpy(first)
    second_np = _validate_rotation_matrices_numpy(second)
    relative = np.swapaxes(first_np, -1, -2) @ second_np
    quaternion = _matrix_to_quaternion_numpy(relative)
    return 2.0 * np.arctan2(np.linalg.norm(quaternion[..., 1:4], axis=-1), np.abs(quaternion[..., 0]))


__all__ = [
    "axis_angle_to_matrix", "rotation_matrix_to_axis_angle", "quaternion_to_rotation_matrix",
    "rotation_matrix_to_quaternion", "compose_rotations", "rotation_error",
]
