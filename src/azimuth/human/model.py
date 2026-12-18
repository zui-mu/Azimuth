"""Neutral SMPL-X template loading, structural validation and identity record."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch

from azimuth.human.skeleton import JOINT_COUNT, VERTEX_COUNT, FACE_COUNT, SKELETON_PARENT_INDICES, validate_parent_indices, validate_kintree_table

TEMPLATE_REQUIRED_KEYS = (
    "v_template", "J_regressor", "weights", "posedirs", "kintree_table",
    "hands_meanl", "hands_meanr", "f",
)
POSE_FEATURE_DIM = (JOINT_COUNT - 1) * 9
WEIGHTS_SUM_TOLERANCE = 1e-5


@dataclass(frozen=True)
class TemplateIdentity:
    path: str
    sha256: str
    vertices: int
    joints: int
    faces: int
    pose_feature_dim: int
    parents: tuple
    rest_joints_native: tuple

    def as_dict(self):
        return {
            "path": self.path, "sha256": self.sha256, "vertices": self.vertices, "joints": self.joints,
            "faces": self.faces, "pose_feature_dim": self.pose_feature_dim,
            "parents": list(self.parents), "rest_joints_native": list(self.rest_joints_native),
        }


@dataclass(frozen=True)
class SMPLXTemplate:
    v_template: np.ndarray
    J_regressor: np.ndarray
    weights: np.ndarray
    posedirs: np.ndarray
    parents: tuple
    faces: np.ndarray
    hands_meanl: np.ndarray
    hands_meanr: np.ndarray
    identity: TemplateIdentity

    @property
    def hands_mean(self):
        return np.concatenate((self.hands_meanl, self.hands_meanr)).reshape(30, 3)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_sha256(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected_sha256 must be a lowercase 64-character SHA-256 string")


def _check_array(name, array, shape, *, dtype_kind=None, finite=True):
    arr = np.asarray(array)
    if arr.shape != shape:
        raise ValueError(f"Invalid SMPL-X template {name} shape: {arr.shape} != {shape}")
    if dtype_kind is not None and arr.dtype.kind not in dtype_kind:
        raise ValueError(f"Invalid SMPL-X template {name} dtype: {arr.dtype}")
    if finite and not np.isfinite(arr).all():
        raise ValueError(f"SMPL-X template {name} must be finite")
    return arr


def validate_template_arrays(*, v_template, J_regressor, weights, posedirs, parents, faces,
                             hands_meanl, hands_meanr):
    vertex = _check_array("v_template", v_template, (VERTEX_COUNT, 3), dtype_kind="f")
    regressor = _check_array("J_regressor", J_regressor, (JOINT_COUNT, VERTEX_COUNT), dtype_kind="f")
    weight = _check_array("weights", weights, (VERTEX_COUNT, JOINT_COUNT), dtype_kind="f")
    basis = _check_array("posedirs", posedirs, (VERTEX_COUNT, 3, POSE_FEATURE_DIM), dtype_kind="f")
    face = _check_array("f", faces, (FACE_COUNT, 3), dtype_kind="iu", finite=False)
    if face.min() < 0 or face.max() >= VERTEX_COUNT:
        raise ValueError("SMPL-X template faces contain out-of-range vertex indices")
    parent_values = validate_parent_indices(parents)
    if parent_values != SKELETON_PARENT_INDICES:
        raise ValueError("SMPL-X template parent chain differs from the registered 55-joint hierarchy")
    if weight.min() < -WEIGHTS_SUM_TOLERANCE:
        raise ValueError("SMPL-X skinning weights must be non-negative")
    row_sums = weight.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=WEIGHTS_SUM_TOLERANCE, rtol=0.0):
        raise ValueError("SMPL-X skinning weights must be normalized per vertex")
    left_hand = _check_array("hands_meanl", hands_meanl, (45,), dtype_kind="f")
    right_hand = _check_array("hands_meanr", hands_meanr, (45,), dtype_kind="f")
    return vertex, regressor, weight, basis, parent_values, face.astype(np.int64), left_hand, right_hand


def load_template(path, *, expected_sha256=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"SMPL-X template missing: {path}")
    actual_sha = _sha256_file(path)
    if expected_sha256 is not None:
        _validate_sha256(expected_sha256)
        if actual_sha != expected_sha256:
            raise ValueError(f"SMPL-X template identity mismatch: {actual_sha} != {expected_sha256}")
    with np.load(path, allow_pickle=False) as archive:
        missing = [key for key in TEMPLATE_REQUIRED_KEYS if key not in archive.files]
        if missing:
            raise ValueError(f"SMPL-X template missing required fields: {missing}")
        try:
            v_template = np.asarray(archive["v_template"])
            J_regressor = np.asarray(archive["J_regressor"])
            weights = np.asarray(archive["weights"])
            posedirs = np.asarray(archive["posedirs"])
            kintree = np.asarray(archive["kintree_table"])
            hands_meanl = np.asarray(archive["hands_meanl"])
            hands_meanr = np.asarray(archive["hands_meanr"])
            faces = np.asarray(archive["f"])
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Invalid SMPL-X template archive: {exc}") from exc
    if kintree.shape != (2, JOINT_COUNT) or kintree.dtype.kind not in "iu":
        raise ValueError("SMPL-X kintree_table must be integer shape (2, 55)")
    parents = validate_kintree_table(kintree)
    arrays = validate_template_arrays(
        v_template=v_template, J_regressor=J_regressor, weights=weights, posedirs=posedirs,
        parents=parents, faces=faces, hands_meanl=hands_meanl, hands_meanr=hands_meanr,
    )
    vertex, regressor, weight, basis, parent_values, face, left_hand, right_hand = arrays
    with torch.no_grad():
        rest = (torch.as_tensor(regressor, dtype=torch.float32)
                @ torch.as_tensor(vertex, dtype=torch.float32)).numpy()
    identity = TemplateIdentity(
        path=str(path), sha256=actual_sha, vertices=VERTEX_COUNT, joints=JOINT_COUNT,
        faces=FACE_COUNT, pose_feature_dim=POSE_FEATURE_DIM, parents=parent_values,
        rest_joints_native=tuple(float(v) for v in rest[0]),
    )
    return SMPLXTemplate(
        v_template=vertex, J_regressor=regressor, weights=weight, posedirs=basis,
        parents=parent_values, faces=face, hands_meanl=left_hand, hands_meanr=right_hand,
        identity=identity,
    )


__all__ = [
    "TEMPLATE_REQUIRED_KEYS", "POSE_FEATURE_DIM", "WEIGHTS_SUM_TOLERANCE", "TemplateIdentity",
    "SMPLXTemplate", "validate_template_arrays", "load_template",
]
