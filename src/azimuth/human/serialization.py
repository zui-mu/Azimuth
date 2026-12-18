"""Historical pose.npz serialization with explicit native pose and hand semantics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from azimuth.core.coordinates import MODEL_TO_CHAIR
from azimuth.human.pose import NPZ_FIELDS, POSE_SLICES, BodyPose, pack_pose, unpack_pose, validate_pose, validate_translation
from azimuth.human.skeleton import JOINT_COUNT


@dataclass(frozen=True)
class PoseArchive:
    pose: np.ndarray
    translation: np.ndarray
    metadata: dict

    def as_body_pose(self):
        return BodyPose(self.pose, self.translation)


def _scalar_bool(archive, key):
    value = np.asarray(archive[key])
    if value.shape != () or value.dtype.kind != "b":
        raise ValueError(f"Expected scalar bool field {key}")
    return bool(value.item())


def _zero_field(archive, key):
    value = np.asarray(archive[key])
    if value.shape != (1, 10) or value.dtype.kind not in "fiu" or np.any(value):
        raise ValueError(f"Expected fixed neutral zero field {key} with shape (1, 10)")
    return value


def load_pose_archive(path, *, require_fields=True):
    if not isinstance(require_fields, bool):
        raise ValueError("require_fields must be a boolean")
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Pose archive missing: {path}")
    try:
        archive = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Invalid pose archive: {exc}") from exc
    with archive:
        missing = [key for key in NPZ_FIELDS if key not in archive.files]
        if require_fields and missing:
            raise ValueError(f"Pose archive missing fields: {missing}")
        core_missing = [key for key in (*POSE_SLICES.keys(), "transl") if key not in archive.files]
        if core_missing:
            raise ValueError(f"Pose archive missing required pose/translation fields: {core_missing}")
        try:
            extra = sorted(set(archive.files) - set(NPZ_FIELDS))
            if require_fields and extra:
                raise ValueError(f"Pose archive contains unexpected fields: {extra}")
            if "betas" in archive.files:
                _zero_field(archive, "betas")
            if "expression" in archive.files:
                _zero_field(archive, "expression")
            use_pca = _scalar_bool(archive, "use_pca") if "use_pca" in archive.files else None
            flat_hand_mean = _scalar_bool(archive, "flat_hand_mean") if "flat_hand_mean" in archive.files else None
            if use_pca is True:
                raise ValueError("PCA hand pose is unsupported for the neutral template contract")
            if flat_hand_mean is False:
                raise ValueError("Expected flat_hand_mean=True for literal hand axis-angles")
            if "model_to_chair" in archive.files:
                matrix = np.asarray(archive["model_to_chair"])
                if matrix.shape != (3, 3) or not np.array_equal(matrix, MODEL_TO_CHAIR):
                    raise ValueError("Unexpected model-to-chair axis conversion")
            pose = np.empty((JOINT_COUNT, 3), dtype=np.float32)
            for name, indices in POSE_SLICES.items():
                value = np.asarray(archive[name])
                expected_shape = (1, len(range(*indices.indices(JOINT_COUNT))) * 3)
                if value.shape != expected_shape or value.dtype.kind not in "fiu":
                    raise ValueError(f"Invalid pose section {name}: expected {expected_shape}")
                pose[indices] = value.reshape(pose[indices].shape).astype(np.float32)
            transl = np.asarray(archive["transl"])
            if transl.shape != (1, 3) or transl.dtype.kind not in "fiu":
                raise ValueError("Invalid transl field: expected shape (1, 3)")
            transl = transl.reshape(3).astype(np.float32)
            if not np.isfinite(pose).all() or not np.isfinite(transl).all():
                raise ValueError("Pose and translation must be finite")
        except ValueError:
            raise
    return PoseArchive(pose=pose, translation=transl, metadata={
        "use_pca": use_pca, "flat_hand_mean": flat_hand_mean,
        "model_to_chair": MODEL_TO_CHAIR.tolist(), "extra_fields": extra, "missing_fields": missing,
    })


def load_pose(path):
    archive = load_pose_archive(path)
    return archive.pose, archive.translation


def save_pose_archive(path, pose, translation):
    pose = validate_pose(pose)
    translation = validate_translation(translation)
    pose = np.asarray(pose, dtype=np.float32).reshape(JOINT_COUNT, 3)
    translation = np.asarray(translation, dtype=np.float32).reshape(1, 3)
    if not np.isfinite(pose).all() or not np.isfinite(translation).all():
        raise ValueError("Pose and translation must be finite")
    np.savez(
        path,
        **{name: pose[indices].reshape(1, -1) for name, indices in POSE_SLICES.items()},
        transl=translation,
        betas=np.zeros((1, 10), dtype=np.float32),
        expression=np.zeros((1, 10), dtype=np.float32),
        model_to_chair=MODEL_TO_CHAIR,
        use_pca=False,
        flat_hand_mean=True,
    )


def save_pose(path, pose, translation):
    return save_pose_archive(path, pose, translation)


def unpack_packed_pose(packed, fixed_pose):
    return unpack_pose(packed, fixed_pose)


def pack_full_pose(pose, translation):
    return pack_pose(pose, translation)


__all__ = [
    "PoseArchive", "load_pose_archive", "load_pose", "save_pose_archive", "save_pose",
    "unpack_packed_pose", "pack_full_pose",
]
