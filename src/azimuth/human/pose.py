"""Native SMPL-X pose representation, sections, packed codec and validation."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from azimuth.core.constants import POSE_JOINTS
from azimuth.human.skeleton import JOINT_COUNT

PACKED_DIM = POSE_JOINTS * 3 + 3
POSE_SLICES = {
    "global_orient": slice(0, 1),
    "body_pose": slice(1, 22),
    "jaw_pose": slice(22, 23),
    "leye_pose": slice(23, 24),
    "reye_pose": slice(24, 25),
    "left_hand_pose": slice(25, 40),
    "right_hand_pose": slice(40, 55),
}
NPZ_FIELDS = (
    "global_orient", "body_pose", "jaw_pose", "leye_pose", "reye_pose", "left_hand_pose",
    "right_hand_pose", "transl", "betas", "expression", "model_to_chair", "use_pca", "flat_hand_mean",
)


def _is_torch(value):
    return isinstance(value, torch.Tensor)


def validate_pose(pose, *, name="pose", shape=(JOINT_COUNT, 3)):
    if _is_torch(pose):
        if pose.shape != shape or not pose.is_floating_point() or not bool(torch.isfinite(pose).all()):
            raise ValueError(f"{name} must be finite floating with shape {shape}")
        return pose
    array = np.asarray(pose)
    if array.shape != shape or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite numeric with shape {shape}")
    return array


def validate_translation(translation):
    if _is_torch(translation):
        if translation.shape != (3,) or not translation.is_floating_point() or not bool(torch.isfinite(translation).all()):
            raise ValueError("translation must be finite floating with shape (3,)")
        return translation
    array = np.asarray(translation)
    if array.shape != (3,) or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError("translation must be finite numeric with shape (3,)")
    return array


def split_sections(pose):
    pose = validate_pose(pose)
    return {name: pose[slc] for name, slc in POSE_SLICES.items()}


def merge_sections(sections):
    if not isinstance(sections, dict) or set(sections) != set(POSE_SLICES):
        raise ValueError("Expected all seven native SMPL-X pose sections")
    poses = [validate_pose(sections[name], name=name, shape=(len(range(*slc.indices(JOINT_COUNT))), 3))
             for name, slc in POSE_SLICES.items()]
    if _is_torch(poses[0]):
        if any(not _is_torch(item) for item in poses):
            raise ValueError("Pose sections must use the same backend")
        return torch.cat(poses, dim=0)
    if any(_is_torch(item) for item in poses):
        raise ValueError("Pose sections must use the same backend")
    return np.concatenate(poses, axis=0)


@dataclass(frozen=True)
class BodyPose:
    pose: np.ndarray
    translation: np.ndarray

    def __post_init__(self):
        pose = np.asarray(self.pose, dtype=np.float32)
        translation = np.asarray(self.translation, dtype=np.float32)
        validate_pose(pose)
        validate_translation(translation)
        object.__setattr__(self, "pose", pose.copy())
        object.__setattr__(self, "translation", translation.copy())

    def to_arrays(self):
        return self.pose.copy(), self.translation.copy()


def pack_pose(pose, translation):
    pose = validate_pose(pose)
    translation = validate_translation(translation)
    if _is_torch(pose):
        if not _is_torch(translation):
            raise ValueError("pose and translation must use the same backend")
        return torch.cat((pose[:POSE_JOINTS].reshape(-1), translation), dim=0)
    if _is_torch(translation):
        raise ValueError("pose and translation must use the same backend")
    return np.concatenate((pose[:POSE_JOINTS].reshape(-1), translation), axis=0)


def unpack_pose(output, fixed_pose):
    """Restore full 55-joint pose from 69-d packed output using explicit fixed_pose."""
    if fixed_pose is None:
        raise ValueError("fixed_pose is required to unpack packed pose; silent zero fill is forbidden")
    fixed_pose = validate_pose(fixed_pose, name="fixed_pose")
    if _is_torch(output):
        if not _is_torch(fixed_pose):
            raise ValueError("output and fixed_pose must use the same backend")
        if output.shape[-1] != PACKED_DIM or output.ndim < 1:
            raise ValueError("packed output must have shape (..., 69)")
        if not bool(torch.isfinite(output).all()):
            raise ValueError("packed output must be finite")
        active = output[..., :-3].reshape(*output.shape[:-1], POSE_JOINTS, 3)
        fixed = fixed_pose[POSE_JOINTS:].expand(*output.shape[:-1], -1, -1)
        return torch.cat((active, fixed), dim=-2), output[..., -3:]
    if _is_torch(fixed_pose):
        raise ValueError("output and fixed_pose must use the same backend")
    array = np.asarray(output)
    if array.ndim < 1 or array.shape[-1] != PACKED_DIM or not np.isfinite(array).all():
        raise ValueError("packed output must be finite with shape (..., 69)")
    active = array[..., :-3].reshape(*array.shape[:-1], POSE_JOINTS, 3)
    fixed = np.broadcast_to(fixed_pose[POSE_JOINTS:], (*array.shape[:-1], JOINT_COUNT - POSE_JOINTS, 3))
    return np.concatenate((active, fixed), axis=-2), array[..., -3:]


__all__ = [
    "PACKED_DIM", "POSE_SLICES", "NPZ_FIELDS", "validate_pose", "validate_translation",
    "split_sections", "merge_sections", "BodyPose", "pack_pose", "unpack_pose",
]
