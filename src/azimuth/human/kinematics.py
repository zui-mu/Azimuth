"""Forward kinematics over a fixed neutral SMPL-X skeleton."""

from __future__ import annotations

import torch

from azimuth.core.rotations import axis_angle_to_matrix


def local_rotations(pose):
    return axis_angle_to_matrix(pose)


def forward_skeleton(local_rotations, parents, rest_joints, joint_offsets):
    rotations = [local_rotations[0]]
    positions = [rest_joints[0]]
    for index, parent in enumerate(parents, 1):
        parent_rotation = rotations[parent]
        rotations.append(parent_rotation @ local_rotations[index])
        positions.append(positions[parent] + parent_rotation @ joint_offsets[index - 1])
    return torch.stack(rotations), torch.stack(positions)


def forward_batch(body, poses, translations, *, mesh=True):
    if not torch.is_tensor(poses) or not torch.is_tensor(translations):
        raise ValueError("Batch forward requires torch tensors")
    if poses.ndim != 3 or poses.shape[1:] != (55, 3) or poses.shape[0] < 1:
        raise ValueError("Expected pose batch shape (B, 55, 3)")
    if translations.ndim != 2 or translations.shape[1:] != (3,) or translations.shape[0] != poses.shape[0]:
        raise ValueError("Expected translation batch shape (B, 3)")
    if not poses.is_floating_point() or not translations.is_floating_point():
        raise ValueError("Batch pose and translation must be floating point")
    if poses.device != translations.device:
        raise ValueError("Batch pose and translation must share a device")
    if not bool(torch.isfinite(poses).all()) or not bool(torch.isfinite(translations).all()):
        raise ValueError("Batch pose and translation must be finite")
    outputs = [body.forward(pose, translation, mesh=mesh) for pose, translation in zip(poses, translations)]
    if mesh:
        return torch.stack([item[0] for item in outputs]), torch.stack([item[1] for item in outputs])
    return None, torch.stack([item[1] for item in outputs])


__all__ = ["local_rotations", "forward_skeleton", "forward_batch"]
