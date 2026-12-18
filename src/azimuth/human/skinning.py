"""Pose blendshape and linear blend skinning over fixed neutral topology."""

from __future__ import annotations

import torch

from azimuth.human.skeleton import validate_vertex_indices


def pose_feature(local_rotations, *, identity=None):
    if identity is None:
        identity = torch.eye(3, dtype=local_rotations.dtype, device=local_rotations.device)
    return (local_rotations[1:] - identity).flatten()


def skin_vertices(template, basis, weights, local_rotations, global_rotations, posed_joints, rest_joints, *,
                  vertex_indices=None):
    identity = torch.eye(3, dtype=local_rotations.dtype, device=local_rotations.device)
    feature = pose_feature(local_rotations, identity=identity)
    if vertex_indices is not None:
        vertex_indices = validate_vertex_indices(vertex_indices)
        template = template[vertex_indices]
        weights = weights[vertex_indices]
        basis = basis.reshape(-1, 3, feature.numel())[vertex_indices].reshape(-1, feature.numel())
    corrected = template + (basis @ feature).reshape_as(template)
    offsets = posed_joints - (global_rotations @ rest_joints.unsqueeze(-1)).squeeze(-1)
    blended_rotations = (weights @ global_rotations.flatten(1)).reshape(-1, 3, 3)
    deformed = (blended_rotations @ corrected.unsqueeze(-1)).squeeze(-1) + weights @ offsets
    return deformed


__all__ = ["pose_feature", "skin_vertices"]
