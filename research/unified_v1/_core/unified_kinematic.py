"""Frozen inference subset of unified_kinematic.py."""

import torch

from torch import nn

from torch.nn import functional as F

from .body import axis_angle_to_matrix

HIPS = (1, 2)

KNEES = (4, 5)

ANKLES = (7, 8)

def _perpendicular(axis, hint):
    value = hint - (hint * axis).sum(-1, keepdim=True) * axis
    fallback = F.one_hot(axis.abs().argmin(-1), num_classes=3).to(axis.dtype)
    fallback = fallback - (fallback * axis).sum(-1, keepdim=True) * axis
    return F.normalize(torch.where(value.norm(dim=-1, keepdim=True) > 1e-05, value, fallback), dim=-1)

def _basis(first, second):
    axis = F.normalize(first, dim=-1)
    across = _perpendicular(axis, second)
    return torch.stack((axis, across, torch.linalg.cross(axis, across, dim=-1)), dim=-1)

def _axis_angle(matrix):
    xx, xy, xz, yx, yy, yz, zx, zy, zz = matrix.flatten(-2).unbind(-1)
    squared = torch.stack((1 + xx + yy + zz, 1 + xx - yy - zz, 1 - xx + yy - zz, 1 - xx - yy + zz), dim=-1).clamp_min(1e-08)
    rows = torch.stack((torch.stack((squared[..., 0], zy - yz, xz - zx, yx - xy), -1), torch.stack((zy - yz, squared[..., 1], yx + xy, xz + zx), -1), torch.stack((xz - zx, yx + xy, squared[..., 2], yz + zy), -1), torch.stack((yx - xy, xz + zx, yz + zy, squared[..., 3]), -1)), dim=-2)
    choose = squared.argmax(-1, keepdim=True)
    quaternion = rows.gather(-2, choose[..., None].expand(*choose.shape, 4)).squeeze(-2)
    quaternion = F.normalize(quaternion, dim=-1)
    quaternion = torch.where(quaternion[..., :1] < 0.0, -quaternion, quaternion)
    vector = quaternion[..., 1:]
    length = vector.norm(dim=-1, keepdim=True)
    factor = 2.0 * torch.atan2(length, quaternion[..., :1]) / length.clamp_min(1e-08)
    return vector * torch.where(length >= 1e-08, factor, 2.0)

class LegDecoder(nn.Module):
    """Decode target ankle positions and orientations before SMPL-X skinning."""

    def __init__(self, body):
        super().__init__()
        self.parents = body.parents[:8]
        self.register_buffer('pelvis', body.rest_joints[0].detach().clone())
        self.register_buffer('offsets', body.joint_offsets[:8].reshape(8, 3).detach().clone())
        self.register_buffer('to_chair', body.model_to_chair.detach().clone())

    def _frames(self, pose, translation):
        local = axis_angle_to_matrix(pose[:, :9])
        rotations = [local[:, 0]]
        centers = [self.pelvis.expand_as(translation)]
        for joint, parent in enumerate(self.parents, start=1):
            rotations.append(rotations[parent] @ local[:, joint])
            centers.append(centers[parent] + rotations[parent] @ self.offsets[joint - 1])
        return ((torch.stack(centers, dim=1) + translation[:, None]) @ self.to_chair.T, torch.stack(rotations, dim=1))

    def targets(self, pose, translation):
        """Get world knees, ankles and ankle orientations, left then right."""
        centers, rotations = self._frames(pose, translation)
        return (centers[:, KNEES], centers[:, ANKLES], self.to_chair @ rotations[:, ANKLES])

    def forward(self, pose, translation, ankle_xyz, ankle_frames, *, knee_hint=None):
        centers, rotations = self._frames(pose, translation)
        hips = centers[:, HIPS]
        reference_knees = centers[:, KNEES] if knee_hint is None else knee_hint
        thigh, shin = (self.offsets[[joint - 1 for joint in KNEES]], self.offsets[[joint - 1 for joint in ANKLES]])
        upper, lower = (thigh.norm(dim=-1), shin.norm(dim=-1))
        a, b = (F.normalize(thigh, dim=-1), F.normalize(shin, dim=-1))
        u = (a[:, 1:] * b[:, 1:]).sum(-1)
        v = a[:, 2] * b[:, 1] - a[:, 1] * b[:, 2]
        w = a[:, 0] * b[:, 0]
        amplitude = (u.square() + v.square()).sqrt().clamp_min(1e-06)
        phase = torch.atan2(v, u)
        minimum_angle = phase.clamp_min(0.0) + 0.002
        maximum_angle = 2.75
        bone_sum = upper.square() + lower.square()
        cross = 2.0 * upper * lower
        maximum_distance = (bone_sum + cross * (w + amplitude * (minimum_angle - phase).cos())).sqrt()
        minimum_distance = (bone_sum + cross * (w + amplitude * (maximum_angle - phase).cos())).sqrt()
        displacement = ankle_xyz - hips
        distance = displacement.norm(dim=-1)
        reachable = (distance >= minimum_distance - 1e-06) & (distance <= maximum_distance + 1e-06)
        direction = F.normalize(torch.where(distance[..., None] > 1e-06, displacement, centers[:, ANKLES] - hips), dim=-1)
        bounded = torch.maximum(torch.minimum(distance, maximum_distance), minimum_distance)
        ankle = hips + bounded[..., None] * direction
        along = (upper.square() + bounded.square() - lower.square()) / (2.0 * bounded)
        outward = (upper.square() - along.square()).clamp_min(1e-09).sqrt()
        pole = _perpendicular(direction, reference_knees - hips)
        knee = hips + along[..., None] * direction + outward[..., None] * pole
        cosine = ((bounded.square() - bone_sum) / cross - w) / amplitude
        flex = phase + cosine.clamp(-1 + 1e-07, 1 - 1e-07).acos()
        zeros = torch.zeros_like(flex)
        knee_angles = torch.stack((flex, zeros, zeros), dim=-1)
        hinge = axis_angle_to_matrix(knee_angles)
        rest_basis = _basis(thigh.expand_as(knee), (hinge @ shin[None, :, :, None]).squeeze(-1))
        hip_global = _basis(knee - hips, ankle - knee) @ rest_basis.transpose(-1, -2)
        parents = [self.parents[joint - 1] for joint in HIPS]
        root_global = self.to_chair @ rotations[:, parents]
        hip_local = root_global.transpose(-1, -2) @ hip_global
        ankle_local = (hip_global @ hinge).transpose(-1, -2) @ ankle_frames
        result = pose.clone()
        result[:, HIPS] = _axis_angle(hip_local)
        result[:, KNEES] = knee_angles
        result[:, ANKLES] = _axis_angle(ankle_local)
        return (result, reachable)
