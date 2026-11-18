"""Add tightly bounded hip pitch to the local contact correction."""

import torch
from torch import nn

from azimuth.body import JOINT_COUNT, JOINT_INDEX

if __package__:
    from .contact_corrector import ContactCorrector, PITCH_JOINTS, PITCH_LIMITS_DEG
else:
    from contact_corrector import ContactCorrector, PITCH_JOINTS, PITCH_LIMITS_DEG


HIP_PITCH_JOINTS = (JOINT_INDEX['left_hip'], JOINT_INDEX['right_hip'], *PITCH_JOINTS)
HIP_PITCH_LIMITS_DEG = (.45, .45, *PITCH_LIMITS_DEG)
SEAT_REGIONS = ('left_seat', 'right_seat')


class HipContactCorrector(ContactCorrector):
    """Learn local corrections from the predicted seat and foot clearances."""

    def __init__(self, mesh):
        super().__init__(mesh)
        self.pitch_joints = self.pitch_joints.new_tensor(HIP_PITCH_JOINTS)
        self.pitch_limits = self.pitch_limits.new_tensor(HIP_PITCH_LIMITS_DEG).deg2rad()
        self.seat_z = float(mesh.seat_z)
        self.register_buffer('seat_low', mesh.seat_low.detach().clone())
        self.register_buffer('seat_high', mesh.seat_high.detach().clone())
        for name in SEAT_REGIONS:
            indices = getattr(mesh, name).detach().clone().long()
            if not len(indices) or indices.min() < 0 or indices.max() >= self.sample_count:
                raise ValueError(f'Invalid sampled mesh indices for {name}')
            self.register_buffer(name, indices)
        self.head = nn.Sequential(nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 8))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def seat_gaps(self, vertices):
        """Return the two minimum seat clearances with 50 mm for a missing footprint."""
        result = []
        for name in SEAT_REGIONS:
            points = vertices.index_select(1, getattr(self, name))
            xy = points[..., :2]
            inside = ((xy >= self.seat_low) & (xy <= self.seat_high)).all(dim=-1)
            clearance = (points[..., 2] - self.seat_z).masked_fill(~inside, torch.inf).amin(dim=1)
            result.append(torch.where(inside.any(dim=1), clearance, .05))
        return torch.stack(result, dim=1)

    def pitch_offsets(self, q, initial_vertices):
        """Return bounded x-axis angle coordinate increments in native SMPL-X radians."""
        if q.ndim != 3 or q.shape[1:] != (JOINT_COUNT, 3) or len(q) != len(initial_vertices):
            raise ValueError('Expected matching batches of native SMPL-X poses and initial vertices')
        pitch = q.index_select(1, self.pitch_joints)[..., 0]
        gaps = torch.cat((self.foot_gaps(initial_vertices), self.seat_gaps(initial_vertices)), dim=1)
        features = torch.cat((pitch, (gaps / .01).clamp(-5., 5.)), dim=1)
        return self.pitch_limits * torch.tanh(self.head(features))
