"""Learn small, reference-free pitch corrections for foot contact."""

import torch
from torch import nn

from azimuth.body import JOINT_COUNT, JOINT_INDEX


PITCH_JOINTS = tuple(JOINT_INDEX[name] for name in (
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_foot', 'right_foot',
))
PITCH_LIMITS_DEG = (1., 1., 2., 2., 1.5, 1.5)
FOOT_REGIONS = ('left_heel', 'left_forefoot', 'right_heel', 'right_forefoot')


class ContactCorrector(nn.Module):
    """Read an initial sampled body mesh and change only six axis-angle entries."""

    def __init__(self, mesh):
        super().__init__()
        self.floor_z = float(mesh.floor_z)
        self.sample_count = int(mesh.vertex_indices.numel())
        self.register_buffer('pitch_joints', torch.tensor(PITCH_JOINTS, dtype=torch.long))
        self.register_buffer('pitch_limits', torch.tensor(PITCH_LIMITS_DEG).deg2rad())
        for name in FOOT_REGIONS:
            indices = getattr(mesh, name).detach().clone().long()
            if not len(indices) or indices.min() < 0 or indices.max() >= self.sample_count:
                raise ValueError(f'Invalid sampled mesh indices for {name}')
            self.register_buffer(name, indices)

        self.head = nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 6))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def foot_gaps(self, vertices):
        """Return signed minimum heel and forefoot clearance in metres, left first."""
        if vertices.ndim != 3 or vertices.shape[1:] != (self.sample_count, 3):
            raise ValueError('Expected a batch of chair-frame vertices in MeshTraining sample order')
        height = vertices[..., 2]
        return torch.stack([height.index_select(1, getattr(self, region)).amin(dim=1)
                            for region in FOOT_REGIONS], dim=1) - self.floor_z

    def pitch_offsets(self, q, initial_vertices):
        """Return bounded additions to the native pitch coordinates, in radians."""
        if q.ndim != 3 or q.shape[1:] != (JOINT_COUNT, 3) or len(q) != len(initial_vertices):
            raise ValueError('Expected matching batches of native SMPL-X poses and initial vertices')
        pitch = q.index_select(1, self.pitch_joints)[..., 0]
        gaps = (self.foot_gaps(initial_vertices) / .01).clamp(-5., 5.)
        offsets = self.head(torch.cat((pitch, gaps), dim=1))
        return self.pitch_limits * torch.tanh(offsets)

    def forward(self, q, t, initial_vertices):
        if t.shape != (len(q), 3):
            raise ValueError('Expected one native translation vector per pose')
        offsets = self.pitch_offsets(q, initial_vertices)
        result = q.clone()
        result[:, self.pitch_joints, 0] = q[:, self.pitch_joints, 0] + offsets
        return result, t
