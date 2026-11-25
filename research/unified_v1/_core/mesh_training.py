"""Frozen inference subset of mesh_training.py."""

import torch

from torch import nn

from .body import BodyModel, JOINT_COUNT

from .collision import _body_regions

class _BodySubset(nn.Module):
    """Reuse the official local skinning path with a preindexed surface."""
    forward = BodyModel.forward

    def __init__(self, body, indices):
        super().__init__()
        self.parents = body.parents
        for name in ('rest_joints', 'joint_offsets', 'model_to_chair'):
            self.register_buffer(name, getattr(body, name))
        self.register_buffer('template', body.template.index_select(0, indices))
        self.register_buffer('weights', body.weights.index_select(0, indices))
        basis = body.pose_basis.reshape(len(body.template), 3, -1)
        self.register_buffer('pose_basis', basis.index_select(0, indices).flatten(0, 1))

class MeshTraining(nn.Module):
    """Apply geometry supervision to a deterministic subset of SMPL-X vertices."""

    def __init__(self, body, chair, *, representative_count=768, extra_indices=()):
        super().__init__()
        if representative_count < 1 or not len(body.template):
            raise ValueError('Expected at least one representative body vertex')
        size = len(body.template)
        stride_samples = torch.arange(min(size, representative_count), device=body.template.device)
        stride_samples = stride_samples * size // len(stride_samples)
        regions = {f'{side}_{part}': torch.as_tensor(ids, device=body.template.device, dtype=torch.long) for side, body_parts in _body_regions(body.template).items() for part, ids in body_parts.items()}
        if not all((ids.numel() for ids in regions.values())):
            raise ValueError('Could not identify every left/right seat, heel and forefoot contact region')
        extra = torch.as_tensor(extra_indices, device=body.template.device, dtype=torch.long)
        vertex_indices = torch.cat((stride_samples, extra.flatten(), *regions.values())).unique(sorted=True)
        self.register_buffer('vertex_indices', vertex_indices)
        for name, ids in regions.items():
            self.register_buffer(name, torch.searchsorted(vertex_indices, ids))
        self.surface = _BodySubset(body, vertex_indices)
        self.floor_z = float(chair['floor_z'])
        seat = chair['seat_contact']
        self.seat_z = float(seat['z'])
        self.register_buffer('seat_low', body.template.new_tensor((seat['x'][0], seat['y'][0])))
        self.register_buffer('seat_high', body.template.new_tensor((seat['x'][1], seat['y'][1])))
        boxes = [[box['min'], box['max']] for box in chair['collision_boxes']]
        self.register_buffer('chair_boxes', body.template.new_tensor(boxes).reshape(-1, 2, 3))

    def vertices(self, q, t):
        """Return B×V×3 chair-frame points in metres for native SMPL-X parameters."""
        if q.ndim != 3 or q.shape[1:] != (JOINT_COUNT, 3) or t.shape != (len(q), 3):
            raise ValueError('Expected B×55×3 native axis angles and B×3 native translations')
        vertices, _ = torch.vmap(self.surface)(q, t)
        return vertices
