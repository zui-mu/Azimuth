"""Runtime mesh subset and surface used by the expanded refinement objective.

Training loss methods are intentionally not migrated; only the construction and
surface geometry actually used by inference are retained.
"""

import torch
from torch import nn

from azimuth.human.body import BodyModel
from azimuth.human.regions import body_regions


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
    """Deterministic subset surface and chair buffers used by the refiner."""

    def __init__(self, body, chair, *, representative_count=768):
        super().__init__()
        if representative_count < 1 or not len(body.template):
            raise ValueError('Expected at least one representative body vertex')
        size = len(body.template)
        stride_samples = torch.arange(min(size, representative_count), device=body.template.device)
        stride_samples = stride_samples * size // len(stride_samples)
        regions = {f'{side}_{part}': torch.as_tensor(ids, device=body.template.device, dtype=torch.long)
                   for side, body_parts in body_regions(body.template).items() for part, ids in body_parts.items()}
        if not all(ids.numel() for ids in regions.values()):
            raise ValueError('Could not identify every left/right seat, heel and forefoot contact region')
        vertex_indices = torch.cat((stride_samples, *regions.values())).unique(sorted=True)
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
