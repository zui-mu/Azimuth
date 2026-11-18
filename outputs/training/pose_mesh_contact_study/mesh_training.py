"""Differentiable vertex, collision, and labeled contact losses for Azimuth."""

import torch
from torch import nn
from torch.nn import functional as F

from azimuth.body import BodyModel, JOINT_COUNT
from azimuth.collision import TRIANGLE_TOLERANCE_M, _body_regions


MESH_SCALE_M = .05
CONTACT_SCALE_M = .01
REFERENCE_CONTACT_LIMIT_M = .008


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


def _masked_contact_mean(squared_error, labels):
    return torch.where(labels, squared_error, 0.).sum() / labels.sum().clamp_min(1)


class MeshTraining(nn.Module):
    """Apply geometry supervision to a deterministic subset of SMPL-X vertices."""

    def __init__(self, body, chair, *, representative_count=768):
        super().__init__()
        if representative_count < 1 or not len(body.template):
            raise ValueError('Expected at least one representative body vertex')
        size = len(body.template)
        stride_samples = torch.arange(min(size, representative_count), device=body.template.device)
        stride_samples = stride_samples * size // len(stride_samples)
        regions = {f'{side}_{part}': torch.as_tensor(ids, device=body.template.device, dtype=torch.long)
                   for side, body_parts in _body_regions(body.template).items() for part, ids in body_parts.items()}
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

    def vertices(self, q, t):
        """Return B×V×3 chair-frame points in metres for native SMPL-X parameters."""
        if q.ndim != 3 or q.shape[1:] != (JOINT_COUNT, 3) or t.shape != (len(q), 3):
            raise ValueError('Expected B×55×3 native axis angles and B×3 native translations')
        vertices, _ = torch.vmap(self.surface)(q, t)
        return vertices

    def _reference_contact(self, minimum_gap):
        labeled = (minimum_gap >= -TRIANGLE_TOLERANCE_M) & (minimum_gap <= REFERENCE_CONTACT_LIMIT_M)
        return torch.where(labeled, minimum_gap, 0.), labeled

    def losses(self, predicted, reference):
        """Return five scalar terms. Reference gap masks use only target geometry.

        The smooth-L1 surface term is normalized by 50 mm; squared penetration
        and contact distances are normalized by 10 mm. Vertex sampling makes
        this training objective complementary to the full triangle evaluation.
        """
        if (predicted.ndim != 3 or predicted.shape[1:] != (len(self.vertex_indices), 3)
                or predicted.shape != reference.shape or not len(predicted)):
            raise ValueError('Expected matching nonempty B×sampled_V×3 meshes')
        reference = reference.detach()
        mesh = F.smooth_l1_loss(predicted / MESH_SCALE_M, reference / MESH_SCALE_M)
        floor_depth = (self.floor_z - predicted[..., 2].amin(dim=1) - TRIANGLE_TOLERANCE_M).relu()
        floor_penetration = (floor_depth / CONTACT_SCALE_M).square().mean()
        low, high = self.chair_boxes.unbind(dim=1)
        points = predicted[:, :, None, :]
        depth = torch.minimum(points - low, high - points).amin(dim=-1)
        chair_depth = (depth.amax(dim=1) - TRIANGLE_TOLERANCE_M).relu()
        chair_penetration = (chair_depth / CONTACT_SCALE_M).square().sum(dim=-1).mean()

        seat_errors, seat_labels, sole_errors, sole_labels = [], [], [], []
        for side in ('left', 'right'):
            seat_idx = getattr(self, f'{side}_seat')
            ref = reference.index_select(1, seat_idx)
            in_footprint = ((ref[..., :2] >= self.seat_low) & (ref[..., :2] <= self.seat_high)).all(dim=-1)
            ref_seat_gap = (ref[..., 2] - self.seat_z).masked_fill(~in_footprint, torch.inf).amin(dim=1)
            gap, active = self._reference_contact(ref_seat_gap)
            pred = predicted.index_select(1, seat_idx)
            xy = pred[..., :2]
            xy_miss = (self.seat_low - xy).relu() + (xy - self.seat_high).relu()
            z_error = pred[..., 2] - self.seat_z - gap[:, None]
            squared_distance = xy_miss.square().sum(dim=-1) + z_error.square()
            seat_errors.append(squared_distance.amin(dim=1) / CONTACT_SCALE_M**2)
            seat_labels.append(active)
            for part in ('heel', 'forefoot'):
                region = getattr(self, f'{side}_{part}')
                ref_gap = reference.index_select(1, region)[..., 2].amin(dim=1) - self.floor_z
                pred_gap = predicted.index_select(1, region)[..., 2].amin(dim=1) - self.floor_z
                gap, active = self._reference_contact(ref_gap)
                sole_errors.append(((pred_gap - gap) / CONTACT_SCALE_M).square())
                sole_labels.append(active)

        return {'mesh': mesh,
                'chair_penetration': chair_penetration,
                'floor_penetration': floor_penetration,
                'seat_contact': _masked_contact_mean(torch.stack(seat_errors), torch.stack(seat_labels)),
                'sole_contact': _masked_contact_mean(torch.stack(sole_errors), torch.stack(sole_labels))}
