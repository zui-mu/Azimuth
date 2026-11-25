"""Frozen inference subset of upper_surface.py."""

import torch

from torch import nn

from torch.nn import functional as F

from .body import JOINT_INDEX

SIDES = ('left', 'right')

PATCHES = ('heel', 'radial', 'ulnar')

def spaced(indices, cap):
    if not len(indices):
        raise ValueError('Cannot sample an empty SMPL-X region')
    if len(indices) <= cap:
        return indices
    choose = torch.linspace(0, len(indices) - 1, cap, device=indices.device).long()
    return indices[choose]

def mesh_lookup(mesh, ids):
    positions = torch.searchsorted(mesh.vertex_indices, ids)
    if bool((positions >= len(mesh.vertex_indices)).any()) or not torch.equal(mesh.vertex_indices[positions], ids):
        raise ValueError('The MeshTraining extra indices must include UpperSurfaceContact.extra_indices')
    return positions

def normals(triangles):
    edges = triangles[..., 1:, :] - triangles[..., :1, :]
    return F.normalize(torch.linalg.cross(edges[..., 0, :], edges[..., 1, :]), dim=-1)

class UpperSurfaceContact(nn.Module):
    """Use SMPL-X skinning regions to train contact and one-sided separation."""

    def __init__(self, body, palm_regions):
        super().__init__()
        weights = body.weights.detach()
        template = body.template.detach()
        triangles = torch.as_tensor(body.faces, dtype=torch.long, device=weights.device)
        all_ids = []
        torso = weights[:, [0, 3, 6, 9, 12, 13, 14]].sum(dim=1) > 0.55
        torso_faces = spaced(triangles[torso[triangles].all(dim=-1)], 160)
        self.register_buffer('torso_faces', torso_faces)
        all_ids.append(torso_faces.flatten())
        for index, side in enumerate(SIDES):
            elbow = JOINT_INDEX[f'{side}_elbow']
            wrist = JOINT_INDEX[f'{side}_wrist']
            wrist_center, elbow_center = body.rest_joints[[wrist, elbow]]
            arm = wrist_center - elbow_center
            along = (template - elbow_center) @ arm / arm.square().sum()
            arm_weight = weights[:, [elbow, wrist]].sum(1)
            forearm = spaced(((arm_weight > 0.45) & (along >= 0.1) & (along < 0.85)).nonzero().flatten(), 40)
            fingers = list(range(25 + 15 * index, 40 + 15 * index))
            hand = (weights[:, [wrist, *fingers]].sum(dim=-1) > 0.5).nonzero().flatten()
            thigh_weight = weights[:, [1 + index, 4 + index]].sum(1) > 0.35
            thigh = spaced(triangles[thigh_weight[triangles].all(dim=-1)], 144)
            ids = [torch.as_tensor(palm_regions[side][part], dtype=torch.long, device=weights.device) for part in PATCHES]
            if any((not len(region) for region in ids)):
                raise ValueError(f'Empty palm patch on {side}')
            for name, region in (('hand', hand), ('forearm', forearm), ('thigh', thigh)):
                self.register_buffer(f'{side}_{name}', region)
                all_ids.append(region.flatten())
            for part, region in zip(PATCHES, ids, strict=True):
                self.register_buffer(f'{side}_{part}', region)
                all_ids.append(region)
        self.register_buffer('extra_indices', torch.cat(all_ids).unique(sorted=True))
