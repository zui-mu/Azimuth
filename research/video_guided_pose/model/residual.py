"""Multi-view skeleton residuals on the frozen neutral SMPL-X body."""

import torch
from torch import nn
from torch.nn import functional as F

from azimuth.body import MODEL_TO_CHAIR, axis_angle_to_matrix
from .features import NODE_WIDTH, VIEW_WIDTH


def rotation_6d(increment):
    """Orthonormalize the first two columns near the identity."""
    a = increment[..., :3] + increment.new_tensor([1., 0., 0.])
    b = increment[..., 3:] + increment.new_tensor([0., 1., 0.])
    u = F.normalize(a, dim=-1, eps=1e-8)
    transverse = b - (u * b).sum(dim=-1, keepdim=True) * u
    v = F.normalize(transverse, dim=-1, eps=1e-8)
    w = torch.linalg.cross(u, v)
    matrix = torch.stack((u, v, w), dim=-1)
    valid = (a.norm(dim=-1) > 1e-6) & (transverse.norm(dim=-1) > 1e-6)
    return torch.where(valid[..., None, None], matrix, torch.eye(3, dtype=a.dtype, device=a.device))


def matrix_to_axis_angle(matrix):
    """Use the dominant quaternion component to avoid singularities at 0 and pi."""
    a, b, c, d, e, f, g, h, i = matrix.flatten(-2).unbind(-1)
    squares4 = torch.stack((1+a+e+i, 1+a-e-i, 1-a+e-i, 1-a-e+i), dim=-1)
    candidates = torch.stack((
        torch.stack((squares4[..., 0], h-f, c-g, d-b), dim=-1),
        torch.stack((h-f, squares4[..., 1], b+d, c+g), dim=-1),
        torch.stack((c-g, b+d, squares4[..., 2], f+h), dim=-1),
        torch.stack((d-b, c+g, f+h, squares4[..., 3]), dim=-1),
    ), dim=-2)
    dominant = squares4.argmax(dim=-1, keepdim=True)
    quaternion = candidates.gather(-2, dominant[..., None].expand(*dominant.shape, 4)).squeeze(-2)
    quaternion = F.normalize(quaternion, dim=-1)
    quaternion = torch.where(quaternion[..., :1] < 0., -quaternion, quaternion)
    xyz = quaternion[..., 1:]
    half_angle = torch.atan2(xyz.norm(dim=-1, keepdim=True), quaternion[..., :1])
    return xyz * (2. / torch.sinc(half_angle / torch.pi))


def compose_pose(q, t, root_shift_m, rotation_increment, *, preserve_identity=True):
    frame = q.new_tensor(MODEL_TO_CHAIR)
    initial = axis_angle_to_matrix(q[..., :22, :])
    delta = rotation_6d(rotation_increment)
    root = frame.T @ delta[..., 0, :, :] @ frame @ initial[..., 0, :, :]
    local = initial[..., 1:, :, :] @ delta[..., 1:, :, :]
    rotations = torch.cat((root.unsqueeze(-3), local), dim=-3)
    angles = matrix_to_axis_angle(rotations)
    translation = t + root_shift_m @ frame
    if preserve_identity:
        unchanged = (rotation_increment == 0.).all(dim=-1, keepdim=True)
        angles = torch.where(unchanged, q[..., :22, :], angles)
        translation = torch.where((root_shift_m == 0.).all(dim=-1, keepdim=True), t, translation)
    return torch.cat((angles, q[..., 22:, :]), dim=-2), translation, rotations


class ResidualPoseNet(nn.Module):
    def __init__(self, parents):
        super().__init__()
        width = 128
        self.register_buffer("parent_ids", torch.tensor([0, *parents[:21]], dtype=torch.long))
        adjacency = torch.zeros(22, 22)
        for child, parent in enumerate(parents[:21], 1):
            adjacency[parent, child] = 1.
        self.register_buffer("children_average", adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(1.))
        self.register_buffer("node_ids", torch.eye(22))
        self.view = nn.Sequential(nn.Linear(VIEW_WIDTH, 64), nn.SiLU(), nn.Linear(64, 64))
        self.nodes = nn.Sequential(nn.Linear(NODE_WIDTH + 64 + 1 + 22, width), nn.SiLU())
        self.messages = nn.ModuleList(nn.Sequential(
            nn.Linear(4 * width, width), nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, width)
        ) for _ in range(3))
        self.root = nn.Linear(2 * width, 9)
        self.local = nn.Linear(2 * width, 6)
        for head in (self.root, self.local):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, nodes, views, valid):
        weights = valid.unsqueeze(-1) * views[..., -1:].clamp(0., 1.)
        view_nodes = self.view(torch.where(valid.unsqueeze(-1), views, 0.))
        views_present = valid.sum(dim=-2).to(nodes.dtype).unsqueeze(-1)
        fused = (view_nodes * weights).sum(dim=-3) / weights.sum(dim=-3).clamp_min(1.e-8)
        identifiers = self.node_ids.expand(*nodes.shape[:-2], 22, 22)
        h = self.nodes(torch.cat((nodes, fused, views_present / 4., identifiers), dim=-1))
        for message in self.messages:
            pooled = h.mean(dim=-2, keepdim=True).expand_as(h)
            update = torch.cat((h, h.index_select(-2, self.parent_ids), self.children_average @ h, pooled), dim=-1)
            h = h + message(update)
        pooled = h.mean(dim=-2)
        root = self.root(torch.cat((h[..., 0, :], pooled), dim=-1))
        local = self.local(torch.cat((h[..., 1:, :], pooled.unsqueeze(-2).expand_as(h[..., 1:, :])), dim=-1))
        return root[..., :3] * .1, torch.cat((root[..., 3:].unsqueeze(-2), local), dim=-2)
