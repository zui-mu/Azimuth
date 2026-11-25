"""Frozen inference subset of mirror_decoder.py."""

from .wrist_targets import WristTargets

from .upper_ik import WRISTS

PATCH_ORDER = ('heel', 'radial', 'ulnar')

SIDES = ('left', 'right')

from math import pi

import torch

from torch import nn

from torch.nn import functional as F

from .body import axis_angle_to_matrix

from .mirror_frame import SagittalFrame, sagittal_basis

from .upper_ik import ELBOWS

from .upper_surface import mesh_lookup

def limit(vector, length):
    return vector * (length / vector.norm(dim=-1, keepdim=True).clamp_min(1e-07)).clamp(max=1.0)

def align_normal(source, desired):
    cross = torch.linalg.cross(source, desired, dim=-1)
    length = cross.norm(dim=-1, keepdim=True)
    cosine = (source * desired).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    fallback = F.one_hot(source.abs().argmin(dim=-1), 3).to(source)
    fallback = torch.linalg.cross(source, fallback, dim=-1)
    axis = F.normalize(torch.where(length > 1e-07, cross, fallback), dim=-1)
    angle = torch.atan2(length, cosine)
    return axis_angle_to_matrix(axis * angle)

def support_wrist_height(goal, palm_z_rel_to_surface, skin_z_rel_to_surface, *, pair):
    """Use a feasible contact height; when the bands conflict, favor skin clearance."""
    valid = palm_z_rel_to_surface.isfinite()
    palms = torch.where(valid, palm_z_rel_to_surface, 0.0)
    first, second = ([0, 0, 1], [1, 2, 2])
    low_offset = torch.minimum(palms[..., first], palms[..., second])
    high_offset = torch.maximum(palms[..., first], palms[..., second])
    present = valid[..., first] & valid[..., second]
    safe = 0.001 - skin_z_rel_to_surface
    if pair:
        lower = torch.maximum(0.004 - low_offset, safe[..., None])
        upper = 0.009 - high_offset
        preferred = goal[..., None]
    else:
        nearest = palms.masked_fill(~valid, 1.0).amin(dim=-1, keepdim=True)
        lower = torch.maximum(0.004 - nearest, safe[..., None]).expand_as(high_offset)
        upper = (0.0085 - nearest).expand_as(high_offset)
        preferred = goal[..., None]
    feasible = present & (lower <= upper)
    closest = torch.maximum(torch.minimum(preferred, upper), lower)
    cost = (closest - preferred).abs().masked_fill(~feasible, torch.inf)
    picked = closest.gather(-1, cost.argmin(dim=-1, keepdim=True)).squeeze(-1)
    any_fit = feasible.any(dim=-1)
    nearest = palms.masked_fill(~valid, 1.0).amin(dim=-1)
    fallback = torch.maximum(torch.where(present.any(dim=-1), 0.007 - nearest, goal), safe)
    return (torch.where(any_fit, picked, fallback), ~any_fit)

def _pair_xy(palms, low, high):
    """Nearest translation which could bring a pair of palm regions onto the finite rail."""
    first, second = ([0, 0, 1], [1, 2, 2])
    lo = low[:, None] - torch.minimum(palms[:, first], palms[:, second])
    hi = high[:, None] - torch.maximum(palms[:, first], palms[:, second])
    valid = (lo <= hi).all(dim=-1)
    shift = torch.maximum(torch.minimum(torch.zeros_like(lo), hi), lo)
    score = shift.square().sum(-1).masked_fill(~valid, torch.inf)
    best = shift[torch.arange(len(shift), device=shift.device), score.argmin(dim=-1)]
    fallback = 0.5 * (low + high) - palms.mean(dim=1)
    return torch.where(valid.any(dim=-1, keepdim=True), best, fallback)

def height_at(xy, faces):
    """Interpolate the uppermost covered top triangle at each XY."""
    a, b, c = faces.unbind(dim=2)
    u, v = (b - a, c - a)
    denominator = u[..., 0] * v[..., 1] - v[..., 0] * u[..., 1]
    valid = denominator > 1e-08
    inv = torch.where(valid, denominator, torch.ones_like(denominator)).reciprocal()
    d = xy[:, :, None] - a[:, None, :, :2]
    r = (d[..., 0] * v[:, None, :, 1] - d[..., 1] * v[:, None, :, 0]) * inv[:, None]
    s = (u[:, None, :, 0] * d[..., 1] - u[:, None, :, 1] * d[..., 0]) * inv[:, None]
    covered = valid[:, None] & (r >= 0.0) & (s >= 0.0) & (r + s <= 1.0)
    h = a[:, None, :, 2] + r * u[:, None, :, 2] + s * v[:, None, :, 2]
    return h.masked_fill(~covered, -torch.inf).amax(dim=-1)

def normals(palms, sign):
    direction = torch.linalg.cross(palms[..., 1, :] - palms[..., 0, :], palms[..., 2, :] - palms[..., 0, :], dim=-1)
    return F.normalize(direction, dim=-1) * sign[None, :, None]

class MirrorWristTargets(WristTargets):
    """Learn a shared side-relative target, then seat the wrist using actual local support."""

    def __init__(self, body, contact, regions):
        super().__init__(body, contact)
        self.register_buffer('patch_ids', torch.tensor([[regions[side][name] for name in PATCH_ORDER] for side in SIDES]), persistent=False)
        self.mapping = nn.Sequential(nn.Linear(48, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.08), nn.Linear(96, 72), nn.SiLU(), nn.Linear(72, 7))
        nn.init.zeros_(self.mapping[-1].weight)
        nn.init.zeros_(self.mapping[-1].bias)

    def canonical_features(self, joints, frame, rails, state, measured, quality, normal, normal_quality, thigh, mirror):
        wrist, elbow = (joints[:, WRISTS], joints[:, ELBOWS])
        displacement = mirror.points(measured, wrist).clamp(-0.25, 0.25) * quality[..., None]
        anchor = wrist + 0.45 * limit(mirror.vectors(displacement[:, :, 0], inverse=True), 0.13)
        mid = torch.cat((0.5 * (rails[..., :2] + rails[..., 2:4]), rails[..., 4:5]), dim=-1)
        rail_features = torch.cat((mirror.points(mid, wrist), rails[..., 2:4] - rails[..., :2], rails[..., 5:]), dim=-1)
        thigh_features = torch.cat((mirror.points(thigh[..., :3], wrist) / 0.25, mirror.vectors(thigh[..., 3:6]), thigh[..., 6:]), dim=-1) * thigh[..., 6:]
        pelvis = joints[:, 0]
        frame6 = mirror.rotations(frame)[..., :2].flatten(-2)
        packed = torch.cat((displacement.flatten(-2) / 0.1, quality, mirror.vectors(normal) * normal_quality[..., None], normal_quality[..., None], mirror.points(elbow, wrist) / 0.25, mirror.points(wrist, pelvis) / 0.5, frame6, rail_features / 0.25, F.one_hot(state, 3).to(wrist.dtype), thigh_features), dim=-1)
        return (packed, anchor)

    def orient_and_place(self, pose, t, mesh, frame, wrist, wanted_frame, proposed, rail, thigh, state):
        skin = mesh.vertices(pose, t)
        palm_indices = mesh_lookup(mesh, self.patch_ids)
        palm = skin[:, palm_indices].mean(dim=-2)
        palm_seed = normals(palm, self.sign)
        visual_rotation = wanted_frame @ frame.transpose(-1, -2)
        desired_normal = (visual_rotation @ palm_seed.unsqueeze(-1)).squeeze(-1)
        down = pose.new_tensor([0.0, 0.0, -1.0]).expand_as(desired_normal)
        thigh_normal = -F.normalize(thigh[..., 3:6], dim=-1)
        use_thigh = (state == 1) & (thigh[..., 6] > 0.5)
        support_normal = torch.where(use_thigh[..., None], thigh_normal, down)
        aligned = F.normalize(torch.lerp(desired_normal, support_normal, 0.9), dim=-1)
        rotation = align_normal(desired_normal, aligned) @ visual_rotation
        placed_frame = rotation @ frame
        oriented_palm = (rotation[:, :, None] @ (palm - wrist[:, :, None]).unsqueeze(-1)).squeeze(-1)
        goal = []
        infeasible = []
        support_count = []
        for side, ids in enumerate((self.left_hand, self.right_hand)):
            hand = skin[:, mesh_lookup(mesh, ids)]
            relative = (rotation[:, side, None] @ (hand - wrist[:, side, None]).unsqueeze(-1)).squeeze(-1)
            p, shelf, point = (oriented_palm[:, side], rail[:, side], proposed[:, side])
            low, high = (shelf[:, :2] + 0.001, shelf[:, 2:4] - 0.001)
            shift = limit(_pair_xy(p[..., :2] + point[:, None, :2], low, high), 0.045)
            is_rail = (state[:, side] == 0) & (shelf[:, 5] > 0.5)
            is_thigh = use_thigh[:, side]
            thigh_ids = (self.left_thigh, self.right_thigh)[side]
            triangles = skin[:, mesh_lookup(mesh, thigh_ids)]
            raw_palm_xy = p[..., :2] + point[:, None, :2]
            covered = height_at(raw_palm_xy, triangles).isfinite()
            thigh_xy = limit(thigh[:, side, :2] - raw_palm_xy.mean(dim=1), 0.024) * (covered.sum(dim=-1, keepdim=True) < 2)
            xy = point[:, :2] + torch.where(is_rail[:, None], shift, thigh_xy * is_thigh[:, None])
            sample_xy = relative[..., :2] + xy[:, None]
            patch_xy = p[..., :2] + xy[:, None]
            in_rail = lambda points: ((points >= shelf[:, None, :2] - 0.0006) & (points <= shelf[:, None, 2:4] + 0.0006)).all(dim=-1)
            rail_skin_gap = relative[..., 2].masked_fill(~in_rail(sample_xy), 1.0).amin(dim=-1) - shelf[:, 4]
            rail_palms = (p[..., 2] - shelf[:, None, 4]).masked_fill(~in_rail(patch_xy), torch.inf)
            rail_goal, rail_bad = support_wrist_height(point[:, 2], rail_palms, rail_skin_gap, pair=True)
            top = height_at(sample_xy, triangles)
            palm_top = height_at(patch_xy, triangles)
            thigh_gap = (relative[..., 2] - top).amin(dim=-1).clamp(max=1.0)
            thigh_goal, thigh_bad = support_wrist_height(point[:, 2], p[..., 2] - palm_top, thigh_gap, pair=False)
            target_z = torch.where(is_rail, rail_goal, torch.where(is_thigh, thigh_goal, point[:, 2]))
            height_limit = torch.where(is_rail, 0.055, 0.07)
            target_z = point[:, 2] + (target_z - point[:, 2]).clamp(-height_limit, height_limit)
            goal.append(torch.cat((xy, target_z[:, None]), dim=-1))
            infeasible.append(torch.where(is_rail, rail_bad, is_thigh & thigh_bad))
            support_count.append(torch.where(is_rail, rail_palms.isfinite().sum(dim=-1), palm_top.isfinite().sum(dim=-1)))
        return (torch.stack(goal, dim=1), placed_frame, support_normal, desired_normal, torch.stack(infeasible, dim=1), torch.stack(support_count, dim=1))

    def forward(self, pose, translation, rails, state, measured, quality, normal, normal_quality, thigh, mesh):
        joints, rotations = self.frames(pose, translation)
        wrist, frame = (joints[:, WRISTS], rotations[:, WRISTS])
        mirror = SagittalFrame(sagittal_basis(rotations[:, 0], joints[:, 2] - joints[:, 1]))
        features, anchor = self.canonical_features(joints, frame, rails, state, measured, quality, normal, normal_quality, thigh, mirror)
        delta, alpha, swing = self.mapping(features).split((3, 3, 1), dim=-1)
        proposed = anchor + 0.17 * mirror.vectors(delta.tanh(), inverse=True)
        visual_frame = axis_angle_to_matrix(1.2 * mirror.axial(alpha.tanh(), inverse=True)) @ frame
        swivel = pi / 4.0 * mirror.swivel(swing.squeeze(-1).tanh())
        active = (state == 1) | (state == 0) & (rails[..., 5] > 0.5)
        target, world_frame, support, visual_normal, incompatible, patches = self.orient_and_place(pose, translation, mesh, frame, wrist, visual_frame, proposed, rails, thigh, state)
        provisional, _, _ = self.solve(pose, joints, rotations, target, world_frame, swivel, active)
        rail_raise, thigh_raise, unprotected = self.contact_clearance(provisional, translation, mesh, rails)
        correction = rail_raise * (state == 0) + thigh_raise * (state == 1)
        final_target = torch.cat((target[..., :2], target[..., 2:] + correction[..., None]), dim=-1)
        q, elbows, reached = self.solve(pose, joints, rotations, final_target, world_frame, swivel, active)
        return (q, dict(goal=proposed, supported_goal=target, reached=reached, elbow=elbows, wrist_frame=world_frame, visual_frame=visual_frame, visual_normal=visual_normal, support_normal=support, orientation_height_tradeoff=incompatible, support_patches=patches, swivel=swivel, active=active, rail_z_raise=rail_raise * (state == 0), thigh_z_raise=thigh_raise * (state == 1), unprotected_rail_gap=unprotected, translation=translation, final_pose=q))
