"""Frozen inference subset of wrist_decoder.py."""

from dataclasses import dataclass

from math import pi

import torch

from torch.nn import functional as F

from .mirror_decoder import MirrorWristTargets, SagittalFrame, WRISTS, _pair_xy, height_at, limit, normals, sagittal_basis, support_wrist_height

from .body import axis_angle_to_matrix

from .upper_surface import mesh_lookup

RAIL_PADDING_M = 0.0006

BOUNDARY_WIDTH_M = 0.002

BOUNDARY_HEIGHT_TEMP_M = 0.004

def rail_membership(xy, low, high):
    lower, upper = (low[:, None] - RAIL_PADDING_M, high[:, None] + RAIL_PADDING_M)
    return ((xy >= lower) & (xy <= upper)).all(dim=-1)

def finite_rail_min(xy, height, low, high):
    """Keep the hard rail footprint and add a soft finite-boundary XY derivative.

    The winning vertex supplies the exact height derivative. Only XY from the
    nearby soft rectangle contributes to the surrogate derivative.
    """
    mask = rail_membership(xy, low, high)
    hard = height.masked_fill(~mask, 1.0).amin(dim=-1)
    if torch.is_grad_enabled() and xy.requires_grad:
        signed = torch.cat((xy - low[:, None], high[:, None] - xy), dim=-1) + RAIL_PADDING_M
        log_membership = F.logsigmoid(signed / BOUNDARY_WIDTH_M).sum(dim=-1)
        log_weight = log_membership - height.detach() / BOUNDARY_HEIGHT_TEMP_M
        soft = -BOUNDARY_HEIGHT_TEMP_M * torch.logsumexp(log_weight, dim=-1)
        hard = hard + torch.where(mask.any(dim=-1), soft - soft.detach(), 0.0)
    return (hard, mask)

def thigh_surface(xy, faces):
    """Return top height, upward normal, and coverage at every proposed palm patch.

    The nearest upward triangle center is also returned so that the caller can
    make a bounded lateral fallback and then query the surface again.
    """
    a, b, c = faces.unbind(dim=2)
    u, v = (b - a, c - a)
    normal = torch.linalg.cross(u, v, dim=-1)
    determinant = normal[..., 2]
    usable = determinant > 1e-08
    denominator = torch.where(usable, determinant, torch.ones_like(determinant))
    inverse = denominator.reciprocal()
    d = xy[:, :, None] - a[:, None, :, :2]
    p = (d[..., 0] * v[:, None, :, 1] - d[..., 1] * v[:, None, :, 0]) * inverse[:, None]
    q = (u[:, None, :, 0] * d[..., 1] - u[:, None, :, 1] * d[..., 0]) * inverse[:, None]
    coverage = usable[:, None] & (p >= 0.0) & (q >= 0.0) & (p + q <= 1.0)
    elevated = a[:, None, :, 2] + p * u[:, None, :, 2] + q * v[:, None, :, 2]
    height, choose = elevated.masked_fill(~coverage, -torch.inf).max(dim=-1)
    centers = faces.mean(dim=2)
    distance = (xy[:, :, None] - centers[:, None, :, :2]).square().sum(dim=-1)
    nearest = distance.masked_fill(~usable[:, None], torch.inf).argmin(dim=-1)
    valid = height.isfinite()
    which = torch.where(valid, choose, nearest)
    batch = torch.arange(len(xy), device=xy.device)[:, None]
    direction = F.normalize(normal[batch, which], dim=-1)
    default = xy.new_tensor([0.0, 0.0, 1.0])
    direction = torch.where(usable.any(dim=-1)[:, None, None], direction, default)
    return (height, direction, valid, centers[batch, nearest])

def palm_support(upward, coverage):
    normal = (upward * coverage[..., None]).sum(dim=1)
    normal = torch.where(coverage.any(dim=1)[:, None], normal, upward.mean(dim=1))
    return -F.normalize(normal, dim=-1)

@dataclass(frozen=True)
class Placement:
    goal: torch.Tensor
    early_normal: torch.Tensor
    placed_normal: torch.Tensor
    early_valid: torch.Tensor
    placed_valid: torch.Tensor
    visual_normal: torch.Tensor
    incompatible: torch.Tensor
    count: torch.Tensor

class RevisedWristTargets(MirrorWristTargets):
    """Keep the learned wrist orientation throughout both analytic arm solves."""

    def orient_and_place(self, pose, t, mesh, frame, wrist, wanted_frame, proposed, rail, thigh, state):
        skin = mesh.vertices(pose, t)
        palm_indices = mesh_lookup(mesh, self.patch_ids)
        palm = skin[:, palm_indices].mean(dim=-2)
        palm_seed = normals(palm, self.sign)
        rotation = wanted_frame @ frame.transpose(-1, -2)
        visual_normal = (rotation @ palm_seed.unsqueeze(-1)).squeeze(-1)
        oriented_palm = (rotation[:, :, None] @ (palm - wrist[:, :, None]).unsqueeze(-1)).squeeze(-1)
        targets, early_normals, placed_normals, early_valid, placed_valid = ([], [], [], [], [])
        incompatible, counts = ([], [])
        down = proposed.new_tensor([0.0, 0.0, -1.0]).expand_as(proposed[:, 0])
        for side, ids in enumerate((self.left_hand, self.right_hand)):
            hand = skin[:, mesh_lookup(mesh, ids)]
            relative = (rotation[:, side, None] @ (hand - wrist[:, side, None]).unsqueeze(-1)).squeeze(-1)
            p, shelf, point = (oriented_palm[:, side], rail[:, side], proposed[:, side])
            low, high = (shelf[:, :2], shelf[:, 2:4])
            rail_active = (state[:, side] == 0) & (shelf[:, 5] > 0.5)
            thigh_active = state[:, side] == 1
            shift = limit(_pair_xy(p[..., :2] + point[:, None, :2], low + 0.001, high - 0.001), 0.045)
            thigh_ids = (self.left_thigh, self.right_thigh)[side]
            faces = skin[:, mesh_lookup(mesh, thigh_ids)]
            raw_palm_xy = p[..., :2] + point[:, None, :2]
            _, raw_normal, raw_valid, nearest = thigh_surface(raw_palm_xy, faces)
            center = raw_palm_xy.mean(dim=1)
            closest = (nearest[..., :2] - center[:, None]).square().sum(dim=-1).argmin(dim=-1)
            fallback = nearest[torch.arange(len(nearest), device=nearest.device), closest, :2]
            thigh_shift = limit(fallback - center, 0.024) * (raw_valid.sum(dim=-1, keepdim=True) < 2)
            xy = point[:, :2] + torch.where(rail_active[:, None], shift, thigh_shift * thigh_active[:, None])
            sample_xy = relative[..., :2] + xy[:, None]
            patch_xy = p[..., :2] + xy[:, None]
            rail_skin, _ = finite_rail_min(sample_xy, relative[..., 2], low, high)
            patch_mask = rail_membership(patch_xy, low, high)
            rail_gap = rail_skin - shelf[:, 4]
            rail_palms = (p[..., 2] - shelf[:, None, 4]).masked_fill(~patch_mask, torch.inf)
            rail_goal, rail_bad = support_wrist_height(point[:, 2], rail_palms, rail_gap, pair=True)
            top = height_at(sample_xy, faces)
            palm_top, local_normal, local_valid, _ = thigh_surface(patch_xy, faces)
            thigh_gap = (relative[..., 2] - top).amin(dim=-1).clamp(max=1.0)
            thigh_goal, thigh_bad = support_wrist_height(point[:, 2], p[..., 2] - palm_top, thigh_gap, pair=False)
            selected = torch.where(rail_active, rail_goal, torch.where(thigh_active, thigh_goal, point[:, 2]))
            vertical_limit = torch.where(rail_active, 0.055, 0.07)
            z = point[:, 2] + (selected - point[:, 2]).clamp(-vertical_limit, vertical_limit)
            targets.append(torch.cat((xy, z[:, None]), dim=-1))
            early_normals.append(torch.where(thigh_active[:, None], palm_support(raw_normal, raw_valid), down))
            placed_normals.append(torch.where(thigh_active[:, None], palm_support(local_normal, local_valid), down))
            early_valid.append(rail_active | thigh_active & raw_valid.any(dim=-1))
            placed_valid.append(rail_active | thigh_active & local_valid.any(dim=-1))
            incompatible.append(torch.where(rail_active, rail_bad, thigh_active & thigh_bad))
            counts.append(torch.where(rail_active, patch_mask.sum(dim=-1), local_valid.sum(dim=-1) * thigh_active))
        return Placement(torch.stack(targets, dim=1), torch.stack(early_normals, dim=1), torch.stack(placed_normals, dim=1), torch.stack(early_valid, dim=1), torch.stack(placed_valid, dim=1), visual_normal, torch.stack(incompatible, dim=1), torch.stack(counts, dim=1))

    def contact_clearance(self, provisional, translation, mesh, rails):
        skin = mesh.vertices(provisional, translation)
        rail_shift, thigh_shift, rail_gap = ([], [], [])
        for side, ids in enumerate((self.left_hand, self.right_hand)):
            hand = skin[:, mesh_lookup(mesh, ids)]
            support = rails[:, side]
            nearest, covering = finite_rail_min(hand[..., :2], hand[..., 2], support[:, :2], support[:, 2:4])
            nearest = torch.where((support[:, 5] > 0.5) & covering.any(dim=-1), nearest - support[:, 4], 1.0)
            rail_shift.append((0.001 - nearest).clamp(0.0, 0.03))
            rail_gap.append(nearest)
            thigh_ids = (self.left_thigh, self.right_thigh)[side]
            gap = self.thigh_gap(hand, skin[:, mesh_lookup(mesh, thigh_ids)])
            thigh_shift.append((0.0005 - gap).clamp(0.0, 0.008))
        return (torch.stack(rail_shift, dim=1), torch.stack(thigh_shift, dim=1), torch.stack(rail_gap, dim=1))

    def final_support(self, pose, translation, mesh, state, rails, placement):
        if not bool((state == 1).any()):
            return (placement.placed_normal, placement.placed_valid, None)
        vertices = mesh.vertices(pose, translation)
        patches = vertices[:, mesh_lookup(mesh, self.patch_ids)].mean(dim=-2)
        updated, valid = ([], [])
        for side, ids in enumerate((self.left_thigh, self.right_thigh)):
            _, upward, covers, _ = thigh_surface(patches[:, side, :, :2], vertices[:, mesh_lookup(mesh, ids)])
            thigh_active = state[:, side] == 1
            has_surface = covers.any(dim=-1)
            taken = thigh_active & has_surface
            updated.append(torch.where(taken[:, None], palm_support(upward, covers), placement.placed_normal[:, side]))
            valid.append(taken | (state[:, side] == 0) & (rails[:, side, 5] > 0.5))
        return (torch.stack(updated, dim=1), torch.stack(valid, dim=1), vertices)

    def forward(self, pose, translation, rails, state, measured, quality, normal, normal_quality, thigh, mesh):
        joints, rotations = self.frames(pose, translation)
        wrist, frame = (joints[:, WRISTS], rotations[:, WRISTS])
        mirror = SagittalFrame(sagittal_basis(rotations[:, 0], joints[:, 2] - joints[:, 1]))
        features, anchor = self.canonical_features(joints, frame, rails, state, measured, quality, normal, normal_quality, thigh, mirror)
        delta, alpha, swing = self.mapping(features).split((3, 3, 1), dim=-1)
        goal = anchor + 0.17 * mirror.vectors(delta.tanh(), inverse=True)
        visual_frame = axis_angle_to_matrix(1.2 * mirror.axial(alpha.tanh(), inverse=True)) @ frame
        swivel = pi / 4.0 * mirror.swivel(swing.squeeze(-1).tanh())
        active = (state == 1) | (state == 0) & (rails[..., 5] > 0.5)
        placed = self.orient_and_place(pose, translation, mesh, frame, wrist, visual_frame, goal, rails, thigh, state)
        provisional, _, _ = self.solve(pose, joints, rotations, placed.goal, visual_frame, swivel, active)
        rail_raise, thigh_raise, unprotected_gap = self.contact_clearance(provisional, translation, mesh, rails)
        rail_raise = rail_raise * (state == 0)
        thigh_raise = thigh_raise * (state == 1)
        extra = rail_raise + thigh_raise
        target = torch.cat((placed.goal[..., :2], placed.goal[..., 2:] + extra[..., None]), dim=-1)
        q, elbows, reached = self.solve(pose, joints, rotations, target, visual_frame, swivel, active)
        first = placed.goal[..., 2] - goal[..., 2]
        total = target[..., 2] - goal[..., 2]
        current_normal, current_valid, surface = self.final_support(q, translation, mesh, state, rails, placed)
        return (q, dict(goal=goal, supported_goal=placed.goal, reached=reached, elbow=elbows, wrist_frame=visual_frame, visual_frame=visual_frame, visual_normal=placed.visual_normal, early_support_normal=placed.early_normal, support_normal=placed.placed_normal, final_support_normal=current_normal, early_support_valid=placed.early_valid, support_valid=placed.placed_valid, final_support_valid=current_valid, orientation_height_tradeoff=placed.incompatible, support_patches=placed.count, swivel=swivel, active=active, rail_z_raise=rail_raise, thigh_z_raise=thigh_raise, unprotected_rail_gap=unprotected_gap, first_raise=first.clamp_min(0.0), total_raise=total.clamp_min(0.0), first_vertical_delta=first, total_vertical_delta=total, translation=translation, final_pose=q, final_skin=surface))
