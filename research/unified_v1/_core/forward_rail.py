"""Frozen inference subset of forward_rail.py."""

from math import pi

from types import SimpleNamespace

import torch

from torch.nn import functional as F

from .wrist_decoder import RevisedWristTargets

from .mirror_decoder import SagittalFrame, WRISTS, sagittal_basis

from .body import axis_angle_to_matrix

from .upper_surface import mesh_lookup

from .rail_box import RailBoxSDF, box_sdf, rail_components, segment_box_witness

def configure_rail_mesh(mesh, asset):
    """Attach the two actual CAD solids in the same side order as the targets."""
    solids = {item['name'].lower(): item for item in rail_components(asset)}
    bounds = []
    for side in ('left', 'right'):
        box = solids.get(f'armrest_{side}') or solids.get(f'{side}_armrest')
        bounds.append(None if box is None else (box['min'], box['max']))
    mesh.forward_rail_bounds = tuple(bounds)
    return mesh

def witness_normal(points, low, high):
    """Outward box SDF gradient at any finite point away from edge ties."""
    offset = (points - high).relu() - (low - points).relu()
    inside = torch.cat((low - points, points - high), dim=-1).argmax(dim=-1)
    normal = F.one_hot(inside % 3, 3).to(points) * torch.where(inside < 3, -1.0, 1.0)[..., None]
    return torch.where(offset.abs().amax(dim=-1, keepdim=True) > 0.0, F.normalize(offset, dim=-1), normal)

def candidate_displacement(samples, valid, low, high, palms, *, clearance_m=0.00045, max_shift_m=0.0035):
    """Test a rail-normal displacement and two upward alternatives inside the cap.

    Activation is strict penetration. The positive clearance is the destination for
    a penetrating sample, so an already clear naturally overhanging finger stays put.
    Directions and the selected sample are piecewise discrete. Escape distance,
    skinning, and the second arm solve remain on the differentiable path.
    """
    distances = box_sdf(samples, low[:, None, :], high[:, None, :]).masked_fill(~valid, torch.inf)
    minimum, selected = distances.min(dim=-1)
    point = samples.gather(1, selected[:, None, None].expand(-1, 1, 3)).squeeze(1)
    normal = witness_normal(point, low, high)
    up = normal.new_tensor([0.0, 0.0, 1.0]).expand_as(normal)
    directions = torch.stack((normal, F.normalize(normal + 0.75 * up, dim=-1), up), dim=1)
    direction = directions[:, None, :, :]
    parallel = direction.abs() <= 1e-08
    boundary = torch.where(direction > 0.0, high[:, None, None, :] + clearance_m, low[:, None, None, :] - clearance_m)
    exit = ((boundary - samples[:, :, None, :]) / torch.where(parallel, 1.0, direction)).masked_fill(parallel, torch.inf)
    exit = exit.amin(dim=-1)
    unsafe = distances < 0.0
    needs = exit.masked_fill(~unsafe[..., None], 0.0).amax(dim=1).clamp(0.0, max_shift_m)
    moves = directions * needs[..., None]
    with torch.no_grad():
        moved = samples[:, :, None, :] + moves[:, None, :, :]
        moved_sdf = box_sdf(moved, low[:, None, None, :], high[:, None, None, :])
        residual = (-moved_sdf).relu().masked_fill(~valid[..., None], 0.0).amax(dim=1)
        target_palm = palms[:, :, None, :] + moves[:, None, :, :]
        cover = ((target_palm[..., :2] >= low[:, None, None, :2] - 0.0001) & (target_palm[..., :2] <= high[:, None, None, :2] + 0.0001)).all(dim=-1)
        heights = target_palm[..., 2] - high[:, None, None, 2]
        eligible = (cover & (heights >= -0.0001) & (heights <= 0.01)).sum(dim=1)
        rank = needs + 0.015 * (eligible < 2).to(needs) + 40.0 * residual
        choice = rank.argmin(dim=1)
    shift = moves.gather(1, choice[:, None, None].expand(-1, 1, 3)).squeeze(1)
    shift = shift * (minimum < 0.0)[:, None]
    return (shift, minimum, point, normal)

class SideSamples(RailBoxSDF):
    """Reuse the vetted hand topology with one hand per assigned CAD box."""

    def __init__(self, body, indices):
        super().__init__(body, SimpleNamespace(left_hand=indices, right_hand=indices[:0]))
        self._non_persistent_buffers_set.update(self._buffers)

    def points_and_masks(self, skin, mesh, low, high):
        static = self.world_samples(skin, mesh)
        edges = skin[:, self._storage_indices(self.edges, mesh)]
        with torch.no_grad():
            a, b = edges.unbind(dim=2)
            opened = ((torch.maximum(a, b) > low[:, None, :]) & (torch.minimum(a, b) < high[:, None, :])).all(dim=-1)
            batch, edge = opened.nonzero(as_tuple=True)
        interior, valid = segment_box_witness(edges[batch, edge], low[batch], high[batch])
        dynamic = torch.zeros_like(edges[:, :, 0]).index_put((batch[valid], edge[valid]), interior)
        dynamic_valid = torch.zeros_like(opened).index_put((batch[valid], edge[valid]), valid[valid])
        return (torch.cat((static, dynamic), dim=1), torch.cat((torch.ones_like(static[..., 0], dtype=torch.bool), dynamic_valid), dim=1))

class ForwardRailTargets(RevisedWristTargets):

    def __init__(self, body, contact, regions, *, clearance_m=0.00045, max_shift_m=0.0035):
        super().__init__(body, contact, regions)
        self.rail_samplers = torch.nn.ModuleList([SideSamples(body, group) for group in (contact.left_hand, contact.right_hand)])
        indices = torch.cat([sample.extra_indices for sample in self.rail_samplers]).unique(sorted=True)
        self.register_buffer('rail_sampling_indices', indices, persistent=False)
        self.clearance_m = float(clearance_m)
        self.max_shift_m = float(max_shift_m)

    def rail_avoidance(self, skin, mesh, rails, state):
        active = (state == 0) & (rails[..., 5] > 0.5)
        palm = skin[:, mesh_lookup(mesh, self.patch_ids)].mean(dim=-2)
        zeros = skin.new_zeros((len(skin), 3))
        result = []
        for side, sampler in enumerate(self.rail_samplers):
            use = active[:, side].nonzero().flatten()
            minimum = skin.new_ones(len(skin))
            if not len(use):
                result.append((zeros, minimum, zeros, zeros))
                continue
            geometry = getattr(mesh, 'forward_rail_bounds', None)
            if geometry is None or geometry[side] is None:
                raise ValueError('Active rail requires configure_rail_mesh with its exact CAD box')
            low, high = skin.new_tensor(geometry[side]).expand(len(use), -1, -1).unbind(dim=1)
            points, valid = sampler.points_and_masks(skin[use], mesh, low, high)
            move, gap, witness, normal = candidate_displacement(points, valid, low, high, palm[use, side], clearance_m=self.clearance_m, max_shift_m=self.max_shift_m)
            result.append((zeros.index_copy(0, use, move), minimum.index_copy(0, use, gap), zeros.index_copy(0, use, witness), zeros.index_copy(0, use, normal)))
        return tuple((torch.stack(components, dim=1) for components in zip(*result, strict=True)))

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
        skin = mesh.vertices(provisional, translation)
        shift, gap, witness, outward = self.rail_avoidance(skin, mesh, rails, state)
        thigh_raise = []
        if bool((state == 1).any()):
            for side, (hand_ids, thigh_ids) in enumerate(zip((self.left_hand, self.right_hand), (self.left_thigh, self.right_thigh), strict=True)):
                thigh_gap = self.thigh_gap(skin[:, mesh_lookup(mesh, hand_ids)], skin[:, mesh_lookup(mesh, thigh_ids)])
                thigh_raise.append((0.0005 - thigh_gap).clamp(0.0, 0.008) * (state[:, side] == 1))
            thigh_raise = torch.stack(thigh_raise, dim=1)
        else:
            thigh_raise = goal.new_zeros(goal.shape[:2])
        target = placed.goal + shift
        target = torch.cat((target[..., :2], target[..., 2:] + thigh_raise[..., None]), dim=-1)
        q, elbows, reached = self.solve(pose, joints, rotations, target, visual_frame, swivel, active)
        first = placed.goal[..., 2] - goal[..., 2]
        total = target[..., 2] - goal[..., 2]
        current_normal, current_valid, surface = self.final_support(q, translation, mesh, state, rails, placed)
        return (q, dict(goal=goal, supported_goal=placed.goal, reached=reached, elbow=elbows, wrist_frame=visual_frame, visual_frame=visual_frame, visual_normal=placed.visual_normal, early_support_normal=placed.early_normal, support_normal=placed.placed_normal, final_support_normal=current_normal, early_support_valid=placed.early_valid, support_valid=placed.placed_valid, final_support_valid=current_valid, orientation_height_tradeoff=placed.incompatible, support_patches=placed.count, swivel=swivel, active=active, rail_z_raise=shift[..., 2], thigh_z_raise=thigh_raise, unprotected_rail_gap=gap, first_raise=first.clamp_min(0.0), total_raise=total.clamp_min(0.0), first_vertical_delta=first, total_vertical_delta=total, translation=translation, final_pose=q, final_skin=surface, provisional_pose=provisional, rail_avoidance=shift, rail_sdf_shift=shift, rail_sdf_pre=gap, rail_sdf_witness=witness, rail_sdf_normal=outward))
