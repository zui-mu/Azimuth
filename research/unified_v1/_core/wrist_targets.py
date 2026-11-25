"""Frozen inference subset of decoder.py."""

import torch

from torch import nn

from torch.nn import functional as F

from .body import axis_angle_to_matrix

from .unified_kinematic import _basis, _perpendicular

from .upper_ik import ARM_JOINTS, ELBOWS, SHOULDERS, WRISTS, _rotation_near

from .upper_surface import mesh_lookup, normals

class WristTargets(nn.Module):

    def __init__(self, body, contact):
        super().__init__()
        self.parents = body.parents[:21]
        self.register_buffer('offsets', body.joint_offsets[:21].detach().clone(), persistent=False)
        self.register_buffer('rest_pelvis', body.rest_joints[0].detach().clone(), persistent=False)
        self.register_buffer('to_chair', body.model_to_chair.detach().clone(), persistent=False)
        self.register_buffer('sign', body.template.new_tensor([-1.0, 1.0]), persistent=False)
        self.register_buffer('left_hand', contact.left_hand, persistent=False)
        self.register_buffer('right_hand', contact.right_hand, persistent=False)
        self.register_buffer('left_thigh', contact.left_thigh, persistent=False)
        self.register_buffer('right_thigh', contact.right_thigh, persistent=False)
        self.mapping = nn.Sequential(nn.Linear(55, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 72), nn.SiLU(), nn.Linear(72, 7))
        nn.init.zeros_(self.mapping[-1].weight)
        nn.init.zeros_(self.mapping[-1].bias)

    def frames(self, pose, translation):
        local = axis_angle_to_matrix(pose[:, :22])
        rotations = [local[:, 0]]
        joints = [self.rest_pelvis.expand_as(translation)]
        for joint, parent in enumerate(self.parents, start=1):
            rotation = rotations[parent]
            rotations.append(rotation @ local[:, joint])
            joints.append(joints[parent] + rotation @ self.offsets[joint - 1])
        return ((torch.stack(joints, dim=1) + translation[:, None]) @ self.to_chair.T, self.to_chair @ torch.stack(rotations, dim=1))

    def solve(self, pose, joints, rotations, goal, wrist_frame, swivel, active):
        up = self.offsets[[joint - 1 for joint in ELBOWS]]
        low = self.offsets[[joint - 1 for joint in WRISTS]]
        la, lb = (up.norm(dim=-1), low.norm(dim=-1))
        a, b = (F.normalize(up, dim=-1), F.normalize(low, dim=-1))
        u = a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]
        v = self.sign * (a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0])
        c = a[:, 1] * b[:, 1]
        phase = torch.atan2(v, u)
        amplitude = (u.square() + v.square()).sqrt().clamp_min(1e-06)
        norm = la.square() + lb.square()
        pair = 2.0 * la * lb
        lo = (norm + pair * (c + amplitude * (2.5 - phase).cos())).sqrt()
        hi = (norm + pair * (c + amplitude * (0.025 + phase.clamp_min(0.0) - phase).cos())).sqrt()
        shoulder = joints[:, SHOULDERS]
        displacement = goal - shoulder
        length = displacement.norm(dim=-1)
        direction = F.normalize(torch.where(length[..., None] > 1e-05, displacement, joints[:, WRISTS] - shoulder), dim=-1)
        span = torch.maximum(torch.minimum(length, hi), lo)
        along = (la.square() + span.square() - lb.square()) / (2.0 * span)
        radial = (la.square() - along.square()).clamp_min(1e-09).sqrt()
        pole = _perpendicular(direction, joints[:, ELBOWS] - shoulder)
        spin = axis_angle_to_matrix(direction * swivel[..., None])
        elbow = shoulder + along[..., None] * direction + radial[..., None] * (spin @ pole[..., None]).squeeze(-1)
        wrist = shoulder + span[..., None] * direction
        zeros = torch.zeros_like(span)
        dot = ((span.square() - norm) / pair - c) / amplitude
        flex = (phase + dot.clamp(-1.0 + 1e-07, 1.0 - 1e-07).acos()) * self.sign
        hinge_angles = torch.stack((zeros, flex, zeros), dim=-1)
        hinge = axis_angle_to_matrix(hinge_angles)
        fore = (hinge @ low[None, :, :, None]).squeeze(-1)
        shoulder_global = _basis(elbow - shoulder, wrist - elbow) @ _basis(up.expand_as(fore), fore).transpose(-1, -2)
        parents = tuple((self.parents[j - 1] for j in SHOULDERS))
        shoulder_local = rotations[:, parents].transpose(-1, -2) @ shoulder_global
        wrist_local = (shoulder_global @ hinge).transpose(-1, -2) @ wrist_frame
        changed = torch.cat((_rotation_near(shoulder_local, pose[:, SHOULDERS]), hinge_angles, _rotation_near(wrist_local, pose[:, WRISTS])), dim=1)
        result = pose.clone()
        result[:, ARM_JOINTS] = torch.where(active.repeat(1, 3)[..., None], changed, pose[:, ARM_JOINTS])
        return (result, elbow, wrist)

    def thigh_cue(self, pose, translation, mesh, xy):
        skin = mesh.vertices(pose, translation)
        cues = []
        for side, region in enumerate((self.left_thigh, self.right_thigh)):
            faces = skin[:, mesh_lookup(mesh, region)]
            center = faces.mean(dim=-2)
            normal = normals(faces)
            distance = (center[..., :2] - xy[:, side, None]).norm(dim=-1)
            distance = distance.masked_fill(normal[..., 2] < 0.2, 1.0)
            select = distance.argmin(dim=-1)
            batch = torch.arange(len(skin), device=skin.device)
            known = distance[batch, select] < 0.15
            cues.append(torch.cat((center[batch, select], normal[batch, select], known[:, None]), dim=-1))
        return torch.stack(cues, dim=1)

    @staticmethod
    def thigh_gap(hand, faces):
        a, b, c = faces.unbind(dim=2)
        u, v = (b - a, c - a)
        denom = u[..., 0] * v[..., 1] - v[..., 0] * u[..., 1]
        plane = denom > 1e-08
        factor = torch.where(plane, denom, torch.ones_like(denom)).reciprocal()
        d = hand[:, :, None, :2] - a[:, None, :, :2]
        b1 = (d[..., 0] * v[:, None, :, 1] - d[..., 1] * v[:, None, :, 0]) * factor[:, None, :]
        b2 = (u[:, None, :, 0] * d[..., 1] - u[:, None, :, 1] * d[..., 0]) * factor[:, None, :]
        covered = plane[:, None] & (b1 >= 0.0) & (b2 >= 0.0) & (b1 + b2 <= 1.0)
        z = a[:, None, :, 2] + b1 * u[:, None, :, 2] + b2 * v[:, None, :, 2]
        gap = (hand[..., 2:3] - z).masked_fill(~covered, 1.0)
        return gap.flatten(1).amin(dim=-1)
