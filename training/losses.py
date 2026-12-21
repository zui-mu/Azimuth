"""Differentiable Expanded objectives in metres, radians and normalized image space."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from azimuth.camera.projection import project_joints
from azimuth.human.kinematics import forward_skeleton, local_rotations
from azimuth.human.pose import pack_pose
from azimuth.human.skinning import skin_vertices
from azimuth.reconstruction.decoding import decode

ENDPOINTS = [4, 5, 7, 8, 10, 11, 18, 19, 20, 21]
MARGIN = .00035


@dataclass(frozen=True)
class Targets:
    q: torch.Tensor
    t: torch.Tensor
    joints: torch.Tensor
    vertices: torch.Tensor


def forward(body, q, t, *, surface=False):
    """Batch the public skeleton/skinning primitives without vmapping scalar validation."""
    def one(local, translation):
        rotations, joints = forward_skeleton(local, body.parents, body.rest_joints, body.joint_offsets)
        if surface:
            points = skin_vertices(body.template, body.pose_basis, body.weights,
                                   local, rotations, joints, body.rest_joints)
        else:
            points = joints
        return (points + translation) @ body.model_to_chair.T

    return torch.vmap(one)(local_rotations(q), t)


def sole_heights(mesh, vertices):
    def minimum(side, part):
        return vertices.index_select(1, getattr(mesh, f"{side}_{part}"))[..., 2].amin(1)
    return torch.stack([torch.minimum(minimum(side, "heel"), minimum(side, "forefoot")) - mesh.floor_z
                        for side in ("left", "right")], 1)


def seat_loss(mesh, vertices, reference):
    errors, labels = [], []
    for indices in (mesh.left_seat, mesh.right_seat):
        ref = reference.index_select(1, indices)
        inside = ((ref[..., :2] >= mesh.seat_low) & (ref[..., :2] <= mesh.seat_high)).all(-1)
        gap = (ref[..., 2] - mesh.seat_z).masked_fill(~inside, torch.inf).amin(1)
        active = (gap >= -.0001) & (gap <= .008)
        labels.append(active)
        predicted = vertices.index_select(1, indices)
        xy = predicted[..., :2]
        miss = (mesh.seat_low - xy).relu() + (xy - mesh.seat_high).relu()
        dz = predicted[..., 2] - mesh.seat_z - torch.where(active, gap, 0.)[:, None]
        errors.append((miss.square().sum(-1) + dz.square()).amin(1) / .01**2)
    mask = torch.stack(labels)
    return torch.where(mask, torch.stack(errors), 0.).sum() / mask.sum().clamp_min(1)


def geometry_terms(mesh, predicted, reference):
    reference = reference.detach()
    # Preserve graph construction order as well as coefficients (float32 accumulation).
    surface = F.smooth_l1_loss(predicted / .05, reference / .05)
    seat = seat_loss(mesh, predicted, reference)
    height = F.smooth_l1_loss(sole_heights(mesh, predicted) / .015,
                              sole_heights(mesh, reference) / .015, beta=.5)
    low, high = mesh.chair_boxes.unbind(1)
    points = predicted[:, :, None, :]
    depth = torch.minimum(points - low + MARGIN, high - points + MARGIN).amin(-1).amax(1).relu()
    return dict(
        surface=surface, height=height, seat=seat,
        chair=(depth / .01).square().sum(-1).mean(),
        ground=((mesh.floor_z + MARGIN - predicted[..., 2].amin(1)).relu() / .01).square().mean())


def reprojection(prediction, reference, visible):
    if visible.dtype != torch.bool or visible.shape != reference.shape[:-1] or prediction.shape != reference.shape:
        raise ValueError("Expected one boolean per projected point")
    delta = (prediction - reference.detach()) / .06
    error = F.smooth_l1_loss(delta, torch.zeros_like(reference), beta=.2, reduction="none").mean(-1)
    return (error * visible).sum() / visible.sum().clamp_min(1)


def combine(position, endpoints, parameter, rotations, projection, surface, height, seat, chair, ground):
    base = position + endpoints + .25 * parameter + .15 * rotations + .15 * projection
    return base + (.25 * surface + .2 * height + .1 * seat + .6 * chair + .8 * ground)


def evaluate(model, normal, body, mesh, tokens, cameras, targets):
    """Return observable numerical intermediates and the original two-graph loss."""
    q, t, raw = decode(model, tokens, normal)
    if not raw.requires_grad:
        raise ValueError("Detached prediction")
    joints = forward(body, q, t)
    gt = targets.joints.detach()
    packed = torch.stack([pack_pose(a, b) for a, b in zip(targets.q.detach(), targets.t.detach(), strict=True)])
    target = (packed - normal["mean"]) / normal["scale"]
    terms = dict(
        position=F.smooth_l1_loss(joints[:, :22] / .10, gt[:, :22] / .10, beta=.2),
        endpoints=F.smooth_l1_loss(joints[:, ENDPOINTS] / .10, gt[:, ENDPOINTS] / .10, beta=.2),
        rotations=F.smooth_l1_loss(local_rotations(q[:, :22]), local_rotations(targets.q.detach()[:, :22]), beta=.2),
        parameter=F.smooth_l1_loss(raw, target, beta=.3))
    prediction, _ = project_joints(joints[:, :22], cameras)
    reference, depth = project_joints(gt[:, :22], cameras)
    visible = (depth > .01) & ((reference >= 0) & (reference < 1)).all(-1)
    terms["projection"] = reprojection(prediction, reference, visible)
    q2, t2, _ = decode(model, tokens, normal)
    vertices = forward(mesh.surface, q2, t2, surface=True)
    terms.update(geometry_terms(mesh, vertices, targets.vertices))
    return dict(**terms, loss=combine(**terms), raw=raw, q=q, t=t, joints=joints, vertices=vertices,
                prediction=prediction, reference=reference, visible=visible, target=target)
