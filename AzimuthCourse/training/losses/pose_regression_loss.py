"""Pose Regression exact supervision objective extracted from historical training source.

Shared UpperPose network is re-used from azimuth.prediction.unified._core.upper_model.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from azimuth.prediction.unified._core.body import axis_angle_to_matrix
from azimuth.prediction.unified._core.contact_model import contact_geometry_inputs
from azimuth.prediction.unified._core.pose_train import EVAL_JOINTS
from training.losses.upper_surface_training import UpperSurfaceContact as TrainingUpperSurfaceContact

SIDES = ("left", "right")
OUTPUT_ARM = (13, 16, 18, 20, 14, 17, 19, 21)
EVIDENCE_FIELDS = {
    "foot": ("foot_xyz_m", "foot_m"), "hand": ("hand_xyz_m", "hand_m"),
    "palm_normal": ("palm_normal",), "pelvis": ("pelvis_z_m",),
}


def _external_key(evidence, name):
    return next((key for key in EVIDENCE_FIELDS[name] if key in evidence), None)

def perturb_evidence(evidence, generator, *, dropout_probability=.15, spike_probability=.075,
                     jitter_m=(.002, .004)):
    """Independently mask limbs and perturb the observed points, without changing supervision."""
    if not evidence:
        return evidence
    available = {name: _external_key(evidence, name) for name in EVIDENCE_FIELDS}
    first = next((evidence[key] for key in available.values() if key is not None), None)
    if first is None:
        return evidence
    result = dict(evidence)
    drop = torch.rand((len(first), 4), generator=generator, device=first.device) < dropout_probability
    dropped_by_point = dict(foot=drop[:, :2].repeat_interleave(2, dim=1), hand=drop[:, 2:, None],
                            palm_normal=drop[:, 2:])
    for name, dropped in dropped_by_point.items():
        key = available[name]
        if key is None:
            continue
        points = evidence[key]
        valid_key = f"{name}_valid"
        finite = torch.isfinite(points).all(dim=-1)
        known = evidence.get(valid_key, finite)
        mask = known & ~dropped
        result[valid_key] = mask
        if name in ("hand", "foot"):
            result[key] = _perturb_points(points, mask & finite, generator, jitter_m, spike_probability,
                                          palm_patches=name == "hand")
    return result

def _perturb_points(points, valid, generator, jitter_m, spike_probability, *, palm_patches):
    options = dict(device=points.device, dtype=points.dtype, generator=generator)
    jitter_min, jitter_max = jitter_m
    magnitude = jitter_min + (jitter_max - jitter_min) * torch.rand((*valid.shape, 1), **options)
    displacement = magnitude * F.normalize(torch.randn(points.shape, **options), dim=-1)
    jittered = torch.where(valid[..., None], points + displacement, points)
    eligible = valid
    if palm_patches:
        # Wrist estimates receive the ordinary error, but the contact-specific spikes affect skin patches.
        eligible = eligible & (torch.arange(points.shape[-2], device=points.device) > 0)
    flat = eligible.flatten(1)
    draw = torch.rand(flat.shape, **options).masked_fill(~flat, -1.)
    selected = F.one_hot(draw.argmax(dim=1), flat.shape[1]).reshape_as(valid)
    chance, depth = torch.rand((len(points), 2), **options).unbind(dim=1)
    magnitude = -.005 - .003 * depth
    bias = torch.where(chance < spike_probability, magnitude, 0.)
    spike = (selected * eligible) * bias.reshape(-1, *((1,) * (valid.ndim - 1)))
    return jittered + spike[..., None] * points.new_tensor([0., 0., 1.])

def _masked_mean(value, mask):
    while mask.ndim < value.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(value)
    return value.masked_fill(~mask, 0.).sum() / mask.sum().clamp_min(1)

def _match(actual, reference, scale):
    difference = (actual - reference) / scale
    return F.smooth_l1_loss(difference, torch.zeros_like(difference))

def _palm_geometry(surface, joints, indices):
    centers = surface[:, indices].mean(dim=3)
    heel, radial, ulnar = centers.unbind(dim=2)
    handedness = surface.new_tensor([-1., 1.])[None, :, None]
    normal = F.normalize(torch.linalg.cross(radial - heel, ulnar - heel) * handedness, dim=-1)
    return torch.cat((joints[:, [20, 21], None], centers), dim=2), normal

def _rail_geometry(palms, truth, normals, rail_labels, rail_known, asset):
    if "armrests" not in asset:
        if bool(rail_labels.any()):
            raise ValueError("Positive rail labels require registered CAD armrests")
        empty = palms.sum() * 0.
        return empty, empty
    rails = [asset["armrests"][name] for name in SIDES]
    low = palms.new_tensor([[part["x"][0], part["y"][0]] for part in rails])[None, :, None]
    high = palms.new_tensor([[part["x"][1], part["y"][1]] for part in rails])[None, :, None]
    top = palms.new_tensor([part["z"] for part in rails])[None, :, None]

    def geometry(centers):
        xy = centers[..., :2]
        planar = (low - xy).relu() + (xy - high).relu()
        signed_height = centers[..., 2] - top
        distance = (planar.square().sum(dim=-1) + signed_height.square() + 1.e-12).sqrt()
        return planar, signed_height, distance

    planar, gaps, distances = geometry(palms)
    _, ref_gaps, ref_distances = geometry(truth)
    nearest = ref_distances.topk(2, dim=-1, largest=False).indices
    axis_gap = gaps.gather(-1, nearest)
    expected = ref_gaps.gather(-1, nearest)
    outside = planar.norm(dim=-1).gather(-1, nearest)
    height = F.smooth_l1_loss((axis_gap - expected) / .012, torch.zeros_like(axis_gap), reduction="none")
    outside_loss = (outside / .012).square()
    downward = (-normals[..., 2]).clamp(-1., 1.)
    positive = _masked_mean(height + outside_loss, rail_labels) + .25 * _masked_mean(
        F.relu(.55 - downward).square(), rail_labels)

    # Explicit negatives use their reference 3D clearance, capped to protect plausible gestures far away.
    required = ref_distances.amin(dim=-1).clamp(max=.025)
    nearest_predicted = distances.amin(dim=-1)
    negative = _masked_mean((F.relu(required - nearest_predicted) / .012).square(),
                            rail_known & ~rail_labels)
    return positive, negative

def fk_joints(pose, transl, rest, offsets, parents, to_chair):
    """Batched SMPL-X joint FK, matching BodyModel's neutral-shape forward pass."""
    local = axis_angle_to_matrix(pose)
    rotation = [local[..., 0, :, :]]
    positions = [rest[0].expand_as(transl)]
    for index, parent in enumerate(parents, 1):
        parent_rotation = rotation[parent]
        rotation.append(parent_rotation @ local[..., index, :, :])
        positions.append(positions[parent] + (parent_rotation @ offsets[index - 1]))
    return (torch.stack(positions, dim=-2) + transl[..., None, :]) @ to_chair.T

def modify_rgb(images, generator):
    # Appearance jitter preserves the calibrated geometry and labels.
    shape = (*images.shape[:2], 1, 1, 1)
    gain = torch.rand(shape, device=images.device, generator=generator) * .30 + .85
    offset = torch.rand(shape, device=images.device, generator=generator) * .20 - .10
    return (images * gain + offset).clamp(-1., 1.)

def reconstruct_joints(body, pose, transl):
    return fk_joints(pose, transl, body.rest_joints, body.joint_offsets,
                     body.parents, body.model_to_chair)

def _camera_parameters(cameras):
    rotation = cameras[..., :9].reshape(*cameras.shape[:-1], 3, 3)
    translation = cameras[..., 9:12]
    focal = cameras[..., 12:14]
    principal_point = cameras[..., 14:16]
    return rotation, translation, focal, principal_point

def project_joints(joints, cameras):
    """Project B×J×3 chair-frame joints to B×V×J×2 normalized image coordinates."""
    rotation, translation, focal, principal_point = _camera_parameters(cameras)
    camera_points = torch.einsum('bvcd,bjd->bvjc', rotation, joints) + translation[:, :, None]
    depth = camera_points[..., 2]
    epsilon = 1e-6
    safe_depth = torch.where(depth < 0, depth.clamp_max(-epsilon), depth.clamp_min(epsilon))
    pixels = focal[:, :, None] * (camera_points[..., :2] / safe_depth[..., None]) + principal_point[:, :, None]
    return pixels, depth

def upper_loss(model, body, surface_loss, packed, asset, mesh, palm_ids, generator, *,
               evidence, rail_known, thigh_known, pairs, noise):
    images, cameras, pixels, visibility, pose, _, joints, reference, rail, thigh, _ = packed
    rgb = modify_rgb(images, generator)
    cue = perturb_evidence(evidence, noise)
    _, obs = model(rgb, cameras, *contact_geometry_inputs(asset, len(rgb), rgb.device), evidence=cue)
    details = obs['upper']
    q, t = details['final_pose'], details['translation']
    prediction = reconstruct_joints(body, q, t)
    surface = mesh.vertices(q, t)
    ids = palm_ids.reshape(2, 3, -1)
    hands, normals = _palm_geometry(surface, prediction, ids)
    expected, expected_normals = _palm_geometry(reference, joints, ids)
    projected, _ = project_joints(prediction[:, EVAL_JOINTS], cameras)
    visible_upper = visibility & torch.tensor([joint in OUTPUT_ARM for joint in EVAL_JOINTS], device=visibility.device)
    error = F.smooth_l1_loss(projected / .04, pixels / .04, reduction='none').sum(dim=-1)
    reprojection = _masked_mean(error, visible_upper)
    classification_target = torch.where(rail, 0, torch.where(thigh, 1, 2))
    known = rail | thigh | (rail_known & thigh_known)
    if 'armrests' not in asset:
        known = thigh | thigh_known
    classification = _masked_mean(F.cross_entropy(details['logits'].flatten(0, 1), classification_target.flatten(),
                                                   reduction='none').reshape_as(rail), known)
    rail_positive, rail_negative = _rail_geometry(hands[:, :, 1:], expected[:, :, 1:],
                                                  normals, rail, rail_known, asset)
    pair = torch.as_tensor(pairs, dtype=torch.long).reshape(-1, 2)
    a, b = pair.unbind(dim=1)
    hand_delta = _match(hands[a] - hands[b], expected[a] - expected[b], .04) if len(pair) else q.sum() * 0.
    shape, shape_terms = surface_loss.loss(surface, reference, mesh, asset, rail_contact=rail, rail_known=rail_known,
                                          thigh_contact=thigh, thigh_known=thigh_known)
    regularization = details.get('ik_regularization', q.sum() * 0.)
    terms = dict(pose=_match(q[:, OUTPUT_ARM], pose[:, OUTPUT_ARM], .5),
                 joints=_match(prediction[:, OUTPUT_ARM], joints[:, OUTPUT_ARM], .06),
                 wrists=_match(hands[:, :, 0], expected[:, :, 0], .035),
                 palm=_match(hands[:, :, 1:], expected[:, :, 1:], .025),
                 palm_normal=(1. - (normals * expected_normals).sum(dim=-1)).mean(),
                 projection=reprojection, rail_positive=rail_positive, rail_negative=rail_negative,
                 hand_state=classification, pair_hand=hand_delta, surface=shape, ik_regularization=regularization)
    weights = dict(pose=.20, joints=.70, wrists=.42, palm=.45, palm_normal=.11, projection=.30,
                   rail_positive=.28, rail_negative=.20, hand_state=.12, pair_hand=.15,
                   surface=.25, ik_regularization=.015)
    loss = sum(weights[name] * term for name, term in terms.items())
    return loss, {**terms, **shape_terms}
