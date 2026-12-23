"""Target Decoder training objectives extracted from the historical forward-rail training source."""

from __future__ import annotations

import torch
from torch.nn import functional as F

from azimuth.prediction.unified._core.upper_surface import mesh_lookup
from training.losses.pose_regression_loss import TrainingUpperSurfaceContact


SIDES = ("left", "right")
WRISTS = (20, 21)
ELBOWS = (18, 19)
FROZEN = [index for index in range(55) if index not in (16, 17, 18, 19, 20, 21)]
LOSS = dict(final_wrist_z=0.32, proposed_xy=1.15, final_xy=0.85, final_world_wrist=1.15,
            elbow=0.72, palm_contact=0.62, surface=0.65, whole_hand_clearance=1.75,
            sdf_buffer=1.50, sdf_inside=12.0, second_palm_ceiling=0.35,
            rail_wrist_xy=0.18, rail_wrist_rotation=0.22,
            total_positive_raise=0.28, combined_valve=0.46)
GRADIENT_TERMS = ("first_positive_raise", "total_positive_raise", "palm_contact",
                  "whole_hand_clearance", "sdf_inside", "second_palm_ceiling",
                  "avoidance", "combined_valve")


def strongest_norm(penalty):
    flat = penalty.flatten(1)
    if not flat.shape[1] or not len(flat):
        return flat.sum()
    strongest = flat.topk(min(8, flat.shape[1]), dim=1).values
    return 0.5 * (strongest[:, 0] + strongest.mean(dim=1)).mean()


def rail_sdf_terms(distances, margin):
    buffer = (margin - distances.clamp_min(0.0)).relu() / 0.004
    inside = (-distances).relu() / 0.003
    return strongest_norm(buffer.square()), strongest_norm(inside.square())


def valve_penalty(first, avoidance):
    return first.relu() + avoidance.norm(dim=-1)


def total_upward(first, second):
    return first.relu() + second.relu()


def input_batch(batch, states=None):
    fields = ("pose", "translation", "rails", "state", "measured", "quality",
              "normal", "normal_quality", "thigh")
    values = [torch.stack([example[key] for example in batch]) for key in fields]
    if states is not None:
        values[3] = states
    return values


def _masked_mean(value, mask):
    mask = mask.bool()
    return value[mask].mean() if bool(mask.any()) else value.sum() * 0.0


def match(actual, reference, tolerance, mask):
    mask = mask.bool()
    if not bool(mask.any()):
        return actual.sum() * 0.0
    return F.smooth_l1_loss(actual[mask] / tolerance, reference[mask] / tolerance)


def training_loss(decoder, resources, entries, noise=None, loss_weights=None,
                  *, arm_torso_loss=None, arm_torso_weight=0.0):
    weights = LOSS if loss_weights is None else loss_weights
    if set(weights) != set(LOSS):
        raise ValueError("Decoder loss_weights fields differ from training_loss terms")
    items = [entry["item"] for entry in entries]
    furniture = items[0]["row"].furniture
    mesh, asset = resources.meshes[furniture], resources.assets[furniture]
    values = input_batch(entries)
    translation, state = values[1], values[3]
    if noise is not None:
        values[4] = values[4] + 0.00075 * torch.randn(values[4].shape, generator=noise) * values[5][..., None]
    pose, trace = decoder(*values, mesh)
    with torch.no_grad():
        surface = torch.stack([item["surface"] for item in items])
        reference = torch.stack([item["pose"] for item in items])
        reference_t = torch.stack([item["translation"] for item in items])
        ref_joints, ref_frames = decoder.frames(reference, reference_t)
    predicted = mesh.vertices(pose, translation)
    joints, frames = decoder.frames(pose, translation)
    active = trace["active"]
    assert bool(active.any())
    known = torch.ones_like(active)
    shape, details = resources.contact.loss(
        predicted, surface, mesh, asset, rail_contact=state == 0, thigh_contact=state == 1,
        rail_known=known, thigh_known=known)
    first = trace["supported_goal"][..., 2] - trace["goal"][..., 2]
    second = trace["rail_avoidance"].norm(dim=-1) + trace["thigh_z_raise"]
    lift = total_upward(first, second)
    from training.losses.wrist_objectives import palm_fit
    from training.losses.rail_objectives import rail_palm_ceiling
    parts = dict(
        final_wrist_z=match(joints[:, WRISTS, 2:3], ref_joints[:, WRISTS, 2:3], 0.020, active),
        proposed_xy=match(trace["goal"][..., :2], ref_joints[:, WRISTS, :2], 0.016, active),
        final_xy=match(joints[:, WRISTS, :2], ref_joints[:, WRISTS, :2], 0.016, active),
        final_world_wrist=match(frames[:, WRISTS], ref_frames[:, WRISTS], 0.20, active),
        elbow=match(joints[:, ELBOWS], ref_joints[:, ELBOWS], 0.024, active),
        palm_contact=palm_fit(predicted, surface, decoder, mesh, asset, state), surface=shape,
        total_positive_raise=(lift[active] / 0.020).square().mean() if bool(active.any()) else lift.sum() * 0.0,
        first_positive_raise=(first.relu()[active] / 0.020).square().mean() if bool(active.any()) else first.sum() * 0.0,
        whole_hand_clearance=details["hand_rail_clearance"] + details["hand_thigh_clearance"],
    )
    rail = state == 0
    provisional = mesh.vertices(trace["provisional_pose"], translation)
    early = resources.rail_box.distances(provisional, mesh, asset)[rail.any(dim=1)]
    late = resources.rail_box.distances(predicted, mesh, asset)
    early_buffer, early_inside = rail_sdf_terms(early, resources.rail_margin)
    late_buffer, late_inside = rail_sdf_terms(late, resources.rail_margin)
    movement = valve_penalty(first, trace["rail_avoidance"])
    parts.update(
        sdf_buffer=0.5 * early_buffer + 0.5 * late_buffer,
        sdf_inside=early_inside + 0.5 * late_inside,
        combined_valve=(movement[rail] / 0.003).square().mean() if bool(rail.any()) else movement.sum() * 0.0,
        avoidance=(trace["rail_avoidance"].norm(dim=-1)[rail] / 0.003).square().mean() if bool(rail.any()) else first.sum() * 0.0,
        second_palm_ceiling=rail_palm_ceiling(predicted, decoder, mesh, asset, state, resources.palm_ceiling),
        rail_wrist_xy=match(joints[:, WRISTS, :2], ref_joints[:, WRISTS, :2], 0.016, rail),
        rail_wrist_rotation=match(frames[:, WRISTS], ref_frames[:, WRISTS], 0.20, rail),
    )
    total = sum(parts[key] * weight for key, weight in weights.items())
    arm_details = {}
    if arm_torso_loss is not None:
        full_reference, _ = torch.vmap(resources.body)(reference, reference_t)
        full_predicted, _ = torch.vmap(resources.body)(pose, translation)
        arm_value, arm_details = arm_torso_loss(full_predicted, full_reference, state)
        parts["arm_torso"] = arm_value
        total = total + float(arm_torso_weight) * arm_value
        parts.update({key: value for key, value in arm_details.items() if key != "arm_torso"})
    return total, {**parts, **details}
