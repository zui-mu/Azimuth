"""Confirm predicted foot states against calibrated image geometry and the floor."""

from itertools import combinations, product

import torch

from azimuth.training.geometry_pose_net import project_joints, triangulate_joints


PARAMETER_GRID = {
    'max_pair_error_mm': (6., 12., 20.),
    'ground_distance_mm': (6., 10., 15.),
    'min_measured_lift_mm': (8., 5., 3.),
    'max_height_difference_mm': (8., 15., 22.),
    'min_probability': (.65, .50, .40),
    'minimum_lift_stations': (2, 1),
}


@torch.no_grad()
def make_evidence(logits, normalized_height, leg, ankle_valid, pixels, confidence, cameras, prior, floor_z):
    """Cache the best two-ray consistency and plane distance for heel/forefoot stations."""
    sole = leg.reshape(-1, 10, 4)[:, 6:]
    points = prior[6:] + .10 * sole[..., :3]
    valid = sole[..., 3].bool() & (sole[..., :3].abs() < 3.).all(-1)
    pixels, confidence = pixels[:, :, 6:], confidence[:, :, 6:]
    projected, depth = project_joints(points, cameras)
    offset = projected - pixels
    support = ((confidence >= .20) & ((pixels >= 0.) & (pixels < 1.)).all(-1)
               & (depth > .02) & (offset.norm(dim=-1) < .022))
    reprojection = (offset / cameras[:, :, None, 12:14]).norm(dim=-1) * depth
    pair_error = torch.full_like(points[..., 2], torch.inf)
    for first, second in combinations(range(cameras.shape[1]), 2):
        views = [first, second]
        weight = torch.where(support[:, views], confidence[:, views].square(), 0.)
        reconstructed, triangulates = triangulate_joints(pixels[:, views], cameras[:, views], weight)
        lateral_error = reprojection[:, views].amax(dim=1)
        height_disagreement = (reconstructed[..., 2] - points[..., 2]).abs()
        error = torch.maximum(lateral_error, height_disagreement)
        pair_error = torch.minimum(pair_error, error.masked_fill(~triangulates, torch.inf))
    probability, state = logits.softmax(dim=-1).max(dim=-1)
    return {
        'clearance_mm': (1000. * (points[..., 2] - floor_z)).unflatten(-1, (2, 2)),
        'pair_error_mm': (1000. * pair_error.masked_fill(~valid, torch.inf)).unflatten(-1, (2, 2)),
        'ankle_valid': ankle_valid,
        'probability': probability,
        'state': state,
        'height_mm': 50. * normalized_height,
    }


def apply_gate(evidence, params):
    """Accept supported ground/left/right states without modifying the predicted state."""
    clearance = evidence['clearance_mm']
    reliable = evidence['pair_error_mm'] <= params['max_pair_error_mm']
    measured_contacts = reliable & (clearance.abs() <= params['ground_distance_mm'])
    grounded = measured_contacts.any(-1)
    above_floor = reliable & (clearance >= params['min_measured_lift_mm'])
    station_count = reliable.sum(-1)
    raised = ((station_count >= params['minimum_lift_stations'])
              & (above_floor.sum(-1) == station_count)
              & ((station_count == 2) | evidence['ankle_valid']))
    measured_height = clearance.masked_fill(~reliable, torch.inf).amin(-1)
    estimated_height = evidence['height_mm']
    raised &= (estimated_height > 5.) & ((measured_height - estimated_height).abs() <= params['max_height_difference_mm'])
    agrees = torch.stack((grounded.all(-1), raised[:, 0] & grounded[:, 1], grounded[:, 0] & raised[:, 1]), dim=1)
    enough_probability = evidence['probability'] >= params['min_probability']
    return enough_probability & agrees.gather(1, evidence['state'][:, None]).squeeze(1)


def summarize_gate(evidence, labels, accepted):
    state = evidence['state']
    ground = labels == 0
    correct = state == labels
    total = len(state)
    return {
        'cases': total,
        'accepted_cases': int(accepted.sum()),
        'accepted_correct': int((accepted & correct).sum()),
        'accepted_correct_lifts': int((accepted & correct & ~ground).sum()),
        'accepted_wrong_lifts': int((accepted & ~correct & ~ground & (state != 0)).sum()),
        'accepted_false_ground_lifts': int((accepted & ground & (state != 0)).sum()),
        'ground_cases': int(ground.sum()),
        'raised_cases': int((~ground).sum()),
        'unknown_cases': int((~accepted).sum()),
        'coverage': float(accepted.sum()) / max(total, 1),
    }


def calibrate_gate(evidence, labels, *, max_false_ground_rate=.10):
    """Select on development labels by false-ground cap, recovered lifts, and correct coverage."""
    if len(labels) == 0:
        raise ValueError('Gate calibration needs development labels')
    ground_count = int((labels == 0).sum())
    cap = int(ground_count * max_false_ground_rate)
    best = None
    for values in product(*PARAMETER_GRID.values()):
        params = dict(zip(PARAMETER_GRID, values, strict=True))
        accepted = apply_gate(evidence, params)
        summary = summarize_gate(evidence, labels, accepted)
        false = summary['accepted_false_ground_lifts']
        wrong = summary['accepted_wrong_lifts']
        score = (false <= cap, -max(false - cap, 0), summary['accepted_correct_lifts'],
                 summary['accepted_correct'], -wrong, -false, -summary['accepted_cases'])
        if best is None or score > best[0]:
            best = score, params, summary
    _, params, summary = best
    summary.update(
        max_false_ground_lifts=cap,
        max_false_ground_rate=max_false_ground_rate,
        constraint_satisfied_with_lift_coverage=(ground_count > 0 and summary['accepted_false_ground_lifts'] <= cap
                                                 and summary['accepted_correct_lifts'] > 0),
    )
    return params, summary
