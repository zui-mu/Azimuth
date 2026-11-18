"""Paired validation of single-image upper-body points and calibrated triangulation."""

import math

import torch

from azimuth.training.geometry_pose_net import project_joints, triangulate_joints


JOINT_NAMES = (
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
)
MIN_DIRECTION_SHIFT_PX = 2.


def _mean(values, mask):
    selected = values[mask]
    return float(selected.mean(dtype=torch.float64)) if selected.numel() else None


def _paired_2d(predicted, prior, visible):
    return {
        'count': int(visible.sum()),
        'predicted_px': _mean(predicted, visible),
        'training_mean_px': _mean(prior, visible),
        'baseline_minus_prediction_px': _mean(prior - predicted, visible),
        'fraction_better_than_mean': _mean(predicted < prior, visible),
    }


def _swap_scores(correct, prior, wrong, donor, target_shift, predicted_shift, direction, matched):
    informative = matched & (target_shift >= MIN_DIRECTION_SHIFT_PX)
    return {
        'count': int(matched.sum()),
        'correct_px': _mean(correct, matched),
        'training_mean_px': _mean(prior, matched),
        'swapped_vs_original_px': _mean(wrong, matched),
        'swapped_vs_donor_px': _mean(donor, matched),
        'mean_target_displacement_px': _mean(target_shift, matched),
        'mean_predicted_displacement_px': _mean(predicted_shift, matched),
        'informative_count': int(informative.sum()),
        'direction_agreement': _mean(direction, informative),
        'fraction_closer_to_donor': _mean(donor < wrong, informative),
    }


def _triangulation_scores(tri_error, mean_error, eligible, valid, oracle_error, oracle_valid):
    paired = eligible & valid
    oracle = eligible & oracle_valid
    count = int(eligible.sum())
    supported = int(paired.sum())
    return {
        'eligible_count': count,
        'triangulated_count': supported,
        'coverage': supported / count if count else None,
        'with_mean_fallback_mm': _mean(torch.where(valid, tri_error, mean_error), eligible),
        'training_mean_mm': _mean(mean_error, eligible),
        'paired_triangulated_mm': _mean(tri_error, paired),
        'paired_training_mean_mm': _mean(mean_error, paired),
        'true_pixel_oracle_count': int(oracle.sum()),
        'true_pixel_oracle_mm': _mean(oracle_error, oracle),
    }


@torch.no_grad()
def summarize(points, confidence, targets, visible, cameras, joints, mean_joints,
              triple_indices, pose_ids, camera_ids, image_size=(192, 144), confidence_threshold=.5):
    """Score normalized image points and metre-scale chair-frame joints.

    Image arrays use pose/view/joint/xy order. Confidence is a probability.
    Ground-truth visibility proxies define paired scoring support and the oracle.
    Predicted triangulation uses image points, confidence and calibration alone.
    """
    pose_ids, camera_ids = list(pose_ids), list(camera_ids)
    shape = (len(pose_ids), len(camera_ids), len(JOINT_NAMES))
    triples = [tuple(triple) for triple in triple_indices]
    if (len(pose_ids) < 2 or len(set(pose_ids)) != shape[0] or len(set(camera_ids)) != shape[1]
            or not triples or any(len(triple) != 3 or len(set(triple)) != 3
                or not all(0 <= view < shape[1] for view in triple) for triple in triples)):
        raise ValueError('Expected unique pose/camera IDs and nonempty triples of three distinct views')
    if (len(image_size) != 2 or not all(math.isfinite(edge) and edge > 0 for edge in image_size)
            or not .0 < confidence_threshold <= 1.):
        raise ValueError('Expected positive image dimensions and a confidence threshold in (0, 1]')

    points, confidence, targets, cameras, joints, mean_joints = (
        torch.as_tensor(array, dtype=torch.float64, device='cpu')
        for array in (points, confidence, targets, cameras, joints, mean_joints)
    )
    visible = torch.as_tensor(visible, dtype=torch.bool, device='cpu')
    if (points.shape != (*shape, 2) or targets.shape != points.shape or confidence.shape != shape
            or visible.shape != shape or cameras.shape != (shape[1], 16)
            or joints.shape != (shape[0], shape[2], 3) or mean_joints.shape != (shape[2], 3)):
        raise ValueError('Unexpected pose/view/joint dimensions in evaluation arrays')
    if (not all(torch.isfinite(array).all() for array in (points, confidence, targets, cameras, joints, mean_joints))
            or not ((confidence >= 0.) & (confidence <= 1.)).all() or not (cameras[:, 12:14] > 0.).all()):
        raise ValueError('Expected finite points/calibrations, probabilities and positive camera focal lengths')

    pixel_scale = points.new_tensor(image_size)
    prior_pixels, _ = project_joints(mean_joints[None], cameras[None])
    original_error = ((points - targets) * pixel_scale).norm(dim=-1)
    prior_error = ((prior_pixels - targets) * pixel_scale).norm(dim=-1)
    two_dimensional = _paired_2d(original_error, prior_error, visible)
    two_dimensional['by_joint'] = {
        name: _paired_2d(original_error[..., i], prior_error[..., i], visible[..., i])
        for i, name in enumerate(JOINT_NAMES)
    }

    # Use a cyclic donor among validation poses with the view index held fixed.
    donor_indices = torch.arange(shape[0]).roll(-1)
    swapped = points[donor_indices]
    desired_shift = (targets[donor_indices] - targets) * pixel_scale
    estimated_shift = (swapped - points) * pixel_scale
    swap_values = (original_error, prior_error, ((swapped - targets) * pixel_scale).norm(dim=-1),
                   ((swapped - targets[donor_indices]) * pixel_scale).norm(dim=-1),
                   desired_shift.norm(dim=-1), estimated_shift.norm(dim=-1),
                   (desired_shift * estimated_shift).sum(-1) > 0., visible & visible[donor_indices])
    same_camera_swap = _swap_scores(*swap_values)
    same_camera_swap['minimum_direction_target_shift_px'] = MIN_DIRECTION_SHIFT_PX
    same_camera_swap['donor_by_pose'] = {name: pose_ids[index] for name, index in zip(pose_ids, donor_indices)}
    same_camera_swap['by_joint'] = {
        name: _swap_scores(*(array[..., i] for array in swap_values)) for i, name in enumerate(JOINT_NAMES)
    }

    mean_error = (mean_joints - joints).norm(dim=-1) * 1000.
    rows = []
    by_triplet = []
    for triple in triples:
        views = list(triple)
        input_points = points[:, views]
        input_cameras = cameras[views].unsqueeze(0).expand(shape[0], -1, -1)
        certainty = confidence[:, views]
        in_frame = ((input_points >= 0.) & (input_points < 1.)).all(dim=-1)
        weights = torch.where((certainty >= confidence_threshold) & in_frame, certainty, 0.)
        predicted_joints, valid = triangulate_joints(input_points, input_cameras, weights)
        true_visible = visible[:, views]
        eligible = true_visible.sum(dim=1) >= 2
        oracle_joints, oracle_valid = triangulate_joints(targets[:, views], input_cameras, true_visible.double())
        tri_error = (predicted_joints - joints).norm(dim=-1) * 1000.
        oracle_error = (oracle_joints - joints).norm(dim=-1) * 1000.
        row = (tri_error, mean_error, eligible, valid, oracle_error, oracle_valid)
        rows.append(row)
        by_triplet.append({'camera_ids': [camera_ids[view] for view in views], **_triangulation_scores(*row)})
    pooled = tuple(torch.stack(column) for column in zip(*rows))
    three_dimensional = _triangulation_scores(*pooled)
    three_dimensional['confidence_threshold'] = confidence_threshold
    three_dimensional['by_triplet'] = by_triplet
    three_dimensional['by_joint'] = {
        name: _triangulation_scores(*(array[..., i] for array in pooled)) for i, name in enumerate(JOINT_NAMES)
    }
    return {
        'image_size': list(image_size),
        'pose_ids': pose_ids,
        'camera_ids': camera_ids,
        'joint_names': list(JOINT_NAMES),
        'two_dimensional': two_dimensional,
        'same_camera_swap': same_camera_swap,
        'three_dimensional': three_dimensional,
    }
