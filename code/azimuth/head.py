"""Semantically matched surface landmarks for the head of SMPL-X."""

from math import atan2, degrees, hypot

import numpy as np

from .detect import detect_case


# SMPL-X surface anchors from vchoutas/smplx smplx/vertex_ids.py.
HEAD_VERTICES = {"nose": 9120, "left_ear": 6, "right_ear": 616}
HEAD_LANDMARK_INDICES = {"nose": 0, "left_ear": 7, "right_ear": 8}


def head_observations(case_dir, model_path, min_visibility=0.5):
    """Read the three image detections using MediaPipe's head landmarks."""
    return detect_case(case_dir, model_path, min_visibility,
                       landmark_indices=HEAD_LANDMARK_INDICES)


def head_direction(vertices):
    """Estimate chair-space facing from the ear midpoint towards the nose."""
    nose, left, right = np.asarray(vertices)[list(HEAD_VERTICES.values())]
    direction = nose - (left + right) / 2
    length = np.linalg.norm(direction)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Head direction is undefined for the supplied landmarks")
    return direction / length


def head_angles(vertices):
    """Absolute pitch and yaw of the ear-to-nose vector in the chair frame."""
    x, y, z = head_direction(vertices)
    return {"pitch_deg": degrees(atan2(z, hypot(x, y))),
            "yaw_deg": degrees(atan2(x, y))}


def head_direction_error_deg(vertices, reference_vertices):
    """Angular discrepancy between reconstructed and reference facing vectors."""
    a, b = head_direction(vertices), head_direction(reference_vertices)
    return degrees(atan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b)))

