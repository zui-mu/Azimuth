"""Stable rotation, coordinate and box-distance primitives extracted from the frozen runtime."""

import numpy as np

from azimuth.core.coordinates import MODEL_TO_CHAIR  # noqa: F401
from azimuth.core.rotations import axis_angle_to_matrix  # noqa: F401


def box_signed_distance(points, box):
    """Euclidean signed distance to a chair component AABB."""
    lo, hi = np.asarray(box["min"]), np.asarray(box["max"])
    delta = np.abs(np.asarray(points) - (lo + hi) / 2) - (hi - lo) / 2
    return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)


__all__ = ["MODEL_TO_CHAIR", "axis_angle_to_matrix", "box_signed_distance"]
