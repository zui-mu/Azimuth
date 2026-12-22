"""Minimal geometry primitive consumed by the course collision verifier."""

import numpy as np


def box_signed_distance(points, box):
    """Euclidean signed distance to a chair component AABB."""
    lo, hi = np.asarray(box["min"]), np.asarray(box["max"])
    delta = np.abs(np.asarray(points) - (lo + hi) / 2) - (hi - lo) / 2
    return np.linalg.norm(np.maximum(delta, 0), axis=-1) + np.minimum(delta.max(axis=-1), 0)
