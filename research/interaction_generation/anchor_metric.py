"""Finite-surface metric supervision for the opt-in table anchor experiment."""

import numpy as np
import torch

from .anchor_perception import finite_hits
from .camera_registration import project


HUBER_MM = 20.
CAP_MM = 160.
OFF_FACE_COST = (CAP_MM / HUBER_MM) - .5
MIN_RAY_COSINE = .08
METRIC_WEIGHT = .20


def metric_cost(camera, pixels, triangles, patch):
    """Cost at heatmap pixel centers, with independent validity for a labelled row."""
    size = pixels.shape[:-1]
    cost = np.full(size, OFF_FACE_COST, dtype=np.float32)
    patch = np.asarray(patch, dtype=float).reshape(-1, 3)
    if not len(patch):
        return cost, False
    triangles = np.asarray(triangles, dtype=float)
    normal = np.cross(triangles[0, 1] - triangles[0, 0], triangles[0, 2] - triangles[0, 0])
    normal /= np.linalg.norm(normal)
    center = -np.asarray(camera["R"]).T @ np.asarray(camera["t"])
    uv, _ = project(patch, camera)
    projected = finite_hits(camera, uv, triangles)
    delta = patch - center
    good = ((np.abs(delta @ normal) >= MIN_RAY_COSINE * np.linalg.norm(delta, axis=1)) &
            (np.linalg.norm(projected - patch, axis=1) <= 1.e-6))
    if not good.any():
        return cost, False
    hits = finite_hits(camera, pixels.reshape(-1, 2), triangles)
    rays = hits - center
    valid = (np.isfinite(hits).all(axis=1) &
             (np.abs(rays @ normal) >= MIN_RAY_COSINE * np.linalg.norm(rays, axis=1)))
    if not valid.any():
        return cost, False
    distances = np.linalg.norm(hits[valid, None] - patch[None, good], axis=-1).min(axis=1)
    scaled = np.minimum(distances * 1000, CAP_MM) / HUBER_MM
    cost.ravel()[valid] = np.where(scaled <= 1., .5 * scaled**2, scaled - .5)
    return cost, True


def metric_loss(logits, costs, supervised):
    """Expected cost including all mass outside the finite surface, in FP32."""
    probability = logits.float().flatten(1).softmax(dim=1)
    expected = (probability * costs.float().flatten(1)).sum(dim=1)
    return (expected * supervised).sum() / supervised.sum().clamp_min(1)
