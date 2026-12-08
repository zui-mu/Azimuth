"""Uncertainty and pair-selection policy for the calibrated-observation study.

All quantities are read from runtime observations only; no truth, no scoring
labels and no sealed reference pose take part in the selection.
"""

from __future__ import annotations

import math

import numpy as np

# Pre-registered in protocol.json; keep these in sync with that file.
PIXEL_NOISE_PX = 5.0
SIGMA_CAP_MM = 400.0
THIRD_RESIDUAL_CAP_PX = 150.0
THIRD_WEIGHT = 0.5
CONF_WEIGHT = 1e-3
MIN_EFFECTIVE_ANGLE_DEG = 2.5
MAX_CONDITION = 1e6


def _projection_jacobian(camera, point):
    """2x3 Jacobian of the pixel projection with respect to the 3-D point."""
    local = camera.R @ np.asarray(point, dtype=float) + camera.t
    x, y, z = local
    if z <= 1e-9:
        return None
    fx, fy = camera.K[0, 0], camera.K[1, 1]
    camera_jacobian = np.array([
        [fx / z, 0.0, -fx * x / (z * z)],
        [0.0, fy / z, -fy * y / (z * z)],
    ], dtype=float)
    return camera_jacobian @ camera.R


def sigma3d_mm(cameras, point, pixel_noise=PIXEL_NOISE_PX):
    """Marginal 3-D position uncertainty (mm) of a pair triangulation.

    ``sigma3d_mm = pixel_noise * sqrt(trace(inv(J^T J))) * 1000`` where ``J``
    stacks the 4x3 projection Jacobians of the pair at the triangulated point.
    Returns ``(sigma_mm, condition_number)``; ``(inf, inf)`` marks a degenerate
    geometry (near-parallel or near-antiparallel rays, or a point behind a
    camera).
    """
    if len(cameras) != 2:
        raise ValueError("sigma3d_mm expects exactly two cameras")
    rows = []
    for camera in cameras:
        block = _projection_jacobian(camera, point)
        if block is None:
            return math.inf, math.inf
        rows.append(block)
    jac = np.vstack(rows)
    normal = jac.T @ jac
    singular = np.linalg.svd(normal, compute_uv=False)
    if singular[-1] <= 1e-18 or not np.isfinite(singular).all():
        return math.inf, math.inf
    condition = float(singular[0] / singular[-1])
    covariance = np.linalg.inv(normal)
    sigma = float(pixel_noise * math.sqrt(max(float(np.trace(covariance)), 0.0)) * 1000.0)
    return sigma, condition


def _omitted_residual(observations, pair_ids, point):
    """Smallest reprojection residual over valid views outside the pair."""
    best = None
    for camera, pixel in observations:
        if camera.id in pair_ids:
            continue
        projected, depth = camera.project(point)
        if depth <= 0:
            continue
        residual = float(np.linalg.norm(projected - pixel))
        best = residual if best is None else min(best, residual)
    return best


def candidate_costs(candidates, observations, weights):
    """Dimensionless cost per candidate (lower is better) plus diagnostics."""
    rows = []
    for index, candidate in enumerate(candidates):
        pair_ids = {camera.id for camera, _ in candidate["pair"]}
        sigma, condition = sigma3d_mm([camera for camera, _ in candidate["pair"]],
                                      candidate["point"])
        effective = min(candidate["angle"], 180.0 - candidate["angle"])
        degenerate = (effective < MIN_EFFECTIVE_ANGLE_DEG
                      or condition > MAX_CONDITION
                      or not np.isfinite(sigma))
        third = _omitted_residual(observations, pair_ids, candidate["point"])
        third_capped = 0.0 if third is None else min(third, THIRD_RESIDUAL_CAP_PX)
        confidence_sum = float(sum(weights[camera.id] for camera, _, _ in candidate["votes"]))
        sigma_cost = 1.0 if degenerate else min(sigma, SIGMA_CAP_MM) / SIGMA_CAP_MM
        cost = (sigma_cost
                + THIRD_WEIGHT * third_capped / THIRD_RESIDUAL_CAP_PX
                - CONF_WEIGHT * confidence_sum / 3.0)
        rows.append({
            "index": index,
            "pair": [camera.id for camera, _ in candidate["pair"]],
            "effective_angle_deg": effective,
            "sigma3d_mm": None if not np.isfinite(sigma) else sigma,
            "condition_number": None if not np.isfinite(condition) else condition,
            "degenerate": bool(degenerate),
            "third_residual_px": third,
            "third_residual_capped_px": third_capped,
            "confidence_sum": confidence_sum,
            "cost": cost,
            "votes": len(candidate["votes"]),
        })
    return rows


def choose(candidates, observations, weights):
    """Return the index of the best candidate, or ``None`` to keep the A choice.

    Pre-registered rules:
    - With only two valid observations, or a single eligible candidate, defer to A.
    - Otherwise rank by the dimensionless cost, tie-broken by larger effective
      angle, then larger confidence sum, then camera ids for determinism.
    """
    if len(observations) < 3 or len(candidates) < 2:
        return None
    max_votes = max(len(candidate["votes"]) for candidate in candidates)
    if max_votes != 2 or sum(len(candidate["votes"]) == 2 for candidate in candidates) < 2:
        return None
    rows = [row for row in candidate_costs(candidates, observations, weights)
            if row["votes"] == 2]
    order = sorted(rows, key=lambda row: (
        row["cost"],
        -row["effective_angle_deg"],
        -row["confidence_sum"],
        tuple(row["pair"]),
    ))
    return order[0]["index"]


def triangulate_point_b(cameras, xy, weights, valid, *, min_parallax_deg=2.5, max_error_px=9.0):
    """Triangulate one joint with the B policy, mirroring ``triangulate_point``."""
    from azimuth.geometry import reconstruct_joint

    visible = {camera.id: index for index, camera in enumerate(cameras) if valid[index]}
    result = reconstruct_joint(
        cameras,
        {name: xy[index] for name, index in visible.items()},
        min_parallax_deg,
        max_error_px,
        observation_weights={name: float(weights[index]) for name, index in visible.items()},
        pair_policy=choose,
    )
    result["visible_views"] = list(visible)
    if result["point_m"] is not None:
        result["reproj_px"] = {
            camera.id: float(np.linalg.norm(camera.project(result["point_m"])[0] - xy[visible[camera.id]]))
            for camera in cameras if camera.id in visible
        }
    return result
