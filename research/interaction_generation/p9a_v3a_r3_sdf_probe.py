"""Independent pointwise oracle for the r3 admission audit.

Float32 coordinate arithmetic selects the actual interpolation cell. The
eight voxel values are then interpolated and differentiated in float64.
This module neither calls the production sampler nor imports the optimizer.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GridReference:
    index_xyz: tuple
    cell_xyz: tuple
    border_xyz: tuple
    corners_zyx: np.ndarray
    value_m: float
    gradient: np.ndarray

    @property
    def branch(self):
        return self.cell_xyz, self.border_xyz


def grid_reference(volume, position, origin, last, *, dtype=np.float32, control_cell_xyz=None):
    """Read eight ZYX voxels and differentiate their trilinear polynomial."""
    dims = np.array(volume.shape[-3:][::-1])
    if len(volume.shape) != 5 or volume.shape[:2] != (1, 1) or np.any(dims < 2):
        raise ValueError("Expected a fixed [1,1,Z,Y,X] grid with at least two nodes per axis.")
    point, lower, upper = (np.asarray(value, dtype=dtype) for value in (position, origin, last))
    if not all(value.shape == (3,) and np.isfinite(value).all() for value in (point, lower, upper)):
        raise ValueError("Expected finite XYZ coordinates and grid bounds.")
    span = upper - lower
    if np.any(span <= 0):
        raise ValueError("Grid extent must be positive on each axis.")

    # align_corners=True and padding_mode=border. Preserve the operation order
    # of the runtime cast and each coordinate transform, especially near knots.
    scale = (dims - 1).astype(dtype)
    normalized = 2 * (point - lower) / span - 1
    index = (normalized + 1) * .5 * scale
    border = np.where(index <= 0, -1, np.where(index >= scale, 1, 0))
    clamped = np.clip(index, 0, scale)
    cell = np.minimum(np.floor(clamped).astype(int), dims-2)
    if control_cell_xyz is not None:
        # Negative control evaluates an explicitly incorrect neighboring cell
        # at the same coordinate. The normal probe always uses the floor.
        control = np.asarray(control_cell_xyz, dtype=int)
        if control.shape != (3,) or np.any(control < 0) or np.any(control > dims-2):
            raise ValueError("Control cell lies outside the voxel lattice.")
        cell = control
    x, y, z = cell
    corners = volume[0, 0, z:z+2, y:y+2, x:x+2]
    if hasattr(corners, "detach"):
        corners = corners.detach().cpu().numpy()
    corners = np.asarray(corners, dtype=np.float64)
    u, v, w = clamped.astype(np.float64) - cell
    xw, yw, zw = (np.array([1-f, f]) for f in (u, v, w))
    value = np.einsum("zyx,z,y,x->", corners, zw, yw, xw)
    delta = np.array([-1., 1.])
    gradient = np.array([
        np.einsum("zyx,z,y,x->", corners, zw, yw, delta),
        np.einsum("zyx,z,y,x->", corners, zw, delta, xw),
        np.einsum("zyx,z,y,x->", corners, delta, yw, xw),
    ]) * (scale.astype(np.float64) / span) * (border == 0)
    return GridReference(tuple(map(float, index)), tuple(map(int, cell)), tuple(map(int, border)),
                         corners, float(value), gradient)


def polygon_vertices(halfplanes):
    """Recover convex polygon vertices by intersecting its declared halfplanes."""
    lines = np.asarray(halfplanes, dtype=np.float64)
    lines = lines[np.any(lines[:, :2], axis=1)]
    points = []
    for i, a in enumerate(lines):
        for b in lines[i+1:]:
            normals = np.stack((a[:2], b[:2]))
            if abs(np.linalg.det(normals)) > 1e-12:
                point = np.linalg.solve(normals, -np.array([a[2], b[2]]))
                if np.min(lines[:, :2] @ point + lines[:, 2]) >= -1e-10:
                    if not any(np.linalg.norm(point - other) <= 1e-10 for other in points):
                        points.append(point)
    if len(points) < 3:
        raise ValueError("Expected a bounded polygon with at least three vertices.")
    polygon = np.asarray(points)
    local = polygon - polygon.mean(axis=0)
    return polygon[np.argsort(np.arctan2(local[:, 1], local[:, 0]))]


@dataclass(frozen=True)
class CadReference:
    sdf_m2: float
    barrier_m2: float
    sdf_gradient_m: np.ndarray
    barrier_gradient_m: np.ndarray
    branch: tuple
    winners: tuple

    @property
    def total_gradient_m(self):
        return self.sdf_gradient_m + self.barrier_gradient_m

    @property
    def total_m2(self):
        return self.sdf_m2 + self.barrier_m2


def _finite_distance(p, polygon):
    start = polygon
    delta = np.roll(polygon, -1, axis=0) - start
    rel = p - start
    if np.all(delta[:, 0]*rel[:, 1] - delta[:, 1]*rel[:, 0] >= 0):
        return 0., np.zeros(2)
    across = np.clip(np.einsum("ij,ij->i", rel, delta) / (delta**2).sum(axis=1), 0., 1.)
    to_point = rel - across[:, None]*delta
    nearest = to_point[np.argmin((to_point**2).sum(axis=1))]
    distance = np.linalg.norm(nearest)
    return distance, nearest / distance


def cad_reference(position, sample, *, margin_m, origin, normal, tangents, polygons, active,
                  floor_m, barrier_weight, pad_extra_m, taper_m):
    """Differentiate the declared SDF hinge and the max of finite barriers."""
    hinge = max(margin_m-sample.value_m, 0.)
    sdf_gradient = -2*hinge*sample.gradient
    rows = []
    pad = margin_m + pad_extra_m
    for i in np.flatnonzero(active):
        rel = np.asarray(position, dtype=np.float64) - origin[i]
        z = float(np.dot(rel, normal[i]))
        r_out, dr = _finite_distance(tangents[i] @ rel, polygons[i])
        clearance = max(float(floor_m[i]), margin_m) - z
        if clearance <= 0 or r_out >= pad + taper_m:
            continue
        u = np.clip((r_out-pad)/taper_m, 0., 1.)
        weight = 1 - 3*u**2 + 2*u**3
        dweight = (-6*u*(1-u)/taper_m) * (dr @ tangents[i])
        value = barrier_weight*weight*clearance**2
        gradient = barrier_weight * (clearance**2*dweight-2*weight*clearance*normal[i])
        rows.append((i, value, gradient, "plateau" if u == 0 else "taper"))

    if not rows:
        return CadReference(hinge**2, 0., sdf_gradient, np.zeros(3), (hinge > 0, ()), ())
    maximum = max(row[1] for row in rows)
    winners = [row for row in rows if row[1] == maximum]
    branch = hinge > 0, tuple((int(row[0]), row[3]) for row in winners)
    return CadReference(hinge**2, maximum, sdf_gradient, np.mean([row[2] for row in winners], axis=0),
                        branch, tuple(int(row[0]) for row in winners))


def derivatives_match(actual, expected, *, atol, rtol):
    """A signed, componentwise comparison that also rejects nonfinite data."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    return bool(np.isfinite(actual).all() and np.isfinite(expected).all() and np.all(
        np.abs(actual-expected) <= atol + rtol*np.maximum(np.abs(actual), np.abs(expected))))
