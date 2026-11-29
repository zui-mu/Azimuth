"""Local pinhole registration against observed, potentially occluded CAD contours."""

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Registration:
    camera: dict
    route: str
    before: dict
    after: dict
    steps: int
    conditioning: float | None = None
    candidate: dict | None = None


def project(vertices, camera):
    """Project furniture-frame metres with world-to-camera R,t and corner-origin K."""
    xyz = np.asarray(vertices) @ np.asarray(camera["R"]).T + camera["t"]
    homogeneous = xyz @ np.asarray(camera["K"]).T
    return homogeneous[:, :2] / homogeneous[:, 2:3], xyz[:, 2]


def _render(pixels, faces, shape, scale):
    raster = np.zeros((shape[0] * scale, shape[1] * scale), dtype=np.uint8)
    # OpenCV's sample centres are at integer coordinates.
    triangles = np.rint((pixels * scale - .5) * 16).astype(np.int32)[faces]
    for triangle in triangles:
        cv2.fillConvexPoly(raster, triangle, 1, lineType=cv2.LINE_8, shift=4)
    return raster


def silhouette(vertices, faces, camera):
    """Subpixel-sampled union of the original CAD triangles."""
    pixels, depth = project(vertices, camera)
    if not np.isfinite(pixels).all() or depth.min() <= .05:
        raise ValueError("CAD crosses the camera near plane.")
    h, w = camera["height"], camera["width"]
    return _render(pixels, np.asarray(faces), (h, w), 2).reshape(h, 2, w, 2).sum((1, 3)) >= 2


def _contour(mask):
    edge = mask.astype(np.uint8) - cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    # Erase the image frame, which is not furniture evidence.
    edge[[0, -1], :] = 0
    edge[:, [0, -1]] = 0
    return edge.astype(bool)


def _coordinates(edge):
    return np.column_stack(np.nonzero(edge)[::-1]).astype(float) + .5


def _sample(image, xy, outside):
    return map_coordinates(image, (xy - .5).T[::-1], order=1, mode="constant", cval=outside)


def _distance(edge):
    return cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _quality(predicted, observed, valid, target, target_distance):
    contour = _contour(predicted) & valid
    overlap = (predicted & observed & valid).sum()
    union = ((predicted | observed) & valid).sum()
    distance = _distance(contour)
    reverse = _sample(distance, target, 100.)
    forward = target_distance[contour]
    chamfer = .5 * (np.minimum(reverse, 30.).mean()
                    + (np.minimum(forward, 30.).mean() if forward.size else 30.))
    return dict(iou=float(overlap / max(union, 1)), chamfer_px=float(chamfer),
                inlier_fraction=float((reverse <= 2.).mean()), observed_edges=len(target))


def _objective(quality):
    return quality["chamfer_px"] + 9. * (1. - quality["iou"])


def _image_shift(predicted, observed, valid):
    flipped = predicted[::-1, ::-1].astype(np.float32)
    overlap = fftconvolve(observed.astype(np.float32), flipped, mode="same")
    area = fftconvolve(valid.astype(np.float32), flipped, mode="same")
    similarity = overlap / np.maximum(area + observed.sum() - overlap, 1.)
    centre = np.asarray(similarity.shape) // 2
    radius = min(140, int(centre.min()))
    roi = tuple(slice(c - radius, c + radius + 1) for c in centre)
    local = similarity[roi]
    yx = np.asarray(np.unravel_index(local.argmax(), local.shape)) - radius
    return yx[::-1]


def _camera_at(centre, rotation, intrinsics, original, x):
    rotated = Rotation.from_rotvec(x[:3] * .07).as_matrix() @ rotation
    shifted = centre + rotation.T @ (x[3:6] * .08)
    k = intrinsics.copy()
    k[:2, :2] *= math.exp(x[6] * .09)
    return {**original, "K": k.tolist(), "R": rotated.tolist(), "t": (-rotated @ shifted).tolist()}


def _edge_samples(vertices, faces, pixels):
    edge = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2), axis=1), axis=0)
    length = np.linalg.norm(pixels[edge[:, 1]] - pixels[edge[:, 0]], axis=1)
    count = np.clip(np.ceil(length / 2.).astype(int), 1, 180)
    index = np.repeat(np.arange(len(edge)), count)
    alpha = ((np.arange(len(index)) - np.repeat(np.cumsum(count) - count, count)) + .5) / count[index]
    a, b = vertices[edge[index]].transpose(1, 0, 2)
    return np.vstack((vertices, a + alpha[:, None] * (b - a)))


def register_camera(vertices, faces, initial, mask, *, occluded=None, edges=None):
    """Refine rotation, position and one shared focal scale. Failed fits return initial.

    Mask and optional measured outline share the camera's pixel grid. Pixels in
    occluded may never act as negative silhouette evidence. Principal point,
    image size and lens distortion stay fixed.
    """
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces)
    mask = np.asarray(mask, dtype=bool)
    shape = (initial["height"], initial["width"])
    if mask.shape != shape or (occluded is not None and np.shape(occluded) != shape):
        raise ValueError("Observation and camera pixel grids disagree.")
    if edges is not None and np.shape(edges) != shape:
        raise ValueError("Outline and camera pixel grids disagree.")
    if np.any(initial.get("distortion", [])):
        raise ValueError("Camera registration requires an undistorted pixel grid.")
    excluded = np.zeros(shape, dtype=bool) if occluded is None else np.asarray(occluded, dtype=bool)
    valid = ~cv2.dilate(excluded.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    observed = mask & valid
    target_edges = (_contour(mask) if edges is None else np.asarray(edges, dtype=bool)) & valid
    target = _coordinates(target_edges)
    start_mask = silhouette(vertices, faces, initial)
    visible_start = (start_mask & valid).sum() / max(start_mask.sum(), 1)
    if len(target) < 60 or observed.sum() < 160 or visible_start < .23:
        return Registration(initial, "insufficient_evidence", {}, {}, 0)
    distance = _distance(target_edges)
    before = _quality(start_mask, observed, valid, target, distance)
    if before["iou"] >= .94 and before["chamfer_px"] <= .65 and before["inlier_fraction"] >= .97:
        return Registration(initial, "already_aligned", before, before, 0)

    rotation, intrinsics = np.asarray(initial["R"]), np.asarray(initial["K"])
    centre = -rotation.T @ initial["t"]
    lower = np.array([-2.25] * 6 + [-2.])
    upper = -lower
    wire = _edge_samples(vertices, faces, project(vertices, initial)[0])
    target_tree = cKDTree(target)
    valid_float = valid.astype(np.float32)
    zero = np.zeros(7)
    best = (before, zero, None)
    total_steps = 0

    def camera_at(x):
        return _camera_at(centre, rotation, intrinsics, initial, x)

    starts = [zero]
    if before["iou"] < .80:
        delta = _image_shift(start_mask, observed, valid) / intrinsics.diagonal()[:2]
        rotation_start = zero.copy()
        rotation_start[:2] = [-delta[1] / .07, delta[0] / .07]
        shift_start = zero.copy()
        shift_start[3:5] = -delta * np.median(project(vertices, initial)[1]) / .08
        starts.extend(np.clip(p, lower * .8, upper * .8) for p in (rotation_start, shift_start))

    for x in starts:
        for _ in range(28):
            camera = camera_at(x)
            pixels, _ = project(wire, camera)
            predicted = silhouette(vertices, faces, camera)
            outline_distance = _distance(_contour(predicted))
            allowed = (_sample(valid_float, pixels, 0.) > .98) & (_sample(outline_distance, pixels, 100.) < 1.15)
            indices = np.flatnonzero(allowed)
            if len(indices) < 50:
                break
            # One source sample per 2 px cell makes mesh tessellation density immaterial.
            _, kept = np.unique(np.floor(pixels[indices] / 2).astype(int), axis=0, return_index=True)
            indices = indices[kept]
            active = pixels[indices]
            _, forward = target_tree.query(active)
            _, reverse = cKDTree(active).query(target)
            a = np.vstack((wire[indices], wire[indices[reverse]]))
            b = np.vstack((target[forward], target))
            weights = np.repeat(np.sqrt([1., len(active) / len(target)]), [len(active), len(target)])
            prior = .22 * math.sqrt(2 * len(active))

            def residual(p):
                current, _ = project(a, camera_at(p))
                return np.r_[((current - b) * weights[:, None]).ravel(), prior * p]

            result = least_squares(residual, x, bounds=(lower, upper), loss="soft_l1", f_scale=3., max_nfev=9)
            total_steps += 1
            jump = np.linalg.norm(x - result.x)
            x = result.x
            quality = _quality(silhouette(vertices, faces, camera_at(x)), observed, valid, target, distance)
            if _objective(quality) < _objective(best[0]):
                best = quality, x, result.jac[:-7]
            if jump < .004:
                break

    after, candidate, jac = best
    if jac is None:
        return Registration(initial, "low_confidence", before, before, total_steps)
    singular = np.linalg.svd(jac, compute_uv=False)
    conditioning = float(singular[-1] / singular[0])
    strong_outline = after["iou"] >= .90 and after["chamfer_px"] <= .8 and after["inlier_fraction"] >= .95
    if (after["iou"] < .80 or after["chamfer_px"] > 2.2 or after["inlier_fraction"] < .72
            or (conditioning < .0025 and not strong_outline) or np.any(np.abs(candidate) >= upper - .025)
            or after["chamfer_px"] >= before["chamfer_px"] - .22
            or after["iou"] < before["iou"] + .005):
        return Registration(initial, "low_confidence", before, before, total_steps, conditioning, after)
    return Registration(camera_at(candidate), "registered", before, after, total_steps, conditioning)
