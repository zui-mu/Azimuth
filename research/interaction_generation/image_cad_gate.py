"""Assess one registered image against the visible original CAD in native pixels."""

from collections.abc import Mapping
import operator

import cv2
import numpy as np

from .image_directions import NEAR_M, PinholeView


MIN_IOU = .85
MAX_GLOBAL_EDGE_PX = 6.
MAX_LOCAL_EDGE_PX = 6.
LOCAL_SEARCH_PX = 3 * MAX_LOCAL_EDGE_PX
CREASE_ANGLE_DEG = 10.


def _pixel_mask(value, shape, name):
    if value is None:
        return np.zeros(shape, dtype=bool)
    values = np.asarray(value)
    if values.shape != shape or values.dtype.kind not in "buif" or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite mask on the native camera pixel grid.")
    return values != 0


def _clip_near(triangle):
    polygon = []
    for a, b in zip(np.roll(triangle, 1, axis=0), triangle):
        if (a[2] >= NEAR_M) != (b[2] >= NEAR_M):
            cut = a + (NEAR_M - a[2]) / (b[2] - a[2]) * (b - a)
            cut[2] = NEAR_M
            polygon.append(cut)
        if b[2] >= NEAR_M:
            polygon.append(b)
    return [np.stack((polygon[0], polygon[i], polygon[i + 1]))
            for i in range(1, len(polygon) - 1)]


def _front_faces(vertices, faces, view, shape):
    """Rasterize at half-pixel centres and retain the nearest original face ID."""
    xyz = vertices @ view.R.T + view.t
    in_front = xyz[faces, 2] >= NEAR_M
    owners = np.flatnonzero(in_front.all(axis=1))
    triangles = [xyz[faces[owners]]]
    face_ids = [owners]
    for face_id in np.flatnonzero(in_front.any(axis=1) & ~in_front.all(axis=1)):
        clipped = _clip_near(xyz[faces[face_id]])
        triangles.append(np.asarray(clipped).reshape(-1, 3, 3))
        face_ids.append(np.full(len(clipped), face_id, dtype=np.intp))
    triangles = np.concatenate(triangles)
    face_ids = np.concatenate(face_ids)

    inverse_z = 1. / triangles[..., 2]
    uv = (triangles @ view.K.T)[..., :2] * inverse_z[..., None]
    height, width = shape
    low = np.clip(np.ceil(uv.min(axis=1) - .5), 0, [width, height]).astype(int)
    high = np.clip(np.floor(uv.max(axis=1) - .5) + 1, 0, [width, height]).astype(int)
    front = np.full(shape, -1, dtype=np.intp)
    inverse_depth = np.zeros(shape)
    for i in np.flatnonzero(np.all(high > low, axis=1)):
        a, b, c = uv[i]
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(det) < 1e-12:
            continue
        x0, y0 = low[i]
        x1, y1 = high[i]
        x = np.arange(x0, x1)[None, :] + .5 - a[0]
        y = np.arange(y0, y1)[:, None] + .5 - a[1]
        u = (x * ac[1] - y * ac[0]) / det
        v = (y * ab[0] - x * ab[1]) / det
        za, zb, zc = inverse_z[i]
        depth = za + u * (zb - za) + v * (zc - za)
        block = inverse_depth[y0:y1, x0:x1]
        nearer = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10) & (depth > block)
        block[nearer] = depth[nearer]
        front[y0:y1, x0:x1][nearer] = face_ids[i]
    return front


def _silhouette(mask):
    # Only real in-frame foreground/background transitions supply evidence.
    boundary = np.zeros_like(mask)
    boundary[:, :-1] |= ~mask[:, 1:]
    boundary[:, 1:] |= ~mask[:, :-1]
    boundary[:-1, :] |= ~mask[1:, :]
    boundary[1:, :] |= ~mask[:-1, :]
    return boundary & mask


def _crease_pairs(vertices, faces):
    # Join exact CAD vertex duplicates in the adjacency only, keeping original face IDs.
    _, welded = np.unique(vertices, axis=0, return_inverse=True)
    edges = np.sort(welded[faces[:, [[0, 1], [1, 2], [2, 0]]]].reshape(-1, 2), axis=1)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges = edges[order]
    starts = np.r_[0, 1 + np.flatnonzero(np.any(edges[1:] != edges[:-1], axis=1))]
    manifold = starts[np.diff(np.r_[starts, len(edges)]) == 2]
    first, second = order[manifold] // 3, order[manifold + 1] // 3

    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    dot = np.abs(np.einsum("ij,ij->i", normals[first], normals[second]))
    limit = np.cos(np.deg2rad(CREASE_ANGLE_DEG)) * lengths[first] * lengths[second]
    sharp = (edges[manifold, 0] != edges[manifold, 1]) & (dot < limit)
    return np.unique(np.minimum(first, second)[sharp] * len(faces) + np.maximum(first, second)[sharp])


def _visible_creases(front, selected, pairs):
    """A crease is observable where the two incident faces are frontmost side by side."""
    crease = np.zeros(front.shape, dtype=bool)
    local = np.zeros_like(crease)
    for side_a, side_b in (
        (np.s_[:, :-1], np.s_[:, 1:]),
        (np.s_[:-1, :], np.s_[1:, :]),
    ):
        first, second = front[side_a], front[side_b]
        y, x = np.nonzero((first >= 0) & (second >= 0) & (first != second))
        a, b = first[y, x], second[y, x]
        pair_ids = np.minimum(a, b) * len(selected) + np.maximum(a, b)
        matched = np.isin(pair_ids, pairs, kind="sort")
        incident = matched & (selected[a] | selected[b])
        for side in (side_a, side_b):
            crease[side][y[matched], x[matched]] = True
            local[side][y[incident], x[incident]] = True
    return crease, local


def _distance(edges):
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _edge_stats(cad, observed):
    stats = dict(cad_edge_pixels=int(cad.sum()), observed_edge_pixels=int(observed.sum()),
                 cad_to_observed_avg_px=None, observed_to_cad_avg_px=None,
                 symmetric_avg_edge_px=None)
    if stats["cad_edge_pixels"] and stats["observed_edge_pixels"]:
        forward = float(_distance(observed)[cad].mean(dtype=float))
        reverse = float(_distance(cad)[observed].mean(dtype=float))
        stats.update(cad_to_observed_avg_px=forward, observed_to_cad_avg_px=reverse,
                     symmetric_avg_edge_px=(forward + reverse) / 2)
    return stats


def _local_observation(cad_local, cad_all, observed):
    if not cad_local.any() or not observed.any():
        return np.zeros_like(observed)
    distance = _distance(cad_local)
    # Attribute observed pixels to the nearest CAD feature of the same kind.
    other = cad_all & ~cad_local
    matched = observed & (distance <= LOCAL_SEARCH_PX)
    if other.any():
        matched &= distance <= _distance(other)
    return matched


def gate(vertices, faces, camera, observed, *, occluded=None, local_faces=(), observed_edges=None):
    """Compare one registered undistorted camera's CAD and observed furniture.

    Vertices are in furniture-frame metres and faces are original CAD triangles.
    Supply an Azimuth Camera or its calibration mapping (K, R, t, width,
    height). Masks are (height, width) arrays, with nonzero pixels denoting
    furniture, person occlusion, or measured edges respectively. None or an
    empty furniture mask means missing evidence. Local faces are zero-based
    original triangle IDs.

    Global silhouette edges come from the masks. Local measurements use the
    visible silhouette and observable interior dihedrals over 10 degrees.
    Interior measurements require observed_edges. Local observed edges are
    associated by feature type within 18 native pixels. A two-pixel edge guard
    around the person mask excludes cutout borders from both directions.

    Returns status, reason codes, global/local metric dictionaries and native
    boolean arrays under visualization. The local summary is the larger of
    the measurable feature distances. Unmeasurable scores are None. A
    measurable threshold violation takes precedence over incomplete evidence.
    """
    vertices, faces = np.asarray(vertices, dtype=float), np.asarray(faces)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected finite metric vertices and original integer CAD triangles.")
    face_ids = np.asarray(tuple(local_faces))
    if face_ids.size and (face_ids.ndim != 1 or not np.issubdtype(face_ids.dtype, np.integer)
                          or face_ids.min() < 0 or face_ids.max() >= len(faces)):
        raise ValueError("local_faces must contain original zero-based CAD triangle IDs.")
    face_ids = np.unique(face_ids).astype(np.intp)
    if not isinstance(camera, Mapping):
        camera = camera.calibration()
    shape = (operator.index(camera["height"]), operator.index(camera["width"]))
    if min(shape) <= 0:
        raise ValueError("Camera dimensions must be positive.")
    view = PinholeView(camera)
    observed = _pixel_mask(observed, shape, "observed")
    blocked = _pixel_mask(occluded, shape, "occluded")
    observed_edges = _pixel_mask(observed_edges, shape, "observed_edges")
    edge_valid = ~cv2.dilate(blocked.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)).astype(bool)

    front = _front_faces(vertices, faces, view, shape)
    cad = front >= 0
    cad_visible, observed_visible = cad & ~blocked, observed & ~blocked
    cad_outline = _silhouette(cad) & edge_valid
    observed_outline = _silhouette(observed) & edge_valid
    global_stats = _edge_stats(cad_outline, observed_outline)
    global_stats.update(iou=None, cad_visible_pixels=int(cad_visible.sum()),
                        observed_visible_pixels=int(observed_visible.sum()))
    failures, missing = [], []
    if not global_stats["observed_visible_pixels"]:
        missing.append("observed_furniture_missing")
    if not global_stats["cad_visible_pixels"]:
        missing.append("cad_not_visible")
    if not missing:
        iou = (cad_visible & observed_visible).sum() / (cad_visible | observed_visible).sum()
        global_stats["iou"] = float(iou)
        if iou < MIN_IOU:
            failures.append("global_iou_below_threshold")
        if global_stats["symmetric_avg_edge_px"] is None:
            missing.append("global_silhouette_missing")
        elif global_stats["symmetric_avg_edge_px"] > MAX_GLOBAL_EDGE_PX:
            failures.append("global_edge_above_threshold")

    selected = np.zeros(len(faces), dtype=bool)
    selected[face_ids] = True
    local_visible = cad_visible & selected[front]
    local_outline = cad_outline & local_visible
    local_crease = np.zeros(shape, dtype=bool)
    observed_local_outline = np.zeros(shape, dtype=bool)
    observed_local_crease = np.zeros(shape, dtype=bool)
    local_stats = dict(face_ids=face_ids.tolist(), visible_pixels=int(local_visible.sum()),
                       silhouette=None, crease=None, symmetric_avg_edge_px=None)
    if face_ids.size:
        if local_stats["visible_pixels"]:
            pairs = _crease_pairs(vertices, faces)
            if pairs.size:
                crease, local_crease = _visible_creases(front, selected, pairs)
                local_crease &= edge_valid
                interior_observed = observed_edges & observed_visible & edge_valid & ~observed_outline
                observed_local_crease = _local_observation(local_crease, crease & edge_valid,
                                                           interior_observed)
        observed_local_outline = _local_observation(local_outline, cad_outline, observed_outline)
        local_stats["silhouette"] = _edge_stats(local_outline, observed_local_outline)
        local_stats["crease"] = _edge_stats(local_crease, observed_local_crease)
        if not local_stats["visible_pixels"]:
            missing.append("local_faces_not_visible")
        elif not (local_outline.any() or local_crease.any()):
            missing.append("local_cad_edges_not_visible")
        for feature in ("silhouette", "crease"):
            stats = local_stats[feature]
            if not stats["cad_edge_pixels"]:
                continue
            distance = stats["symmetric_avg_edge_px"]
            if distance is None:
                missing.append(f"local_{feature}_observation_missing")
            else:
                worst = local_stats["symmetric_avg_edge_px"]
                local_stats["symmetric_avg_edge_px"] = distance if worst is None else max(worst, distance)
                if distance > MAX_LOCAL_EDGE_PX:
                    failures.append(f"local_{feature}_edge_above_threshold")

    return {
        "status": "reject" if failures else ("uncertain" if missing else "pass"),
        "reasons": failures + missing,
        "global": global_stats,
        "local": local_stats,
        "visualization": dict(
            cad_visible_mask=cad_visible, observed_visible_mask=observed_visible,
            occluded_mask=blocked, cad_silhouette=cad_outline, observed_silhouette=observed_outline,
            local_visible_mask=local_visible, cad_local_edges=local_outline | local_crease,
            observed_local_edges=observed_local_outline | observed_local_crease,
        ),
    }
