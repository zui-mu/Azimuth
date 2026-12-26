# Azimuth inference subset, pilot 5a0d358. No research imports.
"""CPU visibility rasterization and a differentiable silhouette contour loss."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


BOX_FACES = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
])
BOX_CORNERS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def _image_shape(camera, width):
    width = min(int(width), camera.width)
    if width <= 0:
        raise ValueError("Silhouette width must be positive")
    height = max(1, round(camera.height * width / camera.width))
    return width, height


def _resize_mask(mask, width, height):
    """Sample the original mask at corresponding reduced-image pixel centers."""
    x = ((np.arange(width) + 0.5) * mask.shape[1] / width).astype(int)
    y = ((np.arange(height) + 0.5) * mask.shape[0] / height).astype(int)
    return mask[np.ix_(y, x)]


def _camera_vertices(camera, vertices, width, height):
    local = vertices @ camera.R.T + camera.t
    depth = local[:, 2]
    project = local @ camera.K.T
    safe_depth = np.where(np.abs(depth) > 1e-8, depth, 1.)
    scale = np.array([width / camera.width, height / camera.height])
    return (project[:, :2] / safe_depth[:, None]) * scale, depth


def _barycentric(triangles, points):
    """Screen-space barycentric coordinates, independent of triangle winding."""
    a = triangles[:, 0]
    e1, e2 = triangles[:, 1] - a, triangles[:, 2] - a
    dx, dy = (points - a).T
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    valid = np.abs(det) > 1e-12
    scale = np.where(valid, det, 1.)
    b = (dx * e2[:, 1] - dy * e2[:, 0]) / scale
    c = (e1[:, 0] * dy - e1[:, 1] * dx) / scale
    return np.column_stack((1. - b - c, b, c)), valid


def _zbuffer(uv, depth, faces, width, height, *, need_owners=False):
    """Return nearest inverse depth and optional face owners at pixel centers."""
    shape = (height, width)
    zbuf = np.zeros(width * height, dtype=np.float64)
    owners = np.full(width * height, len(faces), dtype=np.int32) if need_owners else None
    valid_faces = np.flatnonzero((depth[faces] > 1e-6).all(axis=1))
    triangles = uv[faces[valid_faces]]
    hi = np.array([width - 1, height - 1])
    lo_xy = np.maximum(np.ceil(triangles.min(axis=1) - 0.5), 0)
    hi_xy = np.minimum(np.floor(triangles.max(axis=1) - 0.5), hi)
    in_frame = (lo_xy <= hi_xy).all(axis=1)
    # Work in blocks so an unusually large projected triangle cannot
    # allocate samples proportional to every other face's screen bounds.
    indices = np.flatnonzero(in_frame)
    for block in np.array_split(indices, max(1, (len(indices) + 3999) // 4000)):
        lo = lo_xy[block].astype(np.int64)
        span = hi_xy[block].astype(np.int64) - lo + 1
        counts = span[:, 0] * span[:, 1]
        totals = counts.cumsum()
        offsets = np.arange(counts.sum()) - np.repeat(totals - counts, counts)
        source = np.repeat(block, counts)
        repeat_lo = np.repeat(lo, counts, axis=0)
        stride = np.repeat(span[:, 0], counts)
        points = repeat_lo + np.column_stack((offsets % stride, offsets // stride))
        bary, nondegenerate = _barycentric(triangles[source], points + 0.5)
        hit = nondegenerate & (bary >= -1e-9).all(axis=1)
        source, bary, points = source[hit], bary[hit], points[hit]
        face_ids = valid_faces[source]
        inv_z = (bary / depth[faces[face_ids]]).sum(axis=1)
        flat = points[:, 1] * width + points[:, 0]
        np.maximum.at(zbuf, flat, inv_z)
        if owners is not None:
            # Accept the current block's nearest depth first. A later
            # nearer block replaces the existing owner at that pixel.
            this_block = inv_z == zbuf[flat]
            flat, face_ids, inv_z = flat[this_block], face_ids[this_block], inv_z[this_block]
            updated = np.zeros_like(zbuf)
            np.maximum.at(updated, flat, inv_z)
            owners[updated > 0] = len(faces)
            np.minimum.at(owners, flat, face_ids)
    return zbuf.reshape(shape), None if owners is None else owners.reshape(shape)


def _visible_boundary(mask):
    padded = np.pad(mask, 1, constant_values=False)
    interior = (padded[:-2, 1:-1] & padded[2:, 1:-1]
                & padded[1:-1, :-2] & padded[1:-1, 2:])
    return np.column_stack(np.nonzero(mask & ~interior))[:, ::-1]


def _uniform_slice(points, count):
    if len(points) <= count:
        return points
    return points[np.linspace(0, len(points) - 1, count, dtype=int)]


def _nearest(query, candidates, scale):
    indices, distances = [], []
    # The boundary may be several thousand pixels. Chunked search bounds
    # memory and provides exact, deterministic nearest neighbors.
    for start in range(0, len(query), 192):
        q = query[start:start+192]
        delta = (q[:, None, :] - candidates[None, :, :]) * scale
        squared = np.einsum("ijk,ijk->ij", delta, delta)
        idx = squared.argmin(axis=1)
        indices.append(idx)
        distances.append(np.sqrt(squared[np.arange(len(q)), idx]))
    return np.concatenate(indices), np.concatenate(distances)


@dataclass
class _Matches:
    faces: np.ndarray
    barycentric: np.ndarray
    target_pixels: np.ndarray
    projection: np.ndarray


class SilhouetteFitter:
    """Fit a pose to image masks while respecting known furniture depth."""

    def __init__(self, cameras, masks, faces, chair=None, scaled_width=320, *, cad_mesh=None):
        self.cameras = tuple(cameras)
        if not self.cameras or {camera.id for camera in self.cameras} != set(masks):
            raise ValueError("Expected one silhouette mask per camera")
        self.masks = {name: np.asarray(mask) > 0 for name, mask in masks.items()}
        for camera in self.cameras:
            mask = self.masks[camera.id]
            if mask.shape != (camera.height, camera.width) or not mask.any():
                raise ValueError(f"Invalid or empty silhouette mask for {camera.id}")
        self.faces = np.asarray(faces, dtype=np.int64)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3 or not len(self.faces) or self.faces.min() < 0:
            raise ValueError("Expected nonempty triangular body topology")
        if (chair is None) == (cad_mesh is None):
            raise ValueError("Provide either original CAD triangles or the legacy chair boxes")
        if cad_mesh is not None:
            vertices, triangles = map(np.asarray, cad_mesh)
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
                    or triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles)
                    or triangles.dtype.kind not in "iu" or triangles.min() < 0 or triangles.max() >= len(vertices)):
                raise ValueError("Invalid original CAD triangle arrays")
            self.chair_vertices = vertices.astype(float)
            self.chair_faces = triangles.astype(np.int64)
        else:
            boxes = np.asarray([(box["min"], box["max"]) for box in chair["collision_boxes"]],
                               dtype=float).reshape(-1, 2, 3)
            self.chair_vertices = (boxes[:, :1] +
                                   BOX_CORNERS[None] * (boxes[:, 1:] - boxes[:, :1])).reshape(-1, 3)
            self.chair_faces = (BOX_FACES + 8*np.arange(len(boxes))[:, None, None]).reshape(-1, 3)
        self.scaled_width = scaled_width
        self._chair_cache = {}
        self._matches = None
        self._torch_matches = {}

    def _rasterize(self, camera, vertices, width, need_owners=False):
        width, height = _image_shape(camera, width)
        cache_key = (camera.id, width, height)
        if cache_key not in self._chair_cache:
            uv, depth = _camera_vertices(camera, self.chair_vertices, width, height)
            self._chair_cache[cache_key], _ = _zbuffer(uv, depth, self.chair_faces, width, height)
        uv, depth = _camera_vertices(camera, vertices, width, height)
        inverse_depth, owners = _zbuffer(uv, depth, self.faces, width, height, need_owners=need_owners)
        chair = self._chair_cache[cache_key]
        # A projected chair surface hides a person only when nearer.
        mask = (inverse_depth > 0) & (inverse_depth > chair + 1e-8)
        return mask, owners, uv, depth

    def render_masks(self, vertices, width=640):
        """Return one Boolean visible-human mask per camera."""
        vertices = np.asarray(vertices, dtype=float)
        return {camera.id: self._rasterize(camera, vertices, width)[0]
                for camera in self.cameras}

    def refresh(self, vertices):
        """Freeze both directions of nearest contour matches for one solve."""
        vertices = np.asarray(vertices, dtype=float)
        matches = []
        for camera in self.cameras:
            mask, owner, uv, depth = self._rasterize(camera, vertices, self.scaled_width, need_owners=True)
            height, width = mask.shape
            targets = _visible_boundary(_resize_mask(self.masks[camera.id], width, height))
            model = _visible_boundary(mask)
            if not len(targets) or not len(model):
                continue
            scale = np.array([camera.width / width, camera.height / height])
            forward = _uniform_slice(model, 180)
            backward = _uniform_slice(targets, 180)
            forward_idx, _ = _nearest(forward, targets, scale)
            backward_idx, _ = _nearest(backward, model, scale)
            source = np.concatenate((forward, model[backward_idx]))
            target = np.concatenate((targets[forward_idx], backward))
            # Store perspective-correct interpolation on the original mesh
            # triangles. Gradient flows through all three vertices in loss.
            triangles = self.faces[owner[source[:, 1], source[:, 0]]]
            bary, _ = _barycentric(uv[triangles], source + 0.5)
            bary /= depth[triangles]
            bary /= bary.sum(axis=1, keepdims=True)
            matches.append(_Matches(triangles, bary, (target + 0.5)*scale, camera.matrix))
        if not matches:
            raise ValueError("Cannot establish silhouette matches from an empty visible reconstruction")
        self._matches = matches
        self._torch_matches.clear()
        return sum(len(match.faces) for match in matches)

    def loss(self, vertices):
        """Return robust symmetric contour residuals in squared full-image pixels."""
        import torch

        if self._matches is None:
            raise RuntimeError("Call refresh before evaluating the silhouette loss")
        key = (vertices.device, vertices.dtype)
        if key not in self._torch_matches:
            self._torch_matches[key] = [
                _Matches(torch.as_tensor(match.faces, dtype=torch.long, device=vertices.device),
                         vertices.new_tensor(match.barycentric), vertices.new_tensor(match.target_pixels),
                         vertices.new_tensor(match.projection)) for match in self._matches
            ]
        terms = []
        for match in self._torch_matches[key]:
            points = (vertices[match.faces] * match.barycentric[:, :, None]).sum(dim=1)
            homogeneous = points @ match.projection[:, :3].T + match.projection[:, 3]
            pixels = homogeneous[:, :2] / homogeneous[:, 2:].clamp_min(0.01)
            residual = (pixels - match.target_pixels).square().sum(dim=1)
            terms.append((2 * 8**2 * (torch.sqrt(1 + residual/8**2) - 1)).mean())
        return torch.stack(terms).mean()

    def metrics(self, vertices, output_dir=None, width=640):
        """Evaluate visible IoU and symmetric boundary distance per camera."""
        masks = self.render_masks(vertices, width=width)
        result = {}
        if output_dir is not None:
            from PIL import Image

            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        for camera in self.cameras:
            predicted = masks[camera.id]
            height, width = predicted.shape
            expected = _resize_mask(self.masks[camera.id], width, height)
            a, b = _visible_boundary(predicted), _visible_boundary(expected)
            distances = np.empty(0)
            if len(a) and len(b):
                scale = np.array([camera.width/width, camera.height/height])
                distances = np.r_[_nearest(a, b, scale)[1], _nearest(b, a, scale)[1]]
            union = np.count_nonzero(predicted | expected)
            result[camera.id] = {
                "iou": float(np.count_nonzero(predicted & expected) / union) if union else 1.,
                "boundary_mean_px": float(distances.mean()) if len(distances) else None,
                "boundary_p90_px": float(np.quantile(distances, .9)) if len(distances) else None,
                "width": width,
                "height": height,
            }
            if output_dir is not None:
                Image.fromarray(predicted.astype(np.uint8)*255).save(output_dir/f"{camera.id}.png")
        return result
