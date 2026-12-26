# Azimuth inference subset, pilot 5a0d358. No research imports.
"""Opt-in static pinhole optics in native and reference pixel coordinates."""
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


from .g1 import Camera
from .silhouette import SilhouetteFitter
WIDTH, HEIGHT, FOCAL = 1280,720,1280*32/36

class OpticsError(ValueError):
    """A static job does not satisfy the recorded camera and image contract."""


def camera_from_static_record(row):
    """Read an undistorted, zero-skew pinhole calibrated to the supplied pixels."""
    width, height = row.get("width"), row.get("height")
    if any(type(x) is not int or x <= 0 for x in (width, height)):
        raise OpticsError("invalid_image_dimensions")
    k, r, t = (np.asarray(row.get(key), dtype=float) for key in ("K", "R", "t"))
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or k[0, 1] != 0 or k[1, 0] != 0 or not np.array_equal(k[2], [0, 0, 1])):
        raise OpticsError("invalid_pinhole_intrinsics_or_skew")
    distortion = np.asarray(row.get("distortion", [0.] * 5), dtype=float)
    if (distortion.ndim != 1 or len(distortion) not in (0, 4, 5, 8, 12, 14)
            or np.any(distortion != 0)):
        raise OpticsError("unsupported_distortion")
    if (r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all()
            or not np.isfinite(t).all() or not np.allclose(r @ r.T, np.eye(3), atol=2e-6)
            or not np.isclose(np.linalg.det(r), 1., atol=2e-6)):
        raise OpticsError("invalid_extrinsics")
    if not isinstance(row.get("id"), str) or not row["id"]:
        raise OpticsError("invalid_camera_id")
    return Camera(row["id"], k, r, t, width, height)


@dataclass(frozen=True)
class WorkView:
    native: dict
    work: dict
    H: np.ndarray

    @classmethod
    def create(cls, row):
        cam = camera_from_static_record(row)
        sx, sy = FOCAL / cam.K[0, 0], FOCAL / cam.K[1, 1]
        sw, sh = sx * cam.width, sy * cam.height
        # Reject non-representable fields of view before allocating raster buffers.
        if not np.isfinite([sw, sh]).all() or max(sw, sh) > 32768 or sw * sh > 64_000_000:
            raise OpticsError("work_canvas_out_of_range")
        h = np.diag([sx, sy, 1.])
        k = np.array([[FOCAL, 0., sx * cam.K[0, 2]], [0., FOCAL, sy * cam.K[1, 2]], [0., 0., 1.]])
        work = dict(row, K=k.tolist(), width=ceil(sw), height=ceil(sh))
        return cls(row, work, h)

    def pixels(self, xy):
        return np.asarray(xy) * self.H.diagonal()[:2]

    def _source_indices(self, width, height):
        x = ((np.arange(width) + .5) * (self.work["width"] / width)) / self.H[0, 0]
        y = ((np.arange(height) + .5) * (self.work["height"] / height)) / self.H[1, 1]
        ix, iy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        w, h = self.native["width"], self.native["height"]
        valid = (iy < h)[:, None] & (ix < w)[None, :]
        return ix.clip(0, w-1), iy.clip(0, h-1), valid

    def mask_to_work(self, mask):
        if mask.shape != (self.native["height"], self.native["width"]):
            raise OpticsError("mask_dimensions_mismatch")
        x, y, valid = self._source_indices(self.work["width"], self.work["height"])
        return np.asarray(mask, dtype=bool)[np.ix_(y, x)] & valid

    def valid_at(self, width, height):
        # Use the same center-nearest convention as the saved work mask.
        x = np.floor((np.arange(width)+.5) * self.work["width"] / width)
        y = np.floor((np.arange(height)+.5) * self.work["height"] / height)
        return ((y+.5)/self.H[1, 1] < self.native["height"])[:, None] & (
            (x+.5)/self.H[0, 0] < self.native["width"])[None, :]

    def receipt(self):
        return dict(native=self.native, work=self.work, H=self.H.tolist())


def mask_quality(view, mask, work_pixels):
    height, width = mask.shape
    area = height * width
    count = int(mask.sum())
    minimum = max(1, ceil(250 * area / (WIDTH * HEIGHT)))
    rx, ry = (max(0, round(14 / s)) for s in view.H.diagonal()[:2])
    kernel = np.ones((2 * ry + 1, 2 * rx + 1), dtype=np.uint8)
    near = cv2.dilate(mask.astype(np.uint8), kernel)
    pixels = np.rint(work_pixels / view.H.diagonal()[:2]).astype(np.int64)
    pixels = pixels[((pixels >= 0) & (pixels < [width, height])).all(axis=1)]
    overlap = int(near[pixels[:, 1], pixels[:, 0]].sum())
    return dict(included=count >= minimum and count/area <= .35 and overlap >= 2, pixels=count,
                valid_domain_pixels=area, minimum_pixels=minimum, valid_keypoints_near_mask=overlap)


class StaticSilhouetteFitter(SilhouetteFitter):
    """Limit both contour rasterization and IoU to the observed image footprint."""

    def __init__(self, cameras, masks, faces, cad_mesh, work):
        super().__init__(cameras, masks, faces, cad_mesh=cad_mesh)
        self.work = {view.native["id"]:view for view in work}

    def _rasterize(self, camera, vertices, width, need_owners=False):
        mask, owners, uv, depth = super()._rasterize(camera, vertices, width, need_owners)
        mask &= self.work[camera.id].valid_at(mask.shape[1], mask.shape[0])
        return mask, owners, uv, depth


MASK_POLICY = dict(min_r_minus_b=6, min_r_minus_g=3, min_rgb_change=5,
                   min_warmth_gain=8, min_component=16)
SILHOUETTE_WEIGHT = 1.


def visible_clay_mask(rgb, empty, *, min_component=None):
    """Separate warm neutral-clay foreground from the matched grey/blue studio."""
    if rgb.shape != empty.shape or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("RGB and empty reference must be co-registered RGB arrays")
    current, background = rgb.astype(np.int16), empty.astype(np.int16)
    warmth = current[..., 0]-current[..., 2]
    background_warmth = background[..., 0]-background[..., 2]
    cfg = MASK_POLICY
    foreground = ((warmth >= cfg["min_r_minus_b"])
                  & (current[..., 0]-current[..., 1] >= cfg["min_r_minus_g"])
                  & (np.abs(current-background).max(axis=-1) >= cfg["min_rgb_change"])
                  & (warmth-background_warmth >= cfg["min_warmth_gain"]))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8), connectivity=8)
    minimum = cfg["min_component"] if min_component is None else min_component
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def rgb_array(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))
