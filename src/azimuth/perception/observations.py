"""Immutable, ordered detector evidence. Coordinates refer to the bound cameras."""
from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np

from azimuth.camera.calibration import CalibratedViewSet, require_furniture_camera_frame


def digest(*values):
    def encode(value):
        if isinstance(value, np.ndarray):
            return [value.dtype.str, value.shape, hashlib.sha256(value.tobytes()).hexdigest()]
        raise TypeError(type(value))

    data = json.dumps(values, default=encode, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def snapshot(value, shape, kind="f"):
    if not isinstance(value, np.ndarray) or value.shape != shape or value.dtype.kind != kind:
        raise ValueError(f"expected {kind} array {shape}")
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(shape)


def check_weights(values):
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("negative or nonfinite score")


def check_hash(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("expected SHA-256")


def labels(values, count):
    items = tuple(values)
    if (isinstance(values, str) or len(items) != count or not count
            or not all(type(x) is str and x.strip() for x in items) or len(set(items)) != count):
        raise ValueError("invalid or duplicate labels")
    return items


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class RawObservations:
    views: CalibratedViewSet
    camera_ids: tuple
    names: tuple
    source_indices: tuple
    detector_version: str
    weights_sha256: tuple
    preprocess_sha256: str
    mapping_version: str
    confidence_min: float
    pixel_space: str
    pixel_from_source: np.ndarray
    uv_px: np.ndarray
    raw_confidence: np.ndarray
    valid: np.ndarray
    reasons: tuple
    visibility: tuple = ()
    sides: tuple = ()
    work_intrinsics: tuple = ()
    schema = "raw-observation/1"

    def __post_init__(self):
        def put(k, value):
            object.__setattr__(self, k, value)

        if not isinstance(self.views, CalibratedViewSet):
            raise ValueError("expected calibrated view set")
        v, j = len(self.views), len(self.names)
        put("camera_ids", labels(self.camera_ids, v))
        if self.camera_ids != tuple(view.camera_id for view in self.views):
            raise ValueError("camera order mismatch")
        for view in self.views:
            require_furniture_camera_frame(view.to_record())
            if any(view.distortion):
                raise ValueError("rectified images required")
        put("names", labels(self.names, j))
        indices = tuple(self.source_indices)
        if len(indices) != j or any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != j:
            raise ValueError("invalid detector indices")
        put("source_indices", indices)
        sides = tuple(self.sides) or ("unknown",) * j
        if len(sides) != j or any(s not in ("left", "right", "center", "unknown") for s in sides):
            raise ValueError("invalid anatomical sides")
        put("sides", sides)
        if not all(type(x) is str and x.strip() for x in (self.detector_version, self.mapping_version)):
            raise ValueError("missing detector or mapping version")
        check_hash(self.preprocess_sha256)
        weights = tuple(tuple(pair) for pair in self.weights_sha256)
        labels([name for name, _ in weights], len(weights))
        for _, sha in weights:
            check_hash(sha)
        put("weights_sha256", tuple(sorted(weights)))
        if (type(self.confidence_min) not in (float, int) or not np.isfinite(self.confidence_min)
                or self.confidence_min < 0):
            raise ValueError("invalid threshold")
        transform = snapshot(self.pixel_from_source, (v, 3, 3))
        if (not np.isfinite(transform).all() or (np.linalg.det(transform.astype(float)) == 0).any()
                or self.pixel_space not in ("native", "work")
                or (self.pixel_space == "native" and not (transform == np.eye(3)).all())):
            raise ValueError("pixel domain mismatch")
        put("pixel_from_source", transform)
        work = []
        for i, view in enumerate(self.views):
            k = transform[i] @ view.K
            if len(self.work_intrinsics):
                if len(self.work_intrinsics) != v or not np.allclose(
                        self.work_intrinsics[i], k, rtol=0, atol=1e-10):
                    raise ValueError("unbound work intrinsics")
                k = self.work_intrinsics[i]
            work.append(tuple(tuple(float(x) for x in row) for row in k))
        put("work_intrinsics", tuple(work))
        put("valid", snapshot(self.valid, (v, j), "b"))
        put("uv_px", snapshot(self.uv_px, (v, j, 2)))
        put("raw_confidence", snapshot(self.raw_confidence, (v, j)))
        check_weights(self.raw_confidence)
        if not np.isfinite(self.uv_px[self.valid]).all() or (self.raw_confidence[self.valid] < self.confidence_min).any():
            raise ValueError("invalid active detection")
        reasons = tuple(tuple(row) for row in self.reasons)
        visibility = tuple(tuple(row) for row in self.visibility) or (("unknown",) * j,) * v
        for rows in (reasons, visibility):
            if len(rows) != v or any(len(row) != j or not all(type(x) is str for x in row) for row in rows):
                raise ValueError("invalid slot metadata")
        if any(bool(reasons[a][b].strip()) == self.valid[a, b] for a, b in np.ndindex(v, j)):
            raise ValueError("missing slots require reasons, valid slots require empty reasons")
        if any(x not in ("visible", "occluded", "unknown") for row in visibility for x in row):
            raise ValueError("invalid visibility")
        put("reasons", reasons)
        put("visibility", visibility)

    @property
    def image_key(self):
        return digest(self.views.identity_sha256, self.camera_ids, self.pixel_space, self.pixel_from_source, self.work_intrinsics)

    @property
    def key(self):
        return digest(self.schema, self.image_key, self.detector_version, self.weights_sha256,
                      self.preprocess_sha256, self.mapping_version, self.confidence_min,
                      self.names, self.source_indices, self.sides, self.uv_px, self.raw_confidence,
                      self.valid, self.reasons, self.visibility)
