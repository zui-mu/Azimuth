"""Final fit evidence. Never resurrect a missing detector slot."""
from dataclasses import dataclass

import numpy as np

from azimuth.camera.calibration import camera_from_record
from azimuth.perception.observations import RawObservations, check_hash, check_weights, digest, snapshot


@dataclass(frozen=True, eq=False, slots=True, kw_only=True)
class Observations:
    raw: RawObservations
    uv_px: np.ndarray
    valid: np.ndarray
    final_reliability: np.ndarray
    strategy: str
    parameters_sha256: str
    dependencies: tuple = ()

    @classmethod
    def raw_a(cls, raw):
        return cls(raw=raw, uv_px=raw.uv_px, valid=raw.valid, final_reliability=raw.raw_confidence,
                   strategy="raw_a", parameters_sha256=digest("confidence/1"))

    def __post_init__(self):
        shape = self.raw.valid.shape
        if type(self.strategy) is not str or not self.strategy.strip():
            raise ValueError("missing calibration strategy")
        check_hash(self.parameters_sha256)
        deps = tuple((name, sha) for name, sha in self.dependencies)
        for name, sha in deps:
            if type(name) is not str or not name.strip():
                raise ValueError("missing dependency name")
            check_hash(sha)
        if len(dict(deps)) != len(deps):
            raise ValueError("duplicate dependency")
        object.__setattr__(self, "dependencies", tuple(sorted(deps)))
        for name, size, kind in (("uv_px", (*shape, 2), "f"), ("valid", shape, "b"),
                                 ("final_reliability", shape, "f")):
            object.__setattr__(self, name, snapshot(getattr(self, name), size, kind))
        check_weights(self.final_reliability)
        if (self.valid & ~self.raw.valid).any() or not np.isfinite(self.uv_px[self.valid]).all():
            raise ValueError("invalid calibrated mask or pixels")
        if self.strategy == "raw_a" and (
            deps or self.parameters_sha256 != digest("confidence/1")
            or digest(self.uv_px, self.valid, self.final_reliability)
            != digest(self.raw.uv_px, self.raw.valid, self.raw.raw_confidence)
        ):
            raise ValueError("raw_a cannot contain calibrated evidence")

    @classmethod
    def learned(cls, raw, *, strategy, weights_sha256, parameters_sha256, uv_px,
                valid, final_reliability, dependencies=()):
        check_hash(weights_sha256)
        return cls(raw=raw, strategy=strategy, parameters_sha256=parameters_sha256,
                   uv_px=uv_px, valid=valid, final_reliability=final_reliability,
                   dependencies=(*dependencies, ("weights", weights_sha256)))

    @property
    def cameras(self):
        result = []
        for view, h, k in zip(self.raw.views, self.raw.pixel_from_source,
                              self.raw.work_intrinsics, strict=True):
            row = view.to_record()
            if self.raw.pixel_space == "work":
                if not np.array_equal(h, np.diag([h[0, 0], h[1, 1], 1.])) or min(h.diagonal()) <= 0:
                    raise ValueError("only scaled A1 canvases supported")
                row.update(K=k, width=int(np.ceil(h[0, 0]*view.width)),
                           height=int(np.ceil(h[1, 1]*view.height)))
            result.append(camera_from_record(row, strict=False))
        return tuple(result)

    @property
    def active(self):
        return self.valid & (self.final_reliability > 0)

    @property
    def key(self):
        return digest("observations/1", self.raw.key, self.strategy, self.parameters_sha256,
                      self.dependencies, self.uv_px, self.valid, self.final_reliability)
